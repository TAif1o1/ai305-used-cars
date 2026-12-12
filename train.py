"""Run grouped model selection, save fitted winners and record held-out errors."""
import argparse
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from data import RESULTS, MODELS, FEATURES, TARGETS, SEED, load_data
from modeling import build, candidates

def evaluate(y, pred, regression, target, name, labels):
    if regression:
        mse = mean_squared_error(y, pred)
        return dict(MAE=mean_absolute_error(y, pred), MSE=mse, RMSE=np.sqrt(mse), R2=r2_score(y, pred))
    p,r,f,_ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    stub = RESULTS / (target + "_" + name.replace(" ", "_"))
    pd.DataFrame(confusion_matrix(y, pred, labels=labels), index=pd.Index(labels,name="actual"), columns=labels).to_csv(str(stub)+"_matrix.csv")
    pd.DataFrame(classification_report(y,pred,labels=labels,output_dict=True,zero_division=0)).T.to_csv(str(stub)+"_classes.csv")
    return dict(accuracy=accuracy_score(y,pred), precision_macro=p, recall_macro=r, F1_macro=f)

def fit_target(target, frame, groups, split):
    regression = target == "Price"
    cols = [c for c in FEATURES if c != target]
    train = frame.loc[(split=="train") & frame[target].notna()]
    test = frame.loc[(split=="test") & frame[target].notna()]
    X,y = train[cols], train[target]
    xt,yt = test[cols], test[target]
    labels = None if regression else sorted(y.unique())
    scorer = "neg_mean_absolute_error" if regression else "f1_macro"
    folds = (GroupKFold(n_splits=3,shuffle=True,random_state=SEED) if regression else
             StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED))
    cv = list(folds.split(X,y,groups.loc[X.index]))
    base = DummyRegressor(strategy="median") if regression else DummyClassifier(strategy="most_frequent")
    base.fit(X,y)
    results = [dict(model="Baseline", **evaluate(yt,base.predict(xt),regression,target,"Baseline",labels))]
    best_score = -np.inf
    status = []
    for name, estimator, grid in candidates(regression):
        pipe, params = build(cols,estimator,grid,regression)
        search = GridSearchCV(pipe,params,scoring=scorer,cv=cv,n_jobs=1,error_score="raise")
        print(target, name, flush=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            search.fit(X,y)
        status += [dict(model=name,category=w.category.__name__,message=str(w.message)) for w in caught]
        pd.DataFrame(search.cv_results_).to_csv(RESULTS / f"{target}_{name.replace(' ','_')}_grid.csv",index=False)
        pred = search.predict(xt)
        results.append(dict(model=name, cv_score=abs(search.best_score_), params=str(search.best_params_),
                            **evaluate(yt,pred,regression,target,name,labels)))
        if search.best_score_ > best_score:
            best_score, best_model, best_name = search.best_score_, search.best_estimator_, name
    joblib.dump(best_model, MODELS / f"{target}.joblib",compress=3)
    table = pd.DataFrame(results)
    table["selected"] = table.model == best_name
    table.to_csv(RESULTS / f"{target}_scores.csv",index=False)
    detail = test[cols].copy()
    detail["actual"],detail["predicted"] = yt,best_model.predict(xt)
    if regression:
        detail["absolute_error"] = (detail.actual-detail.predicted).abs()
    detail.to_csv(RESULTS / f"{target}_predictions.csv")
    (RESULTS / f"{target}_warnings.json").write_text(json.dumps(status,indent=2))
    return dict(target=target,model=best_name,features=cols,n_train=len(y),n_test=len(yt),cv_score=abs(best_score))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    args = parser.parse_args()
    _,frame,groups,split=load_data(args.csv)
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    pd.concat([groups.rename("group"),split],axis=1).to_csv(RESULTS/"split.csv")
    with threadpool_limits(limits=1):
        summary = [fit_target(target,frame,groups,split) for target in TARGETS]
    (MODELS/"manifest.json").write_text(json.dumps(summary,indent=2))
if __name__=="__main__":
    main()

