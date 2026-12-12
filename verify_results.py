"""Recompute all three winners' test scores directly from the raw data and models."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_absolute_error,
    mean_squared_error, precision_recall_fscore_support, r2_score)
from data import ROOT, MODELS, RESULTS, TARGETS, load_data

def main():
    raw, frame, groups, split = load_data(ROOT/"data"/"UsedCarsSA_Unclean_EN.csv")
    recorded = pd.read_csv(RESULTS/"split.csv", index_col="source_index")
    assert recorded.index.equals(frame.index)
    assert recorded["split"].equals(split) and recorded["group"].equals(groups)
    assert set(groups[split=="train"]).isdisjoint(set(groups[split=="test"]))
    assert len(raw)==8248 and len(frame)==8179
    summary = json.loads((MODELS/"manifest.json").read_text())
    assert [m["target"] for m in summary]==list(TARGETS)
    for item in summary:
        target=item["target"]
        reg=target=="Price"
        scores=pd.read_csv(RESULTS/f"{target}_scores.csv").set_index("model")
        models=scores.drop(index="Baseline")
        chosen=models.cv_score.idxmin() if reg else models.cv_score.idxmax()
        assert chosen==item["model"] and scores.index[scores.selected].tolist()==[chosen]
        assert len(models)==5
        settings=0
        for name,row in models.iterrows():
            grid=pd.read_csv(RESULTS/f"{target}_{name.replace(' ','_')}_grid.csv")
            assert len(grid.filter(regex=r"^split[0-9]+_test_score$").columns)==3
            np.testing.assert_allclose(abs(grid.mean_test_score.max()),row.cv_score)
            settings+=len(grid)
        assert settings==18
        test=frame.loc[(split=="test") & frame[target].notna()]
        assert len(test)==item["n_test"]
        assert ((split=="train") & frame[target].notna()).sum()==item["n_train"]
        pipe=joblib.load(MODELS/f"{target}.joblib")
        assert list(pipe.feature_names_in_)==item["features"] and target not in item["features"]
        predictions=pipe.predict(test[item["features"]])
        saved=pd.read_csv(RESULTS/f"{target}_predictions.csv",index_col="source_index")
        assert saved.index.equals(test.index)
        y=test[target]
        best=scores.loc[chosen]
        if reg:
            np.testing.assert_allclose(saved.actual,y)
            np.testing.assert_allclose(saved.predicted,predictions)
            mse=mean_squared_error(y,predictions)
            measured=[mean_absolute_error(y,predictions),mse,np.sqrt(mse),r2_score(y,predictions)]
            expected=best[["MAE","MSE","RMSE","R2"]].astype(float)
        else:
            np.testing.assert_array_equal(saved.actual,y)
            np.testing.assert_array_equal(saved.predicted,predictions)
            matrix=pd.read_csv(RESULTS/f"{target}_{chosen.replace(' ','_')}_matrix.csv",index_col=0)
            np.testing.assert_array_equal(matrix.values,confusion_matrix(y,predictions,labels=matrix.index))
            precision,recall,f1,_=precision_recall_fscore_support(y,predictions,average="macro",zero_division=0)
            measured=[accuracy_score(y,predictions),precision,recall,f1]
            expected=best[["accuracy","precision_macro","recall_macro","F1_macro"]].astype(float)
        np.testing.assert_allclose(measured,expected)
        print(f"{target}: {len(test):,} held-out predictions and all winner metrics verified.")
if __name__=="__main__":
    main()

