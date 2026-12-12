"""Candidate estimators, preprocessing and explicit search grids."""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.class_weight import compute_sample_weight
from data import NUMERIC, SEED

class BalancedMLP(MLPClassifier):
    """Compute inverse-frequency weights inside each training fold."""
    def fit(self, X, y):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y))

def preprocess(cols):
    categorical = [col for col in cols if col not in NUMERIC]
    continuous = [col for col in NUMERIC if col in cols and col != "Mileage"]
    return ColumnTransformer([
        ("continuous", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                     StandardScaler()), continuous),
        ("odometer", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                   FunctionTransformer(np.log1p), StandardScaler()), ["Mileage"]),
        ("labels", make_pipeline(SimpleImputer(strategy="constant", fill_value="Unknown"),
                                 OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5)), categorical)
    ], sparse_threshold=1)

def candidates(regression):
    if regression:
        return [
            ("Linear regression", LinearRegression(), {"fit_intercept": [True, False]}),
            ("Decision tree", DecisionTreeRegressor(random_state=SEED), {"min_samples_leaf": [3, 10], "max_depth": [10, None]}),
            ("Random forest", RandomForestRegressor(n_estimators=100, n_jobs=1, random_state=SEED),
             {"min_samples_leaf": [1, 3], "max_features": [.65, 1.0]}),
            ("SVR", SVR(), {"C": [1., 10.], "epsilon": [.05, .15]}),
            ("MLP", MLPRegressor(early_stopping=True, max_iter=220, random_state=SEED),
             {"hidden_layer_sizes": [(48,), (64,32)], "alpha": [.001, .03]})
        ]
    return [
        ("Logistic regression", LogisticRegression(class_weight="balanced", max_iter=600, random_state=SEED), {"C": [.3, 3.]}),
        ("Decision tree", DecisionTreeClassifier(class_weight="balanced", random_state=SEED), {"min_samples_leaf": [4, 12], "max_depth": [10, None]}),
        ("Random forest", RandomForestClassifier(class_weight="balanced_subsample", n_estimators=100, n_jobs=1, random_state=SEED),
         {"min_samples_leaf": [1, 3], "max_features": ["sqrt", .45]}),
        ("SVM", SVC(class_weight="balanced"), {"C": [1., 5.], "gamma": ["scale", .08]}),
        ("MLP", BalancedMLP(max_iter=180, tol=.0005, random_state=SEED),
         {"hidden_layer_sizes": [(48,), (64,32)], "alpha": [.001, .03]})
    ]

def build(cols, estimator, params, regression):
    prefix = "model__"
    if regression:
        estimator = TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)
        prefix += "regressor__"
    return Pipeline([("prepare", preprocess(cols)), ("model", estimator)]), {prefix+k:v for k,v in params.items()}

