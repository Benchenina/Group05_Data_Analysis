"""Model definitions and leakage-safe preprocessing pipelines (fitted inside each fold)."""
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from common import *

SCALE_SENSITIVE = ["logreg", "knn", "svm", "mlp", "stacking"]
FAMILY = {"dummy_majority": "baseline", "dummy_stratified": "baseline", "naive_bayes": "baseline",
          "decision_tree": "tree", "logreg": "linear", "knn": "neighbors", "svm": "kernel",
          "random_forest": "ensemble", "extra_trees": "ensemble", "xgboost": "boosting",
          "lightgbm": "boosting", "mlp": "neural", "stacking": "meta"}

def make_model(name):
    rf = lambda: RandomForestClassifier(100, random_state=SEED, n_jobs=1)
    xgb = lambda: XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=SEED, n_jobs=1)
    lr = lambda: LogisticRegression(C=1.0, max_iter=1000)
    return {
        "dummy_majority": lambda: DummyClassifier(strategy="most_frequent"),
        "dummy_stratified": lambda: DummyClassifier(strategy="stratified", random_state=SEED),
        "naive_bayes": GaussianNB,
        "decision_tree": lambda: DecisionTreeClassifier(random_state=SEED),
        "logreg": lr,
        "knn": lambda: KNeighborsClassifier(5),
        "svm": lambda: SVC(C=1.0, gamma="scale", probability=True, random_state=SEED, cache_size=1000),
        "random_forest": rf,
        "extra_trees": lambda: ExtraTreesClassifier(100, random_state=SEED, n_jobs=1),
        "xgboost": xgb,
        "lightgbm": lambda: LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=31, reg_lambda=1,
                                           random_state=SEED, n_jobs=1, verbose=-1),
        "mlp": lambda: MLPClassifier((100,), max_iter=200, early_stopping=True, random_state=SEED),
        "stacking": lambda: StackingClassifier([("lr", lr()), ("rf", rf()), ("xgb", xgb())], final_estimator=lr(),
                                               cv=StratifiedKFold(3, shuffle=True, random_state=SEED)),
    }[name]()

def make_pipeline(name, columns, scaler=None, clip=False):
    cats = [c for c in columns if c in CATEG]
    nums = [c for c in columns if c not in CATEG]
    steps = [("impute", SimpleImputer(strategy="median"))]
    if clip: steps.append(("clip", QuantileClipper()))
    if scaler: steps.append(("scale", {"standard": StandardScaler, "robust": RobustScaler}[scaler]()))
    pre = ColumnTransformer([("num", Pipeline(steps), nums),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats)])
    return Pipeline([("pre", pre), ("model", make_model(name))])

def experiments():
    """(model, config, pipeline options). One component changes at a time relative to the model's base."""
    out = []
    for m in FAMILY:
        out.append((m, "C1_basic", {}))
        if m.startswith("dummy"): continue
        base = {}
        if m in SCALE_SENSITIVE:
            out += [(m, "C3_standard", {"scaler": "standard"}), (m, "C3_robust", {"scaler": "robust"})]
            base = {"scaler": "standard"}
        if m != "stacking":
            out += [(m, "C4_clipping", {**base, "clip": True}), (m, "C5_features", {**base, "features": True})]
        else:
            out.append((m, "C5_features", {**base, "features": True}))
    for m in ["decision_tree", "logreg", "random_forest", "xgboost"]:   # leakage sensitivity
        out.append((m, "S1_no_rule_vars", {"drop_rule": True, **({"scaler": "standard"} if m == "logreg" else {})}))
    return out
