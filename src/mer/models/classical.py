"""F6: klasszikus modellek és a kipróbált beállításaik.

Minden modell `Pipeline`, így a skálázás mindig csak a tanító adaton illeszkedik.
A `dummy` nem tanul semmit a jellemzőkből, a vakon tippelés szintjét méri.
"""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from mer import config
from mer.models.mlp import MLPClassifier

GRIDS = {
    "dummy": {},
    "logreg": {"clf__C": [0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]},
    "knn": {"clf__n_neighbors": [5, 11, 21, 31, 51], "clf__weights": ["uniform", "distance"]},
    "svm": {"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", 0.0001, 0.001, 0.01]},
    "rf": {
        "clf__max_features": ["sqrt", 0.3],
        "clf__min_samples_leaf": [1, 3, 5],
    },
    "xgb": {
        "clf__learning_rate": [0.03, 0.1],
        "clf__max_depth": [3, 5],
        "clf__reg_lambda": [1.0, 5.0],
    },
    "mlp": {
        "clf__hidden": [64, 256],
        "clf__dropout": [0.3, 0.6],
        "clf__weight_decay": [1e-3, 1e-1],
        "clf__loss": ["ce", "focal"],
    },
}
MODELS = tuple(GRIDS)


def _classifier(name: str, seed: int):
    if name == "dummy":
        return DummyClassifier(strategy="stratified", random_state=seed)
    if name == "logreg":
        return LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)
    if name == "knn":
        return KNeighborsClassifier()
    if name == "svm":  # Gauss (RBF) kernel; a fúzióhoz valószínűségek kellenek
        return SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=1, random_state=seed
        )
    if name == "xgb":
        return XGBClassifier(
            n_estimators=300, subsample=0.8, colsample_bytree=0.5, tree_method="hist",
            eval_metric="mlogloss", n_jobs=1, random_state=seed,
        )
    if name == "mlp":
        return MLPClassifier(random_state=seed)
    raise ValueError(f"Ismeretlen modell: {name}")


def build(name: str, seed: int = config.SEED) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("clf", _classifier(name, seed))])
