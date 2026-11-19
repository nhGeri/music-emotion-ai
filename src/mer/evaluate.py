"""Keresztvalidáció és metrikák. A klasztereket belül 0–4 címkék jelölik."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from mer import config
from mer.models import classical

LABELS = list(range(config.N_CLASSES))
INNER_FOLDS = 3
PROBA_COLUMNS = [f"p{c}" for c in config.CLUSTERS]


def metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """A jóslat a legnagyobb valószínűségű klaszter, ahogy a fúziónál is."""
    y_pred = proba.argmax(axis=1)
    per_class = {"zero_division": 0, "labels": LABELS, "average": None}
    result = {
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "top2_accuracy": top_k_accuracy_score(y_true, proba, k=2, labels=LABELS),
        "roc_auc": roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=LABELS),
    }
    precision = precision_score(y_true, y_pred, **per_class)
    recall = recall_score(y_true, y_pred, **per_class)
    for cluster, p, r in zip(config.CLUSTERS, precision, recall):
        result[f"precision_k{cluster}"] = p
        result[f"recall_k{cluster}"] = r
    return result


def fit_fold(model: str, x, y, groups, seed: int = config.SEED) -> GridSearchCV:
    """Beállítás-keresés csak a tanító részen; a belső felosztás is tartja a csoportokat."""
    inner = StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
    search = GridSearchCV(
        classical.build(model, seed), classical.GRIDS[model],
        scoring="f1_macro", cv=inner, n_jobs=-1,
    )
    return search.fit(x, y, groups=groups)


def cross_validate(
    features: pd.DataFrame, splits: pd.DataFrame, model: str, common: set[str] | None = None
) -> tuple[list[dict], pd.DataFrame]:
    """Fold-eredmények és a tesztdalokra adott valószínűségek.

    `common`: a közös részhalmaz. Ezen külön is mérünk, hogy a modalitások
    ugyanazokon a dalokon legyenek összehasonlíthatók.
    """
    songs = splits.set_index("song_id").loc[features.index]
    x = features.to_numpy()
    y = songs["cluster"].to_numpy() - 1
    groups = songs["group"].to_numpy()
    folds = songs["fold"].to_numpy()

    rows, parts = [], []
    for fold in sorted(set(folds)):
        train, test = folds != fold, folds == fold
        start = time.perf_counter()
        # Körönként más seed: a dalok klaszter szerint rendezettek, ezért az azonos
        # véletlen sorozat mind az 5 körben ugyanúgy találná el a vak tippelést
        search = fit_fold(model, x[train], y[train], groups[train], seed=config.SEED + int(fold))
        proba = search.predict_proba(x[test])
        row = {
            "fold": int(fold),
            "n_train": int(train.sum()),
            "n_test": int(test.sum()),
            **metrics(y[test], proba),
            "best_params": str(search.best_params_),
            "seconds": round(time.perf_counter() - start, 2),
        }
        ids = features.index[test]
        if common is not None:
            shared = ids.isin(common)
            row["macro_f1_common"] = f1_score(
                y[test][shared], proba[shared].argmax(axis=1),
                labels=LABELS, average="macro", zero_division=0,
            )
        rows.append(row)
        parts.append(pd.DataFrame(proba, index=ids, columns=PROBA_COLUMNS).assign(fold=int(fold)))
    return rows, pd.concat(parts).sort_index()


def save_results(rows: list[dict], modality: str, model: str) -> None:
    """A modalitás + modell korábbi sorait lecseréli, a többit megtartja."""
    new = pd.DataFrame(rows).assign(modality=modality, model=model)
    if config.RESULTS_CSV.exists():
        old = pd.read_csv(config.RESULTS_CSV)
        old = old[~((old["modality"] == modality) & (old["model"] == model))]
        new = pd.concat([old, new], ignore_index=True)
    first = ["modality", "model", "fold"]
    new = new[first + [c for c in new.columns if c not in first]]
    new.to_csv(config.RESULTS_CSV, index=False)
