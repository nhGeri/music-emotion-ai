"""Késői fúzió: a modalitások valószínűségeinek kombinálása.

Ha egy dalhoz hiányzik egy modalitás, a kombináció csak a meglévőkből számol,
így a rendszer a csak hanggal rendelkező dalokra is ad eredményt.

A tanítható változatok (súlyok, stacking) mindig csak a tanító foldok
jóslataiból tanulnak, a teszt fold címkéit nem látják.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from mer import config

WEIGHT_STEP = 0.1


def late_fusion(predictions: list[pd.DataFrame]) -> pd.DataFrame:
    """Dalonkénti átlag a meglévő jóslatokból; a sorok összege 1 marad."""
    stacked = pd.concat(predictions)
    return stacked.groupby(level=0).mean()


def weighted_fusion(predictions: dict[str, pd.DataFrame], weights: dict[str, float]) -> pd.DataFrame:
    """Súlyozott átlag; egy dalnál csak a meglévő modalitások súlyai számítanak."""
    index = sorted(set().union(*(p.index for p in predictions.values())))
    columns = next(iter(predictions.values())).columns
    total = pd.DataFrame(0.0, index=index, columns=columns)
    weight_sum = pd.Series(0.0, index=index)
    for name, proba in predictions.items():
        total.loc[proba.index] += weights[name] * proba
        weight_sum.loc[proba.index] += weights[name]
    # Ha egy dalnál minden meglévő forrás súlya 0, egyenlő súllyal számolunk
    missing = weight_sum == 0
    if missing.any():
        fallback = late_fusion([p[p.index.isin(index)] for p in predictions.values()])
        total.loc[missing] = fallback.loc[missing[missing].index]
        weight_sum.loc[missing] = 1.0
    return total.div(weight_sum, axis=0)


def weight_grid(names: list[str], step: float = WEIGHT_STEP) -> list[dict[str, float]]:
    """Az összes 1-re összegződő súlykombináció a megadott lépésközzel."""
    n = round(1 / step)
    grid = []
    for parts in itertools.product(range(n + 1), repeat=len(names)):
        if sum(parts) == n:
            grid.append({name: p * step for name, p in zip(names, parts)})
    return grid


def _macro_f1(proba: pd.DataFrame, labels: pd.Series) -> float:
    y = labels.loc[proba.index].to_numpy() - 1
    return f1_score(y, proba.to_numpy().argmax(axis=1), average="macro")


def choose_weights(predictions: dict[str, pd.DataFrame], labels: pd.Series) -> dict[str, float]:
    """A tanító dalokon legjobb macro-F1-et adó súlyok."""
    candidates = weight_grid(list(predictions))
    scores = [_macro_f1(weighted_fusion(predictions, w), labels) for w in candidates]
    return candidates[int(np.argmax(scores))]


def stacking_features(predictions: dict[str, pd.DataFrame], index) -> np.ndarray:
    """Modalitásonként 5 valószínűség és egy jelző, hogy a modalitás megvan-e.
    Hiányzó modalitásnál egyenletes eloszlás áll a valószínűségek helyén."""
    blocks = []
    for proba in predictions.values():
        present = pd.Index(index).isin(proba.index)
        values = proba.reindex(index).fillna(1 / config.N_CLASSES).to_numpy()
        blocks += [values, present[:, None].astype(float)]
    return np.hstack(blocks)


def stacking(
    predictions: dict[str, pd.DataFrame], labels: pd.Series, train, test, seed: int = config.SEED
) -> pd.DataFrame:
    """Logisztikus regresszió a modalitások valószínűségein: megtanulja, mikor
    melyik forrásnak higgyen. Csak a `train` dalok címkéiből tanul."""
    model = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced", random_state=seed)
    model.fit(stacking_features(predictions, train), labels.loc[train].to_numpy() - 1)
    columns = next(iter(predictions.values())).columns
    return pd.DataFrame(model.predict_proba(stacking_features(predictions, test)), index=test, columns=columns)
