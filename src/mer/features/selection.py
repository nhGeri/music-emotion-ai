"""F4: jellemzők vizsgálata – korreláció, kiugró értékek.

A címkét nem használó szűrés (konstans és erősen korrelált oszlopok) a teljes
adaton futhat, mert nem szivárogtat címkeinformációt a tesztbe.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CORRELATION_THRESHOLD = 0.95
MIN_STD = 1e-6  # ez alatt az oszlop gyakorlatilag konstans


def correlated_columns(
    features: pd.DataFrame, threshold: float = CORRELATION_THRESHOLD
) -> dict[str, tuple[str, float]]:
    """Eldobandó oszlop → (a megtartott párja, |r|). Az előbb álló oszlop marad."""
    corr = features.corr().abs().to_numpy()
    columns = list(features.columns)
    dropped: dict[str, tuple[str, float]] = {}
    for j, column in enumerate(columns):
        for i in range(j):
            if columns[i] not in dropped and corr[i, j] >= threshold:
                dropped[column] = (columns[i], float(corr[i, j]))
                break
    return dropped


def iqr_outliers(features: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """Logikai tábla: az érték kívül esik-e a [Q1 − k·IQR, Q3 + k·IQR] tartományon."""
    q1, q3 = features.quantile(0.25), features.quantile(0.75)
    iqr = q3 - q1
    return (features < q1 - k * iqr) | (features > q3 + k * iqr)


def pca_components_for(features: pd.DataFrame, variance: float) -> int:
    """Hány főkomponens kell a megadott variancia megtartásához (skálázott adaton)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    ratios = PCA().fit(StandardScaler().fit_transform(features)).explained_variance_ratio_
    return int(np.searchsorted(np.cumsum(ratios), variance) + 1)
