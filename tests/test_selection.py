"""F4: jellemzővizsgálat tesztek."""

import json

import numpy as np
import pandas as pd
import pytest

from mer import config
from mer.features import selection


def _frame():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=200), rng.normal(size=200)
    return pd.DataFrame({"a": a, "a_copy": 2 * a + 1, "a_neg": -a, "b": b})


def test_correlated_columns_keeps_first_of_each_group():
    dropped = selection.correlated_columns(_frame())
    assert set(dropped) == {"a_copy", "a_neg"}
    assert dropped["a_copy"][0] == "a"


def test_iqr_outliers_flags_extreme_value():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 100.0]})
    assert selection.iqr_outliers(frame)["x"].tolist() == [False, False, False, False, True]


def test_pca_components_for_redundant_data():
    frame = _frame()
    assert selection.pca_components_for(frame, 0.95) == 2


@pytest.mark.skipif(not config.DROPPED_FEATURES_JSON.exists(), reason="az elemzés még nem futott")
def test_dead_embedding_dimensions_are_dropped():
    dropped = json.loads(config.DROPPED_FEATURES_JSON.read_text(encoding="utf-8"))
    assert set(dropped["lyrics"]) == {"emb_127", "emb_223", "emb_319"}
