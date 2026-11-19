"""Késői fúzió tesztek."""

import numpy as np
import pandas as pd
import pytest

from mer import fusion

COLUMNS = ["p1", "p2"]


def _frame(rows):
    return pd.DataFrame(rows.values(), index=list(rows), columns=COLUMNS)


def test_average_of_two_sources():
    fused = fusion.late_fusion([_frame({"001": [0.8, 0.2]}), _frame({"001": [0.4, 0.6]})])
    assert fused.loc["001"].tolist() == pytest.approx([0.6, 0.4])


def test_missing_source_is_left_out_of_the_average():
    audio = _frame({"001": [0.8, 0.2], "002": [0.3, 0.7]})
    lyrics = _frame({"001": [0.4, 0.6]})
    fused = fusion.late_fusion([audio, lyrics])
    assert fused.loc["002"].tolist() == pytest.approx([0.3, 0.7])
    assert np.allclose(fused.sum(axis=1), 1)


def test_two_weak_opinions_can_outvote_one_strong_source():
    fused = fusion.late_fusion([
        _frame({"001": [0.9, 0.1]}), _frame({"001": [0.2, 0.8]}), _frame({"001": [0.2, 0.8]}),
    ])
    assert fused.loc["001"].idxmax() == "p2"


def test_weighted_fusion_renormalises_missing_source():
    audio = _frame({"001": [0.8, 0.2], "002": [0.6, 0.4]})
    lyrics = _frame({"001": [0.0, 1.0]})
    fused = fusion.weighted_fusion({"audio": audio, "lyrics": lyrics}, {"audio": 0.25, "lyrics": 0.75})
    assert fused.loc["001"].tolist() == pytest.approx([0.2, 0.8])
    assert fused.loc["002"].tolist() == pytest.approx([0.6, 0.4])


def test_weight_grid_sums_to_one():
    grid = fusion.weight_grid(["a", "b", "c"])
    assert len(grid) == 66
    assert all(sum(w.values()) == pytest.approx(1) for w in grid)


def test_choose_weights_prefers_informative_source():
    labels = pd.Series([1, 2, 1, 2], index=["001", "002", "003", "004"])
    good = _frame({"001": [0.9, 0.1], "002": [0.1, 0.9], "003": [0.8, 0.2], "004": [0.2, 0.8]})
    bad = _frame({"001": [0.1, 0.9], "002": [0.9, 0.1], "003": [0.2, 0.8], "004": [0.8, 0.2]})
    weights = fusion.choose_weights({"good": good, "bad": bad}, labels)
    assert weights["good"] > weights["bad"]


def test_stacking_marks_missing_modality():
    audio = _frame({"001": [0.8, 0.2], "002": [0.3, 0.7]})
    lyrics = _frame({"001": [0.4, 0.6]})
    features = fusion.stacking_features({"audio": audio, "lyrics": lyrics}, ["001", "002"])
    assert features.shape == (2, 6)
    assert features[1, 5] == 0.0 and features[0, 5] == 1.0
