"""F6: modellek, metrikák és keresztvalidáció tesztek szintetikus adaton."""

import numpy as np
import pandas as pd
import pytest

from mer import config, data, evaluate
from mer.models import classical


def _dataset(n_per_class=20, informative=True):
    """Öt jól elkülönülő klaszter; minden előadónak két dala van."""
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(config.N_CLASSES), n_per_class)
    x = rng.normal(size=(len(y), 6))
    if informative:
        x[np.arange(len(y)), y] += 6
    ids = [f"{i:03d}" for i in range(len(y))]
    groups = np.arange(len(y)) // 2
    splits = pd.DataFrame({
        "song_id": ids,
        "cluster": y + 1,
        "group": groups,
        "fold": groups % config.N_FOLDS,
    })
    return pd.DataFrame(x, index=pd.Index(ids, name="song_id")), splits


def test_metrics_perfect_prediction():
    y = np.array([0, 1, 2, 3, 4])
    result = evaluate.metrics(y, np.eye(config.N_CLASSES))
    assert result["macro_f1"] == 1.0
    assert result["accuracy"] == 1.0
    assert result["top2_accuracy"] == 1.0
    assert result["roc_auc"] == 1.0
    assert result["recall_k3"] == 1.0


def test_top2_counts_second_guess():
    proba = np.array([
        [0.5, 0.3, 0.1, 0.05, 0.05],  # a helyes klaszter a második tipp
        [0.5, 0.3, 0.1, 0.05, 0.05],  # a helyes klaszter a harmadik tipp
        [0.1, 0.1, 0.6, 0.1, 0.1],
        [0.1, 0.1, 0.1, 0.6, 0.1],
        [0.1, 0.1, 0.1, 0.1, 0.6],
    ])
    result = evaluate.metrics(np.array([1, 2, 2, 3, 4]), proba)
    assert result["accuracy"] == pytest.approx(3 / 5)
    assert result["top2_accuracy"] == pytest.approx(4 / 5)


@pytest.mark.parametrize("name", classical.MODELS)
def test_every_model_gives_probabilities(name):
    features, splits = _dataset()
    model = classical.build(name).fit(features.to_numpy(), splits["cluster"].to_numpy() - 1)
    proba = model.predict_proba(features.to_numpy()[:3])
    assert proba.shape == (3, config.N_CLASSES)
    assert np.allclose(proba.sum(axis=1), 1)


def test_cross_validate_learns_separable_data():
    features, splits = _dataset()
    rows, proba = evaluate.cross_validate(features, splits, "logreg")
    assert len(rows) == config.N_FOLDS
    assert np.mean([r["macro_f1"] for r in rows]) > 0.9
    assert sorted(proba.index) == sorted(features.index)  # minden dal pontosan egyszer teszt


def test_noise_stays_near_chance():
    features, splits = _dataset(n_per_class=40, informative=False)
    rows, _ = evaluate.cross_validate(features, splits, "logreg")
    assert np.mean([r["accuracy"] for r in rows]) < 0.35


def test_blind_guess_stays_near_chance_on_sorted_labels():
    features, splits = _dataset(n_per_class=100)
    rows, _ = evaluate.cross_validate(features, splits, "dummy")
    assert 0.14 < np.mean([r["macro_f1"] for r in rows]) < 0.26


def test_inner_search_keeps_groups_together(monkeypatch):
    features, splits = _dataset()
    seen = []
    real_split = evaluate.StratifiedGroupKFold.split

    def spy(self, x, y=None, groups=None):
        for train, test in real_split(self, x, y, groups):
            seen.append(set(groups[train]) & set(groups[test]))
            yield train, test

    monkeypatch.setattr(evaluate.StratifiedGroupKFold, "split", spy)
    evaluate.fit_fold("logreg", features.to_numpy(), splits["cluster"].to_numpy() - 1, splits["group"].to_numpy())
    assert seen and not any(seen)


def test_common_subset_is_scored_separately():
    features, splits = _dataset()
    rows, _ = evaluate.cross_validate(features, splits, "logreg", common=set(features.index[::2]))
    assert all("macro_f1_common" in row for row in rows)


@pytest.mark.skipif(not config.SPLITS_CSV.exists(), reason="a splitek még nem készültek el")
@pytest.mark.parametrize("modality, rows, columns", [("audio", 892, 140), ("lyrics", 753, 381), ("midi", 193, 39)])
def test_load_features_uses_kept_songs_and_columns(modality, rows, columns):
    features = data.load_features(modality)
    assert features.shape == (rows, columns)
    assert not features.isna().any().any()


def test_focal_loss_with_zero_gamma_equals_weighted_cross_entropy():
    import torch
    from mer.models.mlp import focal_loss

    logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 0.2, 0.3]])
    target = torch.tensor([0, 2])
    weight = torch.ones(3)
    expected = torch.nn.functional.cross_entropy(logits, target)
    assert focal_loss(logits, target, weight, gamma=0.0).item() == pytest.approx(expected.item())


def test_focal_loss_downweights_easy_examples():
    import torch
    from mer.models.mlp import focal_loss

    easy = torch.tensor([[5.0, 0.0]])
    target = torch.tensor([0])
    weight = torch.ones(2)
    assert focal_loss(easy, target, weight, gamma=2.0) < focal_loss(easy, target, weight, gamma=0.0)


def test_ast_windows_drop_short_tail():
    from mer.features import ast

    y = np.zeros(int(23 * ast.SAMPLE_RATE))
    assert [len(w) / ast.SAMPLE_RATE for w in ast.windows(y)] == [10.0, 10.0]
    assert len(ast.windows(np.zeros(int(3 * ast.SAMPLE_RATE)))) == 1  # nagyon rövid klip: egy ablak


@pytest.mark.skipif(not config.AST_EMBEDDINGS.exists(), reason="az AST kinyerés még nem futott")
def test_ast_features_are_complete():
    features = data.load_features("ast")
    assert features.shape == (892, 768)
    assert np.isfinite(features.to_numpy()).all()
