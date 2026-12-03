"""Regularizáció és túltanulás: tanító és teszt macro-F1 a regularizáció erőssége szerint.

A tananyag (bias/variance, regularizáció) szerinti ábra: balra erős
regularizáció (egyszerű modell, alultanulás), jobbra gyenge (bonyolult modell,
túltanulás). A legjobb pont ott van, ahol a teszt görbe a legmagasabb, nem ott,
ahol a tanító és a teszt eredmény a legközelebb van egymáshoz.

Kimenet: reports/figures/11_regularizacio.png

Futtatás:
    python scripts/validation_curves.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from mer import config, data  # noqa: E402
from mer.models import classical  # noqa: E402

CASES = [
    ("ast", "svm", "clf__C", [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100], {"clf__gamma": "scale"}, "Audio (AST), SVM: C"),
    ("lyrics", "logreg", "clf__C", [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10], {}, "Dalszöveg, log. regresszió: C"),
    ("midi", "rf", "clf__min_samples_leaf", [40, 20, 10, 5, 3, 1], {}, "MIDI, Random Forest: min. levélméret"),
]


def curve(source, model, param, values, fixed):
    features = data.load_features(source)
    splits = data.load_splits().set_index("song_id").loc[features.index]
    x, y, folds = features.to_numpy(), splits["cluster"].to_numpy() - 1, splits["fold"].to_numpy()
    train_scores, test_scores = [], []
    for value in values:
        tr, te = [], []
        for k in range(config.N_FOLDS):
            fit = classical.build(model, config.SEED + k).set_params(**fixed, **{param: value})
            fit.fit(x[folds != k], y[folds != k])
            tr.append(f1_score(y[folds != k], fit.predict(x[folds != k]), average="macro"))
            te.append(f1_score(y[folds == k], fit.predict(x[folds == k]), average="macro"))
        train_scores.append(np.mean(tr))
        test_scores.append(np.mean(te))
        print(f"{source} {model} {param}={value}: tanító {train_scores[-1]:.3f}, teszt {test_scores[-1]:.3f}", flush=True)
    return np.array(train_scores), np.array(test_scores)


def main() -> None:
    fig, axes = plt.subplots(1, len(CASES), figsize=(15, 4))
    for ax, (source, model, param, values, fixed, title) in zip(axes, CASES):
        train, test = curve(source, model, param, values, fixed)
        positions = np.arange(len(values))
        ax.plot(positions, train, color="#9ec2ea", linewidth=2, marker="o", markersize=5, label="Tanító adat")
        ax.plot(positions, test, color="#2a78d6", linewidth=2, marker="o", markersize=5, label="Teszt (új dalok)")
        best = int(np.argmax(test))
        ax.annotate(f"legjobb teszt: {test[best]:.3f}", (best, test[best]), textcoords="offset points",
                    xytext=(0, -16), ha="center", fontsize=8, color="#0b0b0b")
        ax.set_xticks(positions, [str(v) for v in values], fontsize=8)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("← erősebb regularizáció      gyengébb →", fontsize=8, color="#52514e")
        ax.set_ylim(0, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e1e0d9", linewidth=0.6)
    axes[0].set_ylabel("Macro-F1")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "11_regularizacio.png", dpi=150)


if __name__ == "__main__":
    main()
