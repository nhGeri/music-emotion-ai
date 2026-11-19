"""F8: a spektrogramos CNN mérése a rögzített foldokon.

Kimenet: sorok a reports/results.csv-ben (audio / cnn),
data/processed/predictions/audio_cnn.parquet és
reports/figures/07_cnn_tanulasi_gorbek.png

Futtatás:
    python scripts/train_cnn.py
"""

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from mer import config, data, evaluate
from mer.models import cnn


def plot_history(histories: list[list[dict]]) -> None:
    """Foldonként a tanító veszteség és a validációs macro-F1 epochonként."""
    fig, (loss_ax, f1_ax) = plt.subplots(1, 2, figsize=(11, 3.6))
    for fold, history in enumerate(histories):
        frame = pd.DataFrame(history)
        loss_ax.plot(frame["epoch"], frame["train_loss"], color="#2a78d6", alpha=0.35 + 0.13 * fold, linewidth=1.5)
        f1_ax.plot(frame["epoch"], frame["val_f1"], color="#2a78d6", alpha=0.35 + 0.13 * fold, linewidth=1.5)
    loss_ax.set_title("Tanító veszteség (foldonként egy vonal)", loc="left")
    f1_ax.set_title("Validációs macro-F1", loc="left")
    for ax in (loss_ax, f1_ax):
        ax.set_xlabel("Epoch")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e1e0d9", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "07_cnn_tanulasi_gorbek.png", dpi=150)


def main() -> None:
    splits = data.load_splits().set_index("song_id")
    index = data.load_index().set_index("song_id")
    ids = splits.index
    mels = [cnn.normalise(np.load(config.MELS_DIR / f"{i}.npy")) for i in ids]
    lengths = np.array([cnn.real_frames(d) for d in index.loc[ids, "audio_duration"]])
    y = splits["cluster"].to_numpy() - 1
    groups = splits["group"].to_numpy()
    folds = splits["fold"].to_numpy()
    common = set(ids[splits["has_lyrics"] & splits["has_midi"]])

    rows, parts, histories = [], [], []
    for k in sorted(set(folds)):
        train, test = np.where(folds != k)[0], np.where(folds == k)[0]
        start = time.perf_counter()
        model, info = cnn.fit(
            [mels[i] for i in train], lengths[train], y[train], groups[train], seed=config.SEED + int(k)
        )
        histories.append(info.pop("history"))
        proba = cnn.predict_proba(model, [mels[i] for i in test], lengths[test])
        shared = ids[test].isin(common)
        rows.append({
            "fold": int(k), "n_train": len(train), "n_test": len(test),
            **evaluate.metrics(y[test], proba),
            "best_params": str(info),
            "seconds": round(time.perf_counter() - start, 2),
            "macro_f1_common": f1_score(y[test][shared], proba[shared].argmax(axis=1), average="macro"),
        })
        parts.append(pd.DataFrame(proba, index=ids[test], columns=evaluate.PROBA_COLUMNS).assign(fold=int(k)))
        print(f"fold {k}: macro-F1 {rows[-1]['macro_f1']:.3f} {info} ({rows[-1]['seconds']:.0f} s)", flush=True)

    plot_history(histories)
    evaluate.save_results(rows, "audio", "cnn")
    pd.concat(parts).sort_index().to_parquet(config.PREDICTIONS_DIR / "audio_cnn.parquet")
    f1 = pd.Series([r["macro_f1"] for r in rows])
    print(f"audio cnn macro-F1 {f1.mean():.3f} ± {f1.std():.3f}")


if __name__ == "__main__":
    main()
