"""A MiniLM finomhangolása a dalszövegeken, a rögzített foldokon mérve.

Kimenet: sorok a reports/results.csv-ben (lyrics / finetune) és
data/processed/predictions/lyrics_finetune.parquet

Futtatás:
    python scripts/finetune_lyrics.py
"""

import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # a modell már a gyorsítótárban van

from mer import config, data, evaluate  # noqa: E402
from mer.models import text_finetune  # noqa: E402


def main() -> None:
    splits = data.load_splits().set_index("song_id")
    index = data.load_index().set_index("song_id")
    ids = data.load_features("lyrics").index
    texts = [data.read_text(config.ROOT / index.loc[i, "lyrics_path"]) for i in ids]
    songs = splits.loc[ids]
    y = songs["cluster"].to_numpy() - 1
    folds = songs["fold"].to_numpy()
    common = set(splits.index[splits["has_lyrics"] & splits["has_midi"]])

    rows, parts = [], []
    for k in sorted(set(folds)):
        train, test = np.where(folds != k)[0], np.where(folds == k)[0]
        start = time.perf_counter()
        model = text_finetune.fit([texts[i] for i in train], y[train], seed=config.SEED + int(k))
        proba = text_finetune.predict_proba(model, [texts[i] for i in test])
        shared = ids[test].isin(common)
        rows.append({
            "fold": int(k), "n_train": len(train), "n_test": len(test),
            **evaluate.metrics(y[test], proba),
            "best_params": f"rögzített: {text_finetune.EPOCHS} epoch, lr {text_finetune.ENCODER_LR}",
            "seconds": round(time.perf_counter() - start, 2),
            "macro_f1_common": f1_score(y[test][shared], proba[shared].argmax(axis=1), average="macro"),
        })
        parts.append(pd.DataFrame(proba, index=ids[test], columns=evaluate.PROBA_COLUMNS).assign(fold=int(k)))
        print(f"fold {k}: macro-F1 {rows[-1]['macro_f1']:.3f} ({rows[-1]['seconds']:.0f} s)", flush=True)
        del model

    evaluate.save_results(rows, "lyrics", "finetune")
    pd.concat(parts).sort_index().to_parquet(config.PREDICTIONS_DIR / "lyrics_finetune.parquet")
    f1 = pd.Series([r["macro_f1"] for r in rows])
    print(f"lyrics finetune macro-F1 {f1.mean():.3f} ± {f1.std():.3f}")


if __name__ == "__main__":
    main()
