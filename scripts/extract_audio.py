"""F2: kézi jellemzők és log-Mel spektrogramok kinyerése minden audio klipből.

Kimenet:
    data/processed/audio_features.parquet – dalonként egy sor
    data/processed/mels/<song_id>.npy     – (128, 1292) float16 spektrogram

Futtatás:
    python scripts/extract_audio.py
"""

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from mer import config, data
from mer.features import audio


def process(song_id: str, rel_path: str) -> dict:
    features, mel = audio.analyze(audio.load_audio(config.ROOT / rel_path))
    np.save(config.MELS_DIR / f"{song_id}.npy", mel)
    return {"song_id": song_id, **features}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    index = data.load_index()
    index = index[index["has_audio"]]
    config.MELS_DIR.mkdir(parents=True, exist_ok=True)

    rows = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(process)(row.song_id, row.audio_path) for row in index.itertuples()
    )
    features = pd.DataFrame(rows).sort_values("song_id").reset_index(drop=True)

    n_nan = int(features.isna().sum().sum())
    if len(features) != len(index) or n_nan:
        raise SystemExit(f"Hibás kimenet: {len(features)} sor, {n_nan} NaN")

    features.to_parquet(config.AUDIO_FEATURES, index=False)
    print(f"{len(features)} dal, {features.shape[1] - 1} jellemző -> "
          f"{config.AUDIO_FEATURES.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
