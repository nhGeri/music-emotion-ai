"""Dallam-, hangnem-, ritmus- és dinamikajellemzők minden klipre.

Kimenet:
    data/processed/melodic_features.parquet

Futtatás:
    python scripts/extract_melodic.py
"""

import time

import pandas as pd
from joblib import Parallel, delayed

from mer import config, data
from mer.features import audio, melodic


def _one(song_id: str, path) -> dict:
    return {"song_id": song_id, **melodic.extract(audio.load_audio(path))}


def main() -> None:
    index = data.load_index()
    index = index[index["has_audio"]]
    start = time.perf_counter()
    rows = Parallel(n_jobs=-1, verbose=5)(
        delayed(_one)(row.song_id, config.ROOT / row.audio_path) for row in index.itertuples()
    )
    frame = pd.DataFrame(rows)
    frame.to_parquet(config.MELODIC_FEATURES, index=False)
    print(f"{len(frame)} dal, {frame.shape[1] - 1} jellemző, {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
