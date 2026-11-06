"""F4: MIDI jellemzők kinyerése.

Kimenet:
    data/processed/midi_features.parquet – dalonként egy sor

Futtatás:
    python scripts/extract_midi.py
"""

import argparse

import pandas as pd
from joblib import Parallel, delayed

from mer import config, data
from mer.features import midi


def process(song_id: str, rel_path: str) -> dict:
    return {"song_id": song_id, **midi.extract(data.load_midi(config.ROOT / rel_path))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    index = data.load_index()
    index = index[index["has_midi"]]
    rows = Parallel(n_jobs=args.n_jobs)(
        delayed(process)(row.song_id, row.midi_path) for row in index.itertuples()
    )
    features = pd.DataFrame(rows).sort_values("song_id").reset_index(drop=True)

    n_nan = int(features.isna().sum().sum())
    if len(features) != len(index) or n_nan:
        raise SystemExit(f"Hibás kimenet: {len(features)} sor, {n_nan} NaN")

    features.to_parquet(config.MIDI_FEATURES, index=False)
    print(f"{len(features)} dal, {features.shape[1] - 1} jellemző -> "
          f"{config.MIDI_FEATURES.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
