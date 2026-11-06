"""F1 – saját mérés: saját dalokból 30 s-os klipek és címkézőlap készítése.

1) Klipek kivágása és üres címkézőlap:
    python scripts/prepare_own.py clips "C:/Users/.../Zenék" [--start 45]

   Minden hangfájlból (mp3/wav/flac/m4a/ogg) egy 30 s-os, mono, 22 050 Hz-es WAV
   készül a data/own/audio/ mappába (alapból a dal közepéről), és a
   data/own/labels.csv-be új sor kerül. Már felvett fájlt nem dolgoz fel újra.

2) A címkézők (2–3 ember, egymástól függetlenül) a rater_1..rater_3
   oszlopokba írják a klaszter számát (1–5) – lásd docs/sajat_adat.md.

3) Végleges címke többségi szavazással:
    python scripts/prepare_own.py finalize
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mer import config

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
RATERS = ["rater_1", "rater_2", "rater_3"]
COLUMNS = ["song_id", "source_file", "artist", "title", "start_s", *RATERS, "cluster", "agreement"]
OWN_AUDIO_DIR = config.OWN_DIR / "audio"


def _load_labels() -> pd.DataFrame:
    if config.OWN_LABELS_CSV.exists():
        return pd.read_csv(config.OWN_LABELS_CSV, dtype={"song_id": str})
    return pd.DataFrame(columns=COLUMNS)


def _guess_artist_title(stem: str) -> tuple[str, str]:
    if " - " in stem:
        artist, title = stem.split(" - ", 1)
        return artist.strip(), title.strip()
    return "", stem.strip()


def make_clips(source: Path, start: float | None) -> None:
    import librosa
    import soundfile as sf

    labels = _load_labels()
    done = set(labels["source_file"])
    OWN_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    next_id = len(labels) + 1
    new_rows = []

    for path in sorted(p for p in source.iterdir() if p.suffix.lower() in AUDIO_EXTS):
        if path.name in done:
            continue
        total = librosa.get_duration(path=path)
        if total < config.CLIP_SECONDS:
            print(f"kihagyva (rövidebb 30 s-nál): {path.name}")
            continue
        offset = start if start is not None else (total - config.CLIP_SECONDS) / 2
        offset = float(np.clip(offset, 0, total - config.CLIP_SECONDS))
        y, _ = librosa.load(path, sr=config.SAMPLE_RATE, mono=True,
                            offset=offset, duration=config.CLIP_SECONDS)
        song_id = f"own_{next_id:03d}"
        sf.write(OWN_AUDIO_DIR / f"{song_id}.wav", y, config.SAMPLE_RATE, subtype="PCM_16")
        artist, title = _guess_artist_title(path.stem)
        new_rows.append({"song_id": song_id, "source_file": path.name, "artist": artist,
                         "title": title, "start_s": round(offset, 1)})
        print(f"{song_id}: {path.name} ({offset:.0f}–{offset + config.CLIP_SECONDS:.0f} s)")
        next_id += 1

    if new_rows:
        labels = pd.concat([labels, pd.DataFrame(new_rows)], ignore_index=True)[COLUMNS]
        labels.to_csv(config.OWN_LABELS_CSV, index=False)
    print(f"{len(new_rows)} új klip, összesen {len(labels)} -> {config.OWN_LABELS_CSV.relative_to(config.ROOT)}")


def finalize() -> None:
    labels = _load_labels()
    votes = labels[RATERS].apply(pd.to_numeric, errors="coerce")
    if ((votes < 1) | (votes > config.N_CLASSES)).any().any():
        sys.exit("A rater oszlopokban csak 1–5 szerepelhet.")

    def majority(row: pd.Series) -> tuple[float, float]:
        counts = row.dropna().value_counts()
        if counts.empty or (len(counts) > 1 and counts.iloc[0] == counts.iloc[1]):
            return np.nan, counts.iloc[0] / counts.sum() if not counts.empty else np.nan
        return counts.index[0], counts.iloc[0] / counts.sum()

    result = votes.apply(majority, axis=1, result_type="expand")
    labels[RATERS] = votes.astype("Int64")
    labels["cluster"] = result[0].astype("Int64")
    labels["agreement"] = result[1].round(2)
    labels.to_csv(config.OWN_LABELS_CSV, index=False)

    undecided = labels["cluster"].isna().sum()
    print(f"{len(labels) - undecided} címkézett dal, {undecided} döntetlen/hiányzó")
    print(labels["cluster"].value_counts().sort_index().to_string())
    print(f"Átlagos egyetértés: {labels['agreement'].mean():.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    clips = sub.add_parser("clips", help="30 s-os klipek kivágása egy mappából")
    clips.add_argument("source", type=Path)
    clips.add_argument("--start", type=float, default=None, help="kezdőpont mp-ben (alap: a dal közepe)")
    sub.add_parser("finalize", help="többségi szavazás a rater oszlopokból")
    args = parser.parse_args()

    if args.cmd == "clips":
        make_clips(args.source, args.start)
    else:
        finalize()


if __name__ == "__main__":
    main()
