"""Whisper-átirat minden klipről (alapból small modell, beam 1; --size-zal más méret).

Kimenet:
    data/processed/whisper_transcripts.parquet – song_id, text, language,
    language_probability, translated, words, has_lyrics, seconds
    (más modellméretnél: whisper_transcripts_<méret>.parquet)

A szövegek szerzői jogvédett dalszövegek részei, ezért a data/ mappában
maradnak, nem kerülnek a repóba.

Futtatás:
    python scripts/transcribe_clips.py              # small (az eredeti átirat)
    python scripts/transcribe_clips.py --size base  # az app modellje (reports/whisper_size.md)
"""

import argparse
import time

import pandas as pd

from mer import config, data
from mer.features import transcribe


def output_path(size: str):
    if size == "small":  # az eredeti átirat (a korábbi riportok ezt használják)
        return config.WHISPER_TRANSCRIPTS
    return config.WHISPER_TRANSCRIPTS.with_name(f"whisper_transcripts_{size}.parquet")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="small", help="tiny, base, small, …")
    parser.add_argument("--device", default=None, help="cpu vagy cuda (alapból: ami elérhető)")
    args = parser.parse_args()
    index = data.load_index()
    index = index[index["has_audio"]]
    model = transcribe.load_model(args.size, device=args.device)
    rows, start = [], time.perf_counter()
    for n, row in enumerate(index.itertuples(), 1):
        y = transcribe.load_audio(config.ROOT / row.audio_path)
        t = time.perf_counter()
        result = transcribe.transcribe(y, model)
        fields = {k: v for k, v in vars(result).items() if k != "segments"}
        rows.append({"song_id": row.song_id, **fields, "has_lyrics": result.has_lyrics,
                     "seconds": time.perf_counter() - t})
        if n % 100 == 0:
            print(f"{n}/{len(index)} ({time.perf_counter() - start:.0f} s)", flush=True)
    pd.DataFrame(rows).to_parquet(output_path(args.size), index=False)
    print(f"{len(rows)} klip, {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
