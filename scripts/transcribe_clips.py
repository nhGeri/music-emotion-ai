"""Whisper-átirat minden klipről, az app beállításaival (small modell, beam 1).

Kimenet:
    data/processed/whisper_transcripts.parquet – song_id, text, language,
    language_probability, translated, words, has_lyrics

A szövegek szerzői jogvédett dalszövegek részei, ezért a data/ mappában
maradnak, nem kerülnek a repóba.

Futtatás:
    python scripts/transcribe_clips.py
"""

import time

import pandas as pd

from mer import config, data
from mer.features import transcribe


def main() -> None:
    index = data.load_index()
    index = index[index["has_audio"]]
    model = transcribe.load_model()
    rows, start = [], time.perf_counter()
    for n, row in enumerate(index.itertuples(), 1):
        result = transcribe.transcribe(transcribe.load_audio(config.ROOT / row.audio_path), model)
        fields = {k: v for k, v in vars(result).items() if k != "segments"}
        rows.append({"song_id": row.song_id, **fields, "has_lyrics": result.has_lyrics})
        if n % 100 == 0:
            print(f"{n}/{len(index)} ({time.perf_counter() - start:.0f} s)", flush=True)
    pd.DataFrame(rows).to_parquet(config.WHISPER_TRANSCRIPTS, index=False)
    print(f"{len(rows)} klip, {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
