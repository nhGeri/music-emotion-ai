"""Mennyi ideig tart a betöltés és az elemzés: teljes vagy gyors elemzés, kisebb vagy nagyobb Whisper.

A Cloud Run gépét utánozva érdemes futtatni (2 processzormag, 4 GB, GPU nélkül), pl. Dockerben:
    docker run --rm --cpus 2 --memory 4g -v <repo>/scripts:/bench -v <hangok>:/audio \\
        -v <whisper-base>:/whisper-base mer-app python /bench/speed_benchmark.py /audio/*.wav \\
        --whisper small=small --whisper base=/whisper-base

Minden változat minden hangon `--repeat` alkalommal fut; a táblázat a mediánt mutatja.
Kimenet: JSON a szabványos kimeneten (a jelentést a gépen írjuk belőle).
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

T0 = time.perf_counter()
import torch  # noqa: E402

from mer.inference import Predictor  # noqa: E402
from mer.features import transcribe  # noqa: E402

IMPORT_SECONDS = time.perf_counter() - T0


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="+")
    parser.add_argument("--whisper", action="append", default=[], help="név=méret vagy név=mappa")
    parser.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args()
    whispers = dict(w.split("=", 1) for w in args.whisper) or {"small": "small"}

    predictor, base_load = timed(lambda: Predictor(use_whisper=True))
    loads = {}
    models = {}
    for name, ref in whispers.items():
        models[name], loads[name] = timed(lambda ref=ref: transcribe.load_model(ref, device="cpu"))

    variants = [("teljes", True, None), ("gyors", False, None)]
    variants += [(f"teljes + {n}", True, n) for n in whispers] + [(f"gyors + {n}", False, n) for n in whispers]

    # bemelegítés (az első futás a kódgenerálás miatt lassabb)
    predictor.predict(args.audio[0], full=False, transcribe_lyrics=False)

    runs = []
    for path in args.audio:
        for label, full, name in variants:
            if name:
                predictor._whisper = models[name]
            times, words = [], 0
            for _ in range(args.repeat):
                result, seconds = timed(lambda: predictor.predict(
                    path, full=full, transcribe_lyrics=name is not None))
                times.append(seconds)
                words = result.transcript.words if result.transcript else 0
            runs.append({"audio": Path(path).name, "variant": label, "seconds": statistics.median(times),
                         "words": words, "label": result.label()})
            print(f"{Path(path).name:20} {label:16} {statistics.median(times):6.1f} s  {words} szó",
                  file=sys.stderr, flush=True)

    print(json.dumps({
        "threads": torch.get_num_threads(), "import_seconds": IMPORT_SECONDS,
        "base_load_seconds": base_load, "whisper_load_seconds": loads, "runs": runs,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
