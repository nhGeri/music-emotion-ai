"""Mennyit veszít a rendszer, ha kisebb Whisper-modell írja ki a dalszöveget?

A 30 s-os klipeken (ez pontosan a gyors elemzés helyzete) összeveti a tiny, a base
és a small Whisper átiratával kapott eredményt. A szöveges modellek az eredeti
dalszövegen tanulnak, és az átiratot kapják tesztként, mint az appban.
Ahol a Whisper nem talál szöveget, csak az AST dönt.

Előtte az átiratok:
    python scripts/transcribe_clips.py               # small
    python scripts/transcribe_clips.py --size base
    python scripts/transcribe_clips.py --size tiny

Kimenet: reports/whisper_size.md

Futtatás:
    python scripts/whisper_size_eval.py
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_transcripts import MODELS, cross_predict, score, table  # noqa: E402
from transcribe_clips import output_path  # noqa: E402

from mer import config, data, evaluate, fusion  # noqa: E402
from mer.features import lyrics  # noqa: E402

SIZES = ("tiny", "base", "small")
REPORT = config.ROOT / "reports" / "whisper_size.md"


def embeddings(transcripts: pd.DataFrame, encoder) -> pd.DataFrame:
    found = transcripts[transcripts["has_lyrics"]]
    vectors = lyrics.embed(list(found["text"]), encoder)
    frame = pd.DataFrame(vectors, index=found.index, columns=[f"emb_{i:03d}" for i in range(vectors.shape[1])])
    dropped = json.loads(config.DROPPED_FEATURES_JSON.read_text(encoding="utf-8"))["lyrics"]
    return frame.drop(columns=dropped)


def main() -> None:
    splits = data.load_splits().set_index("song_id")
    original = data.load_features("lyrics")
    encoder = lyrics.load_encoder()
    ast_audio = fusion.late_fusion([
        pd.read_parquet(config.PREDICTIONS_DIR / f"ast_{m}.parquet")[evaluate.PROBA_COLUMNS] for m in MODELS
    ])
    has_db = splits["has_lyrics"]

    detection, systems = {}, {"Csak AST (nincs Whisper)": score(ast_audio, splits)}
    for size in SIZES:
        transcripts = pd.read_parquet(output_path(size)).set_index("song_id").loc[splits.index]
        heard = embeddings(transcripts, encoder)
        proba = cross_predict(original, heard, splits)
        found = transcripts["has_lyrics"]
        detection[size] = {
            "Szöveget talált": f"{found.mean():.0%}",
            "Szöveges dalokon": f"{found[has_db].mean():.0%}",
            "Hangszeres dalokon (téves)": f"{found[~has_db].mean():.0%}",
            "Átlagos szószám": f"{transcripts.loc[found, 'words'].mean():.0f}",
        }
        systems[f"AST + Whisper {size}"] = score(fusion.late_fusion([ast_audio, proba]), splits)
        print(size, systems[f"AST + Whisper {size}"], flush=True)
    on_original = cross_predict(original, original, splits)
    systems["AST + eredeti dalszöveg (felső korlát)"] = score(fusion.late_fusion([ast_audio, on_original]), splits)

    report = "\n".join([
        "# Kisebb Whisper-modell: mennyit veszítünk?",
        "",
        "Generálta: `scripts/whisper_size_eval.py`. A 892 db 30 s-os klipen, a rögzített 5 foldon "
        "(a ± a foldok közti szórás). A szöveges modellek az eredeti dalszövegen tanulnak, és a Whisper "
        "átiratát kapják, mint az appban; ahol a Whisper nem talál szöveget (8 szónál kevesebb), csak az AST dönt.",
        "",
        "## Mennyi szöveget talál",
        "",
        table(detection),
        "",
        "## Az app rendszere (hang + átirat)",
        "",
        table(systems),
        "",
    ])
    REPORT.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
