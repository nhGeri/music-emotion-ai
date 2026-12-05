"""Zenei alapmodellek a hang ágon: AST, CLAP vagy MERT – és a CLAP tanítás nélküli (zero-shot) becslése.

Mindhárom előtanított modell csak jellemzőt ad; ugyanazokon a rögzített foldokon ugyanaz a
4 saját osztályozó (logreg, SVM, RF, XGBoost) tanul rajtuk (scripts/train.py). Ha egy rendszerben
több hangmodell is van, előbb azok átlagát vesszük (ez a hang ág), és ez fuzionál a szöveggel és
a MIDI-vel, hogy a hang ne kapjon kétszeres súlyt.

A zero-shot sor nem saját modell: a CLAP maga hasonlítja a hangot a hangulatok szöveges
leírásához. Csak összehasonlításként szerepel.

Előtte:
    python scripts/extract_music_embeddings.py --model clap
    python scripts/extract_music_embeddings.py --model mert
    python scripts/train.py --modality clap --model <…>   (és mert)

Kimenet: reports/music_embeddings.md

Futtatás:
    python scripts/eval_music_embeddings.py
"""

import os
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_mpnet import saved, score, single_models, table  # noqa: E402

from mer import config, data, evaluate, fusion  # noqa: E402

AUDIO = {"AST": ("ast",), "CLAP": ("clap",), "MERT": ("mert",), "AST + CLAP": ("ast", "clap"),
         "AST + MERT": ("ast", "mert"), "CLAP + MERT": ("clap", "mert"), "AST + CLAP + MERT": ("ast", "clap", "mert")}
REPORT = config.ROOT / "reports" / "music_embeddings.md"


def transcript_branch(splits: pd.DataFrame) -> pd.DataFrame:
    """Az app szöveges ága: MiniLM a Whisper base átiratán, tanítás az eredeti szövegen."""
    from eval_transcripts import cross_predict
    from whisper_size_eval import embeddings

    from mer.features import lyrics

    transcripts = pd.read_parquet(config.WHISPER_TRANSCRIPTS.with_name("whisper_transcripts_base.parquet"))
    transcripts = transcripts.set_index("song_id").loc[splits.index]
    return cross_predict(data.load_features("lyrics"), embeddings(transcripts, lyrics.load_encoder()), splits)


def main() -> None:
    splits = data.load_splits().set_index("song_id")
    sources = {name: saved(name) for name in ("ast", "clap", "mert", "lyrics", "midi")}
    heard = transcript_branch(splits)
    zero = pd.read_parquet(config.CLAP_ZEROSHOT).set_index("song_id")
    zero = zero.loc[zero.index.isin(splits.index)]
    zero.columns = evaluate.PROBA_COLUMNS

    audio_rows, system_rows, app_rows = {"CLAP zero-shot (nem saját modell, tanítás nélkül)": score(zero, splits)}, {}, {}
    for label, names in AUDIO.items():
        branch = fusion.late_fusion([sources[n] for n in names])
        audio_rows[label] = score(branch, splits)
        system_rows[f"{label} + szöveg + MIDI"] = score(
            fusion.late_fusion([branch, sources["lyrics"], sources["midi"]]), splits)
        app_rows[f"{label} + átirat"] = score(fusion.late_fusion([branch, heard]), splits)
        print(label, audio_rows[label], flush=True)

    single = {label: single_models(name) for label, name in (("AST", "ast"), ("CLAP", "clap"), ("MERT", "mert"))}
    columns = [m for m in single["AST"] if m != "dummy"]
    report = "\n".join([
        "# Zenei alapmodellek a hang ágon: AST, CLAP, MERT",
        "",
        "Generálta: `scripts/eval_music_embeddings.py`. Mindhárom előtanított modell csak jellemzőt ad, "
        "a hangulatról ugyanaz a 4 saját osztályozó dönt, a rögzített 5 foldon (előadók szerint szétválasztva). "
        "A ± a foldok közti szórás.",
        "",
        "- AST (`MIT/ast-finetuned-audioset-10-10-0.4593`): általános hangfelismerő, 768 dim. – a mostani rendszer.",
        "- CLAP (`laion/clap-htsat-unfused`): hangot és szöveges leírást közös térbe képez, 512 dim.",
        "- MERT (`m-a-p/MERT-v1-95M`): kifejezetten zenén, önfelügyelten tanult, 768 dim. (13 réteg átlaga).",
        "",
        "## Csak a hang",
        "",
        table(audio_rows),
        "",
        "Egyes osztályozók macro-F1-e:",
        "",
        "| Hangmodell | " + " | ".join(columns) + " |",
        "| --- | " + " | ".join("---" for _ in columns) + " |",
        *[f"| {label} | " + " | ".join(row.get(m, "–") for m in columns) + " |" for label, row in single.items()],
        "",
        "## Az ajánlott rendszer: hang + eredeti szöveg + MIDI",
        "",
        table(system_rows),
        "",
        "## Az app helyzete: hang + Whisper base átirat (MiniLM), MIDI nélkül",
        "",
        table(app_rows),
        "",
    ])
    REPORT.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
