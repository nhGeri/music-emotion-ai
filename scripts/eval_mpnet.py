"""Nagyobb szöveges modell: a MiniLM (384 dim.) helyett all-mpnet-base-v2 (768 dim.).

Ugyanazokon a rögzített foldokon, ugyanazzal a hiperparaméter-kereséssel (scripts/train.py)
hasonlítja össze a két szövegmodellt:
  * a szöveges ág önmagában (eredeti dalszöveg);
  * az ajánlott rendszer (AST + szöveg + MIDI, késői fúzió);
  * az app helyzete: AST + a Whisper base átirata (tanítás az eredeti szövegen).

Előtte:
    python scripts/extract_lyrics.py --mpnet
    python scripts/train.py --modality lyrics_mpnet --model <logreg|svm|rf|xgb|knn|mlp>
    python scripts/transcribe_clips.py --size base

Kimenet: reports/mpnet.md

Futtatás:
    python scripts/eval_mpnet.py
"""

import ast
import json
import os
import time
from collections import Counter

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from mer import config, data, evaluate, fusion  # noqa: E402
from mer.features import lyrics  # noqa: E402
from mer.models import classical  # noqa: E402

MODELS = ("logreg", "svm", "rf", "xgb")
ENCODERS = {  # név → (modalitás, modell, oszlopelőtag)
    "MiniLM": ("lyrics", config.LYRICS_MODEL, "emb"),
    "mpnet": ("lyrics_mpnet", config.LYRICS_MPNET_MODEL, "mp"),
}
TRANSCRIPTS = config.WHISPER_TRANSCRIPTS.with_name("whisper_transcripts_base.parquet")
REPORT = config.ROOT / "reports" / "mpnet.md"


def saved(modality: str) -> pd.DataFrame:
    return fusion.late_fusion([
        pd.read_parquet(config.PREDICTIONS_DIR / f"{modality}_{m}.parquet")[evaluate.PROBA_COLUMNS] for m in MODELS
    ])


def common_params(modality: str, model: str) -> dict:
    results = pd.read_csv(config.RESULTS_CSV)
    chosen = results[(results["modality"] == modality) & (results["model"] == model)]["best_params"]
    return ast.literal_eval(Counter(chosen).most_common(1)[0][0])


def transcript_proba(modality: str, name: str, prefix: str, splits: pd.DataFrame) -> pd.DataFrame:
    """Foldonként: tanítás az eredeti dalszövegen, teszt a Whisper-átiraton (mint az appban)."""
    original = data.load_features(modality)
    transcripts = pd.read_parquet(TRANSCRIPTS).set_index("song_id")
    found = transcripts[transcripts["has_lyrics"] & transcripts.index.isin(splits.index)]
    vectors = lyrics.embed(list(found["text"]), lyrics.load_encoder(name))
    heard = pd.DataFrame(vectors, index=found.index, columns=[f"{prefix}_{i:03d}" for i in range(vectors.shape[1])])
    heard = heard[original.columns]
    parts = []
    for k in range(config.N_FOLDS):
        train = original[splits.loc[original.index, "fold"] != k]
        test = heard[splits.loc[heard.index, "fold"] == k]
        y = splits.loc[train.index, "cluster"].to_numpy() - 1
        probas = []
        for model in MODELS:
            fitted = classical.build(model, config.SEED + k).set_params(**common_params(modality, model))
            probas.append(fitted.fit(train.to_numpy(), y).predict_proba(test.to_numpy()))
        parts.append(pd.DataFrame(np.mean(probas, axis=0), index=test.index, columns=evaluate.PROBA_COLUMNS))
    return pd.concat(parts).sort_index()


def score(proba: pd.DataFrame, splits: pd.DataFrame) -> dict[str, str]:
    songs = splits.loc[proba.index]
    y, folds = songs["cluster"].to_numpy() - 1, songs["fold"].to_numpy()
    rows = pd.DataFrame([evaluate.metrics(y[folds == k], proba.to_numpy()[folds == k]) for k in range(config.N_FOLDS)])
    return {
        "Dal": str(len(proba)),
        "Macro-F1": f"{rows['macro_f1'].mean():.3f} ± {rows['macro_f1'].std():.3f}",
        "Első tipp": f"{rows['accuracy'].mean():.1%}",
        "Első két tipp": f"{rows['top2_accuracy'].mean():.1%}",
    }


def table(rows: dict[str, dict[str, str]]) -> str:
    header = ["Rendszer", *next(iter(rows.values()))]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join([n, *r.values()]) + " |" for n, r in rows.items()]
    return "\n".join(lines)


def single_models(modality: str) -> dict[str, str]:
    results = pd.read_csv(config.RESULTS_CSV)
    rows = results[results["modality"] == modality].groupby("model")["macro_f1"].mean()
    return {m: f"{rows[m]:.3f}" for m in classical.MODELS if m in rows}


def main() -> None:
    splits = data.load_splits().set_index("song_id")
    ast_audio, midi = saved("ast"), saved("midi")
    text_rows, system_rows, app_rows, single = {}, {}, {}, {}
    speed = {}
    for label, (modality, name, prefix) in ENCODERS.items():
        text = saved(modality)
        text_rows[f"Dalszöveg – {label}"] = score(text, splits)
        system_rows[f"AST + szöveg ({label}) + MIDI"] = score(fusion.late_fusion([ast_audio, text, midi]), splits)
        heard = transcript_proba(modality, name, prefix, splits)
        app_rows[f"AST + átirat ({label})"] = score(fusion.late_fusion([ast_audio, heard]), splits)
        single[label] = single_models(modality)
        encoder = lyrics.load_encoder(name)
        sample = ["You better go to bed, my dear mama said " * 6] * 8
        encoder.encode(sample, device="cpu")
        t = time.perf_counter()
        encoder.encode(sample, device="cpu")
        speed[label] = (time.perf_counter() - t) / len(sample)
        print(label, text_rows[f"Dalszöveg – {label}"], flush=True)
    app_rows = {"Csak AST": score(ast_audio, splits), **app_rows}

    report = "\n".join([
        "# Nagyobb szövegmodell: MiniLM vagy mpnet?",
        "",
        "Generálta: `scripts/eval_mpnet.py`. A `sentence-transformers/all-MiniLM-L6-v2` (384 dim., ~90 MB) "
        "és az `all-mpnet-base-v2` (768 dim., ~420 MB) összevetése, ugyanazokon a rögzített 5 foldon, "
        "ugyanazzal a hiperparaméter-kereséssel. Forrásonként a logisztikus regresszió, az SVM, "
        "a Random Forest és az XGBoost átlaga. A ± a foldok közti szórás.",
        "",
        "## A szöveges ág önmagában (eredeti dalszöveg)",
        "",
        table(text_rows),
        "",
        "Egyes modellek macro-F1-e:",
        "",
        "| Szövegmodell | " + " | ".join(single["MiniLM"]) + " |",
        "| --- | " + " | ".join("---" for _ in single["MiniLM"]) + " |",
        *[f"| {label} | " + " | ".join(row.get(m, "–") for m in single["MiniLM"]) + " |" for label, row in single.items()],
        "",
        "## Az ajánlott rendszer (AST + szöveg + MIDI)",
        "",
        table(system_rows),
        "",
        "## Az app helyzete: hang + Whisper base átirat, MIDI nélkül",
        "",
        "Ahol a Whisper nem talál szöveget, csak az AST dönt.",
        "",
        table(app_rows),
        "",
        "## Sebesség (CPU, egy dalszöveg-darab beágyazása)",
        "",
        "| Szövegmodell | Idő |",
        "| --- | --- |",
        *[f"| {label} | {seconds * 1000:.0f} ms |" for label, seconds in speed.items()],
        "",
    ])
    REPORT.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
