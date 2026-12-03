"""Mennyit ér a szöveges ág, ha az eredeti dalszöveg helyett Whisper-átiratot kap?

Az appban a felhasználó csak a dalt tölti fel, ezért ott a szöveg mindig
átirat, és MIDI sincs. Ez a szkript ezt a helyzetet méri a rögzített foldokon.

A szöveges modellek (logreg, SVM, Random Forest, XGBoost) a korábbi keresésben
leggyakrabban választott beállításokkal futnak, mindkét szövegváltozaton
ugyanúgy, hogy csak a szöveg forrása különbözzön.

Kimenet:
    data/processed/whisper_embeddings.parquet
    reports/whisper_results.md

Futtatás (a scripts/transcribe_clips.py után):
    python scripts/eval_transcripts.py
"""

import ast
import json
import os
from collections import Counter

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from mer import config, data, evaluate, fusion  # noqa: E402
from mer.features import lyrics  # noqa: E402
from mer.models import classical  # noqa: E402

MODELS = ("logreg", "svm", "rf", "xgb")


def transcript_embeddings() -> pd.DataFrame:
    transcripts = pd.read_parquet(config.WHISPER_TRANSCRIPTS)
    found = transcripts[transcripts["has_lyrics"]]
    vectors = lyrics.embed(list(found["text"]), lyrics.load_encoder())
    frame = pd.DataFrame(vectors, columns=[f"emb_{i:03d}" for i in range(vectors.shape[1])])
    frame.insert(0, "song_id", found["song_id"].to_numpy())
    frame.to_parquet(config.WHISPER_EMBEDDINGS, index=False)
    dropped = json.loads(config.DROPPED_FEATURES_JSON.read_text(encoding="utf-8"))["lyrics"]
    return frame.set_index("song_id").drop(columns=dropped)


def common_params(model: str) -> dict:
    results = pd.read_csv(config.RESULTS_CSV)
    chosen = results[(results["modality"] == "lyrics") & (results["model"] == model)]["best_params"]
    return ast.literal_eval(Counter(chosen).most_common(1)[0][0])


def cross_predict(train_features: pd.DataFrame, test_features: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Foldonként: tanítás a `train_features` tanító dalain, jóslás a `test_features` tesztdalain."""
    parts = []
    for k in range(config.N_FOLDS):
        train = train_features[splits.loc[train_features.index, "fold"] != k]
        test = test_features[splits.loc[test_features.index, "fold"] == k]
        y = splits.loc[train.index, "cluster"].to_numpy() - 1
        probas = []
        for model in MODELS:
            fitted = classical.build(model, config.SEED + k).set_params(**common_params(model))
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
    lines += ["| " + " | ".join([name, *row.values()]) + " |" for name, row in rows.items()]
    return "\n".join(lines)


def main() -> None:
    splits = data.load_splits().set_index("song_id")
    transcripts = pd.read_parquet(config.WHISPER_TRANSCRIPTS).set_index("song_id").loc[splits.index]
    heard = transcript_embeddings()
    heard = heard[heard.index.isin(splits.index)]
    original = data.load_features("lyrics")

    on_original = cross_predict(original, original, splits)
    on_transcript = cross_predict(original, heard, splits)
    trained_on_transcript = cross_predict(heard, heard, splits)

    ast_audio = fusion.late_fusion([
        pd.read_parquet(config.PREDICTIONS_DIR / f"ast_{m}.parquet")[evaluate.PROBA_COLUMNS] for m in MODELS
    ])
    shared = original.index.intersection(heard.index)

    has_db = splits["has_lyrics"]
    found = transcripts["has_lyrics"]
    detection = pd.crosstab(has_db.map({True: "van dalszöveg", False: "nincs dalszöveg"}),
                            found.map({True: "Whisper talált szöveget", False: "Whisper nem talált"}))

    report = "\n".join([
        "# Whisper-átirat a szöveges ágon",
        "",
        "Generálta: `scripts/eval_transcripts.py`. Átirat: `scripts/transcribe_clips.py` (faster-whisper small, beam 1, a 30 s-os klipeken). "
        f"Szöveget talált, ha legalább {8} szót felismert.",
        "",
        "## Felismerés",
        "",
        "Az adatbázis szerint van-e dalszöveg, és a Whisper talált-e:",
        "",
        table({name: {c: str(v) for c, v in row.items()} for name, row in detection.iterrows()}),
        "",
        "## A szöveges ág önmagában",
        "",
        f"Csak azok a dalok ({len(shared)}), amelyeknek van eredeti dalszövege, és a Whisper is talált szöveget:",
        "",
        table({
            "Eredeti dalszöveg (tanítás és teszt)": score(on_original.loc[shared], splits),
            "Tanítás eredetin, teszt átiraton": score(on_transcript.loc[shared], splits),
            "Tanítás és teszt is átiraton": score(trained_on_transcript.loc[shared], splits),
        }),
        "",
        "## Az appnak megfelelő rendszer: hang + átirat, MIDI nélkül",
        "",
        "Mind a 892 dalon. Ahol a Whisper nem talál szöveget, csak az AST dönt.",
        "",
        table({
            "Csak AST": score(ast_audio, splits),
            "AST + eredeti dalszöveg (ahol van)": score(fusion.late_fusion([ast_audio, on_original]), splits),
            "AST + átirat (tanítás eredetin)": score(fusion.late_fusion([ast_audio, on_transcript]), splits),
            "AST + átirat (tanítás átiraton)": score(fusion.late_fusion([ast_audio, trained_on_transcript]), splits),
        }),
        "",
    ])
    (config.REPORTS_DIR / "whisper_results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
