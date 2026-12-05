"""F6: klasszikus modellek mérése a rögzített foldokon.

Kimenet:
    reports/results.csv            – minden fold eredménye
    reports/baseline_results.md    – összefoglaló táblázat
    data/processed/predictions/    – a tesztdalokra adott valószínűségek a fúzióhoz

Futtatás:
    python scripts/train.py                              # minden kombináció
    python scripts/train.py --modality midi --model svm  # egy kombináció
"""

import argparse
import time

import pandas as pd

from mer import config, data, evaluate
from mer.models import classical

NAMES = {
    "audio": "Audio", "lyrics": "Dalszöveg", "midi": "MIDI", "ast": "Audio (előtanított AST)",
    "melodic": "Dallam, hangnem, ritmus", "audio_melodic": "Audio + dallam, hangnem, ritmus",
    "dummy": "Vak tippelés", "logreg": "Logisztikus regresszió", "knn": "kNN",
    "svm": "SVM", "rf": "Random Forest", "xgb": "XGBoost", "mlp": "Neurális háló (MLP)", "cnn": "CNN (spektrogram)", "finetune": "Finomhangolt MiniLM",
    "lyrics_mpnet": "Dalszöveg (mpnet)",
    "clap": "Audio (előtanított CLAP)", "mert": "Audio (előtanított MERT)",
}


def _score(group: pd.DataFrame, column: str) -> str:
    return f"{group[column].mean():.3f} ± {group[column].std():.3f}"


def report() -> str:
    results = pd.read_csv(config.RESULTS_CSV)
    lines = [
        "# Modellek eredményei forrásonként",
        "",
        "Generálta: `scripts/train.py`. Az értékek az 5 fold átlagai és szórásai.",
        "",
        "A **közös 190** oszlop ugyanazt a modellt csak a mindhárom modalitással rendelkező dalokon értékeli, így ez az oszlop hasonlítható össze a modalitások között. A tanítás a modalitás összes dalán történt.",
        "",
    ]
    for modality in config.FEATURE_FILES:
        subset = results[results["modality"] == modality]
        if subset.empty:
            continue
        lines += [
            f"## {NAMES[modality]}",
            "",
            "| Modell | Macro-F1 | Accuracy | Top-2 | ROC AUC | Macro-F1 (közös 190) | Idő (s) |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        order = subset.groupby("model")["macro_f1"].mean().sort_values(ascending=False).index
        for model in order:
            group = subset[subset["model"] == model]
            cells = [_score(group, c) for c in ("macro_f1", "accuracy", "top2_accuracy", "roc_auc", "macro_f1_common")]
            lines.append(f"| {NAMES[model]} | " + " | ".join(cells) + f" | {group['seconds'].sum():.0f} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # Az "all" a három eredeti modalitás; az előtanított "ast" külön kérendő
    parser.add_argument("--modality", choices=[*config.FEATURE_FILES, "all"], default="all")
    parser.add_argument("--model", choices=[*classical.MODELS, "all"], default="all")
    args = parser.parse_args()
    modalities = config.MODALITIES if args.modality == "all" else [args.modality]
    models = classical.MODELS if args.model == "all" else [args.model]

    splits = data.load_splits()
    common = set(splits.loc[splits["has_lyrics"] & splits["has_midi"], "song_id"])
    config.PREDICTIONS_DIR.mkdir(exist_ok=True)
    for modality in modalities:
        features = data.load_features(modality)
        for model in models:
            start = time.perf_counter()
            rows, proba = evaluate.cross_validate(features, splits, model, common)
            evaluate.save_results(rows, modality, model)
            proba.to_parquet(config.PREDICTIONS_DIR / f"{modality}_{model}.parquet")
            f1 = pd.Series([r["macro_f1"] for r in rows])
            print(
                f"{modality:7} {model:7} macro-F1 {f1.mean():.3f} ± {f1.std():.3f}"
                f"  ({time.perf_counter() - start:.0f} s)",
                flush=True,
            )
            config.BASELINE_MD.write_text(report(), encoding="utf-8")


if __name__ == "__main__":
    main()
