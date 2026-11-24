"""Késői fúzió mérése a mentett valószínűségekből (F6 modellek, CNN).

Kimenet:
    reports/fusion_results.md

Futtatás (a scripts/train.py után):
    python scripts/fuse.py
"""

import numpy as np
import pandas as pd

from mer import config, data, evaluate, fusion

# Modalitásonként a nem kNN modellek: a kNN minden forráson a gyengébbek közé tartozott
MODELS = ("logreg", "svm", "rf", "xgb")
# Forrás → (modalitás, modellek). A CNN külön forrás: a spektrogramból tanul, nem a jellemzőkből.
SOURCES = {
    "audio": ("audio", MODELS),
    "cnn": ("audio", ("cnn",)),
    "ast": ("ast", MODELS),
    "audio_melodic": ("audio_melodic", MODELS),
    "lyrics": ("lyrics", MODELS),
    "midi": ("midi", MODELS),
}
SETS = {
    "Audio (jellemzők)": ("audio",),
    "Audio (CNN)": ("cnn",),
    "Dalszöveg": ("lyrics",),
    "MIDI": ("midi",),
    "Audio + CNN": ("audio", "cnn"),
    "Audio + szöveg": ("audio", "lyrics"),
    "Audio + szöveg + MIDI": ("audio", "lyrics", "midi"),
    "Audio + CNN + szöveg + MIDI": ("audio", "cnn", "lyrics", "midi"),
    "Audio (AST)": ("ast",),
    "AST + szöveg": ("ast", "lyrics"),
    "AST + szöveg + MIDI": ("ast", "lyrics", "midi"),
    "Minden forrás (AST-vel)": ("audio", "cnn", "ast", "lyrics", "midi"),
    "Audio + dallam (kézi)": ("audio_melodic",),
    "Audio + dallam + szöveg + MIDI": ("audio_melodic", "lyrics", "midi"),
    "AST + audio + dallam + szöveg + MIDI": ("ast", "audio_melodic", "lyrics", "midi"),
}


def available(name: str) -> bool:
    modality, models = SOURCES[name]
    return all((config.PREDICTIONS_DIR / f"{modality}_{m}.parquet").exists() for m in models)


def load(name: str) -> pd.DataFrame:
    """Egy forrás modelljeinek átlaga, hogy egyik forrás se kapjon több szavazatot."""
    modality, models = SOURCES[name]
    frames = [
        pd.read_parquet(config.PREDICTIONS_DIR / f"{modality}_{model}.parquet")[evaluate.PROBA_COLUMNS]
        for model in models
    ]
    return fusion.late_fusion(frames)


def nested(sources: dict[str, pd.DataFrame], splits: pd.DataFrame, method: str):
    """Foldonként: a súlyokat vagy a stacking modellt a többi fold jóslataiból tanuljuk."""
    labels = splits["cluster"]
    songs = sorted(set().union(*(p.index for p in sources.values())))
    folds = splits.loc[songs, "fold"]
    parts, chosen = [], []
    for k in sorted(folds.unique()):
        train, test = folds.index[folds != k], folds.index[folds == k]
        if method == "weights":
            weights = fusion.choose_weights({m: p[p.index.isin(train)] for m, p in sources.items()}, labels)
            chosen.append(weights)
            fused = fusion.weighted_fusion(sources, weights)
            parts.append(fused.loc[test])
        else:
            parts.append(fusion.stacking(sources, labels, train, test, seed=config.SEED + int(k)))
    return pd.concat(parts).sort_index(), chosen


def score(proba: pd.DataFrame, splits: pd.DataFrame) -> dict[str, str]:
    songs = splits.loc[proba.index]
    y = songs["cluster"].to_numpy() - 1
    folds = songs["fold"].to_numpy()
    rows = [evaluate.metrics(y[folds == k], proba.to_numpy()[folds == k]) for k in sorted(set(folds))]
    table = pd.DataFrame(rows)
    columns = {"Macro-F1": "macro_f1", "Accuracy": "accuracy", "Top-2": "top2_accuracy", "ROC AUC": "roc_auc"}
    result = {"Dal": str(len(proba))}
    result.update({name: f"{table[c].mean():.3f} ± {table[c].std():.3f}" for name, c in columns.items()})
    return result


def markdown(rows: dict[str, dict[str, str]]) -> str:
    header = ["Források", *next(iter(rows.values()))]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join([name, *row.values()]) + " |" for name, row in rows.items()]
    return "\n".join(lines)


def main() -> None:
    splits = data.load_splits().set_index("song_id")
    common = splits.index[splits["has_lyrics"] & splits["has_midi"]]
    sources = {name: load(name) for name in SOURCES if available(name)}
    fused = {
        name: fusion.late_fusion([sources[m] for m in mods])
        for name, mods in SETS.items()
        if all(m in sources for m in mods)
    }
    fused["Súlyozott (minden forrás)"], weights = nested(sources, splits, "weights")
    fused["Stacking (minden forrás)"], _ = nested(sources, splits, "stacking")
    weight_lines = [
        f"- {k}. fold: " + ", ".join(f"{m} {w:.1f}" for m, w in chosen.items())
        for k, chosen in enumerate(weights)
    ]

    audio, lyrics = sources["audio"], sources["lyrics"]
    shared = audio.index.intersection(lyrics.index)
    y = splits.loc[shared, "cluster"].to_numpy() - 1
    audio_right = audio.loc[shared].to_numpy().argmax(axis=1) == y
    lyrics_right = lyrics.loc[shared].to_numpy().argmax(axis=1) == y

    report = "\n".join([
        "# Késői fúzió",
        "",
        "Generálta: `scripts/fuse.py`. A modalitásokon belül a logisztikus regresszió, az SVM, a Random Forest és az XGBoost átlaga, a források között egyenlő súlyokkal. A hiányzó forrás kimarad az átlagból. A súlyozott és a stacking változat tanítható, a többi egyszerű átlag. A CNN és az előtanított AST külön forrásként szerepel, ha már lefutott (`scripts/train_cnn.py`, `scripts/extract_ast.py` + `scripts/train.py --modality ast`).",
        "",
        "## Minden dal, amihez az adott forrás elérhető",
        "",
        markdown({name: score(proba, splits) for name, proba in fused.items()}),
        "",
        f"## Közös {len(common)} dal",
        "",
        markdown({name: score(proba.loc[common], splits) for name, proba in fused.items()}),
        "",
        "## Választott súlyok",
        "",
        "A súlyokat minden foldnál a többi négy fold jóslataiból választjuk (0,1-es lépésekkel), a stacking modell is csak azokból tanul.",
        "",
        *weight_lines,
        "",
        "## Mennyit tudnak egymás hibáiból javítani?",
        "",
        f"{len(shared)} dalon, amihez hang és szöveg is van:",
        "",
        f"- az audio első tippje helyes: {audio_right.mean():.1%}",
        f"- a szöveg első tippje helyes: {lyrics_right.mean():.1%}",
        f"- legalább az egyik helyes: {(audio_right | lyrics_right).mean():.1%}",
        f"- mindkettő helyes: {(audio_right & lyrics_right).mean():.1%}",
        "",
    ])
    (config.REPORTS_DIR / "fusion_results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
