"""Mennyit számít, mennyi szöveget és mennyi hangot lát a modell?

Az adatbázisban csak 30 s-os klipek vannak, teljes dalok nincsenek, ezért a
„teljes dal elemzését” közvetlenül nem tudjuk mérni. Helyette azt nézzük, hogyan
változik az eredmény, ha a rendelkezésre álló adatból kevesebbet használunk:

- dalszöveg: csak az első 25, 50, 100, 200 szó, illetve a teljes szöveg
- hang (AST): az első 10, 20 s, illetve a teljes 30 s

Ha az eredmény a hosszal még nő, a teljes dal elemzése valószínűleg tovább javít.
A tanítás mindig a teljes anyagon történik (ahogy a végleges modell is), csak a
tesztdalok kapnak rövidebb bemenetet – így az appbeli helyzetet utánozzuk.

Kimenet: reports/length_effect.md, reports/figures/12_hossz_hatasa.png

Futtatás:
    python scripts/length_effect.py
"""

import ast as pyast
import json
import os
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from mer import config, data, evaluate  # noqa: E402
from mer.features import ast as ast_features  # noqa: E402
from mer.features import lyrics  # noqa: E402
from mer.models import classical  # noqa: E402

MODELS = ("logreg", "svm", "rf", "xgb")
WORD_LIMITS = (25, 50, 100, 200, None)
AUDIO_SECONDS = (10, 20, 30)


def common_params(source: str, model: str) -> dict:
    results = pd.read_csv(config.RESULTS_CSV)
    chosen = results[(results["modality"] == source) & (results["model"] == model)]["best_params"]
    return pyast.literal_eval(Counter(chosen).most_common(1)[0][0])


def evaluate_variants(source: str, train: pd.DataFrame, variants: dict, splits: pd.DataFrame) -> dict:
    """Tanítás a teljes jellemzőkön, mérés a tesztdalok különböző változatain."""
    scores = {name: [] for name in variants}
    for k in range(config.N_FOLDS):
        fold_train = train[splits.loc[train.index, "fold"] != k]
        y = splits.loc[fold_train.index, "cluster"].to_numpy() - 1
        models = [
            classical.build(m, config.SEED + k).set_params(**common_params(source, m)).fit(fold_train.to_numpy(), y)
            for m in MODELS
        ]
        for name, features in variants.items():
            test = features[splits.loc[features.index, "fold"] == k]
            proba = np.mean([m.predict_proba(test.to_numpy()) for m in models], axis=0)
            truth = splits.loc[test.index, "cluster"].to_numpy() - 1
            scores[name].append(evaluate.metrics(truth, proba))
    return {name: pd.DataFrame(rows).mean() for name, rows in scores.items()}


def lyrics_variants(splits: pd.DataFrame) -> dict:
    index = data.load_index().set_index("song_id")
    ids = data.load_features("lyrics").index
    texts = [lyrics.clean_lyrics(data.read_text(config.ROOT / index.loc[i, "lyrics_path"])) for i in ids]
    dropped = json.loads(config.DROPPED_FEATURES_JSON.read_text(encoding="utf-8"))["lyrics"]
    encoder = lyrics.load_encoder()
    variants = {}
    for limit in WORD_LIMITS:
        if limit is None:
            variants["teljes"] = data.load_features("lyrics")
            continue
        cut = []
        for text in texts:  # sorhatáron vágunk, hogy a sorok egészben maradjanak
            kept, n = [], 0
            for line in text.splitlines():
                if n >= limit:
                    break
                kept.append(line)
                n += len(line.split())
            cut.append("\n".join(kept))
        vectors = lyrics.embed(cut, encoder)
        frame = pd.DataFrame(vectors, index=ids, columns=[f"emb_{i:03d}" for i in range(vectors.shape[1])])
        variants[f"{limit} szó"] = frame.drop(columns=dropped)
    return variants


def audio_variants(splits: pd.DataFrame) -> dict:
    index = data.load_index().set_index("song_id")
    extractor, model = ast_features.load_model()
    rows = {seconds: [] for seconds in AUDIO_SECONDS}
    for song in splits.index:
        y = ast_features.load_audio(config.ROOT / index.loc[song, "audio_path"])
        for seconds in AUDIO_SECONDS:
            part = y[: int(seconds * ast_features.SAMPLE_RATE)]
            rows[seconds].append(ast_features.analyze(part, extractor, model)[0])
    columns = [f"ast_{i}" for i in range(len(rows[AUDIO_SECONDS[0]][0]))]
    return {f"{s} s": pd.DataFrame(np.vstack(v), index=splits.index, columns=columns) for s, v in rows.items()}


def main() -> None:
    splits = data.load_splits().set_index("song_id")
    text = evaluate_variants("lyrics", data.load_features("lyrics"), lyrics_variants(splits), splits)
    print({k: round(v["macro_f1"], 3) for k, v in text.items()}, flush=True)
    sound = evaluate_variants("ast", data.load_features("ast"), audio_variants(splits), splits)
    print({k: round(v["macro_f1"], 3) for k, v in sound.items()}, flush=True)

    def table(results):
        lines = ["| Bemenet | Macro-F1 | Első tipp | Első két tipp |", "| --- | --- | --- | --- |"]
        lines += [f"| {k} | {v['macro_f1']:.3f} | {v['accuracy']:.1%} | {v['top2_accuracy']:.1%} |" for k, v in results.items()]
        return "\n".join(lines)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, (title, results) in zip(axes, (("Dalszöveg: a tesztdalból felhasznált szavak", text),
                                           ("Hang (AST): a tesztdalból felhasznált másodpercek", sound))):
        labels, values = list(results), [r["macro_f1"] for r in results.values()]
        ax.plot(range(len(values)), values, color="#2a78d6", marker="o", linewidth=2)
        for i, v in enumerate(values):
            ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e1e0d9", linewidth=0.6)
    axes[0].set_ylabel("Macro-F1")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "12_hossz_hatasa.png", dpi=150)

    report = "\n".join([
        "# Mennyit számít a bemenet hossza?",
        "",
        "Generálta: `scripts/length_effect.py`. A modellek a teljes anyagon tanulnak, a tesztdalok kapnak rövidebb bemenetet. "
        "Forrásonként a logisztikus regresszió, az SVM, a Random Forest és az XGBoost átlaga.",
        "",
        "## Dalszöveg (753 dal)",
        "",
        table(text),
        "",
        "## Hang, AST (892 dal)",
        "",
        table(sound),
        "",
    ])
    (config.REPORTS_DIR / "length_effect.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
