"""Tanulási görbe: hogyan változik az eredmény, ha több tanító dal van?

A rögzített 5 foldon a teszt fold változatlan (előadók szerint elválasztva); a tanító részből
csak 20, 40, 60, 80, 100%-ot használunk (osztályarányosan, véletlenszerűen). Minden forrásra
ugyanaz a 4 osztályozó (logreg, SVM, RF, XGBoost) tanul, a keresztvalidációban leggyakrabban
választott beállításokkal; a hang ág az AST és a MERT átlaga, a rendszer ehhez veszi hozzá
a dalszöveget és a MIDI-t (késői fúzió), mint az appban.

Mit mutat?
  * Ha a teszt-eredmény a 100%-nál még emelkedik: több adat valószínűleg segítene.
  * Ha a tanító- és a teszt-eredmény között nagy a rés: a modell túlilleszt (variancia),
    erősebb regularizáció vagy több adat kell; ha mindkettő alacsony: a jellemzők a szűk keresztmetszet.

Kimenet: reports/learning_curve.md, reports/learning_curve.csv (foldonként), reports/figures/13_tanulasi_gorbe.png

Futtatás:
    python scripts/learning_curve.py
    python scripts/learning_curve.py --plot-only   (csak az ábra, a mentett CSV-ből)
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_mpnet import common_params  # noqa: E402

from mer import config, data, evaluate, fusion  # noqa: E402
from mer.models import classical  # noqa: E402

FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
MODELS = ("logreg", "svm", "rf", "xgb")
SOURCES = ("ast", "mert", "lyrics", "midi")
REPORT = config.ROOT / "reports" / "learning_curve.md"
FIGURE = config.ROOT / "reports" / "figures" / "13_tanulasi_gorbe.png"
TABLE = config.ROOT / "reports" / "learning_curve.csv"


def subsample(ids: pd.Index, labels: pd.Series, fraction: float, seed: int) -> pd.Index:
    """Osztályonként ugyanakkora arány a tanító dalokból."""
    if fraction >= 1.0:
        return ids
    rng = np.random.default_rng(seed)
    kept = [rng.choice(group, max(1, round(len(group) * fraction)), replace=False)
            for _, group in pd.Series(ids, index=ids).groupby(labels.loc[ids].to_numpy())]
    return pd.Index(np.concatenate(kept))


def run(fold: int, fraction: float, features: dict, splits: pd.DataFrame, params: dict) -> dict:
    train_all = splits.index[splits["fold"] != fold]
    train_ids = subsample(train_all, splits["cluster"], fraction, config.SEED + fold)
    proba_test, proba_train = {}, {}
    for source, x in features.items():
        train = x.index.intersection(train_ids)
        test = x.index[splits.loc[x.index, "fold"] == fold]
        y = splits.loc[train, "cluster"].to_numpy() - 1
        on_test, on_train = [], []
        for model in MODELS:
            fitted = classical.build(model, config.SEED + fold).set_params(**params[source, model])
            fitted.fit(x.loc[train].to_numpy(), y)
            on_test.append(fitted.predict_proba(x.loc[test].to_numpy()))
            on_train.append(fitted.predict_proba(x.loc[train].to_numpy()))
        proba_test[source] = pd.DataFrame(np.mean(on_test, 0), index=test, columns=evaluate.PROBA_COLUMNS)
        proba_train[source] = pd.DataFrame(np.mean(on_train, 0), index=train, columns=evaluate.PROBA_COLUMNS)

    def systems(p: dict) -> dict:
        audio = fusion.late_fusion([p["ast"], p["mert"]])
        return {"AST": p["ast"], "MERT": p["mert"], "AST + MERT (hang ág)": audio,
                "Teljes rendszer (+ szöveg + MIDI)": fusion.late_fusion([audio, p["lyrics"], p["midi"]])}

    row = {"fold": fold, "fraction": fraction, "n_train": len(train_ids)}
    for part, probas in (("test", proba_test), ("train", proba_train)):
        for name, proba in systems(probas).items():
            y = splits.loc[proba.index, "cluster"].to_numpy() - 1
            row[f"{part}|{name}"] = f1_score(y, proba.to_numpy().argmax(1), average="macro")
    return row


def figure(table: pd.DataFrame, names: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    x = table.groupby("fraction")["n_train"].mean()
    for color, name in zip(colors, names):
        test = table.groupby("fraction")[f"test|{name}"]
        ax.errorbar(x, test.mean(), yerr=test.std(), marker="o", color=color, capsize=3, label=f"{name} – teszt")
        ax.plot(x, table.groupby("fraction")[f"train|{name}"].mean(), "--", color=color, alpha=0.6,
                label=f"{name} – tanító")
    ax.axhline(0.2, color="grey", lw=0.8, ls=":")
    ax.text(x.iloc[0], 0.21, "vak tippelés", color="grey", fontsize=8)
    ax.set_xlabel("Tanító dalok száma (foldonként)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Tanulási görbe: több adattal mennyit javul?")
    ax.set_ylim(0.15, 1.05)
    ax.legend(fontsize=7, ncol=2, loc="center", bbox_to_anchor=(0.5, 0.74))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    if parser.parse_args().plot_only:
        table = pd.read_csv(TABLE)
        figure(table, [c.split("|", 1)[1] for c in table.columns if c.startswith("test|")])
        return
    splits = data.load_splits().set_index("song_id")
    features = {s: data.load_features(s) for s in SOURCES}
    params = {(s, m): common_params(s, m) for s in SOURCES for m in MODELS}
    jobs = [(k, f) for f in FRACTIONS for k in range(config.N_FOLDS)]
    rows = Parallel(n_jobs=-1, verbose=5)(delayed(run)(k, f, features, splits, params) for k, f in jobs)
    table = pd.DataFrame(rows)
    table.to_csv(TABLE, index=False)
    names = [c.split("|", 1)[1] for c in table.columns if c.startswith("test|")]
    figure(table, names)

    grouped = table.groupby("fraction")
    lines = ["| Tanító rész | Dal | " + " | ".join(names) + " |", "| --- | --- | " + " | ".join("---" for _ in names) + " |"]
    for fraction, group in grouped:
        cells = [f"{group[f'test|{n}'].mean():.3f} ({group[f'train|{n}'].mean():.2f})" for n in names]
        lines.append(f"| {fraction:.0%} | {group['n_train'].mean():.0f} | " + " | ".join(cells) + " |")
    first, last = grouped.mean().iloc[[-2, -1]].filter(like="test|").to_numpy()
    report = "\n".join([
        "# Tanulási görbe: több adattal mennyit javulna?",
        "",
        "Generálta: `scripts/learning_curve.py`. A rögzített 5 foldon a teszt fold változatlan, a tanító részből "
        "osztályarányosan 20–100%-ot használunk. Forrásonként logreg, SVM, RF és XGBoost átlaga, a "
        "keresztvalidációban választott beállításokkal. A cellákban a teszt macro-F1 foldátlaga, zárójelben "
        "ugyanez a tanító dalokon (a kettő közti rés a túlillesztés mértéke).",
        "",
        *lines,
        "",
        f"![Tanulási görbe](figures/{FIGURE.name})",
        "",
        "A 80%-ról 100%-ra lépés változása (teszt macro-F1): "
        + ", ".join(f"{n}: {b - a:+.3f}" for n, a, b in zip(names, first, last)) + ".",
        "",
    ])
    REPORT.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
