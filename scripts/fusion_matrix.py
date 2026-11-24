"""F11 kísérleti mátrix: minden forrás-kombináció korai és késői fúzióval,
ugyanazon a közös dalhalmazon (ahol mindhárom modalitás megvan).

Oszlopok:
- korai fúzió: a jellemzők összefűzése, logisztikus regresszió
- késői fúzió: a forrásonkénti logisztikus regressziók valószínűségeinek átlaga
- késői fúzió (4 modell): forrásonként 4 modell (logreg, SVM, RF, XGBoost) átlaga,
  majd a források átlaga – ez a fuse.py rendszere

A korai és a késői oszlop ugyanazt a modellt használja, így csak a fúzió módja
különbözik. A mátrix kétszer készül: az audio a kézi jellemzőkből, illetve az
előtanított AST-ből.

Kimenet: reports/fusion_matrix.md

Futtatás (a scripts/train.py után):
    python scripts/fusion_matrix.py
"""

import itertools

import numpy as np
import pandas as pd

from mer import config, data, evaluate, fusion

MODELS = ("logreg", "svm", "rf", "xgb")
LETTERS = {"A": "audio", "L": "lyrics", "M": "midi"}


def combos() -> list[tuple[str, ...]]:
    return [c for n in (1, 2, 3) for c in itertools.combinations("ALM", n)]


def predictions(source: str, models) -> pd.DataFrame:
    frames = [
        pd.read_parquet(config.PREDICTIONS_DIR / f"{source}_{m}.parquet")[evaluate.PROBA_COLUMNS]
        for m in models
    ]
    return fusion.late_fusion(frames)


def early_fusion(sources: list[str], splits: pd.DataFrame, common: pd.Index) -> pd.DataFrame:
    """Összefűzött jellemzők; tanítás a kombináció összes dalán, mérés a közös dalokon."""
    features = pd.concat([data.load_features(s).add_prefix(f"{s}:") for s in sources], axis=1, join="inner")
    songs = splits.loc[features.index]
    x, y = features.to_numpy(), songs["cluster"].to_numpy() - 1
    groups, folds = songs["group"].to_numpy(), songs["fold"].to_numpy()
    parts = []
    for k in sorted(set(folds)):
        train = folds != k
        test = (folds == k) & features.index.isin(common)
        search = evaluate.fit_fold("logreg", x[train], y[train], groups[train], seed=config.SEED + int(k))
        parts.append(pd.DataFrame(search.predict_proba(x[test]), index=features.index[test], columns=evaluate.PROBA_COLUMNS))
    return pd.concat(parts).sort_index()


def scores(proba: pd.DataFrame, splits: pd.DataFrame) -> tuple[float, float, float]:
    songs = splits.loc[proba.index]
    y, folds = songs["cluster"].to_numpy() - 1, songs["fold"].to_numpy()
    rows = pd.DataFrame([evaluate.metrics(y[folds == k], proba.to_numpy()[folds == k]) for k in sorted(set(folds))])
    return rows["macro_f1"].mean(), rows["macro_f1"].std(), rows["accuracy"].mean()


def cell(values: tuple[float, float, float]) -> str:
    f1, sd, acc = values
    return f"{f1:.3f} ± {sd:.3f} ({acc:.0%})"


def matrix(audio_source: str, splits: pd.DataFrame, common: pd.Index) -> tuple[str, dict]:
    sources = {**LETTERS, "A": audio_source}
    lines = [
        "| Források | Korai fúzió (logreg) | Késői fúzió (logreg) | Késői fúzió (4 modell) |",
        "| --- | --- | --- | --- |",
    ]
    raw = {}
    for combo in combos():
        names = [sources[c] for c in combo]
        early = early_fusion(names, splits, common)
        late = fusion.late_fusion([predictions(n, ("logreg",)).loc[common] for n in names])
        ensemble = fusion.late_fusion([predictions(n, MODELS).loc[common] for n in names])
        raw["+".join(combo)] = {"early": scores(early, splits), "late": scores(late, splits), "ensemble": scores(ensemble, splits)}
        r = raw["+".join(combo)]
        lines.append(f"| {' + '.join(combo)} | {cell(r['early'])} | {cell(r['late'])} | {cell(r['ensemble'])} |")
        print(audio_source, "+".join(combo), {k: round(v[0], 3) for k, v in r.items()}, flush=True)
    return "\n".join(lines), raw


def main() -> None:
    splits = data.load_splits().set_index("song_id")
    common = splits.index[splits["has_lyrics"] & splits["has_midi"]]
    table_hand, _ = matrix("audio", splits, common)
    table_ast, _ = matrix("ast", splits, common)
    report = "\n".join([
        "# Kísérleti mátrix (F11)",
        "",
        "Generálta: `scripts/fusion_matrix.py`.",
        "",
        f"Minden cella ugyanazon a **{len(common)} dalon** mér, amelyekhez hang, dalszöveg és MIDI is van, így a sorok összevethetők. "
        "A tanítás mindig a kombináció összes elérhető dalán történik (pl. A + L esetén 753 dalon), csak a mérés szűkül a közös dalokra. "
        "Érték: macro-F1 ± szórás az 5 foldon, zárójelben az első tipp pontossága. "
        "A foldonként kb. 38 tesztdal miatt a szórás nagy, kb. 0,05 alatti különbség nem tekinthető valódinak.",
        "",
        "Jelölés: A = audio, L = dalszöveg, M = MIDI. Egy forrásnál a korai és a késői logreg oszlop ugyanazt a modellt jelenti.",
        "",
        "## Audio = kézi jellemzők",
        "",
        table_hand,
        "",
        "## Audio = előtanított AST jellemzők",
        "",
        table_ast,
        "",
    ])
    (config.REPORTS_DIR / "fusion_matrix.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
