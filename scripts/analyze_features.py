"""F4: a kinyert jellemzők vizsgálata.

Kimenet:
    reports/feature_analysis.md    – korreláció, kiugró értékek, PCA, döntések
    reports/dropped_features.json  – a tanításnál eldobandó oszlopok forrásonként

Futtatás:
    python scripts/analyze_features.py
"""

import json

import pandas as pd
from sklearn.feature_selection import f_classif

from mer import config, data
from mer.features import selection

SOURCES = {
    "audio": config.AUDIO_FEATURES,
    "midi": config.MIDI_FEATURES,
    "lyrics": config.LYRICS_EMBEDDINGS,
}


def _top_anova(features: pd.DataFrame, labels: pd.Series, n: int = 10) -> str:
    scores, p_values = f_classif(features, labels)
    table = pd.DataFrame({"F": scores, "p": p_values}, index=features.columns)
    table = table.sort_values("F", ascending=False).head(n)
    lines = ["| Jellemző | F | p |", "| --- | --- | --- |"]
    lines += [f"| {name} | {row.F:.1f} | {row.p:.1e} |" for name, row in table.iterrows()]
    return "\n".join(lines)


def analyze(name: str, frame: pd.DataFrame, labels: pd.Series) -> tuple[str, list[str]]:
    features = frame.drop(columns=["song_id"])
    # A MiniLM három dimenziója gyakorlatilag 0: a skálázás ezt a zajt felnagyítaná
    constant = list(features.columns[features.std() < selection.MIN_STD])
    usable = features.drop(columns=constant)
    # Az embedding dimenziói önmagukban nem értelmezhetők, ott nem szűrünk oszlopot
    dropped = {} if name == "lyrics" else selection.correlated_columns(usable)

    outliers = selection.iqr_outliers(usable)
    extreme = selection.iqr_outliers(usable, k=3.0)
    per_song = outliers.mean(axis=1)

    lines = [
        f"## {name}",
        "",
        f"- {len(features)} dal, {features.shape[1]} jellemző",
        f"- Konstans oszlop: {len(constant)}",
        f"- Kiugró értékek (1,5·IQR): {outliers.to_numpy().mean():.1%}; szélsőséges (3·IQR): {extreme.to_numpy().mean():.1%}",
        f"- Legkiugróbb dal: {frame.loc[per_song.idxmax(), 'song_id']} (jellemzőinek {per_song.max():.0%}-a kiugró)",
        f"- PCA: 90% varianciához {selection.pca_components_for(usable, 0.90)}, 95%-hoz {selection.pca_components_for(usable, 0.95)} főkomponens kell",
    ]
    if name != "lyrics":
        lines += [f"- Erősen korrelált (|r| ≥ {selection.CORRELATION_THRESHOLD}), eldobva: {len(dropped)}", ""]
        if dropped:
            lines += ["| Eldobott | Megtartott párja | \\|r\\| |", "| --- | --- | --- |"]
            lines += [f"| {col} | {keep} | {r:.3f} |" for col, (keep, r) in dropped.items()]
        lines += ["", "**A klaszterekkel legerősebben összefüggő jellemzők (ANOVA):**", "",
                  _top_anova(usable.drop(columns=list(dropped)), labels)]
    lines.append("")
    return "\n".join(lines), constant + list(dropped)


def main() -> None:
    clusters = data.load_index().set_index("song_id")["cluster"]
    sections, dropped = [], {}
    for name, path in SOURCES.items():
        frame = pd.read_parquet(path)
        section, dropped[name] = analyze(name, frame, frame["song_id"].map(clusters))
        sections.append(section)

    report = "\n".join([
        "# Jellemzők vizsgálata (F4)",
        "",
        "Generálta: `scripts/analyze_features.py`.",
        "",
        "## Döntések",
        "",
        "- **Korreláció:** a gyakorlatilag konstans és az |r| ≥ 0,95 oszlopokat eldobjuk (`dropped_features.json`).",
        "- **Kiugró értékek:** megtartjuk. Valódi dalok szélsőséges értékei, nem mérési hibák; a betöltés hibáit az F1 kiszűrte.",
        "- **Skálázás:** `StandardScaler` a pipeline-ban, csak a train foldon illesztve. Az SVM-hez, a kNN-hez és a logisztikus regresszióhoz kell.",
        "- **PCA:** a tanításnál opcionális hiperparaméter, az ábrákhoz az F5 használja.",
        "",
        *sections,
    ])
    config.FEATURE_ANALYSIS_MD.write_text(report, encoding="utf-8")
    config.DROPPED_FEATURES_JSON.write_text(json.dumps(dropped, indent=2), encoding="utf-8")
    print({name: len(cols) for name, cols in dropped.items()})


if __name__ == "__main__":
    main()
