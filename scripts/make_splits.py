"""F5: rögzített foldok és a kiértékelési protokoll.

Kimenet:
    data/interim/splits.csv        – a kísérletekben részt vevő dalok és a foldjaik
    reports/evaluation_protocol.md – metrikák, kizárások, foldok eloszlása

Futtatás:
    python scripts/make_splits.py
"""

import pandas as pd

from mer import config, data


def _table(frame: pd.DataFrame) -> str:
    frame = frame.reset_index()
    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |"]
    lines.append("| " + " | ".join("---" for _ in frame.columns) + " |")
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def fold_summary(splits: pd.DataFrame) -> pd.DataFrame:
    complete = splits["has_lyrics"] & splits["has_midi"]
    summary = pd.DataFrame({
        "Dal": splits.groupby("fold").size(),
        "Dalszöveg": splits[splits["has_lyrics"]].groupby("fold").size(),
        "MIDI": splits[splits["has_midi"]].groupby("fold").size(),
        "Mindhárom": splits[complete].groupby("fold").size(),
    })
    summary.index.name = "Fold"
    return summary


def per_cluster(splits: pd.DataFrame) -> pd.DataFrame:
    table = pd.crosstab(splits["fold"], splits["cluster"])
    table.columns = [f"K{c}" for c in table.columns]
    table.index.name = "Fold"
    return table


def report(index: pd.DataFrame, splits: pd.DataFrame, excluded: pd.Series) -> str:
    songs = index.set_index("song_id").loc[excluded.index]
    dropped = pd.DataFrame({"Cím": songs["title"], "Klaszter": songs["cluster"], "Ok": excluded})
    dropped.index.name = "Dal"
    n_multi = (splits["group"].value_counts() > 1).sum()
    return "\n".join([
        "# Kiértékelési protokoll (F5)",
        "",
        "Generálta: `scripts/make_splits.py`.",
        "",
        "## Metrikák",
        "",
        "- **Fő metrika: macro-F1**, mert a klaszterek mérete eltér, és mindegyik egyformán számít.",
        "- Mellette: accuracy, klaszterenkénti precision és recall, konfúziós mátrix, ROC/AUC (egy a többi ellen), top-2 pontosság.",
        "- Az eredményt az 5 fold átlagaként és szórásaként közöljük.",
        "",
        "## Felosztás",
        "",
        f"- `StratifiedGroupKFold`, {config.N_FOLDS} fold, seed {config.SEED}.",
        "- Rétegzés: klaszter + `has_midi`. A csoportok miatt ez közelítő, ezért az alábbi táblák a tényleges eloszlást mutatják.",
        f"- Csoport: azonos dal vagy azonos előadó. {splits['group'].nunique()} csoport, ebből {n_multi} többdalos; egy csoport mindig egy foldba kerül.",
        "- Minden kísérlet ugyanezeket a foldokat használja; egy modalitás a foldon belül a neki elérhető dalokat kapja.",
        "- A skálázást és minden tanítható lépést csak a tanító foldokon illesztünk.",
        "",
        f"## Kizárt dalok ({len(excluded)})",
        "",
        f"{len(index)} dalból {len(splits)} marad. A feature-fájlok változatlanok, a kizárást a `splits.csv` intézi.",
        "",
        _table(dropped),
        "",
        "## Foldok",
        "",
        _table(fold_summary(splits)),
        "",
        "**Összes dal klaszterenként:**",
        "",
        _table(per_cluster(splits)),
        "",
        "**MIDI-s dalok klaszterenként:**",
        "",
        _table(per_cluster(splits[splits["has_midi"]])),
        "",
    ])


def main() -> None:
    index = data.load_index()
    excluded = data.excluded_songs(index)
    splits = data.make_splits(index)
    splits.to_csv(config.SPLITS_CSV, index=False)
    config.PROTOCOL_MD.write_text(report(index, splits, excluded), encoding="utf-8")
    print(f"{len(splits)} dal, {splits['group'].nunique()} csoport -> {config.SPLITS_CSV.name}")
    print(fold_summary(splits))
    print(per_cluster(splits[splits["has_midi"]]))


if __name__ == "__main__":
    main()
