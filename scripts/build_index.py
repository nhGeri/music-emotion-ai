"""F1: adatleltár építése és ellenőrzése.

Kimenet:
    data/interim/index.csv       – dalonként egy sor (címke, metaadat, utak, validálás)
    reports/data_inventory.md    – emberi olvasásra szánt összefoglaló

Futtatás:
    python scripts/build_index.py
"""

import argparse

import pandas as pd

from mer import config, data


def _modality_table(index: pd.DataFrame) -> str:
    rows = []
    for modality in config.MODALITIES:
        present = index[f"{modality}_path"].notna().sum()
        ok = index[f"has_{modality}"].sum()
        rows.append(f"| {modality} | {present} | {ok} | {present - ok} |")
    return "\n".join(
        ["| Modalitás | Fájl | Érvényes | Hibás |", "| --- | --- | --- | --- |", *rows]
    )


def _overlap_table(index: pd.DataFrame) -> str:
    a, l, m = index["has_audio"], index["has_lyrics"], index["has_midi"]
    combos = {
        "csak audio": a & ~l & ~m,
        "audio + dalszöveg": a & l & ~m,
        "audio + MIDI": a & ~l & m,
        "mindhárom": a & l & m,
    }
    lines = ["| Kombináció | Dalok |", "| --- | --- |"]
    lines += [f"| {name} | {int(mask.sum())} |" for name, mask in combos.items()]
    return "\n".join(lines)


def _cluster_table(index: pd.DataFrame) -> str:
    table = pd.DataFrame(
        {
            "összes": index.groupby("cluster").size(),
            "dalszöveggel": index[index.has_lyrics].groupby("cluster").size(),
            "MIDI-vel": index[index.has_midi].groupby("cluster").size(),
            "mindhárom": index[index.has_audio & index.has_lyrics & index.has_midi]
            .groupby("cluster")
            .size(),
        }
    ).fillna(0).astype(int)
    lines = ["| Klaszter | " + " | ".join(table.columns) + " |", "|" + " --- |" * (len(table.columns) + 1)]
    for cluster, row in table.iterrows():
        lines.append(f"| {cluster} – {config.CLUSTERS[cluster]} | " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def _problems(index: pd.DataFrame) -> str:
    lines = []
    for modality in config.MODALITIES:
        bad = index[index[f"{modality}_path"].notna() & ~index[f"{modality}_ok"]]
        for _, row in bad.iterrows():
            lines.append(f"- Hibás {modality} `{row.song_id}`: {row[f'{modality}_error']}")
    for ids in data.duplicate_groups(index, "audio_md5"):
        lines.append(f"- Bájtra azonos audio: {', '.join(ids)}")
    return "\n".join(lines) if lines else "Nincs betölthetetlen vagy bájtra azonos fájl."


def _duplicates(index: pd.DataFrame) -> str:
    dups = index[index.duplicated("dup_group", keep=False)].sort_values(["dup_group", "song_id"])
    if dups.empty:
        return "Nincs duplikált dal."
    lines = [
        "Ugyanaz a dal több azonosító alatt (eltérő mp3 kódolás / kivágás, azonos szöveg vagy cím).",
        "A splitelésnél a `dup_group` oszlop szerint egy foldba kerülnek.",
        "",
        "| Csoport | song_id-k | Előadó – cím | Klaszterek | Ütközés |",
        "| --- | --- | --- | --- | --- |",
    ]
    for group, rows in dups.groupby("dup_group"):
        first = rows.iloc[0]
        conflict = "**igen**" if rows["label_conflict"].iloc[0] else "nem"
        lines.append(
            f"| {group} | {', '.join(rows.song_id)} | {first.artist} – {first.title} "
            f"| {', '.join(map(str, rows.cluster))} | {conflict} |"
        )
    return "\n".join(lines)


def write_inventory(index: pd.DataFrame) -> str:
    dur = index["audio_duration"]
    return f"""# Adatleltár (F1)

Forrás: MIREX-like Mood Dataset (Panda et al., 2013), Kaggle `imsparsh/multimodal-mirex-emotion-dataset`, CC BY-NC-SA 4.0.
Generálta: `scripts/build_index.py`.

## Modalitások

{_modality_table(index)}

## Modalitás-átfedés

{_overlap_table(index)}

## Klaszter-eloszlás

{_cluster_table(index)}

## Audio

- Hossz: {dur.min():.1f}–{dur.max():.1f} s (medián {dur.median():.1f} s); {(dur < config.CLIP_SECONDS - 1).sum()} klip rövidebb 29 s-nál → a feldolgozásnál 30 s-ra paddeljük
- Előadók száma: {index['artist'].nunique()} ({index['artist'].isna().sum()} dalnál hiányzik)
- Évek: {index['year'].min()}–{index['year'].max()}

## Dalszöveg

- Szavak száma: {index['lyrics_words'].min():.0f}–{index['lyrics_words'].max():.0f} (medián {index['lyrics_words'].median():.0f})

## MIDI

- Hangjegyek száma: {index['midi_notes'].min():.0f}–{index['midi_notes'].max():.0f} (medián {index['midi_notes'].median():.0f})
- Hossz: {index['midi_duration'].min():.0f}–{index['midi_duration'].max():.0f} s (a MIDI a teljes dalt tartalmazhatja, nem csak a 30 s-os klipet)

## Duplikált dalok

{_duplicates(index)}

## Hibás fájlok

{_problems(index)}

Megjegyzés: a 009 és 097 MIDI-ben 127 feletti adatbájt van; a `data.load_midi` ezeket
levágja (mido `clip=True`), így mindkettő betölthető.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    index = data.mark_duplicates(data.validate(data.build_index(), n_jobs=args.n_jobs))
    config.INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    index.to_csv(config.INDEX_CSV, index=False)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.INVENTORY_MD.write_text(write_inventory(index), encoding="utf-8")

    print(f"{len(index)} dal -> {config.INDEX_CSV.relative_to(config.ROOT)}")
    print(index[[f"has_{m}" for m in config.MODALITIES]].sum().to_string())
    print(f"Leltár -> {config.INVENTORY_MD.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
