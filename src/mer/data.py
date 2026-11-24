"""Adatleltár: a nyers dataset fájljainak összepárosítása és ellenőrzése.

A címkék forrása a `split-by-categories-audio.bat`, mert az fájlnévenként,
egyértelműen megadja a klasztert és az alkategóriát
(`move 001.mp3 "Cluster 1\\Boisterous\\001.mp3"`). A `clusters.txt` és a
`categories.txt` ugyanezt sorrend alapján tartalmazza – ezzel keresztellenőrzünk.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from mer import config

_MOVE_RE = re.compile(r'move\s+(\d{3})\.mp3\s+"Cluster (\d)\\([^\\]+)\\')
_ARTIST_SEPARATOR = re.compile(r"\s(?:&|and|feat\.?|featuring|with)\s")
# Elírások a metaadatban, amiket a normalizálás nem old meg (kulcs → helyes kulcs)
ARTIST_ALIASES = {"division jou": "division joy", "cash johnny r": "cash johnny"}


def read_text(path: Path) -> str:
    """Dalszöveg beolvasása: a fájlok többsége ASCII, néhány UTF-8 vagy latin-1."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc).replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _rel(path: Path) -> str:
    return path.relative_to(config.ROOT).as_posix()


def read_labels(dataset_dir: Path = config.DATASET_DIR) -> pd.DataFrame:
    """song_id → cluster, category a .bat szkriptből, keresztellenőrizve a txt fájlokkal."""
    bat = (dataset_dir / "split-by-categories-audio.bat").read_text(encoding="latin-1")
    rows = [
        {"song_id": sid, "cluster": int(cl), "category": cat.strip()}
        for sid, cl, cat in _MOVE_RE.findall(bat)
    ]
    labels = pd.DataFrame(rows).sort_values("song_id").reset_index(drop=True)

    clusters = (dataset_dir / "clusters.txt").read_text(encoding="latin-1").split()
    clusters = [int(c) for c in clusters if c.isdigit()]
    categories = [
        line.strip()
        for line in (dataset_dir / "categories.txt").read_text(encoding="latin-1").splitlines()
        if line.strip()
    ]
    if len(clusters) != len(labels) or len(categories) != len(labels):
        raise ValueError("A clusters.txt / categories.txt sorszáma eltér a .bat-tól")
    if clusters != labels["cluster"].tolist():
        raise ValueError("A clusters.txt sorrendje nem egyezik a .bat címkéivel")
    # A categories.txt-ben a kis-/nagybetű eltérhet (pl. 'whimsical'), ezért így hasonlítunk
    if [c.lower() for c in categories] != labels["category"].str.lower().tolist():
        raise ValueError("A categories.txt sorrendje nem egyezik a .bat címkéivel")
    return labels


def read_metadata(dataset_dir: Path = config.DATASET_DIR) -> pd.DataFrame:
    """Cím, előadó, album, év a `dataset info.csv`-ből (UTF-16, ';' elválasztó).

    Nem `pd.read_csv`-vel olvassuk, mert egy címben is van ';' (782.mp3), ezért
    jobbról bontunk: a cím utáni 8 mező fix, a maradék a cím.
    """
    lines = (dataset_dir / "dataset info.csv").read_text(encoding="utf-16").splitlines()
    header = [h.strip().lower() for h in lines[0].rstrip(";").split(";")]
    rows = [line.rstrip(";").rsplit(";", len(header) - 1) for line in lines[1:] if line.strip()]
    meta = pd.DataFrame(rows, columns=header).apply(lambda col: col.str.strip())
    meta = meta.replace("", pd.NA)  # 6 dalnál üres az előadó
    meta["song_id"] = meta["filename"].str.strip().str.replace(".mp3", "", regex=False)
    meta["year"] = pd.to_numeric(meta["year"], errors="coerce").astype("Int64")
    return meta[["song_id", "title", "artist", "album", "year"]]


def build_index(dataset_dir: Path = config.DATASET_DIR) -> pd.DataFrame:
    """Egy sor dalonként: címke, metaadat és a három modalitás fájlútja."""
    index = read_labels(dataset_dir).merge(read_metadata(dataset_dir), on="song_id", how="left")
    for modality, folder, ext in (
        ("audio", "Audio", "mp3"),
        ("lyrics", "Lyrics", "txt"),
        ("midi", "MIDIs", "mid"),
    ):
        paths = [dataset_dir / folder / f"{sid}.{ext}" for sid in index["song_id"]]
        index[f"has_{modality}"] = [p.exists() for p in paths]
        index[f"{modality}_path"] = [_rel(p) if p.exists() else None for p in paths]
    return index


# --- Validálás -------------------------------------------------------------


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def check_audio(path: Path) -> dict:
    import librosa

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y, sr = librosa.load(path, sr=config.SAMPLE_RATE, mono=True)
    except Exception as exc:  # noqa: BLE001 – minden betöltési hibát jelezni akarunk
        return {"audio_ok": False, "audio_error": type(exc).__name__}
    rms = float(np.sqrt(np.mean(y**2))) if y.size else 0.0
    return {
        "audio_ok": y.size > 0 and rms > 1e-4,
        "audio_error": None if rms > 1e-4 else "silent",
        "audio_duration": y.size / sr,
        "audio_rms": rms,
        "audio_md5": _md5(path),
    }


def check_lyrics(path: Path) -> dict:
    text = read_text(path)
    n_words = len(re.findall(r"[A-Za-z']+", text))
    return {
        "lyrics_ok": n_words >= 10,
        "lyrics_error": None if n_words >= 10 else "too_short",
        "lyrics_words": n_words,
        "lyrics_md5": hashlib.md5(text.strip().lower().encode()).hexdigest(),
    }


def load_midi(path: Path):
    """PrettyMIDI betöltés; ha a fájlban 127 feletti adatbájt van (009, 097),
    a mido `clip=True` módjával levágjuk a hibás bájtokat és úgy olvassuk be."""
    import io

    import mido
    import pretty_midi

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pretty_midi.PrettyMIDI(str(path))
        except (OSError, ValueError):
            buf = io.BytesIO()
            mido.MidiFile(str(path), clip=True).save(file=buf)
            buf.seek(0)
            return pretty_midi.PrettyMIDI(buf)


def check_midi(path: Path) -> dict:
    try:
        pm = load_midi(path)
    except Exception as exc:  # noqa: BLE001
        return {"midi_ok": False, "midi_error": type(exc).__name__}
    n_notes = sum(len(inst.notes) for inst in pm.instruments if not inst.is_drum)
    return {
        "midi_ok": n_notes > 0,
        "midi_error": None if n_notes > 0 else "no_pitched_notes",
        "midi_notes": n_notes,
        "midi_duration": pm.get_end_time(),
        "midi_instruments": len(pm.instruments),
        "midi_md5": _md5(path),
    }


_CHECKS = {"audio": check_audio, "lyrics": check_lyrics, "midi": check_midi}


def validate(index: pd.DataFrame, n_jobs: int = -1) -> pd.DataFrame:
    """Minden meglévő fájl betöltése; a hibás fájloknál a `has_*` hamisra vált."""
    from joblib import Parallel, delayed

    out = index.copy()
    for modality, check in _CHECKS.items():
        mask = out[f"has_{modality}"]
        paths = [config.ROOT / p for p in out.loc[mask, f"{modality}_path"]]
        results = Parallel(n_jobs=n_jobs)(delayed(check)(p) for p in paths)
        checked = pd.DataFrame(results, index=out.index[mask])
        out = out.join(checked)
        out[f"{modality}_ok"] = out[f"{modality}_ok"].fillna(False).astype(bool)
        out[f"has_{modality}"] = out[f"has_{modality}"] & out[f"{modality}_ok"]
    return out


def duplicate_groups(index: pd.DataFrame, column: str) -> list[list[str]]:
    """Azonos hash-ű (vagy azonos értékű) fájlok song_id csoportjai."""
    groups = index.dropna(subset=[column]).groupby(column)["song_id"].apply(list)
    return [ids for ids in groups if len(ids) > 1]


def _title_key(index: pd.DataFrame) -> pd.Series:
    return index["title"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)


def _connect(items: list, links: Iterable[list]) -> dict:
    """Összefüggő csoportok: elem → a csoportja képviselője."""
    parent = {item: item for item in items}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for ids in links:
        for other in ids[1:]:
            parent[find(other)] = find(ids[0])
    return {item: find(item) for item in items}


def mark_duplicates(index: pd.DataFrame) -> pd.DataFrame:
    """`dup_group`: ugyanaz a dal több song_id alatt (azonos dalszöveg/MIDI vagy
    azonos cím + előadó). A splitelésnél egy csoport egy foldba kerül.
    `label_conflict`: a csoporton belül eltér a klaszter."""
    out = index.copy()
    keys = out.assign(title_artist=_title_key(out) + "|" + out["artist"].str.lower())
    links = [
        ids
        for column in ("lyrics_md5", "midi_md5", "title_artist")
        if column in keys
        for ids in duplicate_groups(keys, column)
    ]
    roots = _connect(list(out["song_id"]), links)
    out["dup_group"] = out["song_id"].map(roots)
    n_clusters = out.groupby("dup_group")["cluster"].transform("nunique")
    out["label_conflict"] = n_clusters > 1
    return out


def artist_keys(name: object) -> list[str]:
    """Egy előadó-mező normalizált nevei, közreműködőnként egy.

    A szavak sorba rendezése egyenlővé teszi a „Dury, Ian” és az „Ian Dury”
    alakot. Az „&” utáni rész (kísérő zenekar) elmarad. Ha ettől két előadó
    tévesen összeesik, az csak szigorúbb szétválasztást jelent.
    """
    if not isinstance(name, str):
        return []
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"\[[^\]]*\]", " ", text).replace("ac/dc", "ac dc")
    keys = []
    for part in text.split("/"):
        lead = _ARTIST_SEPARATOR.split(part)[0]
        key = " ".join(sorted(set(re.findall(r"[a-z0-9]+", lead)) - {"the"}))
        if key:
            keys.append(ARTIST_ALIASES.get(key, key))
    return keys


def split_groups(index: pd.DataFrame) -> pd.Series:
    """Egyetlen csoportazonosító a `StratifiedGroupKFold`-hoz.

    Az azonos dalok és az azonos előadók dalai egy csoportba kerülnek. A
    duplikátumok a kizárás előtt is kötnek: így ér össze az előadó két olyan
    írásmódja, amit a normalizálás nem ismer fel.
    """
    ids = list(index["song_id"])
    by_artist: dict[str, list[str]] = {}
    for song_id, name in zip(ids, index["artist"]):
        for key in artist_keys(name):
            by_artist.setdefault(key, []).append(song_id)
    by_dup = index.groupby("dup_group")["song_id"].apply(list)
    roots = _connect(ids, [*by_artist.values(), *by_dup])
    labels = {root: i for i, root in enumerate(dict.fromkeys(roots.values()))}
    return pd.Series([labels[roots[i]] for i in ids], index=index.index, name="group")


def excluded_songs(index: pd.DataFrame) -> pd.Series:
    """A kísérletekből kimaradó dalok: song_id → ok.

    Ütköző címkénél a csoport minden tagja kimarad, mert nem tudjuk, melyik
    címke a jó. Azonos címkénél a több modalitású, egyenlőségnél a kisebb
    sorszámú példány marad.
    """
    reasons = {}
    modalities = index[[f"has_{m}" for m in config.MODALITIES]].sum(axis=1)
    ranked = index.assign(_n=modalities).sort_values(["_n", "song_id"], ascending=[False, True])
    for _, group in ranked.groupby("dup_group", sort=False):
        if len(group) == 1:
            continue
        if group["label_conflict"].any():
            reasons.update(dict.fromkeys(group["song_id"], "ütköző címke"))
        else:
            reasons.update(dict.fromkeys(group["song_id"].iloc[1:], "duplikátum"))
    return pd.Series(reasons, name="reason", dtype=object).sort_index()


def make_splits(index: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """Rögzített foldok. A rétegzés klaszter + has_midi szerint történik, mert a
    MIDI-ág csak a kevés MIDI-s dalon mérhető. A kizárt dalok nem szerepelnek."""
    from sklearn.model_selection import StratifiedGroupKFold

    kept = index.assign(group=split_groups(index))
    kept = kept[~kept["song_id"].isin(excluded_songs(index).index)].reset_index(drop=True)
    strata = kept["cluster"].astype(str) + "_" + kept["has_midi"].astype(str)
    folds = StratifiedGroupKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=seed)
    kept["fold"] = -1
    for fold, (_, test) in enumerate(folds.split(kept, strata, kept["group"])):
        kept.loc[test, "fold"] = fold
    columns = ["song_id", "fold", "group", "cluster"] + [f"has_{m}" for m in config.MODALITIES]
    return kept[columns]


def load_index() -> pd.DataFrame:
    return pd.read_csv(config.INDEX_CSV, dtype={"song_id": str})


def load_splits() -> pd.DataFrame:
    return pd.read_csv(config.SPLITS_CSV, dtype={"song_id": str})


def load_features(modality: str) -> pd.DataFrame:
    """Egy modalitás jellemzői a kísérletekben részt vevő dalokra, az F4-ben
    eldobott oszlopok nélkül."""
    dropped = json.loads(config.DROPPED_FEATURES_JSON.read_text(encoding="utf-8"))
    paths = config.FEATURE_FILES[modality]
    paths = paths if isinstance(paths, tuple) else (paths,)
    frame = pd.concat([pd.read_parquet(p).set_index("song_id") for p in paths], axis=1, join="inner")
    kept = frame[frame.index.isin(load_splits()["song_id"])]
    removed = [c for source in dropped.values() for c in source if c in kept.columns]
    return kept.drop(columns=removed).sort_index()
