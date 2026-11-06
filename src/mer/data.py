"""Adatleltár: a nyers dataset fájljainak összepárosítása és ellenőrzése.

A címkék forrása a `split-by-categories-audio.bat`, mert az fájlnévenként,
egyértelműen megadja a klasztert és az alkategóriát
(`move 001.mp3 "Cluster 1\\Boisterous\\001.mp3"`). A `clusters.txt` és a
`categories.txt` ugyanezt sorrend alapján tartalmazza – ezzel keresztellenőrzünk.
"""

from __future__ import annotations

import hashlib
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from mer import config

_MOVE_RE = re.compile(r'move\s+(\d{3})\.mp3\s+"Cluster (\d)\\([^\\]+)\\')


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


def mark_duplicates(index: pd.DataFrame) -> pd.DataFrame:
    """`dup_group`: ugyanaz a dal több song_id alatt (azonos dalszöveg/MIDI vagy
    azonos cím + előadó). A splitelésnél egy csoport egy foldba kerül.
    `label_conflict`: a csoporton belül eltér a klaszter."""
    out = index.copy()
    parent = {sid: sid for sid in out["song_id"]}

    def find(x: str) -> str:
        while parent[x] != x:
            x = parent[x]
        return x

    keys = out.assign(title_artist=_title_key(out) + "|" + out["artist"].str.lower())
    for column in ("lyrics_md5", "midi_md5", "title_artist"):
        if column not in keys:
            continue
        for ids in duplicate_groups(keys, column):
            for other in ids[1:]:
                parent[find(other)] = find(ids[0])

    out["dup_group"] = [find(sid) for sid in out["song_id"]]
    n_clusters = out.groupby("dup_group")["cluster"].transform("nunique")
    out["label_conflict"] = n_clusters > 1
    return out


def load_index() -> pd.DataFrame:
    return pd.read_csv(config.INDEX_CSV, dtype={"song_id": str})
