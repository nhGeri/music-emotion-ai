"""F1: adatleltár tesztek. A dataset-függő tesztek kimaradnak, ha nincs letöltve."""

import pandas as pd
import pytest

from mer import config, data

needs_dataset = pytest.mark.skipif(
    not config.DATASET_DIR.is_dir(), reason="a dataset nincs a data/raw/dataset mappában"
)


def test_read_text_handles_encodings(tmp_path):
    (tmp_path / "utf8.txt").write_bytes("Café\r\nsong".encode("utf-8"))
    (tmp_path / "cp1252.txt").write_bytes("Caf\xe9\rsong".encode("latin-1"))
    assert data.read_text(tmp_path / "utf8.txt") == "Café\nsong"
    assert data.read_text(tmp_path / "cp1252.txt") == "Café\nsong"


def test_mark_duplicates_groups_and_flags_conflicts():
    index = pd.DataFrame(
        {
            "song_id": ["001", "002", "003", "004"],
            "cluster": [1, 2, 3, 3],
            "title": ["Song A", "song a!", "Other", "Third"],
            "artist": ["X", "x", "Y", "Z"],
            "lyrics_md5": [None, None, "h1", "h1"],
            "midi_md5": [None, None, None, None],
        }
    )
    out = data.mark_duplicates(index).set_index("song_id")
    assert out.loc["001", "dup_group"] == out.loc["002", "dup_group"]
    assert out.loc["003", "dup_group"] == out.loc["004", "dup_group"]
    assert out.loc["001", "label_conflict"] and not out.loc["003", "label_conflict"]


@needs_dataset
def test_labels_match_published_counts():
    labels = data.read_labels()
    assert len(labels) == 903
    assert labels.groupby("cluster").size().to_dict() == {1: 170, 2: 164, 3: 215, 4: 191, 5: 163}
    assert labels["category"].nunique() == 28  # 5–6 alkategória klaszterenként


@needs_dataset
def test_metadata_title_with_semicolon():
    meta = data.read_metadata().set_index("song_id")
    assert len(meta) == 903
    assert meta.loc["782", "title"] == "World's a Mess; It's in My Kiss"
    assert meta.loc["782", "artist"] == "X [1]"


@needs_dataset
@pytest.mark.parametrize("song_id", ["009", "097"])
def test_load_midi_recovers_out_of_range_bytes(song_id):
    pm = data.load_midi(config.DATASET_DIR / "MIDIs" / f"{song_id}.mid")
    assert sum(len(i.notes) for i in pm.instruments) > 0


@needs_dataset
def test_index_modality_overlap():
    index = data.build_index()
    assert index[["has_audio", "has_lyrics", "has_midi"]].sum().tolist() == [903, 764, 196]
    assert (index.has_audio & index.has_lyrics & index.has_midi).sum() == 193
