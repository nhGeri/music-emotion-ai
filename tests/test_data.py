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


def _songs(rows):
    """Szintetikus index: (song_id, artist, cluster, dup_group, has_midi)."""
    frame = pd.DataFrame(rows, columns=["song_id", "artist", "cluster", "dup_group", "has_midi"])
    frame["has_audio"] = True
    frame["has_lyrics"] = True
    n_labels = frame.groupby("dup_group")["cluster"].transform("nunique")
    frame["label_conflict"] = n_labels > 1
    return frame


@pytest.mark.parametrize(
    "first, second",
    [
        ("Dury, Ian", "Ian Dury & The Blockheads"),
        ("Jam [1]", "Jam"),
        ("Jesus & Mary Chain", "Jesus And Mary Chain"),
        ("AC/DC", "AC-DC"),
        ("T.Rex", "T Rex"),
        ("Joy Division", "Jou Division"),
    ],
)
def test_artist_keys_match_spelling_variants(first, second):
    assert data.artist_keys(first) == data.artist_keys(second)


def test_artist_keys_keep_every_credited_artist():
    assert data.artist_keys("Faces/Stewart, Rod") == ["faces", "rod stewart"]


def test_artist_keys_of_missing_artist_is_empty():
    assert data.artist_keys(float("nan")) == []


def test_split_groups_merge_spellings_through_duplicate_pair():
    # A normalizálás nem köti össze a két nevet, csak a duplikátumpár
    index = _songs([
        ("001", "Alpha Band", 1, "001", False),
        ("002", "Alpha Band", 2, "002", False),
        ("003", "Beta Trio", 1, "001", False),
        ("004", "Beta Trio", 3, "004", False),
        ("005", "Gamma", 3, "005", False),
    ])
    groups = data.split_groups(index)
    assert groups.iloc[:4].nunique() == 1
    assert groups.iloc[4] != groups.iloc[0]


def test_songs_without_artist_stay_separate():
    index = _songs([
        ("001", float("nan"), 1, "001", False),
        ("002", float("nan"), 1, "002", False),
    ])
    assert data.split_groups(index).nunique() == 2


def test_excluded_songs_keep_one_copy_unless_labels_conflict():
    index = _songs([
        ("001", "A", 1, "001", False),
        ("002", "A", 1, "001", False),
        ("003", "B", 1, "003", False),
        ("004", "B", 2, "003", False),
        ("005", "C", 1, "005", False),
    ])
    assert data.excluded_songs(index).to_dict() == {
        "002": "duplikátum", "003": "ütköző címke", "004": "ütköző címke",
    }


def test_excluded_songs_prefer_copy_with_more_modalities():
    index = _songs([("001", "A", 1, "001", False), ("002", "A", 1, "001", True)])
    assert list(data.excluded_songs(index).index) == ["001"]


@pytest.fixture(scope="module")
def splits():
    return data.load_splits()


@pytest.mark.skipif(not config.SPLITS_CSV.exists(), reason="a splitek még nem készültek el")
class TestSplits:
    def test_size_after_exclusions(self, splits):
        assert len(splits) == 892
        assert splits["song_id"].is_unique
        assert splits["has_midi"].sum() == 193
        assert splits["has_lyrics"].sum() == 753

    def test_excluded_songs_are_missing(self, splits):
        assert not set(data.excluded_songs(data.load_index()).index) & set(splits["song_id"])

    def test_no_group_crosses_folds(self, splits):
        assert (splits.groupby("group")["fold"].nunique() == 1).all()

    def test_no_duplicate_pair_survives(self, splits):
        index = data.load_index().set_index("song_id").loc[splits["song_id"]]
        assert index["dup_group"].is_unique

    def test_folds_are_balanced(self, splits):
        sizes = splits["fold"].value_counts()
        assert sorted(sizes.index) == list(range(config.N_FOLDS))
        assert sizes.max() - sizes.min() <= 0.1 * sizes.mean()

    def test_every_fold_has_midi_songs_of_every_cluster(self, splits):
        midi = splits[splits["has_midi"]]
        table = pd.crosstab(midi["fold"], midi["cluster"])
        assert table.shape == (config.N_FOLDS, config.N_CLASSES)
        assert (table >= 3).all().all()

    def test_splits_are_reproducible(self, splits):
        again = data.make_splits(data.load_index())
        assert again["fold"].tolist() == splits["fold"].tolist()
