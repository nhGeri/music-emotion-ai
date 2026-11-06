"""F3: dalszöveg tisztítás és embedding tesztek."""

import numpy as np
import pandas as pd
import pytest

from mer import config
from mer.features import lyrics


@pytest.mark.parametrize(
    "marker",
    ["[Chorus]", "[Chorus: x2]", "(repeat chorus)", "[x3]", "(4x)", "Chorus:", "Verse 2:",
     "Repeat chorus", "Solo", "[Instrumental interlude]"],
)
def test_clean_removes_markers(marker):
    assert lyrics.clean_lyrics(f"first line\n{marker}\nsecond line") == "first line\nsecond line"


def test_clean_removes_inline_repeat_marker():
    assert lyrics.clean_lyrics("oh my love (x3)") == "oh my love"


@pytest.mark.parametrize(
    "line",
    ["Solo is the way I walk tonight", "Chorus girls are dancing on the stage", "[Time for new flava]"],
)
def test_clean_keeps_real_lyrics(line):
    assert lyrics.clean_lyrics(line) == line


def test_split_chunks_keeps_all_words_and_respects_limit():
    text = "\n".join("one two three four five" for _ in range(100))
    chunks = lyrics.split_chunks(text, max_words=20)
    assert all(len(chunk.split()) <= 20 for chunk in chunks)
    assert sum(len(chunk.split()) for chunk in chunks) == 500


class FakeEncoder:
    def encode(self, texts, **kwargs):
        return np.array([[len(t.split()), 1.0] for t in texts], dtype=np.float32)


def test_embed_returns_one_unit_vector_per_song():
    long_song = "\n".join("word " * 50 for _ in range(10))
    vectors = lyrics.embed(["short song", long_song], FakeEncoder())
    assert vectors.shape == (2, 2)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


@pytest.mark.skipif(not config.LYRICS_EMBEDDINGS.exists(), reason="a kinyerés még nem futott")
def test_extracted_embeddings_are_complete():
    embeddings = pd.read_parquet(config.LYRICS_EMBEDDINGS)
    assert embeddings.shape == (764, 385)
    assert embeddings["song_id"].is_unique
    assert not embeddings.isna().any().any()
