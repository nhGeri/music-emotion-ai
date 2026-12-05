"""F3: dalszöveg tisztítása és BERT-alapú mondat-embedding.

A stop szavakat és a ragokat nem távolítjuk el: a Transformer modell természetes
mondatokon tanult, és a szavak szövegkörnyezetéből dolgozik. Csak azt vesszük ki,
ami nem a dal szövege (`[Chorus]`, `Verse 2:`, `(x3)`).
"""

from __future__ import annotations

import re

import numpy as np

from mer import config

_LABEL = r"(?:pre-?chorus|chorus|verse|bridge|refrain|hook|intro|outro|solo|instrumental|repeat|spoken)"
_REPEAT = r"(?:x\s*\d+|\d+\s*x|\d+\s*times)"

# [Chorus: x2], (repeat chorus), [x3], (4x)
_MARKER_RE = re.compile(
    rf"[\[(]\s*(?:{_LABEL}\b[^\])\n]*|{_REPEAT}\s*)[\])]", flags=re.IGNORECASE
)
# Teljes sor címke: "Chorus:", "Verse 2", "Repeat chorus", "Solo"
_LABEL_LINE_RE = re.compile(
    rf"^\W*{_LABEL}\b(?:\s+(?:\d+|one|two|three|four|chorus))?\W*(?:{_REPEAT})?\W*$",
    flags=re.IGNORECASE,
)


def clean_lyrics(text: str) -> str:
    """Címkék és ismétlésjelek törlése; a sorok és a szavak maradnak."""
    lines = []
    for line in text.splitlines():
        line = _MARKER_RE.sub(" ", line)
        line = " ".join(line.split())
        if line and not _LABEL_LINE_RE.match(line):
            lines.append(line)
    return "\n".join(lines)


def split_chunks(text: str, max_words: int = config.LYRICS_CHUNK_WORDS) -> list[str]:
    """Sorhatáron bontás, hogy a hosszú dalszöveg vége se vesszen el."""
    chunks, current, n_words = [], [], 0
    for line in text.splitlines():
        words = len(line.split())
        if current and n_words + words > max_words:
            chunks.append("\n".join(current))
            current, n_words = [], 0
        current.append(line)
        n_words += words
    if current:
        chunks.append("\n".join(current))
    return chunks


def load_encoder(name: str = config.LYRICS_MODEL):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def embed(texts: list[str], encoder) -> np.ndarray:
    """Dalszövegenként egy egységnyi hosszú vektor: a darabok átlaga."""
    chunks = [split_chunks(clean_lyrics(text)) for text in texts]
    flat = [chunk for song in chunks for chunk in song]
    vectors = encoder.encode(flat, batch_size=64, convert_to_numpy=True)

    out, start = [], 0
    for song in chunks:
        mean = vectors[start : start + len(song)].mean(axis=0)
        out.append(mean / np.linalg.norm(mean))
        start += len(song)
    return np.vstack(out)
