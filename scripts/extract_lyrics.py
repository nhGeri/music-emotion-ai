"""F3: dalszövegek embeddingje.

Kimenet:
    data/processed/lyrics_embeddings.parquet – dalonként egy sor, emb_000..emb_383

Futtatás:
    python scripts/extract_lyrics.py
"""

import pandas as pd

from mer import config, data
from mer.features import lyrics


def main() -> None:
    index = data.load_index()
    index = index[index["has_lyrics"]]
    texts = [data.read_text(config.ROOT / path) for path in index["lyrics_path"]]

    vectors = lyrics.embed(texts, lyrics.load_encoder())
    columns = [f"emb_{i:03d}" for i in range(vectors.shape[1])]
    embeddings = pd.DataFrame(vectors, columns=columns)
    embeddings.insert(0, "song_id", index["song_id"].to_numpy())

    n_nan = int(embeddings.isna().sum().sum())
    if len(embeddings) != len(index) or n_nan:
        raise SystemExit(f"Hibás kimenet: {len(embeddings)} sor, {n_nan} NaN")

    embeddings.to_parquet(config.LYRICS_EMBEDDINGS, index=False)
    print(f"{len(embeddings)} dalszöveg, {len(columns)} dimenzió -> "
          f"{config.LYRICS_EMBEDDINGS.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
