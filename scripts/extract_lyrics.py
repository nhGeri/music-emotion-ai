"""F3: dalszövegek embeddingje.

Kimenet:
    data/processed/lyrics_embeddings.parquet – dalonként egy sor, emb_000..emb_383
    data/processed/lyrics_mpnet_embeddings.parquet – --mpnet esetén, mp_000..mp_767
    (más oszlopnév, hogy a MiniLM-re eldobott oszlopok ne érintsék)

Futtatás:
    python scripts/extract_lyrics.py
    python scripts/extract_lyrics.py --mpnet   # a nagyobb modell, összehasonlításhoz
"""

import argparse

import pandas as pd

from mer import config, data
from mer.features import lyrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mpnet", action="store_true")
    args = parser.parse_args()
    name, prefix, target = (
        (config.LYRICS_MPNET_MODEL, "mp", config.LYRICS_MPNET_EMBEDDINGS) if args.mpnet
        else (config.LYRICS_MODEL, "emb", config.LYRICS_EMBEDDINGS)
    )
    index = data.load_index()
    index = index[index["has_lyrics"]]
    texts = [data.read_text(config.ROOT / path) for path in index["lyrics_path"]]

    vectors = lyrics.embed(texts, lyrics.load_encoder(name))
    columns = [f"{prefix}_{i:03d}" for i in range(vectors.shape[1])]
    embeddings = pd.DataFrame(vectors, columns=columns)
    embeddings.insert(0, "song_id", index["song_id"].to_numpy())

    n_nan = int(embeddings.isna().sum().sum())
    if len(embeddings) != len(index) or n_nan:
        raise SystemExit(f"Hibás kimenet: {len(embeddings)} sor, {n_nan} NaN")

    embeddings.to_parquet(target, index=False)
    print(f"{len(embeddings)} dalszöveg, {len(columns)} dimenzió -> "
          f"{target.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
