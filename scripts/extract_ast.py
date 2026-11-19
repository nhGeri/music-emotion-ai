"""Az előtanított AST modell jellemzői minden klipre.

Kimenet:
    data/processed/ast_embeddings.parquet  – 768 dimenziós embedding dalonként
    data/processed/ast_tags.parquet        – az 527 AudioSet-címke valószínűsége

Futtatás:
    python scripts/extract_ast.py
"""

import time

import numpy as np
import pandas as pd

from mer import config, data
from mer.features import ast


def main() -> None:
    index = data.load_index()
    index = index[index["has_audio"]]
    extractor, model = ast.load_model()
    embeddings, tags = [], []
    start = time.perf_counter()
    for n, row in enumerate(index.itertuples(), 1):
        embedding, tag = ast.analyze(ast.load_audio(config.ROOT / row.audio_path), extractor, model)
        embeddings.append(embedding)
        tags.append(tag)
        if n % 100 == 0:
            print(f"{n}/{len(index)} ({time.perf_counter() - start:.0f} s)", flush=True)

    ids = index["song_id"].to_numpy()
    emb = pd.DataFrame(np.vstack(embeddings), columns=[f"ast_{i}" for i in range(len(embeddings[0]))])
    emb.insert(0, "song_id", ids)
    emb.to_parquet(config.AST_EMBEDDINGS, index=False)
    tag_frame = pd.DataFrame(np.vstack(tags), columns=ast.tag_names(model))
    tag_frame.insert(0, "song_id", ids)
    tag_frame.to_parquet(config.AST_TAGS, index=False)
    print(f"{len(emb)} dal, {emb.shape[1] - 1} dimenzió -> {config.AST_EMBEDDINGS.name}")


if __name__ == "__main__":
    main()
