"""Zenei alapmodellek beágyazása minden klipre: CLAP és MERT (az AST alternatívái).

Mindkettő csak jellemzőt ad; a hangulatról ugyanúgy a saját osztályozóink döntenek,
mint az AST-nél. A klipet 10 s-os ablakokra bontja, és az ablakok átlagát veszi.
  * CLAP (laion/clap-htsat-unfused): hangra (zenére is) és szöveges leírásokra együtt tanult, 512 dim.
  * MERT (m-a-p/MERT-v1-95M): önfelügyelten zenén tanult; a 13 réteg időbeli átlagának
    átlaga, 768 dim.
A CLAP szöveges ágával a „zero-shot” (tanítás nélküli) becslést is elmenti,
összehasonlításként: a hang mennyire hasonlít az egyes hangulatok leírására.

Kimenet:
    data/processed/clap_embeddings.parquet   – clap_000..clap_511
    data/processed/clap_zeroshot.parquet     – p_1..p_5 (a leírásokhoz való hasonlóság, softmax)
    data/processed/mert_embeddings.parquet   – mert_000..mert_767

Futtatás:
    python scripts/extract_music_embeddings.py --model clap
    python scripts/extract_music_embeddings.py --model mert
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from mer import config, data  # noqa: E402

WINDOW = 10.0
CLAP_MODEL = "laion/clap-htsat-unfused"  # a larger_clap_music szöveges ága a transformers 5-tel hibás
# Zero-shot leírások a MIREX klaszterek jelzőiből (Hu & Downie)
PROMPTS = {
    1: "a passionate, rousing, confident, boisterous, rowdy song",
    2: "a cheerful, fun, sweet, amiable, good natured song",
    3: "a poignant, wistful, bittersweet, autumnal, brooding song",
    4: "a humorous, silly, campy, quirky, whimsical, witty song",
    5: "an aggressive, fiery, tense, anxious, intense, volatile song",
}


def windows(y: np.ndarray, sr: int) -> list[np.ndarray]:
    size = int(WINDOW * sr)
    parts = [y[s:s + size] for s in range(0, len(y), size)]
    kept = [p for p in parts if len(p) >= size // 2]
    return kept or [y]


def clap(index: pd.DataFrame, device: str):
    import librosa
    from transformers import ClapModel, ClapProcessor

    processor = ClapProcessor.from_pretrained(CLAP_MODEL)
    model = ClapModel.from_pretrained(CLAP_MODEL).to(device).eval()
    sr = processor.feature_extractor.sampling_rate
    with torch.no_grad():
        text = processor(text=list(PROMPTS.values()), return_tensors="pt", padding=True).to(device)
        text_vec = torch.nn.functional.normalize(_tensor(model.get_text_features(**text)), dim=-1)
        scale = model.logit_scale_a.exp()
    vectors, zero_shot, start = [], [], time.perf_counter()
    for n, row in enumerate(index.itertuples(), 1):
        y, _ = librosa.load(config.ROOT / row.audio_path, sr=sr, mono=True)
        with torch.no_grad():
            inputs = processor(audio=windows(y, sr), sampling_rate=sr, return_tensors="pt").to(device)
            audio = torch.nn.functional.normalize(_tensor(model.get_audio_features(**inputs)), dim=-1).mean(0)
            audio = torch.nn.functional.normalize(audio, dim=-1)
            zero_shot.append((scale * audio @ text_vec.T).softmax(-1).cpu().numpy())
        vectors.append(audio.cpu().numpy())
        _progress(n, len(index), start)
    return np.vstack(vectors), np.vstack(zero_shot)


def _tensor(output):
    """Az újabb transformers modell-kimenet objektumot is adhat a vektor helyett."""
    if isinstance(output, torch.Tensor):
        return output
    return output.pooler_output if getattr(output, "pooler_output", None) is not None else output[0]


def mert(index: pd.DataFrame, device: str):
    import librosa

    from mer.features import mert as mert_features

    model = mert_features.load_model(device)
    vectors, start = [], time.perf_counter()
    for n, row in enumerate(index.itertuples(), 1):
        y, _ = librosa.load(config.ROOT / row.audio_path, sr=mert_features.SAMPLE_RATE, mono=True)
        vectors.append(model.embedding(y))
        _progress(n, len(index), start)
    return np.vstack(vectors)


def _progress(n: int, total: int, start: float) -> None:
    if n % 100 == 0 or n == total:
        print(f"{n}/{total} ({time.perf_counter() - start:.0f} s)", flush=True)


def save(ids, vectors: np.ndarray, prefix: str, path) -> None:
    frame = pd.DataFrame(vectors, columns=[f"{prefix}_{i:03d}" for i in range(vectors.shape[1])])
    frame.insert(0, "song_id", ids)
    frame.to_parquet(path, index=False)
    print(f"{len(frame)} dal, {vectors.shape[1]} dimenzió -> {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["clap", "mert"], required=True)
    parser.add_argument("--limit", type=int, default=None, help="csak az első N klip (próbához)")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    index = data.load_index()
    index = index[index["has_audio"]].head(args.limit) if args.limit else data.load_index().query("has_audio")
    ids = index["song_id"].to_numpy()
    if args.model == "clap":
        vectors, zero_shot = clap(index, device)
        save(ids, vectors, "clap", config.CLAP_EMBEDDINGS)
        frame = pd.DataFrame(zero_shot, columns=[f"p_{c}" for c in PROMPTS])
        frame.insert(0, "song_id", ids)
        frame.to_parquet(config.CLAP_ZEROSHOT, index=False)
    else:
        save(ids, mert(index, device), "mert", config.MERT_EMBEDDINGS)


if __name__ == "__main__":
    main()
