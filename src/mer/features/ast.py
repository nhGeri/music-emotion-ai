"""Előtanított hangmodell (AST, Audio Spectrogram Transformer) jellemzői.

A modellt az AudioSet adatbázison tanították 527 hangcímkére, köztük
hangulatcímkékre is (pl. „Happy music”, „Sad music”, „Angry music”).
A modellt nem tanítjuk tovább, csak a belső reprezentációját használjuk:
a 30 s-os klipet 10 s-os ablakokra bontjuk, és az ablakok átlagát vesszük.

- `embedding`: 768 szám, a modell utolsó rétegének összegzése
- `tags`: az 527 AudioSet-címke valószínűsége
"""

from __future__ import annotations

import os

import numpy as np
import torch

from mer import config

SAMPLE_RATE = 16_000  # a modell ezen a mintavételen tanult
WINDOW_SECONDS = 10.0
MIN_WINDOW_SECONDS = 5.0  # a klip végén ennél rövidebb maradék kimarad
MOOD_TAGS = ("Happy music", "Funny music", "Sad music", "Tender music",
             "Exciting music", "Angry music", "Scary music")


def load_audio(path) -> np.ndarray:
    import librosa

    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=config.CLIP_SECONDS)
    return y


def windows(y: np.ndarray, sr: int = SAMPLE_RATE) -> list[np.ndarray]:
    size = int(WINDOW_SECONDS * sr)
    parts = [y[start:start + size] for start in range(0, len(y), size)]
    kept = [p for p in parts if len(p) >= MIN_WINDOW_SECONDS * sr]
    return kept or [y]


def load_model(device: str | None = None):
    """Csak a helyi gyorsítótárból tölt, nem tölt le semmit."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    extractor = ASTFeatureExtractor.from_pretrained(config.AST_MODEL)
    model = ASTForAudioClassification.from_pretrained(config.AST_MODEL).to(device).eval()
    return extractor, model


@torch.no_grad()
def analyze_windows(y: np.ndarray, extractor, model) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(embedding 768, átlagolt címkék 527, ablakonkénti címkék N×527)."""
    device = next(model.parameters()).device
    inputs = extractor(windows(y), sampling_rate=SAMPLE_RATE, return_tensors="pt")
    output = model(inputs["input_values"].to(device), output_hidden_states=True)
    # A [CLS] és a desztillációs token átlaga, ahogy a modell osztályozó feje is látja
    hidden = model.audio_spectrogram_transformer.layernorm(output.hidden_states[-1])
    embedding = ((hidden[:, 0] + hidden[:, 1]) / 2).mean(dim=0)
    window_tags = torch.sigmoid(output.logits)
    tags = window_tags.mean(dim=0)
    return embedding.cpu().numpy(), tags.cpu().numpy(), window_tags.cpu().numpy()


@torch.no_grad()
def analyze(y: np.ndarray, extractor, model) -> tuple[np.ndarray, np.ndarray]:
    """(embedding 768, címke-valószínűségek 527) az ablakok átlagaként."""
    embedding, tags, _ = analyze_windows(y, extractor, model)
    return embedding, tags


def tag_names(model) -> list[str]:
    return [model.config.id2label[i] for i in range(model.config.num_labels)]
