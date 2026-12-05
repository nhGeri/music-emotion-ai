"""Előtanított zenei modell (MERT, m-a-p/MERT-v1-95M) jellemzői – az AST mellett a hang ágon.

A MERT-et önfelügyelten, kifejezetten zenén tanították (hangmagasság, harmónia, ritmus).
Hangulatot nem ismer: nem tanítjuk tovább, csak a belső reprezentációját használjuk,
a döntést a saját osztályozóink hozzák. A klipet 10 s-os ablakokra bontjuk; ablakonként
a 13 réteg (a bemenet + 12 transzformer-réteg) időbeli átlagának átlaga, majd az ablakok átlaga.

- `embedding`: 768 szám

A tanító jellemzők (scripts/extract_music_embeddings.py) és az app ugyanezt a kódot futtatja.
"""

from __future__ import annotations

import os

import numpy as np
import torch

SAMPLE_RATE = 24_000  # a modell ezen a mintavételen tanult
WINDOW_SECONDS = 10.0


def windows(y: np.ndarray, sr: int = SAMPLE_RATE) -> list[np.ndarray]:
    size = int(WINDOW_SECONDS * sr)
    parts = [y[s:s + size] for s in range(0, len(y), size)]
    kept = [p for p in parts if len(p) >= size // 2]
    return kept or [y]


class Mert:
    """A modell és a rétegeket gyűjtő horgok. Az újabb transformers a régi (trust_remote_code)
    modellkódnál nem adja vissza a hidden_states-t, ezért a rétegek kimenetét horgokkal olvassuk ki."""

    def __init__(self, device: str | None = None):
        from mer import config

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(config.MERT_MODEL, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(config.MERT_MODEL, trust_remote_code=True).to(self.device).eval()
        self._hidden: list[torch.Tensor] = []
        layers = self.model.encoder.layers
        layers[0].register_forward_pre_hook(lambda _m, args: self._hidden.append(args[0]))
        for layer in layers:
            layer.register_forward_hook(
                lambda _m, _a, out: self._hidden.append(out[0] if isinstance(out, tuple) else out))

    @torch.no_grad()
    def window_vector(self, part: np.ndarray) -> np.ndarray:
        inputs = self.processor(part, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(self.device)
        self._hidden.clear()
        self.model(**inputs)
        return torch.stack([h[0].mean(0) for h in self._hidden]).mean(0).cpu().numpy()

    def embedding(self, y: np.ndarray) -> np.ndarray:
        """768 dim. vektor egy (legfeljebb ~30 s-os) 24 kHz-es hangrészletre."""
        return np.mean([self.window_vector(part) for part in windows(y)], axis=0)


def load_model(device: str | None = None) -> Mert:
    """Csak a helyi gyorsítótárból tölt, nem tölt le semmit."""
    return Mert(device)
