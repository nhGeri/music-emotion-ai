"""Dalszöveg kinyerése a hangból a Whisper beszédfelismerővel (faster-whisper).

Az app felhasználója csak a dalt tölti fel, a szöveget ez a modul írja ki.
Angol dalnál átír, más nyelvű dalnál közvetlenül angolra fordít, mert a
szöveges águnk angol dalszövegeken tanult. Ha a dalban nincs érthető ének
(hangszeres), üres szöveget ad, és a szöveges ág kimarad.

A Whisper csak információt nyer ki (a szöveget), a klaszterről a saját
modelljeink döntenek.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 16_000
DEFAULT_MODEL = "base"  # az appban; a small mérhetően nem pontosabb (reports/whisper_size.md), de lassabb
MIN_WORDS = 8  # ennél kevesebb felismert szó: hangszeres dalnak tekintjük
MAX_NO_SPEECH = 0.6  # a Whisper szerint ennél valószínűbb, hogy nincs benne beszéd
# A zene mellett a nyelvfelismerés gyakran bizonytalan (pl. angol dalt walesinek vesz);
# ilyenkor angolnak tekintjük, mert a dalok többsége angol, és a hibás fordítás rosszabb
MIN_LANGUAGE_PROBABILITY = 0.5


@dataclass
class Transcript:
    text: str
    language: str
    language_probability: float
    translated: bool
    words: int
    segments: list[str] = field(default_factory=list)  # a felismert szakaszok (sorok) külön

    @property
    def has_lyrics(self) -> bool:
        return self.words >= MIN_WORDS


def load_model(size: str = DEFAULT_MODEL, device: str | None = None):
    """Csak a helyi gyorsítótárból tölt; GPU-n float16, CPU-n int8 pontossággal."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from faster_whisper import WhisperModel

    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    return WhisperModel(size, device=device, compute_type=compute_type)


def load_audio(path) -> np.ndarray:
    import librosa

    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return y


def transcribe(y: np.ndarray, model, max_seconds: float | None = None, beam_size: int = 1) -> Transcript:
    """`y`: 16 kHz-es mono jel. `max_seconds`: csak az eleje (gyorsítás hosszú dalnál)."""
    if max_seconds is not None:
        y = y[: int(max_seconds * SAMPLE_RATE)]
    language, probability, _ = model.detect_language(y)
    if probability < MIN_LANGUAGE_PROBABILITY:
        language = "en"
    translated = language != "en"
    segments, _ = model.transcribe(
        y, task="translate" if translated else "transcribe", language=language,
        beam_size=beam_size, condition_on_previous_text=False, without_timestamps=True,
    )
    kept = [seg.text.strip() for seg in segments if seg.no_speech_prob < MAX_NO_SPEECH and seg.text.strip()]
    text = " ".join(kept)
    return Transcript(text, language, float(probability), translated, len(text.split()), kept)
