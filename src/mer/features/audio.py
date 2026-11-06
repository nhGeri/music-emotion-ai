"""F2: audio feldolgozás – egységesítés, kézi jellemzők, log-Mel spektrogram.

Ugyanezt a kódot használja a kinyerő szkript és az app is, hogy a tanításkor és
a predikciókor pontosan azonos legyen a feldolgozás.

A kézi jellemzőket a padding nélküli jelből számoljuk, mert a hozzáadott csend
torzítaná az átlagokat és a szórásokat. Csak a CNN-nek kell fix méret, ezért a
spektrogramot igazítjuk 30 s-ra.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import librosa
import numpy as np

from mer import config


def load_audio(path: Path) -> np.ndarray:
    """Mono, 22 050 Hz, legfeljebb 30 s, csúcsra normalizált jel."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, _ = librosa.load(path, sr=config.SAMPLE_RATE, mono=True, duration=config.CLIP_SECONDS)
    return librosa.util.normalize(y)


def _stats(name: str, values: np.ndarray, extended: bool = False) -> dict[str, float]:
    """Keretenkénti értékek (sorok × keretek) összefoglalása soronként."""
    values = np.atleast_2d(values)
    funcs = {"mean": np.mean, "std": np.std}
    if extended:
        funcs |= {"min": np.min, "max": np.max}
    out = {}
    for i, row in enumerate(values):
        suffix = f"_{i + 1}" if len(values) > 1 else ""
        for stat, func in funcs.items():
            out[f"{name}{suffix}_{stat}"] = float(func(row))
    return out


def fit_mel_width(mel_db: np.ndarray) -> np.ndarray:
    """Spektrogram igazítása N_FRAMES szélességre (a rövid klip vége csend)."""
    return librosa.util.fix_length(
        mel_db, size=config.N_FRAMES, axis=1, constant_values=-config.MEL_TOP_DB
    )


def analyze(y: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    """Egy jelből a kézi jellemzők és a (N_MELS, N_FRAMES) log-Mel spektrogram.

    Egyetlen STFT-ből számol mindent, mert ez a feldolgozás leglassabb lépése.
    """
    sr, hop = config.SAMPLE_RATE, config.HOP_LENGTH
    spec = np.abs(librosa.stft(y, n_fft=config.N_FFT, hop_length=hop))
    mel = librosa.feature.melspectrogram(S=spec**2, sr=sr, n_mels=config.N_MELS)
    mel_abs_db = librosa.power_to_db(mel)

    mfcc = librosa.feature.mfcc(S=mel_abs_db, sr=sr, n_mfcc=config.N_MFCC)
    onset = librosa.onset.onset_strength(S=mel_abs_db, sr=sr, hop_length=hop)
    tempo = librosa.feature.tempo(onset_envelope=onset, sr=sr, hop_length=hop)

    features = {
        **_stats("mfcc", mfcc),
        **_stats("mfcc_delta", librosa.feature.delta(mfcc)),
        **_stats("chroma", librosa.feature.chroma_stft(S=spec**2, sr=sr)),
        **_stats("contrast", librosa.feature.spectral_contrast(S=spec, sr=sr)),
        **_stats("centroid", librosa.feature.spectral_centroid(S=spec, sr=sr), extended=True),
        **_stats("bandwidth", librosa.feature.spectral_bandwidth(S=spec, sr=sr), extended=True),
        **_stats("rolloff", librosa.feature.spectral_rolloff(S=spec, sr=sr), extended=True),
        **_stats("zcr", librosa.feature.zero_crossing_rate(y, hop_length=hop), extended=True),
        **_stats("rms", librosa.feature.rms(S=spec, frame_length=config.N_FFT), extended=True),
        **_stats("onset", onset, extended=True),
        "tempo": float(tempo[0]),
    }
    del features["onset_min"]  # az első keretben mindig 0, nem hordoz információt

    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=config.MEL_TOP_DB)
    return features, fit_mel_width(mel_db).astype(np.float16)
