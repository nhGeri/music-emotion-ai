"""Dallam-, hangnem-, ritmus- és dinamikajellemzők a hangból.

Az eredeti cikkben (Panda et al., 2013) a dallamból számolt jellemzők hozták a
legtöbbet. Ott egy külön dallamkövető programot használtak; mi a librosa
eszközeivel közelítjük:

- **Dallam:** a jel harmonikus részén (HPSS) keretenként azt a hangmagasságot
  keressük, amelynek az alaphangja és felhangjai együtt a legerősebbek
  (harmonikus összegzés a CQT-spektrumon; ez a cikkben használt MELODIA
  alapötlete, egyszerűsítve). Ebből: hangmagasság, hangköz, ugrások, hangok
  hossza és sűrűsége, vibrato. A teljes keveréken ez csak közelítés: néha a
  kísérőhangszert követi az ének helyett. (A pYIN a keveréken a basszust
  követte, ezért nem azt használjuk.)
- **Hangnem:** a kromagramból becsült alaphang és dúr/moll, és a hangosztályok
  aránya az alaphanghoz igazítva (mint a MIDI-nél).
- **Ritmus:** a perkusszív rész aránya, a lüktetés erőssége, a tempó
  stabilitása.
- **Dinamika és hangszín:** hangerő-tartomány és -változás, spektrális
  laposság (zajosság).

Ugyanez a kód fut tanításkor és az appban is.
"""

from __future__ import annotations

import librosa
import numpy as np

from mer import config
from mer.features.midi import estimate_key

BINS_PER_SEMITONE = 3  # 1/3 félhangos felbontás, a csúcsot ezen belül interpoláljuk
CQT_LOW, CQT_HIGH = 36, 108  # C2–C8: a dallam 4. felhangjáig
MELODY_LOW, MELODY_HIGH = 48, 84  # C3–C6, az énekhang és a dallamhangszerek tartománya
HARMONIC_WEIGHTS = (1.0, 0.8, 0.64, 0.51)
VOICED_RATIO = 3.0  # a csúcs ennyiszer erősebb az átlagnál; fehér zajnál kb. 1,8
MIN_NOTE_SECONDS = 0.1
VIBRATO_MIN_SECONDS = 0.3
LEAP_SEMITONES = 5


def _segments(notes: np.ndarray, voiced: np.ndarray) -> list[tuple[int, int]]:
    """Egymás utáni, azonos (egészre kerekített) hangmagasságú zöngés keretek."""
    segments, start = [], None
    for i in range(len(notes)):
        same = start is not None and voiced[i] and notes[i] == notes[start]
        if same:
            continue
        if start is not None:
            segments.append((start, i))
        start = i if voiced[i] else None
    if start is not None:
        segments.append((start, len(notes)))
    return segments


def melody_contour(y_harmonic: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keretenként: hangmagasság (MIDI, tört értékkel), zöngés-e, a csúcs erőssége."""
    n_bins = (CQT_HIGH - CQT_LOW) * BINS_PER_SEMITONE
    spectrum = np.abs(librosa.cqt(
        y_harmonic, sr=sr, hop_length=config.HOP_LENGTH, fmin=librosa.midi_to_hz(CQT_LOW),
        n_bins=n_bins, bins_per_octave=12 * BINS_PER_SEMITONE,
    ))
    salience = np.zeros_like(spectrum)
    for harmonic, weight in enumerate(HARMONIC_WEIGHTS, start=1):
        shift = int(round(12 * BINS_PER_SEMITONE * np.log2(harmonic)))
        salience[: n_bins - shift] += weight * spectrum[shift:]
    low = (MELODY_LOW - CQT_LOW) * BINS_PER_SEMITONE
    band = salience[low:(MELODY_HIGH - CQT_LOW) * BINS_PER_SEMITONE]

    peak = band.argmax(axis=0)
    inner = np.clip(peak, 1, len(band) - 2)
    cols = np.arange(band.shape[1])
    a, b, c = band[inner - 1, cols], band[inner, cols], band[inner + 1, cols]
    # Parabola a csúcsra és két szomszédjára: a valódi csúcs a két bin közé is eshet
    curvature = a - 2 * b + c
    safe = (peak == inner) & (curvature < 0)
    offset = np.where(safe, 0.5 * (a - c) / np.where(safe, curvature, -1.0), 0.0)
    offset = np.clip(offset, -0.5, 0.5)
    pitch = MELODY_LOW + (peak + offset) / BINS_PER_SEMITONE

    strength = band.max(axis=0) / (band.mean(axis=0) + 1e-9)
    energy = spectrum.sum(axis=0)
    voiced = (strength > VOICED_RATIO) & (energy > 0.05 * np.percentile(energy, 95))
    return pitch, voiced, strength


def _melody(y_harmonic: np.ndarray, sr: int) -> dict[str, float]:
    midi_all, voiced, strength = melody_contour(y_harmonic, sr)
    frame_seconds = config.HOP_LENGTH / sr
    features = {"melody_voiced_ratio": float(voiced.mean()), "melody_salience": float(np.mean(strength))}
    names = [
        "melody_pitch_mean", "melody_pitch_std", "melody_pitch_range", "melody_step_mean",
        "melody_step_std", "melody_up_ratio", "melody_note_rate", "melody_note_length",
        "melody_interval_mean", "melody_leap_ratio", "melody_vibrato_extent", "melody_vibrato_rate",
    ]
    if voiced.sum() < 10:  # szinte nincs dallam (pl. dob vagy zaj): a dallamjellemzők 0
        return features | dict.fromkeys(names, 0.0)

    midi = np.where(voiced, midi_all, np.nan)
    pitch = midi[voiced]
    steps = np.diff(midi)
    steps = steps[np.isfinite(steps)]  # csak két zöngés keret közti lépések

    rounded = np.where(voiced, np.round(np.nan_to_num(midi)), -1)
    min_frames = max(1, int(MIN_NOTE_SECONDS / frame_seconds))
    notes = [(a, b) for a, b in _segments(rounded, voiced) if b - a >= min_frames]
    note_pitch = np.array([np.median(midi[a:b]) for a, b in notes])
    intervals = np.abs(np.diff(note_pitch)) if len(note_pitch) > 1 else np.zeros(1)

    # Vibrato: a hosszabb hangokon belül a hangmagasság ingadozása a hang közepe körül
    extents, rates = [], []
    for a, b in notes:
        if (b - a) * frame_seconds < VIBRATO_MIN_SECONDS:
            continue
        residual = midi[a:b] - np.median(midi[a:b])
        extents.append(np.std(residual) * 100)  # centben
        crossings = np.sum(np.diff(np.sign(residual)) != 0)
        rates.append(crossings / 2 / ((b - a) * frame_seconds))  # ingadozás / s

    duration = len(midi) * frame_seconds
    return features | {
        "melody_pitch_mean": float(np.mean(pitch)),
        "melody_pitch_std": float(np.std(pitch)),
        "melody_pitch_range": float(np.percentile(pitch, 95) - np.percentile(pitch, 5)),
        "melody_step_mean": float(np.mean(np.abs(steps))) if len(steps) else 0.0,
        "melody_step_std": float(np.std(steps)) if len(steps) else 0.0,
        "melody_up_ratio": float(np.mean(steps > 0.5)) if len(steps) else 0.0,
        "melody_note_rate": len(notes) / duration,
        "melody_note_length": float(np.mean([(b - a) * frame_seconds for a, b in notes])) if notes else 0.0,
        "melody_interval_mean": float(np.mean(intervals)),
        "melody_leap_ratio": float(np.mean(intervals >= LEAP_SEMITONES)),
        "melody_vibrato_extent": float(np.mean(extents)) if extents else 0.0,
        "melody_vibrato_rate": float(np.mean(rates)) if rates else 0.0,
    }


def _tonality(y_harmonic: np.ndarray, sr: int) -> dict[str, float]:
    chroma = librosa.feature.chroma_stft(y=y_harmonic, sr=sr, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
    histogram = chroma.sum(axis=1)
    histogram = histogram / max(histogram.sum(), 1e-9)
    tonic, is_major, strength = estimate_key(histogram)
    rotated = np.roll(histogram, -tonic)
    features = {"key_is_major": float(is_major), "key_strength": float(strength)}
    features.update({f"chroma_rel_{i}": float(v) for i, v in enumerate(rotated)})
    return features


def _rhythm_dynamics(y: np.ndarray, y_harmonic: np.ndarray, y_percussive: np.ndarray, sr: int) -> dict[str, float]:
    energy_h, energy_p = float(np.sum(y_harmonic**2)), float(np.sum(y_percussive**2))
    onset = librosa.onset.onset_strength(y=y_percussive, sr=sr, hop_length=config.HOP_LENGTH)
    _, beats = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=config.HOP_LENGTH)
    if len(beats) > 2:
        intervals = np.diff(beats)
        tempo_stability = float(np.std(intervals) / np.mean(intervals))
        pulse_clarity = float(np.mean(onset[beats]) / max(np.mean(onset), 1e-9))
    else:
        tempo_stability, pulse_clarity = 1.0, 1.0
    rms_db = librosa.amplitude_to_db(librosa.feature.rms(y=y, frame_length=config.N_FFT, hop_length=config.HOP_LENGTH)[0], ref=np.max)
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)[0]
    return {
        "percussive_ratio": energy_p / max(energy_h + energy_p, 1e-9),
        "pulse_clarity": pulse_clarity,
        "tempo_stability": tempo_stability,
        "beat_rate": len(beats) / (len(y) / sr),
        "loudness_range": float(np.percentile(rms_db, 95) - np.percentile(rms_db, 5)),
        "loudness_change": float(np.mean(np.abs(np.diff(rms_db)))),
        "flatness_mean": float(np.mean(flatness)),
        "flatness_std": float(np.std(flatness)),
    }


def extract(y: np.ndarray, sr: int = config.SAMPLE_RATE) -> dict[str, float]:
    """Egy betöltött klip (mono, a `audio.load_audio` kimenete) jellemzői."""
    return extract_with_key(y, sr)[0]


def extract_with_key(y: np.ndarray, sr: int = config.SAMPLE_RATE) -> tuple[dict[str, float], tuple[int, bool]]:
    """A jellemzők és a becsült hangnem (alaphang 0–11, dúr-e) – az app a hangnem nevét is kiírja."""
    y_harmonic, y_percussive = librosa.effects.hpss(y)
    chroma = librosa.feature.chroma_stft(y=y_harmonic, sr=sr, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
    tonic, is_major, _ = estimate_key(chroma.sum(axis=1) / max(chroma.sum(), 1e-9))
    features = _melody(y_harmonic, sr) | _tonality(y_harmonic, sr) | _rhythm_dynamics(y, y_harmonic, y_percussive, sr)
    return features, (int(tonic), bool(is_major))
