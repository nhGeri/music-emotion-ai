"""F2: audio feldolgozás tesztek szintetikus jelen és a kész kimeneten."""

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from mer import config
from mer.features import audio


def _tone(seconds: float, freq: float = 440.0, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_load_audio_makes_mono_normalized_and_max_30s(tmp_path):
    y = _tone(32.0, sr=44_100)
    path = tmp_path / "stereo.wav"
    sf.write(path, np.stack([y, y], axis=1), 44_100)

    loaded = audio.load_audio(path)
    assert loaded.ndim == 1
    assert len(loaded) == int(config.SAMPLE_RATE * config.CLIP_SECONDS)
    assert np.abs(loaded).max() == pytest.approx(1.0)


@pytest.mark.parametrize("seconds", [5.0, 30.0])
def test_analyze_output_shape_is_fixed(seconds):
    features, mel = audio.analyze(_tone(seconds))
    assert mel.shape == (config.N_MELS, config.N_FRAMES)
    assert mel.dtype == np.float16
    assert len(features) == 142
    assert np.isfinite(list(features.values())).all()


def test_padding_does_not_change_hand_features():
    short, _ = audio.analyze(_tone(5.0))
    assert short["rms_min"] > 0  # a csend az átlagokat torzítaná


def test_short_clip_is_padded_with_silence():
    _, mel = audio.analyze(_tone(5.0))
    assert mel[:, -1].max() == -config.MEL_TOP_DB


def test_centroid_follows_pitch():
    low, _ = audio.analyze(_tone(3.0, freq=200.0))
    high, _ = audio.analyze(_tone(3.0, freq=2000.0))
    assert high["centroid_mean"] > low["centroid_mean"]


@pytest.mark.skipif(not config.AUDIO_FEATURES.exists(), reason="a kinyerés még nem futott")
def test_extracted_outputs_are_complete():
    features = pd.read_parquet(config.AUDIO_FEATURES)
    assert len(features) == 903
    assert features["song_id"].is_unique
    assert not features.isna().any().any()
    assert features.drop(columns="song_id").std().min() > 0  # nincs konstans jellemző
    assert len(list(config.MELS_DIR.glob("*.npy"))) == 903
