"""F0 füstteszt: a környezet és a projektváz rendben van-e."""

import shutil

import numpy as np


def test_core_imports():
    import librosa  # noqa: F401
    import onnxruntime  # noqa: F401
    import pretty_midi  # noqa: F401
    import sklearn  # noqa: F401
    import streamlit  # noqa: F401
    import torch  # noqa: F401
    import xgboost  # noqa: F401


def test_config_paths_exist():
    from mer import config

    for path in (config.RAW_DIR, config.INTERIM_DIR, config.PROCESSED_DIR, config.MODELS_DIR):
        assert path.is_dir(), path
    assert config.N_CLASSES == 5


def test_ffmpeg_available():
    assert shutil.which("ffmpeg"), "mp3 dekódoláshoz ffmpeg kell a PATH-on"


def test_librosa_mel_on_synthetic_tone():
    import librosa

    from mer import config

    t = np.linspace(0, 1.0, config.SAMPLE_RATE, endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    mel = librosa.feature.melspectrogram(
        y=y, sr=config.SAMPLE_RATE, n_mels=config.N_MELS,
        n_fft=config.N_FFT, hop_length=config.HOP_LENGTH,
    )
    assert mel.shape[0] == config.N_MELS
