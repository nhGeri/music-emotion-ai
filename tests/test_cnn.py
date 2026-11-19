"""F8: CNN tesztek kis szintetikus spektrogramokon."""

import numpy as np
import torch

from mer import config
from mer.models import cnn


def test_output_shape_does_not_depend_on_crop_length():
    model = cnn.MelCNN().eval()
    for frames in (cnn.CROP_FRAMES, 600):
        assert model(torch.zeros(2, config.N_MELS, frames)).shape == (2, config.N_CLASSES)


def test_crops_stay_inside_the_real_part():
    rng = np.random.default_rng(0)
    mel = np.zeros((config.N_MELS, config.N_FRAMES), dtype=np.float32)
    length = cnn.CROP_FRAMES + 20
    mel[:, length:] = 99  # a padding része
    crops = cnn._random_crops([mel] * 50, np.array([length] * 50), rng)
    assert crops.shape == (50, config.N_MELS, cnn.CROP_FRAMES)
    assert (crops != 99).all()


def test_real_frames_of_full_clip():
    assert cnn.real_frames(config.CLIP_SECONDS) == config.N_FRAMES
    assert cnn.real_frames(26.7) < config.N_FRAMES


def test_normalise_maps_db_range():
    values = cnn.normalise(np.array([-80.0, -40.0, 0.0]))
    assert np.allclose(values, [-1.0, 0.0, 1.0])


def test_prediction_averages_windows_and_sums_to_one():
    model = cnn.MelCNN()
    mel = np.zeros((config.N_MELS, config.N_FRAMES), dtype=np.float32)
    proba = cnn.predict_proba(model, [mel, mel], np.array([config.N_FRAMES, cnn.CROP_FRAMES]))
    assert proba.shape == (2, config.N_CLASSES)
    assert np.allclose(proba.sum(axis=1), 1, atol=1e-5)
