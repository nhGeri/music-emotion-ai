"""Dallam-, hangnem- és ritmusjellemzők tesztek szintetikus jeleken."""

import numpy as np
import pandas as pd
import pytest

from mer import config
from mer.features import melodic

SR = config.SAMPLE_RATE


def _tone(midi_notes, seconds_each=0.5, vibrato_cents=0.0, vibrato_hz=6.0):
    t = np.arange(int(seconds_each * SR)) / SR
    parts = []
    for note in midi_notes:
        freq = 440.0 * 2 ** ((note - 69) / 12)
        cents = vibrato_cents * np.sin(2 * np.pi * vibrato_hz * t)
        phase = 2 * np.pi * np.cumsum(freq * 2 ** (cents / 1200)) / SR
        parts.append(0.5 * np.sin(phase) + 0.2 * np.sin(2 * phase))
    return np.concatenate(parts).astype(np.float32)


def test_melody_follows_a_steady_tone():
    features = melodic.extract(_tone([69] * 6))
    assert features["melody_voiced_ratio"] > 0.8
    assert features["melody_pitch_mean"] == pytest.approx(69, abs=0.5)
    assert features["melody_pitch_range"] < 1


def test_pitch_between_analysis_bins_is_interpolated():
    # 69,4 a 69,33 és a 69,67 közötti bin-határok közé esik
    features = melodic.extract(_tone([69.4] * 6))
    assert features["melody_pitch_mean"] == pytest.approx(69.4, abs=0.1)


def test_leaps_and_vibrato_are_detected():
    smooth = melodic.extract(_tone([60, 62, 64, 65, 67, 65, 64, 62]))
    leaps = melodic.extract(_tone([60, 72, 60, 72, 60, 72, 60, 72]))
    assert leaps["melody_leap_ratio"] > smooth["melody_leap_ratio"]
    plain = melodic.extract(_tone([69] * 4, seconds_each=1.0))
    vibrato = melodic.extract(_tone([69] * 4, seconds_each=1.0, vibrato_cents=40))
    assert vibrato["melody_vibrato_extent"] > plain["melody_vibrato_extent"] + 10


def test_major_and_minor_scales():
    # Ugyanazok a skálák, mint a MIDI-teszteknél; a mollban a G# különbözteti meg a C-dúrtól
    major = melodic.extract(_tone([60, 62, 64, 65, 67, 69, 71, 72, 67, 64, 60] * 2, seconds_each=0.3))
    minor = melodic.extract(_tone([57, 59, 60, 62, 64, 65, 68, 69, 64, 60, 57] * 2, seconds_each=0.3))
    assert major["key_is_major"] == 1.0
    assert minor["key_is_major"] == 0.0


def test_noise_gives_finite_values_without_melody():
    noise = np.random.default_rng(0).normal(scale=0.3, size=SR * 3).astype(np.float32)
    features = melodic.extract(noise)
    assert np.isfinite(list(features.values())).all()
    assert features["melody_voiced_ratio"] < 0.3
    assert features["flatness_mean"] > melodic.extract(_tone([69] * 6))["flatness_mean"]


@pytest.mark.skipif(not config.MELODIC_FEATURES.exists(), reason="a kinyerés még nem futott")
def test_extracted_melodic_features_are_complete():
    features = pd.read_parquet(config.MELODIC_FEATURES)
    assert len(features) == 903
    assert not features.isna().any().any()
