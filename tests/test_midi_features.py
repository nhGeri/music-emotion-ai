"""F4: MIDI jellemzők tesztek szintetikus dallamokon."""

import numpy as np
import pandas as pd
import pretty_midi
import pytest

from mer import config
from mer.features import midi

C_MAJOR = [60, 62, 64, 65, 67, 69, 71, 72, 67, 64, 60]
A_MINOR = [57, 59, 60, 62, 64, 65, 68, 69, 64, 60, 57]


def _melody(pitches, program=0, step=0.5, velocity=90, drums=0):
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    inst = pretty_midi.Instrument(program=program)
    for i, pitch in enumerate(pitches):
        inst.notes.append(pretty_midi.Note(velocity, pitch, i * step, (i + 1) * step))
    pm.instruments.append(inst)
    if drums:
        kit = pretty_midi.Instrument(program=0, is_drum=True)
        kit.notes += [pretty_midi.Note(100, 36, i * 0.25, i * 0.25 + 0.1) for i in range(drums)]
        pm.instruments.append(kit)
    return pm


def test_estimate_key_major_and_minor():
    major = midi.extract(_melody(C_MAJOR * 4))
    minor = midi.extract(_melody(A_MINOR * 4))
    assert major["is_major"] == 1.0
    assert minor["is_major"] == 0.0


def test_transposition_keeps_relative_histogram():
    base = midi.extract(_melody(C_MAJOR * 4))
    shifted = midi.extract(_melody([p + 5 for p in C_MAJOR * 4]))
    for i in range(12):
        assert shifted[f"pc_rel_{i}"] == pytest.approx(base[f"pc_rel_{i}"])


def test_density_and_tempo():
    features = midi.extract(_melody(C_MAJOR, step=0.5))
    assert features["note_density"] == pytest.approx(2.0)
    assert features["tempo"] == pytest.approx(120.0)
    assert features["tempo_changes_per_min"] == 0.0


def test_drums_are_kept_out_of_pitch_features():
    plain = midi.extract(_melody(C_MAJOR))
    with_drums = midi.extract(_melody(C_MAJOR, drums=10))
    assert with_drums["pitch_mean"] == plain["pitch_mean"]
    assert with_drums["drum_density"] > 0
    assert plain["drum_density"] == 0


def test_instrument_shares_use_general_midi_groups():
    features = midi.extract(_melody(C_MAJOR, program=33))
    assert features["share_bass"] == 1.0
    assert features["share_guitar"] == 0.0


def test_no_pitched_notes_raises():
    with pytest.raises(ValueError):
        midi.extract(pretty_midi.PrettyMIDI())


def test_all_features_are_finite():
    assert np.isfinite(list(midi.extract(_melody(C_MAJOR)).values())).all()


@pytest.mark.skipif(not config.MIDI_FEATURES.exists(), reason="a kinyerés még nem futott")
def test_extracted_features_are_complete():
    features = pd.read_parquet(config.MIDI_FEATURES)
    assert len(features) == 196
    assert features["song_id"].is_unique
    assert not features.isna().any().any()
