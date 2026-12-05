"""A közös Predictor, a saját mérőszámok és a címkék tesztjei."""

import numpy as np
import pandas as pd
import pytest

from mer import config, data, measures
from mer.features import melodic
from mer.inference import MAX_SECONDS, Predictor, Result, analysis_window, waveform
from mer.labels import SUBCATEGORY_NAMES, key_name

needs_models = pytest.mark.skipif(
    not (config.MODELS_DIR / "measures.parquet").exists() or not config.INDEX_CSV.exists(),
    reason="a modellek még nincsenek exportálva (scripts/export_models.py)",
)


def test_intensity_is_relative_to_the_song_level():
    sr = 16_000
    t = np.arange(sr * 6) / sr
    tone = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    tone[3 * sr:] *= 4  # a második fele hangosabb: kitörés
    quiet, loud = Predictor.intensity(0.05 * tone), Predictor.intensity(0.5 * tone)
    assert np.allclose(quiet["loudness_db"], loud["loudness_db"], atol=0.5)
    assert quiet.loc[quiet["time"] > 3.5, "loudness_db"].mean() > quiet.loc[quiet["time"] < 2.5, "loudness_db"].mean() + 6


def _result(top, close, probabilities=None):
    probabilities = probabilities if probabilities is not None else pd.Series([0.4, 0.35, 0.1, 0.1, 0.05], index=[1, 2, 3, 4, 5])
    return Result(
        probabilities=probabilities, by_source={}, top=top, close=close, subcategories=["Passionate", "Sweet"],
        transcript=None, lyrics_source="none", similar=pd.DataFrame(), map_point=(0, 0), intensity=pd.DataFrame(),
        timeline=None, analysed_seconds=30, duration_seconds=30, start_at=0.0, full=False, tempo=120.0, key=(9, False),
        energy=80.0, danceability=50.0, genres=[], instruments=[], themes=[], key_line=None, waveform=np.zeros(4),
    )


def test_label_and_adjectives_in_both_languages():
    close = _result([(1, 0.4), (2, 0.35)], close=True)
    assert close.label() == "Magabiztos + Vidám"
    assert close.label("en") == "Confident + Cheerful"
    assert _result([(1, 0.4), (2, 0.35)], close=False).label() == "Magabiztos"
    assert close.adjectives("en") == ["passionate", "sweet"]
    assert close.key_label() == "a-moll" and close.key_label("en") == "A minor"


def test_mood_map_position_follows_probabilities_and_energy():
    sad = _result([(3, 0.9), (5, 0.05)], False, pd.Series([0.0, 0.05, 0.9, 0.0, 0.05], index=[1, 2, 3, 4, 5]))
    happy = _result([(2, 0.9), (4, 0.05)], False, pd.Series([0.0, 0.9, 0.0, 0.1, 0.0], index=[1, 2, 3, 4, 5]))
    assert sad.mood_xy[0] < 0 < happy.mood_xy[0]
    assert sad.mood_xy[1] == pytest.approx(0.6)  # energia 80 → +0,6


def test_analysis_window_limits():
    assert analysis_window(0, None, full=False) == (0.0, 30.0)
    assert analysis_window(60, None, full=True) == (60.0, MAX_SECONDS)  # hosszú dal: legfeljebb 5 perc
    assert analysis_window(60, 600, full=True) == (60.0, MAX_SECONDS)
    assert analysis_window(60, 90, full=True) == (60.0, 30.0)
    assert analysis_window(60, 50, full=True) == (60.0, MAX_SECONDS)  # fordított sorrend: a vég figyelmen kívül
    assert analysis_window(-5, None, full=False) == (0.0, 30.0)


def test_key_names():
    assert key_name(0, True) == "C-dúr" and key_name(10, True, "en") == "B♭ major"


def test_waveform_is_normalised():
    env = waveform(np.concatenate([np.zeros(1000), np.ones(1000)]), bars=4)
    assert env.max() == pytest.approx(1.0) and env[0] == 0.0


def test_melodic_key_estimate_on_a_minor_scale():
    sr = config.SAMPLE_RATE
    t = np.arange(int(0.3 * sr)) / sr
    notes = [57, 59, 60, 62, 64, 65, 68, 69, 64, 60, 57] * 2
    y = np.concatenate([np.sin(2 * np.pi * 440 * 2 ** ((n - 69) / 12) * t) for n in notes]).astype(np.float32)
    _, (tonic, major) = melodic.extract_with_key(y)
    assert (tonic, major) == (9, False)


def test_percentile_scale():
    values = np.arange(100)
    assert measures.percentile(-1, values) == 0
    assert measures.percentile(49, values) == 50
    assert measures.percentile(1000, values) == 100


def test_every_subcategory_has_both_names():
    if not config.INDEX_CSV.exists():
        pytest.skip("nincs index")
    assert set(data.load_index()["category"]) <= set(SUBCATEGORY_NAMES)


@needs_models
@pytest.mark.slow
def test_predictor_quick_and_full():
    index = data.load_index()
    path = config.ROOT / index.loc[index["has_audio"], "audio_path"].iloc[0]
    predictor = Predictor(use_whisper=False)
    stages = []
    result = predictor.predict(
        path, lyrics_text="I walk alone in the rain tonight, thinking of you and the days gone by",
        progress=lambda stage, done, status: stages.append((stage, done)),
    )
    assert result.probabilities.sum() == pytest.approx(1.0, abs=1e-6)
    assert set(result.by_source) == {"audio", "lyrics"}
    assert len(result.subcategories) == 4 and len(result.similar) == 5
    assert 0 <= result.energy <= 100 and 0 <= result.danceability <= 100
    assert result.themes and result.key_line
    assert stages[-1] == ("summary", 1.0)
    assert [d for _, d in stages] == sorted(d for _, d in stages)  # a folyamat csak előre halad
    full = predictor.predict(path, full=True, model="svm", start_at=5, end_at=25)
    assert full.timeline is not None and full.lyrics_source == "none"
    assert full.start_at == 5 and abs(full.analysed_seconds - 20) < 0.1
    assert full.suno_profile is None
    profile = full.ensure_suno_profile()
    assert profile.tempo_bpm >= 45 and profile.sections

    # A „pontosabb” mód nélkül csak az AST dönt a hangzásról: más (de érvényes) eredmény
    if predictor.mert is not None:
        ast_only = predictor.predict(path, use_mert=False)
        assert ast_only.probabilities.sum() == pytest.approx(1.0, abs=1e-6)
        assert not np.allclose(ast_only.by_source["audio"], result.by_source["audio"])

    with_suno = predictor.predict(path, full=True, model="svm", start_at=0, end_at=20, include_suno=True)
    assert with_suno.suno_profile is not None
    assert len(with_suno.suno_profile.sections) >= 1


@pytest.mark.slow
def test_predictor_rejects_unusable_audio_with_clear_messages(tmp_path):
    import soundfile as sf

    sr = 22050
    predictor = Predictor(use_whisper=False)
    silence, short, tone = tmp_path / "csend.wav", tmp_path / "rovid.wav", tmp_path / "hang.wav"
    sf.write(silence, np.zeros(sr * 5, dtype=np.float32), sr)
    sf.write(short, 0.2 * np.sin(np.arange(sr // 2) / 10).astype(np.float32), sr)
    sf.write(tone, 0.2 * np.sin(np.arange(sr * 5) / 10).astype(np.float32), sr)
    bad_midi = tmp_path / "rossz.mid"
    bad_midi.write_bytes(b"nem midi")

    with pytest.raises(ValueError, match="csend"):
        predictor.predict(silence)
    with pytest.raises(ValueError, match="Túl rövid"):
        predictor.predict(short)
    with pytest.raises(ValueError, match="vége utánra"):
        predictor.predict(tone, start_at=30)
    with pytest.raises(ValueError, match="MIDI"):
        predictor.predict(tone, midi_path=bad_midi)
