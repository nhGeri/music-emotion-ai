"""Suno v6 / v6.1 DNS-elemzés, szegmentáció, prompt-fordító és chat tesztek."""

from __future__ import annotations

import numpy as np

from mer import suno


def _synthetic_dynamic_track(sr: int = 16_000) -> np.ndarray:
    """Szintetikus dal: 0–10s mély basszus intro dob nélkül, 10–24s erős magas/ütős drop."""
    t_intro = np.arange(10 * sr) / sr
    intro = 0.25 * np.sin(2 * np.pi * 65 * t_intro)

    t_drop = np.arange(14 * sr) / sr
    mel = 0.55 * np.sin(2 * np.pi * 440 * t_drop) + 0.35 * np.sin(2 * np.pi * 660 * t_drop)
    # Ütős impulzusok 120 BPM-en (0.5 s-onként)
    impulses = np.zeros_like(t_drop)
    step = int(0.5 * sr)
    for idx in range(0, len(impulses) - 400, step):
        impulses[idx:idx + 400] = np.random.default_rng(42).normal(0, 0.7, 400)
    drop = mel + impulses
    return np.concatenate([intro, drop]).astype(np.float32)


def test_build_suno_profile_detects_deep_intro_and_sections():
    y16 = _synthetic_dynamic_track()
    spec = suno.build_suno_profile(
        y16=y16,
        sr16=16_000,
        hand={"centroid_mean": 1800.0},
        melody={"percussive_ratio": 0.28, "pulse_clarity": 1.4, "tempo_stability": 0.10, "flatness_mean": 0.02, "loudness_range": 14.0, "melody_voiced_ratio": 0.4, "melody_pitch_mean": 62.0, "melody_pitch_range": 8.0, "melody_leap_ratio": 0.1, "melody_note_rate": 1.8, "melody_vibrato_extent": 10.0},
        genres=[("Electronic music", 0.6), ("House music", 0.4)],
        instruments=["Synthesizer", "Drum machine", "Bass guitar"],
        subcategories=["Brooding", "Intense"],
        tempo=120.0,
        key=(9, False),
        energy=70.0,
        danceability=78.0,
        has_lyrics=False,
        analysed_seconds=24.0,
    )
    assert spec.target_model == "v6"
    assert spec.key_label == "A minor"
    assert spec.use_key is True
    assert spec.is_instrumental is True
    assert len(spec.sections) >= 2
    assert spec.sections[0].name == "Intro"
    assert spec.sections[0].mix_density in ("deep_minimal", "sparse")
    assert spec.sections[0].no_drums is True


def test_compile_suno_prompt_v6_never_copies_original_lyrics_and_respects_limits():
    spec = suno.build_suno_profile(
        genres=[("Pop music", 0.8)],
        instruments=["Piano", "Drum kit"],
        subcategories=["Bittersweet", "Wistful"],
        tempo=98.0,
        key=(2, True),
        energy=48.0,
        danceability=55.0,
        has_lyrics=True,
        detected_language="hu",
    )
    compiled = suno.compile_suno_prompt(spec)
    assert len(compiled.style_prompt) <= 1000
    assert "98 BPM" in compiled.style_prompt
    assert "D major" in compiled.style_prompt
    assert "[Intro -" in compiled.lyrics_prompt
    assert "Variety: Off (0)" in compiled.settings_summary
    # Alapból nincs bemásolt szöveg (üres szerkezeti váz)
    assert "Hold the light" not in compiled.lyrics_prompt

    # Ha bekapcsoljuk a semleges vázat, akkor is csak a semleges váz jelenik meg
    spec.include_neutral_lyrics = True
    compiled_neutral = suno.compile_suno_prompt(spec)
    assert "Hold the light" in compiled_neutral.lyrics_prompt

    # v4 mód <= 200 karakter
    spec.target_model = "v4"
    compiled_v4 = suno.compile_suno_prompt(spec)
    assert len(compiled_v4.style_prompt) <= 200


def test_local_chat_edits_sections_bpm_vocals_and_excludes():
    spec = suno.build_suno_profile(
        genres=[("Electronic music", 0.8)],
        instruments=["Synthesizer", "Drum machine"],
        subcategories=["Intense"],
        tempo=120.0,
        key=(0, True),
        has_lyrics=False,
    )
    chat = suno.LocalRuleChatBackend(encoder=None)

    s1, msg1 = chat.reply("Az intro legyen mélyebb dob nélkül, és legyen 126 BPM", spec)
    assert s1.tempo_bpm == 126
    assert s1.sections[0].mix_density == "deep_minimal"
    assert s1.sections[0].no_drums is True
    assert "126 BPM" in msg1

    s2, msg2 = chat.reply("Legyen mély férfi bariton ének, elektromos gitár nélkül", s1)
    assert s2.is_instrumental is False
    assert "baritone" in s2.vocal_profile
    assert "electric guitar" in s2.exclude_tags
    assert "Frissítve" in msg2

    # "80-as stílus" ne írja felül a 126 BPM-et 80-ra!
    s3, _ = chat.reply("Legyen 80-as retro hangzás", s2)
    assert s3.tempo_bpm == 126
    assert "1980s analog retro" in s3.mood_phrase
