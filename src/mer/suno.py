"""Suno v6 / v6.1 zenei DNS-elemző, prompt-fordító és API-mentes gyors chat motor."""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field
from typing import Protocol

import librosa
import numpy as np
import pandas as pd

from mer import config
from mer.features.ast import WINDOW_SECONDS
from mer.features.melodic import melody_contour
from mer.labels import GENRES, INSTRUMENTS, SUBCATEGORY_NAMES, key_name

MIX_DENSITIES: dict[str, tuple[str, str]] = {
    "deep_minimal": ("Mély / Minimal", "deep minimal mix, warm sub-bass focus, sparse space"),
    "sparse": ("Ritka / Csupasz", "sparse stripped-back arrangement, intimate breathing room"),
    "building": ("Építkező / Fokozódó", "gradually building tension, rising rhythm and opening filter"),
    "steady": ("Kiegyensúlyozott groove", "steady balanced groove, tight rhythmic pocket"),
    "full": ("Teljes / Gazdag mix", "full dense mix, wide stereo layering, driving rhythm"),
    "explosive": ("Robbanékony / Csúcspont", "explosive wall of sound, maximum punch and energy"),
    "fade": ("Lecsengő / Halkuló", "gradual dynamic wind-down, lingering reverb tail"),
}

VOCAL_ROLES: dict[str, tuple[str, str]] = {
    "instrumental": ("Hangszeres (nincs ének)", "instrumental, no vocals"),
    "whispered": ("Suttogó / Intim", "intimate whispered vocal delivery"),
    "lead": ("Fő énekhang", "expressive lead vocal"),
    "powerful": ("Erőteljes / Belting", "powerful soaring vocal delivery"),
    "harmonized": ("Többszólamú / Kórus", "layered vocal harmonies"),
    "chops": ("Vocal chop", "atmospheric vocal chops"),
    "rap": ("Ritmikus / Rap", "tight rhythmic vocal flow"),
}

TARGET_MODELS = ("v6", "v6-mini", "v6-wild", "v4")

# AudioSet címkék -> Suno-barát hangszer- és hangzásleírások
AST_TO_SUNO_INSTRUMENT: dict[str, str] = {
    "Synthesizer": "analog synth pads",
    "Electric guitar": "electric guitar",
    "Acoustic guitar": "acoustic guitar",
    "Guitar": "guitar",
    "Bass guitar": "warm bass guitar",
    "Double bass": "upright double bass",
    "Piano": "acoustic piano",
    "Electric piano": "electric piano",
    "Organ": "warm organ",
    "Hammond organ": "Hammond organ",
    "Drum machine": "crisp drum machine",
    "Drum kit": "punchy live drum kit",
    "Drum": "driving percussion",
    "Bass drum": "deep kick drum",
    "Snare drum": "crisp snare",
    "Hi-hat": "crisp hi-hats",
    "String section": "lush string section",
    "Violin, fiddle": "expressive violin",
    "Cello": "warm cello",
    "Brass instrument": "brass section",
    "Saxophone": "expressive saxophone",
    "Trumpet": "trumpet",
    "Flute": "airy flute",
    "Choir": "backing choir",
    "Banjo": "banjo",
    "Harmonica": "harmonica",
    "Accordion": "accordion",
    "Harp": "harp",
    "Vibraphone": "vibraphone",
}

VOCAL_TAG_LABELS = ("Singing", "Male singing", "Female singing", "Choir", "Rapping", "Whispering", "Screaming")
DRUM_TAG_LABELS = ("Drum kit", "Drum machine", "Drum", "Bass drum", "Snare drum", "Hi-hat", "Drum roll")

# Kétnyelvű hangszer-aliaszok a gyors chathez
INSTRUMENT_ALIASES: dict[str, str] = {
    "sub bass": "warm sub-bass", "sub-bass": "warm sub-bass", "sub": "warm sub-bass", "mélybasszus": "warm sub-bass",
    "basszus": "warm bass guitar", "bass": "warm bass guitar", "808": "heavy 808 sub-bass",
    "zongora": "acoustic piano", "piano": "acoustic piano",
    "elektromos zongora": "electric piano", "rhodes": "Rhodes electric piano", "electric piano": "electric piano",
    "szinti": "analog synth pads", "szintetizátor": "analog synth pads", "synth": "analog synth pads",
    "pad": "atmospheric synth pads", "arp": "arpeggiated synth", "arpeggio": "arpeggiated synth", "lead": "synth lead",
    "akusztikus gitár": "acoustic guitar", "acoustic guitar": "acoustic guitar",
    "elektromos gitár": "electric guitar", "torzított gitár": "distorted electric guitar", "gitár": "guitar",
    "dob": "punchy drums", "dobok": "punchy drums", "drums": "punchy drums",
    "dobgép": "crisp drum machine", "drum machine": "crisp drum machine", "élő dob": "live acoustic drums",
    "lábdob": "deep kick drum", "kick": "deep kick drum", "hi-hat": "crisp hi-hats",
    "vonósok": "lush string section", "strings": "lush string section", "hegedű": "violin", "cselló": "cello",
    "szaxofon": "saxophone", "sax": "saxophone", "trombita": "trumpet", "rézfúvós": "brass section",
    "fuvola": "flute", "kórus": "backing choir", "choir": "backing choir", "orgona": "warm organ",
}

SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "Intro": ("intro", "bevezető", "nyitány", "eleje", "elején"),
    "Verse": ("verse", "verze", "versszak"),
    "Pre-Chorus": ("pre-chorus", "prechorus", "felvezetés", "átvezetés"),
    "Chorus": ("chorus", "refrén", "refren", "csúcspont"),
    "Drop": ("drop", "robbanás"),
    "Bridge": ("bridge", "híd", "hid", "kiállás", "breakdown"),
    "Instrumental Break": ("solo", "szóló", "szolo", "break", "instrumental"),
    "Outro": ("outro", "vége", "végén", "levezetés", "befejezés"),
}


@dataclass
class SectionSpec:
    name: str
    start_sec: float
    end_sec: float
    mix_density: str = "steady"
    instruments: list[str] = field(default_factory=list)
    no_drums: bool = False
    vocal_role: str = "instrumental"
    melody_cue: str = "steady melodic groove"
    lyrics_lines: str = ""


@dataclass
class SunoPromptSpec:
    target_model: str = "v6"
    mode: str = "advanced"
    genre_phrase: str = "modern electronic pop"
    mood_phrase: str = "atmospheric and expressive"
    tempo_bpm: int = 120
    groove_desc: str = "steady driving pulse"
    key_label: str = "A minor"
    use_key: bool = True
    vocal_profile: str = "instrumental"
    vocal_language: str = ""
    instruments: list[str] = field(default_factory=list)
    melody_summary: str = "balanced melodic motif"
    mix_texture: str = "clean modern studio mix"
    exclude_tags: list[str] = field(default_factory=list)
    sections: list[SectionSpec] = field(default_factory=list)
    style_influence: int = 85
    weirdness: int = 30
    variety_off: bool = True
    include_neutral_lyrics: bool = False
    is_instrumental: bool = True


@dataclass
class CompiledSunoPrompt:
    style_prompt: str
    lyrics_prompt: str
    simple_prompt: str
    exclude_prompt: str
    settings_summary: str


def _ascii_key(tonic: int, major: bool) -> str:
    return key_name(tonic, major, "en").replace("♯", "#").replace("♭", "b")


def _clean_genre_name(raw_genre: str) -> str:
    name = GENRES.get(raw_genre, (raw_genre, raw_genre))[1]
    return name.lower().replace(" music", "").strip()


def _detect_groove(hand: dict[str, float], melody: dict[str, float], tempo: float, genres: list[tuple[str, float]]) -> str:
    perc = float(melody.get("percussive_ratio", 0.25))
    pulse = float(melody.get("pulse_clarity", 1.2))
    stability = float(melody.get("tempo_stability", 0.15))
    genre_str = " ".join(g.lower() for g, _ in genres)

    if perc < 0.12:
        return "floating beatless ambient pulse"
    if any(k in genre_str for k in ("house", "techno", "trance", "dance", "edm", "disco")) and 115 <= tempo <= 138:
        return "driving four-on-the-floor club groove"
    if "drum and bass" in genre_str or tempo >= 155:
        return "fast breakbeat rhythmic drive"
    if "hip hop" in genre_str or (75 <= tempo <= 102 and pulse > 1.3):
        return "heavy syncopated head-nodding groove"
    if stability > 0.25:
        return "organic expressive human tempo feel"
    if pulse > 1.45:
        return "tight punchy quantized pocket"
    return "steady mid-pocket rhythmic groove"


def _detect_mix_texture(hand: dict[str, float], melody: dict[str, float], tag_prob: dict[str, float]) -> str:
    centroid = float(hand.get("centroid_mean", 2000.0))
    flatness = float(melody.get("flatness_mean", 0.02))
    loud_range = float(melody.get("loudness_range", 12.0))
    cues = []
    if centroid < 1500:
        cues.append("warm low-end analog texture")
    elif centroid > 2600:
        cues.append("crisp bright modern highs")
    else:
        cues.append("balanced studio tonal balance")

    if loud_range < 9.0:
        cues.append("tight punchy master compression")
    elif loud_range > 16.0:
        cues.append("wide cinematic dynamic range")

    if tag_prob.get("Reverberation", 0.0) >= 0.08 or centroid < 1750:
        cues.append("spacious atmospheric reverb")
    if flatness > 0.06 or tag_prob.get("Distortion", 0.0) >= 0.08:
        cues.append("gritty saturated edge")
    return ", ".join(cues[:3])


def _detect_vocal_profile(
    tag_prob: dict[str, float],
    has_lyrics: bool,
    energy: float,
) -> tuple[str, bool]:
    sing = tag_prob.get("Singing", 0.0)
    male = tag_prob.get("Male singing", 0.0)
    female = tag_prob.get("Female singing", 0.0)
    rap = tag_prob.get("Rapping", 0.0)
    choir = tag_prob.get("Choir", 0.0)
    whisper = tag_prob.get("Whispering", 0.0)
    scream = tag_prob.get("Screaming", 0.0)

    vocal_score = max(sing, male, female, rap, choir)
    if not has_lyrics and vocal_score < 0.08:
        return "instrumental", True

    if rap >= max(sing, 0.12):
        return "rhythmic rap vocals", False
    gender = "male" if male > female * 1.15 and male >= 0.04 else ("female" if female > male * 1.15 and female >= 0.04 else "")
    tone = "powerful" if (energy >= 68 or scream >= 0.08) else ("intimate breathy" if (whisper >= 0.05 or energy < 40) else "expressive")
    lead = f"{tone} {gender} lead vocals".replace("  ", " ").strip()
    if choir >= 0.06:
        lead += " with layered choir harmonies"
    return lead, False


def _describe_melody(melody: dict[str, float]) -> str:
    voiced = float(melody.get("melody_voiced_ratio", 0.0))
    if voiced < 0.08:
        return "groove-driven chordal textures rather than a dense lead melody"
    mean_pitch = float(melody.get("melody_pitch_mean", 60.0))
    pitch_range = float(melody.get("melody_pitch_range", 8.0))
    leap_ratio = float(melody.get("melody_leap_ratio", 0.15))
    note_rate = float(melody.get("melody_note_rate", 1.5))
    vibrato = float(melody.get("melody_vibrato_extent", 0.0))

    reg = "deep low-register" if mean_pitch < 55 else ("soaring high-register" if mean_pitch > 67 else "mid-register")
    motion = "wide dramatic leaps" if leap_ratio >= 0.25 else ("repetitive hypnotic motif" if pitch_range < 6.0 else "smooth stepwise phrasing")
    pace = "fast arpeggiated movement" if note_rate > 2.6 else ("sustained lyrical notes" if note_rate < 1.1 else "steady melodic phrasing")
    extra = " with subtle vibrato" if vibrato > 28 else ""
    return f"{reg} {motion} with {pace}{extra}"


def _section_melody_cue(pitch: np.ndarray, voiced: np.ndarray, low_ratio: float, perc_ratio: float) -> str:
    if len(voiced) == 0 or voiced.mean() < 0.12:
        if low_ratio > 0.35 and perc_ratio < 0.32:
            return "deep sub-bass pulse, sustained pads"
        return "rhythmic chord progression, sparse lead"
    v_pitch = pitch[voiced]
    p_range = float(np.percentile(v_pitch, 90) - np.percentile(v_pitch, 10)) if len(v_pitch) > 3 else 4.0
    p_mean = float(np.mean(v_pitch))
    diffs = np.abs(np.diff(v_pitch)) if len(v_pitch) > 1 else np.zeros(1)
    if p_range < 4.5:
        return "hypnotic repetitive motif"
    if np.mean(diffs >= 3.0) > 0.3:
        return "expressive wide melodic leaps"
    if p_mean > 66:
        return "soaring upper-register hook"
    return "smooth stepwise melodic flow"


def _compute_frame_profiles(y: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """1 másodperces felbontású energiasáv-, ütősség- és kromagram-profil a szakaszoláshoz."""
    hop = max(256, int(0.1 * sr))
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    S_harm, S_perc = librosa.decompose.hpss(S)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    power = S**2 + 1e-12
    total_e = power.sum(axis=0)
    low_e = power[freqs <= 180].sum(axis=0)
    high_e = power[freqs >= 3500].sum(axis=0)
    harm_e = (S_harm**2).sum(axis=0)
    perc_e = (S_perc**2).sum(axis=0)

    rms = np.sqrt(total_e)
    low_ratio = low_e / total_e
    high_ratio = high_e / total_e
    perc_ratio = perc_e / (harm_e + perc_e + 1e-12)
    chroma = librosa.feature.chroma_stft(S=power, sr=sr)

    # 1 s-os blokkokra átlagolás (10 keret / mp)
    frames_per_sec = max(1, int(round(sr / hop)))
    n_sec = max(1, len(rms) // frames_per_sec)
    limit = n_sec * frames_per_sec

    def pool(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 1:
            return arr[:limit].reshape(n_sec, frames_per_sec).mean(axis=1)
        return arr[:, :limit].reshape(arr.shape[0], n_sec, frames_per_sec).mean(axis=2)

    return {
        "rms": pool(rms),
        "low_ratio": pool(low_ratio),
        "high_ratio": pool(high_ratio),
        "perc_ratio": pool(perc_ratio),
        "chroma": pool(chroma),
    }


def _choose_boundaries(prof: dict[str, np.ndarray], duration_sec: float) -> list[int]:
    n_sec = len(prof["rms"])
    if n_sec < 14:
        return [0, n_sec]
    if duration_sec <= 45:
        target_k, min_len = min(3, max(2, n_sec // 8)), 6
    elif duration_sec <= 120:
        target_k, min_len = min(5, max(3, n_sec // 14)), 9
    else:
        target_k, min_len = min(7, max(4, n_sec // 24)), 12

    rms_norm = prof["rms"] / (prof["rms"].max() + 1e-9)
    feat = np.vstack([
        rms_norm * 2.0,
        prof["perc_ratio"] * 2.0,
        prof["low_ratio"] * 1.5,
        prof["high_ratio"] * 1.2,
        prof["chroma"] * 0.6,
    ])
    try:
        raw_bounds = librosa.segment.agglomerative(feat, k=target_k)
        bounds = sorted({0, *[int(b) for b in raw_bounds], n_sec})
    except Exception:
        bounds = list(np.linspace(0, n_sec, target_k + 1, dtype=int))

    # Túl rövid szakaszok összevonása
    merged = [bounds[0]]
    for b in bounds[1:-1]:
        if b - merged[-1] >= min_len and (n_sec - b) >= min_len:
            merged.append(b)
    merged.append(n_sec)
    return merged


def _section_ast_instruments(
    start_sec: float,
    end_sec: float,
    window_tags: np.ndarray | None,
    tag_names: list[str] | None,
    global_instruments: list[str],
    low_ratio: float,
    high_ratio: float,
    no_drums: bool,
) -> tuple[list[str], float]:
    vocal_activity = 0.0
    found: list[str] = []
    if window_tags is not None and tag_names is not None and len(window_tags) > 0:
        idx_start = max(0, int(start_sec // WINDOW_SECONDS))
        idx_end = min(len(window_tags), int(np.ceil(end_sec / WINDOW_SECONDS)))
        if idx_end <= idx_start:
            idx_end = min(len(window_tags), idx_start + 1)
        mean_tags = window_tags[idx_start:idx_end].mean(axis=0)
        tag_map = dict(zip(tag_names, mean_tags))
        vocal_activity = max(float(tag_map.get(v, 0.0)) for v in VOCAL_TAG_LABELS)

        ranked = sorted(
            ((AST_TO_SUNO_INSTRUMENT[k], float(tag_map.get(k, 0.0))) for k in AST_TO_SUNO_INSTRUMENT),
            key=lambda x: -x[1],
        )
        for inst_name, prob in ranked:
            if prob < 0.03:
                continue
            if no_drums and any(d in inst_name for d in ("drum", "kick", "snare", "hi-hat", "percussion")):
                continue
            if inst_name not in found:
                found.append(inst_name)
            if len(found) >= 3:
                break

    if low_ratio >= 0.34 and "warm sub-bass" not in found:
        found.insert(0, "warm sub-bass")
    if not no_drums and high_ratio >= 0.14 and not any("hat" in i or "drum" in i for i in found):
        found.append("crisp hi-hats")
    if not found:
        found = [
            inst for inst in global_instruments
            if not (no_drums and any(d in inst for d in ("drum", "kick", "snare", "hi-hat", "percussion")))
        ][:3]
    if not found:
        found = ["warm sub-bass", "atmospheric synth pads"] if low_ratio >= 0.25 else ["warm chordal pads"]
    return found[:3], vocal_activity


def _segment_sections(
    y16: np.ndarray,
    sr: int,
    start_at: float,
    analysed_seconds: float,
    window_tags: np.ndarray | None,
    tag_names: list[str] | None,
    global_instruments: list[str],
    is_instrumental: bool,
    genres: list[tuple[str, float]],
    vocal_profile: str,
) -> list[SectionSpec]:
    prof = _compute_frame_profiles(y16, sr)
    bounds = _choose_boundaries(prof, analysed_seconds)
    n_sec = len(prof["rms"])
    rms_med = float(np.median(prof["rms"])) + 1e-9
    perc_med = float(np.median(prof["perc_ratio"])) + 1e-9
    is_electronic = any(
        k in " ".join(g.lower() for g, _ in genres)
        for k in ("electronic", "house", "techno", "trance", "edm", "dubstep", "drum and bass", "dance")
    )

    y_harm = librosa.effects.harmonic(y16)
    mel_pitch, mel_voiced, _ = melody_contour(y_harm, sr)
    mel_fps = len(mel_pitch) / max(len(y16) / sr, 1e-6)

    raw_sections: list[dict] = []
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        s_rms = float(prof["rms"][a:b].mean()) / rms_med
        s_perc = float(prof["perc_ratio"][a:b].mean())
        s_low = float(prof["low_ratio"][a:b].mean())
        s_high = float(prof["high_ratio"][a:b].mean())
        slope = float(prof["rms"][b - 1] - prof["rms"][a]) / rms_med if b - a > 2 else 0.0

        no_drums = s_perc < max(0.11, perc_med * 0.62)
        insts, vocal_act = _section_ast_instruments(
            a, b, window_tags, tag_names, global_instruments, s_low, s_high, no_drums
        )
        m_a, m_b = int(a * mel_fps), int(b * mel_fps)
        m_cue = _section_melody_cue(mel_pitch[m_a:m_b], mel_voiced[m_a:m_b], s_low, s_perc)
        raw_sections.append({
            "a": a, "b": b, "rms": s_rms, "perc": s_perc, "low": s_low,
            "high": s_high, "slope": slope, "no_drums": no_drums,
            "insts": insts, "vocal_act": vocal_act, "melody_cue": m_cue,
        })

    # Szakaszok elnevezése és mix-sűrűség hozzárendelése
    n = len(raw_sections)
    verse_idx, chorus_idx = 0, 0
    sections: list[SectionSpec] = []
    for i, sec in enumerate(raw_sections):
        rel_e = sec["rms"]
        is_first, is_last = (i == 0), (i == n - 1)
        if is_first and n >= 2 and (rel_e < 0.92 or sec["no_drums"] or sec["vocal_act"] < 0.05):
            name = "Intro"
            density = "deep_minimal" if (sec["low"] >= 0.30 or sec["no_drums"]) else "sparse"
        elif is_last and n >= 3 and rel_e < raw_sections[i - 1]["rms"] * 0.9:
            name = "Outro"
            density = "fade"
        elif rel_e >= 1.12 or (not sec["no_drums"] and sec["rms"] >= max(r["rms"] for r in raw_sections) * 0.92):
            chorus_idx += 1
            if is_electronic and sec["vocal_act"] < 0.06:
                name = "Drop" if chorus_idx == 1 else f"Drop {chorus_idx}"
            else:
                name = "Chorus" if chorus_idx == 1 else f"Final Chorus" if is_last else f"Chorus {chorus_idx}"
            density = "explosive" if rel_e >= 1.24 else "full"
        elif sec["slope"] > 0.25 and i < n - 1 and raw_sections[i + 1]["rms"] > rel_e:
            name = "Pre-Chorus"
            density = "building"
        elif i >= 2 and not is_last and (rel_e < 0.85 or sec["no_drums"]):
            name = "Bridge" if not is_instrumental else "Breakdown"
            density = "deep_minimal" if sec["low"] >= 0.32 else "sparse"
        else:
            verse_idx += 1
            name = f"Verse {verse_idx}"
            density = "sparse" if sec["no_drums"] else "steady"

        if is_instrumental or sec["vocal_act"] < 0.04:
            v_role = "instrumental"
        elif "rap" in vocal_profile:
            v_role = "rap"
        elif density in ("explosive", "full"):
            v_role = "powerful"
        elif density in ("deep_minimal", "sparse"):
            v_role = "whispered"
        else:
            v_role = "lead"

        sections.append(SectionSpec(
            name=name,
            start_sec=round(start_at + sec["a"], 1),
            end_sec=round(start_at + sec["b"], 1),
            mix_density=density,
            instruments=sec["insts"],
            no_drums=sec["no_drums"],
            vocal_role=v_role,
            melody_cue=sec["melody_cue"],
        ))
    return sections


def _default_exclude_tags(spec_genre: str, is_instrumental: bool, instruments: list[str]) -> list[str]:
    low = spec_genre.lower()
    joined_inst = " ".join(instruments).lower()
    excludes: list[str] = []
    if is_instrumental:
        excludes.extend(["vocals", "singing"])
    if any(k in low for k in ("ambient", "classical", "folk", "acoustic", "jazz")):
        excludes.extend(["autotune", "heavy distortion"])
    elif any(k in low for k in ("house", "techno", "electronic", "synth", "trance")):
        excludes.extend(["country twang", "heavy metal screaming"])
    elif any(k in low for k in ("rock", "metal", "punk", "grunge")):
        excludes.extend(["trap hi-hats", "autotune pop"])
    else:
        excludes.append("chaotic tempo shifts")
    if "electric guitar" not in joined_inst and "guitar" not in joined_inst and len(excludes) < 3:
        excludes.append("heavy distorted guitar")
    return excludes[:3]


def build_suno_profile(
    *,
    y16: np.ndarray | None = None,
    sr16: int = 16_000,
    hand: dict[str, float] | None = None,
    melody: dict[str, float] | None = None,
    genres: list[tuple[str, float]] | None = None,
    instruments: list[str] | None = None,
    subcategories: list[str] | None = None,
    tempo: float = 120.0,
    key: tuple[int, bool] = (9, False),
    energy: float = 55.0,
    danceability: float = 55.0,
    window_tags: np.ndarray | None = None,
    tag_names: list[str] | None = None,
    mean_tags: np.ndarray | None = None,
    has_lyrics: bool = False,
    detected_language: str = "",
    midi_features: dict[str, float] | None = None,
    start_at: float = 0.0,
    analysed_seconds: float = 30.0,
) -> SunoPromptSpec:
    """Kinyeri a Suno v6 / v6.1-re optimalizált zenei DNS-t és szakaszonkénti mix-tervet."""
    hand = hand or {}
    melody = melody or {}
    genres = genres or []
    instruments = instruments or []
    subcategories = subcategories or []

    tag_prob = dict(zip(tag_names, mean_tags)) if (tag_names is not None and mean_tags is not None) else {}
    primary_genres = [_clean_genre_name(g) for g, _ in genres[:2]]
    genre_phrase = " / ".join(primary_genres) if primary_genres else "modern atmospheric music"

    mood_words = [SUBCATEGORY_NAMES.get(s, (s, s))[1] for s in subcategories[:3]]
    mood_phrase = ", ".join(dict.fromkeys(w.lower() for w in mood_words)) or "moody and expressive"

    suno_instruments: list[str] = []
    for raw_inst in instruments:
        mapped = AST_TO_SUNO_INSTRUMENT.get(raw_inst) or INSTRUMENTS.get(raw_inst, (raw_inst, raw_inst))[1].lower()
        if mapped not in suno_instruments:
            suno_instruments.append(mapped)
    if midi_features:
        for group, label in (("synth", "analog synths"), ("keyboard", "piano / keys"), ("guitar", "guitar"), ("strings", "strings"), ("winds", "winds")):
            if midi_features.get(f"share_{group}", 0.0) >= 0.20 and label not in suno_instruments:
                suno_instruments.append(label)
    if not suno_instruments:
        suno_instruments = ["warm sub-bass", "analog synth pads", "punchy drums"]

    vocal_profile, is_instrumental = _detect_vocal_profile(tag_prob, has_lyrics, energy)
    groove_desc = _detect_groove(hand, melody, tempo, genres)
    melody_summary = _describe_melody(melody)
    mix_texture = _detect_mix_texture(hand, melody, tag_prob)

    if y16 is not None and len(y16) >= sr16 * 4:
        sections = _segment_sections(
            y16=y16, sr=sr16, start_at=start_at, analysed_seconds=analysed_seconds,
            window_tags=window_tags, tag_names=tag_names, global_instruments=suno_instruments,
            is_instrumental=is_instrumental, genres=genres, vocal_profile=vocal_profile,
        )
    else:
        sections = [
            SectionSpec("Intro", start_at, start_at + 10, "deep_minimal", suno_instruments[:2], no_drums=True, vocal_role="instrumental", melody_cue="deep hypnotic motif"),
            SectionSpec("Verse 1", start_at + 10, start_at + 20, "steady", suno_instruments[:3], no_drums=False, vocal_role="instrumental" if is_instrumental else "lead", melody_cue="smooth stepwise phrasing"),
            SectionSpec("Chorus", start_at + 20, start_at + analysed_seconds, "full", suno_instruments[:3], no_drums=False, vocal_role="instrumental" if is_instrumental else "powerful", melody_cue="soaring melodic hook"),
        ]

    # Ha az intro mély és dobmentes, a globális sub-bass kiemelése
    if sections and sections[0].mix_density == "deep_minimal" and "warm sub-bass" not in suno_instruments:
        suno_instruments.insert(0, "warm sub-bass")

    flatness = float(melody.get("flatness_mean", 0.02))
    stability = float(melody.get("tempo_stability", 0.12))
    weirdness = int(np.clip(22 + flatness * 140 + stability * 40, 20, 60))
    lang_code = "" if is_instrumental else detected_language

    return SunoPromptSpec(
        target_model="v6",
        mode="advanced",
        genre_phrase=genre_phrase,
        mood_phrase=mood_phrase,
        tempo_bpm=max(45, min(210, int(round(tempo)))),
        groove_desc=groove_desc,
        key_label=_ascii_key(*key),
        use_key=True,
        vocal_profile=vocal_profile,
        vocal_language=lang_code,
        instruments=suno_instruments[:5],
        melody_summary=melody_summary,
        mix_texture=mix_texture,
        exclude_tags=_default_exclude_tags(genre_phrase, is_instrumental, suno_instruments),
        sections=sections,
        style_influence=85,
        weirdness=weirdness,
        variety_off=True,
        include_neutral_lyrics=False,
        is_instrumental=is_instrumental,
    )


def _neutral_lines_for_section(section: SectionSpec) -> list[str]:
    if section.vocal_role == "instrumental" or section.name.startswith(("Intro", "Outro", "Drop", "Bridge", "Breakdown", "Instrumental")):
        return []
    if "Chorus" in section.name:
        return ["Hold the light across the night", "Echoes rising till we shine"]
    if "Pre-Chorus" in section.name:
        return ["Step by step the rhythm grows", "Waiting for the skyline glow"]
    return ["Moving slowly through the neon haze", "Every shadow keeps the steady pace"]


def _format_dynamic_arc(sections: list[SectionSpec]) -> str:
    if not sections:
        return "balanced dynamic progression"
    # A prompt angol: a magyar UI-címkék (MIX_DENSITIES[..][0]) nem kerülhetnek bele
    words = {
        "deep_minimal": "deep minimal", "sparse": "sparse", "building": "building", "steady": "steady",
        "full": "full, dense", "explosive": "explosive", "fade": "fading",
    }
    first = sections[0]
    if len(sections) == 1:
        desc = f"stays in a {words.get(first.mix_density, 'steady')} {first.name.lower()} feel throughout"
        return desc + " without drums" if first.no_drums else desc
    order = ("deep_minimal", "sparse", "fade", "steady", "building", "full", "explosive")
    peak = max(sections, key=lambda s: order.index(s.mix_density) if s.mix_density in order else 3)
    first_desc = f"opens with a {words.get(first.mix_density, 'sparse')} {first.name.lower()}"
    if first.no_drums:
        first_desc += " without drums"
    peak_desc = f"builds into a {words.get(peak.mix_density, 'full')} {peak.name.lower()}"
    if len(sections) >= 3 and sections[-1].mix_density == "fade":
        return f"{first_desc}, {peak_desc}, and fades cleanly at the outro"
    return f"{first_desc} and {peak_desc}"


def compile_suno_prompt(spec: SunoPromptSpec) -> CompiledSunoPrompt:
    """Összeállítja a Suno v6 / v6.1 (Advanced & Simple) vagy v4 formátumú másolható promptokat."""
    key_part = f" in {spec.key_label}" if spec.use_key and spec.key_label else ""
    inst_str = ", ".join(spec.instruments[:4]) if spec.instruments else "warm synths and drums"
    lang_map = {"hu": "Hungarian", "en": "English", "de": "German", "es": "Spanish", "fr": "French"}
    lang_hint = f" sung in {lang_map.get(spec.vocal_language, spec.vocal_language)}" if (not spec.is_instrumental and spec.vocal_language and spec.vocal_language != "en") else ""

    if spec.target_model == "v4":
        # Kompakt kulcsszavas forma (<= 200 karakter)
        parts = [spec.genre_phrase, spec.mood_phrase, f"{spec.tempo_bpm} BPM", spec.key_label if spec.use_key else "", *spec.instruments[:3], spec.vocal_profile]
        style_prompt = ", ".join(p for p in parts if p)[:195].rstrip(", ")
    else:
        # Suno v6 / v6.1 produceri leírás (natural-language creative brief)
        vocal_sentence = (
            f"Purely instrumental track featuring {spec.melody_summary}."
            if spec.is_instrumental
            else f"Features {spec.vocal_profile}{lang_hint} carrying {spec.melody_summary}."
        )
        arc = _format_dynamic_arc(spec.sections)
        wild_note = " Allow subtle experimental timbral variations." if spec.target_model == "v6-wild" else ""
        style_prompt = (
            f"{spec.genre_phrase.capitalize()} at {spec.tempo_bpm} BPM{key_part}, {spec.mood_phrase}, "
            f"driven by {inst_str} with a {spec.groove_desc}. "
            f"{vocal_sentence} "
            f"The arrangement {arc}, finished with {spec.mix_texture}.{wild_note}"
        )[:980].strip()

    # Lyrics & Structure (tag-szivárgás elkerülésével: tiszta sorok, max 3-4 módosító)
    lyric_blocks: list[str] = []
    for sec in spec.sections:
        cues = [MIX_DENSITIES.get(sec.mix_density, ("", "steady groove"))[1].split(",")[0].strip()]
        if sec.instruments:
            cues.append(", ".join(sec.instruments[:2]))
        if sec.no_drums:
            cues.append("no drums")
        if sec.vocal_role != "instrumental":
            cues.append(VOCAL_ROLES.get(sec.vocal_role, ("", "lead vocal"))[1])
        elif sec.melody_cue:
            cues.append(sec.melody_cue)

        header = f"[{sec.name} - {', '.join(cues[:4])}]"
        body = sec.lyrics_lines.strip()
        if not body and spec.include_neutral_lyrics and not spec.is_instrumental:
            body = "\n".join(_neutral_lines_for_section(sec))
        lyric_blocks.append(f"{header}\n{body}" if body else f"{header}\n")

    lyrics_prompt = "\n\n".join(lyric_blocks).strip()
    simple_prompt = (
        f"{spec.genre_phrase.capitalize()}, {spec.mood_phrase}, {spec.tempo_bpm} BPM{key_part}, "
        f"{inst_str}, {spec.vocal_profile}, {_format_dynamic_arc(spec.sections)}"
    )[:450]
    exclude_prompt = ", ".join(spec.exclude_tags[:4])
    variety_txt = "Variety: Off (0)" if spec.variety_off else "Variety: On"
    settings_summary = (
        f"Model: {spec.target_model} · Mode: {spec.mode.capitalize()} · "
        f"{variety_txt} · Style Influence: {spec.style_influence}% · Weirdness: {spec.weirdness}%"
    )
    return CompiledSunoPrompt(
        style_prompt=style_prompt,
        lyrics_prompt=lyrics_prompt,
        simple_prompt=simple_prompt,
        exclude_prompt=exclude_prompt,
        settings_summary=settings_summary,
    )


class ChatBackend(Protocol):
    """Közös chat-interfész: 1. körben helyi motor, 2. körben egyetemi GPT API (genai.uni-obuda.hu)."""

    def reply(self, message: str, spec: SunoPromptSpec) -> tuple[SunoPromptSpec, str]: ...


class LocalRuleChatBackend:
    """API-kulcs nélküli magyar/angol parancs- és szemantikai finomhangoló chat."""

    def __init__(self, encoder=None):
        self.encoder = encoder
        self._alias_keys = list(INSTRUMENT_ALIASES.keys())
        self._alias_embs = None

    def _semantic_instrument(self, text: str) -> str | None:
        if self.encoder is None:
            return None
        if self._alias_embs is None:
            self._alias_embs = self.encoder.encode(self._alias_keys, normalize_embeddings=True)
        q = self.encoder.encode([text], normalize_embeddings=True)[0]
        sims = self._alias_embs @ q
        best_idx = int(np.argmax(sims))
        return INSTRUMENT_ALIASES[self._alias_keys[best_idx]] if sims[best_idx] >= 0.56 else None

    @staticmethod
    def _target_indices(text: str, sections: list[SectionSpec]) -> list[int]:
        low = text.lower()
        hits: list[int] = []
        for canonical, aliases in SECTION_ALIASES.items():
            if any(a in low for a in aliases):
                for i, sec in enumerate(sections):
                    if canonical.lower() in sec.name.lower() or (canonical == "Chorus" and "Drop" in sec.name):
                        if i not in hits:
                            hits.append(i)
        return hits

    def _apply_tempo_key(self, low: str, updated: SunoPromptSpec, changes: list[str]) -> None:
        bpm_match = re.search(r"\b(\d{2,3})\s*(bpm|-?ra|-?re)?\b(?!\s*-?(?:as|es|os|ös|s\b))", low)
        has_bpm_cue = bool(bpm_match and (bpm_match.group(2) or any(w in low for w in ("bpm", "tempó", "tempo", "sebesség"))))
        if bpm_match and (has_bpm_cue or 55 <= int(bpm_match.group(1)) <= 195 and not re.search(r"\bv\d", low)):
            new_bpm = max(45, min(210, int(bpm_match.group(1))))
            updated.tempo_bpm = new_bpm
            changes.append(f"Tempó → {new_bpm} BPM")
        elif any(w in low for w in ("gyorsabb", "pörgősebb", "faster")):
            updated.tempo_bpm = min(210, updated.tempo_bpm + 10)
            changes.append(f"Tempó → {updated.tempo_bpm} BPM (+10)")
        elif any(w in low for w in ("lassabb", "nyugisabb", "slower")):
            updated.tempo_bpm = max(45, updated.tempo_bpm - 10)
            changes.append(f"Tempó → {updated.tempo_bpm} BPM (-10)")

        if any(w in low for w in ("hangnem nélkül", "ne legyen hangnem", "no key")):
            updated.use_key = False
            changes.append("Hangnem ajánlás kikapcsolva")
        else:
            key_match = re.search(r"\b([a-hA-H](?:#|b|isz|esz)?)\s*[-\s]?(dúr|moll|major|minor)\b", low)
            if key_match:
                note = key_match.group(1).upper().replace("ISZ", "#").replace("ESZ", "b")
                qual = "major" if key_match.group(2) in ("dúr", "major") else "minor"
                updated.key_label = f"{note} {qual}"
                updated.use_key = True
                changes.append(f"Hangnem → {updated.key_label}")

    def _apply_section_ops(
        self, low: str, updated: SunoPromptSpec, targets: list[int], changes: list[str]
    ) -> list[int]:
        if any(w in low for w in ("töröld", "vedd ki a szakaszt", "remove section")) and targets:
            removed = [updated.sections[i].name for i in targets]
            updated.sections = [s for idx, s in enumerate(updated.sections) if idx not in targets]
            changes.append(f"Eltávolított szakasz: {', '.join(removed)}")
            return []
        if any(w in low for w in ("új bridge", "tegyél bele egy bridge", "add bridge", "szóló", "solo", "új drop", "tegyél bele egy drop")):
            sec_name = "Guitar Solo" if ("szóló" in low or "solo" in low) else ("Drop" if "drop" in low else "Bridge")
            last_end = updated.sections[-1].end_sec if updated.sections else 30.0
            new_sec = SectionSpec(
                name=sec_name,
                start_sec=last_end,
                end_sec=last_end + 16.0,
                mix_density="explosive" if sec_name == "Drop" else "sparse",
                instruments=["electric guitar"] if "gitár" in low or "guitar" in low else updated.instruments[:2],
                vocal_role="instrumental",
                melody_cue="expressive lead solo" if "Solo" in sec_name else "contrasting atmospheric build",
            )
            insert_at = max(0, len(updated.sections) - 1) if updated.sections and "Outro" in updated.sections[-1].name else len(updated.sections)
            updated.sections.insert(insert_at, new_sec)
            changes.append(f"Új szakasz hozzáadva: [{sec_name}]")
        return targets

    def _apply_mix_and_vocals(
        self, low: str, updated: SunoPromptSpec, targets: list[int], target_secs: list[SectionSpec], changes: list[str]
    ) -> bool:
        drum_handled = False
        no_drum_phrases = ("dob nélkül", "dobok nélkül", "no drums", "without drums", "dobot vedd ki", "ne legyen dob")
        add_drum_phrases = ("lépjen be a dob", "több dob", "add drums", "erősebb dob", "ütősebb dob")
        if any(p in low for p in no_drum_phrases):
            for sec in target_secs:
                sec.no_drums = True
                sec.instruments = [i for i in sec.instruments if not any(d in i for d in ("drum", "kick", "snare", "hi-hat", "percussion"))]
            if not targets and "drums" not in updated.exclude_tags:
                updated.exclude_tags = (updated.exclude_tags + ["drums"])[:4]
            scope = ", ".join(s.name for s in target_secs) if targets else "egész dal"
            changes.append(f"Dob eltávolítva ({scope})")
            drum_handled = True
        elif any(p in low for p in add_drum_phrases):
            for sec in target_secs:
                sec.no_drums = False
                if not any("drum" in i or "kick" in i for i in sec.instruments):
                    sec.instruments.append("punchy kick & drums")
            updated.exclude_tags = [e for e in updated.exclude_tags if "drum" not in e]
            scope = ", ".join(s.name for s in target_secs) if targets else "egész dal"
            changes.append(f"Dobok erősítve ({scope})")
            drum_handled = True

        density_map = [
            (("mélyebb", "mély", "deep", "minimal", "minimál"), "deep_minimal"),
            (("ritkább", "csendes", "csupasz", "stripped", "sparse", "letisztult"), "sparse"),
            (("építkező", "fokozód", "build", "rising"), "building"),
            (("robbanjon", "erősebb", "explosive", "maximális", "zúzós"), "explosive"),
            (("teljes", "telt", "full mix", "gazdag"), "full"),
            (("halkul", "lecseng", "fade"), "fade"),
        ]
        for keys, dens in density_map:
            if any(k in low for k in keys):
                for sec in target_secs:
                    sec.mix_density = dens
                scope = ", ".join(s.name for s in target_secs) if targets else "minden szakasz"
                changes.append(f"Mix-sűrűség ({scope}) → {MIX_DENSITIES[dens][0]}")
                break

        if any(w in low for w in ("hangszeres", "ének nélkül", "instrumental", "no vocals")):
            updated.is_instrumental = True
            updated.vocal_profile = "instrumental"
            for sec in updated.sections:
                sec.vocal_role = "instrumental"
            if "vocals" not in updated.exclude_tags:
                updated.exclude_tags = (["vocals"] + updated.exclude_tags)[:4]
            changes.append("Mód → tiszta hangszeres (nincs ének)")
        elif any(w in low for w in ("férfi", "bariton", "tenor", "male")):
            updated.is_instrumental = False
            updated.vocal_profile = "deep gritty male baritone vocals" if ("mély" in low or "bariton" in low) else "expressive male lead vocals"
            updated.exclude_tags = [e for e in updated.exclude_tags if "vocal" not in e and "singing" not in e]
            for sec in target_secs:
                if sec.name not in ("Intro", "Outro"):
                    sec.vocal_role = "lead"
            changes.append(f"Énekhang → {updated.vocal_profile}")
        elif any(w in low for w in ("női", "nő", "szoprán", "female")):
            updated.is_instrumental = False
            updated.vocal_profile = "ethereal breathy female vocals" if ("lágy" in low or "ethereal" in low) else "expressive female lead vocals"
            updated.exclude_tags = [e for e in updated.exclude_tags if "vocal" not in e and "singing" not in e]
            for sec in target_secs:
                if sec.name not in ("Intro", "Outro"):
                    sec.vocal_role = "powerful" if "Chorus" in sec.name or "Drop" in sec.name else "lead"
            changes.append(f"Énekhang → {updated.vocal_profile}")
        elif any(w in low for w in ("suttog", "whisper")):
            for sec in target_secs:
                sec.vocal_role = "whispered"
            changes.append("Énekstílus → suttogó / intim")
        elif any(w in low for w in ("kórus", "harmónia", "choir")):
            for sec in target_secs:
                sec.vocal_role = "harmonized"
            changes.append("Énekstílus → többszólamú kórus")
        return drum_handled

    def _apply_instruments_and_mood(
        self,
        message: str,
        low: str,
        updated: SunoPromptSpec,
        targets: list[int],
        target_secs: list[SectionSpec],
        drum_handled: bool,
        changes: list[str],
    ) -> None:
        is_remove = any(w in low for w in ("nélkül", "vedd ki", "töröld", "ne legyen", "without", "remove", "exclude"))
        matched_insts: list[str] = []
        for alias in sorted(INSTRUMENT_ALIASES, key=len, reverse=True):
            if re.search(rf"\b{re.escape(alias)}\w*", low):
                val = INSTRUMENT_ALIASES[alias]
                if drum_handled and any(d in val for d in ("drum", "kick")):
                    continue
                if val not in matched_insts:
                    matched_insts.append(val)
        if not matched_insts and not drum_handled and any(w in low for w in ("több", "legyen", "adj", "tegyél", "nélkül", "vedd ki")):
            sem = self._semantic_instrument(message)
            if sem:
                matched_insts.append(sem)

        for inst in matched_insts:
            if is_remove:
                for sec in target_secs:
                    sec.instruments = [i for i in sec.instruments if inst.split()[-1] not in i]
                if not targets:
                    updated.instruments = [i for i in updated.instruments if inst.split()[-1] not in i]
                    if inst not in updated.exclude_tags:
                        updated.exclude_tags = (updated.exclude_tags + [inst])[:4]
                changes.append(f"Eltávolítva: {inst}")
            else:
                for sec in target_secs:
                    if inst not in sec.instruments:
                        sec.instruments = (sec.instruments + [inst])[:4]
                if inst not in updated.instruments:
                    updated.instruments = (updated.instruments + [inst])[:5]
                updated.exclude_tags = [e for e in updated.exclude_tags if inst not in e]
                changes.append(f"Hozzáadva: {inst}")

        mood_shifts = {
            "sötét": "dark, brooding",
            "cyberpunk": "dark futuristic cyberpunk",
            "retro": "1980s analog retro",
            "80-as": "1980s analog retro",
            "80s": "1980s analog retro",
            "lo-fi": "warm dusty lo-fi",
            "akusztikus": "organic acoustic",
            "vidám": "bright uplifting",
            "stadion": "anthemic stadium scale",
        }
        for key_w, tag in mood_shifts.items():
            if key_w in low and tag not in updated.mood_phrase:
                updated.mood_phrase = f"{tag}, {updated.mood_phrase}"
                changes.append(f"Hangulat bővítve: {tag}")

        for m in TARGET_MODELS:
            if m in low:
                updated.target_model = m
                changes.append(f"Suno modell → {m}")
                break

    def reply(self, message: str, spec: SunoPromptSpec) -> tuple[SunoPromptSpec, str]:
        updated = copy.deepcopy(spec)
        low = (message or "").lower().strip()
        if not low:
            return updated, "Írj egy kérést, például: „Az intro legyen mélyebb dob nélkül, a refrénbe több szinti kell.”"

        changes: list[str] = []
        self._apply_tempo_key(low, updated, changes)
        targets = self._target_indices(low, updated.sections)
        targets = self._apply_section_ops(low, updated, targets, changes)
        target_secs = [updated.sections[i] for i in targets] if targets else updated.sections
        drum_handled = self._apply_mix_and_vocals(low, updated, targets, target_secs, changes)
        self._apply_instruments_and_mood(message, low, updated, targets, target_secs, drum_handled, changes)

        if not changes:
            return updated, (
                "Nem ismertem fel konkrét zenei módosítást. Próbálj ilyeneket: "
                "„Az intro legyen mélyebb dob nélkül”, „118 BPM”, „Női ének helyett mély férfi bariton”, "
                "„A bridge csak zongora legyen”, „Elektromos gitár nélkül”."
            )
        return updated, "Frissítve: " + " · ".join(changes)


class OpenAICompatibleChatBackend:
    """Előkészített adapter a 2. körös API-s LLM-hez (pl. genai.uni-obuda.hu / gpt-oss-120b)."""

    def __init__(self, base_url: str, api_key: str, model: str = "gpt-oss-120b"):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key)

    def reply(self, message: str, spec: SunoPromptSpec) -> tuple[SunoPromptSpec, str]:
        raise NotImplementedError("A külső API-s LLM bekötése a 2. körben történik (genai.uni-obuda.hu).")


def spec_to_dict(spec: SunoPromptSpec) -> dict:
    return asdict(spec)
