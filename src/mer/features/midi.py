"""F4: MIDI jellemzők – hangmagasság, ritmus, dinamika, harmónia, hangszerelés.

A MIDI a teljes dalt tartalmazza, nem csak a 30 s-os klipet, ezért csak
időtől független jellemzőket használunk (arányok, sűrűségek, statisztikák).
A hangnem önmagában nem hordoz érzelmet, ezért a hangmagasság-hisztogramot a
becsült alaphangra forgatjuk: a `pc_rel_0` mindig az alaphang aránya.
"""

from __future__ import annotations

import numpy as np

# Krumhansl–Kessler hangnem-profilok, a 0. elem az alaphang
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# General MIDI program-tartományok
_INSTRUMENT_GROUPS = {
    "keyboard": range(0, 8),
    "guitar": range(24, 32),
    "bass": range(32, 40),
    "strings": range(40, 56),
    "winds": range(56, 80),
    "synth": range(80, 104),
}

_ROLL_FS = 10  # polifónia mérése 100 ms-os felbontással


def estimate_key(histogram: np.ndarray) -> tuple[int, bool, float]:
    """Alaphang (0–11), dúr-e, és a legjobb profil korrelációja a hisztogrammal."""
    best = (0, True, -np.inf)
    for tonic in range(12):
        rotated = np.roll(histogram, -tonic)
        for is_major, profile in ((True, _MAJOR), (False, _MINOR)):
            r = float(np.corrcoef(rotated, profile)[0, 1])
            if r > best[2]:
                best = (tonic, is_major, r)
    return best


def _summary(name: str, values: np.ndarray) -> dict[str, float]:
    return {f"{name}_mean": float(np.mean(values)), f"{name}_std": float(np.std(values))}


def _weighted_tempo(pm, end_time: float) -> tuple[float, int]:
    times, tempi = pm.get_tempo_changes()
    spans = np.diff(np.append(times, max(end_time, times[-1] + 1e-3)))
    return float(np.average(tempi, weights=spans)), len(tempi)


def extract(pm) -> dict[str, float]:
    """Egy betöltött PrettyMIDI objektum jellemzői."""
    pitched = [inst for inst in pm.instruments if not inst.is_drum and inst.notes]
    notes = [note for inst in pitched for note in inst.notes]
    if not notes:
        raise ValueError("A MIDI-ben nincs dallamhang")

    pitch = np.array([n.pitch for n in notes], dtype=float)
    velocity = np.array([n.velocity for n in notes], dtype=float)
    length = np.array([n.end - n.start for n in notes])
    end_time = pm.get_end_time()

    intervals = np.concatenate(
        [np.abs(np.diff([n.pitch for n in sorted(i.notes, key=lambda n: n.start)])) for i in pitched]
    )
    histogram = pm.get_pitch_class_histogram(use_duration=True, normalize=True)
    tonic, is_major, key_strength = estimate_key(histogram)
    tempo, n_tempo = _weighted_tempo(pm, end_time)

    active = (pm.get_piano_roll(fs=_ROLL_FS) > 0).sum(axis=0)
    sounding = active[active > 0]
    n_drum = sum(len(inst.notes) for inst in pm.instruments if inst.is_drum)

    features = {
        **_summary("pitch", pitch),
        "pitch_range": float(pitch.max() - pitch.min()),
        **_summary("interval", intervals),
        "step_ratio": float(np.mean(intervals <= 2)),
        **_summary("note_length", length),
        **_summary("velocity", velocity),
        "velocity_range": float(velocity.max() - velocity.min()),
        "note_density": len(notes) / end_time,
        "drum_density": n_drum / end_time,
        "tempo": tempo,
        "tempo_changes_per_min": 60 * (n_tempo - 1) / end_time,
        "polyphony_mean": float(sounding.mean()),
        "polyphony_max": float(sounding.max()),
        "silence_ratio": float(np.mean(active == 0)),
        "n_instruments": float(len(pitched)),
        "is_major": float(is_major),
        "key_strength": key_strength,
    }
    features |= {f"pc_rel_{i}": float(v) for i, v in enumerate(np.roll(histogram, -tonic))}
    for group, programs in _INSTRUMENT_GROUPS.items():
        count = sum(len(inst.notes) for inst in pitched if inst.program in programs)
        features[f"share_{group}"] = count / len(notes)
    return features
