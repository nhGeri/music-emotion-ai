"""Saját mérőszámok 0–100 skálán: energia és táncolhatóság.

Mindkettő több mért jellemző átlaga, és mindegyik jellemzőt az adatbázis
892 dalához viszonyítjuk (percentilis): az 50 azt jelenti, hogy a dal ebben az
adatbázis középmezőnyében van. A felvétel hangereje nem számít, mert a hangot
betöltéskor csúcsra normalizáljuk, és a jellemzők többsége arány.

Ezek szemléltető mérőszámok, nem a hangulatmodell bemenetei.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mer import config

# Energia: hangerő, ütések sűrűsége, fényesség, ütős hangzás aránya, zajosság
ENERGY = ("rms_mean", "onset_mean", "centroid_mean", "percussive_ratio", "flatness_mean")
# Táncolhatóság: erős, szabályos lüktetés, táncos tempó (kb. 118 BPM körül)
DANCE = ("pulse_clarity", "tempo_regularity", "tempo_fit")
TARGET_TEMPO = 118.0
COLUMNS = (*ENERGY, *DANCE, "tempo")


def raw(audio_features: dict, melodic_features: dict) -> dict[str, float]:
    """A mérőszámok nyers értékei egy dalra (az `audio.analyze` és a `melodic.extract` kimenetéből)."""
    tempo = float(audio_features["tempo"])
    return {
        "rms_mean": float(audio_features["rms_mean"]),
        "onset_mean": float(audio_features["onset_mean"]),
        "centroid_mean": float(audio_features["centroid_mean"]),
        "percussive_ratio": float(melodic_features["percussive_ratio"]),
        "flatness_mean": float(melodic_features["flatness_mean"]),
        "pulse_clarity": float(melodic_features["pulse_clarity"]),
        "tempo_regularity": -float(melodic_features["tempo_stability"]),
        "tempo_fit": -abs(tempo - TARGET_TEMPO),
        "tempo": tempo,
    }


def reference() -> pd.DataFrame:
    """Az adatbázis dalainak nyers mérőszámai (a kísérletekben részt vevő 892 dal)."""
    audio = pd.read_parquet(config.AUDIO_FEATURES).set_index("song_id")
    melodic = pd.read_parquet(config.MELODIC_FEATURES).set_index("song_id")
    songs = pd.read_csv(config.SPLITS_CSV, dtype={"song_id": str})["song_id"]
    rows = {s: raw(audio.loc[s].to_dict(), melodic.loc[s].to_dict()) for s in songs}
    return pd.DataFrame.from_dict(rows, orient="index")[list(COLUMNS)]


def percentile(value: float, values: np.ndarray) -> float:
    """Hány százaléka kisebb az adatbázisban ennél az értéknél (0–100)."""
    values = np.sort(np.asarray(values))
    return float(100 * np.searchsorted(values, value, side="right") / len(values))


def scores(measures: dict[str, float], ref: pd.DataFrame) -> dict[str, float]:
    def mean_percentile(names):
        return round(float(np.mean([percentile(measures[n], ref[n].to_numpy()) for n in names])))

    return {"energy": mean_percentile(ENERGY), "danceability": mean_percentile(DANCE)}
