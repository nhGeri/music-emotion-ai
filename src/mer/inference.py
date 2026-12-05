"""Közös jóslás: ugyanez a kód fut a parancssorban, az appban és a Dockerben.

    python -m mer.inference dal.mp3 [--full]

Gyors elemzés: az első 30 s, csak a hangzás (és a felhasználó által megadott
szöveg, ha van). Teljes elemzés: a teljes dal 30 s-os szakaszokban, a Whisper
kiírja és angolra fordítja a dalszöveget, és a szöveg is beszámít.

A hangulatról a saját modelljeink döntenek. Az előtanított AST és MERT, valamint
a Whisper csak információt nyer ki (jellemzők, szöveg); a hang ág az AST-n és a
MERT-en tanult osztályozók átlaga. A műfaj- és hangszercímkéket az AST adja,
ezek csak kiegészítő információk.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd

from mer import config, measures, suno
from mer.features import ast as ast_features
from mer.features import audio as audio_features
from mer.features import lyrics as lyrics_features
from mer.features import melodic, transcribe
from mer.features import mert as mert_features
from mer.labels import GENRES, INSTRUMENTS, THEMES, VALENCE, cluster_name, key_name, subcategory_name

SEGMENT_SECONDS = 30.0  # a modellek 30 s-os klipeken tanultak
MIN_SEGMENT_SECONDS = 10.0
MIN_AUDIO_SECONDS = 2.0  # ennél rövidebb hangból nem lehet érdemben elemezni
SILENCE_PEAK = 1e-3  # ennél halkabb csúcs: gyakorlatilag csend (pl. lenémított mikrofon)
MAX_SECONDS = 300.0  # a teljes elemzés legfeljebb 5 percet vizsgál (sebesség és tárhely miatt)
INTENSITY_STEP = 0.5
WAVEFORM_BARS = 120
CLUSTERS = [1, 2, 3, 4, 5]
STAGES = ("load", "audio", "transcribe", "lyrics", "summary")
STAGE_WEIGHTS = {
    False: {"load": 0.15, "audio": 0.6, "summary": 0.25},
    True: {"load": 0.08, "audio": 0.42, "transcribe": 0.3, "lyrics": 0.08, "summary": 0.12},
}

ProgressCallback = Callable[[str, float, dict], None]


@dataclass
class Result:
    probabilities: pd.Series  # klaszter (1–5) → valószínűség, a végső eredmény
    by_source: dict[str, pd.Series]  # "audio", "lyrics", "midi"
    top: list[tuple[int, float]]
    close: bool
    subcategories: list[str]  # a 4 legjellemzőbb alkategória eredeti neve
    transcript: transcribe.Transcript | None
    lyrics_source: str  # "user", "whisper", "none"
    similar: pd.DataFrame
    map_point: tuple[float, float]
    intensity: pd.DataFrame
    timeline: pd.DataFrame | None
    analysed_seconds: float
    duration_seconds: float  # a betöltött rész hossza
    start_at: float
    full: bool
    tempo: float
    key: tuple[int, bool]
    energy: float
    danceability: float
    genres: list[tuple[str, float]]
    instruments: list[str]
    themes: list[int]  # a THEMES lista indexei
    key_line: str | None
    waveform: np.ndarray
    timing: dict[str, float] = field(default_factory=dict)
    suno_profile: suno.SunoPromptSpec | None = None
    _suno_context: dict | None = field(default=None, repr=False)

    @property
    def mood_xy(self) -> tuple[float, float]:
        """Szemléltető hely a hangulattérképen: (pozitivitás, energia), mindkettő −1…1."""
        valence = float(sum(self.probabilities[c] * VALENCE[c] for c in CLUSTERS))
        return valence, (self.energy - 50) / 50

    def label(self, lang: str = "hu") -> str:
        (first, _), (second, _) = self.top
        if self.close:
            return f"{cluster_name(first, lang, short=True)} + {cluster_name(second, lang, short=True)}"
        return cluster_name(first, lang, short=True)

    def adjectives(self, lang: str = "hu") -> list[str]:
        return [subcategory_name(s, lang) for s in self.subcategories]

    def key_label(self, lang: str = "hu") -> str:
        return key_name(*self.key, lang)

    def ensure_suno_profile(self) -> suno.SunoPromptSpec:
        if self.suno_profile is not None:
            return self.suno_profile
        if self._suno_context is not None:
            self.suno_profile = suno.build_suno_profile(**self._suno_context)
            self._suno_context = None
            return self.suno_profile
        self.suno_profile = suno.build_suno_profile(
            genres=self.genres, instruments=self.instruments, subcategories=self.subcategories,
            tempo=self.tempo, key=self.key, energy=self.energy, danceability=self.danceability,
            has_lyrics=self.lyrics_source != "none",
            detected_language=self.transcript.language if self.transcript else "",
            start_at=self.start_at, analysed_seconds=self.analysed_seconds,
        )
        return self.suno_profile


def analysis_window(start_at: float = 0.0, end_at: float | None = None, full: bool = True) -> tuple[float, float]:
    """(kezdés, hossz) másodpercben. Gyors elemzés: 30 s a kezdéstől; teljes: a megadott rész,
    de legfeljebb MAX_SECONDS. A hibás értékeket (negatív, fordított sorrend) kijavítja."""
    start_at = max(0.0, float(start_at or 0.0))
    limit = MAX_SECONDS if full else SEGMENT_SECONDS
    if end_at is not None and end_at > start_at:
        return start_at, min(float(end_at) - start_at, limit)
    return start_at, limit


def waveform(y: np.ndarray, bars: int = WAVEFORM_BARS) -> np.ndarray:
    """A hullámforma burkolója `bars` oszlopban, 0–1 között (a megjelenítéshez)."""
    chunks = np.array_split(np.abs(y), bars)
    env = np.array([np.sqrt(np.mean(c**2)) if len(c) else 0.0 for c in chunks])
    return env / (env.max() + 1e-9)


class _Progress:
    def __init__(self, callback: ProgressCallback | None, full: bool, will_transcribe: bool = True):
        raw_weights = dict(STAGE_WEIGHTS[full or will_transcribe])
        if not will_transcribe:
            raw_weights.pop("transcribe", None)
        total = sum(raw_weights.values()) or 1.0
        self.weights = {k: v / total for k, v in raw_weights.items()}
        self.callback = callback
        self.status = {s: ("waiting" if s in self.weights else "skipped") for s in STAGES}
        self.done = 0.0

    def update(self, stage: str, within: float = 0.0) -> None:
        for s in STAGES:
            if s == stage:
                self.status[s] = "running"
                break
        if self.callback:
            self.callback(stage, min(self.done + self.weights[stage] * within, 0.999), dict(self.status))

    def finish(self, stage: str) -> None:
        self.done += self.weights[stage]
        self.status[stage] = "done"
        if self.callback:
            done_val = 1.0 if stage == "summary" else min(self.done, 0.999)
            self.callback(stage, done_val, dict(self.status))


class Predictor:
    def __init__(
        self, models_dir: Path = config.MODELS_DIR, device: str | None = None, use_whisper: bool = True,
        whisper_size: str = transcribe.DEFAULT_MODEL,
    ):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self.meta = json.loads((models_dir / "meta.json").read_text(encoding="utf-8"))
        self.models = {
            (source, model): joblib.load(models_dir / f"{source}_{model}.joblib")
            for source in self.meta["sources"] for model in self.meta["models"]
        }
        self.subcat = {s: joblib.load(models_dir / f"{s}_subcat.joblib") for s in ("ast", "lyrics")}
        self.reference = pd.read_parquet(models_dir / "reference.parquet")
        self.measure_reference = pd.read_parquet(models_dir / "measures.parquet")
        self.projection = joblib.load(models_dir / "map.joblib")
        self.device = device
        self.ast = ast_features.load_model(device)
        # A hang ág forrásai: a meta.json-ban felsoroltak közül az AST és (ha van) a MERT
        self.audio_sources = [s for s in self.meta.get("audio_sources", ["ast"]) if s in self.meta["sources"]]
        self.mert = mert_features.load_model(device) if "mert" in self.audio_sources else None
        self.tag_names = ast_features.tag_names(self.ast[1])
        self.encoder = lyrics_features.load_encoder()
        self.theme_vectors = self.encoder.encode([phrase for phrase, _ in THEMES], normalize_embeddings=True)
        self.use_whisper = use_whisper
        self.whisper_size = whisper_size
        self._whisper = None

    @property
    def whisper(self):
        if self._whisper is None:
            self._whisper = transcribe.load_model(self.whisper_size, device=self.device)
        return self._whisper

    # --- forrásonkénti jóslás ----------------------------------------------------
    def _source_proba(self, source: str, vector: np.ndarray, models: list[str]) -> np.ndarray:
        x = vector.reshape(1, -1)
        return np.mean([self.models[source, m].predict_proba(x)[0] for m in models], axis=0)

    def _lyrics_embedding(self, text: str) -> np.ndarray:
        return lyrics_features.embed([text], self.encoder)[0]

    def _lyrics_vector(self, embedding: np.ndarray) -> np.ndarray:
        keep = [int(c.split("_")[1]) for c in self.meta["feature_columns"]["lyrics"]]
        return embedding[keep]

    def _midi_vector(self, path) -> tuple[np.ndarray, dict[str, float]]:
        from mer.data import load_midi
        from mer.features import midi

        values = midi.extract(load_midi(Path(path)))
        return np.array([values[c] for c in self.meta["feature_columns"]["midi"]]), values

    def _subcategories(self, vectors: dict[str, np.ndarray], n: int = 4) -> list[str]:
        scores: dict[str, list[float]] = {}
        for source, vector in vectors.items():
            model = self.subcat[source]
            for category, p in zip(model.classes_, model.predict_proba(vector.reshape(1, -1))[0]):
                scores.setdefault(category, []).append(p)
        return sorted(scores, key=lambda c: -np.mean(scores[c]))[:n]

    def _tags(self, tags: np.ndarray) -> tuple[list[tuple[str, float]], list[str]]:
        probability = dict(zip(self.tag_names, tags))
        genres = sorted(((g, probability.get(g, 0.0)) for g in GENRES), key=lambda t: -t[1])[:3]
        genres = [(g, p) for g, p in genres if p >= 0.01]
        total = sum(p for _, p in genres) or 1.0
        genres = [(g, p / total) for g, p in genres]
        instruments = sorted(((i, probability.get(i, 0.0)) for i in INSTRUMENTS), key=lambda t: -t[1])
        return genres, [i for i, p in instruments if p >= 0.03][:5]

    def _themes(self, embedding: np.ndarray, n: int = 3) -> list[int]:
        return [int(i) for i in np.argsort(-(self.theme_vectors @ embedding))[:n]]

    def _key_line(self, lines: list[str], embedding: np.ndarray) -> str | None:
        """A dal egészéhez legjobban illő sor: a szöveg „legjellemzőbb” mondata."""
        lines = [line.strip() for line in lines if len(line.split()) >= 4]
        if not lines:
            return None
        vectors = self.encoder.encode(lines, normalize_embeddings=True)
        best = lines[int(np.argmax(vectors @ embedding))]
        return best if len(best) <= 140 else best[:137].rsplit(" ", 1)[0] + "…"

    # --- intenzitás ------------------------------------------------------------
    @staticmethod
    def intensity(y: np.ndarray, sr: int = transcribe.SAMPLE_RATE) -> pd.DataFrame:
        """Hangerő a dal saját szintjéhez viszonyítva (a felvétel hangereje nem számít),
        fényesség és ütősség. Kitörés: a dal szokásos szintje fölé ugró rész."""
        hop = int(INTENSITY_STEP * sr)
        rms = librosa.feature.rms(y=y, frame_length=2 * hop, hop_length=hop)[0]
        loudness = librosa.amplitude_to_db(rms + 1e-9)
        loudness = loudness - np.median(loudness)
        brightness = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=2 * hop, hop_length=hop)[0]
        onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
        n = min(len(loudness), len(brightness), len(onset))
        punch = onset[:n] / (np.percentile(onset[:n], 95) + 1e-9)
        frame = pd.DataFrame({
            "time": np.arange(n) * INTENSITY_STEP,
            "loudness_db": loudness[:n],
            "brightness_hz": brightness[:n],
            "punch": np.clip(punch, 0, 1.5),
        })
        frame["burst"] = (frame["loudness_db"] > 6) | (frame["punch"] > 1.0)
        return frame

    # --- teljes jóslás ---------------------------------------------------------
    def predict(
        self, audio_path, full: bool = True, model: str = "all",
        lyrics_text: str | None = None, midi_path=None, progress: ProgressCallback | None = None,
        start_at: float = 0.0, end_at: float | None = None, include_suno: bool = False,
        transcribe_lyrics: bool | None = None, use_mert: bool = True,
    ) -> Result:
        """`start_at`/`end_at`: az elemzett rész másodpercben (legfeljebb `MAX_SECONDS` = 5 perc).
        `transcribe_lyrics`: kérjen-e Whisper-átiratot; alapból csak a teljes elemzés kér.
        `use_mert`: a hang ágban a MERT is számítson (pontosabb, de lassabb); nélküle csak az AST."""
        timing, start = {}, time.perf_counter()
        listen = full if transcribe_lyrics is None else transcribe_lyrics
        will_transcribe = bool(listen and self.use_whisper and not (lyrics_text and lyrics_text.strip()))
        step = _Progress(progress, full, will_transcribe=will_transcribe)
        models = self.meta["default_models"] if model == "all" else [model]

        # 1. Betöltés: 24 kHz a MERT-hez; ebből 22 050 Hz a saját mérésekhez, 16 kHz az AST-hez és a Whisperhez
        step.update("load")
        start_at, length = analysis_window(start_at, end_at, full)
        mert = self.mert if use_mert else None
        load_sr = mert_features.SAMPLE_RATE if mert is not None else config.SAMPLE_RATE
        y24, _ = librosa.load(audio_path, sr=load_sr, mono=True, offset=start_at, duration=length)
        raw = librosa.resample(y24, orig_sr=load_sr, target_sr=config.SAMPLE_RATE) if load_sr != config.SAMPLE_RATE else y24
        sr = config.SAMPLE_RATE
        if len(raw) < MIN_AUDIO_SECONDS * sr:
            total = librosa.get_duration(path=audio_path)
            if start_at > 0 and total - start_at < MIN_AUDIO_SECONDS:
                raise ValueError(
                    f"A kezdés ({int(start_at) // 60}:{int(start_at) % 60:02d}) a hang vége utánra esik "
                    f"(a hang {int(total) // 60}:{int(total) % 60:02d} hosszú). Adj meg korábbi kezdést."
                )
            raise ValueError(f"Túl rövid a hang: legalább {MIN_AUDIO_SECONDS:.0f} másodperc kell az elemzéshez.")
        if float(np.max(np.abs(raw))) < SILENCE_PEAK:
            raise ValueError(
                "A hangban nincs hallható jel (csend). Ellenőrizd, hogy a mikrofon nincs-e lenémítva, "
                "vagy hogy a fájlban van-e hang."
            )
        y16 = librosa.resample(y24, orig_sr=load_sr, target_sr=transcribe.SAMPLE_RATE)
        segment = int(SEGMENT_SECONDS * transcribe.SAMPLE_RATE)
        if full:
            starts = range(0, max(len(y16) - int(MIN_SEGMENT_SECONDS * transcribe.SAMPLE_RATE), 1), segment)
            parts = [y16[s:s + segment] for s in starts]
            seconds = [s / transcribe.SAMPLE_RATE for s in starts]
            middle = max(0, len(raw) // 2 - int(SEGMENT_SECONDS * sr) // 2)
            excerpt = raw[middle:middle + int(SEGMENT_SECONDS * sr)]
        else:
            parts = [y16[:segment]]
            seconds = [0.0]
            excerpt = raw[: int(SEGMENT_SECONDS * sr)]
        analysed = y16 if full else parts[0]
        timing["load"] = time.perf_counter() - start
        step.finish("load")

        # 2. Hangzás: AST- (és MERT-) jellemzők szakaszonként, és a saját mérőszámok.
        # Szakaszonként a hang ág: az AST-n és a MERT-en tanult osztályozók átlaga.
        t = time.perf_counter()
        ast_vectors, ast_tags, ast_window_tags, segment_proba = [], [], [], []
        for i, (part, offset) in enumerate(zip(parts, seconds)):
            step.update("audio", i / (len(parts) + 1))
            vector, tags, w_tags = ast_features.analyze_windows(part, *self.ast)
            ast_vectors.append(vector)
            ast_tags.append(tags)
            ast_window_tags.append(w_tags)
            branch = [self._source_proba("ast", vector, models)]
            if mert is not None:
                first = int(offset * mert_features.SAMPLE_RATE)
                piece = y24[first:first + int(SEGMENT_SECONDS * mert_features.SAMPLE_RATE)]
                branch.append(self._source_proba("mert", mert.embedding(piece), models))
            segment_proba.append(np.mean(branch, axis=0))
        step.update("audio", len(parts) / (len(parts) + 1))
        excerpt = librosa.util.normalize(excerpt)
        hand, _ = audio_features.analyze(excerpt)
        melody, key = melodic.extract_with_key(excerpt)
        raw_measures = measures.raw(hand, melody)
        scores = measures.scores(raw_measures, self.measure_reference)
        segment_proba = np.array(segment_proba)
        by_source = {"audio": pd.Series(segment_proba.mean(axis=0), index=CLUSTERS)}
        vectors = {"ast": np.mean(ast_vectors, axis=0)}
        mean_ast_tags = np.mean(ast_tags, axis=0)
        window_tags_all = np.vstack(ast_window_tags) if ast_window_tags else None
        genres, instruments = self._tags(mean_ast_tags)
        timing["audio"] = time.perf_counter() - t
        step.finish("audio")

        # 3–4. Dalszöveg: megadott szöveg, vagy teljes elemzésnél a Whisper átirata
        transcript, text, lines, lyrics_source = None, "", [], "none"
        if lyrics_text and lyrics_text.strip():
            text, lines, lyrics_source = lyrics_text, lyrics_text.splitlines(), "user"
        elif will_transcribe:
            t = time.perf_counter()
            step.update("transcribe")
            transcript = transcribe.transcribe(analysed, self.whisper)
            if transcript.has_lyrics:
                text, lines, lyrics_source = transcript.text, transcript.segments, "whisper"
            timing["transcribe"] = time.perf_counter() - t
            step.finish("transcribe")
        themes, key_line = [], None
        if "lyrics" in step.weights:
            step.update("lyrics")
        if text:
            embedding = self._lyrics_embedding(text)
            vectors["lyrics"] = self._lyrics_vector(embedding)
            by_source["lyrics"] = pd.Series(self._source_proba("lyrics", vectors["lyrics"], models), index=CLUSTERS)
            themes = self._themes(embedding)
            key_line = self._key_line(re.split(r"(?<=[.!?])\s+|\n", " \n".join(lines)), embedding)
        if "lyrics" in step.weights:
            step.finish("lyrics")

        midi_values = None
        if midi_path is not None:
            try:
                midi_vec, midi_values = self._midi_vector(midi_path)
            except Exception as exc:
                raise ValueError(
                    "A MIDI-fájl nem olvasható (hibás, vagy nem MIDI). Próbáld MIDI nélkül, vagy egy másik .mid fájllal."
                ) from exc
            by_source["midi"] = pd.Series(self._source_proba("midi", midi_vec, models), index=CLUSTERS)

        # 5. Összegzés: fúzió és kiegészítők
        step.update("summary")
        final = pd.concat(by_source.values(), axis=1).mean(axis=1)
        order = final.sort_values(ascending=False)
        top = [(int(order.index[0]), float(order.iloc[0])), (int(order.index[1]), float(order.iloc[1]))]
        close = top[0][1] - top[1][1] < self.meta["close_margin"]

        distance = np.linalg.norm(self.reference[[f"p{c}" for c in CLUSTERS]].to_numpy() - final.to_numpy(), axis=1)
        similar = self.reference.assign(distance=distance).nsmallest(5, "distance")[["title", "artist", "cluster", "distance"]]
        point = self.projection.transform(final.to_numpy().reshape(1, -1))[0]
        timeline = None
        if full:
            timeline = pd.DataFrame(segment_proba, columns=CLUSTERS)
            timeline.insert(0, "start", [start_at + i * SEGMENT_SECONDS for i in range(len(parts))])
        intensity = self.intensity(analysed)
        analysed_seconds = len(analysed) / transcribe.SAMPLE_RATE
        subcategories = self._subcategories(vectors)
        suno_ctx = {
            "y16": analysed, "sr16": transcribe.SAMPLE_RATE, "hand": hand, "melody": melody,
            "genres": genres, "instruments": instruments, "subcategories": subcategories,
            "tempo": raw_measures["tempo"], "key": key, "energy": scores["energy"],
            "danceability": scores["danceability"], "window_tags": window_tags_all,
            "tag_names": self.tag_names, "mean_tags": mean_ast_tags,
            "has_lyrics": bool(text), "detected_language": transcript.language if transcript else "",
            "midi_features": midi_values, "start_at": start_at, "analysed_seconds": analysed_seconds,
        }
        suno_profile = suno.build_suno_profile(**suno_ctx) if include_suno else None
        timing["total"] = time.perf_counter() - start
        step.finish("summary")

        return Result(
            probabilities=final, by_source=by_source, top=top, close=close,
            subcategories=subcategories, transcript=transcript, lyrics_source=lyrics_source,
            similar=similar, map_point=(float(point[0]), float(point[1])), intensity=intensity, timeline=timeline,
            analysed_seconds=analysed_seconds, duration_seconds=len(y16) / transcribe.SAMPLE_RATE, start_at=start_at,
            full=full, tempo=raw_measures["tempo"], key=key, energy=scores["energy"], danceability=scores["danceability"],
            genres=genres, instruments=instruments, themes=themes, key_line=key_line,
            waveform=waveform(y16), timing=timing, suno_profile=suno_profile,
            _suno_context=None if include_suno else suno_ctx,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Egy dal hangulatának becslése")
    parser.add_argument("audio")
    parser.add_argument("--full", action="store_true", help="a teljes dal elemzése (dalszöveggel)")
    parser.add_argument("--model", default="all")
    args = parser.parse_args()
    result = Predictor().predict(
        args.audio, full=args.full, model=args.model,
        progress=lambda stage, done, _: print(f"  {done:4.0%} {stage}", flush=True),
    )
    for cluster, p in result.probabilities.sort_values(ascending=False).items():
        print(f"K{cluster} {cluster_name(cluster):32} {p:.1%}")
    print("Eredmény:", result.label(), "|", ", ".join(result.adjectives()))
    print(f"Tempó {result.tempo:.0f} BPM · {result.key_label()} · energia {result.energy:.0f} · táncolhatóság {result.danceability:.0f}")
    print("Műfaj:", result.genres, "| hangszerek:", result.instruments)
    print("Témák:", [THEMES[i][1][0] for i in result.themes], "| kulcssor:", result.key_line is not None)
    print("Idő:", {k: round(v, 1) for k, v in result.timing.items()})


if __name__ == "__main__":
    main()
