"""Zenei hangulatfelismerő és Suno v6/v6.1 Prompt Stúdió – Streamlit webalkalmazás.

Futtatás:
    streamlit run app/streamlit_app.py

Képernyők: feltöltés/link → elemzés folyamatban → eredmény ↔ Suno Stúdió.
"""

from __future__ import annotations

import copy
import csv
import datetime as dt
import html
import json
import sys
import tempfile
import threading
import traceback
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from mer import config, suno
from mer.audio_link import DownloadedAudio, youtube_video_error
from mer.inference import MAX_SECONDS, MIN_AUDIO_SECONDS, SEGMENT_SECONDS, STAGES, Predictor, analysis_window
from mer.labels import GENRES, INSTRUMENTS, THEMES, cluster_name

APP_DIR = Path(__file__).parent
APK_PATH = APP_DIR / "assets" / "MusicEmotionAI.apk"
FEEDBACK_CSV = config.DATA_DIR / "feedback" / "feedback.csv"
ACCENT, TEXT, MUTED, GRID, GREY1, GREY2 = "#d4ff3a", "#efeee8", "#8d8c86", "#1f1f23", "#b9b8b1", "#4a4a4e"
MOOD_COLORS = {1: "#efeee8", 2: "#a9c23a", 3: "#8d8c86", 4: "#5d6b2a", 5: "#4e4d53"}
MODELS = ["all", "svm", "logreg", "rf", "xgb", "knn", "mlp"]

# --- Szövegek két nyelven ---------------------------------------------------------
TEXTS = {
    "hu": {
        "brand": "Zenei hangulatfelismerő",
        "ready": "Modell készen áll", "loading": "Modell betöltése", "running": "Elemzés fut", "done": "Elemzés kész",
        "eyebrow": "MI · Hangzás · Dalszöveg · Suno v6",
        "headline": "Milyen<br><em>hangulatú</em><br>ez a dal?",
        "lede": "Tölts fel egy dalt vagy vegyél fel egy részletet (az Android appban YouTube-linket is megadhatsz): a mesterséges intelligencia elemzi a hangzását, a szerkezetét és a szövegét, majd megmutatja a hangulatát – vagy Suno v6.1 promptot készít belőle.",
        "signal": "Bemenet", "no_signal": "— nincs jel —", "signal_on": "● jel",
        "style": "Stílus", "mood": "Hangulat", "tempo": "Tempó", "length": "Hossz", "format": "Formátum", "size": "Méret",
        "steps": ["Tölts fel egy dalt vagy vegyél fel egy részletet", "Válassz analizálást vagy Suno promptot", "Nézd meg és finomhangold"],
        "sec_song": "[01] A dal", "sec_mode": "[02] Művelet",
        "drop_title": "Húzd ide a dalt", "drop_types": "MP3 · WAV · OGG · FLAC · M4A — legfeljebb 200 MB", "drop_browse": "vagy tallózás",
        "link_title": "YouTube-link", "link_platforms": "a telefon tölti le",
        "link_ph": "https://www.youtube.com/watch?v=… vagy https://youtu.be/…",
        "link_btn": "Betöltés", "link_clear": "Link törlése", "link_loading": "A telefon letölti a hangot – a folyamat az oldal alján látszik.",
        "mic": "Inkább felvennél egy részletet a mikrofonnal?", "settings": "Beállítások",
        "model": "Modell", "model_help": "Alapból négy modell átlaga dönt; itt egy-egy modell külön is kipróbálható.",
        "models": {"all": "Együttes (ajánlott)", "svm": "SVM", "logreg": "Logisztikus regresszió", "rf": "Random Forest",
                   "xgb": "XGBoost", "knn": "kNN", "mlp": "Neurális háló (MLP)"},
        "lyrics_in": "Dalszöveg (nem kötelező)", "lyrics_ph": "Ha megadod, a rendszer ezt használja a kiírt szöveg helyett.",
        "midi_in": "MIDI-fájl (nem kötelező)",
        "range_start": "Kezdés (perc:mp)", "range_end": "Vége (perc:mp)", "range_end_ph": "teljes hossz",
        "range_help": "Feltöltésnél vagy felvételnél a teljes hossz automatikusan kitöltődik. Az elemzés legfeljebb 5 percet vizsgál.",
        "range_bad": "Az időt perc:másodperc alakban add meg, például 1:30.",
        "window_hint": "Elemzett rész: {full}.",
        "window_capped": "A dal hosszabb, ezért az elemzés legfeljebb 5 percet vizsgál.",
        "depth_quick": "Gyors · 30 mp", "depth_full": "Teljes dal",
        "depth_help_quick": "Gyors: a dal középső 30 másodperce (vagy a megadott kezdéstől), kb. fél perc alatt.",
        "depth_help_full": "Teljes dal: az egész dal (legfeljebb 5 perc) szakaszonként, 1–2 perc alatt.",
        "mode_quick": "gyors elemzés",
        "precise": "Pontosabb · MERT zenei modell is",
        "precise_help": "Bekapcsolva a MERT zenei modell is beleszól a hangzás értékelésébe: pontosabb (első tipp 53,9% → 56,7%), de az elemzés kb. másfél-kétszer annyi ideig tart.",
        "precise_chip": "pontosabb",
        "analyze": "Analizálás", "suno_mode": "Suno prompt",
        "analyze_desc": "Teljes hangzás- és szövegelemzés, hangulatprofil, intenzitás és 3D térkép (tiszta nézet).",
        "suno_desc": "Teljes elemzés + szakaszonkénti mix-DNS, hangszergyűjtés és szerkeszthető Suno v6 / v6.1 prompt.",
        "too_short": "Túl rövid a hang ({sec:.1f} mp): legalább {min:.0f} másodperc kell az elemzéshez.",
        "start_after_end": "A kezdés ({start}) a hang vége után van (a hang {len} hosszú). Adj meg korábbi kezdést.",
        "end_before_start": "A „Vége” legyen később, mint a „Kezdés”.",
        "run_failed": "Az elemzés nem sikerült. Próbáld újra, vagy válassz másik fájlt.",
        "bad_audio": "Ezt a fájlt nem sikerült hangként beolvasni. Próbálj egy másik MP3, WAV, OGG, FLAC vagy M4A fájlt.",
        "apk_title": "Android app",
        "apk_desc": "Telepítsd a telefonodra: ugyanez az oldal appként, és ott <b>YouTube-linket</b> is megadhatsz (a telefon tölti le a hangot). Telepítéskor engedélyezd az ismeretlen forrásból való telepítést. Android 8 vagy újabb kell.",
        "apk_btn": "APK letöltése",
        "need_input": "Előbb tölts fel egy dalt vagy készíts felvételt (az appban YouTube-linket is) – utána indítható a művelet.",
        "click_to_start": "Kattints az egyik kártyára az indításhoz.",
        "cancel": "Megszakítás", "now": "Most", "process": "Folyamat",
        "stage_names": {"load": "Dal betöltése", "audio": "Hangzás elemzése", "transcribe": "Dalszöveg kiírása",
                        "lyrics": "Dalszöveg értelmezése", "summary": "Stílus és hangulat összegzése"},
        "stage_msgs": {"load": "A dalt betöltjük és előkészítjük.", "audio": "A hangzást hallgatjuk: hangszerelés, tempó, hangnem.",
                       "transcribe": "Kiírjuk a dalszöveget a felvételből.", "lyrics": "Értelmezzük a dalszöveget: témák és hangulat.",
                       "summary": "Összegezzük a stílust, a hangulatot és a szerkezetet."},
        "stage_axis": {"load": "betöltés", "audio": "hangzás feldolgozása", "transcribe": "szöveg kiírása",
                       "lyrics": "szöveg értelmezése", "summary": "összegzés"},
        "status": {"done": "kész", "running": "folyamatban", "waiting": "várakozik", "skipped": "nem része"},
        "new": "Új dal elemzése", "save": "Eredmény mentése",
        "open_suno": "Suno Stúdió →", "back_result": "← Vissza az elemzéshez", "suno_save": "Prompt mentése",
        "mode_analyze": "teljes elemzés", "mode_suno": "suno prompt",
        "song_mood": "A dal hangulata", "mood_map": "Hangulattérkép",
        "map_axes": ("Energikus", "Nyugodt", "Szomorú", "Vidám"), "map_quads": ("Feszült", "Eufórikus", "Melankolikus", "Békés"),
        "energy": "Energia", "dance": "Táncolhatóság", "key": "Hangnem",
        "profile": "Hangulatprofil", "sound": "Hangzás", "lyrics": "Dalszöveg", "key_line": "Kulcssor", "tone": "Hangvétel",
        "no_instruments": "nincs egyértelmű hangszer", "no_lyrics": "nem volt felismerhető ének",
        "style_unclear": "nem egyértelmű",
        "details": "Részletek", "tabs": ["Források", "Időbeli alakulás", "Intenzitás", "3D térkép", "Hasonló dalok"],
        "sources_note": "A végső eredmény a források valószínűségeinek átlaga.",
        "source_names": {"audio": "Hangzás", "lyrics": "Dalszöveg", "midi": "MIDI"}, "most_likely": "legvalószínűbb",
        "transcript": "Felismert dalszöveg", "translated": "Felismert nyelv: {lang} – angolra fordítva",
        "timeline_note": "A hangulat 30 másodperces szakaszonként, a hangzás alapján.",
        "intensity_note": "A hangerő a dal saját átlagához viszonyítva, így a felvétel szintje nem számít. A pontok kitöréseket jelölnek: hirtelen hangos vagy ütős részeket.",
        "brightness_note": "Fényesség: a magas, éles hangok aránya.",
        "dbmap_note": "Az adatbázis 892 dala térben. Húzd az egérrel vagy az ujjaddal a forgatáshoz, görgess vagy csippents a nagyításhoz, mutass egy pontra a címéért. A jelmagyarázatra kattintva egy-egy hangulat elrejthető.",
        "map_views": {"model": "Hangulattér", "features": "Jellemzők"},
        "map_view_notes": {"model": "A modell szerinti elrendezés: a közeli pontok a modell szerint hasonló hangulatúak.",
                           "features": "Tengelyek: pozitivitás (szomorú → vidám), energia és táncolhatóság – a saját mérőszámaink."},
        "map_axes_model": ["1. irány", "2. irány", "3. irány"], "map_axes_features": ["Pozitivitás", "Energia", "Táncolhatóság"],
        "map_controls": {"spin": "Forgatás", "reset": "Alaphelyzet"},
        "similar_note": "Az adatbázis hangulatban legközelebbi dalai.",
        "feedback": "Egyetértesz az eredménnyel?", "yes": "Igen", "no": "Nem", "which": "Szerinted milyen a hangulata?",
        "send": "Visszajelzés küldése", "thanks": "Köszönjük a visszajelzést.",
        "time": "Idő (s)", "loudness": "Hangerő (dB)", "brightness": "Fényesség (Hz)", "segment": "Szakasz kezdete (s)",
        "you": "Ez a dal", "title": "Cím", "artist": "Előadó",
        "tempo_words": ("Lassú, ráérős lüktetés", "Közepes tempó", "Gyors, pörgős lüktetés"),
        "major_word": "Világosabb, nyitott szín", "minor_word": "Sötétebb, borongós szín",
        "energy_words": ("visszafogott", "közepes", "erőteljes"),
        "summary_audio": "{tempo_word} ({bpm} BPM), {key} hangnemű, {energy_word} energiájú hangzás{instr}.",
        "summary_instr": ", főként {items}",
        "summary_lyrics": " A szöveg főbb témái: {themes}.", "summary_close": " A dal a(z) {second} hangulatot is erősen hordozza.",
        "foot": "A pontossági adatok az adatbázison mért, előadók szerint szétválasztott keresztvalidációból származnak (első tipp 53,9%, első két tipp 77,1%, a pontosabb móddal 56,7% és 77,8%; vak tippelés 20%). Az energia és a táncolhatóság saját mérőszám, az adatbázis dalaihoz viszonyítva. A stílus és a hangszerek az előtanított AST hangmodell becslései. Az AST és a MERT zenei modell csak jellemzőket ad: a hangulatról a saját modelljeink döntenek. Adatbázis: MIREX-like Mood Dataset (Panda et al., 2013), CC BY-NC-SA 4.0 – csak nem kereskedelmi célra.",
        "report_title": "Hangulatelemzés",
        "suno_preview": "Dal Preview · az elemzés összefoglalója",
        "suno_builder": "Finomhangolás (nem kötelező)",
        "suno_copy_title": "Ezt másold be a Sunóba",
        "suno_hint_custom": "A Sunóban: <b>Create</b> → kapcsold <b>Custom</b> módra.",
        "suno_hint_simple": "A Sunóban: <b>Create</b> → <b>Simple</b> mód (egy mező).",
        "suno_hint_copy": "Minden doboz jobb felső sarkában van egy másolás gomb – a számok sorrendjében haladj.",
        "suno_where_styles": "a „Styles” mezőbe",
        "suno_where_lyrics": "a „Lyrics” mezőbe",
        "suno_where_exclude": "More Options → „Exclude styles”",
        "suno_where_settings": "More Options – csak állítsd be",
        "suno_where_desc": "a „Song description” mezőbe",
        "suno_settings_field": "Csúszkák",
        "suno_on": "bekapcsolva",
        "suno_tab_basics": "Alapok", "suno_tab_sections": "Szakaszok", "suno_tab_chat": "Chat",
        "suno_chat_ph": "Írj módosítást (pl. Az intro legyen mélyebb dob nélkül, a refrénbe több szinti kell)...",
        "suno_chat_send": "Alkalmaz",
    },
    "en": {
        "brand": "Music mood recognizer",
        "ready": "Model ready", "loading": "Loading model", "running": "Analysis running", "done": "Analysis done",
        "eyebrow": "AI · Sound · Lyrics · Suno v6",
        "headline": "What's the<br><em>mood</em> of<br>this song?",
        "lede": "Upload a song or record a clip (in the Android app you can also paste a YouTube link): the AI analyses its sound, structure and lyrics, then shows its mood — or builds a Suno v6.1 prompt blueprint.",
        "signal": "Input", "no_signal": "— no signal —", "signal_on": "● signal",
        "style": "Style", "mood": "Mood", "tempo": "Tempo", "length": "Length", "format": "Format", "size": "Size",
        "steps": ["Upload a song or record a clip", "Choose Analyze or Suno prompt", "View and refine the result"],
        "sec_song": "[01] The song", "sec_mode": "[02] Action",
        "drop_title": "Drop your song here", "drop_types": "MP3 · WAV · OGG · FLAC · M4A — up to 200 MB", "drop_browse": "or browse",
        "link_title": "YouTube link", "link_platforms": "downloaded by your phone",
        "link_ph": "https://www.youtube.com/watch?v=… or https://youtu.be/…",
        "link_btn": "Load", "link_clear": "Clear link", "link_loading": "Your phone is downloading the audio – progress is shown at the bottom.",
        "mic": "Rather record a clip with your microphone?", "settings": "Settings",
        "model": "Model", "model_help": "By default four models are averaged; here you can try each model on its own.",
        "models": {"all": "Ensemble (recommended)", "svm": "SVM", "logreg": "Logistic regression", "rf": "Random Forest",
                   "xgb": "XGBoost", "knn": "kNN", "mlp": "Neural network (MLP)"},
        "lyrics_in": "Lyrics (optional)", "lyrics_ph": "If given, the system uses these instead of the transcription.",
        "midi_in": "MIDI file (optional)",
        "range_start": "Start (min:sec)", "range_end": "End (min:sec)", "range_end_ph": "full length",
        "range_help": "When a file or recording is loaded, its full duration is filled in automatically. Up to 5 minutes are analysed.",
        "range_bad": "Enter times as minutes:seconds, for example 1:30.",
        "window_hint": "Analysed part: {full}.",
        "window_capped": "The song is longer, so the analysis covers up to 5 minutes.",
        "depth_quick": "Quick · 30 s", "depth_full": "Full song",
        "depth_help_quick": "Quick: the middle 30 seconds of the song (or from the start you set), in about half a minute.",
        "depth_help_full": "Full song: the whole song (up to 5 minutes) section by section, in 1–2 minutes.",
        "mode_quick": "quick analysis",
        "precise": "More accurate · add the MERT music model",
        "precise_help": "When on, the MERT music model also judges the sound: more accurate (first guess 53.9% → 56.7%), but the analysis takes about 1.5–2 times as long.",
        "precise_chip": "more accurate",
        "analyze": "Analyze", "suno_mode": "Suno prompt",
        "analyze_desc": "Full audio & lyrics analysis, mood profile, intensity and 3D map (clean view).",
        "suno_desc": "Full analysis + section-by-section mix DNA, instruments & editable Suno v6 / v6.1 prompt.",
        "too_short": "The audio is too short ({sec:.1f} s): at least {min:.0f} seconds are needed.",
        "start_after_end": "The start ({start}) is after the end of the audio (it is {len} long). Choose an earlier start.",
        "end_before_start": "The end must be later than the start.",
        "run_failed": "The analysis failed. Try again or choose another file.",
        "bad_audio": "This file could not be read as audio. Try another MP3, WAV, OGG, FLAC or M4A file.",
        "apk_title": "Android app",
        "apk_desc": "Install it on your phone: the same page as an app, where you can also paste <b>YouTube links</b> (your phone downloads the audio). Allow installing from unknown sources when asked. Requires Android 8 or newer.",
        "apk_btn": "Download APK",
        "need_input": "Upload a song or record a clip first (in the app, a YouTube link works too) to enable the actions.",
        "click_to_start": "Click a card to start right away.",
        "cancel": "Cancel", "now": "Now", "process": "Process",
        "stage_names": {"load": "Loading the song", "audio": "Analysing the sound", "transcribe": "Transcribing the lyrics",
                        "lyrics": "Interpreting the lyrics", "summary": "Summarising style and mood"},
        "stage_msgs": {"load": "Loading and preparing the song.", "audio": "Listening to the sound: arrangement, tempo, key.",
                       "transcribe": "Writing out the lyrics from the recording.", "lyrics": "Interpreting the lyrics: themes and mood.",
                       "summary": "Summarising style, mood and song structure."},
        "stage_axis": {"load": "loading", "audio": "processing sound", "transcribe": "transcribing",
                       "lyrics": "interpreting lyrics", "summary": "summary"},
        "status": {"done": "done", "running": "in progress", "waiting": "waiting", "skipped": "not included"},
        "new": "Analyse a new song", "save": "Save result",
        "open_suno": "Suno Studio →", "back_result": "← Back to analysis", "suno_save": "Save prompt",
        "mode_analyze": "full analysis", "mode_suno": "suno prompt",
        "song_mood": "The mood of the song", "mood_map": "Mood map",
        "map_axes": ("Energetic", "Calm", "Sad", "Happy"), "map_quads": ("Tense", "Euphoric", "Melancholic", "Peaceful"),
        "energy": "Energy", "dance": "Danceability", "key": "Key",
        "profile": "Mood profile", "sound": "Sound", "lyrics": "Lyrics", "key_line": "Key line", "tone": "Tone",
        "no_instruments": "no clear instrument", "no_lyrics": "no recognisable vocals",
        "style_unclear": "unclear",
        "details": "Details", "tabs": ["Sources", "Over time", "Intensity", "3D map", "Similar songs"],
        "sources_note": "The final result is the average of the sources' probabilities.",
        "source_names": {"audio": "Sound", "lyrics": "Lyrics", "midi": "MIDI"}, "most_likely": "most likely",
        "transcript": "Transcribed lyrics", "translated": "Detected language: {lang} – translated to English",
        "timeline_note": "The mood in 30-second sections, based on the sound.",
        "intensity_note": "Loudness relative to the song's own average, so the recording level does not matter. Dots mark bursts: sudden loud or punchy parts.",
        "brightness_note": "Brightness: the share of high, sharp sounds.",
        "dbmap_note": "The 892 songs of the dataset in 3D. Drag with the mouse or your finger to rotate, scroll or pinch to zoom, point at a dot for its title. Click the legend to hide a mood.",
        "map_views": {"model": "Mood space", "features": "Features"},
        "map_view_notes": {"model": "The model's arrangement: nearby points have a similar mood according to the model.",
                           "features": "Axes: positivity (sad → happy), energy and danceability – our own measures."},
        "map_axes_model": ["Direction 1", "Direction 2", "Direction 3"], "map_axes_features": ["Positivity", "Energy", "Danceability"],
        "map_controls": {"spin": "Rotate", "reset": "Reset"},
        "similar_note": "The songs of the dataset closest in mood.",
        "feedback": "Do you agree with the result?", "yes": "Yes", "no": "No", "which": "What mood would you say it has?",
        "send": "Send feedback", "thanks": "Thanks for the feedback.",
        "time": "Time (s)", "loudness": "Loudness (dB)", "brightness": "Brightness (Hz)", "segment": "Section start (s)",
        "you": "This song", "title": "Title", "artist": "Artist",
        "tempo_words": ("Slow, relaxed pulse", "Medium tempo", "Fast, driving pulse"),
        "major_word": "Brighter, open colour", "minor_word": "Darker, moodier colour",
        "energy_words": ("restrained", "moderate", "powerful"),
        "summary_audio": "{tempo_word} ({bpm} BPM), in {key}, with a {energy_word} sound{instr}.",
        "summary_instr": ", mainly {items}",
        "summary_lyrics": " The main themes of the lyrics: {themes}.", "summary_close": " The song also strongly carries a {second} mood.",
        "foot": "Accuracy figures come from artist-separated cross-validation on the dataset (first guess 53.9%, top two 77.1%, with the more accurate mode 56.7% and 77.8%; chance 20%). Energy and danceability are our own measures, relative to the songs of the dataset. Style and instruments are estimates of the pretrained AST audio model. AST and the MERT music model only provide features: the mood is decided by our own models. Dataset: MIREX-like Mood Dataset (Panda et al., 2013), CC BY-NC-SA 4.0 – non-commercial use only.",
        "report_title": "Mood analysis",
        "suno_preview": "Song Preview · analysis summary",
        "suno_builder": "Fine-tune (optional)",
        "suno_copy_title": "Copy this into Suno",
        "suno_hint_custom": "In Suno: <b>Create</b> → switch to <b>Custom</b> mode.",
        "suno_hint_simple": "In Suno: <b>Create</b> → <b>Simple</b> mode (one field).",
        "suno_hint_copy": "Each box has a copy button in its top-right corner – go in numbered order.",
        "suno_where_styles": "into “Styles”",
        "suno_where_lyrics": "into “Lyrics”",
        "suno_where_exclude": "More Options → “Exclude styles”",
        "suno_where_settings": "More Options – just set these",
        "suno_where_desc": "into “Song description”",
        "suno_settings_field": "Sliders",
        "suno_on": "on",
        "suno_tab_basics": "Basics", "suno_tab_sections": "Sections", "suno_tab_chat": "Chat",
        "suno_chat_ph": "Type a tweak (e.g. Make intro deeper without drums, add synth to chorus)...",
        "suno_chat_send": "Apply",
    },
}

if "lang" not in st.session_state:
    st.session_state["lang"] = "HU"
if "screen" not in st.session_state:
    st.session_state["screen"] = "upload"
st.set_page_config(
    page_title="Music mood recognizer" if st.session_state["lang"] == "EN" else "Zenei hangulatfelismerő",
    page_icon="🎵", layout="wide",
)


def lang() -> str:
    return "en" if st.session_state.get("lang") == "EN" else "hu"


def t(key: str):
    return TEXTS[lang()][key]


def css() -> None:
    base = (APP_DIR / "style.css").read_text(encoding="utf-8")
    dynamic = (
        f':root {{ --drop-title: {json.dumps(t("drop_title"), ensure_ascii=False)}; --drop-types: {json.dumps(t("drop_types"), ensure_ascii=False)}; '
        f'--drop-browse: {json.dumps(t("drop_browse"), ensure_ascii=False)}; }}'
        f'.st-key-mode_analyze button::after {{ content: {json.dumps(t("analyze_desc"), ensure_ascii=False)}; }}'
        f'.st-key-mode_suno button::after {{ content: {json.dumps(t("suno_desc"), ensure_ascii=False)}; }}'
    )
    st.markdown(f"<style>{base}{dynamic}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def _predictor_loader() -> tuple[threading.Thread, dict]:
    """A modelleket háttérszálon tölti be, amint az első látogató megnyitja az oldalt.

    Így a felület azonnal használható, és mire a felhasználó feltölti a dalt és
    elindítja az elemzést, az AST, a MERT, a MiniLM és a Whisper is a memóriában van.
    A szál nem hív Streamlit-függvényt, csak a modelleket tölti be.
    """
    holder: dict = {}

    def load() -> None:
        try:
            predictor = Predictor()
            if predictor.use_whisper:
                predictor.whisper  # a Whisper is előre töltődjön, ne az első elemzéskor
            _warm_run(predictor)
            holder["predictor"] = predictor
        except Exception as exc:  # az elemzés indításakor jelezzük
            traceback.print_exc(file=sys.stderr)
            holder["error"] = exc

    thread = threading.Thread(target=load, name="mer-preload", daemon=True)
    thread.start()
    return thread, holder


def _warm_run(predictor: Predictor) -> None:
    """Egy próbaelemzés egy 4 s-os generált hangon. Az első elemzéskor egyszer lefordul
    a librosa (numba) kódja, és ez a felhőben kb. fél perc; így ez nem a látogatóra vár."""
    import soundfile as sf

    sr = 22050
    tone = 0.2 * np.sin(2 * np.pi * np.linspace(220, 660, 4 * sr) * np.arange(4 * sr) / sr)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as handle:
        path = Path(handle.name)
    try:
        sf.write(path, tone.astype(np.float32), sr)
        predictor.predict(path, full=True, include_suno=True)
    except Exception:  # a bemelegítés hibája nem akadályozza az appot
        traceback.print_exc(file=sys.stderr)
    finally:
        path.unlink(missing_ok=True)


def warm_up() -> None:
    """Elindítja a háttérbetöltést (egyszer a szerver élete alatt), és nem vár rá."""
    _predictor_loader()


def predictor_ready() -> bool:
    thread, _ = _predictor_loader()
    return not thread.is_alive()


def load_predictor() -> Predictor:
    """A betöltött modellek; ha a háttérbetöltés még fut, megvárja."""
    thread, holder = _predictor_loader()
    thread.join()
    if "error" in holder:
        raise holder["error"]
    return holder["predictor"]


@st.cache_data(show_spinner=False, max_entries=8)
def preview(data: bytes, suffix: str) -> tuple[np.ndarray, float]:
    """Hullámforma és hossz a feltöltött vagy linkelt hanghoz (a „Bemenet” kártyához)."""
    import librosa

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(data)
    path = Path(handle.name)
    try:
        y, sr = librosa.load(path, sr=8000, mono=True, duration=900)
    except Exception:  # nem hangfájl vagy sérült: a feltöltő képernyő üzenetet ír ki
        return np.zeros(64), 0.0
    finally:
        path.unlink(missing_ok=True)
    from mer.inference import waveform

    return waveform(y, 64), len(y) / sr


def parse_time(text: str) -> float | None:
    """„1:30”, „90” vagy üres → másodperc (üres: 0). Hibás formátumnál None."""
    text = (text or "").strip()
    if not text:
        return 0.0
    try:
        if ":" in text:
            minutes, seconds = text.split(":", 1)
            value = int(minutes) * 60 + float(seconds)
        else:
            value = float(text)
    except ValueError:
        return None
    return value if value >= 0 else None


def mmss(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def wave_svg(env: np.ndarray, progress: float | None = None, height: int = 90, playhead: bool = False) -> str:
    """Hullámforma oszlopokkal; a `progress` arányáig lime, utána szürke."""
    n = len(env)
    width, gap = 1000, 3
    bar = width / n - gap
    rects = []
    for i, v in enumerate(env):
        h = max(4.0, float(v) * (height - 8))
        color = ACCENT if progress is not None and i < progress * n else ("#3a3a40" if progress is not None else "#2c2c31")
        rects.append(f'<rect x="{i * (bar + gap):.1f}" y="{(height - h) / 2:.1f}" width="{bar:.1f}" height="{h:.1f}" fill="{color}"/>')
    line = ""
    if playhead and progress is not None:
        x = min(progress, 0.999) * width
        line = f'<rect x="{x:.1f}" y="0" width="2" height="{height}" fill="{TEXT}"/>'
    return f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none" width="100%" height="{height}">{"".join(rects)}{line}</svg>'


BRAND_ICON = (
    f'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke-width="2.4" stroke-linecap="round">'
    f'<path d="M4 9v6" stroke="{TEXT}"/><path d="M9 5v14" stroke="{TEXT}"/><path d="M14 8v8" stroke="{ACCENT}"/><path d="M19 4v16" stroke="{TEXT}"/></svg>'
)


def topbar(status_key: str, busy: bool = False) -> None:
    left, mid, right = st.columns([6, 2.2, 1.2], vertical_alignment="center")
    left.markdown(f'<div class="brand">{BRAND_ICON}<span>{t("brand")}</span></div>', unsafe_allow_html=True)
    if status_key == "ready" and not predictor_ready():
        with mid:
            _loading_status()
    else:
        mid.markdown(f'<div class="status{" busy" if busy else ""}"><i></i>{t(status_key)}</div>', unsafe_allow_html=True)
    with right:
        st.segmented_control("Nyelv / Language", ["HU", "EN"], key="lang", label_visibility="collapsed")
    st.markdown('<hr class="rule">', unsafe_allow_html=True)


@st.fragment(run_every=2)
def _loading_status() -> None:
    """„Modell betöltése”, amíg a háttérbetöltés fut; utána egyszer újrarajzolja az oldalt („készen áll”)."""
    if predictor_ready():
        st.rerun()
    st.markdown(f'<div class="status busy"><i></i>{t("loading")}</div>', unsafe_allow_html=True)


def _sync_active_source(upload, recording) -> tuple[bytes, str] | None:
    """Kiválasztja az aktív bemeneti forrást (feltöltés, link vagy mikrofon), és kitölti az időtartamot."""
    upload_sig = (upload.name, upload.size) if upload is not None else None
    if upload_sig != st.session_state.get("last_upload_sig"):
        st.session_state["last_upload_sig"] = upload_sig
        if upload is not None:
            st.session_state["active_input_kind"] = "upload"
            _, dur = preview(upload.getvalue(), Path(upload.name).suffix or ".mp3")
            st.session_state["_pending_range"] = ("0:00", mmss(dur))
            st.rerun()

    rec_sig = len(recording.getvalue()) if recording is not None else None
    if rec_sig != st.session_state.get("last_rec_sig"):
        st.session_state["last_rec_sig"] = rec_sig
        if recording is not None:
            st.session_state["active_input_kind"] = "mic"
            _, dur = preview(recording.getvalue(), ".wav")
            st.session_state["_pending_range"] = ("0:00", mmss(dur))
            st.rerun()

    kind = st.session_state.get("active_input_kind")
    link_audio: DownloadedAudio | None = st.session_state.get("link_audio")

    if kind == "link" and link_audio is not None:
        return link_audio.data, link_audio.name
    if kind == "upload" and upload is not None:
        return upload.getvalue(), upload.name
    if kind == "mic" and recording is not None:
        return recording.getvalue(), getattr(recording, "name", "felvetel.wav")

    if upload is not None:
        return upload.getvalue(), upload.name
    if link_audio is not None:
        return link_audio.data, link_audio.name
    if recording is not None:
        return recording.getvalue(), getattr(recording, "name", "felvetel.wav")
    return None


# --- 1. Feltöltés -------------------------------------------------------------------
def upload_screen() -> None:
    if "_pending_range" in st.session_state:
        s_val, e_val = st.session_state.pop("_pending_range")
        st.session_state["range_start_input"] = s_val
        st.session_state["range_end_input"] = e_val
    st.session_state.setdefault("range_start_input", "0:00")
    st.session_state.setdefault("range_end_input", "")

    topbar("ready")
    hero, side = st.columns([7, 4], gap="large")
    hero.markdown(
        f'<div class="eyebrow">{t("eyebrow")}</div><h1 class="headline">{t("headline")}</h1><p class="lede">{t("lede")}</p>',
        unsafe_allow_html=True,
    )
    signal_slot = side.empty()
    st.markdown('<div class="steps">' + "".join(f"<div><b>0{i}</b>{s}</div>" for i, s in enumerate(t("steps"), 1)) + "</div>", unsafe_allow_html=True)

    st.markdown(f'<div class="section">{t("sec_song")}</div>', unsafe_allow_html=True)
    upload = st.file_uploader("song", type=["mp3", "wav", "ogg", "flac", "m4a"], label_visibility="collapsed", key="song_upload")

    # YouTube-link csak az Android appban: ott a telefon tölti le a hangot (a felhős szervert
    # a YouTube bot-gyanúsnak veszi), és az app beteszi a feltöltőbe. Böngészőben nincs link.
    in_app = in_android_app()
    with st.container(key="link_panel" if in_app else "range_panel"):
        if in_app:
            st.markdown(
                f'<div class="link-head"><span class="link-title">▶ {html.escape(t("link_title"))}</span>'
                f'<span class="link-platforms">{html.escape(t("link_platforms"))}</span></div>',
                unsafe_allow_html=True,
            )
            url_col, btn_col, start_col, end_col = st.columns([4.6, 1.3, 1.35, 1.35], vertical_alignment="bottom")
            link_url = url_col.text_input("URL", key="link_url_input", placeholder=t("link_ph"), label_visibility="collapsed")
            load_clicked = btn_col.button(t("link_btn"), key="load_link_btn", use_container_width=True)
        else:
            start_col, end_col, _ = st.columns([1.35, 1.35, 4], vertical_alignment="bottom")
            link_url, load_clicked = "", False
        start_text = start_col.text_input(t("range_start"), key="range_start_input", placeholder="0:00")
        end_text = end_col.text_input(t("range_end"), key="range_end_input", placeholder=t("range_end_ph"))

        if load_clicked:
            problem = youtube_video_error(link_url)
            if problem:
                st.session_state["link_error"] = problem
            else:
                st.session_state.pop("link_error", None)
                st.session_state["phone_fetch"] = link_url.strip()

        if st.session_state.get("link_error"):
            st.error(st.session_state["link_error"], icon=":material/error:")
        phone_url = st.session_state.pop("phone_fetch", None)
        if phone_url and in_app:
            st.info(t("link_loading"), icon=":material/downloading:")
            # A kérés a telefon felé: az AndroidBridge minden keretben elérhető (az app adja)
            components.html(
                "<script>(function(){var b=window.AndroidBridge||(window.parent&&window.parent.AndroidBridge);"
                f"if(b){{b.fetchYoutube({json.dumps(phone_url)});}}}})();</script>",
                height=0,
            )

    with st.expander(t("mic"), icon=":material/mic:"):
        recording = st.audio_input("rec", label_visibility="collapsed")

    with st.expander(t("settings"), icon=":material/tune:"):
        model = st.selectbox(t("model"), MODELS, format_func=lambda m: t("models")[m], help=t("model_help"))
        lyrics_text = st.text_area(t("lyrics_in"), height=96, placeholder=t("lyrics_ph"))
        midi_upload = st.file_uploader(t("midi_in"), type=["mid", "midi"])
        st.caption(t("range_help"))

    active_source = _sync_active_source(upload, recording)
    start_at, end_at = parse_time(start_text), parse_time(end_text)
    range_ok = start_at is not None and (end_text.strip() == "" or end_at is not None)

    seconds = 0.0
    if active_source is not None:
        data, source_name = active_source
        suffix = Path(source_name).suffix or ".wav"
        env, seconds = preview(data, suffix)
        top = f'<span>{t("signal")}</span><span class="on">{t("signal_on")}</span>'
        wave = wave_svg(env, height=56)
        stats = [(t("length"), mmss(seconds)), (t("format"), suffix.strip(".").upper()), (t("size"), f"{len(data) / 1e6:.1f} MB")]
    else:
        data, source_name = b"", ""
        top = f'<span>{t("signal")}</span><span>{t("no_signal")}</span>'
        wave = '<svg width="100%" height="56"><line x1="0" y1="28" x2="100%" y2="28" stroke="#3a3a40" stroke-dasharray="3 5"/></svg>'
        stats = [(t("style"), "—"), (t("mood"), "—"), (t("tempo"), "—")]
    stat_html = "".join(f'<div><div class="k">{k}</div><div class="v">{html.escape(v)}</div></div>' for k, v in stats)
    signal_slot.markdown(f'<div class="signal"><div class="top">{top}</div><div class="wave">{wave}</div><div class="stats">{stat_html}</div></div>', unsafe_allow_html=True)

    st.markdown(f'<div class="section">{t("sec_mode")}</div>', unsafe_allow_html=True)
    # A választás az elemzés után is megmarad: a widgetek állapotát a Streamlit törli, amíg
    # nem látszanak (eredményoldal), ezért külön kulcsban őrizzük és onnan állítjuk vissza.
    if "depth" not in st.session_state:
        st.session_state["depth"] = st.session_state.get("depth_choice", "quick")
    depth = st.segmented_control(
        t("depth_quick"), ["quick", "full"], key="depth", label_visibility="collapsed",
        format_func=lambda d: t("depth_quick") if d == "quick" else t("depth_full"),
    ) or "quick"
    st.session_state["depth_choice"] = depth
    full = depth == "full"
    st.markdown(f'<div class="mode-hint">{t("depth_help_full" if full else "depth_help_quick")}</div>', unsafe_allow_html=True)
    if "precise" not in st.session_state:
        st.session_state["precise"] = st.session_state.get("precise_choice", False)
    precise = st.toggle(t("precise"), key="precise", help=t("precise_help"))
    st.session_state["precise_choice"] = precise
    # Gyors elemzés, ha nincs megadva saját rész: a dal közepe (az intróban gyakran nincs ének)
    if not full and seconds > 0 and start_at == 0 and (end_at is None or end_at >= seconds - 0.5):
        start_at, end_at = max(0.0, (seconds - SEGMENT_SECONDS) / 2), None
    analyze_col, suno_col = st.columns(2)
    unreadable = active_source is not None and seconds <= 0
    # Indítás előtt kiszűrhető hibák (piros üzenet): túl rövid hang, rossz időtartomány
    problem = None
    if active_source is not None and not unreadable and range_ok:
        if seconds < MIN_AUDIO_SECONDS:
            problem = t("too_short").format(sec=seconds, min=MIN_AUDIO_SECONDS)
        elif start_at > seconds - MIN_AUDIO_SECONDS:
            problem = t("start_after_end").format(start=mmss(start_at), len=mmss(seconds))
        elif end_at is not None and end_text.strip() and end_at <= start_at:
            problem = t("end_before_start")
    blocked = active_source is None or not range_ok or unreadable or problem is not None
    run_analyze = analyze_col.button(t("analyze"), key="mode_analyze", disabled=blocked, use_container_width=True)
    run_suno = suno_col.button(t("suno_mode"), key="mode_suno", disabled=blocked, use_container_width=True)

    if active_source is None:
        hint = t("need_input")
    elif unreadable:
        hint = t("bad_audio")
    elif not range_ok:
        hint = t("range_bad")
    elif problem:
        hint = ""
    else:
        f_start, f_len = analysis_window(start_at, end_at, full=full)
        f_end = min(f_start + f_len, seconds)
        capped = full and (end_at or seconds) - f_start > MAX_SECONDS
        hint = t("click_to_start") + " " + t("window_hint").format(full=f"{mmss(f_start)}–{mmss(f_end)}") + (
            " " + t("window_capped") if capped else ""
        )
    run_error = st.session_state.pop("run_error", None)
    if run_error or problem or unreadable or (active_source is not None and not range_ok):
        st.error(run_error or problem or hint, icon=":material/error:")
    elif hint:
        st.markdown(f'<div class="mode-hint">{hint}</div>', unsafe_allow_html=True)

    if (run_analyze or run_suno) and not blocked:
        st.session_state["job"] = {
            "data": data, "name": source_name,
            "full": full, "precise": precise, "model": model, "lyrics": lyrics_text,
            "midi": midi_upload.getvalue() if midi_upload else None,
            "start": start_at, "end": end_at,
            "include_suno": bool(run_suno),
            "target_screen": "suno" if run_suno else "result",
        }
        st.session_state["screen"] = "running"
        st.rerun()

    apk_card()


def in_android_app() -> bool:
    """Az Android app a WebView böngészőazonosítójához hozzáfűzi: „MusicEmotionAI-Android”."""
    try:
        return "MusicEmotionAI-Android" in (st.context.headers.get("User-Agent") or "")
    except Exception:
        return False


def apk_card() -> None:
    """APK letöltése a weboldalról; az appon belül nem jelenik meg."""
    if not APK_PATH.exists() or in_android_app():
        return
    with st.container(key="apk_card"):
        text_col, btn_col = st.columns([3, 1.2], vertical_alignment="center")
        text_col.markdown(
            f'<div class="apk-title">📱 {t("apk_title")}</div><div class="apk-desc">{t("apk_desc")}</div>',
            unsafe_allow_html=True,
        )
        btn_col.download_button(
            t("apk_btn"), APK_PATH.read_bytes(), file_name="MusicEmotionAI.apk",
            mime="application/vnd.android.package-archive", use_container_width=True, icon=":material/android:",
        )


# --- 2. Elemzés folyamatban ---------------------------------------------------------
def progress_html(stage: str, done: float, statuses: dict, env: np.ndarray, seconds: float) -> str:
    rows = []
    for i, s in enumerate(STAGES, 1):
        state = statuses.get(s, "waiting")
        rows.append(
            f'<div class="row {state}"><span class="n">0{i}</span><span class="t">{t("stage_names")[s]}</span>'
            f'<span class="s"><i></i>{t("status")[state]}</span></div>'
        )
    return (
        f'<div class="progress-head"><div class="pct">{int(done * 100)}<sup>%</sup></div>'
        f'<div><div class="now">{t("now")}</div><div class="msg">{t("stage_msgs")[stage]}</div></div></div>'
        f'<div class="progress-wave">{wave_svg(env, progress=done, height=96, playhead=True)}</div>'
        f'<div class="progress-axis"><span>0:00</span><span>{t("stage_axis")[stage]}</span><span>{mmss(seconds)}</span></div>'
        f'<div class="section">{t("process")}</div><div class="stage-list">{"".join(rows)}</div>'
    )


def scroll_to_top() -> None:
    """Új képernyőnél az oldal tetejére ugrik."""
    components.html("<script>window.parent.document.querySelector('[data-testid=stMain]')?.scrollTo(0,0);"
                    "window.parent.scrollTo(0,0);</script>", height=0)


def running_screen() -> None:
    job = st.session_state["job"]
    st.markdown('<style>[data-stale="true"]{display:none !important}</style>', unsafe_allow_html=True)
    scroll_to_top()
    topbar("running", busy=True)
    info, action = st.columns([6, 1.4], vertical_alignment="center")
    mode = t("mode_suno") if job["target_screen"] == "suno" else t("mode_analyze" if job.get("full", True) else "mode_quick")
    if job.get("precise"):
        mode += " · " + t("precise_chip")
    chip_cls = "chip lime" if job["target_screen"] == "suno" else "chip"
    info.markdown(
        f'<div class="job"><span class="file">♫ {html.escape(job["name"])}</span><span class="{chip_cls}">{mode}</span></div>',
        unsafe_allow_html=True,
    )
    if action.button(t("cancel"), key="cancel", use_container_width=True):
        st.session_state["screen"] = "upload"
        st.rerun()

    suffix = Path(job["name"]).suffix or ".wav"
    env, seconds = preview(job["data"], suffix)
    slot = st.empty()
    has_user_lyrics = bool((job.get("lyrics") or "").strip())
    statuses = {s: ("skipped" if (s == "transcribe" and has_user_lyrics) else "waiting") for s in STAGES}
    slot.markdown(progress_html("load", 0.0, statuses, env, seconds), unsafe_allow_html=True)

    def on_progress(stage: str, done: float, status: dict) -> None:
        slot.markdown(progress_html(stage, done, status, env, seconds), unsafe_allow_html=True)

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(job["data"])
    path, midi_path = Path(handle.name), None
    if job["midi"]:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mid") as handle:
            handle.write(job["midi"])
        midi_path = Path(handle.name)
    try:
        result = load_predictor().predict(
            path, full=job.get("full", True), transcribe_lyrics=True, model=job["model"],
            lyrics_text=job["lyrics"], midi_path=midi_path,
            progress=on_progress, start_at=job["start"], end_at=job["end"] or None,
            include_suno=bool(job.get("include_suno", False)), use_mert=bool(job.get("precise", False)),
        )
    except Exception as exc:  # vissza a feltöltéshez, érthető piros üzenettel (nyers hiba helyett)
        traceback.print_exc(file=sys.stderr)  # a szerver naplójába
        st.session_state["run_error"] = str(exc) if isinstance(exc, ValueError) else t("run_failed")
        st.session_state["job"] = None
        st.session_state["screen"] = "upload"
        st.rerun()
    finally:
        path.unlink(missing_ok=True)
        if midi_path:
            midi_path.unlink(missing_ok=True)

    st.session_state["result"] = result
    st.session_state["meta"] = {"name": job["name"], "full": job.get("full", True), "model": job["model"],
                                "precise": bool(job.get("precise", False))}
    st.session_state.pop("feedback_saved", None)
    st.session_state.pop("suno_spec", None)
    st.session_state["suno_chat"] = []
    st.session_state["suno_rev"] = st.session_state.get("suno_rev", 0) + 1
    if job["target_screen"] == "suno":
        st.session_state["suno_spec"] = copy.deepcopy(result.ensure_suno_profile())
    st.session_state["job"] = None
    st.session_state["screen"] = job["target_screen"]
    st.session_state["scroll_top"] = True
    st.rerun()


# --- 3. Eredmény (tiszta nézet) ------------------------------------------------------
def tempo_word(bpm: float) -> str:
    slow, mid, fast = t("tempo_words")
    return slow if bpm < 92 else mid if bpm < 122 else fast


def energy_word(value: float) -> str:
    low, mid, high = t("energy_words")
    return low if value < 40 else mid if value < 65 else high


def summary_text(r) -> str:
    instruments = [INSTRUMENTS[i][1 if lang() == "en" else 0].lower() for i in r.instruments[:2]]
    instr = t("summary_instr").format(items=" & ".join(instruments)) if instruments else ""
    text = t("summary_audio").format(
        tempo_word=tempo_word(r.tempo), bpm=round(r.tempo), key=r.key_label(lang()),
        energy_word=energy_word(r.energy), instr=instr,
    )
    if r.themes:
        text += t("summary_lyrics").format(themes=", ".join(THEMES[i][1][1 if lang() == "en" else 0].lower() for i in r.themes))
    if r.close:
        text += t("summary_close").format(second=cluster_name(r.top[1][0], lang(), short=True).lower())
    return text


def mood_map_svg(r) -> str:
    valence, energy = r.mood_xy
    size, pad = 300, 26
    cx = pad + (valence + 1) / 2 * (size - 2 * pad)
    cy = pad + (1 - (energy + 1) / 2) * (size - 2 * pad)
    top, bottom, left, right = t("map_axes")
    q_tl, q_tr, q_bl, q_br = t("map_quads")
    name = html.escape(cluster_name(r.top[0][0], lang(), short=True))
    label_x = cx + 14 if cx < size - 110 else cx - 14
    anchor = "start" if cx < size - 110 else "end"
    mono = "font-family:JetBrains Mono,Consolas,monospace;font-size:9px;letter-spacing:1.5px;fill:#8d8c86"
    quad = "font-family:Space Grotesk,Segoe UI,sans-serif;font-size:12px;fill:#6f6e69"
    return f"""
    <svg viewBox="0 0 {size} {size}" width="100%" style="display:block">
      <line x1="{size / 2}" y1="{pad}" x2="{size / 2}" y2="{size - pad}" stroke="#2a2a2f"/>
      <line x1="{pad}" y1="{size / 2}" x2="{size - pad}" y2="{size / 2}" stroke="#2a2a2f"/>
      <text x="{size / 2}" y="16" text-anchor="middle" style="{mono}">{top.upper()}</text>
      <text x="{size / 2}" y="{size - 8}" text-anchor="middle" style="{mono}">{bottom.upper()}</text>
      <text x="8" y="{size / 2 - 6}" style="{mono}">{left.upper()}</text>
      <text x="{size - 8}" y="{size / 2 - 6}" text-anchor="end" style="{mono}">{right.upper()}</text>
      <text x="{pad + 6}" y="{pad + 18}" style="{quad}">{q_tl}</text>
      <text x="{size - pad - 6}" y="{pad + 18}" text-anchor="end" style="{quad}">{q_tr}</text>
      <text x="{pad + 6}" y="{size - pad - 8}" style="{quad}">{q_bl}</text>
      <text x="{size - pad - 6}" y="{size - pad - 8}" text-anchor="end" style="{quad}">{q_br}</text>
      <circle cx="{cx:.1f}" cy="{cy:.1f}" r="34" fill="none" stroke="{ACCENT}" stroke-opacity=".35"/>
      <circle cx="{cx:.1f}" cy="{cy:.1f}" r="18" fill="none" stroke="{ACCENT}" stroke-opacity=".7"/>
      <circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{ACCENT}"/>
      <text x="{label_x:.1f}" y="{cy + 4:.1f}" text-anchor="{anchor}" style="font-family:Space Grotesk,Segoe UI,sans-serif;font-size:13px;font-weight:600;fill:#efeee8">{name}</text>
    </svg>"""


@st.cache_data(show_spinner=False)
def map_coordinates() -> dict:
    """Az adatbázis dalainak 3D koordinátái mindkét nézethez (−1…1), és a vetítés."""
    from sklearn.decomposition import PCA

    from mer import measures
    from mer.labels import VALENCE

    predictor = load_predictor()
    reference = predictor.reference
    probs = reference[[f"p{c}" for c in range(1, 6)]].to_numpy()
    pca = PCA(n_components=3, random_state=config.SEED).fit(probs)
    model_xyz = pca.transform(probs)
    model_scale = float(np.abs(model_xyz).max())
    ref_measures = predictor.measure_reference
    scores = pd.DataFrame(
        [measures.scores(ref_measures.loc[i].to_dict(), ref_measures) for i in reference.index], index=reference.index
    )
    valence = probs @ np.array([VALENCE[c] for c in range(1, 6)])
    v_mid, v_half = (valence.max() + valence.min()) / 2, (valence.max() - valence.min()) / 2
    features_xyz = np.column_stack(
        [(valence - v_mid) / v_half, (scores["energy"] - 50) / 50, (scores["danceability"] - 50) / 50]
    )
    return {
        "model": model_xyz / model_scale, "features": features_xyz, "pca": pca, "model_scale": model_scale,
        "v_mid": v_mid, "v_half": v_half, "cluster": reference["cluster"].to_numpy(),
        "title": reference["title"].astype(str).to_numpy(), "artist": reference["artist"].astype(str).to_numpy(),
    }


def map3d_html(r, view: str) -> str:
    """Önálló HTML-oldal a forgatható 3D térképpel (a rajzolás az app/map3d.js-ben)."""
    from mer.labels import VALENCE

    coords = map_coordinates()
    xyz = coords[view]
    if view == "model":
        song = coords["pca"].transform(r.probabilities.to_numpy().reshape(1, -1))[0] / coords["model_scale"]
        axes = t("map_axes_model")
    else:
        valence = float(sum(r.probabilities[c] * VALENCE[c] for c in range(1, 6)))
        song = [(valence - coords["v_mid"]) / coords["v_half"], (r.energy - 50) / 50, (r.danceability - 50) / 50]
        axes = t("map_axes_features")
    points = [
        [round(float(x), 4), round(float(y), 4), round(float(z), 4), int(k), title, artist]
        for (x, y, z), k, title, artist in zip(xyz, coords["cluster"], coords["title"], coords["artist"])
    ]
    data = {
        "points": points, "song": [round(float(v), 4) for v in np.clip(song, -1.25, 1.25)],
        "colors": MOOD_COLORS, "names": {k: cluster_name(k, lang(), short=True) for k in range(1, 6)},
        "axes": axes, "labels": {"song": t("you")},
    }
    legend = "".join(
        f'<button data-k="{k}"><i style="background:{MOOD_COLORS[k]}"></i>{html.escape(cluster_name(k, lang(), short=True))}</button>'
        for k in range(1, 6)
    ) + f'<span class="you"><i></i>{html.escape(t("you"))}</span>'
    controls = t("map_controls")
    style = (APP_DIR / "map3d.css").read_text(encoding="utf-8")
    script = (APP_DIR / "map3d.js").read_text(encoding="utf-8")
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        f"<style>{style}</style></head><body>"
        '<div class="wrap"><canvas id="c"></canvas><div id="tip"></div>'
        f'<div class="tools"><button id="spin" class="on">{controls["spin"]}</button><button id="zin">+</button>'
        f'<button id="zout">−</button><button id="reset">{controls["reset"]}</button></div></div>'
        f'<div class="legend">{legend}</div>'
        f"<script>window.MAP = {json.dumps(data, ensure_ascii=False)};</script>"
        f"<script>{script}</script></body></html>"
    )


def styled(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(strokeWidth=0)
        .configure(background="transparent", font="Space Grotesk, Segoe UI, sans-serif")
        .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domain=False, tickColor=GRID, labelFontSize=11, titleFontSize=11, titleFontWeight=400)
        .configure_legend(labelColor=TEXT, labelFontSize=12, symbolType="square")
    )


def short_scale() -> alt.Scale:
    names = [cluster_name(c, lang(), short=True) for c in range(1, 6)]
    return alt.Scale(domain=names, range=[MOOD_COLORS[c] for c in range(1, 6)])


def report_text(r, meta) -> str:
    lines = [
        f"{t('report_title')} – {meta['name']}",
        f"{t('song_mood')}: {r.label(lang())}",
        *[f"  {cluster_name(c, lang())}: {p:.0%}" for c, p in r.probabilities.sort_values(ascending=False).items()],
        f"{t('tempo')}: {r.tempo:.0f} BPM · {t('key')}: {r.key_label(lang())} · {t('energy')}: {r.energy:.0f}/100 · {t('dance')}: {r.danceability:.0f}/100",
        f"{t('style')}: " + ", ".join(f"{GENRES[g][1 if lang() == 'en' else 0]} {s:.0%}" for g, s in r.genres),
        f"{t('sound')}: " + ", ".join(INSTRUMENTS[i][1 if lang() == "en" else 0] for i in r.instruments),
        "",
        summary_text(r),
    ]
    return "\n".join(lines)


def result_screen() -> None:
    r, meta = st.session_state["result"], st.session_state["meta"]
    if st.session_state.pop("scroll_top", False):
        scroll_to_top()
    left, mid, suno_col, new_col, save_col = st.columns([3.5, 1.2, 1.7, 1.7, 1.8], vertical_alignment="center")
    left.markdown(f'<div class="brand">{BRAND_ICON}<span>{t("brand")}</span></div>', unsafe_allow_html=True)
    with mid:
        st.segmented_control("Nyelv / Language", ["HU", "EN"], key="lang", label_visibility="collapsed")
    if suno_col.button(t("open_suno"), key="open_suno_btn", use_container_width=True):
        if st.session_state.get("suno_spec") is None:
            st.session_state["suno_spec"] = copy.deepcopy(r.ensure_suno_profile())
            st.session_state["suno_rev"] = st.session_state.get("suno_rev", 0) + 1
        st.session_state["screen"] = "suno"
        st.session_state["scroll_top"] = True
        st.rerun()
    if new_col.button(t("new"), use_container_width=True):
        st.session_state["screen"] = "upload"
        st.rerun()
    save_col.download_button(
        t("save"), report_text(r, meta), file_name=f"{Path(meta['name']).stem}_hangulat.txt",
        mime="text/plain", use_container_width=True, icon=":material/download:",
    )
    st.markdown('<hr class="rule">', unsafe_allow_html=True)

    st.markdown(
        f'<div class="result-file"><b>{html.escape(meta["name"])}</b>·<span>{t("mode_analyze" if meta.get("full", True) else "mode_quick")}</span>'
        f'<span class="chip">{html.escape(t("models")[meta["model"]])}</span>'
        + (f'<span class="chip">{t("precise_chip")}</span>' if meta.get("precise") else "") +
        f'<span>{mmss(r.start_at)}–{mmss(r.start_at + r.analysed_seconds)}</span><span>{r.timing["total"]:.1f} s</span></div>',
        unsafe_allow_html=True,
    )

    (first, _), (second, _) = r.top
    accent_word = cluster_name(second, lang(), short=True) if r.close else (r.adjectives(lang())[0] if r.subcategories else "")
    title = f'{html.escape(cluster_name(first, lang(), short=True))},<br><em>{html.escape(accent_word.lower())}.</em>'
    if r.genres:
        shades = [ACCENT, GREY1, GREY2]
        bar = "".join(f'<i style="flex:{s:.3f};background:{shades[i]}"></i>' for i, (_, s) in enumerate(r.genres))
        legend = "".join(
            f'<span><i style="background:{shades[i]}"></i>{GENRES[g][1 if lang() == "en" else 0]} <em>{s:.0%}</em></span>'
            for i, (g, s) in enumerate(r.genres)
        )
        style_html = f'<div class="style-bar">{bar}</div><div class="style-legend">{legend}</div>'
    else:
        style_html = f'<div class="note">{t("style_unclear")}</div>'

    main, side = st.columns([7, 4], gap="large")
    main.markdown(
        f'<div class="kicker">{t("song_mood")}</div><h1 class="verdict">{title}</h1>'
        f'<p class="summary">{html.escape(summary_text(r))}</p><div class="kicker">{t("style")}</div>{style_html}',
        unsafe_allow_html=True,
    )
    side.markdown(f'<div class="kicker">{t("mood_map")}</div><div class="mapbox">{mood_map_svg(r)}</div>', unsafe_allow_html=True)

    tiles = [
        (t("tempo"), f'{r.tempo:.0f}<small>BPM</small>', tempo_word(r.tempo), None),
        (t("key"), html.escape(r.key_label(lang())), t("major_word") if r.key[1] else t("minor_word"), None),
        (t("energy"), f'{r.energy:.0f}<small>/100</small>', "", r.energy),
        (t("dance"), f'{r.danceability:.0f}<small>/100</small>', "", r.danceability),
    ]
    st.markdown(
        '<div class="tiles">' + "".join(
            f'<div class="tile"><div class="kicker" style="margin:0">{k}</div><div class="v">{v}</div>'
            + (f'<div class="d">{d}</div>' if d else "")
            + (f'<div class="meter"><i style="width:{m:.0f}%"></i></div>' if m is not None else "")
            + "</div>"
            for k, v, d, m in tiles
        ) + "</div>",
        unsafe_allow_html=True,
    )

    profile_col, words_col = st.columns(2, gap="large")
    ordered = r.probabilities.sort_values(ascending=False)
    profile = "".join(
        f'<div class="row{" lead" if i == 0 else ""}"><div class="head"><span>{cluster_name(c, lang(), short=True)}</span>'
        f'<span>{p:.0%}</span></div><div class="bar"><i style="width:{p * 100:.0f}%"></i></div></div>'
        for i, (c, p) in enumerate(ordered.items())
    )
    profile_col.markdown(f'<div class="section">{t("profile")}</div><div class="profile">{profile}</div>', unsafe_allow_html=True)

    instruments = "".join(f'<span class="pill">{INSTRUMENTS[i][1 if lang() == "en" else 0]}</span>' for i in r.instruments) \
        or f'<span class="pill empty">{t("no_instruments")}</span>'
    if r.themes:
        themes = "".join(f'<span class="pill lime">{THEMES[i][1][1 if lang() == "en" else 0]}</span>' for i in r.themes)
    else:
        themes = f'<span class="pill empty">{t("no_lyrics")}</span>'
    quote = ""
    if r.key_line:
        quote = (
            f'<div class="quote"><div class="kicker" style="margin:0">{t("key_line")}</div><div class="q">„{html.escape(r.key_line)}”</div>'
            f'<div class="m">{t("tone")}: {", ".join(html.escape(a) for a in r.adjectives(lang())[:2])}</div></div>'
        )
    words_col.markdown(
        f'<div class="section">{t("sound")}</div><div class="pills">{instruments}</div>'
        f'<div class="section">{t("lyrics")}</div><div class="pills">{themes}</div>{quote}',
        unsafe_allow_html=True,
    )

    st.markdown(f'<div class="section" style="margin-top:44px">{t("details")}</div>', unsafe_allow_html=True)
    names = t("tabs")
    show = [n for i, n in enumerate(names) if i != 1 or (r.timeline is not None and len(r.timeline) > 1)]
    tabs = dict(zip(show, st.tabs(show)))

    with tabs[names[0]]:
        st.markdown(f'<p class="note">{t("sources_note")}</p>', unsafe_allow_html=True)
        blocks = []
        for source, probs in r.by_source.items():
            winner = int(probs.idxmax())
            rows = "".join(
                f'<div class="row{" lead" if c == winner else ""}"><div class="head"><span>{cluster_name(c, lang(), short=True)}</span>'
                f'<span>{p:.0%}</span></div><div class="bar"><i style="width:{p * 100:.0f}%"></i></div></div>'
                for c, p in probs.sort_values(ascending=False).items()
            )
            blocks.append(
                f'<div class="src-block"><div class="h"><span>{t("source_names")[source]}</span>'
                f'<span>{t("most_likely")}: {cluster_name(winner, lang(), short=True)}</span></div><div class="profile">{rows}</div></div>'
            )
        cols = st.columns(len(blocks), gap="large")
        for col, block in zip(cols, blocks):
            col.markdown(block, unsafe_allow_html=True)
        if r.transcript is not None and r.transcript.text:
            with st.expander(t("transcript")):
                if r.transcript.translated:
                    st.caption(t("translated").format(lang=r.transcript.language))
                st.write(r.transcript.text)

    if names[1] in tabs:
        with tabs[names[1]]:
            st.markdown(f'<p class="note">{t("timeline_note")}</p>', unsafe_allow_html=True)
            frame = r.timeline.melt("start", var_name="cluster", value_name="p")
            frame["mood"] = frame["cluster"].map(lambda c: cluster_name(int(c), lang(), short=True))
            chart = alt.Chart(frame).mark_area(interpolate="monotone").encode(
                x=alt.X("start:Q", title=t("segment")),
                y=alt.Y("p:Q", stack="normalize", axis=alt.Axis(format="%", title=None)),
                color=alt.Color("mood:N", scale=short_scale(), legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["mood:N", alt.Tooltip("p:Q", format=".0%")],
            ).properties(height=240)
            st.altair_chart(styled(chart), use_container_width=True)

    with tabs[names[2]]:
        st.markdown(f'<p class="note">{t("intensity_note")}</p>', unsafe_allow_html=True)
        base = alt.Chart(r.intensity).encode(x=alt.X("time:Q", title=t("time")))
        clipped = alt.Scale(domain=[-20, 10], clamp=True)
        area = base.mark_area(
            line={"color": ACCENT, "strokeWidth": 1.6}, interpolate="monotone",
            color=alt.Gradient(gradient="linear", stops=[alt.GradientStop(color="#d4ff3a00", offset=0), alt.GradientStop(color="#d4ff3a40", offset=1)], x1=1, x2=1, y1=1, y2=0),
        ).encode(y=alt.Y("loudness_db:Q", title=t("loudness"), scale=clipped), tooltip=[alt.Tooltip("time:Q"), alt.Tooltip("loudness_db:Q", format=".1f")])
        bursts = base.transform_filter("datum.burst").mark_circle(color=TEXT, size=36).encode(y=alt.Y("loudness_db:Q", scale=clipped))
        st.altair_chart(styled((area + bursts).properties(height=210)), use_container_width=True)
        st.markdown(f'<p class="note">{t("brightness_note")}</p>', unsafe_allow_html=True)
        bright = alt.Chart(r.intensity).mark_line(color=GREY1, strokeWidth=1.4, interpolate="monotone").encode(
            x=alt.X("time:Q", title=t("time")), y=alt.Y("brightness_hz:Q", title=t("brightness")),
        ).properties(height=150)
        st.altair_chart(styled(bright), use_container_width=True)

    with tabs[names[3]]:
        st.markdown(f'<p class="note">{t("dbmap_note")}</p>', unsafe_allow_html=True)
        view = st.segmented_control("map_view", ["model", "features"], default="model", key="map_view",
                                    format_func=lambda v: t("map_views")[v], label_visibility="collapsed") or "model"
        st.markdown(f'<p class="note">{t("map_view_notes")[view]}</p>', unsafe_allow_html=True)
        components.html(map3d_html(r, view), height=580)

    with tabs[names[4]]:
        st.markdown(f'<p class="note">{t("similar_note")}</p>', unsafe_allow_html=True)
        rows = "".join(
            f'<div class="song"><span class="i">0{i}</span><div><div class="t">{html.escape(str(s.title))}</div>'
            f'<div class="a">{html.escape(str(s.artist))}</div></div><span class="c">{cluster_name(int(s.cluster), lang(), short=True)}</span></div>'
            for i, s in enumerate(r.similar.itertuples(), 1)
        )
        st.markdown(f'<div class="songs">{rows}</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="section" style="margin-top:44px">{t("feedback")}</div>', unsafe_allow_html=True)
    agree = st.radio("feedback", [t("yes"), t("no")], horizontal=True, index=None, label_visibility="collapsed")
    correct = None
    if agree == t("no"):
        correct = st.selectbox(t("which"), list(range(1, 6)), format_func=lambda c: cluster_name(c, lang()))
    if st.session_state.get("feedback_saved"):
        st.markdown(f'<p class="note">{t("thanks")}</p>', unsafe_allow_html=True)
    elif agree and st.button(t("send")):
        FEEDBACK_CSV.parent.mkdir(parents=True, exist_ok=True)
        new = not FEEDBACK_CSV.exists()
        with FEEDBACK_CSV.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(["time", "file", "predicted", "agree", "correct"])
            writer.writerow([dt.datetime.now().isoformat(timespec="seconds"), meta["name"], first, agree == t("yes"), correct or ""])
        st.session_state["feedback_saved"] = True
        st.rerun()


# --- 4. Suno v6 / v6.1 Stúdió --------------------------------------------------------
def _suno_export_text(compiled: suno.CompiledSunoPrompt, meta: dict) -> str:
    return (
        f"Suno prompt – {meta['name']}\n"
        f"Beállítások / settings: {compiled.settings_summary}\n\n"
        f"=== STYLES (Custom mód) ===\n{compiled.style_prompt}\n\n"
        f"=== LYRICS (Custom mód) ===\n{compiled.lyrics_prompt}\n\n"
        f"=== EXCLUDE STYLES (More Options) ===\n{compiled.exclude_prompt or '-'}\n\n"
        f"=== SONG DESCRIPTION (Simple mód) ===\n{compiled.simple_prompt}\n"
    )


def _apply_suno_chat(message: str) -> None:
    spec: suno.SunoPromptSpec = st.session_state["suno_spec"]
    backend = suno.LocalRuleChatBackend(load_predictor().encoder)
    updated, reply_text = backend.reply(message, spec)
    st.session_state["suno_spec"] = updated
    st.session_state.setdefault("suno_chat", []).extend([("user", message), ("bot", reply_text)])
    st.session_state["suno_rev"] = st.session_state.get("suno_rev", 0) + 1


def _copy_box(step: int, field: str, where: str, text: str, limit: int | None = None) -> None:
    """Egy Suno-mező: sorszám, a mező neve a Sunóban, hova kerül, és a másolható szöveg."""
    count = f"{len(text)} / {limit}" if limit else f"{len(text)}"
    over = " over" if limit and len(text) > limit else ""
    st.markdown(
        f'<div class="copy-head"><span class="copy-step">{step}</span>'
        f'<span class="copy-field">{html.escape(field)}</span>'
        f'<span class="copy-where">{html.escape(where)}</span>'
        f'<span class="copy-count{over}">{count}</span></div>',
        unsafe_allow_html=True,
    )
    st.code(text or "—", language=None, wrap_lines=True)


def _suno_copy_section(spec: suno.SunoPromptSpec, meta: dict) -> None:
    """A kész prompt: pontosan az, amit a Suno mezőibe be kell másolni, a mezők sorrendjében."""
    compiled = suno.compile_suno_prompt(spec)
    head_l, head_r = st.columns([3, 1.2], vertical_alignment="center")
    head_l.markdown(f'<div class="section" style="margin:6px 0">{t("suno_copy_title")}</div>', unsafe_allow_html=True)
    head_r.download_button(
        t("suno_save"), _suno_export_text(compiled, meta),
        file_name=f"{Path(meta['name']).stem}_suno.txt",
        mime="text/plain", use_container_width=True, icon=":material/download:",
    )
    mode_hint = t("suno_hint_simple") if spec.mode == "simple" else t("suno_hint_custom")
    st.markdown(f'<div class="copy-hint">{mode_hint} {t("suno_hint_copy")}</div>', unsafe_allow_html=True)

    if spec.mode == "simple":
        _copy_box(1, "Song description", t("suno_where_desc"), compiled.simple_prompt, 450)
        return

    max_style = 200 if spec.target_model == "v4" else 1000
    left, right = st.columns(2, gap="large")
    with left:
        _copy_box(1, "Styles", t("suno_where_styles"), compiled.style_prompt, max_style)
        step = 2
        if compiled.exclude_prompt:
            _copy_box(step, "Exclude styles", t("suno_where_exclude"), compiled.exclude_prompt)
            step += 1
        sliders = [("Weirdness", f"{spec.weirdness}%"), ("Style Influence", f"{spec.style_influence}%")]
        if spec.is_instrumental:
            sliders.append(("Instrumental", t("suno_on")))
        rows = "".join(f'<div class="set-row"><span>{k}</span><b>{v}</b></div>' for k, v in sliders)
        st.markdown(
            f'<div class="copy-head"><span class="copy-step">{step}</span>'
            f'<span class="copy-field">{t("suno_settings_field")}</span>'
            f'<span class="copy-where">{t("suno_where_settings")}</span></div>'
            f'<div class="set-box">{rows}</div>',
            unsafe_allow_html=True,
        )
    with right:
        _copy_box(step + 1, "Lyrics", t("suno_where_lyrics"), compiled.lyrics_prompt, 5000)


def _suno_basics(spec: suno.SunoPromptSpec, rev: int) -> None:
    c1, c2 = st.columns(2)
    spec.target_model = c1.selectbox(
        "Suno modell", suno.TARGET_MODELS,
        index=suno.TARGET_MODELS.index(spec.target_model) if spec.target_model in suno.TARGET_MODELS else 0,
        key=f"suno_model_{rev}",
    )
    spec.mode = c2.selectbox(
        "Suno mód", ["advanced", "simple"], index=0 if spec.mode == "advanced" else 1,
        format_func=lambda m: "Custom (több mező)" if m == "advanced" else "Simple (1 mező)",
        key=f"suno_mode_{rev}",
    )

    c3, c4, c5 = st.columns([1.1, 1.4, 1.0], vertical_alignment="bottom")
    spec.tempo_bpm = int(c3.number_input("Tempó (BPM)", min_value=45, max_value=210, value=int(spec.tempo_bpm), key=f"suno_bpm_{rev}"))
    spec.key_label = c4.text_input("Hangnem", value=spec.key_label, key=f"suno_key_{rev}")
    spec.use_key = c5.checkbox("Kerüljön bele", value=spec.use_key, key=f"suno_use_key_{rev}")

    c6, c7 = st.columns(2)
    spec.genre_phrase = c6.text_input("Műfaj / irányzat", value=spec.genre_phrase, key=f"suno_genre_{rev}")
    spec.mood_phrase = c7.text_input("Hangulatleírás", value=spec.mood_phrase, key=f"suno_mood_{rev}")

    c8, c9 = st.columns([1.0, 2.0], vertical_alignment="bottom")
    spec.is_instrumental = c8.checkbox("Hangszeres (nincs ének)", value=spec.is_instrumental, key=f"suno_inst_only_{rev}")
    if spec.is_instrumental:
        spec.vocal_profile = "instrumental"
        c9.text_input("Énekhang", value="instrumental", disabled=True, key=f"suno_voc_dis_{rev}")
    else:
        spec.vocal_profile = c9.text_input("Énekhang karaktere", value=spec.vocal_profile, key=f"suno_voc_{rev}")

    inst_text = st.text_input("Hangszerek (vesszővel)", value=", ".join(spec.instruments), key=f"suno_insts_{rev}")
    spec.instruments = [x.strip() for x in inst_text.split(",") if x.strip()]
    c10, c11 = st.columns(2)
    spec.groove_desc = c10.text_input("Groove / ritmus", value=spec.groove_desc, key=f"suno_groove_{rev}")
    spec.mix_texture = c11.text_input("Mix / térhatás", value=spec.mix_texture, key=f"suno_mix_{rev}")

    excl_text = st.text_input("Kizárt elemek – Exclude styles (vesszővel)", value=", ".join(spec.exclude_tags), key=f"suno_excl_{rev}")
    spec.exclude_tags = [x.strip() for x in excl_text.split(",") if x.strip()]

    sc1, sc2 = st.columns(2)
    spec.weirdness = sc1.slider("Weirdness %", 0, 100, int(spec.weirdness), key=f"suno_weird_{rev}")
    spec.style_influence = sc2.slider("Style Influence %", 10, 100, int(spec.style_influence), key=f"suno_si_{rev}")

    if not spec.is_instrumental:
        spec.include_neutral_lyrics = st.checkbox(
            "Semleges mintaszöveg a szakaszokba (nem az eredeti dalszöveg)",
            value=spec.include_neutral_lyrics, key=f"suno_neutral_lyr_{rev}",
        )


def _suno_sections(spec: suno.SunoPromptSpec, rev: int) -> None:
    density_keys = list(suno.MIX_DENSITIES.keys())
    vocal_keys = list(suno.VOCAL_ROLES.keys())
    section_names = ["Intro", "Verse 1", "Pre-Chorus", "Chorus", "Verse 2", "Bridge", "Drop", "Breakdown", "Guitar Solo", "Final Chorus", "Outro"]
    st.caption("A Lyrics mező [ ] címkéi ezekből készülnek. Itt írhatsz saját szöveget is az egyes részekhez.")

    for idx, sec in enumerate(spec.sections):
        d_label = suno.MIX_DENSITIES.get(sec.mix_density, ("Steady", ""))[0]
        drum_tag = " · dob nélkül" if sec.no_drums else ""
        header = f"{idx + 1:02d} · [{sec.name}] · {mmss(sec.start_sec)}–{mmss(sec.end_sec)} · {d_label}{drum_tag}"
        with st.expander(header, expanded=False):
            s1, s2 = st.columns([1.2, 1.4])
            name_choices = section_names if sec.name in section_names else [sec.name, *section_names]
            sec.name = s1.selectbox("Szakasz", name_choices, index=name_choices.index(sec.name), key=f"sec_name_{idx}_{rev}")
            sec.mix_density = s2.selectbox(
                "Mix sűrűsége", density_keys,
                index=density_keys.index(sec.mix_density) if sec.mix_density in density_keys else 3,
                format_func=lambda k: suno.MIX_DENSITIES[k][0],
                key=f"sec_dens_{idx}_{rev}",
            )
            s3, s4 = st.columns([1.5, 1.0], vertical_alignment="bottom")
            sec.vocal_role = s3.selectbox(
                "Ének / szerep", vocal_keys,
                index=vocal_keys.index(sec.vocal_role) if sec.vocal_role in vocal_keys else 0,
                format_func=lambda k: suno.VOCAL_ROLES[k][0],
                key=f"sec_voc_{idx}_{rev}",
            )
            sec.no_drums = s4.checkbox("Dob nélkül", value=sec.no_drums, key=f"sec_nodrum_{idx}_{rev}")

            sec_inst = st.text_input("Hangszerek ebben a szakaszban", value=", ".join(sec.instruments), key=f"sec_inst_{idx}_{rev}")
            sec.instruments = [x.strip() for x in sec_inst.split(",") if x.strip()]
            sec.melody_cue = st.text_input("Dallam / motívum jellege", value=sec.melody_cue, key=f"sec_mel_{idx}_{rev}")
            sec.lyrics_lines = st.text_area(
                "Saját szöveg ehhez a szakaszhoz (opcionális)",
                value=sec.lyrics_lines, height=68, key=f"sec_lyr_{idx}_{rev}",
            )

            b1, b2, b3 = st.columns(3)
            if b1.button("↑ Feljebb", key=f"sec_up_{idx}_{rev}", disabled=(idx == 0), use_container_width=True):
                spec.sections[idx - 1], spec.sections[idx] = spec.sections[idx], spec.sections[idx - 1]
                st.session_state["suno_rev"] = rev + 1
                st.rerun()
            if b2.button("↓ Lejjebb", key=f"sec_dn_{idx}_{rev}", disabled=(idx == len(spec.sections) - 1), use_container_width=True):
                spec.sections[idx + 1], spec.sections[idx] = spec.sections[idx], spec.sections[idx + 1]
                st.session_state["suno_rev"] = rev + 1
                st.rerun()
            if b3.button("✕ Törlés", key=f"sec_del_{idx}_{rev}", disabled=(len(spec.sections) <= 1), use_container_width=True):
                spec.sections.pop(idx)
                st.session_state["suno_rev"] = rev + 1
                st.rerun()

    if st.button("+ Új szakasz hozzáadása", key=f"add_sec_btn_{rev}", use_container_width=True):
        last_end = spec.sections[-1].end_sec if spec.sections else 0.0
        spec.sections.append(suno.SectionSpec(
            name="Bridge", start_sec=last_end, end_sec=last_end + 16.0,
            mix_density="sparse", instruments=spec.instruments[:2],
            vocal_role="instrumental" if spec.is_instrumental else "lead",
            melody_cue="contrasting atmospheric transition",
        ))
        st.session_state["suno_rev"] = rev + 1
        st.rerun()


def _suno_chat(rev: int) -> None:
    st.caption("Írd le, mit változtatnál – a prompt fent azonnal frissül.")
    q1, q2 = st.columns(2)
    if q1.button("Intro mélyebb dob nélkül", key=f"quick_chip_1_{rev}", use_container_width=True):
        _apply_suno_chat("Az intro legyen mélyebb dob nélkül")
        st.rerun()
    if q2.button("Bridge csak zongora", key=f"quick_chip_2_{rev}", use_container_width=True):
        _apply_suno_chat("A bridge legyen ritkább, csak zongora")
        st.rerun()

    chat_log = st.session_state.get("suno_chat", [])
    if chat_log:
        msgs_html = "".join(
            f'<div class="chat-msg {"user" if role == "user" else "bot"}">'
            f'<div class="who">{"Te" if role == "user" else "Suno Asszisztens"}</div>'
            f'{html.escape(msg)}</div>'
            for role, msg in chat_log[-8:]
        )
        st.markdown(f'<div class="chat-log">{msgs_html}</div>', unsafe_allow_html=True)

    with st.form("suno_chat_form", clear_on_submit=True):
        c_in, c_btn = st.columns([4.5, 1.3], vertical_alignment="bottom")
        chat_msg = c_in.text_input("Chat", placeholder=t("suno_chat_ph"), label_visibility="collapsed")
        submitted = c_btn.form_submit_button(t("suno_chat_send"), use_container_width=True)
        if submitted and chat_msg.strip():
            _apply_suno_chat(chat_msg)
            st.rerun()


def suno_screen() -> None:
    r, meta = st.session_state["result"], st.session_state["meta"]
    if st.session_state.get("suno_spec") is None:
        st.session_state["suno_spec"] = copy.deepcopy(r.ensure_suno_profile())
    spec: suno.SunoPromptSpec = st.session_state["suno_spec"]
    rev = st.session_state.get("suno_rev", 0)

    if st.session_state.pop("scroll_top", False):
        scroll_to_top()

    left, mid, back_col, new_col = st.columns([3.6, 1.2, 2.0, 1.7], vertical_alignment="center")
    left.markdown(f'<div class="brand">{BRAND_ICON}<span>{t("brand")}</span></div>', unsafe_allow_html=True)
    with mid:
        st.segmented_control("Nyelv / Language", ["HU", "EN"], key="lang", label_visibility="collapsed")
    if back_col.button(t("back_result"), key="back_to_result_btn", use_container_width=True):
        st.session_state["screen"] = "result"
        st.session_state["scroll_top"] = True
        st.rerun()
    if new_col.button(t("new"), key="suno_new_btn", use_container_width=True):
        st.session_state["screen"] = "upload"
        st.rerun()
    st.markdown('<hr class="rule">', unsafe_allow_html=True)

    # Dal-összefoglaló (az elemzés gyors áttekintése)
    genre_txt = ", ".join(GENRES[g][1 if lang() == "en" else 0] for g, _ in r.genres) or t("style_unclear")
    inst_pills = "".join(
        f'<span class="pill">{html.escape(i)}</span>' for i in spec.instruments
    ) or f'<span class="pill empty">{t("no_instruments")}</span>'
    st.markdown(
        f'<div class="preview-card">'
        f'<div class="preview-top"><span class="title">♫ {html.escape(meta["name"])}</span>'
        f'<span class="mood">{html.escape(r.label(lang()))}</span></div>'
        f'<div class="wave">{wave_svg(r.waveform, height=34)}</div>'
        f'<div class="preview-meta">'
        f'<span>{t("style")}: <b>{html.escape(genre_txt)}</b></span>'
        f'<span>{t("tempo")}: <b>{r.tempo:.0f} BPM</b></span>'
        f'<span>{t("key")}: <b>{html.escape(r.key_label(lang()))}</b></span>'
        f'<span>{t("energy")}: <b>{r.energy:.0f}/100</b></span>'
        f'<span>{t("dance")}: <b>{r.danceability:.0f}/100</b></span>'
        f'<span>{mmss(r.start_at)}–{mmss(r.start_at + r.analysed_seconds)}</span>'
        f'</div><div class="pills" style="margin:6px 0 0">{inst_pills}</div></div>',
        unsafe_allow_html=True,
    )

    # A másolandó rész van felül; a tartalmát a szerkesztő lefutása után töltjük ki,
    # így mindig a frissen beállított értékeket mutatja.
    copy_slot = st.container(key="suno_copy")

    st.markdown(f'<div class="section" style="margin-top:34px">{t("suno_builder")}</div>', unsafe_allow_html=True)
    tab_basics, tab_sections, tab_chat = st.tabs([t("suno_tab_basics"), t("suno_tab_sections"), t("suno_tab_chat")])
    with tab_basics:
        _suno_basics(spec, rev)
    with tab_sections:
        _suno_sections(spec, rev)
    with tab_chat:
        _suno_chat(rev)

    with copy_slot:
        _suno_copy_section(spec, meta)


# --- Oldal -------------------------------------------------------------------------
css()
warm_up()
screen = st.session_state["screen"]
if screen == "running" and st.session_state.get("job"):
    running_screen()
elif screen == "suno" and st.session_state.get("result") is not None:
    suno_screen()
elif screen == "result" and st.session_state.get("result") is not None:
    result_screen()
else:
    upload_screen()
st.markdown(f'<div class="foot">{t("foot")}</div>', unsafe_allow_html=True)
