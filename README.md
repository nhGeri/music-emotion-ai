# Multimodális zenei érzelemfelismerő AI

Zeneszámok érzelmi besorolása az 5 MIREX klaszterbe audio, dalszöveg és MIDI alapján.
A részletes terv és az aktuális állapot: [PLAN.md](PLAN.md).

## Telepítés (Windows, Python 3.11)

Előfeltétel: `ffmpeg` a PATH-on (mp3 dekódoláshoz).

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```

GPU nélküli gépen a torch-ot a `https://download.pytorch.org/whl/cpu` indexről kell telepíteni.

Ellenőrzés:

```bash
pytest
```

## Adat

A MIREX-like Mood Dataset-et (Kaggle) a `data/raw/` mappába kell kicsomagolni.
Az adat szerzői jogi okokból nem kerül a repóba.

## Mappastruktúra

| Mappa | Tartalom |
| --- | --- |
| `data/` | nyers, köztes és feldolgozott adatok (gitignore) |
| `notebooks/` | EDA és eredmény-notebookok |
| `src/mer/` | a `mer` Python csomag (feature-ök, modellek, fúzió, inferencia) |
| `scripts/` | parancssori lépések (index, feature-kinyerés, tanítás, export) |
| `models/` | exportált modellek |
| `reports/` | eredménytáblák és ábrák |
| `app/` | Streamlit webalkalmazás |
| `tests/` | tesztek |
