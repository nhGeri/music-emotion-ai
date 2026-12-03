---
title: Music Emotion AI
emoji: 🎵
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
short_description: Zenei hangulatfelismerő és Suno prompt készítő
---

# Zenei hangulatfelismerő

Egyetemi gépi tanulás projekt: egy dal hangulatát becsli a hangzásából és a szövegéből
(AST + dalszöveg + MIDI késői fúzió), és Suno promptot készít belőle. A felület Streamlit,
amelyet az `app.py` indít el.

Adatbázis: MIREX-like Mood Dataset (Panda et al., 2013), CC BY-NC-SA 4.0 – csak nem kereskedelmi célra.
