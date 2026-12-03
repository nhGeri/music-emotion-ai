"""Whisper-átirat tesztek egy kamu modellel (a valódi modell nem kell hozzá)."""

from types import SimpleNamespace

import numpy as np

from mer.features import transcribe


class FakeWhisper:
    def __init__(self, language, probability, segments):
        self.language, self.probability, self.segments = language, probability, segments
        self.calls = []

    def detect_language(self, y):
        return self.language, self.probability, []

    def transcribe(self, y, **kwargs):
        self.calls.append(kwargs)
        return iter(self.segments), None


def _segment(text, no_speech=0.1):
    return SimpleNamespace(text=text, no_speech_prob=no_speech)


AUDIO = np.zeros(transcribe.SAMPLE_RATE * 2, dtype=np.float32)


def test_english_song_is_transcribed_not_translated():
    model = FakeWhisper("en", 0.9, [_segment("one two three four five six seven eight nine")])
    result = transcribe.transcribe(AUDIO, model)
    assert model.calls[0]["task"] == "transcribe"
    assert not result.translated and result.has_lyrics


def test_other_language_is_translated_to_english():
    model = FakeWhisper("fr", 0.95, [_segment("words " * 10)])
    result = transcribe.transcribe(AUDIO, model)
    assert model.calls[0]["task"] == "translate"
    assert result.translated


def test_uncertain_language_falls_back_to_english():
    model = FakeWhisper("cy", 0.3, [_segment("words " * 10)])
    result = transcribe.transcribe(AUDIO, model)
    assert result.language == "en" and model.calls[0]["task"] == "transcribe"


def test_few_words_or_no_speech_means_instrumental():
    model = FakeWhisper("en", 0.9, [_segment("la la"), _segment("words " * 10, no_speech=0.9)])
    result = transcribe.transcribe(AUDIO, model)
    assert result.words == 2
    assert not result.has_lyrics
