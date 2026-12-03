"""Link alapú hangbetöltő tesztek (hálózat nélkül, mockolt válaszokkal)."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pytest

from mer import audio_link


def _wav_bytes(seconds: float = 2.0, sr: int = 16_000) -> bytes:
    buf = io.BytesIO()
    samples = (np.sin(2 * np.pi * 220 * np.arange(int(seconds * sr)) / sr) * 16000).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def test_validate_url_detects_platforms_and_rejects_bad_inputs():
    assert audio_link.validate_url("https://www.instagram.com/reel/ABC123/")[1] == "instagram"
    assert audio_link.validate_url("instagram.com/reels/XYZ/")[1] == "instagram"
    assert audio_link.validate_url("https://youtu.be/dQw4w9WgXcQ")[1] == "youtube"
    assert audio_link.validate_url("https://soundcloud.com/artist/track")[1] == "soundcloud"
    assert audio_link.validate_url("https://example.com/song.mp3")[1] == "direct"

    with pytest.raises(audio_link.AudioLinkError) as empty_err:
        audio_link.validate_url("   ")
    assert empty_err.value.code == "empty"

    with pytest.raises(audio_link.AudioLinkError) as local_err:
        audio_link.validate_url("http://localhost:8501/test.mp3")
    assert local_err.value.code == "private_host"

    with pytest.raises(audio_link.AudioLinkError) as drm_err:
        audio_link.validate_url("https://open.spotify.com/track/12345")
    assert drm_err.value.code == "drm_unsupported"


def test_fetch_direct_audio_url_measures_duration(monkeypatch):
    payload = _wav_bytes(seconds=2.5)

    class FakeResp:
        url = "https://cdn.example.com/demo_track.wav"
        headers = {"Content-Type": "audio/wav", "Content-Length": str(len(payload))}

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=65536):
            yield payload

        def close(self):
            return None

    monkeypatch.setattr(audio_link.requests, "get", lambda *a, **kw: FakeResp())
    downloaded = audio_link.fetch_audio_from_url("https://cdn.example.com/demo_track.wav")
    assert downloaded.platform == "direct"
    assert downloaded.name == "demo_track.wav"
    assert downloaded.duration_seconds == pytest.approx(2.5, abs=0.1)
    assert len(downloaded.data) == len(payload)


def test_fetch_instagram_reel_via_ytdlp_fallback(monkeypatch):
    payload = _wav_bytes(seconds=3.0)

    def fake_ytdlp_python(url: str, platform: str, tmpdir: Path):
        out = tmpdir / "track.wav"
        out.write_bytes(payload)
        return out, "Reel Demo Track", 38.4

    monkeypatch.setattr(audio_link, "_extract_with_ytdlp_python", fake_ytdlp_python)
    downloaded = audio_link.fetch_audio_from_url("https://www.instagram.com/reel/C9x123/")
    assert downloaded.platform == "instagram"
    assert downloaded.title == "Reel Demo Track"
    assert downloaded.duration_seconds == pytest.approx(38.4)
    assert downloaded.name.endswith(".wav")


def test_instagram_private_error_is_friendly():
    err = audio_link._classify_ytdlp_error(RuntimeError("ERROR: [Instagram] Login required to view this reel"), "instagram")
    assert isinstance(err, audio_link.AudioLinkError)
    assert err.code == "auth_required"
    assert "Instagram Reels" in str(err)


def test_youtube_bot_check_is_not_reported_as_private_link():
    # A Cloud Run naplójából: a nyilvános videót a YouTube az adatközponti IP miatt tiltja
    message = "ERROR: [youtube] nI7a8oz0o0Q: Sign in to confirm you’re not a bot. Use --cookies-from-browser or --cookies"
    err = audio_link._classify_ytdlp_error(RuntimeError(message), "youtube")
    assert err.code == "blocked_by_site"
    assert "nem nyilvános" not in str(err)


def test_youtube_video_links_are_accepted():
    for url in (
        "https://www.youtube.com/watch?v=jNQXAC9IVRw",
        "youtube.com/watch?v=jNQXAC9IVRw&t=10s",
        "https://youtu.be/jNQXAC9IVRw?si=abc",
        "https://m.youtube.com/watch?v=jNQXAC9IVRw",
        "https://music.youtube.com/watch?v=jNQXAC9IVRw&list=RD",
        "https://www.youtube.com/shorts/jNQXAC9IVRw",
    ):
        assert audio_link.youtube_video_id(url) == "jNQXAC9IVRw", url
        assert audio_link.youtube_video_error(url) is None, url


def test_non_video_links_get_a_clear_message():
    assert "nem YouTube-link" in audio_link.youtube_video_error("https://soundcloud.com/a/b")
    assert "nem YouTube-link" in audio_link.youtube_video_error("valami szöveg")
    assert "nem egy videóé" in audio_link.youtube_video_error("https://www.youtube.com/@csatorna")
    assert "nem egy videóé" in audio_link.youtube_video_error("https://www.youtube.com/playlist?list=PL123")
    assert "Adj meg" in audio_link.youtube_video_error("   ")
