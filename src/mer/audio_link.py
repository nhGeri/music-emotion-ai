"""Hanganyag letöltése linkből (Instagram Reels, YouTube, SoundCloud, közvetlen audio URL)."""

from __future__ import annotations

import ipaddress
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import librosa
import requests

MAX_BYTES = 200 * 1024 * 1024
MAX_LINK_DURATION_SECONDS = 15 * 60
DIRECT_AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus"}
SUPPORTED_AUDIO_CONTENT_TYPES = ("audio/", "application/ogg", "application/octet-stream")
UNSUPPORTED_DRM_HOSTS = ("spotify.com", "music.apple.com", "tidal.com", "deezer.com")
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130.0 Safari/537.36"


class AudioLinkError(ValueError):
    """Felhasználóbarát hiba link alapú hangbetöltésnél."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class DownloadedAudio:
    data: bytes
    name: str
    title: str
    duration_seconds: float
    platform: str
    url: str


def _is_private_host(host: str) -> bool:
    clean = host.split(":")[0].strip("[]").lower()
    if clean in {"localhost", "127.0.0.1", "::1", "0.0.0.0"} or clean.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(clean)
        return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
    except ValueError:
        return False


def detect_platform(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    path = (urlparse(url).path or "").lower()
    if any(host == d or host.endswith(f".{d}") for d in ("instagram.com", "instagr.am")):
        return "instagram"
    if any(host == d or host.endswith(f".{d}") for d in ("youtube.com", "youtu.be")):
        return "youtube"
    if any(host == d or host.endswith(f".{d}") for d in ("soundcloud.com", "snd.sc")):
        return "soundcloud"
    if any(host == d or host.endswith(f".{d}") for d in ("tiktok.com",)):
        return "tiktok"
    if any(path.endswith(ext) for ext in DIRECT_AUDIO_EXTS):
        return "direct"
    return "web"


def validate_url(raw_url: str) -> tuple[str, str]:
    """Ellenőrzi az URL-t és visszaadja a (tisztított URL, platform) párt."""
    url = (raw_url or "").strip()
    if not url:
        raise AudioLinkError("empty", "Adj meg egy linket.")
    if not re.match(r"^https?://", url, flags=re.IGNORECASE):
        url = f"https://{url}" if "." in url and " " not in url else url
    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise AudioLinkError("invalid_url", "Érvénytelen linkformátum (http:// vagy https:// szükséges).")
    if _is_private_host(parsed.hostname):
        raise AudioLinkError("private_host", "Helyi vagy privát hálózati cím nem tölthető be.")
    host = parsed.hostname.lower()
    if any(host == d or host.endswith(f".{d}") for d in UNSUPPORTED_DRM_HOSTS):
        raise AudioLinkError(
            "drm_unsupported",
            "Ez a streaming link DRM-védett, közvetlenül nem tölthető le. Használj Instagram Reels, YouTube, SoundCloud vagy közvetlen audio linket.",
        )
    return url, detect_platform(url)


def _safe_filename(title: str, suffix: str = ".mp3") -> str:
    clean = re.sub(r'[\\/:*?"<>|\r\n]+', "_", (title or "link_audio")).strip(" ._")
    clean = re.sub(r"\s+", " ", clean)[:80].strip() or "link_audio"
    ext = suffix if suffix.startswith(".") else f".{suffix}"
    return f"{clean}{ext}"


def _probe_duration(path: Path) -> float:
    return float(librosa.get_duration(path=path))


def _download_direct(url: str, platform: str) -> DownloadedAudio | None:
    """Közvetlen audio fájl letöltése; None-t ad, ha a válasz HTML oldal (ekkor yt-dlp próbálkozik)."""
    try:
        resp = requests.get(url, stream=True, timeout=25, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
    except requests.RequestException as exc:
        if platform == "direct":
            raise AudioLinkError("download_failed", f"Nem sikerült letölteni a linket: {exc}") from exc
        return None

    content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
    is_audio_header = any(content_type.startswith(prefix) for prefix in SUPPORTED_AUDIO_CONTENT_TYPES)
    ext = Path(urlparse(resp.url or url).path).suffix.lower()
    if not is_audio_header and ext not in DIRECT_AUDIO_EXTS:
        resp.close()
        return None
    if content_type.startswith("text/html"):
        resp.close()
        return None

    content_len = resp.headers.get("Content-Length")
    if content_len and content_len.isdigit() and int(content_len) > MAX_BYTES:
        resp.close()
        raise AudioLinkError("too_large", "A fájl meghaladja a 200 MB-os korlátot.")

    suffix = ext if ext in DIRECT_AUDIO_EXTS else ".mp3"
    with tempfile.TemporaryDirectory() as tmpdir:
        target = Path(tmpdir) / f"direct{suffix}"
        total = 0
        with target.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_BYTES:
                    raise AudioLinkError("too_large", "A fájl meghaladja a 200 MB-os korlátot.")
                handle.write(chunk)
        duration = _probe_duration(target)
        if duration > MAX_LINK_DURATION_SECONDS:
            raise AudioLinkError("too_long", "A linkelt hang hosszabb 15 percnél; add meg a Kezdés–Vége tartományt vagy tölts fel rövidebb részletet.")
        data = target.read_bytes()

    raw_title = Path(urlparse(url).path).stem or "audio_link"
    return DownloadedAudio(
        data=data,
        name=_safe_filename(raw_title, suffix),
        title=raw_title,
        duration_seconds=duration,
        platform="direct",
        url=url,
    )


def _classify_ytdlp_error(exc: Exception, platform: str) -> AudioLinkError:
    msg = str(exc)
    low = msg.lower()
    # A YouTube a felhős szerverek (adatközponti IP-címek) kéréseit gyakran bot-gyanúsnak veszi,
    # akkor is, ha a videó nyilvános – ez nem a link hibája, ezért külön üzenetet kap
    if "not a bot" in low or "429" in low or "too many requests" in low or "rate-limit" in low:
        return AudioLinkError(
            "blocked_by_site",
            "A videó nyilvános, de a YouTube/Instagram a szerverünkről érkező letöltést bot-gyanúsnak vette, "
            "és letiltotta (felhős szervernél ez gyakori). Töltsd fel a dalt fájlként, vagy vegyél fel egy "
            "részletet mikrofonnal – a gépen futtatott változatban a link is működik.",
        )
    if any(k in low for k in ("login", "cookies", "sign in", "private", "checkpoint", "challenge")):
        if platform == "instagram":
            return AudioLinkError(
                "auth_required",
                "Ez az Instagram Reels videó bejelentkezést igényel vagy privát. Nyilvános Reels linkkel vagy MP3/WAV feltöltéssel próbáld.",
            )
        return AudioLinkError("auth_required", "A megadott link bejelentkezést igényel vagy nem nyilvános.")
    if any(k in low for k in ("unavailable", "not available", "404", "removed", "geo")):
        return AudioLinkError("unavailable", "A megadott tartalom nem érhető el vagy törölték.")
    if "unsupported url" in low:
        return AudioLinkError("unsupported", "Ez a linktípus nem támogatott hangkinyerésre.")
    return AudioLinkError("download_failed", f"A link feldolgozása sikertelen: {msg.splitlines()[-1][:180]}")


def _pick_audio_file(tmpdir: Path) -> Path:
    files = sorted(p for p in tmpdir.iterdir() if p.is_file() and p.suffix.lower() != ".part")
    if not files:
        raise AudioLinkError("no_audio", "Nem sikerült kinyerni a hangsávot ebből a linkből.")
    mp3s = [p for p in files if p.suffix.lower() == ".mp3"]
    return mp3s[0] if mp3s else files[0]


def _extract_with_ytdlp_python(url: str, platform: str, tmpdir: Path) -> tuple[Path, str, float]:
    import yt_dlp

    ffmpeg_path = shutil.which("ffmpeg")
    base_opts: dict = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "max_filesize": MAX_BYTES,
        "format": "bestaudio/best",
        "outtmpl": str(tmpdir / "track.%(ext)s"),
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "192"}],
    }
    if ffmpeg_path:
        base_opts["ffmpeg_location"] = str(Path(ffmpeg_path).parent)

    try:
        with yt_dlp.YoutubeDL({k: v for k, v in base_opts.items() if k != "postprocessors"}) as ydl:
            info = ydl.extract_info(url, download=False)
            duration = float(info.get("duration") or 0.0)
            if duration > MAX_LINK_DURATION_SECONDS:
                raise AudioLinkError("too_long", "A linkelt videó/dal hosszabb 15 percnél.")
        with yt_dlp.YoutubeDL(base_opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except AudioLinkError:
        raise
    except Exception as exc:
        raise _classify_ytdlp_error(exc, platform) from exc

    title = str(info.get("title") or info.get("id") or f"{platform}_audio")
    duration = float(info.get("duration") or 0.0)
    return _pick_audio_file(tmpdir), title, duration


def _extract_with_ytdlp_cli(url: str, platform: str, tmpdir: Path) -> tuple[Path, str, float]:
    exe = shutil.which("yt-dlp")
    if not exe:
        raise AudioLinkError("missing_tool", "A linkletöltéshez szükséges yt-dlp nincs telepítve.")

    meta_cmd = [exe, "--no-playlist", "--dump-single-json", "--no-warnings", url]
    meta_proc = subprocess.run(meta_cmd, capture_output=True, text=True, timeout=45, check=False)
    if meta_proc.returncode != 0:
        raise _classify_ytdlp_error(RuntimeError(meta_proc.stderr or meta_proc.stdout), platform)
    info = json.loads(meta_proc.stdout)
    duration = float(info.get("duration") or 0.0)
    if duration > MAX_LINK_DURATION_SECONDS:
        raise AudioLinkError("too_long", "A linkelt videó/dal hosszabb 15 percnél.")
    title = str(info.get("title") or info.get("id") or f"{platform}_audio")

    dl_cmd = [
        exe, "--no-playlist", "--no-warnings", "-f", "bestaudio/best",
        "-x", "--audio-format", "mp3", "--audio-quality", "192K",
        "-o", str(tmpdir / "track.%(ext)s"), url,
    ]
    dl_proc = subprocess.run(dl_cmd, capture_output=True, text=True, timeout=180, check=False)
    if dl_proc.returncode != 0:
        raise _classify_ytdlp_error(RuntimeError(dl_proc.stderr or dl_proc.stdout), platform)

    return _pick_audio_file(tmpdir), title, duration


def fetch_audio_from_url(raw_url: str) -> DownloadedAudio:
    """Letölti a hanganyagot linkről (Instagram Reels, YouTube, SoundCloud vagy közvetlen URL)."""
    url, platform = validate_url(raw_url)
    if platform in {"direct", "web"}:
        direct = _download_direct(url, platform)
        if direct is not None:
            return direct

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        try:
            import yt_dlp  # noqa: F401
            target, title, meta_duration = _extract_with_ytdlp_python(url, platform, tmp_path)
        except ModuleNotFoundError:
            target, title, meta_duration = _extract_with_ytdlp_cli(url, platform, tmp_path)

        data = target.read_bytes()
        if len(data) > MAX_BYTES:
            raise AudioLinkError("too_large", "A letöltött hangsáv meghaladja a 200 MB-os korlátot.")
        duration = meta_duration if meta_duration > 0 else _probe_duration(target)
        if duration <= 0:
            duration = _probe_duration(target)
        return DownloadedAudio(
            data=data,
            name=_safe_filename(title, target.suffix or ".mp3"),
            title=title,
            duration_seconds=float(duration),
            platform=platform,
            url=url,
        )


# --- YouTube-link az Android appban (a telefon tölti le, a szerver csak ellenőriz) ------------
_YOUTUBE_HOSTS = ("youtube.com", "youtu.be", "youtube-nocookie.com")
_VIDEO_ID = r"[A-Za-z0-9_-]{11}"


def youtube_video_id(raw_url: str) -> str | None:
    """A YouTube-videó azonosítója (11 karakter), ha a link egy videóra mutat, különben None."""
    url = (raw_url or "").strip()
    if not re.match(r"^https?://", url, flags=re.IGNORECASE):
        url = f"https://{url}"
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not any(host == d or host.endswith(f".{d}") for d in _YOUTUBE_HOSTS):
        return None
    if host.endswith("youtu.be"):
        match = re.match(rf"^/({_VIDEO_ID})(?:/|$)", parsed.path)
        return match.group(1) if match else None
    query = dict(part.split("=", 1) for part in parsed.query.split("&") if "=" in part)
    if parsed.path.rstrip("/") == "/watch" and re.fullmatch(_VIDEO_ID, query.get("v", "")):
        return query["v"]
    match = re.match(rf"^/(?:shorts|live|embed|v)/({_VIDEO_ID})(?:/|$)", parsed.path)
    return match.group(1) if match else None


def youtube_video_error(raw_url: str) -> str | None:
    """None, ha a link egy YouTube-videóé; különben a felhasználónak szóló magyar hibaüzenet."""
    url = (raw_url or "").strip()
    if not url:
        return "Adj meg egy YouTube-linket (pl. https://www.youtube.com/watch?v=… vagy https://youtu.be/…)."
    if youtube_video_id(url):
        return None
    host = (urlparse(url if re.match(r"^https?://", url, flags=re.IGNORECASE) else f"https://{url}").hostname or "").lower()
    if any(host == d or host.endswith(f".{d}") for d in _YOUTUBE_HOSTS):
        return (
            "Ez YouTube-link, de nem egy videóé (hanem pl. csatornáé, keresésé vagy lejátszási listáé). "
            "Nyisd meg a videót, és annak a linkjét másold be (Megosztás → Link másolása)."
        )
    return (
        "Ez nem YouTube-link. Az appban csak YouTube-videó linkjét adhatod meg "
        "(pl. https://www.youtube.com/watch?v=… vagy https://youtu.be/…). "
        "Más forrásból töltsd fel a dalt fájlként, vagy vegyél fel egy részletet mikrofonnal."
    )
