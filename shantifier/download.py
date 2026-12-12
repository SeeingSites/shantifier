"""Stage 1: get the source audio as a WAV file.

Accepts a YouTube (or any yt-dlp supported) URL, or a local audio file:
WAV, MP3, FLAC, M4A, OGG, Opus, or anything else ffmpeg can read (the audio of
a video file works too). Local files skip yt-dlp entirely.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

from .util import log, run


_BARE_YOUTUBE = re.compile(r"^(?:www\.|m\.|music\.)?(?:youtube\.com|youtu\.be)/", re.IGNORECASE)


def is_url(source: str) -> bool:
    return bool(re.match(r"^[a-z][a-z0-9+.-]*://", source, re.IGNORECASE))


def normalize_source(source: str) -> str:
    """Local paths stay as they are; a YouTube link typed without https:// gets it."""
    if not is_url(source) and not Path(source).expanduser().exists() and _BARE_YOUTUBE.match(source):
        return "https://" + source
    return source


def content_id(path: Path) -> str:
    """A fingerprint of a file's contents (or of the audio files in a folder)."""
    path = Path(path).expanduser()
    files = [path] if path.is_file() else sorted(f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXTS)
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0")
        with open(f, "rb") as fh:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
    return h.hexdigest()[:16]


AUDIO_EXTS = {
    ".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wma", ".aif", ".aiff", ".webm", ".mp4",
    ".mkv", ".mov",
}  # fmt: skip


def slug_for(source: str) -> str:
    """A short, filesystem-safe name for the work directory."""
    if is_url(source):
        m = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{6,})", source)
        base = m.group(1) if m else re.sub(r"[^A-Za-z0-9]+", "-", source)[-40:]
    else:
        path = Path(source)
        # A stems folder is usually called "stems"; name the run after its parent.
        base = path.parent.name if path.name in ("stems", "separated") and path.parent.name else path.stem
    base = re.sub(r"[^A-Za-z0-9_-]+", "-", base).strip("-")
    return base or "song"


def fetch_audio(
    source: str,
    out_wav: Path,
    start: float | None = None,
    duration: float | None = None,
    sample_rate: int = 44100,
) -> Path:
    """Download (or copy) `source` and convert it to a stereo WAV at `out_wav`.

    `start`/`duration` trim the audio, which keeps CPU runs short.
    """
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if is_url(source):
        raw = _download(source, out_wav.parent)
    else:
        raw = Path(source).expanduser()
        if not raw.exists():
            raise FileNotFoundError(f"No such file: {raw}")
        if raw.is_dir():
            raise IsADirectoryError(f"{raw} is a folder; give an audio file, or use --stems-dir for a folder of stems")
        log(f"Reading local file {raw.name}")
        (out_wav.parent / "title.txt").write_text(raw.stem.replace("_", " ") + "\n")

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(raw)]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vn", "-ac", "2", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(out_wav)]
    try:
        run(cmd)
    except RuntimeError as exc:
        if is_url(source):
            raise
        raise RuntimeError(f"Couldn't read {raw.name} as audio. Is it a sound file ffmpeg supports?\n{exc}") from exc
    return out_wav


def _download(url: str, workdir: Path) -> Path:
    try:
        import yt_dlp  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on install
        raise RuntimeError(
            "yt-dlp is not installed. Install with: pip install 'shantifier[download]'"
        ) from exc
    import yt_dlp

    target = workdir / "download"
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(target) + ".%(ext)s",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "overwrites": True,
    }
    log(f"Downloading audio from {url}")
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info))
    if not path.exists():
        # yt-dlp may have changed the extension; pick whatever it wrote.
        matches = sorted(workdir.glob("download.*"))
        if not matches:
            raise RuntimeError("yt-dlp finished but no audio file was written")
        path = matches[0]
    title = info.get("title") if isinstance(info, dict) else None
    if title:
        (workdir / "title.txt").write_text(title + "\n")
    return path


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None

