"""Stage 1: get the source audio as a WAV file.

Accepts a YouTube (or any yt-dlp supported) URL, or a local audio file path.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from .util import log, run


def is_url(source: str) -> bool:
    return bool(re.match(r"^[a-z][a-z0-9+.-]*://", source, re.IGNORECASE))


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

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(raw)]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vn", "-ac", "2", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(out_wav)]
    run(cmd)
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

