"""Stage 7: render the MIDI band with FluidSynth and mix in any vocals."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

from .util import fit_length, log, read_audio, run, write_audio

SOUNDFONT_CANDIDATES = [
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/soundfonts/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/default-GM.sf2",
    "/usr/share/soundfonts/default.sf2",
    "/opt/homebrew/share/soundfonts/default.sf2",
    "/usr/local/share/soundfonts/default.sf2",
]


def find_soundfont(explicit: str | None = None) -> Path:
    for cand in [explicit, os.environ.get("SHANTIFIER_SOUNDFONT"), *SOUNDFONT_CANDIDATES]:
        if cand and Path(cand).expanduser().exists():
            return Path(cand).expanduser()
    raise FileNotFoundError(
        "No General MIDI soundfont found. Install one (Debian/Ubuntu: apt install fluid-soundfont-gm; "
        "macOS: download FluidR3_GM.sf2) and pass --soundfont PATH or set SHANTIFIER_SOUNDFONT."
    )


def render_midi(midi_path: Path, out_wav: Path, soundfont: Path, sample_rate: int = 44100) -> Path:
    if not shutil.which("fluidsynth"):
        raise RuntimeError("fluidsynth is not installed (apt install fluidsynth / brew install fluid-synth)")
    log("Rendering the band with FluidSynth")
    run(
        [
            "fluidsynth",
            "-ni",
            "-q",
            "-g",
            "0.5",
            "-r",
            str(sample_rate),
            "-o",
            "synth.reverb.active=1",
            "-o",
            "synth.reverb.room-size=0.55",
            "-o",
            "synth.reverb.level=0.5",
            "-o",
            "synth.chorus.active=1",
            "-F",
            str(out_wav),
            str(soundfont),
            str(midi_path),
        ]
    )
    return out_wav


def mix(band_wav: Path, vocal_wav: Path | None, out_wav: Path, vocal_gain_db: float = 0.0) -> Path:
    band, sr = read_audio(band_wav)
    if band.shape[1] == 1:
        band = np.repeat(band, 2, axis=1)
    out = band.copy()
    if vocal_wav is not None and Path(vocal_wav).exists():
        voc, _ = read_audio(vocal_wav, sr=sr)
        if voc.shape[1] == 1:
            voc = np.repeat(voc, 2, axis=1)
        n = max(len(out), len(voc))
        out = fit_length(out, n)
        voc = fit_length(voc, n)
        # Match the vocal to the band's level, then apply the user's offset.
        rb = _rms(out) + 1e-9
        rv = _rms(voc) + 1e-9
        g = (rb / rv) * 0.9 * (10 ** (vocal_gain_db / 20))
        out = out * 0.8 + voc * g
    peak = np.abs(out).max()
    if peak > 0:
        out = out * (0.89 / peak)  # -1 dBFS
    return write_audio(out_wav, out, sr)


def _rms(x: np.ndarray) -> float:
    # Loudness of the louder half, so long silences don't skew it.
    frame = 2048
    n = len(x) // frame
    if n == 0:
        return float(np.sqrt(np.mean(x**2)))
    e = np.sqrt(np.mean(x[: n * frame].reshape(n, frame, -1) ** 2, axis=(1, 2)))
    return float(np.mean(np.sort(e)[n // 2 :]))


def to_mp3(wav: Path, mp3: Path) -> Path:
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav), "-codec:a", "libmp3lame", "-q:a", "2", str(mp3)])
    return mp3
