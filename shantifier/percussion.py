"""A crew stamping and clapping, synthesised (no samples, nothing to download).

Soundfont claps and kicks sound like a drum machine. A shanty crew is a
handful of people stamping boots on a wooden deck and clapping, never quite
together. Each hit here is built from several "people":

* **stomp**: a boot on boards: a low body thump (a falling sine around
  90-60 Hz), the board's knock (band-passed noise, 150-900 Hz) and a short
  heel click.
* **clap**: cupped and flat hands: a few millisecond noise bursts band-passed
  around 0.9-2.5 kHz, with a short tail.

* **bodhran** (the frame drum, played by one person): a goatskin "DUM" (a
  falling tone around 140-95 Hz with a boxy 300 Hz ring) and lighter "da"
  strokes higher up, each with the stick's slap on top. It sits above the
  stomps so the two don't blur.

Every person gets their own timing (up to about 25 ms late), level, tone and
place in the stereo field.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal

from .util import write_audio


def _band(x: np.ndarray, lo: float, hi: float, sr: int) -> np.ndarray:
    sos = signal.butter(2, [lo, min(hi, sr * 0.45)], btype="band", fs=sr, output="sos")
    return signal.sosfilt(sos, x)


def _stomp(rng: np.random.Generator, sr: int) -> np.ndarray:
    n = int(0.32 * sr)
    t = np.arange(n) / sr
    f0 = rng.uniform(70, 95)
    f1 = rng.uniform(42, 55)
    freq = f1 + (f0 - f1) * np.exp(-t / 0.035)
    body = np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-t / rng.uniform(0.07, 0.1))
    noise = rng.standard_normal(n)
    knock = _band(noise, rng.uniform(140, 200), rng.uniform(700, 1000), sr) * np.exp(-t / rng.uniform(0.025, 0.04))
    click = _band(noise, 1500, 5000, sr) * np.exp(-t / 0.004)
    attack = np.minimum(1.0, t / 0.0015)
    out = attack * (1.0 * body + 0.9 * knock / (np.abs(knock).max() + 1e-9) + 0.25 * click / (np.abs(click).max() + 1e-9))
    return out / (np.abs(out).max() + 1e-9)


def _bodhran(rng: np.random.Generator, sr: int, accent: bool) -> np.ndarray:
    n = int((0.3 if accent else 0.16) * sr)
    t = np.arange(n) / sr
    f0, f1 = (rng.uniform(135, 150), rng.uniform(92, 100)) if accent else (rng.uniform(190, 215), rng.uniform(150, 165))
    freq = f1 + (f0 - f1) * np.exp(-t / 0.02)
    body = np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-t / (rng.uniform(0.09, 0.12) if accent else 0.045))
    ring = np.sin(2 * np.pi * rng.uniform(290, 330) * t) * np.exp(-t / 0.03)
    noise = rng.standard_normal(n)
    slap = _band(noise, 700, 3000, sr) * np.exp(-t / 0.006)
    attack = np.minimum(1.0, t / 0.001)
    out = attack * (body + 0.45 * ring + 0.5 * slap / (np.abs(slap).max() + 1e-9))
    return out / (np.abs(out).max() + 1e-9)


def _clap(rng: np.random.Generator, sr: int) -> np.ndarray:
    n = int(0.2 * sr)
    t = np.arange(n) / sr
    noise = rng.standard_normal(n)
    centre = rng.uniform(900, 2200)
    tone = _band(noise, centre * 0.55, centre * 1.8, sr)
    # A clap is a few fast slaps (palms meeting unevenly), then a short tail.
    env = np.zeros(n)
    k = 0.0
    for _ in range(rng.integers(2, 4)):
        start = int(k * sr)
        env[start:] += np.exp(-(t[: n - start]) / 0.0025) * rng.uniform(0.6, 1.0)
        k += rng.uniform(0.003, 0.008)
    env += np.exp(-t / rng.uniform(0.018, 0.03)) * 0.55
    out = tone * env
    return out / (np.abs(out).max() + 1e-9)


def render_hits(
    hits, total_seconds: float, out_wav: Path, sr: int = 44100, seed: int = 11, claps_wav: Path | None = None,
    crowd: float = 1.0,
) -> Path:
    """Write a stereo WAV of the crew's stomps and claps and the bodhran.

    ``hits`` is a list of :class:`shantifier.arrange.Hit` (time in seconds).
    With ``claps_wav`` the claps go to that file instead (same scale), so the
    mix can keep them out of the words' way differently from the drums.
    ``crowd`` multiplies how many people stamp and clap, and with 2 or more a
    second bodhran player doubles the first.
    """
    rng = np.random.default_rng(seed)
    n = int((total_seconds + 1.0) * sr)
    out = np.zeros((n, 2), dtype=np.float64)
    claps = np.zeros((n, 2), dtype=np.float64) if claps_wav is not None else out
    banks = {
        "stomp": [_stomp(rng, sr) for _ in range(12)],
        "clap": [_clap(rng, sr) for _ in range(16)],
        "bodhran": [_bodhran(rng, sr, True) for _ in range(6)],
        "tip": [_bodhran(rng, sr, False) for _ in range(8)],
    }
    gains = {"stomp": 0.55, "clap": 0.45, "bodhran": 0.42, "tip": 0.3}
    for h in hits:
        bank = banks.get(h.kind)
        if not bank:
            continue
        drum = h.kind in ("bodhran", "tip")
        people = (2 if crowd >= 2 else 1) if drum else max(1, int(round(h.people * crowd)))
        for p in range(people):
            lag = 0.0 if p == 0 else abs(rng.normal(0.0, 0.011))
            start = int((h.time + min(lag, 0.03)) * sr)
            if start >= n:
                continue
            s = bank[rng.integers(len(bank))]
            g = gains[h.kind] * h.level * rng.uniform(0.6, 1.0) / np.sqrt(people)
            pan = 0.2 if people == 1 else (0.2 - 0.5 * p if drum else rng.uniform(-0.75, 0.75))
            m = min(len(s), n - start)
            dst = claps if h.kind == "clap" else out
            dst[start : start + m, 0] += s[:m] * g * np.sqrt(0.5 * (1 - pan))
            dst[start : start + m, 1] += s[:m] * g * np.sqrt(0.5 * (1 + pan))
    peak = np.abs(out + claps).max() if claps is not out else np.abs(out).max()
    if peak > 0.95:
        out *= 0.95 / peak
        if claps is not out:
            claps *= 0.95 / peak
    if claps_wav is not None:
        write_audio(claps_wav, claps.astype(np.float32), sr)
    return write_audio(out_wav, out.astype(np.float32), sr)


__all__ = ["render_hits"]
