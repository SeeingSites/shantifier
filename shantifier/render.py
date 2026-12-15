"""Stage 7: render the MIDI band with FluidSynth and mix in any vocals."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

from .util import fit_length, log, read_audio, run, write_audio

SOUNDFONT_CANDIDATES = [
    "/usr/share/sounds/sf2/MuseScore_General_Full.sf2",
    "/usr/share/sounds/sf3/MuseScore_General.sf3",
    "/usr/share/sounds/sf2/MuseScore_General.sf2",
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
            "synth.reverb.level=0.35",
            "-o",
            "synth.chorus.active=1",
            "-F",
            str(out_wav),
            str(soundfont),
            str(midi_path),
        ]
    )
    return out_wav


# Mix balance (see mix()): the voices against the band's level, how far the
# whole band dips while someone sings, how much of the band's (and the
# percussion's) voice range, 0.9-3.5 kHz, steps aside for the words, and the
# stomps and bodhran against the band. Measured on the test songs: clearing
# only the voice range keeps the words as clear as dipping the whole band,
# and keeps the bass, bodhran and stomps (the 6/8 lilt) at full level.
VOCAL_LEVEL = 1.9
# The shantyman's lines over the crew's level (he sings alone against the
# whole band; a crew of seven carries itself).
LEAD_LIFT_DB = 5.0
DUCK = 0.0
CARVE = 0.9
PERC_LEVEL = 1.0
# The voices' own hall (2.4 s, 35 ms before it starts, so the words come
# first and the hall after them), as a share of the voices' level.
VOCAL_HALL = 0.4
# Drums only (no band): the drums' extra low end and their own hall, and the
# voices' level against the drums.
DRUM_THUMP = 0.8
DRUM_HALL = 0.3
DRUM_HALL_SECONDS = 1.5  # a wooden hall or a big pub room, not a cathedral
VOCAL_OVER_DRUMS = 1.7


def _envelope(x: np.ndarray, sr: int) -> np.ndarray:
    """0..1 loudness envelope of a voice track (120 ms windows, its own 90th
    percentile as full)."""
    e = np.sqrt(np.convolve(np.mean(x**2, axis=1), np.ones(int(0.12 * sr)) / int(0.12 * sr), mode="same"))
    return np.clip(e / (np.percentile(e[e > 0], 90) + 1e-9) if np.any(e > 0) else e, 0.0, 1.0)


def mix(
    band_wav: Path | None,
    vocal_wav: Path | None,
    out_wav: Path,
    vocal_gain_db: float = 0.0,
    perc_wav: Path | None = None,
    clap_wav: Path | None = None,
    lead_wav: Path | None = None,
    vocal_reverb: float = 1.0,
) -> Path:
    """Mix band, crew percussion and vocals into one stereo file.

    The vocals sit a little in front of the band (the singing is the point),
    the stomps and claps just under it, everything goes into one shared room
    (a short synthetic hall, so the parts sound like they were played
    together), then a gentle bus compressor and a peak limit.
    """
    # with no band (drums only) the drums set the level everything else sits at
    sr = 44100
    if band_wav is not None:
        band, sr = read_audio(band_wav)
        band = _stereo(band)
        stems = [band]
    else:
        band, stems = None, []
    perc = voc = claps = None
    if perc_wav is not None and Path(perc_wav).exists():
        perc = _stereo(read_audio(perc_wav, sr=sr)[0])
        stems.append(perc)
    if perc is not None and clap_wav is not None and Path(clap_wav).exists():
        claps = _stereo(read_audio(clap_wav, sr=sr)[0])
        stems.append(claps)
    if vocal_wav is not None and Path(vocal_wav).exists():
        voc = _stereo(read_audio(vocal_wav, sr=sr)[0])
        stems.append(voc)
    n = max(len(x) for x in stems) + int(1.5 * sr)
    drums_only = band is None
    band = fit_length(band, n) if band is not None else np.zeros((n, 2))
    dry = band * 0.9
    wet_send = band * 0.08
    if drums_only:
        rb = (_rms(fit_length(perc, n)) if perc is not None else 0.1) + 1e-9
    else:
        rb = _rms(band) + 1e-9
    if perc is not None:
        perc = fit_length(perc, n)
        claps = fit_length(claps, n) if claps is not None else np.zeros_like(perc)
        g = PERC_LEVEL * rb / (_rms(perc + claps) + 1e-9)
        perc, claps = perc * g, claps * g
        wet_send = wet_send + (perc + claps) * 0.3
        if drums_only:
            # the drums carry the song alone, so they get bigger: more
            # thump under 150 Hz, and the room a shanty is sung in (a
            # wooden hall or a big pub room, about 1.5 s), not a wash
            from scipy import signal

            sos = signal.butter(2, 150, btype="low", fs=sr, output="sos")
            perc = perc + DRUM_THUMP * signal.sosfiltfilt(sos, perc, axis=0)
            dry = dry + room_reverb((perc + claps) * DRUM_HALL, sr, seconds=DRUM_HALL_SECONDS, seed=7, predelay=0.012)
    if voc is not None:
        voc = fit_length(voc, n)
        # A touch of saturation to glue the voices, then the voices' level
        # against the band, both set from the voices as sung.
        peak = np.abs(voc).max() + 1e-9
        voc = np.tanh(voc * (1.3 / peak)) / np.tanh(1.3) * peak
        vg = (rb / (_rms(voc) + 1e-9)) * (VOCAL_OVER_DRUMS if drums_only else VOCAL_LEVEL) * (10 ** (vocal_gain_db / 20))
        voc = voc * vg
        lead = None
        if lead_wav is not None and Path(lead_wav).exists():
            # Then the shantyman's lines come up on their own, on top of that
            # level (not normalised back down), so he is heard over the band.
            lead = fit_length(_stereo(read_audio(lead_wav, sr=sr)[0]), n) * vg
            voc = voc + (10 ** (LEAD_LIFT_DB / 20) - 1.0) * lead
        # While someone sings, the band steps out of the voice's way; under
        # the shantyman alone it steps aside fully however loud the crew is.
        env = _envelope(voc, sr)
        if lead is not None:
            env = np.maximum(env, _envelope(lead, sr))
        # Mostly in the voice's own range (about 0.9-3.5 kHz), where the words are.
        from scipy import signal

        sos = signal.butter(2, [900, 3500], btype="band", fs=sr, output="sos")
        presence = signal.sosfiltfilt(sos, band * 0.9, axis=0)
        dry = (dry - CARVE * env[:, None] * presence) * (1.0 - DUCK * env)[:, None] + voc
        if perc is not None:  # the bodhran tips step out of the words' way too (the claps don't:
            # a clap is too short to cover a word, and carving takes away its snap)
            perc = perc - CARVE * env[:, None] * signal.sosfiltfilt(sos, perc, axis=0)
        wet_send = wet_send + voc * 0.22
        # and the voices get a hall of their own, longer than the band's
        # room: a crew heard across a hold or a harbour wall, not in a booth
        # (with drums only, the same room as the drums, a little shorter, so
        # the words stay clear)
        if vocal_reverb > 0:
            secs = 1.8 if drums_only else 2.4
            dry = dry + room_reverb(voc * VOCAL_HALL * vocal_reverb, sr, seconds=secs, seed=5, predelay=0.035)
    if perc is not None:
        dry = dry + perc + claps  # the stomps and bodhran keep their level under the voices
    out = dry + room_reverb(wet_send, sr)
    out = _compress(out, sr)
    peak = np.abs(out).max()
    if peak > 0:
        out = out * (0.89 / peak)  # -1 dBFS
    out = _trim_tail(out, sr)
    return write_audio(out_wav, out, sr)


def _trim_tail(x: np.ndarray, sr: int, floor_db: float = -60.0, keep: float = 0.4) -> np.ndarray:
    """Cut trailing silence, keeping a short fade after the last sound."""
    level = np.max(np.abs(x), axis=1)
    loud = np.nonzero(level > 10 ** (floor_db / 20))[0]
    if not len(loud):
        return x
    end = min(len(x), loud[-1] + int(keep * sr))
    y = x[:end].copy()
    fade = min(len(y), int(keep * sr))
    y[-fade:] *= np.linspace(1.0, 0.0, fade)[:, None]
    return y


def _stereo(x: np.ndarray) -> np.ndarray:
    return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x[:, :2]


def room_reverb(x: np.ndarray, sr: int, seconds: float = 1.3, seed: int = 3, predelay: float = 0.018) -> np.ndarray:
    """Convolve with a synthetic stereo room (decaying filtered noise, ~RT60 `seconds`)."""
    from scipy import signal

    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    decay = np.exp(-6.9 * t / seconds)  # -60 dB at `seconds`
    pre = int(predelay * sr)
    sos = signal.butter(2, [180, 6500], btype="band", fs=sr, output="sos")
    ir = np.zeros((n + pre, 2))
    for ch in range(2):
        ir[pre:, ch] = signal.sosfilt(sos, rng.standard_normal(n)) * decay
    ir /= np.sqrt((ir**2).sum(axis=0, keepdims=True)) + 1e-9
    out = np.stack([signal.fftconvolve(x[:, ch], ir[:, ch])[: len(x)] for ch in range(2)], axis=1)
    return out.astype(np.float32)


def _compress(x: np.ndarray, sr: int, ratio: float = 2.5, attack: float = 0.01, release: float = 0.15) -> np.ndarray:
    """A gentle RMS bus compressor, threshold 8 dB under the loud parts."""
    level = np.sqrt(np.mean(x**2, axis=1) + 1e-12)
    win = max(1, int(0.02 * sr))
    level = np.sqrt(np.convolve(level**2, np.ones(win) / win, mode="same") + 1e-12)
    db = 20 * np.log10(level)
    thresh = np.percentile(db[db > db.max() - 60], 90) - 8
    over = np.maximum(0.0, db - thresh)
    target = -over * (1 - 1 / ratio)
    # Smooth the gain: fast down, slow up.
    a_att = np.exp(-1 / (attack * sr))
    a_rel = np.exp(-1 / (release * sr))
    gain = np.empty_like(target)
    g = 0.0
    for i in range(0, len(target), 64):
        tgt = target[i]
        coef = a_att**64 if tgt < g else a_rel**64
        g = tgt + (g - tgt) * coef
        gain[i : i + 64] = g
    return x * (10 ** (gain / 20))[:, None]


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
