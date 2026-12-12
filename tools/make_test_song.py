#!/usr/bin/env python3
"""Make a short, original, royalty-free test "pop song" with separate stems.

Writes into OUT_DIR:
  song.wav               full mix
  stems/vocals.wav       the tune on a voice-like patch (stands in for a singer)
  stems/accompaniment.wav
  lyrics.lrc             timed lyrics for the tune

Use it to try the pipeline without downloading anything or running Demucs:

  python tools/make_test_song.py demo
  shantify --stems-dir demo/stems --lyrics-file demo/lyrics.lrc -o demo/shanty.wav

The tune and words are made up for this repo (C major, 112 BPM, straight
eighths, a chorus that repeats) so the major-to-Dorian change and the swing
are easy to hear.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

BPM = 112.0
SPB = 60.0 / BPM
C, D, E, F, G, A, B = 60, 62, 64, 65, 67, 69, 71

# (beat, length, pitch, syllable) per 2-bar line, beats relative to the line.
EIGHTHS = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]


def line(pitches_bar1, tail, words):
    notes = [(b, 0.45, p) for b, p in zip(EIGHTHS, pitches_bar1)]
    t = 4.0
    for p, ln in tail:
        notes.append((t, ln * 0.92, p))
        t += ln
    return list(zip(notes, words))


VERSE_A = line([E, E, G, A, G, E, D, C], [(D, 1), (E, 1), (D, 2)],
               "The ra- dio hums a- long the road to- night we're gone".split())
VERSE_B = line([C, C, E, G, A, G, E, D], [(E, 1), (D, 1), (C, 2)],
               "And ev- ery light is fad- ing in the mir- ror".split())
CHORUS_A = line([C + 12, C + 12, B, A, G, A, B, C + 12], [(B, 1), (G, 1), (E, 2)],
                "Oh we'll keep on driv- ing till the morn- ing comes a- round".split())
CHORUS_B = line([A, A, G, E, G, A, B, A], [(G, 1), (E, 1), (C, 2)],
                "Keep on driv- ing till the sun is in the sky".split())
SONG = [VERSE_A, VERSE_B, CHORUS_A, CHORUS_B, VERSE_A, VERSE_B, CHORUS_A, CHORUS_B]
LINE_TEXT = [
    "The radio hums along the road tonight we're gone",
    "And every light is fading in the mirror",
    "Oh we'll keep on driving till the morning comes around",
    "Keep on driving till the sun is in the sky",
    "The diner sign is buzzing blue beside the motel door",
    "And nobody is waiting at the station",
    "Oh we'll keep on driving till the morning comes around",
    "Keep on driving till the sun is in the sky",
]
CHORDS = {  # per line: chord per bar (root, quality)
    0: [(C, "maj"), (G, "maj")],
    1: [(A, "min"), (G, "maj")],
    2: [(F, "maj"), (C, "maj")],
    3: [(F, "maj"), (C, "maj")],
}
INTRO_BEATS = 4.0


def chord_pitches(root, q):
    third = 4 if q == "maj" else 3
    return [root - 12, root, root + third, root + 7]


def tempo_map(hard: bool, spb: float = SPB):
    """Seconds for a beat position; the hard version drifts like a live band."""
    if not hard:
        return lambda b: b * spb

    def f(b: float) -> float:
        # +-3% tempo wander over ~24 beats, integrated.
        return b * spb + 0.03 * spb * (24 / (2 * np.pi)) * (1 - np.cos(2 * np.pi * b / 24))

    return f


def sing(notes, sr: int, rng: np.random.Generator, total: float) -> np.ndarray:
    """A crude but human-ish singer: vibrato, slides, drifting pitch, vowel formants."""
    n = int(total * sr)
    f0 = np.zeros(n)
    amp = np.zeros(n)
    for k, (t0, t1, p) in enumerate(notes):
        a, b = int(t0 * sr), min(n, int(t1 * sr))
        if b <= a:
            continue
        cents = rng.normal(0, 12) + 30  # singer sits ~30 cents sharp, wobbles per note
        tt = np.arange(b - a) / sr
        vib = np.where(tt > 0.18, 28 * np.sin(2 * np.pi * 5.6 * tt) * np.minimum(1, (tt - 0.18) / 0.2), 0)
        f0[a:b] = 440 * 2 ** ((p - 69 + (cents + vib) / 100) / 12)
        env = np.minimum(1, tt / 0.03) * np.minimum(1, (tt[::-1]) / 0.05)
        amp[a:b] = env * (0.8 + 0.2 * rng.random())
    # Slides: glide into each note from the previous pitch over 50 ms.
    for (pa, pb) in zip(notes, notes[1:]):
        gap = pb[0] - pa[1]
        if 0 <= gap < 0.06:
            a = int(pb[0] * sr)
            g = int(0.05 * sr)
            if a - g > 0 and f0[a - 1] > 0 and a + g < n and f0[a + g] > 0:
                f0[a:a + g] = np.geomspace(f0[a - 1], f0[a + g], g)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    out = np.zeros(n)
    formants = [(730, 90), (1090, 110), (2440, 160)]  # "ah"
    for h in range(1, 25):
        fh = f0 * h
        gain = sum(np.exp(-0.5 * ((fh - fc) / bw) ** 2) for fc, bw in formants) + 0.15 / h
        out += np.where(fh < sr / 2, gain * np.sin(h * phase), 0)
    out *= amp
    out += rng.normal(0, 0.002, n) * (amp > 0)  # breath noise
    return 0.5 * out / (np.abs(out).max() + 1e-9)


MINOR = {4: 3, 9: 8, 11: 10}  # C major -> C natural minor


def waltz(ln):
    """Squeeze a 4/4 line into two bars of 3/4: six eighths, then a quarter and a half."""
    notes = [n for n, _w in ln]
    bar1 = [(i * 0.5, 0.45, notes[i][2]) for i in range(6)]
    tail = [n for n in notes if n[0] >= 4.0]
    bar2 = [(3.0, 0.92, tail[0][2]), (4.0, 1.84, tail[-1][2])]
    return [(n, "") for n in bar1 + bar2]


def _join_syllables(syl):
    words, cur = [], None
    for text, t0, t1 in syl:
        piece = text.rstrip("-")
        if cur is None:
            cur = {"text": piece, "start": t0, "end": t1}
        else:
            cur["text"] += piece
            cur["end"] = t1
        if not text.endswith("-"):
            words.append(cur)
            cur = None
    if cur:
        words.append(cur)
    return {
        "text": " ".join(w["text"] for w in words),
        "start": words[0]["start"] if words else 0.0,
        "end": words[-1]["end"] if words else 0.0,
        "words": words,
        "estimated": False,
    }


def build(
    out_dir: Path,
    soundfont: str,
    hard: bool = False,
    seed: int = 3,
    transpose: int = 0,
    minor: bool = False,
    bpm: float = BPM,
    meter: int = 4,
    pickup: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    spb = 60.0 / bpm
    T = tempo_map(hard, spb)

    def pm_(p: int) -> int:
        rel = p % 12
        if minor and rel in MINOR:
            p += MINOR[rel] - rel
        return p + transpose

    song = [waltz(ln) for ln in SONG] if meter == 3 else SONG
    line_beats = 2 * meter
    sung = []
    timed_lines = []
    (out_dir / "stems").mkdir(exist_ok=True)
    voc = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    acc = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    singer = pretty_midi.Instrument(53, name="Voice")  # Voice Oohs
    piano = pretty_midi.Instrument(0, name="Piano")
    bass = pretty_midi.Instrument(33, name="Bass")
    drums = pretty_midi.Instrument(0, is_drum=True, name="Drums")
    lrc = []
    intro = INTRO_BEATS if meter == 4 else 3.0
    for li, ln in enumerate(song):
        base = intro + li * line_beats
        lrc.append((T(base - (0.55 if pickup and li % 4 == 0 else 0.05)), LINE_TEXT[li]))
        notes = list(ln)
        if pickup:
            # A held last note leaves room for the next line's pickup.
            (b, length, p), w = notes[-1]
            notes[-1] = ((b, length * 0.6, p), w)
            if li % 4 == 0:
                notes.insert(0, ((-0.5, 0.42, G), "Oh"))
        syl = []
        for (b, length, p), word in notes:
            p = pm_(p)
            jit = rng.normal(0, 0.025) if hard else 0.0
            t0, t1 = T(base + b) + jit, T(base + b + length) + jit
            if hard and length < 0.5:
                t1 = T(base + b + 0.5) + jit - 0.01  # sung legato
            singer.notes.append(pretty_midi.Note(96, p, t0, t1))
            sung.append((t0, t1, p))
            if word:
                syl.append((word, t0, t1))
        timed_lines.append(_join_syllables(syl))
        for bar, (root, q) in enumerate(CHORDS[li % 4]):
            b0 = base + bar * meter
            for beat in range(meter):
                if meter == 3 and beat == 0:
                    bass.notes.append(pretty_midi.Note(96, pm_(root) - 24, T(b0), T(b0 + 0.9)))
                    continue
                for p in chord_pitches(root, q)[1:]:
                    piano.notes.append(pretty_midi.Note(62, pm_(p) - 12, T(b0 + beat), T(b0 + beat + 0.9)))
                if meter == 4:
                    bass.notes.append(pretty_midi.Note(90, pm_(root) - 24, T(b0 + beat), T(b0 + beat + 0.9)))
    total_beats = intro + len(song) * line_beats + 2
    for beat in range(int(total_beats) - 2):
        t = T(beat)
        if meter == 3:
            kick = beat % 3 == 0
            drums.notes.append(pretty_midi.Note(100 if kick else 55, 36 if kick else 42, t, t + 0.1))
            continue
        drums.notes.append(pretty_midi.Note(100 if beat % 2 == 0 else 70, 36 if beat % 2 == 0 else 38, t, t + 0.1))
        for h in (0, 0.5):
            drums.notes.append(pretty_midi.Note(60, 42, T(beat + h), T(beat + h) + 0.05))
    voc.instruments.append(singer)
    acc.instruments += [piano, bass, drums]
    renders = (("accompaniment", acc, "1"),) if hard else (("vocals", voc, "0"), ("accompaniment", acc, "1"))
    for name, pm, reverb in renders:
        mid = out_dir / f"{name}.mid"
        pm.write(str(mid))
        subprocess.run(
            ["fluidsynth", "-ni", "-q", "-g", "0.6", "-r", "44100", "-o", f"synth.reverb.active={reverb}",
             "-F", str(out_dir / "stems" / f"{name}.wav"), soundfont, str(mid)],
            check=True,
        )
        mid.unlink()
    a, sr = sf.read(out_dir / "stems" / "accompaniment.wav", always_2d=True)
    if hard:
        v = sing(sung, sr, rng, len(a) / sr)[:, None].repeat(2, axis=1)
        # Imperfect separation: a little band bleeds into the vocal stem.
        bleed = a[: len(v)] * 10 ** (-22 / 20)
        sf.write(out_dir / "stems" / "vocals.wav", v + np.pad(bleed, ((0, len(v) - len(bleed)), (0, 0))), sr)
    else:
        v, _ = sf.read(out_dir / "stems" / "vocals.wav", always_2d=True)
    n = max(len(v), len(a))
    mixd = np.zeros((n, 2))
    mixd[: len(v)] += v
    mixd[: len(a)] += a
    mixd *= 0.9 / max(1e-9, np.abs(mixd).max())
    sf.write(out_dir / "song.wav", mixd, sr)
    with open(out_dir / "lyrics.lrc", "w") as f:
        for t, text in lrc:
            f.write(f"[{int(t // 60):02d}:{t % 60:05.2f}]{text}\n")
    # Word-timed lyrics, like a transcription would give (syllables joined into words).
    with open(out_dir / "words.json", "w") as f:
        import json

        json.dump(timed_lines, f, indent=1)
    with open(out_dir / "truth.json", "w") as f:
        import json

        json.dump(
            {"notes": sung, "tonic": transpose % 12, "major": not minor, "bpm": bpm, "meter": meter, "pickup": pickup},
            f,
        )
    print(f"Wrote test song to {out_dir}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default="demo")
    ap.add_argument("--soundfont", default="/usr/share/sounds/sf2/FluidR3_GM.sf2")
    ap.add_argument("--hard", action="store_true", help="human-ish singer (vibrato, slides, drift), wandering tempo, stem bleed")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--transpose", type=int, default=0, help="semitones up from C")
    ap.add_argument("--minor", action="store_true", help="natural minor instead of major")
    ap.add_argument("--bpm", type=float, default=BPM)
    ap.add_argument("--meter", type=int, choices=[3, 4], default=4, help="4/4, or 3/4 waltz time")
    ap.add_argument("--pickup", action="store_true", help="start sections on an upbeat")
    a = ap.parse_args()
    build(Path(a.out), a.soundfont, hard=a.hard, seed=a.seed, transpose=a.transpose, minor=a.minor,
          bpm=a.bpm, meter=a.meter, pickup=a.pickup)
