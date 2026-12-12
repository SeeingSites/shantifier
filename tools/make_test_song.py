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
import sys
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


def build(out_dir: Path, soundfont: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stems").mkdir(exist_ok=True)
    voc = pretty_midi.PrettyMIDI(initial_tempo=BPM)
    acc = pretty_midi.PrettyMIDI(initial_tempo=BPM)
    singer = pretty_midi.Instrument(53, name="Voice")  # Voice Oohs
    piano = pretty_midi.Instrument(0, name="Piano")
    bass = pretty_midi.Instrument(33, name="Bass")
    drums = pretty_midi.Instrument(0, is_drum=True, name="Drums")
    lrc = []
    for li, ln in enumerate(SONG):
        base = INTRO_BEATS + li * 8
        lrc.append(((base - 0.05) * SPB, LINE_TEXT[li]))
        for (b, length, p), _word in ln:
            singer.notes.append(pretty_midi.Note(96, p, (base + b) * SPB, (base + b + length) * SPB))
        for bar, (root, q) in enumerate(CHORDS[li % 4]):
            b0 = base + bar * 4
            for beat in range(4):
                for p in chord_pitches(root, q)[1:]:
                    piano.notes.append(pretty_midi.Note(62, p - 12, (b0 + beat) * SPB, (b0 + beat + 0.9) * SPB))
                bass.notes.append(pretty_midi.Note(90, root - 24, (b0 + beat) * SPB, (b0 + beat + 0.9) * SPB))
    total_beats = INTRO_BEATS + len(SONG) * 8 + 2
    for beat in range(int(total_beats) - 2):
        t = beat * SPB
        drums.notes.append(pretty_midi.Note(100 if beat % 2 == 0 else 70, 36 if beat % 2 == 0 else 38, t, t + 0.1))
        for h in (0, 0.5):
            drums.notes.append(pretty_midi.Note(60, 42, t + h * SPB, t + h * SPB + 0.05))
    voc.instruments.append(singer)
    acc.instruments += [piano, bass, drums]
    for name, pm, reverb in (("vocals", voc, "0"), ("accompaniment", acc, "1")):
        mid = out_dir / f"{name}.mid"
        pm.write(str(mid))
        subprocess.run(
            ["fluidsynth", "-ni", "-q", "-g", "0.6", "-r", "44100", "-o", f"synth.reverb.active={reverb}",
             "-F", str(out_dir / "stems" / f"{name}.wav"), soundfont, str(mid)],
            check=True,
        )
        mid.unlink()
    v, sr = sf.read(out_dir / "stems" / "vocals.wav", always_2d=True)
    a, _ = sf.read(out_dir / "stems" / "accompaniment.wav", always_2d=True)
    n = max(len(v), len(a))
    mixd = np.zeros((n, 2))
    mixd[: len(v)] += v
    mixd[: len(a)] += a
    mixd *= 0.9 / max(1e-9, np.abs(mixd).max())
    sf.write(out_dir / "song.wav", mixd, sr)
    with open(out_dir / "lyrics.lrc", "w") as f:
        for t, text in lrc:
            f.write(f"[{int(t // 60):02d}:{t % 60:05.2f}]{text}\n")
    print(f"Wrote test song to {out_dir}")


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "demo")
    sf2 = sys.argv[2] if len(sys.argv) > 2 else "/usr/share/sounds/sf2/FluidR3_GM.sf2"
    build(out, sf2)
