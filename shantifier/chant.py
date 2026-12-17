"""The words on the original's own bars, said in a shanty's cadence.

The song keeps its tempo and its bar lines: every lyric line starts in the
bar (to the nearest half bar) where it was sung. What changes is how the
words sit in it. Instead of following the original's melody, swing and
pushes, each line's syllables are laid on one even pulse, the same for the
whole song (eighths, or quarters for a slow, spare song, sixteenths for a
wordy one), the way a shantyman calls a line: steady, a syllable a slot,
the last word drawn out to the bar line. Melody and harmony aren't used at
all; the voices speak the words (see vocals/speakchant.py).

The lines the song repeats (its hook) go to the whole crew; a song that
repeats nothing has the crew come in on the last line of every four.
"""

from __future__ import annotations

import math
import re

import numpy as np

from .band import band_for_style
from .lyrics import line_roles
from .types import Analysis, LyricLine, Phrase, ScoreNote, Shanty
from .transform import BeatGrid, TransformOptions, build_time_map, count_syllables, resolve_mode, settle_key

MIN_SLOT_SECONDS = 0.13  # the shortest syllable a voice can still say clearly
SLOTS = (1.0, 0.5, 0.25)  # quarter, eighth, sixteenth (in beats)
BREATH = 0.5  # beats of rest kept before the next line, where there's room
CALL_SECONDS = 0.25  # a shantyman's syllable
FIT = 0.8  # the share of lines the song's pulse must fit


def _words(line: LyricLine) -> list[str]:
    ws = [w.text.strip() for w in line.words if w.text.strip()] if line.words else line.text.split()
    return [w for w in ws if re.search(r"\w", w)]


def build_chant(analysis: Analysis, lines: list[LyricLine], opts: TransformOptions) -> Shanty:
    tonic, is_major = settle_key(analysis)
    meter = 3 if analysis.beats_per_bar == 3 else 4
    style = "3/4" if meter == 3 else "4/4"
    grid = BeatGrid(analysis.beat_times)
    phase = analysis.downbeat_phase
    # the original's tempo, folded into a range a voice can call to
    fold = 1.0
    bpm = float(analysis.tempo) if not opts.bpm else float(opts.bpm)
    if not opts.bpm:
        while bpm * fold > 170:
            fold /= 2
        while bpm * fold < 60:
            fold *= 2
    bpm = bpm * fold if not opts.bpm else bpm
    half = meter / 2 if meter == 4 else meter  # where a line may start: a bar or half bar

    said = [(i, ln, _words(ln)) for i, ln in enumerate(lines)]
    said = [(i, ln, ws) for i, ln, ws in said if ws]
    if not said:
        raise RuntimeError("No lyrics to chant")
    xs = [(grid.to_beats(ln.start) - phase) * fold for _, ln, _ in said]
    shift = opts.intro_beats - meter * math.floor(min(xs) / meter)
    anchors = [round((x + shift) / half) * half for x in xs]
    sylls = [[max(1, count_syllables(w)) for w in ws] for _, _, ws in said]

    # One pulse for the song: a syllable about every quarter second, the pace
    # a shantyman calls at, among the pulses that fit most lines before the
    # next one comes in (never so fast a syllable is shorter than
    # MIN_SLOT_SECONDS).
    spb = 60.0 / bpm
    usable = [s for s in SLOTS if s * spb >= MIN_SLOT_SECONDS] or [SLOTS[0]]
    spans = [anchors[k + 1] - anchors[k] for k in range(len(said) - 1)]

    def fits(slot: float) -> float:
        return float(np.mean([sum(sylls[k]) * slot <= spans[k] - BREATH for k in range(len(spans))])) if spans else 1.0

    roomy = [s for s in usable if fits(s) >= FIT] or usable[-1:]
    base = min(roomy, key=lambda s: abs(math.log(s * spb / CALL_SECONDS)))

    roles = line_roles([ln for _, ln, _ in said], answer_verses=False)
    if "response" not in roles:
        roles = ["response" if k % 4 == 3 else "call" for k in range(len(said))]

    melody: list[ScoreNote] = []
    phrases: list[Phrase] = []
    cursor = -math.inf
    pitch = 57 + tonic % 12
    for k, (i, ln, ws) in enumerate(said):
        start = anchors[k]
        if start < cursor:  # the last line ran long: this one waits for the next half bar
            start = math.ceil((cursor - 1e-6) / half) * half
        nxt = anchors[k + 1] if k + 1 < len(said) else math.inf
        n = sum(sylls[k])
        slot = base
        # a line that wouldn't fit before the next one goes at the next faster pulse
        while n * slot > nxt - start - BREATH and slot / 2 in usable:
            slot /= 2
        idx = len(phrases)
        beat = start
        for w, ns in zip(ws, sylls[k]):
            for j in range(ns):
                melody.append(ScoreNote(beat=beat, length=slot, pitch=pitch, velocity=92 if beat % meter == 0 else 86,
                                        phrase=idx, src_start=ln.start, src_end=ln.end, src_pitch=pitch,
                                        word=w if j == 0 else ""))
                beat += slot
        # the last word is drawn out to the bar line (or up to the next line)
        bar_end = math.ceil((beat - 1e-6) / meter) * meter
        room = min(bar_end, nxt - BREATH if nxt != math.inf else bar_end) - beat
        melody[-1].length += max(0.0, room)
        end = melody[-1].beat + melody[-1].length
        phrases.append(Phrase(index=idx, start_beat=start, end_beat=end, role=roles[k], text=" ".join(ws), line=i))
        cursor = end + slot

    last = max(n.beat + n.length for n in melody)
    total = (math.ceil(last / meter) + opts.outro_bars) * meter
    third = 4 if is_major else 3
    chords = [(float(b), [48 + tonic % 12, 48 + (tonic + third) % 12, 48 + (tonic + 7) % 12]) for b in range(0, total, meter)]
    return Shanty(
        style=style,
        mode=resolve_mode(opts.mode, is_major, analysis.notes, tonic),
        tonic=tonic,
        bpm=bpm,
        beats_per_bar=meter,
        subdivision=2,
        lead_in_beats=float(min(n.beat for n in melody)),
        melody=melody,
        phrases=phrases,
        chords=chords,
        total_beats=float(total),
        time_map=build_time_map(grid, lambda x: x * fold, shift, phase, bpm, analysis.duration, 1.0),
        is_major=is_major,
        band="waltz" if meter == 3 else band_for_style("4/4", is_major),
        cadenced=True,
    )
