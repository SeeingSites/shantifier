"""Stage 5b: give the plan a shanty's form.

:func:`shantifier.transform.build_shanty` keeps every line where the song
sang it, so the phrasing is still the original's: lines start anywhere in the
bar, words are held through the singer's pauses, and the hook comes back a
little different each time. That sounds like a pop song over a jig. This pass
rebuilds the timeline the way a shanty is sung:

* Every line starts on a bar line (a short pickup stays a pickup), and lines
  are packed one after another in whole bars, two or four at a time, with no
  long pauses inside them.
* No syllable is held longer than a bar; a held note becomes note plus rest.
  Words the singer rushed get at least an eighth note per syllable.
* After each shantyman line that is not followed by the crew, the crew
  answers with a short refrain ("Heave ho, and away!"), so the song trades
  call and response the whole way through.
* The hook is sung to the same tune and chords every time it comes back.
* Chords are re-picked from the mode two bars at a time, so they move at a
  shanty's pace and fit the tune.
* The song ends with the crew's refrain on the home chord.

Only the voice-synth backends use this. Re-timing the original singer
(``--vocals retime``) needs the original timeline, so it keeps the plain plan.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace

from .lyrics import similar
from .transform import MODE_CHORDS, chord_set, count_syllables, voice_chord
from .types import Phrase, ScoreNote, Shanty

# Crew answers in the spirit of work songs: generic calls ("haul away",
# "heave ho"), not lines from any particular shanty. Five syllables each,
# stressed STRONG STRONG STRONG weak STRONG, so they share one tune. ("Way,
# hey" is the classic, but the voice can't make "way" and "hey" carry over a
# band: a speech recognizer hears other words. These come through.)
CREW_TAGS = ["Heave ho, and away!", "Haul, boys, and away!", "Roll, boys, roll and go!", "Pull, boys, pull away!"]

# (beat, length, scale degree index) per syllable, per style. Degree index:
# 0 = tonic, 2 = third, 4 = fifth, 1 = second (of the mode's scale).
_TAG_TUNE = {
    "6/8": [(0.0, 1.0, 4), (1.0, 1.0, 4), (2.0, 2 / 3, 2), (2 + 2 / 3, 1 / 3, 1), (3.0, 1.0, 0)],
    "4/4": [(0.0, 1.0, 4), (1.0, 1.0, 4), (2.0, 0.5, 2), (2.5, 0.5, 1), (3.0, 1.0, 0)],
    "3/4": [(0.0, 1.0, 4), (1.0, 1.0, 4), (2.0, 0.5, 2), (2.5, 0.5, 1), (3.0, 3.0, 0)],
}
_TAG_BARS = {"6/8": 2, "4/4": 1, "3/4": 2}

SCALES = {
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "aeolian": (0, 2, 3, 5, 7, 8, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "major": (0, 2, 4, 5, 7, 9, 11),
}


def _scale(shanty: Shanty, is_major: bool) -> tuple[int, ...]:
    if shanty.mode == "keep":
        return SCALES["major" if is_major else "aeolian"]
    return SCALES[shanty.mode]


def shape(shanty: Shanty, is_major: bool, tags: bool = True) -> Shanty:
    """Return a copy of ``shanty`` laid out in shanty form (see module doc)."""
    s = deepcopy(shanty)
    bpb = s.beats_per_bar
    step = 1.0 / s.subdivision
    max_hold = 2.0  # beats: a bar of 6/8, half a bar of 4/4
    scale = _scale(s, is_major)
    by_phrase: dict[int, list[ScoreNote]] = {}
    for n in sorted(s.melody, key=lambda n: n.beat):
        by_phrase.setdefault(n.phrase, []).append(n)
    phrases = sorted((p for p in s.phrases if p.index in by_phrase), key=lambda p: p.start_beat)
    if not phrases:
        return s
    center = sorted(n.pitch for n in s.melody)[len(s.melody) // 2]

    # 1. Tidy each line on its own (beats relative to the line's anchor bar).
    lines: list[tuple[Phrase, list[ScoreNote]]] = []
    hooks: list[tuple[str, list[ScoreNote]]] = []
    for p in phrases:
        notes = _tidy(by_phrase[p.index], bpb, step, max_hold)
        if p.role == "response" and p.text:
            for text, tune in hooks:
                if similar(text, p.text) >= 0.75:
                    notes = [replace(n) for n in tune]  # the hook, sung the same way
                    break
            else:
                hooks.append((p.text, [replace(n) for n in notes]))
        lines.append((p, notes))

    # 2. Pack them, with crew answers after shantyman lines.
    melody: list[ScoreNote] = []
    new_phrases: list[Phrase] = []
    blocks: list[tuple[int, int, str]] = []  # (first bar, bars, kind) for harmony
    cursor = int(math.ceil(s.lead_in_beats / bpb - 1e-6))  # bar where the first line's downbeat goes
    tag_i = 0

    def add_tag(bar: int) -> int:
        nonlocal tag_i
        idx = len(new_phrases)
        text = CREW_TAGS[tag_i % len(CREW_TAGS)]
        tag_i += 1
        notes = tag_notes(text, s.style, s.tonic, scale, center, idx, bar * bpb)
        melody.extend(notes)
        end = bar * bpb + _TAG_BARS.get(s.style, 2) * bpb
        new_phrases.append(Phrase(index=idx, start_beat=notes[0].beat, end_beat=end, role="response", text=text))
        blocks.append((bar, _TAG_BARS.get(s.style, 2), "tag"))
        return bar + _TAG_BARS.get(s.style, 2)

    prev_end = cursor * bpb - bpb / 2  # a pickup may start in the last intro bar
    answered = False
    for k, (p, notes) in enumerate(lines):
        first = min(n.beat for n in notes)  # negative for a pickup
        bar = cursor
        while bar * bpb + first < prev_end - 1e-6:
            bar += 1
        idx = len(new_phrases)
        placed = [replace(n, beat=n.beat + bar * bpb, phrase=idx) for n in notes]
        melody.extend(placed)
        last = max(n.beat + n.length for n in placed)
        line_bars = max(1, int(math.ceil((last - 1e-6) / bpb)) - bar)
        new_phrases.append(
            Phrase(index=idx, start_beat=placed[0].beat, end_beat=last, role=p.role, text=p.text, line=p.line)
        )
        nxt = lines[k + 1][0].role if k + 1 < len(lines) else None
        answer = tags and p.role == "call" and nxt != "response"
        blocks.append((bar, line_bars, "line"))
        used = line_bars
        prev_end = last
        if answer:
            prev_end = add_tag(bar + line_bars) * bpb - 1e-6
            used += _TAG_BARS.get(s.style, 2)
        # A line (with its answer) takes two or four bars, or an even number.
        used = 2 if used <= 2 else 4 if used <= 4 else 2 * int(math.ceil(used / 2))
        cursor = bar + used
        answered = answer
    if tags and not answered:
        # Finish on the crew's refrain over the home chord.
        bar = max(cursor, int(math.ceil((prev_end - 1e-6) / bpb)))
        cursor = add_tag(bar)
    end_bar = max(cursor, int(math.ceil(max(n.beat + n.length for n in melody) / bpb - 1e-6)))
    total_bars = end_bar + 2  # a held last chord and the final stomp

    s.melody = melody
    s.phrases = new_phrases
    s.total_beats = float(total_bars * bpb)
    s.chords = _harmonize(s, melody, blocks, total_bars, is_major)
    s.time_map = []  # the original timeline no longer applies
    for nt in s.melody:
        on_beat = abs(nt.beat - round(nt.beat)) < 1e-6
        on_bar = on_beat and int(round(nt.beat)) % bpb == 0
        role = s.phrases[nt.phrase].role
        nt.velocity = 84 + (14 if on_bar else 7 if on_beat else 0) + (8 if role == "response" else 0)
    return s


def _tidy(notes: list[ScoreNote], bpb: int, step: float, max_hold: float) -> list[ScoreNote]:
    """One line's notes, cleaned up, with beats relative to its anchor bar line."""
    ns = [replace(n) for n in sorted(notes, key=lambda n: n.beat)]
    # Give every syllable at least an eighth: split notes that carry several
    # words (or a word's several syllables) and push the rest of the line on.
    out: list[ScoreNote] = []
    shift = 0.0
    for n in ns:
        n.beat += shift
        syl = sum(count_syllables(w) for w in (n.word or "").split()) if n.word else 1
        syl = max(1, syl)
        if n.word and syl > 1:
            need = syl * step
            if n.length < need - 1e-6:
                extra = math.ceil((need - n.length) / step - 1e-6) * step
                shift += extra
                n.length += extra
            if len(n.word.split()) == 1:
                out.append(n)  # the singer spreads its syllables over the note
                continue
            # One note per word, so each word starts on its own eighth.
            words = n.word.split()
            each = [max(1, count_syllables(w)) for w in words]
            t = n.beat
            for j, (w, c) in enumerate(zip(words, each)):
                length = c * step if j < len(words) - 1 else n.beat + n.length - t
                out.append(replace(n, beat=t, length=length, word=w))
                t += length
            continue
        out.append(n)
    ns = out
    # Snap back onto the grid (splitting can leave odd lengths) and cap holds.
    for n in ns:
        n.beat = round(n.beat / (step / 2)) * (step / 2)
        n.length = max(step / 2, min(n.length, max_hold))
    for a, b in zip(ns, ns[1:]):
        a.length = max(step / 2, min(a.length, b.beat - a.beat))
    # Close pauses longer than a bar inside the line.
    for i in range(1, len(ns)):
        gap = ns[i].beat - (ns[i - 1].beat + ns[i - 1].length)
        if gap > bpb:
            cut = math.floor((gap - step) / bpb) * bpb
            for n in ns[i:]:
                n.beat -= cut
    # Anchor on the nearest bar line to the first note: up to half a bar
    # before it is a pickup, up to half a bar after it is a late start.
    first = ns[0].beat
    anchor = math.floor(first / bpb + 0.5) * bpb
    for n in ns:
        n.beat -= anchor
    return ns


def tag_notes(text: str, style: str, tonic: int, scale: tuple[int, ...], center: int, phrase: int, at: float):
    """The crew's refrain as notes: five syllables falling from the fifth to the tonic."""
    tune = _TAG_TUNE.get(style, _TAG_TUNE["6/8"])
    words = [w.strip(",!.") for w in text.split()]
    sylls: list[str] = []
    for w in words:
        c = max(1, count_syllables(w))
        sylls.append(w)
        sylls.extend([""] * (c - 1))
    sylls = (sylls + [""] * len(tune))[: len(tune)]
    # Tonic in the octave that puts the refrain around the tune's middle.
    home = tonic + 12 * round((center - 3 - tonic) / 12)
    out = []
    for (beat, length, deg), word in zip(tune, sylls):
        out.append(
            ScoreNote(
                beat=at + beat,
                length=length,
                pitch=home + scale[deg],
                velocity=96,
                phrase=phrase,
                src_pitch=home + scale[deg],
                word=word,
            )
        )
    return out


def _harmonize(s: Shanty, melody: list[ScoreNote], blocks, total_bars: int, is_major: bool):
    """Chords from the mode, two bars at a time, chosen to fit the tune."""
    bpb = s.beats_per_bar
    cands = chord_set(s.mode, is_major)
    home = cands[0]
    per_bar = [[0.0] * 12 for _ in range(total_bars)]
    for n in melody:
        for bar in range(int(n.beat // bpb), int(math.ceil((n.beat + n.length) / bpb))):
            if 0 <= bar < total_bars:
                ov = min((bar + 1) * bpb, n.beat + n.length) - max(bar * bpb, n.beat)
                if ov > 0:
                    w = ov * (1.5 if abs(n.beat - bar * bpb) < 1e-6 else 1.0)
                    per_bar[bar][n.pitch % 12] += w
    names = [home] * total_bars
    prev = home[0]
    for first, n_bars, kind in blocks:
        if kind == "tag":
            continue  # the refrain sits on the home chord
        for b in range(first, min(total_bars, first + n_bars), 2):
            span = range(b, min(first + n_bars, b + 2, total_bars))
            mel = [sum(per_bar[x][pc] for x in span) for pc in range(12)]
            tot = sum(mel) + 1e-9
            best = None
            for name, iv in cands:
                pcs = {(s.tonic + i) % 12 for i in iv}
                fit = sum(mel[pc] for pc in pcs) / tot
                clash = sum(mel[pc] for pc in range(12) if pc not in pcs) / tot
                score = fit - 0.5 * clash + (0.12 if name in ("i", "I") else 0.0) + (0.05 if name == prev else 0.0)
                if name in ("IV", "iv", "v", "V", "VII"):
                    score += 0.03
                if best is None or score > best[0]:
                    best = (score, name, iv)
            for x in span:
                names[x] = (best[1], best[2])
            prev = best[1]
    # Lines end on the home chord when the tune lands there.
    return [(float(bar * bpb), voice_chord(s.tonic, iv)) for bar, (_, iv) in enumerate(names)]


__all__ = ["CREW_TAGS", "MODE_CHORDS", "shape", "tag_notes"]
