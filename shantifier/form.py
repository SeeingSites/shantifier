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
* A shantyman line longer than four bars is split at the word nearest its
  middle (again, until every part is four bars or less) into short calls.
* After each shantyman call that is not followed by the crew, the crew
  answers with the same short refrain ("Roll, boys, roll and go!"), so the song
  trades call and response the whole way through. The shantyman's next
  pickup may cut the refrain's last note short, as singers overlap.
* The hook is sung to the same tune and chords every time it comes back,
  with its own words when they fit the same notes.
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
# stressed STRONG STRONG STRONG weak STRONG, so any of them fits the tune.
# A song uses one of them (``refrain``) every time, as a shanty does. ("Way,
# hey" is the classic, but the voice can't make "way" and "hey" carry over a
# band: a speech recognizer hears other words. "Roll, boys, roll and go!",
# the answer of the old shanty "Sally Brown", comes through best: about four
# words in five; "Heave ho" loses its soft h and is heard as "Eve".)
CREW_TAGS = ["Roll, boys, roll and go!", "Heave ho, and away!", "Haul, boys, and away!", "Pull, boys, pull away!"]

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


def shape(shanty: Shanty, is_major: bool, tags: bool = True, refrain: str = CREW_TAGS[0]) -> Shanty:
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
        notes = _give_tune(_tidy(by_phrase[p.index], bpb, step, max_hold), s.tonic, scale, p.role)
        if p.role == "response" and p.text:
            for text, tune in hooks:
                if similar(text, p.text) >= 0.75:
                    sung = _rewords(tune, notes)
                    if sung is not None:
                        notes = sung  # the hook, sung the same way
                        break
            else:
                hooks.append((p.text, [replace(n) for n in notes]))
        todo = [(p, notes)]
        while todo:  # split long calls until every part is four bars or less
            q, ns = todo.pop(0)
            parts = _split_call(q, ns, bpb) if tags and q.role == "call" and _span(ns) > 4 * bpb else [(q, ns)]
            if len(parts) == 1:
                lines.append(parts[0])
            else:
                todo[:0] = parts

    # 2. Pack them, with crew answers after shantyman lines.
    melody: list[ScoreNote] = []
    new_phrases: list[Phrase] = []
    blocks: list[tuple[int, int, str]] = []  # (first bar, bars, kind) for harmony
    # The bar where the first line's downbeat goes: where the plan put the
    # first sung note (after the intro), whenever the song starts singing.
    cursor = max(1, int(math.floor(min(n.beat for n in s.melody) / bpb + 0.5)))

    def add_tag(bar: int) -> int:
        idx = len(new_phrases)
        text = refrain
        notes = tag_notes(text, s.style, s.tonic, scale, center, idx, bar * bpb)
        melody.extend(notes)
        end = bar * bpb + _TAG_BARS.get(s.style, 2) * bpb
        new_phrases.append(Phrase(index=idx, start_beat=notes[0].beat, end_beat=end, role="response", text=text))
        blocks.append((bar, _TAG_BARS.get(s.style, 2), "tag"))
        return bar + _TAG_BARS.get(s.style, 2)

    prev_end = cursor * bpb - bpb / 2  # a pickup may start in the last intro bar
    answered = False
    paired = False
    for k, (p, notes) in enumerate(lines):
        first = min(n.beat for n in notes)  # negative for a pickup
        # The previous line's last note may be cut short (to two eighths) so a
        # pickup can come in over it, instead of waiting a whole bar.
        held = melody[-1] if melody else None
        slack = max(0.0, held.length - 2 * step) if held is not None else 0.0
        bar = cursor
        while bar * bpb + first < prev_end - slack - 1e-6:
            bar += 1
        if held is not None and bar * bpb + first < held.beat + held.length:
            held.length = bar * bpb + first - held.beat
            new_phrases[-1].end_beat = min(new_phrases[-1].end_beat, bar * bpb + first)
        idx = len(new_phrases)
        placed = [replace(n, beat=n.beat + bar * bpb, phrase=idx) for n in notes]
        melody.extend(placed)
        last = max(n.beat + n.length for n in placed)
        # A last note that spills up to half a bar over a bar line is cut back
        # to the bar line (keeping two eighths), so the answer comes in on time.
        tail = placed[-1]
        spill = last - math.floor(last / bpb + 1e-6) * bpb
        if 1e-6 < spill <= bpb / 2 and tail.beat + tail.length == last and tail.length - spill >= 2 * step:
            tail.length -= spill
            last -= spill
        line_bars = max(1, int(math.ceil((last - 1e-6) / bpb)) - bar)
        new_phrases.append(
            Phrase(index=idx, start_beat=placed[0].beat, end_beat=last, role=p.role, text=p.text, line=p.line)
        )
        nxt = lines[k + 1][0].role if k + 1 < len(lines) else None
        answer = tags and p.role == "call" and nxt != "response"
        # Fast, wordy songs have many short lines: two short calls (a bar of
        # 4/4 or two of 6/8 each) share one answer, as "call, call, answer",
        # instead of the crew answering every half-line.
        if answer and nxt == "call" and not paired and (last - placed[0].beat) <= 4 + 1e-6:
            nxt_notes = lines[k + 1][1]
            if _span(nxt_notes) <= 4 + 1e-6:
                answer = False
                paired = True
        elif answer:
            paired = False
        blocks.append((bar, line_bars, "line"))
        used = line_bars
        prev_end = last
        if answer:
            prev_end = add_tag(bar + line_bars) * bpb - 1e-6
            used += _TAG_BARS.get(s.style, 2)
        # In 6/8 a line (with its answer) takes two or four bars, or an even
        # number; a 4/4 bar is long enough to need no rounding.
        if bpb < 4:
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
    s.lead_in_beats = float(min(n.beat for n in melody))
    s.total_beats = float(total_bars * bpb)
    s.chords = _harmonize(s, melody, blocks, total_bars, is_major)
    s.time_map = []  # the original timeline no longer applies
    for nt in s.melody:
        on_beat = abs(nt.beat - round(nt.beat)) < 1e-6
        on_bar = on_beat and int(round(nt.beat)) % bpb == 0
        role = s.phrases[nt.phrase].role
        nt.velocity = 84 + (14 if on_bar else 7 if on_beat else 0) + (8 if role == "response" else 0)
    return s


def _span(notes: list[ScoreNote]) -> float:
    return max(n.beat + n.length for n in notes) - min(n.beat for n in notes)


_LINKS = set(
    "a an the of to for in on at by with from and or but nor so as if than that who's whose who which "
    "my your his her its our their i i'm i've i'd you you're we they he she it's is are was were be been "
    "am do does did have has had will would can could should must not no".split()
)


def _split_call(p: Phrase, notes: list[ScoreNote], bpb: int) -> list[tuple[Phrase, list[ScoreNote]]]:
    """Split a long shantyman line at the word start nearest its middle."""
    starts = [i for i, n in enumerate(notes) if n.word and i > 0]
    if not starts:
        return [(p, notes)]
    mid = (notes[0].beat + notes[-1].beat + notes[-1].length) / 2
    # Prefer a word that follows a rest, then the one nearest the middle, and
    # never leave a small word ("of", "a", "the") hanging at the end of a call.
    def cost(i: int) -> float:
        rest = notes[i].beat - (notes[i - 1].beat + notes[i - 1].length)
        prev = next((n.word for n in reversed(notes[:i]) if n.word), "")
        hanging = prev.lower() in _LINKS
        return abs(notes[i].beat - mid) - min(rest, 1.0) + 4.0 * hanging

    i = min(starts, key=cost)
    a, b = notes[:i], [replace(n) for n in notes[i:]]
    anchor = round(b[0].beat / bpb) * bpb  # the second half gets its own bar line
    for n in b:
        n.beat -= anchor
    words = lambda ns: " ".join(n.word for n in ns if n.word)  # noqa: E731
    return [(replace(p, text=words(a)), a), (replace(p, text=words(b)), b)]


def _rewords(tune: list[ScoreNote], notes: list[ScoreNote]) -> list[ScoreNote] | None:
    """The hook's notes with this line's words, if they fit syllable for syllable."""
    syl = lambda w: sum(max(1, count_syllables(x)) for x in w.split())  # noqa: E731
    old = [n.word for n in tune if n.word]
    new = [n.word for n in notes if n.word]
    if len(old) != len(new) or any(syl(x) != syl(y) for x, y in zip(old, new)):
        return None
    it = iter(new)
    return [replace(n, word=next(it)) if n.word else replace(n) for n in tune]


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
    # A sung word needs at least an eighth (a sixteenth swallows it): take
    # the time from a long next note, or push the rest of the line on.
    for i, a in enumerate(ns):
        if not a.word or a.length >= step - 1e-6:
            continue
        d = step - a.length
        a.length = step
        if i + 1 < len(ns) and ns[i + 1].length - d >= step - 1e-6:
            ns[i + 1].beat += d
            ns[i + 1].length -= d
        else:
            for n in ns[i + 1 :]:
                n.beat += d
    # Pop singers anticipate the beat (start a word an eighth early and hold
    # it across); a shanty lands its words on the beat. Move such notes onto
    # the beat and let the note before hold on to fill the gap.
    for i, n in enumerate(ns):
        nxt = math.ceil(n.beat - 1e-6)
        early = nxt - n.beat
        if early < 1e-6 or early > step + 1e-6 or n.beat + n.length < nxt + step / 2 - 1e-6:
            continue
        if n.length - early < step - 1e-6:
            continue
        if i > 0 and abs(ns[i - 1].beat + ns[i - 1].length - n.beat) < 1e-6:
            ns[i - 1].length = min(max_hold, ns[i - 1].length + early)
        n.beat += early
        n.length -= early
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


def _degree_pitch(home: int, scale: tuple[int, ...], d: int) -> int:
    return home + 12 * (d // 7) + scale[d % 7]


def _give_tune(notes: list[ScoreNote], tonic: int, scale: tuple[int, ...], role: str) -> list[ScoreNote]:
    """A shanty tune for a line the song only chants.

    Rapped or spoken lines (and some pop lines) sit on one or two notes; a
    shanty line climbs and falls. A line of five or more notes on two
    pitches or fewer gets a new tune with the same rhythm and words: it
    starts on the home chord (from the fifth below when it starts with a
    pickup), climbs to the fifth by two-thirds of the way, and comes down to
    the second (the crew's refrain then lands home) or, for a crew line, to
    home itself. Beats get chord tones, the notes between step. Other lines
    keep their tune; only runs of four or more notes on one pitch are broken
    up, every other note moving to the next chord tone up.
    """
    if len(notes) < 3:
        return notes
    pitches = [n.pitch for n in notes]
    runs, r = [], 1
    for a, b in zip(pitches, pitches[1:]):
        r = r + 1 if a == b else 1
        runs.append(r)
    flat = len(set(pitches)) <= 2 and len(notes) >= 5
    if not flat and max(runs, default=1) < 4:
        return notes
    med = sorted(pitches)[len(pitches) // 2]
    home = tonic + 12 * round((med - 3 - tonic) / 12)
    out = [replace(n) for n in notes]
    if not flat:
        run = 1
        for k in range(1, len(out)):
            run = run + 1 if pitches[k] == pitches[k - 1] else 1
            if run >= 3 and run % 2 == 1:
                # the next chord tone up: two scale steps
                deg = min(range(-14, 22), key=lambda d: abs(_degree_pitch(home, scale, d) - pitches[k]))
                out[k].pitch = _degree_pitch(home, scale, deg + 2)
        return out
    n = len(out)
    end = 1 if role == "call" else 0
    pickup = out[0].beat < -1e-6
    start = -3 if pickup else 0
    prev = None
    same = 0
    for k, nt in enumerate(out):
        t = k / (n - 1)
        if t <= 0.65:
            target = start + (4 - start) * (t / 0.65)
        else:
            target = 4 + (end - 4) * ((t - 0.65) / 0.35)
        on_beat = abs(nt.beat - round(nt.beat)) < 1e-6
        if k == 0 or k == n - 1:
            d = start if k == 0 else end
        elif on_beat:
            d = min((-3, 0, 2, 4, 7), key=lambda c: (abs(c - target), c))
        else:
            d = prev + (1 if target > prev + 0.5 else -1 if target < prev - 0.5 else 0)
        if d == prev:
            same += 1
            if same >= 2:
                d = prev + (1 if target >= prev else -1)
                same = 0
        else:
            same = 0
        nt.pitch = _degree_pitch(home, scale, d)
        prev = d
    return out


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
    """Chords from the mode, chosen to fit the tune and to keep moving.

    One chord per two bars of 6/8 (four beats), one per bar of 4/4. A shanty
    band changes chord even when the source song sat on one (I-IV-V, or
    i-VII and i-v in the minor modes), so a chord held longer than two
    changes in a row costs a little more each time. The crew's refrain is a
    cadence: the dominant under "Roll, boys", home under "roll and go".
    """
    bpb = s.beats_per_bar
    cands = chord_set(s.mode, is_major)
    home = cands[0]
    dominant = next((c for c in cands if c[0] in ("V", "v")), None)
    per_bar = [[0.0] * 12 for _ in range(total_bars)]
    for n in melody:
        for bar in range(int(n.beat // bpb), int(math.ceil((n.beat + n.length) / bpb))):
            if 0 <= bar < total_bars:
                ov = min((bar + 1) * bpb, n.beat + n.length) - max(bar * bpb, n.beat)
                if ov > 0:
                    w = ov * (1.5 if abs(n.beat - bar * bpb) < 1e-6 else 1.0)
                    per_bar[bar][n.pitch % 12] += w
    names = [home] * total_bars
    step = 2 if bpb < 4 else 1
    prev, run = home[0], 0
    for first, n_bars, kind in blocks:
        if kind == "tag":
            if dominant is not None and n_bars >= 2 and first < total_bars:
                names[first] = dominant
            prev, run = home[0], 1
            continue
        for b in range(first, min(total_bars, first + n_bars), step):
            span = range(b, min(first + n_bars, b + step, total_bars))
            mel = [sum(per_bar[x][pc] for x in span) for pc in range(12)]
            tot = sum(mel) + 1e-9
            best = None
            for name, iv in cands:
                pcs = {(s.tonic + i) % 12 for i in iv}
                fit = sum(mel[pc] for pc in pcs) / tot
                clash = sum(mel[pc] for pc in range(12) if pc not in pcs) / tot
                score = fit - 0.5 * clash + (0.12 if name in ("i", "I") else 0.0)
                if name == prev:
                    score += 0.05 - 0.15 * max(0, run - 1)
                if name in ("IV", "iv", "v", "V", "VII"):
                    score += 0.03
                if best is None or score > best[0]:
                    best = (score, name, iv)
            for x in span:
                names[x] = (best[1], best[2])
            run = run + 1 if best[1] == prev else 1
            prev = best[1]
    return [(float(bar * bpb), voice_chord(s.tonic, iv)) for bar, (_, iv) in enumerate(names)]


__all__ = ["CREW_TAGS", "MODE_CHORDS", "shape", "tag_notes"]
