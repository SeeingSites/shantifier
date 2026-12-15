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
  answers with the same short refrain taken from the song itself: the last
  few words of its hook (the line it repeats most), sung to the hook's own
  notes, so the song trades call and response the whole way through and the
  answer is still the song. The shantyman's next pickup may cut the
  refrain's last note short, as singers overlap.
* The hook is sung to the same tune and chords every time it comes back,
  with its own words when they fit the same notes.
* Chords are re-picked from the mode two bars at a time, so they move at a
  shanty's pace and fit the tune.
* The tune is the song's own: lines keep their notes (moved into the mode
  and onto the beat); only a line the song chants on one or two notes is
  given a shanty tune.
* The song ends with the crew's refrain on the home chord.

Only the voice-synth backends use this. Re-timing the original singer
(``--vocals retime``) needs the original timeline, so it keeps the plain plan.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace

from .lyrics import hook_index, similar
from .transform import MODE_CHORDS, chord_set, count_syllables, voice_chord
from .types import Phrase, ScoreNote, Shanty
from .util import log

# The crew's answer fits in two bars: up to nine
# syllables, the last held to the end.
_MAX_ANSWER = 9
SOLO_SECONDS = 10.0
_TAG_BARS = {"6/8": 2, "4/4": 2, "3/4": 2}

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


DENSE = 0.8  # syllables per eighth past which a song counts as wordy (rap)
MIN_SYLLABLE_SECONDS = 0.13  # a sixteenth shorter than this is too fast to say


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

    # A wordy song (rap) sings more syllables than there are eighths: there a
    # syllable may take a sixteenth, as long as that is still sayable, and
    # the shantyman sings longer before the crew answers. Otherwise the shanty
    # came out two or three times the song's length.
    rate = _syllables_per_step(by_phrase, step)
    dense = rate > DENSE
    syl_step = step / 2 if dense and (step / 2) * 60.0 / s.bpm >= MIN_SYLLABLE_SECONDS else step
    if dense:
        log(f"A wordy song ({rate:.1f} syllables an eighth): longer calls between the crew's answers")

    # 1. Tidy each line on its own (beats relative to the line's anchor bar).
    # A line split into two calls is one lyric line: ``more`` marks every
    # part but its last, so no answer comes between them.
    lines: list[tuple[Phrase, list[ScoreNote], bool]] = []
    hooks: list[tuple[str, list[ScoreNote]]] = []
    tidied: list[list[ScoreNote]] = []
    for p in phrases:
        notes = _despike(_tidy(by_phrase[p.index], bpb, step, max_hold, syl_step), s.tonic, scale)
        notes = _give_tune(notes, s.tonic, scale, p.role)
        if p.role == "response" and p.text:
            for text, tune in hooks:
                if similar(text, p.text) >= 0.75:
                    sung = _rewords(tune, notes)
                    if sung is not None:
                        notes = sung  # the hook, sung the same way
                        break
            else:
                hooks.append((p.text, [replace(n) for n in notes]))
        tidied.append(notes)  # as it is sung: a repeat of the hook takes the hook's tune
        parts: list[tuple[Phrase, list[ScoreNote]]] = []
        todo = [(p, notes)]
        while todo:  # split long calls (at a breath) until every part is four bars or less
            q, ns = todo.pop(0)
            split = _split_call(q, ns, bpb, step) if tags and q.role == "call" and _span(ns) > 4 * bpb else [(q, ns)]
            if len(split) == 1:
                parts.append(split[0])
            else:
                todo[:0] = split
        lines.extend((q, ns, j < len(parts) - 1) for j, (q, ns) in enumerate(parts))

    # The crew's answer: the end of the song's hook, to the hook's own notes
    # and rhythm. A song that repeats no line has no hook: the crew echoes the
    # end of the shantyman's line instead.
    hook = hook_index([p.text for p in phrases])
    fixed = _answer(tidied[hook], phrases[hook].text, step) if hook >= 0 else None
    if fixed is None and tags:
        # No line comes back whole, but a shanty's crew sings one refrain the
        # whole way through: the end of the line that shares the most words
        # with the others ("when we get scared to live" / "...to love"), else
        # the song's first line, which is often its title.
        fixed = _refrain(phrases, tidied, step)

    # 2. Pack them, with crew answers after pairs of shantyman lines.
    melody: list[ScoreNote] = []
    new_phrases: list[Phrase] = []
    blocks: list[tuple[int, int, str]] = []  # (first bar, bars, kind) for harmony
    # The bar where the first line's downbeat goes: where the plan put the
    # first sung note (after the intro), whenever the song starts singing.
    cursor = max(1, int(math.floor(min(n.beat for n in s.melody) / bpb + 0.5)))
    tag_bars = _TAG_BARS.get(s.style, 2)
    # Four bars of 6/8 (two of 4/4): calls and their answer fill whole
    # four-bar phrases, so the answer comes back at a steady distance.
    unit = 4 if bpb < 4 else 2
    grid = 0.5 if bpb == 4 else 1  # where a line may start, in bars
    if dense and bpb == 4:
        grid = 0.25  # a rapper comes straight back in, on the next beat

    def add_tag(bar: int, answer) -> int:
        idx = len(new_phrases)
        text = " ".join(w for w, *_ in answer if w)
        notes = tag_notes(answer, s.style, s.tonic, scale, idx, bar * bpb, step)
        melody.extend(notes)
        end = bar * bpb + tag_bars * bpb
        new_phrases.append(
            Phrase(index=idx, start_beat=notes[0].beat, end_beat=end, role="response", text=text, refrain=True)
        )
        blocks.append((bar, tag_bars, "tag"))
        return bar + tag_bars

    def even(bars: int) -> int:
        return 2 * int(math.ceil(bars / 2)) if bpb < 4 else bars

    prev_end = cursor * bpb - bpb / 2  # a pickup may start in the last intro bar
    answered = False
    block = cursor  # first bar of the current call-and-answer phrase
    calls = 0  # whole lyric lines the shantyman has sung since the last answer
    sung: list[ScoreNote] = []  # the current lyric line's notes so far
    sung_text: list[str] = []
    last_call: tuple[list[ScoreNote], str] | None = None
    for k, (p, notes, more) in enumerate(lines):
        first = min(n.beat for n in notes)  # negative for a pickup
        # The previous line's last note may be cut short (to two eighths) so a
        # pickup can come in over it, instead of waiting a whole bar.
        held = melody[-1] if melody else None
        slack = max(0.0, held.length - 2 * step) if held is not None else 0.0
        # In 4/4 a line may come in on the third beat, half a bar after the
        # last one ended, instead of always waiting for the next bar line.
        bar = cursor
        while bar * bpb + first < prev_end - slack - 1e-6:
            bar += grid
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
        first_bar = int(math.floor(bar + 1e-6))
        new_phrases.append(
            Phrase(index=idx, start_beat=placed[0].beat, end_beat=last, role=p.role, text=p.text, line=p.line)
        )
        blocks.append((first_bar, max(1, int(math.ceil((last - 1e-6) / bpb)) - first_bar), "line"))
        prev_end = last
        cursor = max(bar + grid, math.ceil((last - 1e-6) / (grid * bpb)) * grid)
        answered = False
        sung += placed
        sung_text.append(p.text)
        if more:
            continue  # the rest of this lyric line comes next
        whole, whole_text = sung, " ".join(t for t in sung_text if t)
        sung, sung_text = [], []
        nxt = lines[k + 1][0].role if k + 1 < len(lines) else None
        if p.role == "response":
            cursor = block + even(math.ceil(cursor - block - 1e-6))
            block, calls = cursor, 0
            continue
        calls += 1
        last_call = (whole, whole_text)
        # The crew answers every second line (a couplet), or a line of four
        # bars or more, or the last line; never just before the chorus comes
        # in, and never while the sentence runs on into the next line.
        long_line = cursor - block >= (unit if bpb < 4 else 3)
        # The crew never breaks into a sentence (only a runaway one, past
        # sixteen bars, as a last resort)...
        # A shantyman sings alone for ten seconds or so before the crew comes
        # back in; past that the crew answers at the next line's end.
        alone = (cursor - block) * bpb * 60.0 / s.bpm
        # "maybe you hate me | but you..." is one thought: a short line isn't
        # answered just before the "but" that finishes it.
        short_but = (
            nxt == "call"
            and len(whole_text.split()) <= 5
            and _first_word(lines[k + 1][0].text) in _CLAUSES
            and whole_text.rstrip()[-1:] not in ".!?;:"
        )
        go_on = (
            nxt is not None
            and cursor - block < 4 * unit
            and alone < SOLO_SECONDS
            and (_continues(whole, lines[k + 1][1], lines[k + 1][0].text) or short_but)
        )
        # Look ahead: if the next sentence would carry the shantyman past those
        # eight bars, the crew answers now, at this sentence's end, rather
        # than breaking into the next one.
        # Likewise inside a sentence too long to finish in those bars: the
        # crew comes in where a new clause starts ("...somebody's suit |
        # because there's no risk"), not wherever the eight bars run out.
        worded = len(whole_text.split()) >= 3
        ahead = cursor - block + (_sentence_bars(lines, k + 1, bpb) if nxt == "call" else 0)
        if go_on and not short_but and worded and ahead > 2 * unit and _first_word(lines[k + 1][0].text) in _CLAUSES:
            go_on = False
        crowded = not go_on and worded and nxt == "call" and ahead > 2 * unit
        if not (tags and nxt != "response" and not go_on and (calls >= 2 and (not dense or cursor - block >= 2 * unit) or long_line or nxt is None or crowded)):
            if nxt == "response" or not tags:
                cursor = block + even(math.ceil(cursor - block - 1e-6))
                block, calls = cursor, 0
            continue
        answer = fixed or _answer(whole, whole_text, step)
        if answer is None:
            continue
        whole_bar = int(math.ceil(cursor - 1e-6))  # the answer starts on a bar line
        end = block + unit * int(math.ceil((whole_bar + tag_bars - block) / unit))
        if end - (whole_bar + tag_bars) > 1:
            end = block + even(whole_bar + tag_bars - block)  # don't leave the crew waiting two bars
        at = end - tag_bars
        # Fill the wait for the answer by holding the line's last note on
        # (up to a bar); any rest of it is the band's.
        gap = at * bpb - (tail.beat + tail.length)
        if gap > 1e-6 and tail is melody[-1]:
            tail.length = max(tail.length, min(tail.length + gap, max_hold))
            new_phrases[-1].end_beat = max(new_phrases[-1].end_beat, tail.beat + tail.length)
        cursor = add_tag(at, answer)
        prev_end = cursor * bpb - 1e-6
        block, calls, answered = cursor, 0, True
    ends_on_line = bool(lines) and lines[-1][0].role == "response"
    if tags and not answered and not ends_on_line:
        # Finish on the crew's answer over the home chord.
        answer = fixed or (_answer(*last_call, step) if last_call else None)
        if answer is not None:
            bar = max(int(math.ceil(cursor - 1e-6)), int(math.ceil((prev_end - 1e-6) / bpb)))
            cursor = add_tag(bar, answer)
    end_bar = max(int(math.ceil(cursor - 1e-6)), int(math.ceil(max(n.beat + n.length for n in melody) / bpb - 1e-6)))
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


def _refrain(phrases: list[Phrase], tidied: list[list[ScoreNote]], step: float):
    """The crew's refrain for a song that repeats no whole line."""
    def words(text: str) -> list[str]:
        return [w.strip(",.!?;:").lower() for w in text.split()]

    texts = [words(p.text) for p in phrases]
    best, best_score = None, 0
    for i, ws in enumerate(texts):
        if phrases[i].role != "call":
            continue
        grams = {tuple(ws[a:b]) for a in range(len(ws)) for b in range(a + 2, min(len(ws), a + 5) + 1)}
        sc = 0
        for g in grams:
            content = sum(1 for w in g if w not in _LINKS)
            if content < 2:
                continue
            others = sum(1 for j, o in enumerate(texts) if j != i and any(tuple(o[a : a + len(g)]) == g for a in range(len(o))))
            if others:
                sc = max(sc, content * (others + 1))
        if sc > best_score:
            best, best_score = i, sc
    order = ([best] if best is not None else []) + [i for i, p in enumerate(phrases) if p.role == "call"]
    for i in order:
        ans = _answer(tidied[i], phrases[i].text, step)
        if ans is not None and sum(count_syllables(w) for w, *_ in ans if w) >= 4:
            return ans
    return None


def _span(notes: list[ScoreNote]) -> float:
    return max(n.beat + n.length for n in notes) - min(n.beat for n in notes)


_LINKS = set(
    "a an the of to for in on at by with from and or but nor so as if than that who's whose who which "
    "my your his her its our their i i'm i've i'd you you're we they he she it's is are was were be been "
    "am do does did have has had will would can could should must not no "
    "about without within when where while out into onto over under through after before until because cause "
    "'cause till like just".split()
)


# Words a line starts with when it finishes the line before ("out of this
# habit | of falling", "you weren't there | cause I..."); not "and" or "but",
# which start a new clause.
# A singer who leaves less than this between two lines is still in one sentence.
RUN_ON_GAP = 0.3

_RUNS_ON = set(
    "of to for with from in on at by into onto than that which who whom whose is are was were be been "
    "cause 'cause because cuz "
    "will would can could should must gonna gotta wanna".split()
)


# Words a line can't end a sentence on ("one day it all | will be gone").
_OPEN_ENDS = set(
    "the a an my your his her our their its this that these those all every some any no "
    "ever never just and or but of to for with from in on at by into than "
    "is are was were be been am will would can could should must might may shall do does did "
    "i you he she we they gonna gotta wanna".split()
)


# Words that start a new clause: a crew can come in before one without
# cutting the sentence's sense.
_CLAUSES = set("because cause 'cause cuz when while if so and but".split())


def _first_word(text: str) -> str:
    return (text.split() or [""])[0].strip(",.!?;:").lower()


def _sentence_bars(lines, j: int, bpb: int) -> int:
    """Bars the sentence starting at lyric line ``j`` takes: that line and
    every line it runs on into."""
    bars = 0
    while j < len(lines):
        q, ns, more = lines[j]
        end = max(n.beat + n.length for n in ns)
        n_bars = max(1, int(math.ceil((end - 1e-6) / bpb)))
        if n_bars > 1 and end - (n_bars - 1) * bpb <= bpb / 2:
            n_bars -= 1  # a last note spilling up to half a bar over is cut back (see above)
        bars += n_bars
        if j + 1 >= len(lines) or lines[j + 1][0].role != "call":
            break
        if not more and not _continues(ns, lines[j + 1][1], lines[j + 1][0].text):
            break
        j += 1
    return bars


def _continues(line: list[ScoreNote], nxt: list[ScoreNote], nxt_text: str) -> bool:
    """The next lyric line carries on this one's sentence: this line has no
    closing punctuation and the next begins with a linking word or is a
    short object ("all your lies"), this one ends on a word no sentence ends on, or the
    singer ran on into it with hardly a breath (under 0.3 s between)."""
    last = next((n.word for n in reversed(line) if n.word), "").rstrip()
    if last[-1:] in ".!?;:":
        return False
    first = (nxt_text.split() or [""])[0].strip(",.!?;:").lower()
    if first in _RUNS_ON or (len(nxt_text.split()) <= 3 and first in _OPEN_ENDS):
        return True
    end = (last.split() or [""])[-1].strip(",").lower()
    if end in _OPEN_ENDS:
        return True
    ends = [n.src_end for n in line if n.src_end > 0]
    starts = [n.src_start for n in nxt if n.src_start > 0]
    return bool(ends and starts) and 0 <= min(starts) - max(ends) < RUN_ON_GAP


def _split_call(p: Phrase, notes: list[ScoreNote], bpb: int, step: float) -> list[tuple[Phrase, list[ScoreNote]]]:
    """Split a long shantyman line in two at a breath: a rest of an eighth or
    more, or a comma, nearest its middle, never leaving a small word ("of",
    "when", "without") hanging at the end of the first half. A line with no
    such break stays whole."""
    def breath(i: int) -> bool:
        rest = notes[i].beat - (notes[i - 1].beat + notes[i - 1].length)
        prev = next((n.word for n in reversed(notes[:i]) if n.word), "")
        return rest >= step - 1e-6 or prev.rstrip()[-1:] in ",;:!?."

    def hanging(i: int) -> bool:
        prev = next((n.word for n in reversed(notes[:i]) if n.word), "")
        return (prev.split() or [""])[-1].strip(",;:!?.").lower() in _LINKS

    starts = [i for i, n in enumerate(notes) if n.word and i > 0 and breath(i) and not hanging(i)]
    if not starts:
        return [(p, notes)]
    mid = (notes[0].beat + notes[-1].beat + notes[-1].length) / 2
    i = min(starts, key=lambda i: abs(notes[i].beat - mid))
    a, b = notes[:i], [replace(n) for n in notes[i:]]
    if _span(a) < 2 * bpb - 1e-6 or _span(b) < 2 * bpb - 1e-6:
        return [(p, notes)]  # a stub of a call is worse than a long one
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


def _syllables_per_step(by_phrase: dict[int, list[ScoreNote]], step: float) -> float:
    """How many syllables the singer fits in an eighth, line by line (median)."""
    rates = []
    for ns in by_phrase.values():
        words = [n.word for n in ns if n.word]
        if len(words) < 3:
            continue
        span = max(ns[-1].beat + ns[-1].length - ns[0].beat, 0.5)
        syl = sum(max(1, count_syllables(w)) for text in words for w in text.split())
        rates.append(syl * step / span)
    return float(sorted(rates)[len(rates) // 2]) if rates else 0.0


def _tidy(
    notes: list[ScoreNote], bpb: int, step: float, max_hold: float, syl_step: float | None = None
) -> list[ScoreNote]:
    """One line's notes, cleaned up, with beats relative to its anchor bar line.
    ``syl_step`` is the shortest a syllable may be (an eighth unless the song is wordy)."""
    syl_step = step if syl_step is None else syl_step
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
            need = syl * syl_step
            if n.length < need - 1e-6:
                extra = math.ceil((need - n.length) / syl_step - 1e-6) * syl_step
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
                length = c * syl_step if j < len(words) - 1 else n.beat + n.length - t
                out.append(replace(n, beat=t, length=length, word=w))
                t += length
            continue
        out.append(n)
    ns = out
    # Snap back onto the grid (splitting can leave odd lengths) and cap holds.
    for n in ns:
        n.beat = round(n.beat / (syl_step / 2)) * (syl_step / 2)
        n.length = max(syl_step / 2, min(n.length, max_hold))
    for a, b in zip(ns, ns[1:]):
        a.length = max(syl_step / 2, min(a.length, b.beat - a.beat))
    # A sung word needs at least an eighth (a sixteenth swallows it): take
    # the time from a long next note, or push the rest of the line on.
    for i, a in enumerate(ns):
        if not a.word or a.length >= syl_step - 1e-6:
            continue
        d = syl_step - a.length
        a.length = syl_step
        if i + 1 < len(ns) and ns[i + 1].length - d >= syl_step - 1e-6:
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

    A spoken line has no tune to keep; a shanty line climbs and falls. A
    line of six or more notes all on one pitch gets a tune with the same
    rhythm and words: it
    starts on the home chord (from the fifth below when it starts with a
    pickup), climbs to the fifth by two-thirds of the way, and comes down to
    the second (the crew's refrain then lands home) or, for a crew line, to
    home itself. Beats get chord tones, the notes between step. Every other
    line keeps the song's own tune.
    """
    if len(notes) < 3:
        return notes
    pitches = [n.pitch for n in notes]
    if len(set(pitches)) > 1 or len(notes) < 6:
        return notes
    med = sorted(pitches)[len(pitches) // 2]
    home = tonic + 12 * round((med - 3 - tonic) / 12)
    out = [replace(n) for n in notes]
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


def _answer(notes: list[ScoreNote], text: str, step: float) -> list[tuple[str, int, float, float]] | None:
    """The crew's answer from a line of the song: its last words, three to
    seven notes (the whole line if it is shorter), each note with the word
    it starts ("" for a word's later syllables), its pitch, and its onset
    and length in beats from the answer's first note (the hook's own rhythm).

    The answer is a whole phrase of the line: from its start, or from a rest
    or a comma, the last such phrase of four syllables or more that fits; a
    short line is answered whole. Only a
    long line with no break is cut, and then not on a small linking word
    ("and never give" would be a fragment; "take and never give" is a phrase).
    """
    starts = [i for i, n in enumerate(notes) if n.word]
    if not starts:
        return None
    words = text.split()
    if sum(1 for n in notes if n.word) < 3:
        return None  # "oh" is no answer: the crew answers a line with more in it

    def breath(i: int) -> bool:
        """A phrase can start here: the line's start, after a rest, or after a comma."""
        if i == 0:
            return True
        if notes[i].beat - (notes[i - 1].beat + notes[i - 1].length) >= 2 * step - 1e-6:
            return True
        prev = next((n.word for n in reversed(notes[:i]) if n.word), "")
        return prev.rstrip()[-1:] in ",;:!?."

    def size(i: int) -> int:
        return sum(1 for n in notes[i:] if n.word)  # held notes are dropped first

    # A whole phrase of the line, the longest that fits; a short line whole.
    fit = [i for i in starts if breath(i) and 3 <= size(i) <= _MAX_ANSWER]
    if fit or size(starts[0]) <= _MAX_ANSWER:
        roomy = [i for i in fit if size(i) >= 4]
        first = max(roomy) if roomy else min(fit) if fit else starts[0]
        return _sung(notes[first:], words)
    # A line that ends by repeating itself ("want from me, want from me"):
    # the repeat is the phrase.
    low = [w.strip(",.!?;:").lower() for w in words]
    for m in range(len(low) // 2, 0, -1):
        if low[-m:] != low[-2 * m : -m]:
            continue
        # The whole sentence once, if it fits ("what is it that you want from
        # me"); otherwise its repeat ("want from me, want from me").
        body = []
        cnt = 0
        for i, n in enumerate(notes):
            if n.word:
                cnt += len(n.word.split())
            if cnt >= len(low) - m:
                body = notes[: i + 1]
                break
        if body and body[0].word and 3 <= sum(1 for n in body if n.word) <= _MAX_ANSWER:
            return _sung(body, words[: len(low) - m])
        if 3 <= sum(count_syllables(w) for w in low[-2 * m :]) <= _MAX_ANSWER:
            want = low[-2 * m :]
            for i in starts:
                if [w.strip(",.!?;:").lower() for n in notes[i:] if n.word for w in n.word.split()] == want:
                    return _sung(notes[i:], words)
    cands = [i for i in starts if 3 <= size(i) <= _MAX_ANSWER] or [starts[0]]

    def score(i: int) -> float:
        first = notes[i].word.split()[0].strip(",.!?;:").lower()
        sc = 0.1 * (len(notes) - i) - (1.0 if first in _LINKS else 0.0)
        if breath(i):
            sc += 1.0
        return sc

    first = max(cands, key=lambda i: (score(i), -i))
    return _sung(notes[first:], words)


def _sung(seg: list[ScoreNote], words: list[str]) -> list[tuple[str, int, float, float]]:
    """(word, pitch, onset, length) for the answer's notes, held notes dropped
    first if there are too many, and any of the line's last words that got no
    note of their own added to its last word."""
    while len(seg) > _MAX_ANSWER:  # a long melisma: drop held notes, then cut
        held = [k for k in range(1, len(seg) - 1) if not seg[k].word]
        if not held:
            seg = seg[: _MAX_ANSWER - 1] + seg[-1:]
            break
        seg = seg[: held[-1]] + seg[held[-1] + 1 :]
    sung = [(n.word or "", n.pitch, n.beat - seg[0].beat, n.length) for n in seg]
    have = [w.lower() for w in " ".join(w for w, *_ in sung if w).split()]
    low = [w.lower() for w in words]
    at = next((k for k in range(len(low) - len(have), -1, -1) if low[k : k + len(have)] == have), None)
    if have and at is not None and at + len(have) < len(words):
        last = max(j for j, x in enumerate(sung) if x[0])
        sung[last] = (sung[last][0] + " " + " ".join(words[at + len(have) :]),) + sung[last][1:]
    return sung


def _answer_rhythm(count: int, style: str) -> list[tuple[float, float]]:
    """(beat, length) for ``count`` notes in the answer's bars, from the
    downbeat: one note a beat, the last held to the end; with more notes than
    beats, the latest beats before the last split first, in long-short (6/8)
    or even halves (4/4), then into three eighths (6/8). Always ``count``
    onsets (up to the eighths before the last beat)."""
    total = _TAG_BARS.get(style, 2) * {"6/8": 2, "4/4": 4, "3/4": 3}.get(style, 2)
    last = total - 1.0
    if count <= int(last) + 1:
        return [(float(b), 1.0) for b in range(count - 1)] + [(float(count - 1), total - (count - 1.0))]
    splits = [(2 / 3, 1 / 3), (1 / 3, 1 / 3, 1 / 3)] if style == "6/8" else [(0.5, 0.5)]
    beats = [[1.0] for _ in range(int(last))]
    need = count - 1 - len(beats)
    for parts in splits:
        for b in reversed(range(len(beats))):
            if need <= 0:
                break
            if len(parts) > len(beats[b]):
                need -= len(parts) - len(beats[b])
                beats[b] = list(parts)
    out: list[tuple[float, float]] = []
    for b, parts in enumerate(beats):
        o = float(b)
        for d in parts:
            out.append((o, d))
            o += d
    out = out[: count - 1]
    return out + [(last, total - last)]


def _merge_tail(xs):
    """Several answer notes sung as one (their words on its first note)."""
    words = " ".join(x[0] for x in xs if x[0])
    return (words,) + tuple(xs[-1][1:])


def tag_notes(answer, style: str, tonic: int, scale: tuple[int, ...], phrase: int, at: float, step: float):
    """The crew's answer as notes, in its bars from the downbeat: the hook's
    own pitches and rhythm (so its stressed syllables keep their long notes),
    squeezed onto the eighth grid if it runs past the last bar's downbeat,
    the last note held to the end."""
    total = _TAG_BARS.get(style, 2) * {"6/8": 2, "4/4": 4, "3/4": 3}.get(style, 2)
    onsets = [x[2] for x in answer]
    last = onsets[-1] if onsets else 0.0
    room = total - 1.0  # the last note starts by the last beat
    if last > room + 1e-6:
        f = room / last
        q = []
        for o in onsets:
            v = round(o * f / step) * step
            q.append(max(v, q[-1] + step) if q else v)
        onsets = q if q[-1] <= room + 1e-6 else [b for b, _ in _answer_rhythm(len(answer), style)]
    elif len(answer) > 1 and last < 1.0:
        onsets = [b for b, _ in _answer_rhythm(len(answer), style)]  # too cramped to sing as it was
    elif len(answer) > 1 and style == "4/4" and last <= total / 2 - 1.0 + 1e-6:
        # A hook that fits in one bar of four is sung at half speed across
        # both, the way a crew drags out "way, hey, and up she rises".
        onsets = [o * 2 for o in onsets]
    if len(onsets) < len(answer):  # more notes than the bars hold: keep every word
        answer = [x for k, x in enumerate(answer) if x[0] or k == 0]  # held notes go first
        onsets = [b for b, _ in _answer_rhythm(len(answer), style)]
        if len(answer) > len(onsets):
            answer = answer[: len(onsets) - 1] + [_merge_tail(answer[len(onsets) - 1 :])]
    assert len(onsets) == len(answer)
    out = []
    for k, (x, o) in enumerate(zip(answer, onsets)):
        word, pitch = x[0], x[1]
        end = onsets[k + 1] if k + 1 < len(onsets) else total
        if k == len(answer) - 1 and end - o < 1.0 and o < total - 1.0:
            o = total - 1.0 if total - 1.0 > (onsets[k - 1] if k else -1) else o
        out.append(
            ScoreNote(
                beat=at + o, length=end - o, pitch=pitch, velocity=96, phrase=phrase, src_pitch=pitch, word=word
            )
        )
    for a, b in zip(out, out[1:]):
        a.length = b.beat - a.beat
    return out


def _despike(notes: list[ScoreNote], tonic: int, scale: tuple[int, ...]) -> list[ScoreNote]:
    """The line's own tune with pitch-tracker spikes taken out: a single
    note more than seven semitones from both its neighbours (the same way)
    and well away from the line's middle moves by octaves back toward them.
    A real leap or an octave dip of two notes or more is the song's own and
    stays; so do notes outside the scale (moving them took the tune further
    from the song than it helped the chords)."""
    if len(notes) < 3:
        return notes
    out = [replace(n) for n in notes]
    med = sorted(n.pitch for n in notes)[len(notes) // 2]
    for k in range(len(out)):
        p = out[k].pitch
        near = [out[j].pitch for j in (k - 1, k + 1) if 0 <= j < len(out)]
        if abs(p - med) <= 9 or not all(abs(p - q) > 7 for q in near):
            continue
        if not (all(q < p for q in near) or all(q > p for q in near)):
            continue
        target = sum(near) / len(near)
        while abs(p - 12 - target) < abs(p - target) and p - target > 6:
            p -= 12
        while abs(p + 12 - target) < abs(p - target) and target - p > 6:
            p += 12
        out[k].pitch = p
    return out


def _harmonize(s: Shanty, melody: list[ScoreNote], blocks, total_bars: int, is_major: bool):
    """Chords from the mode, chosen to fit the tune and to keep moving.

    One chord per two bars of 6/8 (four beats), one per bar of 4/4. A shanty
    band changes chord even when the source song sat on one (I-IV-V, or
    i-VII and i-v in the minor modes), so a chord held longer than two
    changes in a row costs a little more each time. The crew's answer is a
    cadence: a chord that fits its first bar (the dominant or subdominant
    when they fit), then home, or the chord that holds its last note.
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

    def fit_score(c, mel) -> float:
        """How well chord ``c`` carries the tune ``mel`` (time per pitch
        class): its own notes count for it; a tune note a semitone from a
        chord note, or a tritone from its root, is a clash a listener hears
        and costs four times as much as a passing note a tone away."""
        pcs = {(s.tonic + i) % 12 for i in c[1]}
        root = (s.tonic + c[1][0]) % 12
        tot = sum(mel) + 1e-9
        score = 0.0
        for pc in range(12):
            if not mel[pc]:
                continue
            if pc in pcs:
                score += mel[pc]
            elif any((pc - q) % 12 in (1, 11) for q in pcs) or (pc - root) % 12 == 6:
                score -= 2.0 * mel[pc]
            else:
                score -= 0.5 * mel[pc]
        return score / tot

    prev, run = home[0], 0
    for first, n_bars, kind in blocks:
        if kind == "tag":
            if first >= total_bars:
                continue
            if n_bars >= 2:

                def cadence(c, mel=per_bar[first]):
                    bonus = 0.1 if c is dominant else 0.05 if c[0] in ("IV", "iv") else -0.1 if c is home else 0.0
                    return fit_score(c, mel) + bonus

                names[first] = max(cands, key=cadence)
            # The answer's last bar: home if its held note belongs there, or
            # else the chord that holds that note (the tune isn't moved to fit).
            end_bar = min(total_bars, first + n_bars) - 1
            held = max((n for n in melody if end_bar * bpb - 1e-6 <= n.beat < (end_bar + 1) * bpb), key=lambda n: n.beat, default=None)
            if held is None:
                held = max((n for n in melody if n.beat < (end_bar + 1) * bpb), key=lambda n: n.beat, default=None)
            pc = held.pitch % 12 if held is not None else s.tonic
            has = [c for c in cands if pc in {(s.tonic + i) % 12 for i in c[1]}]
            if home in has or not has:
                names[end_bar] = home
            else:
                names[end_bar] = max(has, key=lambda c: fit_score(c, per_bar[end_bar]) + (0.05 if c[0] in ("IV", "iv") else 0))
            prev, run = names[end_bar][0], 1
            continue
        for b in range(first, min(total_bars, first + n_bars), step):
            span = range(b, min(first + n_bars, b + step, total_bars))
            mel = [sum(per_bar[x][pc] for x in span) for pc in range(12)]
            best = None
            for name, iv in cands:
                score = fit_score((name, iv), mel) + (0.12 if name in ("i", "I") else 0.0)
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


__all__ = ["MODE_CHORDS", "shape", "tag_notes"]
