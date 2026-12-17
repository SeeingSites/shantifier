"""Stage 5: turn the analysed song into a shanty arrangement plan.

What changes and what stays (this is what keeps it recognizable):

* The vocal melody keeps its pitch contour, phrase lengths and hook.
* Rhythm feel changes: each beat of the original becomes one dotted-quarter
  beat of a swinging 6/8 (straight eighths turn into long-short pairs), or the
  beat stays straight with a stompy 4/4 groove.
* Harmony changes: a major song moves to the parallel Dorian (or Aeolian)
  mode, so the major third and seventh drop a semitone. Chords are re-picked
  from that mode, guided by the original accompaniment.
* Phrases are split into call (shantyman) and response (crew). Lines the
  song repeats - its chorus/hook - go to the crew.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .band import BANDS, band_for_style, choose_band
from .lyrics import line_roles
from .types import Analysis, LyricLine, Note, Phrase, ScoreNote, Shanty

# Semitone moves from major to each target mode (relative to the tonic).
MODE_MAPS_FROM_MAJOR = {
    "dorian": {4: 3, 11: 10},
    "aeolian": {4: 3, 9: 8, 11: 10},
    "mixolydian": {11: 10},
    "keep": {},
}
MODE_MAPS_FROM_MINOR = {
    "dorian": {8: 9},
    "aeolian": {},
    "mixolydian": {3: 4, 8: 9},
    "keep": {},
}

# Diatonic triads per mode, as (name, intervals from tonic).
MODE_CHORDS = {
    "dorian": [("i", (0, 3, 7)), ("III", (3, 7, 10)), ("IV", (5, 9, 0)), ("v", (7, 10, 2)), ("VII", (10, 2, 5))],
    "aeolian": [("i", (0, 3, 7)), ("III", (3, 7, 10)), ("iv", (5, 8, 0)), ("v", (7, 10, 2)), ("VI", (8, 0, 3)), ("VII", (10, 2, 5))],
    "mixolydian": [("I", (0, 4, 7)), ("IV", (5, 9, 0)), ("v", (7, 10, 2)), ("VII", (10, 2, 5)), ("ii", (2, 5, 9))],
    "major": [("I", (0, 4, 7)), ("ii", (2, 5, 9)), ("IV", (5, 9, 0)), ("V", (7, 11, 2)), ("vi", (9, 0, 4))],
}


@dataclass
class TransformOptions:
    style: str = "auto"  # "auto" (the band's own meter), "6/8" (swinging) or "4/4" (stomp)
    band: str | None = None  # a band from band.py; None = chosen from the song (or the style)
    mode: str = "auto"  # auto | dorian | aeolian | mixolydian | keep
    bpm: float | None = None  # output tempo; None = derived from the song
    min_bpm: float = 84.0
    max_bpm: float | None = None  # default: the band's own top tempo
    intro_beats: int = 8  # four 6/8 bars or two 4/4 bars: stomps, then the band
    outro_bars: int = 2
    syllable_melody: bool = True  # with timed lyrics, give every syllable its own note
    # Re-lay the lines in shanty form with sung crew answers (see form.py).
    # Off for backends that re-time the original singer, which need the
    # original timeline.
    shanty_form: bool = True
    # "bars": keep the original's tempo and bars and lay the words on a shanty
    # cadence (chant.py; spoken voices only). "form": the shanty form above,
    # following the song's own tune. "auto": bars, unless a style or a band
    # was asked for (those shape the tune).
    layout: str = "auto"

    def keeps_bars(self) -> bool:
        return self.layout == "bars" or (self.layout == "auto" and self.style == "auto" and not self.band)


def resolve_mode(mode: str, is_major: bool, notes: list[Note] | None = None, tonic: int = 0) -> str:
    """The mode to sing in. ``auto`` keeps the song's own tune: a minor song
    stays in natural minor (Aeolian, a common shanty mode); a major song goes
    Mixolydian (the folk and shanty major, with a flat seventh) when its tune
    hardly touches the seventh, so only the chords change, and otherwise keeps
    its major scale, since flattening a seventh the tune leans on (or moving
    to Dorian, which flattens the third too) changes the tune itself."""
    if mode != "auto":
        return mode
    if not is_major:
        return "aeolian"
    total = sum(n.end - n.start for n in notes or []) or 1.0
    seventh = sum(n.end - n.start for n in notes or [] if (n.pitch - tonic) % 12 == 11) / total
    return "mixolydian" if seventh < 0.05 else "keep"


def pitch_mapper(tonic: int, is_major: bool, mode: str):
    table = (MODE_MAPS_FROM_MAJOR if is_major else MODE_MAPS_FROM_MINOR)[mode]

    def f(p: int) -> int:
        rel = (p - tonic) % 12
        return p + (table[rel] - rel) if rel in table else p

    return f


def chord_set(mode: str, is_major: bool) -> list[tuple[str, tuple[int, ...]]]:
    if mode == "keep":
        return MODE_CHORDS["major" if is_major else "aeolian"]
    return MODE_CHORDS[mode]


class BeatGrid:
    """Maps between original seconds and (fractional) beat indices."""

    def __init__(self, beat_times: list[float]):
        bt = np.asarray(beat_times, dtype=float)
        if len(bt) < 2:
            bt = np.array([0.0, 0.6])
        self.times = bt
        self.period = float(np.median(np.diff(bt)))

    def to_beats(self, t: float) -> float:
        bt = self.times
        if t <= bt[0]:
            return (t - bt[0]) / self.period
        if t >= bt[-1]:
            return len(bt) - 1 + (t - bt[-1]) / self.period
        k = int(np.searchsorted(bt, t, side="right") - 1)
        return k + (t - bt[k]) / (bt[k + 1] - bt[k])

    def to_seconds(self, x: float) -> float:
        bt = self.times
        if x <= 0:
            return bt[0] + x * self.period
        if x >= len(bt) - 1:
            return bt[-1] + (x - (len(bt) - 1)) * self.period
        k = int(math.floor(x))
        return bt[k] + (x - k) * (bt[k + 1] - bt[k])


def swing(x: float) -> float:
    """Straight-to-compound warp inside each beat: 1/2 -> 2/3, 1/4 -> 1/3, 3/4 -> 5/6."""
    k = math.floor(x)
    f = x - k
    g = f * 4.0 / 3.0 if f < 0.5 else 2.0 / 3.0 + (f - 0.5) * 2.0 / 3.0
    return k + g


def choose_bpm(tempo: float, opts: TransformOptions, style: str = "6/8", top: float | None = None) -> float:
    if opts.bpm:
        return float(opts.bpm)
    top = opts.max_bpm or top or (112.0 if style == "6/8" else 120.0)
    return float(min(max(tempo, opts.min_bpm), top))


def sung_density(analysis: Analysis) -> float:
    """Sung notes per second over the stretch that has singing: how wordy the song is."""
    notes = analysis.notes
    if len(notes) < 2:
        return 0.0
    span = max(n.end for n in notes) - min(n.start for n in notes)
    return len(notes) / span if span > 0 else 0.0


def pick_band(analysis: Analysis, opts: TransformOptions) -> str:
    """The band for this song: the one asked for, else one suited to the
    style asked for, else one suited to the song itself."""
    if opts.band:
        if opts.band not in BANDS:
            raise ValueError(f"Unknown band {opts.band!r}; use one of {', '.join(BANDS)}")
        return opts.band
    if opts.style == "auto":
        return choose_band(analysis.tempo, analysis.is_major, analysis.beats_per_bar, sung_density(analysis))
    if analysis.beats_per_bar == 3 and opts.style == "4/4":
        return "waltz"
    return band_for_style(opts.style, analysis.is_major)


def settle_key(analysis: Analysis) -> tuple[int, bool]:
    """Pick between the detected key and its relative major/minor when the
    key finder was unsure, by where the tune comes to rest.

    A key profile can't tell C major from A minor well when the backing is
    sparse; the melody can: phrases end on the home note.
    """
    tonic, major = analysis.tonic, analysis.is_major
    notes = sorted(analysis.notes, key=lambda n: n.start)
    if analysis.key_confidence >= 0.15 or len(notes) < 8:
        return tonic, major
    hist = np.zeros(12)
    final = np.zeros(12)
    for k, n in enumerate(notes):
        hist[n.pitch % 12] += n.end - n.start
        if k + 1 == len(notes) or notes[k + 1].start - n.end > 0.4:
            final[n.pitch % 12] += 1.0
    hist /= hist.sum() + 1e-9
    final /= final.sum() + 1e-9

    def score(t: int) -> float:
        return hist[t] + 2.0 * final[t] + 0.5 * hist[(t + 7) % 12]

    other = (tonic + 3) % 12 if not major else (tonic + 9) % 12
    if score(other) <= 1.15 * score(tonic):
        return tonic, major
    # Many phrases ending on the relative tonic isn't enough on its own (a
    # minor tune often rests on its third): the switch must also fit the
    # notes the tune and the band use about as well as the detected key.
    from .analysis import _MAJOR, _MINOR

    use = hist.copy()
    if analysis.beat_chroma:
        acc = np.asarray(analysis.beat_chroma, dtype=float).sum(axis=0)
        use = use + acc / (acc.sum() + 1e-9)

    def fit(t: int, maj: bool) -> float:
        prof = np.roll(_MAJOR if maj else _MINOR, t)
        return float(np.corrcoef(prof, use)[0, 1]) if use.std() > 0 else 0.0

    if fit(other, not major) < fit(tonic, major) - 0.1:
        return tonic, major
    return other, not major


def build_shanty(analysis: Analysis, lines: list[LyricLine], opts: TransformOptions) -> Shanty:
    tonic, is_major = settle_key(analysis)
    if (tonic, is_major) != (analysis.tonic, analysis.is_major):
        from dataclasses import replace as _replace

        analysis = _replace(analysis, tonic=tonic, is_major=is_major)
    if opts.style not in ("auto", "6/8", "4/4"):
        raise ValueError(f"Unknown style {opts.style!r}; use auto, 6/8 or 4/4")
    band = pick_band(analysis, opts)
    style = BANDS[band].meter
    if style == "3/4":
        if analysis.beats_per_bar != 3:
            raise ValueError("The waltz band needs a song in 3/4 time")
        style = "4/4"  # a song in three keeps its three beats a bar (see below)
    mode = resolve_mode(opts.mode, analysis.is_major, analysis.notes, analysis.tonic)
    pmap = pitch_mapper(analysis.tonic, analysis.is_major, mode)
    grid = BeatGrid(analysis.beat_times)
    meter = analysis.beats_per_bar
    if meter == 3 and style == "6/8":
        # A 3/4 bar is six eighths, exactly one 6/8 bar: regroup, no swing needed.
        warp, unwarp = (lambda x: x * 2.0 / 3.0), (lambda b: b * 1.5)
    elif style == "6/8":
        warp, unwarp = swing, (lambda b: b)  # integer beats map to themselves
    else:
        warp, unwarp = (lambda x: x), (lambda b: b)
        if meter == 3:
            style = "3/4"
    subdivision = 3 if style == "6/8" else 2
    beats_per_bar = {"6/8": 2, "4/4": 4, "3/4": 3}[style]
    step = 1.0 / subdivision  # one eighth note in output beats
    fine = step / 2  # sixteenth
    # Regrouping 3/4 into 6/8 puts three original beats into two shanty beats.
    bpm = choose_bpm(
        analysis.tempo * (2.0 / 3.0 if meter == 3 and style == "6/8" else 1.0), opts, style, BANDS[band].max_bpm
    )
    phase = analysis.downbeat_phase

    src = sorted(analysis.notes, key=lambda n: n.start)
    if opts.syllable_melody:
        src = syllable_notes(src, lines)
    if not src:
        raise RuntimeError(
            "No melody found in the vocal stem. Is there singing in this clip? "
            "Try a different --start/--duration."
        )

    # Original beats (shifted so beat 0 is a downbeat) for each note.
    xs = [(grid.to_beats(n.start) - phase, grid.to_beats(n.end) - phase) for n in src]
    first = min(x for x, _ in xs)
    # Shift by whole bars of the original so its downbeats stay downbeats.
    shift = opts.intro_beats - warp(meter * math.floor(first / meter))

    # Warp, quantize, resolve collisions.
    placed: list[ScoreNote] = []
    for n, (x0, x1) in zip(src, xs):
        b0 = warp(x0) + shift
        b1 = warp(x1) + shift
        q0 = round(b0 / step) * step
        if placed and q0 <= placed[-1].beat + 1e-6:
            q0 = round(b0 / fine) * fine
            if q0 <= placed[-1].beat + 1e-6:
                # Two notes in one sixteenth: keep the longer one.
                if (n.end - n.start) > (placed[-1].src_end - placed[-1].src_start):
                    placed[-1].pitch = pmap(n.pitch)
                    placed[-1].src_pitch = n.pitch
                    placed[-1].src_start, placed[-1].src_end = n.start, n.end
                continue
        q1 = max(q0 + fine, round(b1 / fine) * fine)
        placed.append(
            ScoreNote(
                beat=q0,
                length=q1 - q0,
                pitch=pmap(n.pitch),
                velocity=90,
                phrase=0,
                src_start=n.start,
                src_end=n.end,
                src_pitch=n.pitch,
            )
        )
    for a, b in zip(placed, placed[1:]):
        a.length = min(a.length, b.beat - a.beat)
        # Close tiny gaps for a sung legato line.
        if 0 < b.beat - (a.beat + a.length) < step * 0.75:
            a.length = b.beat - a.beat
    for nt in placed:
        nt.length = max(nt.length, fine)

    phrases = split_phrases(placed, lines, step)
    assign_words(placed, lines, phrases)
    assign_roles(phrases, placed, lines, answer_verses=not opts.shanty_form)
    for nt in placed:
        on_beat = abs(nt.beat - round(nt.beat)) < 1e-6
        on_bar = on_beat and int(round(nt.beat)) % beats_per_bar == 0
        role = phrases[nt.phrase].role
        nt.velocity = 84 + (14 if on_bar else 7 if on_beat else 0) + (8 if role == "response" else 0)

    last = max(nt.beat + nt.length for nt in placed)
    total = (math.ceil(last / beats_per_bar) + opts.outro_bars) * beats_per_bar
    chords = harmonize(placed, analysis, mode, pmap, beats_per_bar, total, shift, phase, unwarp)

    time_map = build_time_map(grid, warp, shift, phase, bpm, analysis.duration, 0.5 if warp is swing else 1.0)
    shanty = Shanty(
        style=style,
        mode=mode,
        tonic=analysis.tonic,
        bpm=bpm,
        beats_per_bar=beats_per_bar,
        subdivision=subdivision,
        lead_in_beats=float(min(nt.beat for nt in placed)) if placed else float(opts.intro_beats),
        melody=placed,
        phrases=phrases,
        chords=chords,
        total_beats=float(total),
        time_map=time_map,
        is_major=analysis.is_major,
        band=band,
    )
    if opts.shanty_form:
        from .form import shape

        shanty = shape(shanty, analysis.is_major, tags=any(n.word for n in placed))
    return shanty


def count_syllables(word: str) -> int:
    """Syllables in an English word: CMU dictionary when available, else vowel groups."""
    w = "".join(ch for ch in word.lower() if ch.isalpha() or ch == "'").strip("'")
    if not w:
        return 0
    try:
        from .vocals.ds_text import cmu_lookup

        phones = cmu_lookup(w)
        if phones:
            return max(1, sum(1 for p in phones if p[-1:].isdigit() or p in _ARPA_VOWELS))
    except Exception:  # cmudict is optional
        pass
    groups = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and groups > 1:
        groups -= 1
    return max(1, groups)


_ARPA_VOWELS = {"aa", "ae", "ah", "ao", "aw", "ax", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"}


def syllable_notes(notes: list[Note], lines: list[LyricLine]) -> list[Note]:
    """With word-timed lyrics, rebuild the tune as one note per sung syllable.

    Pitch tracking finds the long notes of a melody but often merges or drops
    the quick syllables between them, so a fast line ends up crammed onto a
    couple of notes. The lyric timings say where every word is; each word is
    split into its syllables and every syllable takes the pitch the singer
    held most during it (or the nearest pitch around it). Notes that fall
    between words (ad-libs, "ooh"s) are dropped so every note is a syllable.
    A long syllable that the singer bent over two clear pitches keeps both.
    A blip of pitch (under a tenth of a second) gives way to a steadier note
    near the syllable before, when one is there.
    """
    words = [w for ln in lines if not ln.estimated for w in ln.words if w.end > w.start]
    if len(words) < 4 or not notes:
        return notes
    words.sort(key=lambda w: w.start)
    out: list[Note] = []
    for k, w in enumerate(words):
        end = w.end
        if k + 1 < len(words):
            end = min(end, words[k + 1].start) if words[k + 1].start > w.start else end
        n_syl = count_syllables(w.text)
        if n_syl == 0:
            continue
        span = max(end - w.start, 0.06)
        for j in range(n_syl):
            a = w.start + span * j / n_syl
            b = w.start + span * (j + 1) / n_syl
            over = [(min(b, n.end) - max(a, n.start), n) for n in notes if min(b, n.end) > max(a, n.start)]
            over.sort(key=lambda x: -x[0])
            # A tracked note shorter than a tenth of a second is usually a
            # slip on a consonant or a fading tail: a steadier note under the
            # syllable near the last one sung wins.
            if over:
                pitch = over[0][1].pitch
                if over[0][1].end - over[0][1].start < 0.1 and out:
                    steady = [
                        n for _, n in over if n.end - n.start >= 0.1 and abs(n.pitch - out[-1].pitch) <= 4
                    ]
                    if steady:
                        pitch = steady[0].pitch
            else:
                pool = [n for n in notes if n.end - n.start >= 0.1] or notes
                near = min(pool, key=lambda n: min(abs(n.start - b), abs(n.end - a)))
                gap = min(abs(near.start - b), abs(near.end - a))
                pitch = out[-1].pitch if out and (gap > 1.0 or abs(out[-1].end - a) < 0.3) else near.pitch
            out.append(Note(a, b, pitch, 90))
            # A syllable held over two clear pitches (a slur) keeps the second one.
            if j == n_syl - 1 and len(over) >= 2 and b - a > 0.45:
                second = sorted(over[:2], key=lambda x: x[1].start)[1]
                ov, n2 = second
                if n2.pitch != pitch and ov > 0.18 and n2.start > a + 0.12:
                    out[-1].end = n2.start
                    out.append(Note(n2.start, b, n2.pitch, 90))
    return out


def _word_notes(ns: list[ScoreNote], words, keep_rest: bool = True) -> None:
    """Put ``words`` (timed, in order) on ``ns``: each note takes the word it
    overlaps most, quick words with no note of their own ride on the next
    one, and a word that runs on over a later note leaves that note a held
    syllable (""). With ``keep_rest``, words left over at the end go on the
    last worded note, so a line's words always stay on that line."""
    wi = 0  # first word not yet sung
    last = -1  # index of the word on the previous note
    for nt in ns:
        best, best_ov = -1, 0.0
        j = max(0, last)
        while j < len(words) and words[j].start <= nt.src_end + 0.1:
            w = words[j]
            ov = min(nt.src_end, w.end + 0.1) - max(nt.src_start, w.start - 0.1)
            if ov > best_ov:
                best, best_ov = j, ov
            j += 1
        if best < 0:
            continue
        if best == last:
            nt.word = ""  # held syllable
        else:
            nt.word = " ".join(w.text for w in words[max(wi, last + 1) : best + 1])
            wi = best + 1
        last = best
    if keep_rest and wi < len(words):
        rest = " ".join(w.text for w in words[wi:])
        worded = [n for n in ns if n.word] or ns[-1:]
        if worded:
            worded[-1].word = (worded[-1].word + " " + rest).strip()


def assign_words(notes: list[ScoreNote], lines: list[LyricLine], phrases: list[Phrase]) -> None:
    """Put a lyric word (or "" for a held syllable) on each melody note.

    With lyric lines behind the phrases, each phrase only sings its own
    line's words (a line no note fell in rides on the next phrase), so a
    word can't slip into the line before or after it."""
    by_phrase: dict[int, list[ScoreNote]] = {}
    for n in notes:
        by_phrase.setdefault(n.phrase, []).append(n)
    sung = [ph for ph in sorted(phrases, key=lambda p: p.start_beat) if ph.index in by_phrase]
    per_line = bool(sung) and all(
        ph.line is not None and 0 <= ph.line < len(lines) for ph in sung
    ) and all(a.line < b.line for a, b in zip(sung, sung[1:]))
    if per_line:
        prev = -1
        for ph in sung:
            if lines[ph.line].estimated:
                prev = ph.line
                continue
            words = [w for li in range(prev + 1, ph.line + 1) if not lines[li].estimated for w in lines[li].words]
            _word_notes(by_phrase[ph.index], words)
            prev = ph.line
    else:
        timed_words = [w for ln in lines if not ln.estimated for w in ln.words]
        if timed_words:
            _word_notes(notes, timed_words, keep_rest=False)
    # Lines whose word times are guesses: spread the words over that phrase's notes.
    for ph in phrases:
        if ph.line is None or not (0 <= ph.line < len(lines)) or not lines[ph.line].estimated:
            continue
        words = [w.text for w in lines[ph.line].words]
        ns = [n for n in notes if n.phrase == ph.index]
        if not words or not ns:
            continue
        for n in ns:
            n.word = ""
        if len(words) <= len(ns):
            for j, w in enumerate(words):
                ns[int(round(j * len(ns) / len(words)))].word = w
        else:
            for k, n in enumerate(ns):
                a = int(round(k * len(words) / len(ns)))
                b = int(round((k + 1) * len(words) / len(ns)))
                n.word = " ".join(words[a:b])


def split_phrases(notes: list[ScoreNote], lines: list[LyricLine], step: float) -> list[Phrase]:
    """Group notes into sung phrases (lyric lines when we have timed lyrics)."""
    timed = [ln for ln in lines if ln.end > ln.start]
    groups: list[list[ScoreNote]] = []
    texts: list[str] = []
    if timed and len(timed) >= 2:
        idx_for = []
        for nt in notes:
            mid = 0.5 * (nt.src_start + nt.src_end)
            best = min(range(len(timed)), key=lambda i: _dist(mid, timed[i].start, timed[i].end))
            idx_for.append(best)
        # Keep line order monotonic so a stray note can't jump backwards.
        for i in range(1, len(idx_for)):
            idx_for[i] = max(idx_for[i], idx_for[i - 1])
        for nt, li in zip(notes, idx_for):
            if not groups or texts[-1] != f"{li}":
                groups.append([])
                texts.append(f"{li}")
            groups[-1].append(nt)
        line_ids = [lines.index(timed[int(t)]) for t in texts]
        texts = [timed[int(t)].text for t in texts]
    else:
        groups = segment_phrases(notes)
        texts = [""] * len(groups)
        line_ids = [None] * len(groups)
    phrases = []
    for i, (g, text, li) in enumerate(zip(groups, texts, line_ids)):
        for nt in g:
            nt.phrase = i
        phrases.append(
            Phrase(
                index=i, start_beat=g[0].beat, end_beat=g[-1].beat + g[-1].length, role="call", text=text, line=li
            )
        )
    return phrases


def segment_phrases(notes: list[ScoreNote], target: float = 8.0, max_len: float = 20.0) -> list[list[ScoreNote]]:
    """Split a melody into phrases without lyrics.

    A good break has a breath before it (a rest in the original singing), a
    held note before it, and starts near a bar line. Phrases near two bars
    of the original (8 beats) are preferred. Solved exactly by dynamic
    programming over the possible break points.
    """
    n = len(notes)
    if n == 0:
        return []
    # Typical original seconds per beat, to express gaps in beats.
    spans = [(b.beat - a.beat, b.src_start - a.src_start) for a, b in zip(notes, notes[1:]) if b.beat > a.beat]
    sec_per_beat = float(np.median([sec / bt for bt, sec in spans])) if spans else 0.5
    strength = [0.0] * (n + 1)
    for i in range(1, n):
        prev, nxt = notes[i - 1], notes[i]
        gap = max(0.0, nxt.src_start - prev.src_end) / max(1e-6, sec_per_beat)
        held = min(2.0, (prev.src_end - prev.src_start) / max(1e-6, sec_per_beat))
        to_bar = abs(nxt.beat / 2 - round(nxt.beat / 2))  # 0 on a 2-beat line
        strength[i] = 1.5 * min(gap, 2.0) + 0.6 * held - 0.8 * to_bar
    strength[n] = 3.0

    def penalty(length: float) -> float:
        if length < 2.5:
            return 50.0
        return 1.6 * abs(math.log2(length / target))

    best = [math.inf] * (n + 1)
    back = [0] * (n + 1)
    best[0] = 0.0
    for j in range(1, n + 1):
        end_beat = notes[j - 1].beat + notes[j - 1].length
        for i in range(j - 1, -1, -1):
            length = end_beat - notes[i].beat
            if length > max_len and i < j - 1:
                break
            c = best[i] + penalty(length) - strength[j]
            if c < best[j]:
                best[j], back[j] = c, i
    cuts = []
    j = n
    while j > 0:
        cuts.append((back[j], j))
        j = back[j]
    return [notes[a:b] for a, b in reversed(cuts)]


def _dist(t: float, a: float, b: float) -> float:
    return 0.0 if a <= t <= b else min(abs(t - a), abs(t - b))


def assign_roles(
    phrases: list[Phrase], notes: list[ScoreNote], lines: list[LyricLine], answer_verses: bool = True
) -> None:
    if all(p.text for p in phrases) and len(phrases) >= 2:
        fake = [LyricLine(text=p.text, start=0, end=0) for p in phrases]
        for p, r in zip(phrases, line_roles(fake, answer_verses=answer_verses)):
            p.role = r
        return
    # No lyrics: verses usually share their melody, so melodic repetition
    # can't tell verse from chorus. Alternate shantyman and crew instead.
    roles = ["call" if i % 2 == 0 else "response" for i in range(len(phrases))]
    for p, r in zip(phrases, roles):
        p.role = r


def harmonize(
    notes: list[ScoreNote],
    analysis: Analysis,
    mode: str,
    pmap,
    beats_per_bar: int,
    total: float,
    shift: float,
    phase: int,
    unwarp=lambda b: b,
) -> list[tuple[float, list[int]]]:
    tonic = analysis.tonic
    cands = chord_set(mode, analysis.is_major)
    n_bars = int(math.ceil(total / beats_per_bar))
    # Mode-mapped accompaniment chroma per output bar.
    chroma = np.asarray(analysis.beat_chroma) if analysis.beat_chroma else np.zeros((0, 12))
    move = np.arange(12)
    for pc in range(12):
        move[pc] = pmap(pc + 60) % 12

    chosen: list[tuple[float, list[int]]] = []
    prev = None
    first_melody_bar = int(notes[0].beat // beats_per_bar)
    last_melody_bar = int((notes[-1].beat + notes[-1].length - 1e-6) // beats_per_bar)
    for bar in range(n_bars):
        b0, b1 = bar * beats_per_bar, (bar + 1) * beats_per_bar
        mel = np.zeros(12)
        for nt in notes:
            ov = min(b1, nt.beat + nt.length) - max(b0, nt.beat)
            if ov > 0:
                w = ov * (1.5 if abs(nt.beat - b0) < 1e-6 else 1.0)
                mel[nt.pitch % 12] += w
        acc = np.zeros(12)
        ka = int(math.floor(unwarp(b0 - shift) + 1e-6)) + phase
        kb = int(math.ceil(unwarp(b1 - shift) - 1e-6)) + phase
        for k in range(ka, kb):
            if 0 <= k < len(chroma):
                for pc in range(12):
                    acc[move[pc]] += chroma[k][pc]
        name_scores = []
        for name, iv in cands:
            pcs = [(tonic + i) % 12 for i in iv]
            weights = (1.0, 0.8, 0.8)
            m = sum(w * mel[pc] for w, pc in zip(weights, pcs)) / (mel.sum() + 1e-9)
            # Penalise melody notes that clash with the chord.
            clash = sum(mel[pc] for pc in range(12) if pc not in pcs) / (mel.sum() + 1e-9)
            a = sum(w * acc[pc] for w, pc in zip(weights, pcs)) / (acc.sum() + 1e-9)
            s = 1.0 * m - 0.4 * clash + 0.7 * a
            if name in ("i", "I"):
                s += 0.12
            if prev == name:
                s += 0.08
            name_scores.append((s, name, iv))
        if bar < first_melody_bar or bar >= last_melody_bar or (mel.sum() == 0 and acc.sum() == 0):
            best = next(x for x in name_scores if x[1] in ("i", "I"))
        else:
            best = max(name_scores)
        prev = best[1]
        chosen.append((float(b0), voice_chord(tonic, best[2])))
    return chosen


def voice_chord(tonic: int, intervals: tuple[int, ...]) -> list[int]:
    """Root-position triad with the root between G2 and F#3 (bass) and a close voicing above."""
    root_pc = (tonic + intervals[0]) % 12
    root = 43 + ((root_pc - 43) % 12)  # 43 = G2
    upper = []
    for iv in intervals:
        pc = (tonic + iv) % 12
        p = 55 + ((pc - 55) % 12)  # within G3..F#4
        upper.append(p)
    return [root] + sorted(upper)


def build_time_map(grid: BeatGrid, warp, shift: float, phase: int, bpm: float, duration: float, stepx: float):
    """Pairs of (original seconds, output seconds) every `stepx` original beats."""
    sec_per_beat = 60.0 / bpm
    x_start = grid.to_beats(0.0) - phase
    x_end = grid.to_beats(duration) - phase
    pts = []
    x = float(math.floor(x_start))
    while x <= x_end + stepx:
        t_orig = grid.to_seconds(x + phase)
        t_new = (warp(x) + shift) * sec_per_beat
        pts.append((float(t_orig), float(t_new)))
        x += stepx
    return pts
