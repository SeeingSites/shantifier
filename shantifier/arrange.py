"""Stage 6: write the shanty band as MIDI, plus the crew's stomps and claps.

None of the original recording's accompaniment is used: the band is new,
built from the song's chords, tempo and phrase plan.

Which band plays depends on the song (see :mod:`shantifier.band`): a fast or
wordy song becomes a stamping pub shanty, a steady major song a capstan
march, a brisk minor song a slow halyard pull, and so on, and within a band
the instruments change from song to song (banjo or guitar, fiddle or tin
whistle...). Every band is General MIDI, so any GM soundfont works
(MuseScore General sounds best). What the bands share:

* **Intro**: the crew stomps alone, then the band comes in, and the lead
  instrument (fiddle, whistle, cello or harmonica) plays the song's hook
  before anyone sings.
* **Shantyman lines (calls)**: the band thins out under the shantyman so his
  words carry; the pulse never stops. Where a line is followed by a rest,
  the lead instrument answers with an echo of the end of the line.
* **Crew lines (responses and the crew's refrain)**: everyone in, the crew
  clapping; with singers the crew carries the tune alone, so their words
  stay clear (with nobody singing, the band and a "choir aahs" crew carry it).
* **Last chorus**: the band drops out for its first two bars, leaving the
  crew's voices, stamps and claps, then comes back in.
* **Ending**: a held chord with a last stomp, clap and drum stroke.

The stomps, claps and bodhran strokes are returned as a hit list for
:mod:`shantifier.percussion`, which synthesises them (soundfont claps sound
like drum machines, and General MIDI has no frame drum).
"""

from __future__ import annotations

import math
import random
import zlib
from dataclasses import dataclass, field

import numpy as np
import pretty_midi

from . import band as bands
from .types import Shanty

GM = {
    "accordion": bands.ACCORDION,
    "bandoneon": bands.BANDONEON,
    "acoustic_bass": bands.ACOUSTIC_BASS,
    "violin": bands.VIOLIN,
    "choir_aahs": bands.CHOIR,
    "whistle": bands.WHISTLE,
}
NAMES = {
    bands.ACCORDION: "Accordion",
    bands.HARMONICA: "Harmonica",
    bands.BANDONEON: "Concertina",
    bands.NYLON_GUITAR: "Guitar (fingerpicked)",
    bands.STEEL_GUITAR: "Guitar (strummed)",
    bands.ACOUSTIC_BASS: "Double bass",
    bands.VIOLIN: "Fiddle",
    bands.CELLO: "Cello",
    bands.CONTRABASS: "Bowed bass",
    bands.HARP: "Harp",
    bands.FLUTE: "Flute",
    bands.WHISTLE: "Tin whistle",
    bands.BANJO: "Banjo",
}
TAMBOURINE = 54
# Reeds and bows take ~45-60 ms to speak (MuseScore General's accordion
# reaches half volume ~45 ms in): their notes start this much early so they
# are heard on the beat.
SQUEEZE_LEAD = 0.055
SLOW_PROGRAMS = {bands.ACCORDION, bands.HARMONICA, bands.BANDONEON, bands.CELLO, bands.CONTRABASS}
# How far apart the strings of a strum sound (seconds), down and up.
STRUM_DOWN, STRUM_UP = 0.014, 0.009

SCALES = {
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "aeolian": (0, 2, 3, 5, 7, 8, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "major": (0, 2, 4, 5, 7, 9, 11),
}
# Where each lead instrument plays the tune (median pitch).
LEAD_CENTRE = {bands.VIOLIN: 74, bands.WHISTLE: 81, bands.CELLO: 55, bands.HARMONICA: 69, bands.FLUTE: 79}


@dataclass
class ArrangeOptions:
    vocals_present: bool = False  # a vocal backend sings the calls
    seed: int = 7
    humanize: bool = True


@dataclass
class Hit:
    """A body-percussion hit for :mod:`shantifier.percussion` (seconds)."""

    time: float
    kind: str  # "stomp", "clap", "bodhran" (the drum's DUM) or "tip" (its lighter strokes)
    level: float = 1.0
    people: int = 5


@dataclass
class Arrangement:
    midi: pretty_midi.PrettyMIDI
    hits: list[Hit] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)
    band: str = ""
    players: list[str] = field(default_factory=list)  # the instruments, for the plan printout


def scale_for(shanty: Shanty, is_major_hint: bool = True) -> tuple[int, ...]:
    if shanty.mode == "keep":
        return SCALES["major" if is_major_hint else "aeolian"]
    return SCALES[shanty.mode]


def third_below(p: int, tonic: int, scale: tuple[int, ...]) -> int:
    rel = (p - tonic) % 12
    if rel not in scale:
        return p - 3
    i = scale.index(rel)
    target = scale[(i - 2) % 7]
    drop = (rel - target) % 12
    return p - (drop if drop else 12)


def octave_to(pitches: list[int], centre: int) -> int:
    """Octave shift (in semitones) that puts the median pitch nearest `centre`."""
    if not pitches:
        return 0
    med = float(np.median(pitches))
    return int(12 * round((centre - med) / 12))


def chord_tones(voicing: list[int], low: int, count: int) -> list[int]:
    """`count` notes of the chord, root first, upward from the first root at
    or above `low`: how a guitar, harp or banjo would voice it."""
    root = voicing[0] % 12
    ivs = sorted({(p - root) % 12 for p in voicing})
    start = low + (root - low) % 12
    out: list[int] = []
    octave = 0
    while len(out) < count:
        for iv in ivs:
            out.append(start + 12 * octave + iv)
            if len(out) == count:
                break
        octave += 1
    return out


def bar_sections(shanty: Shanty) -> list[str]:
    """What each bar is: "intro", "call", "response", "gap" (between lines) or "outro"."""
    bpb = shanty.beats_per_bar
    n_bars = int(np.ceil(shanty.total_beats / bpb - 1e-6))
    first = min((p.start_beat for p in shanty.phrases), default=0.0)
    last = max((p.end_beat for p in shanty.phrases), default=0.0)
    out = []
    for bar in range(n_bars):
        b0, b1 = bar * bpb, (bar + 1) * bpb
        if b1 <= first + 1e-6:
            out.append("intro")
            continue
        if b0 >= last - 1e-6:
            out.append("outro")
            continue
        cover = {"call": 0.0, "response": 0.0}
        for p in shanty.phrases:
            ov = min(b1, p.end_beat) - max(b0, p.start_beat)
            if ov > 0:
                cover["response" if p.role == "response" else "call"] += ov
        if cover["response"] > 0 and cover["response"] >= 0.5 * cover["call"]:
            out.append("response")
        elif cover["call"] > 0:
            out.append("call")
        else:
            out.append("gap")
    return out


def song_key(shanty: Shanty) -> int:
    """A number fixed for a song, so its instrument choices stay the same
    from run to run but differ between songs."""
    sig = f"{shanty.tonic}:{round(shanty.bpm)}:{len(shanty.melody)}:" + ",".join(
        str(n.pitch) for n in shanty.melody[:24]
    )
    return zlib.crc32(sig.encode())


def build_arrangement(shanty: Shanty, opts: ArrangeOptions | None = None, is_major_hint: bool = True) -> Arrangement:
    opts = opts or ArrangeOptions()
    rng = random.Random(opts.seed)
    spb = 60.0 / shanty.bpm  # seconds per output beat
    six8 = shanty.style == "6/8"
    kind = getattr(shanty, "band", "") or bands.band_for_style(shanty.style, shanty.is_major)
    spec = bands.BANDS[kind]
    key = song_key(shanty)
    # MIDI tempo counts quarter notes; a 6/8 beat is a dotted quarter.
    pm = pretty_midi.PrettyMIDI(initial_tempo=shanty.bpm * (1.5 if six8 else 1.0))
    num, den = {"6/8": (6, 8), "4/4": (4, 4), "3/4": (3, 4)}[shanty.style]
    pm.time_signature_changes.append(pretty_midi.TimeSignature(num, den, 0.0))
    hits: list[Hit] = []

    def t(beat: float) -> float:
        jitter = rng.uniform(-0.007, 0.007) if opts.humanize else 0.0
        return max(0.0, beat * spb + jitter)

    def vel(v: float) -> int:
        j = rng.randint(-6, 6) if opts.humanize else 0
        return int(np.clip(v + j, 1, 127))

    def note(inst, v, p, b0, b1, lead=None):
        s = t(b0)
        if lead is None:
            lead = SQUEEZE_LEAD if inst.program in SLOW_PROGRAMS and not inst.is_drum else 0.0
        s = max(0.0, s - lead)
        inst.notes.append(pretty_midi.Note(vel(v), int(p), s, max(s + 0.05, b1 * spb - 0.012 - lead)))

    def strum(inst, v, pitches, beat, length, down=True):
        """All the strings, a few ms apart: low to high on a downstroke,
        high to low (and lighter, top strings only) on an upstroke."""
        s0 = t(beat)
        order = pitches if down else list(reversed(pitches))[:3]
        gap = STRUM_DOWN if down else STRUM_UP
        end = (beat + length) * spb - 0.01
        for k, p in enumerate(order):
            s = s0 + k * gap
            inst.notes.append(pretty_midi.Note(vel(v - 2 * k), int(p), s, max(s + 0.05, end)))

    def drum(p, v, beat, length=0.1):
        s = t(beat)
        drums.notes.append(pretty_midi.Note(vel(v), p, s, s + length))

    def hit(beat, kind_, level, people=5):
        jitter = rng.uniform(-0.006, 0.006) if opts.humanize else 0.0
        hits.append(Hit(max(0.0, beat * spb + jitter), kind_, level, people))

    def player(program: int, name: str | None = None) -> pretty_midi.Instrument:
        return pretty_midi.Instrument(program, name=name or NAMES.get(program, f"Program {program}"))

    rhythm_prog = bands.pick(spec.rhythm, key, 1)
    chords_prog = bands.pick(spec.chords, key, 2)
    # The lead suits the tune's register: a high tune gets the whistle or
    # fiddle, a low one the harmonica or cello.
    by_height = sorted(spec.lead, key=lambda p: -LEAD_CENTRE.get(p, 74))
    median = float(np.median([n.pitch for n in shanty.melody])) if shanty.melody else 60.0
    lead_prog = by_height[int(np.clip((70 - median) // 5, 0, len(by_height) - 1))]
    if lead_prog == chords_prog and len(by_height) > 1:  # the fiddle holds the chords: another lead
        others = [p for p in by_height if p != chords_prog]
        lead_prog = others[int(np.clip((70 - median) // 5, 0, len(others) - 1))]
    bass_prog = bands.pick(spec.bass, key, 4)
    if kind == "stomp":
        # The pub shanty's one colour on the crew lines: a quiet accordion
        # chord, a fiddle holding the fifth, or a banjo chopping the offbeats.
        colour = ("accordion", "fiddle", "banjo")[bands.pick((0, 1, 2), key, 5)]
        rhythm_prog = bands.BANJO if colour == "banjo" else 0
        chords_prog = bands.VIOLIN if colour == "fiddle" else bands.ACCORDION
    rhythm = player(rhythm_prog) if rhythm_prog else None
    chords_name = NAMES[chords_prog] + (
        (" (drone)" if kind == "stomp" else " (double stops)") if chords_prog == bands.VIOLIN else ""
    )
    chords = player(chords_prog, chords_name)
    lead = player(lead_prog)
    bass = player(bass_prog)
    cello = player(bands.CELLO, "Cello (low strings)")  # the halyard's and forebitter's low strings
    tune = player(bands.BANDONEON, "Concertina (tune)")  # instrumental versions only
    crew_pad = player(bands.CHOIR, "Crew (aahs)")
    crew_harm = player(bands.CHOIR, "Crew harmony (aahs)")
    drums = pretty_midi.Instrument(0, is_drum=True, name="Tambourine")

    bpb = shanty.beats_per_bar
    sub = shanty.subdivision
    eighth = 1.0 / sub
    sections = bar_sections(shanty)
    n_bars = len(sections)
    roles = {p.index: p.role for p in shanty.phrases}
    scale = scale_for(shanty, is_major_hint)
    pitches = [n.pitch for n in shanty.melody]
    lead_shift = octave_to(pitches, LEAD_CENTRE.get(lead_prog, 74))
    tune_shift = octave_to(pitches, 67)
    pad_shift = octave_to(pitches, 60)
    first_response_bar = next((i for i, s in enumerate(sections) if s == "response"), n_bars)
    last_response_bar = max((i for i, s in enumerate(sections) if s == "response"), default=-1)
    # The last chorus: the final run of crew bars (gaps inside it included).
    final_chorus = last_response_bar
    while final_chorus > 0 and sections[final_chorus - 1] in ("response", "gap"):
        final_chorus -= 1
    if final_chorus < 0:
        final_chorus = n_bars
    # The last crew passage long enough to come back from (four bars or
    # more, after an earlier one) opens with two bars of the crew alone:
    # voices, stamps and claps.
    runs, start = [], None
    for i, sec in enumerate(sections + ["end"]):
        if sec == "response" and start is None:
            start = i
        elif sec not in ("response", "gap") and start is not None:
            end = i
            while sections[end - 1] == "gap":
                end -= 1
            runs.append((start, end))
            start = None
    breakdown = set()
    for a, b in reversed(runs):
        if b - a >= 4 and a > first_response_bar:
            breakdown = {a, a + 1}
            break
    else:
        # No long chorus late in the song: the band drops out under the
        # crew's last answer instead, and comes back for the ending.
        if len(runs) > 1 and runs[-1][0] > first_response_bar:
            a = runs[-1][0]
            breakdown = {a, a + 1}
    chord_at = {int(round(b / bpb)): v for b, v in shanty.chords}
    home = shanty.chords[0][1] if shanty.chords else [36 + shanty.tonic, 48 + shanty.tonic, 52 + shanty.tonic]
    intro_bars = sum(1 for s in sections if s == "intro")
    band_in = intro_bars // 2  # stomps alone for the first half of the intro

    # ---- the tune, carried by the band only when nobody sings
    if not opts.vocals_present:
        for n in shanty.melody:
            role = roles.get(n.phrase, "call")
            b0, b1 = n.beat, n.beat + n.length
            if role == "response":
                note(tune, n.velocity - 14, n.pitch + tune_shift, b0, b1)
                note(crew_pad, n.velocity, n.pitch + pad_shift, b0, b1)
                note(crew_harm, n.velocity - 14, third_below(n.pitch + pad_shift, shanty.tonic, scale), b0, b1)
            else:
                note(lead, n.velocity, n.pitch + lead_shift, b0, b1)

    # ---- the lead plays the hook in the intro, so the song is known before anyone sings
    if opts.vocals_present and shanty.melody:
        hook = next((p for p in shanty.phrases if getattr(p, "refrain", False)), None)
        hook = hook or next((p for p in shanty.phrases if p.role == "response"), None)
        first_sung = min(n.beat for n in shanty.melody)
        if hook is not None:
            line = sorted((n for n in shanty.melody if n.phrase == hook.index), key=lambda n: n.beat)
            span = line[-1].beat + line[-1].length - line[0].beat if line else 0.0
            start = math.floor((first_sung - span - eighth) / bpb) * bpb
            if line and start >= 0:
                for n in line:
                    b0 = start + n.beat - line[0].beat
                    note(lead, 82, n.pitch + lead_shift, b0, min(b0 + n.length, first_sung - eighth))

    # ---- answers: the lead echoes the end of each shantyman line in the rest after it
    if opts.vocals_present:
        ordered = sorted(shanty.phrases, key=lambda p: p.start_beat)
        for i, p in enumerate(ordered):
            if p.role != "call":
                continue
            nxt = ordered[i + 1].start_beat if i + 1 < len(ordered) else p.end_beat + 2 * bpb
            room = min(nxt - p.end_beat - eighth, 2.0 * bpb)
            tail = [n for n in shanty.melody if n.phrase == p.index][-4:]
            if room < 1.0 or not tail:
                continue
            offset = round((p.end_beat + eighth - tail[0].beat) / eighth) * eighth
            for n in tail:
                b0 = n.beat + offset
                if b0 >= p.end_beat + room:
                    break
                note(lead, 76, n.pitch + lead_shift, b0, min(b0 + n.length, p.end_beat + room))

    # ---- per bar: the band's groove, and the crew's stomps and claps
    groove = GROOVES[kind]
    ctx = _Bar(
        note=note, strum=strum, hit=hit, drum=drum, rhythm=rhythm, chords=chords, bass=bass, cello=cello,
        bpb=bpb, sub=sub, eighth=eighth, half=shanty.bpm >= 120, key=key, swell=[],
    )
    outro_bar = sections.index("outro") if "outro" in sections else n_bars
    for bar, sec in enumerate(sections):
        b0 = bar * bpb
        voicing = chord_at.get(bar, home)
        if sec == "outro":
            if bar == outro_bar:
                end = shanty.total_beats - 0.25
                # A held home chord: everyone on it, a last stomp and clap.
                held = chord_tones(home, 55 if chords_prog == bands.VIOLIN else 52, 4)
                if not (kind == "stomp" and rhythm is not None):  # the pub stomp keeps to its one colour
                    for p in held[1:]:
                        note(chords, 84, p, b0, end)
                if rhythm is not None:
                    strum(rhythm, 88, chord_tones(home, 48 if rhythm_prog == bands.HARP else 52, 5), b0, end - b0)
                note(bass, 96, home[0], b0, end)
                note(lead, 74, held[-1] + (0 if lead_prog == bands.CELLO else 12), b0, end)
                hit(b0, "bodhran", 1.2, 1)
                hit(b0, "stomp", 1.25, 7)
                hit(b0, "clap", 1.1, 7)
            continue
        playing = not (sec == "intro" and bar < band_in) and bar not in breakdown
        full = sec == "response" or (sec == "intro" and playing) or (sec == "gap" and bar > first_response_bar)
        crew_in = bar >= first_response_bar or (sec == "intro" and playing)
        groove(ctx, b0, voicing, full=full, playing=playing, crew_in=crew_in, crew=sec == "response")

    # The halyard's concertina swells into each heave.
    for start, length in ctx.swell:
        s = max(0.0, start * spb - SQUEEZE_LEAD)
        for k in range(7):
            chords.control_changes.append(pretty_midi.ControlChange(11, int(64 + 60 * k / 6), s + k * length * spb * 0.6 / 6))
    chords.control_changes.sort(key=lambda c: c.time)

    for inst in (rhythm, chords, lead, bass, cello, tune, crew_pad, crew_harm):
        if inst is not None:
            untangle(inst)

    # Channel volume (CC7), pan (CC10) and reverb send (CC91).
    layout = [
        (rhythm, 104, 40),
        (chords, 100 if kind != "stomp" else 88, 82),
        (lead, 112, 92),
        (bass, 96, 64),
        (cello, 92, 56),
        (tune, 108, 44),
        (crew_pad, 112, 58),
        (crew_harm, 96, 70),
        (drums, 100, 60),
    ]
    used = []
    for inst, level, pan in layout:
        if inst is not None and inst.notes:
            for num_, val in ((7, level), (10, pan), (91, 34)):
                inst.control_changes.insert(0, pretty_midi.ControlChange(num_, val, 0.0))
            pm.instruments.append(inst)
            used.append(inst.name)
    return Arrangement(pm, sorted(hits, key=lambda h: h.time), sections, kind, used)


def untangle(inst: pretty_midi.Instrument) -> None:
    """No note may still be sounding when the same pitch starts again: the
    synth's note-off for the old note would silence the new one (a held
    chord struck a little early for its slow attack was cut to a blip).
    A note that runs into its own repeat ends 5 ms before it."""
    last: dict[int, pretty_midi.Note] = {}
    for n in sorted(inst.notes, key=lambda n: n.start):
        prev = last.get(n.pitch)
        if prev is not None and prev.end > n.start - 0.005:
            prev.end = max(prev.start + 0.02, n.start - 0.005)
        last[n.pitch] = n


@dataclass
class _Bar:
    """What a groove writer needs to play one bar."""

    note: object
    strum: object
    hit: object
    drum: object
    rhythm: pretty_midi.Instrument | None
    chords: pretty_midi.Instrument
    bass: pretty_midi.Instrument
    cello: pretty_midi.Instrument
    bpb: int
    sub: int
    eighth: float
    half: bool  # a fast song: the crew stamps every other beat
    key: int
    swell: list  # (start beat, length) of each halyard swell


def _fifth(root: int) -> int:
    return root + 7 if root + 7 <= 55 else root - 5


def _held(c: _Bar, b0: float, voicing: list[int], v: float, low: int = 53) -> None:
    if c.chords.program == bands.VIOLIN:  # a fiddle holds a double stop, not a squeezebox chord
        for p in chord_tones(voicing, max(low, 55), 3)[1:]:
            c.note(c.chords, v - 6, p, b0, b0 + c.bpb)
        return
    for p in chord_tones(voicing, low, 4)[1:]:
        c.note(c.chords, v, p, b0, b0 + c.bpb)


def _strum_shape(c: _Bar, voicing: list[int]) -> list[int]:
    banjo = c.rhythm.program == bands.BANJO
    return chord_tones(voicing, 55 if banjo else 52, 4 if banjo else 5)


def _jig(c: _Bar, b0, voicing, full, playing, crew_in, crew):
    """6/8 forecastle jig: guitar or banjo strumming the lilt (down on the
    beat, up on its last eighth), accordion holding the chord, bass on the
    beats, bodhran DUM-da-da, stomps on the beats and a clap on the second."""
    root = voicing[0]
    for b in range(c.bpb):
        beat = b0 + b
        c.hit(beat, "stomp", 1.0 if b == 0 else 0.8)
        if b % 2 == 1 and crew_in:
            c.hit(beat, "clap", 1.0 if full else 0.7)
    if not playing:
        return
    shape = _strum_shape(c, voicing)
    rolls = c.rhythm.program == bands.BANJO  # the banjo picks rolls; the guitar strums
    tones = chord_tones(voicing, 55 if rolls else 52, 6)
    for b in range(c.bpb):
        beat = b0 + b
        if rolls and full:
            # A forward roll, one string per eighth: root-fifth-octave, then up and back.
            for k, idx in enumerate(((0, 2, 3), (4, 3, 5))[b % 2]):
                s = beat + k * c.eighth
                c.note(c.rhythm, 80 if k == 0 else 66, tones[idx], s, s + 1.5 * c.eighth)
        elif rolls:  # under the shantyman: one low string per beat
            c.note(c.rhythm, 66, tones[0 if b % 2 == 0 else 2], beat, beat + 2.5 * c.eighth)
        elif full:
            c.strum(c.rhythm, 84, shape, beat, 2 * c.eighth, down=True)
            c.strum(c.rhythm, 66, shape, beat + 2 * c.eighth, c.eighth, down=False)
        else:  # under the shantyman: one soft downstroke per beat
            c.strum(c.rhythm, 62, shape[:3], beat, 2.5 * c.eighth, down=True)
        c.note(c.bass, 92 if full else 76, root if b % 2 == 0 else _fifth(root), beat, beat + 2.4 * c.eighth)
        c.hit(beat, "bodhran", (1.0 if b == 0 else 0.85) * (1 if full else 0.8), 1)
        c.hit(beat + c.eighth, "tip", 0.5 if full else 0.38, 1)
        c.hit(beat + 2 * c.eighth, "tip", 0.75 if full else 0.55, 1)
        if crew:
            c.drum(TAMBOURINE, 46, beat, 0.08)
    if full:
        _held(c, b0, voicing, 66)


def _forebitter(c: _Bar, b0, voicing, full, playing, crew_in, crew):
    """Minor 6/8 sea ballad: fingerpicked guitar or harp (root-fifth-octave,
    then back down), a cello under it, the accordion only with the crew, a
    soft bodhran on the bar and the crew clapping only on their lines."""
    root = voicing[0]
    c.hit(b0, "stomp", 0.9)
    if crew:
        for b in range(1, c.bpb):
            c.hit(b0 + b, "clap", 0.8)
    if not playing:
        return
    tones = chord_tones(voicing, 45 if c.rhythm.program == bands.NYLON_GUITAR else 48, 6)
    patterns = ((0, 2, 3), (4, 3, 2))
    for b in range(c.bpb):
        for k, idx in enumerate(patterns[b % 2]):
            s = b0 + b + k * c.eighth
            c.note(c.rhythm, (78 if k == 0 else 66) - (0 if full else 8), tones[idx], s, s + (3 - k) * c.eighth)
    c.note(c.cello, 72 if full else 62, root + 12 if root + 12 <= 52 else root, b0, b0 + c.bpb)
    c.note(c.bass, 84 if full else 74, root if root >= 31 else root + 12, b0, b0 + 0.9)  # the bottom: a plucked root on one
    c.hit(b0, "bodhran", 0.8 if full else 0.6, 1)
    if full:
        for b in range(1, c.bpb):
            c.hit(b0 + b, "tip", 0.5, 1)
        _held(c, b0, voicing, 56)


def _capstan(c: _Bar, b0, voicing, full, playing, crew_in, crew):
    """Capstan march in 4/4: banjo or guitar strumming D, DU, -U, DU; bass on
    one and three; the concertina holding the chord with the crew; stamps on
    every beat (heavier on one and three), claps on two and four."""
    root = voicing[0]
    for b in range(c.bpb):
        beat = b0 + b
        if b % 2 == 0:
            c.hit(beat, "stomp", 1.0 if b == 0 else 0.9)
        else:
            c.hit(beat, "stomp", 0.55)
            if crew_in:
                c.hit(beat, "clap", 1.0 if full else 0.7)
    if not playing:
        return
    shape = _strum_shape(c, voicing)
    # Eighth positions in the bar and stroke direction (the "folk strum").
    if c.bpb == 4:
        pattern = [(0, True), (2, True), (3, False), (5, False), (6, True), (7, False)]
    else:
        pattern = [(2 * b + h, h == 0) for b in range(c.bpb) for h in (0, 1)]
    for pos, down in pattern:
        s = b0 + pos * c.eighth
        c.strum(c.rhythm, (82 if down else 64) - (0 if full else 12), shape, s, c.eighth * (1.6 if down else 0.9), down=down)
    for b in range(0, c.bpb, 2):
        c.note(c.bass, 92 if b == 0 else 84, root if b == 0 else _fifth(root), b0 + b, b0 + b + 0.8)
        c.hit(b0 + b, "bodhran", (1.0 if b == 0 else 0.85) * (1 if full else 0.75), 1)
        if b + 1 < c.bpb:
            c.hit(b0 + b + 1, "tip", 0.55 if full else 0.4, 1)
            if full:
                c.hit(b0 + b + 1.5, "tip", 0.45, 1)
    if full:
        _held(c, b0, voicing, 64)


def _stomp(c: _Bar, b0, voicing, full, playing, crew_in, crew):
    """The stamping pub shanty: stamp on one and three, clap on two and four
    (on a fast song stamp on one, clap on three), a low bass "bom" with the
    stamps, and on the crew lines one quiet colour: an accordion chord, a
    fiddle holding the fifth, or a banjo chopping the offbeats."""
    root = voicing[0]
    step = 2 if c.half and c.bpb == 4 else 1
    for b in range(0, c.bpb, step):
        beat = b0 + b
        if (b // step) % 2 == 0:
            c.hit(beat, "stomp", 1.15 if b == 0 else 1.0, 7 if full else 5)
        else:
            c.hit(beat, "clap", 1.05 if full else 0.85, 7 if full else 5)
    if not playing:
        return
    for b in range(0, c.bpb, 2 * step if c.bpb == 4 else c.bpb):
        c.note(c.bass, 96 if b == 0 else 86, root, b0 + b, b0 + b + 0.9 * step)
    if not full:
        # Under the shantyman: a soft bodhran keeps the stamps company.
        for b in range(c.bpb):
            c.hit(b0 + b + 0.5, "tip", 0.35, 1)
        return
    if c.chords.program == bands.VIOLIN:
        for p in (root + 12, root + 19):
            c.note(c.chords, 60, p if p >= 55 else p + 12, b0, b0 + c.bpb)
    elif c.rhythm is not None:
        shape = chord_tones(voicing, 55, 4)
        for b in range(c.bpb):
            if c.half and c.bpb == 4:
                if b % 2 == 1:  # the skank on two and four
                    c.strum(c.rhythm, 70, shape, b0 + b, 0.4, down=True)
            elif b % 2 == 1:  # a chop on two and four, with the claps (on every off-eighth it was a polka)
                c.strum(c.rhythm, 64, shape, b0 + b, 0.3, down=True)
    else:
        _held(c, b0, voicing, 58, low=48)


def _halyard(c: _Bar, b0, voicing, full, playing, crew_in, crew):
    """The slow halyard pull: a bowed bass holding the root under the
    shantyman and one heavy stamp on the first beat (the pull); on the crew's
    lines the concertina swells into the chord, a cello holds the fifth, and
    the crew stamps on one and claps halfway through the bar."""
    root = voicing[0]
    c.hit(b0, "stomp", 1.25 if full else 0.95, 7 if full else 5)
    clap_at = c.bpb // 2 if c.bpb % 2 == 0 else c.bpb - 1
    if crew_in and (full or not c.half):
        c.hit(b0 + clap_at, "clap", 1.05 if full else 0.65, 7 if full else 5)
    if not playing:
        return
    c.note(c.bass, 74 if full else 66, root if root >= 28 else root + 12, b0, b0 + c.bpb)
    if full:
        c.hit(b0, "bodhran", 1.1, 1)
        _held(c, b0, voicing, 64)
        c.swell.append((b0, c.bpb))
        fifth = root + 19 if root + 19 <= 57 else root + 7
        c.note(c.cello, 66, fifth, b0, b0 + c.bpb)
        c.note(c.cello, 62, fifth - 7, b0, b0 + c.bpb)
    else:
        # Under the shantyman: the drum marks the pull, softly, and the
        # cello holds the chord's fifth low and quiet, so it isn't a bass alone.
        c.hit(b0, "bodhran", 0.65, 1)
        c.hit(b0 + clap_at, "tip", 0.45, 1)
        c.hit(b0 + clap_at + 1, "tip", 0.3, 1)
        c.note(c.cello, 50, root + 7 if root + 7 >= 36 else root + 19, b0, b0 + c.bpb)


def _waltz(c: _Bar, b0, voicing, full, playing, crew_in, crew):
    """The sea waltz: harp or guitar arpeggios across the bar, bass on one,
    concertina holding the chord with the crew, a stamp on one and claps on
    the other beats."""
    root = voicing[0]
    c.hit(b0, "stomp", 1.0)
    if crew_in:
        for b in range(1, c.bpb):
            c.hit(b0 + b, "clap", 0.9 if full else 0.6)
    if not playing:
        return
    tones = chord_tones(voicing, 48 if c.rhythm.program == bands.HARP else 45, 6)
    order = (0, 2, 3, 4, 3, 2, 1, 2)
    for k in range(c.bpb * c.sub):
        s = b0 + k * c.eighth
        c.note(c.rhythm, (76 if k == 0 else 62) - (0 if full else 8), tones[order[k % len(order)]], s, s + 2 * c.eighth)
    c.note(c.bass, 90 if full else 76, root, b0, b0 + 0.9)
    if full:
        c.hit(b0, "bodhran", 0.9, 1)
        _held(c, b0, voicing, 62)


GROOVES = {
    "jig": _jig,
    "forebitter": _forebitter,
    "capstan": _capstan,
    "stomp": _stomp,
    "halyard": _halyard,
    "waltz": _waltz,
}


def build_midi(shanty: Shanty, opts: ArrangeOptions | None = None, is_major_hint: bool = True) -> pretty_midi.PrettyMIDI:
    """The band as MIDI, without the body percussion."""
    return build_arrangement(shanty, opts, is_major_hint).midi


def melody_midi(shanty: Shanty) -> pretty_midi.PrettyMIDI:
    """The bare tune (with lyric events) for vocal backends."""
    spb = 60.0 / shanty.bpm
    pm = pretty_midi.PrettyMIDI(initial_tempo=shanty.bpm * (1.5 if shanty.style == "6/8" else 1.0))
    inst = pretty_midi.Instrument(GM["choir_aahs"], name="Melody")
    for n in shanty.melody:
        s, e = n.beat * spb, (n.beat + n.length) * spb
        inst.notes.append(pretty_midi.Note(n.velocity, n.pitch, s, e))
        if n.word:
            pm.lyrics.append(pretty_midi.Lyric(n.word, s))
    pm.instruments.append(inst)
    return pm
