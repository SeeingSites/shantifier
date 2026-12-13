"""Stage 6: write the shanty band as MIDI, plus the crew's stomps and claps.

None of the original recording's accompaniment is used: the band is new,
built from the song's chords, tempo and phrase plan.

How the band is laid out (General MIDI, so any GM soundfont works;
MuseScore General sounds best):

* **Intro**: the crew stomps alone, then squeezebox, bass and bodhran come
  in on the home chord.
* **Shantyman lines (calls)**: lighter, the way a shantyman leads: stomps, a
  low squeezebox drone, and a quiet version of the groove (soft bass,
  squeezebox stabs on the off-eighths, a light bodhran), so the jig lilt
  never drops. Where a line is followed by a rest, the fiddle answers with
  an echo of the end of the line.
* **Crew lines (responses and the crew's refrain)**: everyone in:
  squeezebox "oom-pah" (bass on the beat, chord on the off-eighths),
  bodhran, tambourine, crew claps; with singers the crew carries the tune
  alone, so their words stay clear (with nobody singing, the squeezebox,
  fiddle and a tin whistle on the last chorus carry it).
* **Intro**: the fiddle plays the song's hook before anyone sings.
* **Ending**: a held chord with a last stomp, clap and drum stroke.

6/8 is a swinging jig feel (stomp on each dotted-quarter beat, clap on the
second); 4/4 is the stomp-stomp-clap groove; 3/4 stomps on one and claps on
two and three. When no vocal backend sings, the fiddle and a "choir aahs"
crew carry the tune instead.

The stomps, claps and bodhran strokes are returned as a hit list for
:mod:`shantifier.percussion`, which synthesises them (soundfont claps sound
like drum machines, and General MIDI has no frame drum).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np
import pretty_midi

from .types import Shanty

GM = {
    "accordion": 21,
    "bandoneon": 23,
    "acoustic_bass": 32,
    "violin": 40,
    "choir_aahs": 52,
    "whistle": 78,
}
TAMBOURINE = 54
# The soundfont's accordion reaches half volume ~45 ms after a note starts
# and peaks ~58 ms in, so its off-beat chords were heard late and the 6/8
# lilt blurred into 2/4; its notes start this much early to land on time.
SQUEEZE_LEAD = 0.055
# A chord struck again right after itself (the second off-eighth of a 6/8
# beat) speaks later still, the reed not yet at rest: give it more lead.
RESTRIKE_LEAD = 0.035


def _restrike(o: int, sub: int) -> float:
    return RESTRIKE_LEAD if sub == 3 and o == 2 else 0.0

SCALES = {
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "aeolian": (0, 2, 3, 5, 7, 8, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "major": (0, 2, 4, 5, 7, 9, 11),
}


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


def build_arrangement(shanty: Shanty, opts: ArrangeOptions | None = None, is_major_hint: bool = True) -> Arrangement:
    opts = opts or ArrangeOptions()
    rng = random.Random(opts.seed)
    spb = 60.0 / shanty.bpm  # seconds per output beat
    six8 = shanty.style == "6/8"
    waltz = shanty.beats_per_bar == 3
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

    def note(inst, v, p, b0, b1, early=0.0):
        s = t(b0)
        if inst in slow:  # the reed takes ~55 ms to speak: start it early so it sounds on the beat
            s = max(0.0, s - SQUEEZE_LEAD - early)
        inst.notes.append(pretty_midi.Note(vel(v), int(p), s, max(s + 0.05, b1 * spb - 0.012)))

    def drum(p, v, beat, length=0.1):
        s = t(beat)
        drums.notes.append(pretty_midi.Note(vel(v), p, s, s + length))

    def hit(beat, kind, level, people=5):
        jitter = rng.uniform(-0.006, 0.006) if opts.humanize else 0.0
        hits.append(Hit(max(0.0, beat * spb + jitter), kind, level, people))

    squeeze = pretty_midi.Instrument(GM["accordion"], name="Squeezebox (chords)")
    squeeze_tune = pretty_midi.Instrument(GM["bandoneon"], name="Squeezebox (tune)")
    drone = pretty_midi.Instrument(GM["accordion"], name="Squeezebox (drone)")
    fiddle = pretty_midi.Instrument(GM["violin"], name="Fiddle")
    whistle = pretty_midi.Instrument(GM["whistle"], name="Tin whistle")
    bass = pretty_midi.Instrument(GM["acoustic_bass"], name="Double bass")
    crew_pad = pretty_midi.Instrument(GM["choir_aahs"], name="Crew (aahs)")
    crew_harm = pretty_midi.Instrument(GM["choir_aahs"], name="Crew harmony (aahs)")
    drums = pretty_midi.Instrument(0, is_drum=True, name="Tambourine")
    slow = (squeeze, squeeze_tune, drone)

    bpb = shanty.beats_per_bar
    sub = shanty.subdivision
    eighth = 1.0 / sub
    sections = bar_sections(shanty)
    n_bars = len(sections)
    roles = {p.index: p.role for p in shanty.phrases}
    scale = scale_for(shanty, is_major_hint)
    pitches = [n.pitch for n in shanty.melody]
    fid_shift = octave_to(pitches, 74)  # fiddle around D5
    acc_shift = octave_to(pitches, 67)
    whistle_shift = octave_to(pitches, 81)
    pad_shift = octave_to(pitches, 60)
    first_response_bar = next((i for i, s in enumerate(sections) if s == "response"), n_bars)
    last_response_bar = max((i for i, s in enumerate(sections) if s == "response"), default=-1)
    # The last chorus: the final run of crew bars (gaps inside it included).
    final_chorus = last_response_bar
    while final_chorus > 0 and sections[final_chorus - 1] in ("response", "gap"):
        final_chorus -= 1
    if final_chorus < 0:
        final_chorus = n_bars
    chord_at = {int(round(b / bpb)): v for b, v in shanty.chords}
    home = shanty.chords[0][1] if shanty.chords else [36 + shanty.tonic, 48 + shanty.tonic, 52 + shanty.tonic]
    intro_bars = sum(1 for s in sections if s == "intro")
    band_in = intro_bars // 2  # stomps alone for the first half of the intro

    # ---- the tune: doubled by instruments on crew lines; carried by them when nobody sings
    for n in shanty.melody:
        role = roles.get(n.phrase, "call")
        bar = int(n.beat // bpb)
        b0, b1 = n.beat, n.beat + n.length
        if role == "response":
            # With singers the crew carries the tune alone: doubled (even by
            # the tin whistle an octave up), the band masked their words.
            if opts.vocals_present:
                continue
            note(squeeze_tune, n.velocity - 14, n.pitch + acc_shift, b0, b1)
            note(fiddle, n.velocity - 16, n.pitch + fid_shift, b0, b1)
            if bar >= final_chorus:
                note(whistle, n.velocity - 22, n.pitch + whistle_shift, b0, b1)
            if not opts.vocals_present:
                note(crew_pad, n.velocity, n.pitch + pad_shift, b0, b1)
                note(crew_harm, n.velocity - 14, third_below(n.pitch + pad_shift, shanty.tonic, scale), b0, b1)
        elif not opts.vocals_present:
            note(fiddle, n.velocity, n.pitch + fid_shift, b0, b1)

    # ---- the fiddle plays the hook in the intro, so the song is known before anyone sings
    if opts.vocals_present and shanty.melody:
        hook = next((p for p in shanty.phrases if getattr(p, "refrain", False)), None)
        hook = hook or next((p for p in shanty.phrases if p.role == "response"), None)
        first_sung = min(n.beat for n in shanty.melody)
        if hook is not None:
            tune = sorted((n for n in shanty.melody if n.phrase == hook.index), key=lambda n: n.beat)
            span = tune[-1].beat + tune[-1].length - tune[0].beat if tune else 0.0
            start = math.floor((first_sung - span - eighth) / bpb) * bpb
            if tune and start >= 0:
                for n in tune:
                    b0 = start + n.beat - tune[0].beat
                    note(fiddle, 80, n.pitch + fid_shift, b0, min(b0 + n.length, first_sung - eighth))

    # ---- fiddle answers: echo the end of each shantyman line in the rest after it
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
                note(fiddle, 74, n.pitch + fid_shift, b0, min(b0 + n.length, p.end_beat + room))

    # ---- per bar: squeezebox, bass, bodhran, stomps and claps
    outro_bar = sections.index("outro") if "outro" in sections else n_bars
    for bar, sec in enumerate(sections):
        b0 = bar * bpb
        voicing = chord_at.get(bar, home)
        root, upper = voicing[0], list(voicing[1:])
        fifth = root + 7 if root + 7 <= 55 else root - 5
        later = bar > first_response_bar
        if sec == "outro":
            if bar == outro_bar:
                end = shanty.total_beats - 0.25
                # A held home chord: everyone on it, a last stomp and clap.
                for p in home[1:]:
                    note(squeeze, 90, p, b0, end)
                note(bass, 100, home[0], b0, end)
                note(fiddle, 78, home[-1] + 12, b0, end)
                note(drone, 70, home[0] + 12, b0, end)
                hit(b0, "bodhran", 1.2, 1)
                hit(b0, "stomp", 1.25, 7)
                hit(b0, "clap", 1.1, 7)
            continue

        band = not (sec == "intro" and bar < band_in)
        full = sec == "response" or (sec == "intro" and band) or (sec == "gap" and later)
        for b in range(bpb):
            beat = b0 + b
            down = b == 0
            # Stomps and claps from the first bar to the last.
            if six8:
                hit(beat, "stomp", 1.0 if down else 0.8)
                if not down and (full or later):
                    hit(beat, "clap", 1.0 if full else 0.7)
            elif waltz:
                if down:
                    hit(beat, "stomp", 1.0)
                elif full or later:
                    hit(beat, "clap", 0.9 if full else 0.65)
            else:
                if b % 2 == 0:
                    hit(beat, "stomp", 1.0 if down else 0.9)
                elif full or later:
                    hit(beat, "clap", 1.0 if full else 0.7)
                    if full and sec == "response":
                        hit(beat - 0.5, "stomp", 0.6)  # stomp-stomp-clap

            if not band:
                continue
            if full:
                # Oom-pah: bass on the beat, squeezebox chord on the off-eighths.
                if not waltz or down:
                    bp = root if b % 2 == 0 else fifth
                    note(bass, 94 if down else 84, bp, beat, beat + eighth * (1.8 if six8 else 1.4))
                offs = (0,) if waltz and not down else () if waltz else (1, 2) if six8 else (1,)
                for o in offs:
                    s = beat + o * eighth
                    for p in upper:
                        note(squeeze, 74 if o < 2 else 68, p, s, s + eighth * (0.45 if _restrike(o + 1, sub) else 0.7), early=_restrike(o, sub))
                # Bodhran: DUM-da-da (6/8) or DUM-da (4/4) on every beat.
                hit(beat, "bodhran", 1.0 if down else 0.85, 1)
                for o in range(1, sub):
                    hit(beat + o * eighth, "tip", 0.55 + 0.25 * (o == sub - 1), 1)
                if sec == "response" and (six8 or waltz and down or not six8 and not waltz and b % 2 == 1):
                    # On the beat (6/8, 3/4) or with the claps on 2 and 4, so it
                    # marks the pulse instead of pulling it onto the weak eighths.
                    drum(TAMBOURINE, 48, beat, 0.08)
            else:
                # Under the shantyman: a held squeezebox drone and a light
                # version of the groove (soft bass, chord stabs on the
                # off-eighths, a quiet bodhran lilt), so the jig never stops.
                if down:
                    end = b0 + bpb
                    note(drone, 60, root, b0, end)
                    note(drone, 52, root + 7 if root + 7 < 60 else root - 5, b0, end)
                if not waltz or down:
                    note(bass, 80 if down else 72, root if b % 2 == 0 else fifth, beat, beat + eighth * 1.5)
                offs = (0,) if waltz and not down else () if waltz else (1, 2) if six8 else (1,)
                for o in offs:
                    s = beat + o * eighth
                    for p in upper:
                        note(squeeze, 66 if o < 2 else 60, p, s, s + eighth * (0.45 if _restrike(o + 1, sub) else 0.6), early=_restrike(o, sub))
                hit(beat, "bodhran", 0.85 if down else 0.7, 1)
                for o in range(1, sub):
                    hit(beat + o * eighth, "tip", 0.42 + 0.18 * (o == sub - 1), 1)

    # Channel volume (CC7), pan (CC10) and reverb send (CC91).
    layout = [
        (squeeze, 124, 44),
        (squeeze_tune, 112, 44),
        (drone, 96, 64),
        (fiddle, 116, 88),
        (whistle, 80, 80),
        (bass, 76, 64),
        (crew_pad, 112, 58),
        (crew_harm, 96, 70),
        (drums, 108, 60),
    ]
    for inst, level, pan in layout:
        if inst.notes:
            for num_, val in ((7, level), (10, pan), (91, 30)):
                inst.control_changes.append(pretty_midi.ControlChange(num_, val, 0.0))
            pm.instruments.append(inst)
    return Arrangement(pm, sorted(hits, key=lambda h: h.time), sections)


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
