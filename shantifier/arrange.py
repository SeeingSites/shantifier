"""Stage 6: write the shanty band arrangement as MIDI.

Instruments (General MIDI, so any GM soundfont works):
  - fiddle carries the melody on shantyman (call) phrases
  - accordion + men's "choir aahs" carry crew (response) phrases, with a
    harmony line a third below
  - accordion "squeeze" chords on the off-eighths, bass on the beats
  - foot stomps, a bodhran-like tom, claps and tambourine on the choruses
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import pretty_midi

from .types import Shanty

GM = {
    "accordion": 21,
    "acoustic_bass": 32,
    "violin": 40,
    "choir_aahs": 52,
    "tuba": 58,
    "whistle": 78,
    "banjo": 105,
}
KICK, CLAP, LOW_TOM, TAMBOURINE = 36, 39, 41, 54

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


def build_midi(shanty: Shanty, opts: ArrangeOptions | None = None, is_major_hint: bool = True) -> pretty_midi.PrettyMIDI:
    opts = opts or ArrangeOptions()
    rng = random.Random(opts.seed)
    spb = 60.0 / shanty.bpm  # seconds per output beat
    # MIDI tempo counts quarter notes; a 6/8 beat is a dotted quarter.
    pm = pretty_midi.PrettyMIDI(initial_tempo=shanty.bpm * (1.5 if shanty.style == "6/8" else 1.0))
    num, den = {"6/8": (6, 8), "4/4": (4, 4), "3/4": (3, 4)}[shanty.style]
    pm.time_signature_changes.append(pretty_midi.TimeSignature(num, den, 0.0))

    def t(beat: float) -> float:
        jitter = rng.uniform(-0.006, 0.006) if opts.humanize else 0.0
        return max(0.0, beat * spb + jitter)

    def vel(v: float) -> int:
        j = rng.randint(-5, 5) if opts.humanize else 0
        return int(np.clip(v + j, 1, 127))

    fiddle = pretty_midi.Instrument(GM["violin"], name="Fiddle (shantyman)")
    squeeze_lead = pretty_midi.Instrument(GM["accordion"], name="Accordion (crew melody)")
    crew = pretty_midi.Instrument(GM["choir_aahs"], name="Crew (choir aahs)")
    crew_harm = pretty_midi.Instrument(GM["choir_aahs"], name="Crew harmony")
    chords = pretty_midi.Instrument(GM["accordion"], name="Accordion chords")
    bass = pretty_midi.Instrument(GM["acoustic_bass"], name="Bass")
    drums = pretty_midi.Instrument(0, is_drum=True, name="Stomps and claps")

    roles = {p.index: p.role for p in shanty.phrases}
    pitches = [n.pitch for n in shanty.melody]
    fid_shift = octave_to(pitches, 74)  # fiddle sings around D5
    crew_shift = octave_to(pitches, 60)  # men's chorus around C4
    acc_shift = octave_to(pitches, 67)
    scale = scale_for(shanty, is_major_hint)
    call_level = 62 if opts.vocals_present else 0

    for n in shanty.melody:
        start, end = t(n.beat), max(t(n.beat) + 0.05, (n.beat + n.length) * spb - 0.01)
        if roles.get(n.phrase) == "response":
            crew.notes.append(pretty_midi.Note(vel(n.velocity), n.pitch + crew_shift, start, end))
            crew_harm.notes.append(
                pretty_midi.Note(vel(n.velocity - 14), third_below(n.pitch + crew_shift, shanty.tonic, scale), start, end)
            )
            squeeze_lead.notes.append(pretty_midi.Note(vel(n.velocity - 6), n.pitch + acc_shift, start, end))
        else:
            v = n.velocity - call_level * 0.5 if opts.vocals_present else n.velocity
            fiddle.notes.append(pretty_midi.Note(vel(v), n.pitch + fid_shift, start, end))

    # Which beats are in a crew phrase (for claps/tambourine).
    def in_response(beat: float) -> bool:
        return any(p.role == "response" and p.start_beat - 0.5 <= beat < p.end_beat + 0.5 for p in shanty.phrases)

    bpb = shanty.beats_per_bar
    sub = shanty.subdivision
    eighth = 1.0 / sub
    melody_start = shanty.melody[0].beat
    last_bar_start = shanty.total_beats - bpb

    for bar_start, voicing in shanty.chords:
        root, upper = voicing[0], voicing[1:]
        fifth = root + 7 if root + 7 <= 55 else root - 5
        final = bar_start >= last_bar_start
        for b in range(bpb):
            beat = bar_start + b
            if final:
                break
            waltz = bpb == 3
            # Bass: root on the bar's first beat, alternating with the fifth
            # (waltz time: "oom" on beat 1 only).
            if not waltz or b == 0:
                bp = root if b % 2 == 0 else fifth
                blen = eighth * (2 if sub == 3 else 1.6)
                bass.notes.append(pretty_midi.Note(vel(96 if b == 0 else 84), bp, t(beat), t(beat + blen)))
            # Accordion squeezes on the off-eighths ("pah-pah" on 2 and 3 in waltz time).
            offs = (0,) if waltz and b > 0 else () if waltz else (1, 2) if sub == 3 else (1,)
            for o in offs:
                s = beat + o * eighth
                for p in upper:
                    chords.notes.append(pretty_midi.Note(vel(70 if o < 2 else 62), p, t(s), t(s + eighth * 0.8)))
            # Stomp on every beat; bodhran pickup on the last eighth.
            drums.notes.append(pretty_midi.Note(vel(108 if b == 0 else 96), KICK, t(beat), t(beat + 0.1)))
            drums.notes.append(pretty_midi.Note(vel(52), LOW_TOM, t(beat + (sub - 1) * eighth), t(beat + (sub - 1) * eighth + 0.1)))
            if beat >= melody_start - bpb and in_response(beat):
                # Claps on the off-beats of the bar: 2 (6/8), 2 and 4 (4/4), 2 and 3 (3/4).
                if (b > 0) if waltz else (b % 2 == 1):
                    drums.notes.append(pretty_midi.Note(vel(100), CLAP, t(beat), t(beat + 0.1)))
                drums.notes.append(pretty_midi.Note(vel(58), TAMBOURINE, t(beat + eighth * (sub - 1)), t(beat + eighth * sub)))
        if final:
            # Big held final chord with the crew, and one last stomp.
            end = bar_start + bpb
            for p in upper:
                chords.notes.append(pretty_midi.Note(vel(84), p, t(bar_start), end * spb))
                crew.notes.append(pretty_midi.Note(vel(70), p, t(bar_start), end * spb))
            bass.notes.append(pretty_midi.Note(vel(100), root, t(bar_start), end * spb))
            drums.notes.append(pretty_midi.Note(vel(120), KICK, t(bar_start), t(bar_start + 0.2)))
            drums.notes.append(pretty_midi.Note(vel(110), CLAP, t(bar_start), t(bar_start + 0.2)))

    # Channel volume (CC7): the tune on top, bass and squeezebox underneath.
    # FluidSynth scales roughly by (cc/127)^2, so 90 is about -6 dB.
    levels = {fiddle: 127, squeeze_lead: 112, crew: 120, crew_harm: 98, chords: 96, bass: 90, drums: 112}
    for inst, level in levels.items():
        if inst.notes:
            inst.control_changes.append(pretty_midi.ControlChange(7, level, 0.0))
            pm.instruments.append(inst)
    return pm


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
