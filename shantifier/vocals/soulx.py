"""SoulX-Singer: a real singing model sings the shantyman and the crew.

SoulX-Singer (Soul AI Lab, Apache-2.0, https://github.com/Soul-AILab/SoulX-Singer)
is a zero-shot singing synthesiser: given a short sung prompt for the voice
and a score (words on notes), it sings the score in that voice. Unlike
Kokoro (a speech model made to sing), it holds notes, slides between them
and shapes vowels the way a singer does.

The voices it copies are real men from VocalSet (CC BY 4.0): a
bass-baritone for the shantyman and two tenors with him in the crew, each
singing both lines of "Row, Row, Row Your Boat". Without those
recordings, Kokoro sings a shanty line ("Way hey and up she rises") for the
model to copy instead. Each voice follows a pitch curve drawn the way a
person sings (``human_f0``); given only level notes the model sounds
pitch-corrected.

Install with ``shantify-voice install soulx`` (the code from GitHub, the
model weights from Hugging Face, about 2 GB, and seven VocalSet recordings
from Zenodo: three men singing, and the three deepest speaking voices). It runs on a CPU, slowly: a
three-minute song takes tens of minutes. Options: ``soulx_steps`` (flow
steps for the crew, default 16; the shantyman sings at ``soulx_lead_steps``, 32), ``crew_size`` (SoulX voices in
the crew, default 3), ``soulx_prompts`` (vocalset or kokoro), ``soulx_pitch``
(human or score), ``delivery`` (spoken, the default: each line said over the
tune with no vibrato and words let go rather than held; or sung),
``voice_center``, ``seed``.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..util import log, write_audio
from .base import VocalBackend, VocalContext
from .diffsinger import choose_transpose

SR = 24000
HOP = 480
# "Way, hey, and up she rises / early in the morning", a public-domain
# shanty line: each word with its notes (beats, MIDI pitch); None is a rest.
PROMPT_LINE = [
    ("way", [(1.0, 57)]),
    ("hey", [(1.0, 62)]),
    ("and", [(0.5, 62)]),
    ("up", [(0.5, 62)]),
    ("she", [(1.0, 62)]),
    ("rises", [(0.75, 64), (1.25, 62)]),
    (None, [(0.5, 0)]),
    ("early", [(0.5, 59), (1.0, 57)]),
    ("in", [(0.5, 55)]),
    ("the", [(0.5, 57)]),
    ("morning", [(1.0, 59), (2.0, 62)]),
]
LEAD = "am_onyx"
CREW = ["am_eric", "am_fenrir", "am_liam", "am_michael", "bm_george"]


def soulx_dir() -> Path:
    from .diffsinger import shantifier_home

    return Path(os.environ.get("SHANTIFIER_SOULX") or shantifier_home() / "soulx")


def soulx_installed(root: Path | None = None) -> bool:
    root = root or soulx_dir()
    return (root / "model.pt").exists() and (root / "code" / "soulxsinger").is_dir()


def soulx_ready() -> bool:
    """Installed, with its Python dependencies (``pip install 'shantifier[soulx]'``)."""
    if not soulx_installed():
        return False
    import importlib.util

    return all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "omegaconf", "g2p_en"))


@lru_cache(maxsize=1)
def _cmudict() -> dict:
    import cmudict

    return cmudict.dict()


def arpabet(word: str) -> list[str]:
    """The word's sounds in ARPAbet with stress (CMU dictionary; letter-to-sound
    rules for words it doesn't have)."""
    from .ds_text import clean_word

    w = clean_word(word)
    if not w:
        return []
    entry = _cmudict().get(w)
    if entry:
        return list(entry[0])
    try:
        from g2p_en import G2p

        return [p for p in G2p()(w) if p.strip() and p[0].isalpha()]
    except Exception:  # no letter-to-sound rules: spell it with the dictionary's parts
        out: list[str] = []
        k = 0
        while k < len(w):
            for j in range(len(w), k, -1):
                if w[k:j] in _cmudict():
                    out += _cmudict()[w[k:j]][0]
                    k = j
                    break
            else:
                k += 1
        return out


@dataclass
class Item:
    phones: str  # "en_W-EY1", or "<SP>"
    dur: float  # seconds
    pitch: int
    kind: int  # 1 rest, 2 a word's first note, 3 a held-on note of the word


def score_items(notes, start: float, words_of) -> list[Item]:
    """(start, end, pitch, word) notes, word "" for a note that holds the
    previous word on, as SoulX-Singer's score: rests become <SP>."""
    items: list[Item] = []
    t = start
    phones = "<SP>"
    for s, e, p, w in notes:
        if s > t + 1e-3:
            items.append(Item("<SP>", s - t, 0, 1))
            t = s
        e = max(e, t + 0.02)
        if w:
            ph = words_of(w)
            phones = "en_" + "-".join(ph) if ph else "<SP>"
            kind = 2
        else:
            kind = 3
        if phones == "<SP>":
            items.append(Item("<SP>", e - t, 0, 1))
        else:
            items.append(Item(phones, e - t, int(round(p)), kind))
        t = e
    return items


# Where the syllables of a steady line may fall inside one beat, slowest
# first: in a 6/8 the beat's two halves swing long-short (0 and 2/3), as the
# band's lilt does; in 4/4 they are straight.
_SLOTS = {
    2: [(0.0,), (0.0, 0.5), (0.0, 0.25, 0.5, 0.75)],
    3: [(0.0,), (0.0, 2.0 / 3.0), (0.0, 1.0 / 3.0, 2.0 / 3.0)],
}


def _slot_beats(level: int, sub: int, start: float, count: int) -> list[float]:
    """``count`` slot positions of ``level`` from the first slot at or after ``start``."""
    slots = _SLOTS.get(sub, _SLOTS[2])[level]
    out: list[float] = []
    k = int(np.floor(start))
    while len(out) < count:
        for f in slots:
            b = k + f
            if b >= start - 1e-6 and len(out) < count:
                out.append(b)
        k += 1
    return out


def steady_cadence(phrases: list[list], sub: int, breath: float = 0.5) -> list[list[tuple[float, float]]]:
    """A steady shanty cadence for each line: the syllables on an even pulse
    instead of the song's own pushes and pauses. Each line still starts
    where it did (to the nearest slot), so the song's sections and its
    phrases stay where they were, and in a 6/8 the pairs keep their
    long-short swing. One pulse is chosen for the whole song (the one
    nearest how many syllables a beat it sings); a line whose last word would run into
    the next line only goes to the next faster pulse. Takes each line's notes
    (anything with ``beat`` and ``length``) in order of their start, and
    returns (beat, length) for each note."""
    levels = _SLOTS.get(sub, _SLOTS[2])
    starts = [ns[0].beat for ns in phrases]
    density = [
        len(ns) / max(ns[-1].beat + ns[-1].length - ns[0].beat, 0.5) for ns in phrases if len(ns) > 1
    ]
    want = float(np.median(density)) if density else 1.0
    base = min(range(len(levels)), key=lambda lv: abs(np.log(len(levels[lv]) / max(want, 1e-3))))
    out: list[list[tuple[float, float]]] = []
    for i, ns in enumerate(phrases):
        end = starts[i + 1] - breath if i + 1 < len(phrases) else ns[-1].beat + ns[-1].length + 2.0
        level = base
        while True:
            first = _slot_beats(level, sub, ns[0].beat, 1)[0]
            # start on the nearest slot, not only a later one
            back = _slot_beats(level, sub, ns[0].beat - 1.0, len(levels[level]) + 1)
            near = min([b for b in back if b <= ns[0].beat + 1e-6] or [first], key=lambda b: abs(b - ns[0].beat))
            if abs(first - ns[0].beat) <= abs(near - ns[0].beat):
                near = first
            beats = _slot_beats(level, sub, near, len(ns) + 1)
            if beats[len(ns) - 1] + 0.5 <= end + 1e-6 or level == len(levels) - 1:
                break
            level += 1
        line = []
        for j in range(len(ns)):
            nxt = beats[j + 1]
            if j == len(ns) - 1:  # the last word may ring on to the breath
                nxt = max(nxt, min(end, beats[j] + 1.0))
            line.append((beats[j], max(nxt - beats[j], 0.1)))
        out.append(line)
    return out


def meta_for(items: list[Item], start: float, end: float) -> dict:
    return {
        "index": f"seg_{int(start * 1000)}",
        "language": "English",
        "time": [int(round(start * 1000)), int(round(end * 1000))],
        "duration": " ".join(f"{i.dur:.3f}" for i in items),
        "text": " ".join("<SP>" if i.phones == "<SP>" else i.phones for i in items),
        "phoneme": " ".join(i.phones for i in items),
        "note_pitch": " ".join(str(i.pitch) for i in items),
        "note_type": " ".join(str(i.kind) for i in items),
    }


def _midi_hz(m):
    return 440.0 * 2.0 ** ((np.asarray(m, dtype=float) - 69.0) / 12.0)


@dataclass
class Style:
    """How a person's pitch moves: what keeps a sung line from sounding
    pitch-corrected. Depths are in semitones."""

    vibrato: float = 0.35  # peak depth on a long note
    rate: float = 5.4  # vibrato cycles a second
    scoop: float = 1.2  # how far below a note an entry after a rest starts
    glide: float = 0.08  # seconds to slide from one note to the next
    fall: float = 2.5  # how far the last note of a line drops as it ends
    drift: float = 0.15  # slow wandering around the note
    late: float = 0.025  # how late the voice settles on the pitch
    speak: float = 0.0  # 0 sings the tune; toward 1 the line is said over it
    hold: float = 0.0  # longest a word is held, in seconds (0: as written)
    inflect: float = 1.0  # how much a said line rises and falls (0: dead level)


UNVOICED = {"P", "T", "K", "F", "TH", "S", "SH", "HH", "CH"}


def _spoken_pitch(items: list[Item], starts: np.ndarray, speak: float, inflect: float = 1.0) -> list[float]:
    """Each note's pitch with the line said over the tune: the tune's leaps
    squeezed toward the line's middle, and the voice drifting down across
    the line the way a sentence does."""
    out = [float(it.pitch) for it in items]
    k = 0
    while k < len(items):
        if items[k].pitch <= 0:
            k += 1
            continue
        j = k
        while j < len(items) and items[j].pitch > 0:
            j += 1
        mid = float(np.median([items[i].pitch for i in range(k, j)]))
        a, span = starts[k], max(starts[j] - starts[k], 1e-3)
        for i in range(k, j):
            x = (starts[i] - a) / span
            out[i] = mid + (1 - speak) * (items[i].pitch - mid) + speak * inflect * (1.0 - 2.5 * x)
        k = j
    return out


def held_short(items: list[Item], hold: float) -> list[Item]:
    """The score with no word held longer than ``hold`` seconds: the rest of
    a long note becomes a rest, the way a word is said and let go."""
    out: list[Item] = []
    held = 0.0
    for it in items:
        if it.kind == 1:
            if out and out[-1].kind == 1:
                out[-1] = Item("<SP>", out[-1].dur + it.dur, 0, 1)
            else:
                out.append(it)
            continue
        if it.kind == 2:
            held = 0.0
        keep = max(0.0, min(it.dur, hold - held))
        held += it.dur
        if keep >= 0.02:
            out.append(Item(it.phones, keep, it.pitch, it.kind))
        if it.dur - keep > 1e-6:
            if out and out[-1].kind == 1:
                out[-1] = Item("<SP>", out[-1].dur + it.dur - keep, 0, 1)
            else:
                out.append(Item("<SP>", it.dur - keep, 0, 1))
    return out


def human_f0(items: list[Item], mel2note, rng: np.random.Generator, style: Style | None = None, fps: float = SR / HOP) -> np.ndarray:
    """A pitch curve for the score, one value a frame, the way a singer
    moves it rather than a tuner: it slides from note to note, scoops up
    into a line, wobbles on long notes, wanders a little, and falls off the
    end of a line. Rests are unvoiced (0)."""
    style = style or Style()
    n = int(np.asarray(mel2note).reshape(-1).shape[0])
    starts = np.concatenate([[0.0], np.cumsum([it.dur for it in items])])
    # each frame's note, by time (the processor's own frame map is by sound, not note)
    idx = np.clip(np.searchsorted(starts, np.arange(n) / fps, side="right") - 1, 0, len(items) - 1)
    first: dict[int, int] = {}
    count: dict[int, int] = {}
    for f, k in enumerate(idx):
        first.setdefault(int(k), f)
        count[int(k)] = count.get(int(k), 0) + 1
    midi = np.zeros(n)
    voiced = np.zeros(n, dtype=bool)
    rate = style.rate * float(rng.uniform(0.92, 1.08))
    phase = float(rng.uniform(0, 2 * np.pi))
    pitch = _spoken_pitch(items, starts, style.speak, style.inflect) if style.speak > 0 else [float(it.pitch) for it in items]
    for k, it in enumerate(items):
        if k not in first or it.pitch <= 0:
            continue
        a, m = first[k], count[k]
        t = np.arange(m) / fps
        dur = m / fps
        prev = items[k - 1] if k > 0 else None
        nxt = items[k + 1] if k + 1 < len(items) else None
        from_rest = prev is None or prev.pitch <= 0
        to_rest = nxt is None or nxt.pitch <= 0
        target = np.full(m, pitch[k])
        # coming in: a scoop from below after a rest, else a slide from the last note
        start_from = pitch[k] - style.scoop * float(rng.uniform(0.6, 1.2)) if from_rest else pitch[k - 1]
        g = style.glide * (1.6 if from_rest else 1.0) * float(rng.uniform(0.8, 1.25))
        g = min(g, dur * 0.3)
        if g > 0:
            x = np.clip((t - style.late * (0 if from_rest else 1)) / g, 0, 1)
            ease = x * x * (3 - 2 * x)
            target += (start_from - pitch[k]) * (1 - ease)
            # a little overshoot on a slide up or down
            if not from_rest and abs(pitch[k] - pitch[k - 1]) >= 2:
                over = 0.12 * np.sign(pitch[k] - pitch[k - 1])
                target += over * np.exp(-((t - g * 1.2) / (g * 0.6 + 1e-3)) ** 2)
        # vibrato on held notes, coming in after the note has settled
        if dur > 0.25:
            onset = min(0.16, dur * 0.35)
            env = np.clip((t - onset) / 0.2, 0, 1)
            if not to_rest:
                env *= np.clip((dur - t) / 0.08, 0, 1)
            depth = style.vibrato * float(rng.uniform(0.75, 1.15)) * min(1.0, (dur - 0.15) / 0.5)
            target += depth * env * np.sin(2 * np.pi * rate * (a / fps + t) + phase)
        # said, not sung: each syllable lifts on its accent and sags as it goes
        if style.speak > 0:
            lift = 0.8 if it.kind == 2 else 0.0
            target += style.speak * style.inflect * (lift * np.exp(-t / 0.07) - 1.2 * np.clip(t / max(dur, 0.12), 0, 1))
        # falling off the end of a line
        if to_rest and dur > 0.18 and style.fall > 0:
            tail = min(0.16, dur * 0.35)
            x = np.clip((t - (dur - tail)) / tail, 0, 1)
            target -= style.fall * float(rng.uniform(0.6, 1.2)) * x**2
        midi[a : a + m] = target
        voiced[a : a + m] = True
        # no pitch through s, t, k, f...: a real voice stops there, and a
        # pitch held through them tells the model to voice them, which blurs
        # the words
        phones = it.phones[3:].split("-") if it.phones.startswith("en_") else []
        if it.kind == 2:
            lead = 0
            while lead < len(phones) and phones[lead] in UNVOICED:
                lead += 1
            if lead:
                voiced[a : a + min(int(round(0.06 * lead * fps)), int(m * 0.35))] = False
        last_of_word = nxt is None or nxt.kind != 3 or nxt.phones != it.phones
        if last_of_word and phones:
            tail = 0
            while tail < len(phones) and phones[-1 - tail] in UNVOICED:
                tail += 1
            if tail:
                n_off = min(int(round(0.05 * tail * fps)), int(m * 0.3))
                if n_off:
                    voiced[a + m - n_off : a + m] = False
    # slow wander, shared across the line
    if n:
        noise = rng.normal(0, 1, n // 6 + 3)
        wander = np.interp(np.arange(n) / 6.0, np.arange(len(noise)), noise)
        wander = np.convolve(wander, np.ones(5) / 5, mode="same")
        midi += style.drift * wander / (np.std(wander) + 1e-9) * voiced
        midi += rng.normal(0, 0.03, n) * voiced  # the small shake of a real voice
    return np.where(voiced, _midi_hz(midi), 0.0).astype(np.float32)


def brighten(x: np.ndarray, sr: int, presence_db: float = 3.0, air_db: float = 6.0, chest_db: float = 0.0) -> np.ndarray:
    """Give the voices back the edge of their consonants: SoulX-Singer's
    vocoder softens everything above about 4 kHz, which is where s, f, t and
    th live, and without them words blur under a band. A presence lift
    around 3 kHz and a high shelf from 4.5 kHz (RBJ biquads); ``chest_db``
    lifts the chest of a man's voice with a low shelf under 200 Hz."""
    from scipy.signal import lfilter

    def peak(f0, g, q):
        a = 10 ** (g / 40)
        w = 2 * np.pi * f0 / sr
        al = np.sin(w) / (2 * q)
        b = [1 + al * a, -2 * np.cos(w), 1 - al * a]
        c = [1 + al / a, -2 * np.cos(w), 1 - al / a]
        return np.array(b) / c[0], np.array(c) / c[0]

    def shelf(f0, g):
        a = 10 ** (g / 40)
        w = 2 * np.pi * f0 / sr
        al = np.sin(w) / 2 * np.sqrt(2)
        cw = np.cos(w)
        b = [a * ((a + 1) + (a - 1) * cw + 2 * np.sqrt(a) * al), -2 * a * ((a - 1) + (a + 1) * cw), a * ((a + 1) + (a - 1) * cw - 2 * np.sqrt(a) * al)]
        c = [(a + 1) - (a - 1) * cw + 2 * np.sqrt(a) * al, 2 * ((a - 1) - (a + 1) * cw), (a + 1) - (a - 1) * cw - 2 * np.sqrt(a) * al]
        return np.array(b) / c[0], np.array(c) / c[0]

    def low_shelf(f0, g):
        a = 10 ** (g / 40)
        w = 2 * np.pi * f0 / sr
        al = np.sin(w) / 2 * np.sqrt(2)
        cw = np.cos(w)
        b = [a * ((a + 1) - (a - 1) * cw + 2 * np.sqrt(a) * al), 2 * a * ((a - 1) - (a + 1) * cw), a * ((a + 1) - (a - 1) * cw - 2 * np.sqrt(a) * al)]
        c = [(a + 1) + (a - 1) * cw + 2 * np.sqrt(a) * al, -2 * ((a - 1) + (a + 1) * cw), (a + 1) + (a - 1) * cw - 2 * np.sqrt(a) * al]
        return np.array(b) / c[0], np.array(c) / c[0]

    y = x
    filters = [peak(3000.0, presence_db, 0.9), shelf(4500.0, air_db)]
    if chest_db:
        filters.append(low_shelf(200.0, chest_db))
    for b, a in filters:
        y = lfilter(b, a, y, axis=0)
    return y.astype(np.float32)


def track_f0(wav: np.ndarray, frames: int) -> np.ndarray:
    """The pitch of a recording, one value a frame (0 where unvoiced)."""
    import librosa

    f0, vf, _ = librosa.pyin(wav.astype(np.float32), fmin=55, fmax=700, sr=SR, frame_length=2048, hop_length=HOP, center=True)
    f0 = np.where(vf & ~np.isnan(f0), f0, 0.0)
    if len(f0) < frames:
        f0 = np.pad(f0, (0, frames - len(f0)))
    return f0[:frames].astype(np.float32)


class SoulXSinger:
    """The model, loaded once."""

    def __init__(self, root: Path | None = None, steps: int = 16, threads: int | None = None):
        import torch

        self.root = root or soulx_dir()
        if not soulx_installed(self.root):
            raise FileNotFoundError(f"No SoulX-Singer in {self.root}. Install it with:  shantify-voice install soulx")
        code = str(self.root / "code")
        if code not in sys.path:
            sys.path.insert(0, code)
        from soulxsinger.models.soulxsinger import SoulXSinger as Model
        from soulxsinger.utils.data_processor import DataProcessor
        from soulxsinger.utils.file_utils import load_config

        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.config = load_config(str(self.root / "code" / "soulxsinger" / "config" / "soulxsinger.yaml"))
        self.model = Model(self.config)
        ckpt = torch.load(str(self.root / "model.pt"), weights_only=False, map_location="cpu")
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.eval()
        self.proc = DataProcessor(
            hop_size=self.config.audio.hop_size,
            sample_rate=self.config.audio.sample_rate,
            phoneset_path=str(self.root / "code" / "soulxsinger" / "utils" / "phoneme" / "phone_set.json"),
            device="cpu",
        )
        self.steps = steps

    def prompt(self, wav: np.ndarray, items: list[Item]) -> dict:
        meta = meta_for(items, 0.0, sum(i.dur for i in items))
        data = self.proc.process(meta, None)
        n = data["mel2note"].shape[1]
        data["waveform"] = self.torch.from_numpy(np.pad(wav, (0, max(0, n * HOP - len(wav))))[: n * HOP]).float()[None]
        data["f0"] = self.torch.from_numpy(track_f0(wav, n))[None].float()
        return data

    def sing(self, prompt: dict, items: list[Item], rng: np.random.Generator | None = None, style: Style | None = None, steps: int | None = None) -> np.ndarray:
        """Sing the score. With a ``style`` the pitch is drawn the way a
        person moves it (``human_f0``) and the model follows that curve;
        without one the model is given only the notes, and holds each dead
        level, which is what makes it sound pitch-corrected."""
        if style is not None and style.hold > 0:
            items = held_short(items, style.hold)
        target = self.proc.process(meta_for(items, 0.0, sum(i.dur for i in items)), None)
        control = "score"
        if style is not None:
            target["f0"] = self.torch.from_numpy(human_f0(items, target["mel2note"].cpu().numpy(), rng or np.random.default_rng(), style))[None].float()
            control = "melody"
        with self.torch.no_grad():
            audio = self.model.infer(
                {"prompt": prompt, "target": target}, auto_shift=False, pitch_shift=0,
                n_steps=steps or self.steps, cfg=self.config.infer.cfg, control=control,
            )
        return audio.squeeze().cpu().numpy().astype(np.float32)


VOCALSET_LEAD = "male10"  # a bass-baritone
VOCALSET_CREW = ["male3", "male7", "male10"]
# speaking, the three deepest men: he speaks around 95 Hz, the tenor male3
# around 100 and the bass male8 around 110 (male7, at 155, sounds young)
VOCALSET_SPOKEN_CREW = ["male8", "male3", "male10"]


@lru_cache(maxsize=1)
def vocalset_spec() -> dict:
    import json

    return json.loads((Path(__file__).parent / "vocalset_prompts.json").read_text())


def vocalset_installed(root: Path | None = None, spoken: bool = False) -> bool:
    root = root or soulx_dir()
    group = vocalset_spec().get("spoken", {}) if spoken else vocalset_spec()["singers"]
    return bool(group) and all((root / "vocalset" / Path(s["member"]).name).exists() for s in group.values())


def vocalset_prompt(name: str, root: Path | None = None, spoken: bool = False) -> tuple[np.ndarray, list[Item]]:
    """A real man's voice to copy: his "Row, Row, Row Your Boat" from
    VocalSet, sung or spoken, and the notes he sings or the pitch he says
    each syllable on."""
    import soundfile as sf
    from scipy.signal import resample_poly

    s = vocalset_spec()["spoken" if spoken else "singers"][name]
    x, sr = sf.read(str((root or soulx_dir()) / "vocalset" / Path(s["member"]).name), dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    from math import gcd

    g = gcd(sr, SR)
    x = resample_poly(x, SR // g, sr // g).astype(np.float32)[int(s["start"] * SR) : int(s["end"] * SR)]
    x = x / (float(np.max(np.abs(x))) + 1e-9) * 0.7
    return x, [Item(*i) for i in s["items"]]


def make_prompt(voice: str, grit: float, shift: int, kokoro) -> tuple[np.ndarray, list[Item]]:
    """Kokoro sings the prompt line in ``voice``, ``shift`` semitones from
    where it is written; returns the audio and the score it sang, timed from
    the audio's first sample."""
    from .diffsinger import Segment, SungNote, SyllableSpan
    from .kokoro import Singer, roughen

    spb = 60 / 96.0
    seg = Segment("call")
    t = 1.0
    notes = []
    for word, parts in PROMPT_LINE:
        if word is None:
            t += sum(b for b, _ in parts) * spb
            continue
        sylls = kokoro.text.word_syllables(word)
        for k, (beats, p) in enumerate(parts):
            seg.notes.append(SungNote(t, t + beats * spb, p + shift))
            notes.append((t, t + beats * spb, p + shift, word if k == 0 else ""))
            if k < len(sylls):
                end = t + beats * spb if k < len(parts) - 1 or len(sylls) <= len(parts) else t + beats * spb
                seg.spans.append(SyllableSpan(sylls[k], t, end, word_start=k == 0))
            elif seg.spans:
                seg.spans[-1].end = t + beats * spb
            t += beats * spb
    wav, start = kokoro.sing(seg, Singer(voice=voice, grit=grit, seed=3))
    if grit > 0:
        wav = roughen(wav, SR, grit, seed=3)
    items = score_items([(s - start, e - start, p, w) for s, e, p, w in notes], 0.0, arpabet)
    tail = len(wav) / SR - sum(i.dur for i in items)
    if tail > 0:
        items.append(Item("<SP>", tail, 0, 1))
    return wav.astype(np.float32), items


LEAD_STYLE = Style(vibrato=0.4, scoop=1.5, fall=3.0, drift=0.15)
CREW_STYLE = Style(vibrato=0.25, scoop=1.0, fall=2.0, drift=0.22, glide=0.1)
# half said, half sung, the way a shantyman calls a line: no vibrato, the
# tune's leaps flattened toward speech, words let go instead of held
SPOKEN_LEAD = Style(vibrato=0.0, scoop=2.0, fall=3.5, drift=0.25, glide=0.06, speak=0.6, hold=0.45)
SPOKEN_CREW = Style(vibrato=0.0, scoop=1.5, fall=2.5, drift=0.3, glide=0.08, speak=0.4, hold=0.6)
# a chant: every word on one pitch, said rather than sung, only a little lift
# on the accents and a drop at the end of a line, like a crew chanting in time
CHANT_STYLE = Style(vibrato=0.0, scoop=0.3, fall=0.8, drift=0.2, glide=0.06, speak=1.0, hold=0.5, inflect=0.2)
# one pitch for each kind of man, where each speaks: bass (VocalSet male8),
# bass-baritone (male10, the shantyman) and tenor (male3)
DOUBLE_LEVEL = 1.0  # a chant's second take, against the first
SPREAD = 0.6  # how far each take sits to the left and right of the man
CHANT_PITCH = {"male8": 40, "male10": 43, "male3": 47}


class SoulXCrewBackend(VocalBackend):
    """A shantyman and a crew sung by SoulX-Singer."""

    name = "soulx"
    stereo = True

    def render(self, ctx: VocalContext) -> Path | None:
        from ..arrange import scale_for, third_below
        from .kokoro import KokoroSinger, _to_rate

        opts = {**ctx.options, **self.options}
        model = SoulXSinger(Path(opts["soulx_dir"]) if opts.get("soulx_dir") else None, steps=int(opts.get("soulx_steps") or 16))
        shanty = ctx.shanty
        # said lines sit where these men speak (around A2, 110 Hz), deeper
        # than a sung line
        delivery = str(opts.get("delivery") or "chant")
        chant = delivery == "chant"
        spoken = delivery != "sung"
        center = float(opts.get("voice_center") or (46 if spoken else 52))
        transpose = choose_transpose(shanty, center)
        grit = float(opts["grit"]) if opts.get("grit") is not None else 0.6
        rng = np.random.default_rng(int(opts.get("seed") or 7))
        crew_n = int(opts.get("crew_size") or 3)
        human = str(opts.get("soulx_pitch") or "human") != "score"
        crew_voices = [CREW[k] for k in rng.permutation(len(CREW))[: max(1, min(crew_n, len(CREW)))]]
        # The prompts sit near the tune's own register, so the voices don't strain.
        tune = float(np.median([n.pitch for n in shanty.melody])) + transpose if shanty.melody else 55.0
        p_shift = int(round(tune - 60))
        real = vocalset_installed(model.root) and str(opts.get("soulx_prompts") or "vocalset") != "kokoro"
        # spoken (the default): lines said over the tune, half shouted, the
        # way a shantyman calls them; sung: the tune held, with vibrato
        lead_style, crew_style = (CHANT_STYLE, CHANT_STYLE) if chant else (SPOKEN_LEAD, SPOKEN_CREW) if spoken else (LEAD_STYLE, CREW_STYLE)
        if real:
            # real men's voices from VocalSet: SoulX-Singer copies each one,
            # from his speaking voice when the lines are said
            talk = spoken and vocalset_installed(model.root, spoken=True)
            lead = VOCALSET_LEAD
            crew_voices = (VOCALSET_SPOKEN_CREW if talk else VOCALSET_CREW)[: max(1, crew_n)]
            log(
                f"SoulX-Singer: shantyman from VocalSet {lead}, crew from {', '.join(crew_voices)}, "
                f"{delivery}{' (from their speaking voices)' if talk else ''}"
                + (f", each on one pitch ({', '.join(f'{v} {CHANT_PITCH[v]}' for v in dict.fromkeys([lead, *crew_voices]) if v in CHANT_PITCH)})" if chant else f" (octave shift {transpose:+d})")
            )
            lead_prompt = model.prompt(*vocalset_prompt(lead, model.root, talk))
            crew_prompts = [model.prompt(*vocalset_prompt(v, model.root, talk)) for v in crew_voices]
        else:
            lead = opts.get("lead_voice") or LEAD
            log(f"SoulX-Singer: shantyman from {lead}, crew from {', '.join(crew_voices)} (octave shift {transpose:+d})")
            kokoro = KokoroSinger(Path(opts["kokoro_dir"]) if opts.get("kokoro_dir") else None)
            lead_prompt = model.prompt(*make_prompt(lead, grit, p_shift, kokoro))
            crew_prompts = [model.prompt(*make_prompt(v, 0.25, p_shift, kokoro)) for v in crew_voices]
        # the shantyman's main take gets the full steps: his words carry the song
        lead_steps = int(opts.get("soulx_lead_steps") or 32)
        double_steps = 16
        names = {}
        if real:
            names = {id(lead_prompt): lead, **{id(p): v for p, v in zip(crew_prompts, crew_voices)}}

        def on_one_pitch(its: list[Item], pr: dict) -> list[Item]:
            p = CHANT_PITCH.get(names.get(id(pr), ""), 43)
            return [Item(i.phones, i.dur, p if i.pitch > 0 else 0, i.kind) for i in its]

        spb = 60.0 / shanty.bpm
        words: dict[str, list[str]] = {}

        def words_of(w: str) -> list[str]:
            if w not in words:
                words[w] = arpabet(w)
            return words[w]

        total = int((ctx.total_seconds + 1.0) * SR)
        out = np.zeros((total, 2), dtype=np.float32)
        lead_out = np.zeros((total, 2), dtype=np.float32)
        roles = {p.index: p for p in shanty.phrases}
        by_phrase: dict[int, list] = {}
        for n in sorted(shanty.melody, key=lambda n: n.beat):
            by_phrase.setdefault(n.phrase, []).append(n)
        scale = scale_for(shanty, shanty.is_major)
        lines = sorted(by_phrase.items(), key=lambda kv: kv[1][0].beat)
        if chant and opts.get("steady", True):
            from dataclasses import replace as _replace

            even = steady_cadence([ns for _, ns in lines], int(getattr(shanty, "subdivision", 2) or 2))
            lines = [(idx, [_replace(n, beat=b, length=ln) for n, (b, ln) in zip(ns, ev)]) for (idx, ns), ev in zip(lines, even)]
        for k, (idx, notes) in enumerate(lines):
            ph = roles.get(idx)
            role = ph.role if ph else "call"
            refrain = bool(ph and ph.refrain)
            start = notes[0].beat * spb - 0.15
            seq = [(n.beat * spb, (n.beat + n.length) * spb, n.pitch + transpose, n.word) for n in notes]
            items = score_items(seq, start, words_of)
            items.append(Item("<SP>", 0.25, 0, 1))  # room for the last note to ring
            people: list[tuple[dict, list[Item], float, float, float]] = []  # prompt, items, gain, pan, delay
            if role != "response":
                people.append((lead_prompt, items, 1.0, 0.0, 0.0))
            else:
                harm = [
                    Item(i.phones, i.dur, third_below(i.pitch, (shanty.tonic + transpose) % 12, scale) if i.pitch else 0, i.kind)
                    for i in items
                ]
                for c, pr in enumerate(crew_prompts):
                    sung = harm if (c == 1 and len(crew_prompts) >= 3) else items
                    pan = float(np.clip((c - (len(crew_prompts) - 1) / 2) / max(1, len(crew_prompts) / 2), -0.8, 0.8))
                    people.append((pr, sung, 0.8 if sung is harm else 1.0, pan, float(rng.uniform(0.0, 0.025))))
                if not refrain:
                    people.append((lead_prompt, items, 0.9, 0.0, 0.0))
            for pr, its, gain, pan, delay in people:
                # each man moves his pitch his own way: no two voices slide,
                # wobble or fall together, which is what makes a crew sound
                # like people rather than one voice copied
                style = lead_style if pr is lead_prompt else crew_style
                steps = lead_steps if pr is lead_prompt else None  # the lead's words carry the song
                if chant:
                    its = on_one_pitch(its, pr)

                def take(n_steps: int | None = steps) -> np.ndarray:
                    w = model.sing(pr, its, rng, style, n_steps) if human else model.sing(pr, its, steps=n_steps)
                    rms = float(np.sqrt(np.mean(w[np.abs(w) > 0.01] ** 2))) if np.any(np.abs(w) > 0.01) else 0.0
                    return w * (0.1 / rms if rms > 1e-6 else 1.0)

                wav = take()
                takes = [(wav, pan, delay)]
                if chant:
                    # every voice double-tracked: the same man sung again from
                    # scratch (his pitch and timing move their own way each
                    # time, not a copy of the first take, which would phase),
                    # one take to the left of where he stands and one to the
                    # right, at the same level
                    lt, rt = float(np.clip(pan - SPREAD, -0.95, 0.95)), float(np.clip(pan + SPREAD, -0.95, 0.95))
                    takes = [(wav, lt, delay), (take(steps if pr is lead_prompt else double_steps) * DOUBLE_LEVEL, rt, delay + float(rng.uniform(0.008, 0.02)))]
                for w, pn, dl in takes:
                    a = int(round((start + dl) * SR))
                    b = min(total, a + len(w))
                    if b <= max(a, 0):
                        continue
                    seg = w[max(0, -a) : b - a]
                    a = max(a, 0)
                    left, right = np.cos((pn + 1) * np.pi / 4), np.sin((pn + 1) * np.pi / 4)
                    g = gain * np.sqrt(2) / np.sqrt((len(people) if len(people) > 1 else 1) * (1 + DOUBLE_LEVEL**2 if len(takes) > 1 else 1))
                    out[a : a + len(seg), 0] += seg * g * left
                    out[a : a + len(seg), 1] += seg * g * right
                    if len(people) == 1:
                        lead_out[a : a + len(seg), 0] += seg * g * left
                        lead_out[a : a + len(seg), 1] += seg * g * right
            log(f"  phrase {k + 1}/{len(by_phrase)} ({role}, {len(people)} voice{'s' if len(people) > 1 else ''})")
        chest = 3.0 if spoken else 0.0
        out = brighten(_to_rate(out, SR, ctx.sample_rate), ctx.sample_rate, chest_db=chest)
        lead_out = brighten(_to_rate(lead_out, SR, ctx.sample_rate), ctx.sample_rate, chest_db=chest)
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.98:
            out *= 0.98 / peak
            lead_out *= 0.98 / peak
        path = ctx.work_dir / "vocals_shanty.wav"
        write_audio(path, out, ctx.sample_rate)
        write_audio(ctx.work_dir / "vocals_lead.wav", lead_out, ctx.sample_rate)
        (ctx.work_dir / "vocals_credit.txt").write_text(
            "Vocals: SoulX-Singer by Soul AI Lab (Apache-2.0), "
            + (
                "voices copied from VocalSet by Wilkins, Seetharaman, Wahl and Pardo (CC BY 4.0, https://doi.org/10.5281/zenodo.1442513)\n"
                if real
                else "voice prompts sung by Kokoro-82M by hexgrad (Apache-2.0)\n"
            )
        )
        return path
