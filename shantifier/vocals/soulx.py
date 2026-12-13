"""SoulX-Singer: a real singing model sings the shantyman and the crew.

SoulX-Singer (Soul AI Lab, Apache-2.0, https://github.com/Soul-AILab/SoulX-Singer)
is a zero-shot singing synthesiser: given a short sung prompt for the voice
and a score (words on notes), it sings the score in that voice. Unlike
Kokoro (a speech model made to sing), it holds notes, slides between them
and shapes vowels the way a singer does.

The voice prompts are made here, not taken from any recording: Kokoro sings
a public-domain shanty line ("Way hey and up she rises") in a few male
voices, roughened for the shantyman, and SoulX-Singer takes on each voice.
So the voices are synthetic all the way down, with no real person's voice
copied.

Install with ``shantify-voice install soulx`` (the code from GitHub, the
model weights from Hugging Face, about 2 GB). It runs on a CPU, slowly: a
three-minute song takes tens of minutes. Options: ``soulx_steps`` (flow
steps, default 16; the model was tuned at 32), ``crew_size`` (SoulX voices in
the crew, default 3; each is doubled), ``voice_center``, ``grit``, ``seed``.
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
        return data

    def sing(self, prompt: dict, items: list[Item]) -> np.ndarray:
        target = self.proc.process(meta_for(items, 0.0, sum(i.dur for i in items)), None)
        with self.torch.no_grad():
            audio = self.model.infer(
                {"prompt": prompt, "target": target}, auto_shift=False, pitch_shift=0,
                n_steps=self.steps, cfg=self.config.infer.cfg, control="score",
            )
        return audio.squeeze().cpu().numpy().astype(np.float32)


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


class SoulXCrewBackend(VocalBackend):
    """A shantyman and a crew sung by SoulX-Singer."""

    name = "soulx"
    stereo = True

    def render(self, ctx: VocalContext) -> Path | None:
        from ..arrange import scale_for, third_below
        from .kokoro import KokoroSinger, _to_rate

        opts = {**ctx.options, **self.options}
        model = SoulXSinger(Path(opts["soulx_dir"]) if opts.get("soulx_dir") else None, steps=int(opts.get("soulx_steps") or 16))
        kokoro = KokoroSinger(Path(opts["kokoro_dir"]) if opts.get("kokoro_dir") else None)
        shanty = ctx.shanty
        center = float(opts.get("voice_center") or 52)
        transpose = choose_transpose(shanty, center)
        grit = float(opts["grit"]) if opts.get("grit") is not None else 0.6
        rng = np.random.default_rng(int(opts.get("seed") or 7))
        crew_n = int(opts.get("crew_size") or 3)
        crew_voices = [CREW[k] for k in rng.permutation(len(CREW))[: max(1, min(crew_n, len(CREW)))]]
        # The prompts sit near the tune's own register, so the voices don't strain.
        tune = float(np.median([n.pitch for n in shanty.melody])) + transpose if shanty.melody else 55.0
        p_shift = int(round(tune - 60))
        lead = opts.get("lead_voice") or LEAD
        log(f"SoulX-Singer: shantyman from {lead}, crew from {', '.join(crew_voices)} (octave shift {transpose:+d})")
        lead_prompt = model.prompt(*make_prompt(lead, grit, p_shift, kokoro))
        crew_prompts = [model.prompt(*make_prompt(v, 0.25, p_shift, kokoro)) for v in crew_voices]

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
        for k, (idx, notes) in enumerate(sorted(by_phrase.items())):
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
                wav = model.sing(pr, its)
                rms = float(np.sqrt(np.mean(wav[np.abs(wav) > 0.01] ** 2))) if np.any(np.abs(wav) > 0.01) else 0.0
                wav = wav * (0.1 / rms if rms > 1e-6 else 1.0)
                takes = [(wav, pan, delay)]
                if role == "response":  # each crew voice doubled: a second man a little apart
                    takes.append((wav, -pan * 0.6, delay + float(rng.uniform(0.018, 0.035))))
                for w, pn, dl in takes:
                    a = int(round((start + dl) * SR))
                    b = min(total, a + len(w))
                    if b <= max(a, 0):
                        continue
                    seg = w[max(0, -a) : b - a]
                    a = max(a, 0)
                    left, right = np.cos((pn + 1) * np.pi / 4), np.sin((pn + 1) * np.pi / 4)
                    g = gain * np.sqrt(2) / (np.sqrt(len(people) * len(takes)) if len(people) > 1 else 1.0)
                    out[a : a + len(seg), 0] += seg * g * left
                    out[a : a + len(seg), 1] += seg * g * right
                    if len(people) == 1:
                        lead_out[a : a + len(seg), 0] += seg * g * left
                        lead_out[a : a + len(seg), 1] += seg * g * right
            log(f"  phrase {k + 1}/{len(by_phrase)} ({role}, {len(people)} voice{'s' if len(people) > 1 else ''})")
        out = _to_rate(out, SR, ctx.sample_rate)
        lead_out = _to_rate(lead_out, SR, ctx.sample_rate)
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.98:
            out *= 0.98 / peak
            lead_out *= 0.98 / peak
        path = ctx.work_dir / "vocals_shanty.wav"
        write_audio(path, out, ctx.sample_rate)
        write_audio(ctx.work_dir / "vocals_lead.wav", lead_out, ctx.sample_rate)
        (ctx.work_dir / "vocals_credit.txt").write_text(
            "Vocals: SoulX-Singer by Soul AI Lab (Apache-2.0), voice prompts sung by Kokoro-82M by hexgrad (Apache-2.0)\n"
        )
        return path
