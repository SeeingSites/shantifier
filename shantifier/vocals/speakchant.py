"""A chant spoken by natural voices: Kokoro (Apache-2.0) speaking the words
in rhythm, rather than a singing model held on one pitch.

Each line is spoken the way Kokoro says it as plain speech, with its own
stresses, rises and falls, and only two things changed: every word starts
on its beat (from :func:`soulx.steady_cadence`), stretched or squeezed a
little to fit, with the rest of the beat a pause; and the voice's own
intonation is narrowed toward one pitch, moved down to about 95 Hz
where the man speaks higher, so the line is said flat and steady, the way a shantyman calls,
without being put on a note. Nothing is pitch-corrected afterwards.

Every voice is double-tracked: the same man said twice, one take to the
left of where he stands and one to the right. Kokoro gives the same audio
for the same input, so the second take is his voice blended a quarter with
a neighbouring voice, with its own timing and intonation, which makes it a
second performance rather than a copy (a copy would phase).

Options: ``lead_voice`` (default ``am_onyx``), ``chant_voices`` (the
crew, comma separated), ``flatten`` (0 keeps Kokoro's intonation, 1 is dead
level; default 0.5), ``chant_shift`` (most semitones a voice is moved down;
default 4), ``seed``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from ..util import log, write_audio
from .base import VocalBackend, VocalContext
from .kokoro import FRAME, SR, KokoroSinger, _to_rate, word_ipa
from .soulx import steady_cadence

LEAD = "am_onyx"  # the deepest of Kokoro's men (speaks around 90 Hz)
CREW = ["bm_lewis", "am_echo", "am_michael"]  # the next deepest (105-115 Hz)
# the voice each man's second take is blended with
NEIGHBOUR = {"am_onyx": "am_echo", "bm_lewis": "am_onyx", "am_echo": "bm_lewis", "am_michael": "am_liam"}
SPREAD = 0.6  # each take sits this far left and right of the man


def _word_tokens(word: str, vocab: dict) -> list[str]:
    return [c for c in word_ipa(word) if c in vocab]


VOWELS = set("aeiouæɑɐɒɔəɚɛɜɝɪʊʌᵻɨʉøœɤɯyʏ")


class SpokenLine:
    """One line said by one voice, its words on given times."""

    def __init__(self, kokoro: KokoroSinger):
        self.k = kokoro

    def say(self, words: list[str], onsets: list[float], end: float, voice: str, rng: np.random.Generator,
            flatten: float = 0.5, shift: float = 4.0, jitter: float = 0.0, home_hz: float = 95.0) -> tuple[np.ndarray, float]:
        """Audio at 24 kHz and the time (seconds, same clock as ``onsets``)
        its first sample belongs at."""
        k = self.k
        vocab = k.vocab
        toks: list[list[str]] = [_word_tokens(w, vocab) or ["ə"] for w in words]
        ids = [0]
        spans = []  # (first, last+1) token index of each word in ids
        for i, tk in enumerate(toks):
            if i:
                ids.append(k.space)
            a = len(ids)
            ids += [vocab[c] for c in tk]
            spans.append((a, len(ids)))
        ids.append(0)
        style = k.style(voice, len(ids) - 2)
        nat = k.natural_durations(ids, style).astype(float)  # frames per token
        durs = nat.copy()
        lead_in = 20  # half a second before the first word: with less, Kokoro swallows its first consonant
        durs[0] = lead_in
        # place each word: its vowel near the beat, its own spoken length
        # squeezed or stretched (up to twice its spoken length; a chant draws its words out), the rest of the beat a pause
        jit = rng.normal(0, jitter, len(words)) if jitter else np.zeros(len(words))
        t = onsets[0] - lead_in * FRAME  # time at the start of token 0
        cursor = lead_in  # frames so far
        for i, (a, b) in enumerate(spans):
            pre = 0.0
            for j in range(a, b):  # consonants before the first vowel come before the beat
                if any(ch in VOWELS for ch in toks[i][j - a]):
                    break
                pre += nat[j]
            target = (onsets[i] + jit[i] - t) / FRAME - pre  # frame the word should start on
            if i:  # the pause before it takes up the difference
                gap = max(1.0, target - cursor)
                durs[a - 1] = gap
                cursor += gap
            room = ((onsets[i + 1] if i + 1 < len(onsets) else end) - onsets[i]) / FRAME
            speech = nat[a:b].sum()
            scale = float(np.clip(room * 0.9 / max(speech, 1.0), 0.75, 2.0))
            durs[a:b] = nat[a:b] * scale
            cursor += durs[a:b].sum()
        durs[-1] = 6
        # whole frames, keeping the sum steady
        edges = np.round(np.cumsum(durs)).astype(int)
        di = np.diff(np.concatenate([[0], edges])).clip(1).astype(np.float32)
        out = k._run(ids, style, di, np.zeros(int(2 * di.sum())))
        f0 = np.asarray(out[2]).reshape(-1)
        energy = np.asarray(out[3]).reshape(-1)
        voiced = f0 > 40
        if voiced.any():
            mid = float(np.median(f0[voiced]))
            # down toward ``home`` Hz (never up), at most ``shift`` semitones
            home = mid * 2 ** (-float(np.clip(12 * np.log2(mid / home_hz), 0.0, shift)) / 12)
            flat = np.where(voiced, home * (np.maximum(f0, 1.0) / mid) ** (1.0 - flatten), f0)
        else:
            flat = f0
        audio = np.asarray(k._run(ids, style, di, flat, energy)[0]).reshape(-1).astype(np.float32)
        # Kokoro fills a long pause with a murmur ("see, uh you"): keep the
        # pauses between words silent, with short fades at their edges
        hop = len(audio) / max(float(di.sum()), 1.0)  # samples per frame
        bounds = np.concatenate([[0], np.cumsum(di)])
        fade = int(0.012 * SR)
        gate = np.ones(len(audio), dtype=np.float32)
        # the lead-in before the first word too (it can come out as "to" or "uh")
        pauses = [(0, spans[0][0] - 1)] + [(a - 1, a - 1) for a, _b in spans[1:]]
        for j0, j in pauses:
            if bounds[j + 1] - bounds[j0] < 4:
                continue
            s0 = int((bounds[j0] + (0 if j0 == 0 else 1.5)) * hop)
            s1 = int((bounds[j + 1] - 1.0) * hop)
            if s1 - s0 > 2 * fade:
                gate[s0:s1] = 0.0
                if s0 >= fade:
                    gate[s0 - fade : s0] = np.linspace(1, 0, fade)
                gate[s1 : s1 + fade] = np.linspace(0, 1, fade)[: len(gate[s1 : s1 + fade])]
        return audio * gate, t


class SpokenChantBackend(VocalBackend):
    """Shantyman and crew chanting in natural speaking voices (Kokoro)."""

    name = "speak"
    stereo = True
    # half the voices' hall: a hall's tail fills the pauses between said
    # words and blurs them ("see you" heard as "see if you're")
    hall = 0.5

    def render(self, ctx: VocalContext) -> Path | None:
        opts = {**ctx.options, **self.options}
        kokoro = KokoroSinger(Path(opts["kokoro_dir"]) if opts.get("kokoro_dir") else None)
        line = SpokenLine(kokoro)
        lead = opts.get("lead_voice") or LEAD
        crew = [v for v in (opts.get("chant_voices") or ",".join(CREW)).split(",") if v]
        crew_n = int(opts.get("crew_size") or len(crew))
        crew = (crew * 3)[: max(1, min(crew_n, 6))]
        flatten = float(opts.get("flatten") if opts.get("flatten") is not None else 0.5)
        shift = float(opts.get("chant_shift") if opts.get("chant_shift") is not None else 4.0)
        rng = np.random.default_rng(int(opts.get("seed") or 7))
        shanty = ctx.shanty
        spb = 60.0 / shanty.bpm
        log(f"Chanting in speaking voices: shantyman {lead}, crew {', '.join(crew)}")

        by_phrase: dict[int, list] = {}
        for n in sorted(shanty.melody, key=lambda n: n.beat):
            by_phrase.setdefault(n.phrase, []).append(n)
        roles = {p.index: p for p in shanty.phrases}
        lines = sorted(by_phrase.items(), key=lambda kv: kv[1][0].beat)
        even = steady_cadence([ns for _, ns in lines], int(getattr(shanty, "subdivision", 2) or 2))
        lines = [(i, [replace(n, beat=b, length=ln) for n, (b, ln) in zip(ns, ev)]) for (i, ns), ev in zip(lines, even)]

        total = int((ctx.total_seconds + 1.0) * SR)
        out = np.zeros((total, 2), dtype=np.float32)
        lead_out = np.zeros((total, 2), dtype=np.float32)

        def place(buf, wav, start, pan, g):
            a = int(round(start * SR))
            if a < 0:
                wav, a = wav[-a:], 0
            b = min(total, a + len(wav))
            if b <= a:
                return
            left, right = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
            buf[a:b, 0] += wav[: b - a] * g * left
            buf[a:b, 1] += wav[: b - a] * g * right

        for k, (idx, notes) in enumerate(lines):
            ph = roles.get(idx)
            role = ph.role if ph else "call"
            refrain = bool(ph and ph.refrain)
            # one word per word-starting note; held-on notes are the word's other syllables
            words, onsets = [], []
            for n in notes:
                if n.word:
                    words.append(n.word)
                    onsets.append(n.beat * spb)
            if not words:
                continue
            end = (notes[-1].beat + notes[-1].length) * spb
            people: list[tuple[str, float]] = []  # voice, pan
            if role != "response":
                people.append((lead, 0.0))
            else:
                for c, v in enumerate(crew):
                    pan = float(np.clip((c - (len(crew) - 1) / 2) / max(1, len(crew) / 2), -0.8, 0.8))
                    people.append((v, pan))
                if not refrain:
                    people.append((lead, 0.0))
            n_people = len(people)
            for v, pan in people:
                other = NEIGHBOUR.get(v, "am_adam" if v != "am_adam" else "am_eric")
                takes = [(v, -SPREAD, 0.0), (f"{v}+{v}+{v}+{other}", SPREAD, 0.012)]
                for voice, side, jit in takes:
                    wav, start = line.say(words, onsets, end, voice, rng, flatten, shift, jitter=jit)
                    rms = float(np.sqrt(np.mean(wav[np.abs(wav) > 0.01] ** 2))) if np.any(np.abs(wav) > 0.01) else 0.0
                    wav = wav * (0.1 / rms if rms > 1e-6 else 1.0)
                    g = np.sqrt(2) / np.sqrt(n_people * 2) * (1.0 if n_people == 1 else n_people**0.12)
                    p = float(np.clip(pan + side, -0.95, 0.95))
                    place(out, wav, start, p, g)
                    if n_people == 1:
                        place(lead_out, wav, start, p, g)
            log(f"  phrase {k + 1}/{len(lines)} ({role}, {n_people} voice{'s' if n_people > 1 else ''})")
        out = _to_rate(out, SR, ctx.sample_rate)
        lead_out = _to_rate(lead_out, SR, ctx.sample_rate)
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.98:
            out *= 0.98 / peak
            lead_out *= 0.98 / peak
        path = ctx.work_dir / "vocals_shanty.wav"
        write_audio(path, out, ctx.sample_rate)
        write_audio(ctx.work_dir / "vocals_lead.wav", lead_out, ctx.sample_rate)
        (ctx.work_dir / "vocals_credit.txt").write_text("Vocals: Kokoro-82M by hexgrad (Apache-2.0), spoken in rhythm by Shantifier\n")
        return path
