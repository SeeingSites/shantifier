"""A chant spoken by natural voices: Kokoro (Apache-2.0) speaking the words
in rhythm, rather than a singing model held on one pitch.

Each line is spoken the way Kokoro says it as plain speech, with its own
stresses, rises and falls, and only two things changed: every word starts
on its beat (from :func:`soulx.steady_cadence`), stretched or squeezed a
little to fit, with the rest of the beat a pause; and the voice's own
intonation is narrowed toward one pitch, moved down to about 165 Hz for
the women (95 Hz for the men) where the voice speaks higher, so the line is
said flat and steady, the way a shanty is called,
without being put on a note. Nothing is pitch-corrected afterwards.

Every voice is double-tracked: the same person said twice, one take to the
left of where they stand and one to the right. Kokoro gives the same audio
for the same input, so the second take is their voice blended a quarter with
a neighbouring voice, with its own timing and intonation, which makes it a
second performance rather than a copy (a copy would phase).

Options: ``voices`` (``women``, the default, or ``men``), ``lead_voice``
(default ``af_kore``; ``am_onyx`` for the men), ``chant_voices`` (the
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

# Who chants: a shantywoman and her crew by default, or men (--voices men).
# The lead is the lowest of each set; the crew the next lowest. Each voice's
# intonation is narrowed toward a home pitch (moved down where she or he
# speaks higher, never up).
VOICE_SETS = {
    # Kokoro's women speak around 150-220 Hz: af_kore 149, af_sky 162,
    # af_river 174, bf_emma 186 (the whispery af_nicole is left out)
    "women": {"lead": "af_kore", "crew": ["bf_emma", "af_river", "af_sky"], "home_hz": 165.0},
    # its men 90-150 Hz: am_onyx 90, bm_lewis 105, am_echo 107, am_michael 115
    "men": {"lead": "am_onyx", "crew": ["bm_lewis", "am_echo", "am_michael"], "home_hz": 95.0},
}
DEFAULT_VOICES = "women"
LEAD = VOICE_SETS[DEFAULT_VOICES]["lead"]
CREW = VOICE_SETS[DEFAULT_VOICES]["crew"]
# the voice each person's second take is blended with
NEIGHBOUR = {
    "am_onyx": "am_echo",
    "bm_lewis": "am_onyx",
    "am_echo": "bm_lewis",
    "am_michael": "am_liam",
    "af_kore": "af_sky",
    "bf_emma": "bf_isabella",
    "af_river": "af_aoede",
    "af_sky": "af_kore",
}
SPREAD = 0.6  # each take sits this far left and right of the singer

# Kokoro's voices by the pitch each one naturally speaks at (median Hz), for
# matching a voice to the original singer (--voices auto). am_santa and the
# whispery af_nicole are left out, and af_alloy, whose pitch wanders.
PALETTE = {
    "male": {
        "am_onyx": 90, "bm_lewis": 105, "am_echo": 107, "am_michael": 115, "am_liam": 117, "am_adam": 120,
        "bm_fable": 123, "am_puck": 125, "bm_daniel": 126, "am_fenrir": 135, "bm_george": 148, "am_eric": 149,
    },
    "female": {
        "af_kore": 149, "af_nova": 157, "af_sky": 162, "af_river": 174, "af_aoede": 181, "bf_emma": 186,
        "bf_lily": 188, "af_bella": 196, "af_heart": 198, "af_sarah": 198, "af_jessica": 206, "bf_isabella": 206,
        "bf_alice": 221,
    },
}
# A sung register (median Hz of a singer's lines) maps onto the speaking
# range of the same kind of voice: a man singing 100 Hz is spoken at 90, one
# singing 330 at 150; a woman singing 200 at 140, one singing 700 at 221.
SUNG = {"male": (100.0, 330.0, 90.0, 150.0), "female": (200.0, 700.0, 140.0, 221.0)}


def speaking_pitch(sung_hz: float, voice: str) -> float:
    lo, hi, tlo, thi = SUNG[voice]
    x = float(np.clip(np.log(sung_hz / lo) / np.log(hi / lo), 0.0, 1.0))
    return tlo * (thi / tlo) ** x


def _nearest(voice: str, hz: float, skip=()) -> list[str]:
    pal = PALETTE[voice]
    return sorted((v for v in pal if v not in skip), key=lambda v: abs(np.log(pal[v] / hz)))


def cast(singers: list[dict]) -> dict | None:
    """Voices for the original's singers: for each kind of voice heard (a
    man's, a woman's), the Kokoro voice nearest that singer's register as the
    lead, and a crew of the next nearest (two of the main singer's kind and one
    of the other's in a duet). None if nobody was heard."""
    heard: dict[str, list[float]] = {}
    for s in singers:
        heard.setdefault(s["voice"], []).append(s["hz"] or 0.0)
    if not heard:
        return None
    count = {v: len(hz) for v, hz in heard.items()}
    main = max(count, key=count.get)
    lead, home = {}, {}
    for v, hz in heard.items():
        known = [h for h in hz if h > 0]
        sung = float(np.median(known)) if known else (130.0 if v == "male" else 300.0)
        home[v] = speaking_pitch(sung, v)
        lead[v] = _nearest(v, home[v])[0]
    leads = set(lead.values())
    if len(heard) > 1:
        other = next(v for v in heard if v != main)
        crew = _nearest(main, home[main], leads)[:2] + _nearest(other, home[other], leads)[:1]
    else:
        crew = _nearest(main, home[main], leads)[:3]
    homes = {lead[v]: home[v] for v in lead}
    for c in crew:
        homes[c] = home["male" if c in PALETTE["male"] else "female"]
    return {"main": main, "lead": lead, "home": homes, "crew": crew, "by_line": [s["voice"] for s in singers]}


def neighbour(voice: str) -> str:
    """The voice a person's second take is blended with: a set one, or the
    nearest of the same kind."""
    if voice in NEIGHBOUR:
        return NEIGHBOUR[voice]
    kind = "female" if voice in PALETTE["female"] or voice[1:2] == "f" else "male"
    hz = PALETTE[kind].get(voice, 180.0 if kind == "female" else 120.0)
    return _nearest(kind, hz, {voice})[0]


def loosen(rng: np.random.Generator, n: int, amount: float) -> np.ndarray:
    """How far (seconds) each of a line's n words is said off the beat. A
    caller doesn't hit every beat dead on: one line pushes a little, the next
    lays back, and each word drifts a few hundredths of a second from where
    the last one landed, so the offsets wander rather than jump. The first
    word stays near its beat. ``amount`` 0 is on the grid, 1 the default."""
    if amount <= 0 or n == 0:
        return np.zeros(n)
    lean = rng.normal(0.0, 0.012 * amount)  # the whole line early or late
    walk = np.zeros(n)
    for i in range(1, n):
        walk[i] = 0.55 * walk[i - 1] + rng.normal(0.0, 0.018 * amount)
    return np.clip(lean + walk, -0.06 * amount, 0.06 * amount)


def _word_tokens(word: str, vocab: dict) -> list[str]:
    return [c for c in word_ipa(word) if c in vocab]


VOWELS = set("aeiouæɑɐɒɔəɚɛɜɝɪʊʌᵻɨʉøœɤɯyʏ")


class SpokenLine:
    """One line said by one voice, its words on given times."""

    def __init__(self, kokoro: KokoroSinger):
        self.k = kokoro

    def say(self, words: list[str], onsets: list[float], end: float, voice: str, rng: np.random.Generator,
            flatten: float = 0.5, shift: float = 4.0, jitter: float = 0.0, home_hz: float = 95.0,
            fill: np.ndarray | None = None) -> tuple[np.ndarray, float]:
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
            share = 0.9 if fill is None else float(fill[i])
            scale = float(np.clip(room * share / max(speech, 1.0), 0.75, 2.0))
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
        chosen = str(opts.get("voices") or "auto")
        matched = cast(opts.get("singers") or []) if chosen == "auto" else None
        vs = VOICE_SETS.get(chosen, VOICE_SETS[DEFAULT_VOICES])
        if matched:
            lead = opts.get("lead_voice") or matched["lead"][matched["main"]]
            crew = [v for v in (opts.get("chant_voices") or ",".join(matched["crew"])).split(",") if v]
            homes = dict(matched["home"])
        else:
            lead = opts.get("lead_voice") or vs["lead"]
            crew = [v for v in (opts.get("chant_voices") or ",".join(vs["crew"])).split(",") if v]
            homes = {}
        default_home = float(opts.get("home_hz") or (matched["home"][lead] if matched and lead in matched["home"] else vs["home_hz"]))
        if opts.get("home_hz"):
            homes = {}

        def home_of(v: str) -> float:
            return homes.get(v, default_home)

        def lead_for(ph) -> str:
            """The original singer's match for this line, unless the lead voice was chosen."""
            if not matched or opts.get("lead_voice") or ph is None or ph.line is None:
                return lead
            by_line = matched["by_line"]
            return matched["lead"][by_line[ph.line]] if 0 <= ph.line < len(by_line) else lead

        loose = float(opts.get("looseness") if opts.get("looseness") is not None else 1.0)
        crew_n = int(opts.get("crew_size") or len(crew))
        crew = (crew * 3)[: max(1, min(crew_n, 6))]
        flatten = float(opts.get("flatten") if opts.get("flatten") is not None else 0.5)
        shift = float(opts.get("chant_shift") if opts.get("chant_shift") is not None else 4.0)
        rng = np.random.default_rng(int(opts.get("seed") or 7))
        shanty = ctx.shanty
        spb = 60.0 / shanty.bpm
        if matched and len(matched["lead"]) > 1 and not opts.get("lead_voice"):
            log(f"Chanting in speaking voices: leads {', '.join(f'{v} for the {k}' for k, v in matched['lead'].items())}, crew {', '.join(crew)}")
        else:
            log(f"Chanting in speaking voices: lead {lead}, crew {', '.join(crew)}")

        by_phrase: dict[int, list] = {}
        for n in sorted(shanty.melody, key=lambda n: n.beat):
            by_phrase.setdefault(n.phrase, []).append(n)
        roles = {p.index: p for p in shanty.phrases}
        lines = sorted(by_phrase.items(), key=lambda kv: kv[1][0].beat)
        if not getattr(shanty, "cadenced", False):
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

        caller = lead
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
            if role != "response":
                caller = lead_for(ph)
            people: list[tuple[str, float]] = []  # voice, pan
            if role != "response":
                people.append((caller, 0.0))
            else:
                for c, v in enumerate(crew):
                    pan = float(np.clip((c - (len(crew) - 1) / 2) / max(1, len(crew) / 2), -0.8, 0.8))
                    people.append((v, pan))
                if not refrain:
                    people.append((caller, 0.0))
            n_people = len(people)
            # the line's timing: the caller (or the crew together) a little
            # off the grid, each of the crew a touch off the others
            group = loosen(rng, len(words), loose)
            fill = np.clip(rng.normal(0.85, 0.06 * min(loose, 2.0), len(words)), 0.7, 0.97) if loose > 0 else None
            if fill is not None:
                fill[-1] = 1.0  # the last word of a line is drawn out
            for v, pan in people:
                other = neighbour(v)
                own = group + (loosen(rng, len(words), 0.4 * loose) if n_people > 1 else 0.0)
                said = list(np.asarray(onsets) + own)
                for i in range(1, len(said)):  # keep each word after the one before
                    said[i] = max(said[i], said[i - 1] + 0.06)
                takes = [(v, -SPREAD, 0.0), (f"{v}+{v}+{v}+{other}", SPREAD, 0.012)]
                for voice, side, jit in takes:
                    wav, start = line.say(words, said, end, voice, rng, flatten, shift, jitter=jit, home_hz=home_of(v), fill=fill)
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
