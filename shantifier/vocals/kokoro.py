"""Built-in shanty crew: a free speech model taught to sing.

Kokoro (82M parameters, Apache-2.0, https://github.com/hexgrad/kokoro) is a
text-to-speech model whose decoder makes its sound from a pitch curve and
per-phoneme durations. Shantifier opens those two up: the ONNX graph is
patched once at install time (``shantify-voice install kokoro``) so the
durations and the pitch curve become inputs. We then hand it the shanty's
melody: every vowel is held for exactly its note, consonants keep the length
the model would speak them with and sit just before the beat, and the pitch
follows the tune with short glides and vibrato on long notes.

Kokoro ships many speaker styles. The shantyman is one deep male voice; the
crew is several different male voices singing together, some on the tune and
some a third below, each slightly off in timing and tuning like real people.

No account, key or terms to accept: the weights are Apache-2.0 and are
downloaded from the kokoro-onnx project's GitHub releases.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..util import log, write_audio
from .base import VocalBackend, VocalContext
from .diffsinger import (
    Segment,
    SungNote,
    choose_transpose,
    pitch_curve,
    plan_segments,
    shantifier_home,
)
from .ds_text import Syllable, clean_word

SR = 24000
FRAME = 600 / SR  # one duration unit (25 ms)
F0_FRAME = FRAME / 2  # the pitch curve runs at twice the duration rate

VOWELS = set("aeiouæɐɑɒɔəɚɛɜɪʊʌᵻᵊɝɤɨøœɘɵAIOWY")
DIPHTHONGS = {"eɪ", "aɪ", "oʊ", "aʊ", "ɔɪ", "əʊ", "ɪə", "eə", "ʊə"}
UNVOICED = set("ptkfθsʃhçxʧʦʨʂɕʔ")
STRESS = set("ˈˌ")
LENGTH = "ː"
GOOD_ONSETS = {
    "pɹ", "bɹ", "tɹ", "dɹ", "kɹ", "ɡɹ", "fɹ", "θɹ", "ʃɹ", "pl", "bl", "kl", "ɡl", "fl", "sl",
    "sp", "st", "sk", "sm", "sn", "sw", "tw", "kw", "dw", "pj", "bj", "kj", "fj", "mj", "hj",
}  # fmt: skip
FILLER = Syllable(["l"], "ɑː", [])

# Male speakers in Kokoro v1.0. The first is the shantyman.
LEAD_VOICE = "am_onyx"
# The first four hold a tune best when sung; the crew always has them.
CREW_VOICES = ["am_eric", "am_liam", "am_fenrir", "am_michael", "bm_george", "bm_daniel", "am_echo"]


def kokoro_dir() -> Path:
    return Path(os.environ.get("SHANTIFIER_KOKORO") or shantifier_home() / "kokoro")


def kokoro_installed(root: Path | None = None) -> bool:
    root = root or kokoro_dir()
    return (root / "voices-v1.0.bin").exists() and (
        (root / "kokoro-sing.onnx").exists() or (root / "kokoro-v1.0.onnx").exists()
    )


def patch_model(src: Path, dst: Path) -> Path:
    """Expose Kokoro's per-phoneme durations and pitch curve as graph inputs.

    Inputs added: ``durations`` [1, tokens] (frames of 25 ms), ``f0``
    [1, 2 * frames] (Hz) and ``energy`` [1, 2 * frames]. Outputs added: the
    model's own ``pred_dur``, ``pred_f0`` and ``pred_n`` (its energy curve).
    """
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(str(src))
    g = model.graph
    names = {n.name: n for n in g.node}
    cast, unsq = names.get("/encoder/Cast"), names.get("/decoder/decoder/Unsqueeze")
    unsq_n = names.get("/decoder/decoder/Unsqueeze_1")
    if cast is None or unsq is None or unsq_n is None or cast.input[0] != "/encoder/Clip_output_0":
        raise RuntimeError(f"{src} is not the Kokoro v1.0 ONNX graph this patch expects")
    g.input.extend(
        [
            helper.make_tensor_value_info("durations", TensorProto.FLOAT, [1, "n_tokens"]),
            helper.make_tensor_value_info("f0", TensorProto.FLOAT, [1, "n_f0"]),
            helper.make_tensor_value_info("energy", TensorProto.FLOAT, [1, "n_f0"]),
        ]
    )
    cast.input[0] = "durations"
    unsq.input[0] = "f0"
    unsq_n.input[0] = "energy"
    for name, out in [
        ("/encoder/Clip_output_0", "pred_dur"),
        ("/encoder/Reshape_output_0", "pred_f0"),
        ("/encoder/Reshape_1_output_0", "pred_n"),
    ]:
        g.node.append(helper.make_node("Identity", [name], [out]))
        g.output.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, None))
    tmp = dst.with_suffix(".tmp")
    onnx.save(model, str(tmp))
    tmp.replace(dst)
    return dst


# ------------------------------------------------------------------ text
@lru_cache(maxsize=1)
def _tokenizer():
    from kokoro_onnx.tokenizer import Tokenizer

    return Tokenizer()


# Everyday sung words the phonemizer gets wrong ("I'ma" as "I mah", "'em" as "M").
_SAY = {
    "i'ma": "ˈaɪmə",
    "imma": "ˈɪmə",
    "em": "əm",
    "tryna": "tɹˈaɪnə",
    "ya'll": "jˈɔːl",
    "yall": "jˈɔːl",
}


@lru_cache(maxsize=4096)
def word_ipa(word: str, lang: str = "en-us") -> str:
    w = clean_word(word)
    if not w:
        return ""
    if w in _SAY:
        return _SAY[w]
    tk = _tokenizer()
    ipa = tk.phonemize(w, lang).strip()
    return "".join(ch for ch in ipa if ch in tk.vocab and ch != " ")


def _affricates(cons: list[str]) -> list[str]:
    """Keep "dʒ" and "tʃ" together: they are one sound and start a syllable whole."""
    out: list[str] = []
    for c in cons:
        if out and out[-1] in ("d", "t") and c in ("ʒ", "ʃ"):
            out[-1] += c
        else:
            out.append(c)
    return out


def syllabify_ipa(ipa: str) -> list[Syllable]:
    """Split one word's IPA into syllables (onset, nucleus, coda)."""
    chars = list(ipa)
    nuclei: list[tuple[int, int]] = []
    i = 0
    while i < len(chars):
        if chars[i] in VOWELS:
            j = i + 1
            if j < len(chars) and chars[j] == LENGTH:
                j += 1
            elif j < len(chars) and chars[i] + chars[j] in DIPHTHONGS:
                j += 1
            nuclei.append((i, j))
            i = j
        else:
            i += 1
    if not nuclei:
        return []
    sylls: list[Syllable] = []
    prev_end = 0
    for k, (a, b) in enumerate(nuclei):
        cluster = chars[prev_end:a]
        if k == 0:
            onset, coda_prev = cluster, []
        else:
            cons = _affricates([c for c in cluster if c not in STRESS])
            stress = [c for c in cluster if c in STRESS]
            take = 0 if not cons else 1
            if len(cons) >= 2 and "".join(cons[-2:]) in GOOD_ONSETS:
                take = 2
            onset = stress + list("".join(cons[len(cons) - take :]))
            coda_prev = list("".join(cons[: len(cons) - take]))
        if sylls:
            sylls[-1].coda.extend(coda_prev)
        sylls.append(Syllable(list(onset), "".join(chars[a:b]), []))
        prev_end = b
    sylls[-1].coda.extend(chars[prev_end:])
    return sylls


class KokoroText:
    """The word-to-syllable interface :func:`plan_segments` expects."""

    def __init__(self, lang: str = "en-us"):
        self.lang = lang

    def word_syllables(self, text: str) -> list[Syllable]:
        out: list[Syllable] = []
        for w in text.split():
            out.extend(syllabify_ipa(word_ipa(w, self.lang)))
        return out

    def filler(self) -> Syllable:
        return Syllable(list(FILLER.onset), FILLER.vowel, [])


# ------------------------------------------------------------------ model
@dataclass
class Singer:
    """One person in the crew."""

    voice: str
    harmony: bool = False  # sings a third below the tune
    octave: int = 0  # semitones (0 or -12)
    detune_cents: float = 0.0
    delay: float = 0.0  # seconds late
    gain: float = 1.0
    pan: float = 0.0  # -1 left .. 1 right
    seed: int = 0  # own vibrato rate and phase, pitch drift
    grit: float = 0.0  # 0..1: rasp for the shantyman (see roughen())


class KokoroSinger:
    def __init__(self, root: Path | None = None, threads: int | None = None):
        import onnxruntime as ort

        self.root = root or kokoro_dir()
        sing = self.root / "kokoro-sing.onnx"
        if not sing.exists():
            base = self.root / "kokoro-v1.0.onnx"
            if not base.exists():
                raise FileNotFoundError(
                    f"No Kokoro model in {self.root}. Install it with:  shantify-voice install kokoro"
                )
            log("Preparing the Kokoro model for singing (one time)")
            patch_model(base, sing)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if threads:
            so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(sing), so, providers=["CPUExecutionProvider"])
        self.voices = dict(np.load(self.root / "voices-v1.0.bin"))
        self.vocab = _tokenizer().vocab
        self.text = KokoroText()
        self.space = self.vocab[" "]
        # Kokoro takes the pitch curve only as a hint (it was trained on
        # speech), so its vowels drift off the note and a line sounds spoken.
        # WORLD puts each vowel back on its note (see repitch()).
        self.use_world = os.environ.get("SHANTIFIER_KOKORO_REPITCH", "1") != "0" and _has_world()
        if not self.use_world and os.environ.get("SHANTIFIER_KOKORO_REPITCH", "1") != "0":
            log("pyworld is not installed: the voices will drift off their notes (pip install 'shantifier[voice]')")

    def style(self, voice: str, n_tokens: int) -> np.ndarray:
        names = voice.split("+")
        packs = [self.voices[v] for v in names]
        idx = min(max(n_tokens, 1), len(packs[0]) - 1)
        return np.mean([p[idx] for p in packs], axis=0).reshape(1, 256).astype(np.float32)

    def _run(self, ids: list[int], style: np.ndarray, durations: np.ndarray, f0: np.ndarray, energy=None):
        if energy is None:
            energy = np.zeros_like(f0)
        return self.session.run(
            None,
            {
                "tokens": np.array([ids], dtype=np.int64),
                "style": style,
                "speed": np.ones(1, dtype=np.float32),
                "durations": durations.reshape(1, -1).astype(np.float32),
                "f0": f0.reshape(1, -1).astype(np.float32),
                "energy": np.asarray(energy).reshape(1, -1).astype(np.float32),
            },
        )

    def natural_durations(self, ids: list[int], style: np.ndarray) -> np.ndarray:
        n = len(ids)
        out = self._run(ids, style, np.ones(n), np.zeros(2 * n))
        return np.asarray(out[1]).reshape(-1)

    def sing(self, seg: Segment, singer: Singer) -> tuple[np.ndarray, float]:
        """Sing one phrase. Returns (audio at 24 kHz, start time in seconds)."""
        groups = self._layout(seg)
        tokens = [tk for g in groups for part in ("pre", "nuc", "coda") for tk in g[part]]
        ids = [0] + [self.vocab[t] for t, _ in tokens] + [0]
        style = self.style(singer.voice, len(ids) - 2)
        nat = self.natural_durations(ids, style)[1:-1] * FRAME  # seconds, per token
        ends, t0 = self._timeline(seg, groups, nat)
        # Seconds -> whole frames, rounding the boundaries so nothing drifts.
        bounds = np.round((np.array(ends) - t0) / FRAME).astype(int)
        lead_in, tail = self.lead_in, 6
        durs = np.diff(np.concatenate([[0], bounds])).clip(0)
        tokens, durs = self._split_long(tokens, durs)
        ids = [0] + [self.vocab[t] for t, _ in tokens] + [0]
        durs = np.concatenate([[lead_in], durs, [tail]]).astype(np.float32)
        total = int(durs.sum())
        start = t0 - lead_in * FRAME
        f0, sung = self._f0(seg, tokens, durs, start, total, singer)
        self._last = (f0, sung)  # the planned pitch and vowel frames, for measuring
        # The model's own loudness curve fades over a long phrase, as speech
        # does; a singer holds the tone, so lift the vowels to an even level.
        pred_n = np.asarray(self._run(ids, style, durs, f0)[3]).reshape(-1)[: len(f0)]
        energy = self._energy(pred_n, sung)
        audio = np.asarray(self._run(ids, style, durs, f0, energy)[0]).reshape(-1)
        if self.use_world:
            audio = repitch(audio, f0, sung, SR, period_doubling=0.35 * singer.grit)
        audio = hold_level(audio.astype(np.float32), sung)
        return audio, start + singer.delay

    max_hold = int(os.environ.get("SHANTIFIER_KOKORO_HOLD", "12"))
    # Half a second of silence before each phrase: with less, the model
    # swallows the phrase's first consonant ("Roll" is heard as "All").
    lead_in = int(os.environ.get("SHANTIFIER_KOKORO_LEADIN", "20"))

    def _split_long(self, tokens, durs):
        """Kokoro blurs a single phoneme held much longer than speech ever
        holds one (words get harder to make out), so a vowel longer than 0.3 s
        is sung as a run of the same vowel."""
        if self.max_hold <= 0:
            return tokens, durs
        out_t, out_d = [], []
        for tk, d in zip(tokens, durs):
            if tk[1] == "vowel" and d > self.max_hold:
                n = int(np.ceil(d / self.max_hold))
                parts = np.diff(np.round(np.linspace(0, d, n + 1)).astype(int))
                for p in parts:
                    out_t.append(tk)
                    out_d.append(p)
            else:
                out_t.append(tk)
                out_d.append(d)
        return out_t, np.array(out_d)

    # -- layout -----------------------------------------------------------
    def _layout(self, seg: Segment) -> list[dict[str, list[tuple[str, str]]]]:
        """Tokens per syllable: ``pre`` (word gap, stress, onset), ``nuc`` (vowel), ``coda``."""
        groups = []
        for k, sp in enumerate(seg.spans):
            pre: list[tuple[str, str]] = []
            if sp.word_start and k > 0:
                pre.append((" ", "space"))
            pre += [(c, "stress" if c in STRESS else "onset") for c in sp.syl.onset]
            v = sp.syl.vowel
            nuc = [(v[0], "vowel")] + [(c, "length" if c == LENGTH else "glide") for c in v[1:]]
            coda = [(c, "stress" if c in STRESS else "coda") for c in sp.syl.coda]
            keep = lambda xs: [(t, kind) for t, kind in xs if t in self.vocab]  # noqa: E731
            groups.append({"pre": keep(pre), "nuc": keep(nuc) or [("ə", "vowel")], "coda": keep(coda)})
        return groups

    @staticmethod
    def _timeline(seg: Segment, groups, nat) -> tuple[list[float], float]:
        """End time (seconds) of every token, and the phrase's start time.

        Vowels start on their note and hold until the next syllable's
        consonants (or the note's end); onset consonants take the length the
        model would speak them with and sit just before the beat.
        """
        spans = seg.spans
        idx = 0
        want_on, want_coda = [], []
        for g in groups:
            w = []
            for t, kind in g["pre"]:
                w.append(float(np.clip(nat[idx], 0.035, 0.12)) if kind == "onset" else 0.0)
                idx += 1
            idx += len(g["nuc"])
            c = []
            for t, kind in g["coda"]:
                c.append(float(np.clip(nat[idx], 0.035, 0.10)) if kind == "coda" else 0.0)
                idx += 1
            want_on.append(w)
            want_coda.append(c)
        # The consonants before a note are sung at the end of the note before
        # it; on short notes they used to eat most of it, and the pitch went
        # with them. They take at most half of that note (squeezed, not dropped).
        for s in range(1, len(spans)):
            room = 0.5 * max(0.0, spans[s - 1].end - spans[s - 1].start)
            need = sum(want_on[s])
            if need > room and need > 0:
                want_on[s] = [x * max(room, 0.03 * len(want_on[s])) / need for x in want_on[s]]
        ends: list[float] = []
        t0 = spans[0].start - sum(want_on[0]) - 0.05
        cursor = t0
        for s, (sp, g) in enumerate(zip(spans, groups)):
            w = want_on[s]
            need = sum(w)
            v_start = max(sp.start, cursor + 0.02 * len(w))
            on_start = v_start - need
            if on_start < cursor:  # not enough room: squeeze the consonants
                scale = (v_start - cursor) / need if need > 0 else 1.0
                w = [x * scale for x in w]
                on_start = cursor
            gap = on_start - cursor
            t = cursor
            for (tok, kind), x in zip(g["pre"], w):
                if kind == "space" and gap > 0:
                    x, gap = x + gap, 0.0  # a rest between words becomes the word gap
                t += x
                ends.append(t)
            if gap > 0:  # rest inside a word: stretch the last onset token
                t += gap
                if g["pre"]:
                    ends[-1] = t
            t = max(t, v_start)
            if not g["pre"] and ends:
                ends[-1] = max(ends[-1], t)  # stretch whatever came before up to the beat
            if s + 1 < len(spans):
                nxt = spans[s + 1].start - sum(want_on[s + 1])
                region_end = min(sp.end, nxt)
            else:
                region_end = sp.end
            region_end = max(region_end, t + 0.08)
            c = want_coda[s]
            coda_len = min(sum(c), 0.45 * (region_end - t))
            v_len = region_end - coda_len - t
            parts = np.array([1.0 if kind == "vowel" else 0.2 if kind == "glide" else 0.15 for _, kind in g["nuc"]])
            parts = parts / parts.sum()
            if len(parts) > 1:  # keep offglides short on long notes, like singers do
                glide = min(0.12, v_len * (1 - parts[0])) if v_len > 0 else 0.0
                parts = np.array([1.0 - glide / v_len] + [glide / v_len / (len(parts) - 1)] * (len(parts) - 1))
            for p in parts:
                t += v_len * p
                ends.append(t)
            cs = coda_len / sum(c) if sum(c) > 0 else 0.0
            for x in c:
                t += x * cs
                ends.append(t)
            cursor = t
        return list(np.maximum.accumulate(np.array(ends))), t0

    def _f0(self, seg: Segment, tokens, durs: np.ndarray, start: float, total: int, singer: Singer) -> np.ndarray:
        n = 2 * total
        notes = seg.notes
        if singer.harmony or singer.octave:
            notes = [replace(nt, pitch=nt.pitch + singer.octave) for nt in seg.notes]
        rng = np.random.default_rng(singer.seed)
        midi = pitch_curve(Segment(seg.role, notes, seg.spans), start, n, F0_FRAME, singer.detune_cents, rng=rng)
        # Each person drifts a little around the note, slowly, in their own way;
        # the shantyman's voice also wavers a little faster (a rougher tone).
        drift = np.cumsum(rng.normal(0.0, 1.0, n))
        drift = np.convolve(drift - np.linspace(drift[0], drift[-1], n), np.ones(15) / 15, mode="same")
        midi = midi + 0.12 * drift / (np.abs(drift).max() + 1e-9)
        if singer.grit > 0:
            jit = np.convolve(rng.normal(0.0, 1.0, n), np.ones(3) / 3, mode="same")
            midi = midi + 0.08 * singer.grit * jit
        hz = 440.0 * 2 ** ((midi - 69) / 12)
        voiced = np.zeros(n, dtype=bool)
        sung = np.zeros(n, dtype=bool)
        pos = int(durs[0])
        for (tok, kind), d in zip(tokens, durs[1:-1]):
            d = int(d)
            if kind in ("vowel", "glide", "length"):
                sung[2 * pos : 2 * (pos + d)] = True
            if kind in ("vowel", "glide", "length") or (kind in ("onset", "coda") and tok not in UNVOICED):
                voiced[2 * pos : 2 * (pos + d)] = True
            pos += d
        return np.where(voiced, hz, 0.0), sung

    @staticmethod
    def _energy(pred_n: np.ndarray, sung: np.ndarray) -> np.ndarray:
        n = pred_n.astype(np.float64).copy()
        if not sung.any():
            return n
        floor = float(np.percentile(n[sung], 80))
        lifted = np.where(sung, np.maximum(n, floor), n)
        k = np.hanning(9)
        k /= k.sum()
        return np.convolve(np.pad(lifted, 4, mode="edge"), k, mode="valid")


# ------------------------------------------------------------------ backend
def harmony_segment(seg: Segment, tonic: int, scale: tuple[int, ...]) -> Segment:
    from ..arrange import third_below

    notes = [SungNote(n.start, n.end, third_below(int(round(n.pitch)), tonic, scale)) for n in seg.notes]
    return Segment(seg.role, notes, seg.spans)


def crew_for(n: int, rng: np.random.Generator, harmony: bool = True) -> list[Singer]:
    """The crew: most of them on the tune, so it carries; one on the harmony
    a third below, a little quieter; one an octave down, the deep voice under
    a crew. The voices that hold a tune best come first."""
    steady, rest = CREW_VOICES[:4], CREW_VOICES[4:]
    rng.shuffle(steady)
    rng.shuffle(rest)
    voices = steady + rest
    crew = []
    for k in range(n):
        harm = harmony and n >= 3 and k == 1
        low = n >= 4 and k == 2
        crew.append(
            Singer(
                voice=voices[k % len(voices)],
                harmony=harm,
                octave=-12 if low else 0,
                detune_cents=float(rng.uniform(-10, 10)),
                # Men singing together come in a little apart (10 to 35 ms;
                # more and the consonants blur).
                delay=float(rng.uniform(0.01, 0.035)),
                gain=float(rng.uniform(0.8, 1.0)) * (10 ** (-4 / 20) if harm else 10 ** (-6 / 20) if low else 1.0),
                pan=float(np.clip((k - (n - 1) / 2) / max(1, n / 2), -0.9, 0.9)),
                seed=int(rng.integers(1 << 30)),
                grit=0.25,
            )
        )
    return crew


class KokoroCrewBackend(VocalBackend):
    """Shantyman and crew sung by Kokoro's male voices (the default).

    Options: ``lead_voice`` (Kokoro speaker for the shantyman; ``a+b`` blends
    two), ``crew_size`` (singers on the crew lines; default 6),
    ``voice_center`` (MIDI note the tune is moved near by octaves; default 54,
    F#3), ``grit`` (the shantyman's rasp, 0..1; default 0.6), ``seed``.
    """

    name = "kokoro"
    stereo = True

    def render(self, ctx: VocalContext) -> Path | None:
        from ..arrange import scale_for

        opts = {**ctx.options, **self.options}
        singer = KokoroSinger(Path(opts["kokoro_dir"]) if opts.get("kokoro_dir") else None)
        lead_voice = opts.get("lead_voice") or LEAD_VOICE
        crew_n = int(opts.get("crew_size") or 6)
        center = float(opts.get("voice_center") or 54)
        rng = np.random.default_rng(int(opts.get("seed") or 7))
        transpose = choose_transpose(ctx.shanty, center)
        segs = plan_segments(ctx.shanty, singer.text, transpose)
        scale = scale_for(ctx.shanty, ctx.shanty.is_major)
        tonic = ctx.shanty.tonic
        log(f"Singing {len(segs)} phrases: shantyman {lead_voice}, crew of {crew_n} (octave shift {transpose:+d})")

        total = int((ctx.total_seconds + 1.0) * SR)
        out = np.zeros((total, 2), dtype=np.float32)
        lead_out = np.zeros((total, 2), dtype=np.float32)
        grit = float(opts["grit"]) if opts.get("grit") is not None else 0.6
        lead = Singer(voice=lead_voice, grit=grit, seed=1)
        for k, seg in enumerate(segs):
            if seg.role != "response":
                people = [lead]
            elif seg.refrain:
                people = crew_for(crew_n, rng)  # the crew's answer
            else:
                people = crew_for(crew_n, rng) + [lead]  # a chorus: everyone sings
            harm = harmony_segment(seg, tonic, scale) if any(p.harmony for p in people) else None
            # The crew is several men at once: a little louder than the
            # shantyman alone (about 2 dB for six), the way a chorus comes in,
            # but not so loud that his verses sound far away.
            norm = 1.0 if len(people) == 1 else 1.0 / np.sqrt(sum(p.gain**2 for p in people)) * len(people) ** 0.12
            if seg.role == "response" and seg.refrain:
                norm *= 10 ** (1.5 / 20)  # the crew's answer comes in strong (more pushes the shantyman down in the mix)
            for p in people:
                wav, start = singer.sing(harm if p.harmony and harm else seg, p)
                wav = _level(wav)
                if p.grit > 0:
                    wav = roughen(wav, SR, p.grit, seed=k)
                a = int(round(start * SR))
                if a < 0:
                    wav, a = wav[-a:], 0
                b = min(total, a + len(wav))
                if b <= a:
                    continue
                left, right = np.cos((p.pan + 1) * np.pi / 4), np.sin((p.pan + 1) * np.pi / 4)
                g = p.gain * norm * np.sqrt(2)
                out[a:b, 0] += wav[: b - a] * g * left
                out[a:b, 1] += wav[: b - a] * g * right
                if len(people) == 1:  # the shantyman alone: also on his own stem, for the mix
                    lead_out[a:b, 0] += wav[: b - a] * g * left
                    lead_out[a:b, 1] += wav[: b - a] * g * right
            log(f"  phrase {k + 1}/{len(segs)} ({seg.role}, {len(people)} voice{'s' if len(people) > 1 else ''})")
        out = _to_rate(out, SR, ctx.sample_rate)
        lead_out = _to_rate(lead_out, SR, ctx.sample_rate)
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.98:
            out *= 0.98 / peak
            lead_out *= 0.98 / peak
        path = ctx.work_dir / "vocals_shanty.wav"
        write_audio(path, out, ctx.sample_rate)
        # The shantyman's lines alone (already in vocals_shanty.wav): the mix
        # lifts them over the band without lifting the crew.
        write_audio(ctx.work_dir / "vocals_lead.wav", lead_out, ctx.sample_rate)
        (ctx.work_dir / "vocals_credit.txt").write_text("Vocals: Kokoro-82M by hexgrad (Apache-2.0), sung by Shantifier\n")
        return path


def hold_level(audio: np.ndarray, sung: np.ndarray, min_hold: float = 0.45, limit_db: float = 8.0) -> np.ndarray:
    """Keep a held vowel at one loudness: the model still lets a long vowel
    fade or swell (it was trained on speech). ``sung`` marks the vowel frames
    (evenly spread over ``audio``); each run of them longer than ``min_hold``
    seconds is evened out to its median loudness, by at most ``limit_db``."""
    if not len(audio) or not sung.any():
        return audio
    from scipy.ndimage import uniform_filter1d

    per = len(audio) / len(sung)
    env = np.sqrt(np.maximum(uniform_filter1d(audio.astype(np.float64) ** 2, max(1, int(0.03 * SR))), 0.0)) + 1e-9
    gain = np.ones(len(audio))
    edges = np.flatnonzero(np.diff(np.concatenate([[0], sung.astype(int), [0]])))
    lim = 10 ** (limit_db / 20)
    for a, b in zip(edges[::2], edges[1::2]):
        s, e = int(a * per), min(len(audio), int(b * per))
        if e - s < min_hold * SR:
            continue
        target = float(np.median(env[s:e]))
        g = np.clip(target / env[s:e], 1 / lim, lim)
        ramp = min(int(0.04 * SR), (e - s) // 4)
        fade = np.ones(e - s)
        fade[:ramp] = np.linspace(0, 1, ramp)
        fade[e - s - ramp :] = np.linspace(1, 0, ramp)
        gain[s:e] = 1 + (g - 1) * fade
    gain = uniform_filter1d(gain, max(1, int(0.05 * SR)))
    return (audio * gain).astype(np.float32)


def _has_world() -> bool:
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import pyworld  # noqa: F401
    except Exception:
        return False
    return True


def repitch(audio: np.ndarray, f0: np.ndarray, sung: np.ndarray, sr: int, period_doubling: float = 0.0) -> np.ndarray:
    """Put the sung vowels on their notes with the WORLD vocoder (pyworld,
    MIT; WORLD, modified BSD): analyse the voice, replace its pitch with the
    planned curve ``f0`` (Hz, 0 where unvoiced, evenly spread over the audio)
    wherever a vowel is sung or the voice is voiced, keep it voiced through
    the vowels, and resynthesise. Consonants keep their own sound.

    ``period_doubling`` (0..1) adds a subharmonic rattle to the vowels: every
    other glottal pulse a little weaker, the sound of a rough, strained voice.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pyworld as pw

    if not len(audio) or not sung.any():
        return audio
    x = audio.astype(np.float64)
    period = 5.0
    a_f0, t = pw.dio(x, sr, frame_period=period, f0_floor=50.0, f0_ceil=600.0)
    a_f0 = pw.stonemask(x, a_f0, t, sr)
    # The planned curve and the vowel marks, at WORLD's frame times.
    pos = np.clip(t * sr / len(x) * len(f0), 0, len(f0) - 1).astype(int)
    want = f0[pos]
    vowel = sung[pos] & (want > 0)
    # Where the tracker lost the pitch inside a vowel, analyse the envelope
    # at the planned pitch: with none, the old harmonics stay in it and
    # fight the new pitch.
    a_f0 = np.where(vowel & (a_f0 <= 0), want, a_f0)
    sp = pw.cheaptrick(x, a_f0, t, sr)
    ap = pw.d4c(x, a_f0, t, sr)
    out_f0 = np.where(vowel, want, a_f0)
    # Through a vowel the voice stays voiced: less noise in the harmonics.
    ap = ap.copy()
    ap[vowel] = np.minimum(ap[vowel], 0.25 + 0.5 * ap[vowel] ** 2)
    y = pw.synthesize(out_f0, sp, ap, sr, frame_period=period)[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    if period_doubling > 0:
        y = _period_doubling(y, out_f0, vowel, period, sr, period_doubling)
    # Only the vowels come from WORLD: consonants keep Kokoro's own sound
    # (resynthesised, they lose their edge and the words get harder to
    # hear). 20 ms crossfades at each join; each vowel at the model's level.
    from scipy.ndimage import uniform_filter1d

    hop = period / 1000 * sr
    m = vowel[np.clip((np.arange(len(x)) / hop).astype(int), 0, len(vowel) - 1)].astype(np.float64)
    m = uniform_filter1d(m, max(1, int(0.02 * sr)))
    win = max(1, int(0.03 * sr))
    e0 = np.sqrt(np.maximum(uniform_filter1d(x**2, win), 0.0)) + 1e-9
    e1 = np.sqrt(np.maximum(uniform_filter1d(y**2, win), 0.0)) + 1e-9
    y = y * np.clip(e0 / e1, 0.25, 4.0)
    return (x * (1 - m) + y * m).astype(np.float32)


def _period_doubling(y: np.ndarray, f0: np.ndarray, vowel: np.ndarray, period: float, sr: int, amount: float) -> np.ndarray:
    """Every other cycle of the voice a little quieter: a subharmonic at half
    the pitch, which the ear hears as a rough, gravelly voice."""
    hop = period / 1000 * sr
    idx = np.arange(len(y))
    fr = np.clip((idx / hop).astype(int), 0, len(f0) - 1)
    hz = np.where(f0[fr] > 0, f0[fr], 0.0)
    phase = np.cumsum(hz / sr) * np.pi  # half the voice's own rate
    on = vowel[fr].astype(np.float64)
    from scipy.ndimage import uniform_filter1d

    on = uniform_filter1d(on, max(1, int(0.03 * sr)))
    return y * (1.0 - amount * on * (1.0 + np.cos(phase)) / 2)


def roughen(wav: np.ndarray, sr: int, amount: float, seed: int = 0) -> np.ndarray:
    """A shantyman's rasp: drive the voice into soft clipping, lift the 2-4
    kHz edge, and make the tone itself rough rather than breathy: an
    irregular buzz in loudness at 70-120 Hz (the rattle of a strained or
    gravelly voice), a slower 25-60 Hz flutter, and only a trace of breath.

    Kokoro's voices are clean newsreader voices; a work-song lead is chesty
    and rough. ``amount`` 0..1 (0.4 by default via the ``grit`` option).
    """
    from scipy import signal

    if amount <= 0 or not len(wav):
        return wav
    rng = np.random.default_rng(seed)
    peak = float(np.max(np.abs(wav))) + 1e-9
    x = wav / peak
    drive = 1.0 + 3.0 * amount
    sat = np.tanh(x * drive) / np.tanh(drive)
    win = max(1, int(0.02 * sr))
    env = np.sqrt(np.convolve(x**2, np.ones(win) / win, mode="same"))
    # A trace of breath, kept below the voice's own upper partials (more reads as hiss).
    breath = signal.sosfilt(signal.butter(2, [1000, 3500], btype="band", fs=sr, output="sos"), rng.standard_normal(len(x)))
    breath *= env / (np.sqrt(np.mean((breath * env) ** 2)) + 1e-9) * np.sqrt(np.mean(sat**2)) * 0.03 * amount
    edge = signal.sosfilt(signal.butter(2, [2000, 4000], btype="band", fs=sr, output="sos"), sat)
    y = (1 - 0.7 * amount) * x + 0.7 * amount * sat + 0.6 * amount * edge

    def band_noise(lo, hi):
        z = signal.sosfiltfilt(signal.butter(2, [lo, hi], btype="band", fs=sr, output="sos"), rng.standard_normal(len(x)))
        return np.clip(z / (np.sqrt(np.mean(z**2)) + 1e-9), -2.5, 2.5)

    # Roughness: loudness rattling irregularly at 70-120 Hz (about a third
    # deep at the default grit) over a slower 25-60 Hz flutter.
    y = y * (1.0 + 0.8 * amount * 0.5 * band_noise(70, 120)) * (1.0 + 0.3 * amount * band_noise(25, 60)) + breath
    return (y * peak / (np.max(np.abs(y)) + 1e-9)).astype(np.float32)


def _level(wav: np.ndarray, target: float = 0.1) -> np.ndarray:
    """Even out each phrase's loudness (RMS of its voiced part)."""
    frame = 1024
    n = len(wav) // frame
    if n == 0:
        return wav
    e = np.sqrt(np.mean(wav[: n * frame].reshape(n, frame) ** 2, axis=1))
    loud = e[e > 0.25 * e.max()] if e.max() > 0 else e
    rms = float(np.mean(loud)) if loud.size else 0.0
    return wav * (target / rms) if rms > 1e-6 else wav


def _to_rate(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return x
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(src, dst)
    return resample_poly(x, dst // g, src // g, axis=0).astype(np.float32)
