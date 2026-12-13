"""DiffSinger singing voice: sings the shanty's melody and lyrics locally.

Works with any DiffSinger voicebank in the OpenUtau format (a folder with
``dsconfig.yaml``, ``acoustic.onnx``, a phoneme list and a vocoder). Install
the recommended one with ``shantify-voice install chiaki``; see
``shantifier/voices.py``. No account or API key is involved: everything
runs on your machine with ONNX Runtime.

How a phrase is sung:

1. Each melody note's word is turned into phonemes and split into syllables.
   A word spread over several notes is sung syllable by syllable, and a held
   note (a note with "" as its word) carries the previous vowel.
2. Consonants before a vowel are placed just ahead of the note, so the vowel
   lands on the beat; consonants after it close the syllable.
3. The pitch curve follows the notes with short glides and a little vibrato
   on long notes.
4. The voicebank's variance model (if it has one) predicts loudness and
   breathiness, the acoustic model makes a mel spectrogram, and the vocoder
   turns it into audio.

Shantyman (call) phrases are sung by one voice. Crew (response) phrases are
sung by several copies with slightly different timbre, tuning and timing,
which is what makes them sound like a group.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..util import log, write_audio
from .base import VocalBackend, VocalContext
from .ds_text import (
    ALTERNATIVES,
    ARPA_VOWELS,
    FILLER_SYLLABLE,
    Syllable,
    clean_word,
    cmu_lookup,
    spell_out,
    syllabify,
)


def shantifier_home() -> Path:
    if os.environ.get("SHANTIFIER_HOME"):
        return Path(os.environ["SHANTIFIER_HOME"])
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "shantifier"


def default_voicebank() -> Path | None:
    env = os.environ.get("SHANTIFIER_VOICEBANK")
    if env:
        return Path(env)
    banks = shantifier_home() / "voicebanks"
    if (banks / "chiaki").exists():
        return banks / "chiaki"
    found = sorted(p.parent for p in banks.glob("*/**/dsconfig.yaml")) if banks.exists() else []
    return found[0] if found else None


def _yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _token_map(path: Path) -> dict[str, int]:
    if path.suffix == ".json":
        return {str(k): int(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    return {ph: i for i, ph in enumerate(lines) if ph}


def _session(path: Path):
    import onnxruntime as ort

    if not path.exists():
        raise FileNotFoundError(f"DiffSinger model file missing: {path}")
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)


_DTYPES = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(bool)": np.bool_, "tensor(int32)": np.int32}


def _feed(session, available: dict[str, np.ndarray], what: str) -> dict[str, np.ndarray]:
    feed = {}
    for inp in session.get_inputs():
        if inp.name not in available:
            raise RuntimeError(f"The voicebank's {what} model needs an input Shantifier can't provide: {inp.name!r}")
        feed[inp.name] = np.asarray(available[inp.name]).astype(_DTYPES.get(inp.type, np.float32))
    return feed


class _Model:
    """A DiffSinger sub-model folder (acoustic, variance) with its own config."""

    def __init__(self, root: Path, cfg_path: Path):
        self.dir = cfg_path.parent
        self.cfg = _yaml(cfg_path)
        self.tokens = _token_map(self.dir / self.cfg["phonemes"])
        langs = self.cfg.get("languages")
        self.languages = json.loads((self.dir / langs).read_text()) if langs and (self.dir / langs).exists() else {}
        self.speakers = [
            np.fromfile(self.dir / f"{s}.emb", dtype=np.float32)
            for s in (self.cfg.get("speakers") or [])
            if (self.dir / f"{s}.emb").exists()
        ]
        self.hop = int(self.cfg.get("hop_size", 512))
        self.sr = int(self.cfg.get("sample_rate", 44100))


class Voicebank:
    def __init__(self, path: Path, vocoder: Path | None = None):
        path = Path(path).expanduser()
        cfgs = [path / "dsconfig.yaml"] if (path / "dsconfig.yaml").exists() else sorted(path.glob("*/dsconfig.yaml"))
        if not cfgs:
            raise FileNotFoundError(
                f"No DiffSinger voicebank at {path} (expected a dsconfig.yaml). "
                "Install one with:  shantify-voice install chiaki"
            )
        self.root = cfgs[0].parent
        self.acoustic = _Model(self.root, self.root / "dsconfig.yaml")
        self.acoustic_sess = _session(self.root / self.acoustic.cfg["acoustic"])
        self.acoustic_inputs = {i.name for i in self.acoustic_sess.get_inputs()}
        self.name = (self.root.name if self.root.name else "voicebank")
        char = self.root / "character.yaml"
        if char.exists():
            self.name = str(_yaml(char).get("name") or self.name)

        aug = (self.acoustic.cfg.get("augmentation_args") or {}).get("random_pitch_shifting") or {}
        self.key_shift_range = tuple(aug.get("range", (-5.0, 5.0)))

        var_cfg = self.root / "dsvariance" / "dsconfig.yaml"
        self.variance = _Model(self.root, var_cfg) if var_cfg.exists() else None
        if self.variance:
            vc = self.variance.cfg
            self.var_ling = _session(self.variance.dir / vc["linguistic"])
            self.var_sess = _session(self.variance.dir / vc["variance"])

        self.vocoder_dir = self._find_vocoder(vocoder)
        vcfg = _yaml(self.vocoder_dir / "vocoder.yaml")
        self.vocoder_sess = _session(self.vocoder_dir / vcfg["model"])
        self.vocoder_sr = int(vcfg.get("sample_rate", self.acoustic.sr))
        if int(vcfg.get("hop_size", self.acoustic.hop)) != self.acoustic.hop:
            raise RuntimeError("The vocoder's hop size does not match the voicebank's; pick the vocoder the voicebank names")

        self.dictionary, dict_vowels = self._load_dict()
        self.vowels = dict_vowels or set(ARPA_VOWELS)
        self.vowels |= {v for v in ARPA_VOWELS if self._has(v)}

    # ---------------------------------------------------------------- setup
    def _find_vocoder(self, explicit: Path | None) -> Path:
        if explicit:
            p = Path(explicit).expanduser()
            p = p if p.is_dir() else p.parent
            if (p / "vocoder.yaml").exists():
                return p
            raise FileNotFoundError(f"No vocoder.yaml in {p}")
        name = str(self.acoustic.cfg.get("vocoder", "") or "")
        cands = [self.root / name, self.root / "dsvocoder", shantifier_home() / "vocoders" / name]
        for c in cands:
            if name and (c / "vocoder.yaml").exists():
                return c
        if (self.root / "dsvocoder" / "vocoder.yaml").exists():
            return self.root / "dsvocoder"
        found = sorted(self.root.glob("**/vocoder.yaml"))
        if found:
            return found[0].parent
        installed = sorted((shantifier_home() / "vocoders").glob("*/vocoder.yaml"))
        if len(installed) == 1:
            log(f"Voicebank names vocoder {name!r}; using the installed {installed[0].parent.name}")
            return installed[0].parent
        raise FileNotFoundError(
            f"The voicebank needs the vocoder {name!r}, which isn't installed. "
            "Put its folder (with vocoder.yaml) in ~/.cache/shantifier/vocoders/ or pass --vocoder"
        )

    def _load_dict(self) -> tuple[dict[str, list[str]], set[str]]:
        files = sorted(self.root.glob("**/dsdict-en.yaml")) + sorted(self.root.glob("**/dsdict.yaml"))
        entries: dict[str, list[str]] = {}
        vowels: set[str] = set()
        for f in files:
            try:
                d = _yaml(f)
            except Exception:
                continue
            for sym in d.get("symbols") or []:
                if str(sym.get("type", "")).lower() == "vowel":
                    vowels.add(str(sym["symbol"]))
            for ent in d.get("entries") or []:
                g = clean_word(str(ent.get("grapheme", "")))
                if g and g not in entries and ent.get("phonemes"):
                    entries[g] = [str(p) for p in ent["phonemes"]]
            if entries:
                break
        return entries, vowels

    def _has(self, ph: str) -> bool:
        return ph in self.acoustic.tokens or f"en/{ph}" in self.acoustic.tokens

    def token_name(self, ph: str) -> str:
        if ph in ("SP", "AP") or ph in self.acoustic.tokens:
            return ph
        return f"en/{ph}"

    def _resolve(self, ph: str) -> list[str]:
        if self._has(ph):
            return [ph]
        for alt in ALTERNATIVES.get(ph, []):
            parts = alt.split()
            if all(self._has(p) for p in parts):
                return parts
        return []

    def word_phones(self, word: str) -> list[str]:
        w = clean_word(word)
        if not w:
            return []
        phones = self.dictionary.get(w) or cmu_lookup(w)
        if phones is None:
            parts = [cmu_lookup(p) or spell_out(p) for p in w.split("'") if p]
            phones = [ph for part in parts for ph in part]
        return [r for ph in phones for r in self._resolve(ph)]

    def word_syllables(self, text: str) -> list[Syllable]:
        out: list[Syllable] = []
        for w in text.split():
            out.extend(syllabify(self.word_phones(w), self.vowels))
        return out

    def filler(self) -> Syllable:
        phones = [r for ph in FILLER_SYLLABLE for r in self._resolve(ph)]
        s = syllabify(phones, self.vowels)
        return s[0] if s else Syllable(vowel=sorted(self.vowels & set(self.acoustic.tokens) or {"aa"})[0])


# ---------------------------------------------------------------- planning
@dataclass
class SungNote:
    start: float
    end: float
    pitch: float


@dataclass
class SyllableSpan:
    syl: Syllable
    start: float  # vowel onset (the note's start)
    end: float
    word_start: bool = False  # first syllable of a word


@dataclass
class Segment:
    """One phrase to synthesize: its syllables and its pitch notes."""

    role: str
    notes: list[SungNote] = field(default_factory=list)
    spans: list[SyllableSpan] = field(default_factory=list)
    text: str = ""
    refrain: bool = False  # the crew's short answer


def plan_segments(shanty, bank: Voicebank, transpose: int) -> list[Segment]:
    spb = 60.0 / shanty.bpm
    roles = {p.index: p.role for p in shanty.phrases}
    texts = {p.index: p.text for p in shanty.phrases}
    refrains = {p.index for p in shanty.phrases if getattr(p, "refrain", False)}
    has_lyrics = any(n.word for n in shanty.melody)
    segs: dict[int, Segment] = {}
    melody = sorted(shanty.melody, key=lambda n: n.beat)
    i = 0
    while i < len(melody):
        n = melody[i]
        seg = segs.setdefault(
            n.phrase,
            Segment(role=roles.get(n.phrase, "call"), text=texts.get(n.phrase, ""), refrain=n.phrase in refrains),
        )
        # The run of notes that belong to this word: this note plus the held ("") notes after it.
        run = [n]
        j = i + 1
        while j < len(melody) and melody[j].word == "" and melody[j].phrase == n.phrase:
            run.append(melody[j])
            j += 1
        if n.word:
            sylls = bank.word_syllables(n.word) or [bank.filler()]
        elif n.word == "" and has_lyrics and seg.spans:
            # A held note at the start of a run continues the previous vowel.
            prev = seg.spans[-1]
            prev.end = (run[-1].beat + run[-1].length) * spb
            for r in run:
                seg.notes.append(SungNote(r.beat * spb, (r.beat + r.length) * spb, r.pitch + transpose))
            i = j
            continue
        else:
            sylls = [bank.filler()]
            run = [n]
            j = i + 1
        times = [(r.beat * spb, (r.beat + r.length) * spb) for r in run]
        for r in run:
            seg.notes.append(SungNote(r.beat * spb, (r.beat + r.length) * spb, r.pitch + transpose))
        if len(sylls) <= len(run):
            for k, s in enumerate(sylls):
                end = times[-1][1] if k == len(sylls) - 1 else times[k][1]
                seg.spans.append(SyllableSpan(s, times[k][0], end, word_start=k == 0))
        else:
            for k in range(len(run) - 1):
                seg.spans.append(SyllableSpan(sylls[k], *times[k], word_start=k == 0))
            rest = sylls[len(run) - 1 :]
            a, b = times[-1]
            step = (b - a) / len(rest)
            for k, s in enumerate(rest):
                seg.spans.append(SyllableSpan(s, a + k * step, a + (k + 1) * step, word_start=k == 0 and len(run) == 1))
        i = j
    return [segs[k] for k in sorted(segs) if segs[k].spans]


def choose_transpose(shanty, center: float) -> int:
    pitches = [n.pitch for n in shanty.melody]
    if not pitches:
        return 0
    med = float(np.median(pitches))
    return int(12 * math.floor((center - med) / 12 + 0.5))  # a tie goes up: a low voice loses its words


def phone_timeline(seg: Segment, consonant: float = 0.065) -> tuple[list[tuple[str, float, float]], float, float]:
    """Lay phonemes out in time. Returns (phones, segment start, segment end)."""
    spans = seg.spans
    onset_start = []
    for k, sp in enumerate(spans):
        n_on = len(sp.syl.onset)
        if k == 0:
            avail = 0.3
        else:
            prev = spans[k - 1]
            gap = sp.start - prev.end
            prev_len = max(0.0, min(prev.end, sp.start) - prev.start)
            avail = (gap + 0.3 * prev_len) if gap > 0 else 0.4 * prev_len
        onset_start.append(sp.start - min(n_on * consonant, 0.9 * avail))
    t0 = onset_start[0] - 0.15
    phones: list[tuple[str, float, float]] = []
    cursor = t0
    for k, sp in enumerate(spans):
        os_ = onset_start[k]
        if os_ > cursor + 1e-4:
            gap = os_ - cursor
            if k > 0 and gap > 0.35:
                phones.append(("SP", cursor, os_ - 0.25))
                phones.append(("AP", os_ - 0.25, os_))
            else:
                phones.append(("SP", cursor, os_))
        on = sp.syl.onset
        if on:
            step = (sp.start - os_) / len(on)
            for m, c in enumerate(on):
                phones.append((c, os_ + m * step, os_ + (m + 1) * step))
        region_end = min(sp.end, onset_start[k + 1]) if k + 1 < len(spans) else sp.end
        region_end = max(region_end, sp.start + 0.03)
        coda_len = min(len(sp.syl.coda) * consonant, 0.4 * (region_end - sp.start))
        v_end = region_end - coda_len
        phones.append((sp.syl.vowel, sp.start, v_end))
        if sp.syl.coda:
            step = coda_len / len(sp.syl.coda)
            for m, c in enumerate(sp.syl.coda):
                phones.append((c, v_end + m * step, v_end + (m + 1) * step))
        cursor = region_end
    t1 = cursor + 0.25
    phones.append(("SP", cursor, t1))
    return phones, t0, t1


def pitch_curve(seg: Segment, t0: float, n_frames: int, frame_s: float, detune_cents: float = 0.0,
                vibrato: float = 0.25, rng: np.random.Generator | None = None) -> np.ndarray:
    """MIDI pitch per frame with glides between notes and vibrato on long notes."""
    times = t0 + (np.arange(n_frames) + 0.5) * frame_s
    notes = sorted(seg.notes, key=lambda n: n.start)
    midi = np.full(n_frames, notes[0].pitch, dtype=np.float64)
    for n in notes:
        midi[times >= n.start] = n.pitch
    # Glides: smooth the steps over about 60 ms.
    win = max(1, int(round(0.06 / frame_s)))
    if win > 1:
        kernel = np.hanning(win + 2)[1:-1]
        kernel /= kernel.sum()
        padded = np.pad(midi, (win, win), mode="edge")
        midi = np.convolve(padded, kernel, mode="same")[win:-win]
    rate = 5.3 + (rng.uniform(-0.6, 0.6) if rng is not None else 0.0)
    for n in notes:
        if n.end - n.start < 0.45:
            continue
        # Each singer starts the vibrato at their own moment and phase.
        delay = 0.22 + (rng.uniform(-0.06, 0.1) if rng is not None else 0.0)
        phase = rng.uniform(0, 2 * np.pi) if rng is not None else 0.0
        m = (times >= n.start + delay) & (times < n.end)
        tt = times[m] - (n.start + delay)
        ramp = np.clip(tt / 0.3, 0, 1)
        midi[m] += vibrato * ramp * np.sin(2 * np.pi * rate * tt + phase)
    return midi + detune_cents / 100.0


def word_groups(phones: list[str], vowels: set[str]) -> list[int]:
    """DiffSinger 'words': each starts at a vowel (or SP/AP) and holds the consonants after it."""
    groups: list[int] = []
    for k, ph in enumerate(phones):
        if k == 0 or ph in vowels or ph in ("SP", "AP"):
            groups.append(1)
        else:
            groups[-1] += 1
    return groups


@dataclass
class Voice:
    """One rendition: timbre (gender), tuning, timing and speaker."""

    gender: float = 0.0
    detune_cents: float = 0.0
    delay: float = 0.0
    speaker: int = 0
    gain: float = 1.0


class DiffSingerSinger:
    def __init__(self, bank: Voicebank, steps: int = 20, seed: int = 7):
        self.bank = bank
        self.steps = steps
        self.rng = np.random.default_rng(seed)
        self.frame_s = bank.acoustic.hop / bank.acoustic.sr

    def _frames(self, phones, t0, t1):
        n_frames = max(4, int(round((t1 - t0) / self.frame_s)))
        bounds = [int(round((ph[2] - t0) / self.frame_s)) for ph in phones]
        bounds[-1] = n_frames
        durs, prev = [], 0
        for k, b in enumerate(bounds):
            left = len(bounds) - k - 1
            b = max(b, prev + 1)
            b = min(b, n_frames - left)
            durs.append(b - prev)
            prev = b
        return np.array(durs, dtype=np.int64), n_frames

    def _speaker(self, model: _Model, idx: int, n_frames: int) -> np.ndarray | None:
        if not model.speakers:
            return None
        emb = model.speakers[idx % len(model.speakers)]
        return np.tile(emb[None, None, :], (1, n_frames, 1)).astype(np.float32)

    def _tokens(self, model: _Model, names: list[str]) -> np.ndarray:
        ids = []
        for ph in names:
            key = ph if ph in model.tokens else (f"en/{ph}" if f"en/{ph}" in model.tokens else None)
            if key is None:
                key = "SP" if "SP" in model.tokens else next(iter(model.tokens))
            ids.append(model.tokens[key])
        return np.array([ids], dtype=np.int64)

    def _langs(self, model: _Model, n: int) -> np.ndarray:
        lid = int(model.languages.get("en", 0)) if model.languages else 0
        return np.full((1, n), lid, dtype=np.int64)

    def _variance(self, names, durs, midi, voice: Voice, needed: list[str]) -> dict[str, np.ndarray]:
        bank = self.bank
        n_frames = int(durs.sum())
        if not needed:
            return {}
        if bank.variance is None:
            log(f"Voicebank has no variance model; using neutral {', '.join(needed)}")
            return {k: np.zeros((1, n_frames), np.float32) for k in needed}
        vm = bank.variance
        groups = np.array([word_groups(names, bank.vowels)], dtype=np.int64)
        gdur, pos = [], 0
        for g in groups[0]:
            gdur.append(int(durs[pos : pos + g].sum()))
            pos += g
        avail = {
            "tokens": self._tokens(vm, names),
            "languages": self._langs(vm, len(names)),
            "ph_dur": durs[None, :],
            "word_div": groups,
            "word_dur": np.array([gdur], dtype=np.int64),
        }
        ling_out = bank.var_ling.run(None, _feed(bank.var_ling, avail, "linguistic"))
        for o, val in zip(bank.var_ling.get_outputs(), ling_out):
            avail[o.name] = val
        params = ["energy", "breathiness", "voicing", "tension"]
        var_inputs = {i.name for i in bank.var_sess.get_inputs()}
        predicted = [p for p in params if p in var_inputs]
        avail["pitch"] = midi[None, :].astype(np.float32)
        for p in predicted:
            avail[p] = np.zeros((1, n_frames), np.float32)
        avail["retake"] = np.ones((1, n_frames, max(1, len(predicted))), dtype=bool)
        avail["steps"] = np.array(self.steps, dtype=np.int64)
        avail["speedup"] = np.array(max(1, 1000 // max(1, self.steps)), dtype=np.int64)
        spk = self._speaker(vm, voice.speaker, n_frames)
        if spk is not None:
            avail["spk_embed"] = spk
        outs = bank.var_sess.run(None, _feed(bank.var_sess, avail, "variance"))
        result = {}
        for o, val in zip(bank.var_sess.get_outputs(), outs):
            name = o.name[:-5] if o.name.endswith("_pred") else o.name
            result[name] = np.asarray(val, dtype=np.float32).reshape(1, n_frames)
        return {k: result.get(k, np.zeros((1, n_frames), np.float32)) for k in needed}

    def sing(self, seg: Segment, voice: Voice) -> tuple[np.ndarray, float]:
        """Synthesize one segment. Returns (audio at the vocoder's rate, start time in seconds)."""
        bank = self.bank
        phones, t0, t1 = phone_timeline(seg)
        names = [p[0] for p in phones]
        durs, n_frames = self._frames(phones, t0, t1)
        midi = pitch_curve(seg, t0, n_frames, self.frame_s, voice.detune_cents, rng=self.rng)
        f0 = (440.0 * 2.0 ** ((midi - 69.0) / 12.0)).astype(np.float32)
        ac = bank.acoustic
        needed = [p for p in ("energy", "breathiness", "voicing", "tension") if p in bank.acoustic_inputs]
        avail = {
            "tokens": self._tokens(ac, names),
            "languages": self._langs(ac, len(names)),
            "durations": durs[None, :],
            "f0": f0[None, :],
            "gender": np.full((1, n_frames), np.clip(voice.gender, -1, 1), np.float32),
            "velocity": np.ones((1, n_frames), np.float32),
            "depth": np.array(float(ac.cfg.get("max_depth", 1.0)), np.float32),
            "steps": np.array(self.steps, dtype=np.int64),
            "speedup": np.array(max(1, 1000 // max(1, self.steps)), dtype=np.int64),
        }
        avail.update(self._variance(names, durs, midi, voice, needed))
        spk = self._speaker(ac, voice.speaker, n_frames)
        if spk is not None:
            avail["spk_embed"] = spk
        mel = bank.acoustic_sess.run(None, _feed(bank.acoustic_sess, avail, "acoustic"))[0]
        voc_in = {"mel": mel.astype(np.float32), "f0": f0[None, :]}
        wav = bank.vocoder_sess.run(None, _feed(bank.vocoder_sess, voc_in, "vocoder"))[0]
        return np.asarray(wav, dtype=np.float32).reshape(-1), t0 + voice.delay


def crew_voices(n: int, depth: float, rng: np.random.Generator, n_speakers: int) -> list[Voice]:
    voices = []
    for k in range(n):
        spread = (k - (n - 1) / 2) / max(1, n - 1)  # -0.5 .. 0.5
        voices.append(
            Voice(
                gender=float(np.clip(-depth + 0.35 * spread + rng.uniform(-0.05, 0.05), -1, 1)),
                detune_cents=float(18 * spread + rng.uniform(-4, 4)),
                delay=float(abs(spread) * 0.035 + rng.uniform(0, 0.012)),
                speaker=k % max(1, n_speakers),
                gain=1.0 if k == 0 else 0.85,
            )
        )
    return voices


class DiffSingerBackend(VocalBackend):
    """Sing the shanty with a local DiffSinger voicebank.

    Options (CLI flags): ``voicebank`` (folder; default: the installed one),
    ``vocoder`` (folder, if the voicebank doesn't name an installed one),
    ``voice_depth`` (0..1, how deep the timbre is pushed; default 0.8),
    ``crew_size`` (copies singing the crew lines; default 4),
    ``voice_center`` (MIDI note the tune is moved near by octaves; default 55, G3),
    ``steps`` (diffusion steps; more is slower and smoother; default 20).
    """

    name = "diffsinger"

    def render(self, ctx: VocalContext) -> Path | None:
        opts = {**ctx.options, **self.options}
        bank_path = opts.get("voicebank") or default_voicebank()
        if not bank_path:
            raise FileNotFoundError(
                "No DiffSinger voicebank installed. Install one with:  shantify-voice install chiaki"
            )
        bank = Voicebank(Path(bank_path), opts.get("vocoder"))
        depth = float(opts.get("voice_depth") if opts.get("voice_depth") is not None else 0.8)
        crew_n = int(opts.get("crew_size") or 4)
        center = float(opts.get("voice_center") or 55)
        steps = int(opts.get("steps") or 20)
        seed = int(opts.get("seed") or 7)
        singer = DiffSingerSinger(bank, steps=steps, seed=seed)
        transpose = choose_transpose(ctx.shanty, center)
        segs = plan_segments(ctx.shanty, bank, transpose)
        log(f"Singing {len(segs)} phrases with the {bank.name} DiffSinger voicebank (octave shift {transpose:+d})")

        sr = bank.vocoder_sr
        total = int((ctx.total_seconds + 1.0) * sr)
        out = np.zeros(total, dtype=np.float32)
        lead = Voice(gender=-depth)
        n_spk = len(bank.acoustic.speakers)
        for k, seg in enumerate(segs):
            voices = [lead] if seg.role != "response" else crew_voices(crew_n, depth, singer.rng, n_spk)
            norm = 1.0 if len(voices) == 1 else 1.1 / np.sqrt(sum(v.gain**2 for v in voices))
            for v in voices:
                wav, start = singer.sing(seg, v)
                a = int(round(max(0.0, start) * sr))
                if start < 0:
                    wav = wav[int(round(-start * sr)) :]
                b = min(total, a + len(wav))
                if b > a:
                    out[a:b] += wav[: b - a] * v.gain * norm
            log(f"  phrase {k + 1}/{len(segs)} ({seg.role}, {len(voices)} voice{'s' if len(voices) > 1 else ''})")
        if sr != ctx.sample_rate:
            from math import gcd

            from scipy.signal import resample_poly

            g = gcd(sr, ctx.sample_rate)
            out = resample_poly(out, ctx.sample_rate // g, sr // g).astype(np.float32)
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.98:
            out *= 0.98 / peak
        path = ctx.work_dir / "vocals_shanty.wav"
        write_audio(path, out, ctx.sample_rate)
        (ctx.work_dir / "vocals_credit.txt").write_text(f"Vocal: {bank.name} (DiffSinger)\n")
        return path
