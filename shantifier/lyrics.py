"""Stage 4: lyrics - transcribe the vocal stem (faster-whisper) or read a file.

The words are aligned to melody notes and regrouped for call-and-response.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .types import LyricLine, Word
from .util import log, read_audio


def transcribe(vocals_wav: Path, model_size: str = "large-v3-turbo", language: str | None = None) -> list[LyricLine]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover - depends on install
        raise RuntimeError(
            "faster-whisper is not installed. Install with: pip install 'shantifier[ml]', "
            "or pass --lyrics-file / --no-lyrics."
        ) from exc
    log(f"Transcribing lyrics with Whisper '{model_size}'")
    device = "cpu"
    compute = "int8"
    try:
        import torch

        if torch.cuda.is_available():
            device, compute = "cuda", "float16"
    except ImportError:
        pass
    model = WhisperModel(model_size, device=device, compute_type=compute)
    # Read the audio ourselves (16 kHz mono): faster-whisper's own reader
    # breaks on newer PyAV releases, which used to lose every word.
    audio = read_audio(Path(vocals_wav), sr=16000, mono=True)[0][:, 0]
    segments, _info = model.transcribe(
        audio,
        language=language,
        word_timestamps=True,
        # no speech filter: it is trained on talking and cuts out sung words
        vad_filter=False,
        condition_on_previous_text=False,
        # one careful pass, no random retries: with them the same song came
        # out different on every run, and a rap lost half its words on some
        temperature=0.0,
    )
    lines: list[LyricLine] = []
    for seg in segments:
        # without the filter, skip what Whisper itself thinks is not speech
        if getattr(seg, "no_speech_prob", 0.0) > 0.6 and getattr(seg, "avg_logprob", 0.0) < -0.8:
            continue
        words = join_contractions(
            [
                Word(text=w.word.strip(), start=float(w.start), end=float(w.end))
                for w in (seg.words or [])
                if w.word.strip()
            ]
        )
        text = _CONTRACTION_GAP.sub(r"\1'", seg.text.strip())
        if not text:
            continue
        lines.append(LyricLine(text=text, start=float(seg.start), end=float(seg.end), words=words))
    return split_long_lines(lines)


# Whisper sometimes splits a contraction in two ("Y 'all're", "we 're"),
# and the voice then says "why all".
_ENDINGS = ("'all", "'ll", "'re", "'s", "'d", "'ve", "'m", "'t")
_CONTRACTION_GAP = re.compile(r"(\w) '(?=(?:all|ll|re|s|d|ve|m|t)\b)")


def join_contractions(words: list[Word]) -> list[Word]:
    out: list[Word] = []
    for w in words:
        low = w.text.lower()
        if out and low.startswith("'") and low.rstrip(".,!?;:").startswith(_ENDINGS) and out[-1].text[-1:].isalpha():
            out[-1] = Word(text=out[-1].text + w.text, start=out[-1].start, end=w.end)
        else:
            out.append(w)
    return out


def split_long_lines(lines: list[LyricLine], max_words: int = 9) -> list[LyricLine]:
    """Whisper segments can span several sung lines; break them where the
    singer breathes: at the longest pause, counting a comma or full stop as
    a pause too, never leaving fewer than three words on a side (so "one,
    two, three, see you looking at me with those eyes" splits after "three",
    not before "those eyes")."""
    out: list[LyricLine] = []

    def cut(words: list[Word]) -> None:
        if len(words) <= max_words:
            out.append(LyricLine(text=" ".join(x.text for x in words), start=words[0].start, end=words[-1].end, words=words))
            return
        best, at = -1.0, len(words) // 2
        for k in range(3, len(words) - 2):
            gap = words[k].start - words[k - 1].end
            score = gap + (0.4 if re.search(r"[,.;:!?]$", words[k - 1].text) else 0.0)
            score -= 0.02 * abs(k - len(words) / 2)  # all else equal, near the middle
            if score > best:
                best, at = score, k
        cut(words[:at])
        cut(words[at:])

    for line in lines:
        if len(line.words) <= max_words:
            out.append(line)
        else:
            cut(line.words)
    return out


_WORD_STAMP = re.compile(r"<(\d+):(\d+(?:\.\d+)?)>")
_LRC = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")


def read_lyrics_file(path: Path, duration: float) -> list[LyricLine]:
    """Read .lrc (timed), .json (our own format) or plain text lyrics.

    Plain text has no timing, so lines are spread evenly over the clip; the
    arrangement still uses them for the lyric sheet and phrase roles.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        return [
            LyricLine(
                text=d["text"],
                start=d["start"],
                end=d["end"],
                words=[Word(**w) for w in d.get("words", [])],
                estimated=d.get("estimated", False),
            )
            for d in data
        ]
    timed: list[tuple[float, str]] = []
    plain: list[str] = []
    for raw in text.splitlines():
        stamps = _LRC.findall(raw)
        body = _LRC.sub("", raw).strip()
        if stamps:
            for m, s in stamps:
                timed.append((int(m) * 60 + float(s), body))
        elif body and not re.match(r"^\[[a-z]+:", body, re.IGNORECASE):
            plain.append(body)
    lines: list[LyricLine] = []
    if timed:
        timed.sort()
        for i, (t, body) in enumerate(timed):
            end = timed[i + 1][0] if i + 1 < len(timed) else min(duration, t + 4.0)
            if _WORD_STAMP.search(body):
                line = _line_with_word_stamps(body, t, end)
                if line.words:
                    lines.append(line)
            elif body:
                lines.append(_line_with_even_words(body, t, end))
    elif plain:
        step = duration / len(plain)
        for i, body in enumerate(plain):
            lines.append(_line_with_even_words(body, i * step, (i + 1) * step))
    return lines


def _line_with_word_stamps(body: str, start: float, end: float) -> LyricLine:
    """Enhanced ("karaoke") LRC: ``<mm:ss.xx>word <mm:ss.xx>word ... <mm:ss.xx>``."""
    parts = _WORD_STAMP.split(body)
    # parts: [before, m, s, text, m, s, text, ...]
    stamps, texts = [], []
    for k in range(1, len(parts) - 1, 3):
        stamps.append(int(parts[k]) * 60 + float(parts[k + 1]))
        texts.append(parts[k + 2].strip())
    words = []
    for k, (t, w) in enumerate(zip(stamps, texts)):
        if not w:
            continue
        nxt = stamps[k + 1] if k + 1 < len(stamps) else max(t + 0.3, min(end, t + 1.0))
        for j, tok in enumerate(w.split()):  # several words under one stamp share its time
            n = len(w.split())
            words.append(Word(tok, t + (nxt - t) * j / n, t + (nxt - t) * (j + 1) / n))
    text = " ".join(w.text for w in words)
    line_end = words[-1].end if words else end
    return LyricLine(text=text, start=words[0].start if words else start, end=line_end, words=words)


def _line_with_even_words(text: str, start: float, end: float) -> LyricLine:
    toks = text.split()
    words = []
    if toks:
        step = (end - start) / len(toks)
        words = [Word(t, start + i * step, start + (i + 1) * step) for i, t in enumerate(toks)]
    return LyricLine(text=text, start=start, end=end, words=words, estimated=True)


def lines_to_json(lines: list[LyricLine]) -> list[dict]:
    return [
        {
            "text": ln.text,
            "start": ln.start,
            "end": ln.end,
            "words": [{"text": w.text, "start": w.start, "end": w.end} for w in ln.words],
            "estimated": ln.estimated,
        }
        for ln in lines
    ]


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


def similar(a: str, b: str) -> float:
    """Word-level similarity 0..1 (order-aware, cheap)."""
    from difflib import SequenceMatcher

    return SequenceMatcher(None, normalise(a).split(), normalise(b).split()).ratio()


_FILLER = set("oh ooh ohh ah yeah yea hey la na da woah whoa uh huh mm mmm hmm ay yo".split())
_COUNTS = set("one two three four five six seven eight nine ten".split())


def _real_line(text: str) -> bool:
    """A line with words to sing, not a count-in ("one two three") or filler ("oh yeah")."""
    ws = [w for w in normalise(text).split() if w not in _FILLER]
    return len([w for w in ws if w not in _COUNTS]) >= 2


def repeat_counts(texts: list[str], near: float = 0.9) -> list[int]:
    """How many times each line is sung (near-exact repeats only; 0 for filler and counts)."""
    return [sum(similar(t, o) >= near for o in texts) if _real_line(t) else 0 for t in texts]


def hook_index(texts: list[str]) -> int:
    """Index of the line the crew answers with: the song's hook, or -1 when
    the song repeats no line (then the crew echoes the shantyman instead).

    The hook is the repeated line (sung at least twice, near word for word;
    count-ins and filler don't count) that carries the most singing: times
    sung, by its length up to seven syllables, so a five-line chorus beats a
    three-word tag. Of a repeated block, its last line, where a chorus
    usually lands."""
    from .transform import count_syllables  # transform imports this module

    counts = repeat_counts(texts)
    best, best_score = -1, 0.0
    for i, (t, c) in enumerate(zip(texts, counts)):
        if c < 2:
            continue
        syl = sum(max(1, count_syllables(w)) for w in t.split())
        sc = c * min(syl, 7) + (0.5 if i + 1 >= len(texts) or counts[i + 1] < 2 else 0.0)
        if sc > best_score:
            best, best_score = i, sc
    return best


def answer_words(text: str, min_syl: int = 4, max_syl: int = 7) -> str:
    """The end of a lyric line, short enough for the crew to answer with:
    whole words from the end, four to seven syllables (fewer if the line is
    shorter)."""
    from .transform import count_syllables  # transform imports this module

    words = text.split()
    out: list[str] = []
    syl = 0
    for w in reversed(words):
        c = max(1, count_syllables(w))
        if out and (syl >= min_syl or syl + c > max_syl):
            break
        out.insert(0, w)
        syl += c
    return " ".join(out).strip(" ,;:-")


def shanty_lyric_sheet(lines: list[LyricLine], roles: list[str], title: str = "") -> str:
    """Rework the lyrics as call (SHANTYMAN) and response (CREW).

    Lines the song repeats - its chorus/hook - go to the crew. Verse lines go
    to the shantyman, and each verse pair gets a short crew answer, the end
    of the song's own hook, so the song keeps its call-and-response swing.
    """
    out = []
    if title:
        out.append(title.upper())
        out.append("")
    hook = hook_index([ln.text for ln in lines])
    answer = answer_words(lines[hook].text) if hook >= 0 else ""  # else: echo each call
    calls_since_answer = 0
    for i, (line, role) in enumerate(zip(lines, roles)):
        next_role = roles[i + 1] if i + 1 < len(roles) else None
        if role == "response":
            out.append(f"CREW:      {line.text}")
            calls_since_answer = 0
        else:
            out.append(f"SHANTYMAN: {line.text}")
            calls_since_answer += 1
            if calls_since_answer == 2 and next_role != "response":
                out.append(f"CREW:      {answer or answer_words(line.text)}")
                calls_since_answer = 0
    return "\n".join(out) + "\n"


def sung_lyric_sheet(phrases, title: str = "") -> str:
    """The lyrics as they are sung in shanty form: each line with who sings it."""
    out = [title.upper(), ""] if title else []
    for p in sorted(phrases, key=lambda p: p.start_beat):
        if p.text:
            who = "CREW:     " if p.role == "response" else "SHANTYMAN:"
            out.append(f"{who} {p.text}")
    return "\n".join(out) + "\n"


def line_roles(lines: list[LyricLine], answer_verses: bool = True) -> list[str]:
    """'response' for the lines the song repeats most (the hook), else 'call'.

    With ``answer_verses`` (the plain plan) a short hook also hands every
    second verse line to the crew; in shanty form the crew answers verse
    lines with its own refrain instead (see form.py), so verses stay with
    the shantyman.
    """
    counts = repeat_counts([ln.text for ln in lines])
    top = max(counts, default=1)
    if top >= 2:
        # The whole chorus goes to the crew: every line the song repeats, or
        # just the most repeated when the song repeats most of its lines.
        roles = ["response" if c >= 2 else "call" for c in counts]
        if roles.count("response") > 0.6 * len(roles):
            roles = ["response" if c == top else "call" for c in counts]
    else:
        roles = ["call"] * len(lines)
    frac = roles.count("response") / max(1, len(roles))
    if frac > 0.75 or (frac == 0 and answer_verses):
        # Nothing stands out as a hook: alternate, starting with the shantyman.
        roles = ["call" if i % 2 == 0 else "response" for i in range(len(lines))]
    elif frac < 0.3 and answer_verses:
        # A short hook leaves the crew silent for most of the song. In the
        # verses, the shantyman sings a line and the crew answers the next.
        run = 0
        for i, r in enumerate(roles):
            run = run + 1 if r == "call" else 0
            if r == "call" and run % 2 == 0:
                roles[i] = "response"
    return roles
