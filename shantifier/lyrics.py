"""Stage 4: lyrics - transcribe the vocal stem (faster-whisper) or read a file.

The words are aligned to melody notes and regrouped for call-and-response.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .types import LyricLine, Word
from .util import log


def transcribe(vocals_wav: Path, model_size: str = "small", language: str | None = None) -> list[LyricLine]:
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
    segments, _info = model.transcribe(
        str(vocals_wav),
        language=language,
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    lines: list[LyricLine] = []
    for seg in segments:
        words = [
            Word(text=w.word.strip(), start=float(w.start), end=float(w.end))
            for w in (seg.words or [])
            if w.word.strip()
        ]
        text = seg.text.strip()
        if not text:
            continue
        lines.append(LyricLine(text=text, start=float(seg.start), end=float(seg.end), words=words))
    return split_long_lines(lines)


def split_long_lines(lines: list[LyricLine], max_words: int = 9) -> list[LyricLine]:
    """Whisper segments can span several sung lines; break them at pauses."""
    out: list[LyricLine] = []
    for line in lines:
        if len(line.words) <= max_words:
            out.append(line)
            continue
        chunk: list[Word] = []
        for i, w in enumerate(line.words):
            chunk.append(w)
            nxt = line.words[i + 1] if i + 1 < len(line.words) else None
            gap = (nxt.start - w.end) if nxt else 1.0
            if nxt is None or (len(chunk) >= 4 and gap > 0.35) or len(chunk) >= max_words:
                out.append(
                    LyricLine(
                        text=" ".join(x.text for x in chunk),
                        start=chunk[0].start,
                        end=chunk[-1].end,
                        words=chunk,
                    )
                )
                chunk = []
    return out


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
            if body:
                lines.append(_line_with_even_words(body, t, end))
    elif plain:
        step = duration / len(plain)
        for i, body in enumerate(plain):
            lines.append(_line_with_even_words(body, i * step, (i + 1) * step))
    return lines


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


# Crew answers in the spirit of work songs. These are generic calls ("haul
# away", "heave ho"), not lines from any particular shanty.
CREW_TAGS = ["Way, hey, haul away!", "Heave ho, and away!", "Haul, boys, haul!", "Ho, and away we go!"]


def shanty_lyric_sheet(lines: list[LyricLine], roles: list[str], title: str = "") -> str:
    """Rework the lyrics as call (SHANTYMAN) and response (CREW).

    Lines the song repeats - its chorus/hook - go to the crew. Verse lines go
    to the shantyman, and each verse pair gets a short crew answer so the
    song keeps its call-and-response swing.
    """
    out = []
    if title:
        out.append(title.upper())
        out.append("")
    tag_i = 0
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
                out.append(f"CREW:      {CREW_TAGS[tag_i % len(CREW_TAGS)]}")
                tag_i += 1
                calls_since_answer = 0
    return "\n".join(out) + "\n"


def line_roles(lines: list[LyricLine]) -> list[str]:
    """'response' for the lines the song repeats most (the hook), else 'call'."""
    counts = [sum(similar(ln.text, other.text) >= 0.75 for other in lines) for ln in lines]
    top = max(counts, default=1)
    if top >= 2:
        roles = ["response" if c == top else "call" for c in counts]
    else:
        roles = ["call"] * len(lines)
    frac = roles.count("response") / max(1, len(roles))
    if frac == 0 or frac > 0.75:
        # Nothing stands out as a hook: alternate, starting with the shantyman.
        roles = ["call" if i % 2 == 0 else "response" for i in range(len(lines))]
    return roles
