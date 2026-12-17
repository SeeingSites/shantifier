"""Plain data types passed between pipeline stages.

Times are in seconds of the *original* recording unless a field says it is in
beats. "Beats" are positions on the song's beat grid: beat 0.0 is the first
detected beat, 1.0 the next, and fractional values sit between them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Note:
    start: float  # seconds (original) or beats (after transform), see context
    end: float
    pitch: int  # MIDI note number
    velocity: int = 90

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Word:
    text: str
    start: float  # seconds, original timeline
    end: float


@dataclass
class LyricLine:
    text: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)
    # True when word times were guessed (plain text or line-timed .lrc).
    estimated: bool = False


@dataclass
class Analysis:
    """What we learned about the original recording."""

    sample_rate: int
    duration: float
    tempo: float  # beats per minute of the detected beat grid
    beat_times: list[float]  # seconds, original timeline
    downbeat_phase: int  # index of the first downbeat in beat_times (0..beats_per_bar-1)
    tonic: int  # pitch class 0-11 (0 = C)
    is_major: bool
    key_confidence: float
    tuning: float  # fraction of a semitone the singer sits off A440
    notes: list[Note]  # vocal melody, seconds
    # 12-bin chroma of the accompaniment for every beat (len == len(beat_times)).
    beat_chroma: list[list[float]] = field(default_factory=list)
    beats_per_bar: int = 4  # of the original song: 4, or 3 for waltz time

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Analysis":
        data = dict(data)
        data["notes"] = [Note(**n) for n in data["notes"]]
        return cls(**data)


@dataclass
class ScoreNote:
    """A note of the shanty arrangement, on the *output* beat grid."""

    beat: float  # onset, output beats
    length: float  # output beats
    pitch: int
    velocity: int
    phrase: int  # index of the phrase this note belongs to
    src_start: float = 0.0  # original time of the note (seconds)
    src_end: float = 0.0
    src_pitch: int = 0  # pitch as originally sung, before the mode change
    word: str | None = None  # lyric syllable sung on this note, "" = melisma


@dataclass
class Phrase:
    index: int
    start_beat: float  # output beats
    end_beat: float
    role: str  # "call" (shantyman) or "response" (crew)
    text: str = ""
    line: int | None = None  # index into the lyric lines, when known
    refrain: bool = False  # the crew's short answer between the shantyman's calls


@dataclass
class Shanty:
    """The finished arrangement plan, independent of how it is rendered."""

    style: str  # meter: "6/8", "4/4", or "3/4"
    mode: str  # "dorian", "aeolian", "keep"
    tonic: int
    bpm: float  # output tempo, beats (dotted quarters in 6/8) per minute
    beats_per_bar: int  # 2 output beats per 6/8 bar, 4 per 4/4, 3 per 3/4
    subdivision: int  # eighths per beat: 3 for 6/8, 2 for 4/4
    lead_in_beats: float  # beats of intro before the first melody beat
    melody: list[ScoreNote]
    phrases: list[Phrase]
    chords: list[tuple[float, list[int]]]  # (bar start beat, chord pitches)
    total_beats: float
    # Map of original seconds -> output seconds, for re-timing audio.
    time_map: list[tuple[float, float]] = field(default_factory=list)
    is_major: bool = True  # the song's key (after settling major vs relative minor)
    band: str = ""  # which shanty band plays it (see band.py); "" = chosen from the style
    # the words already sit on a steady shanty cadence (chant.py): the voices keep it as it is
    cadenced: bool = False

    def beat_to_seconds(self, beat: float) -> float:
        return beat * 60.0 / self.bpm
