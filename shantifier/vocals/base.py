from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from ..types import Shanty


@dataclass
class VocalContext:
    shanty: Shanty
    work_dir: Path
    melody_midi: Path  # the tune on the shanty timeline, with MIDI lyric events
    notes_json: Path  # [{"start", "end", "pitch", "word", "role"}...] in output seconds
    lyrics_txt: Path | None  # the call-and-response lyric sheet
    original_vocals: Path | None  # vocal stem from the source recording
    sample_rate: int = 44100
    total_seconds: float = 0.0
    options: dict = field(default_factory=dict)


class VocalBackend(ABC):
    """Produce a vocal track for the shanty.

    ``sings_calls`` tells the arranger whether to pull the fiddle back on
    shantyman phrases (because a voice now carries them).
    """

    name: str = "base"
    sings_calls: bool = True
    hall: float = 1.0  # how much of the voices' hall this backend wants (a spoken chant, with its pauses, wants less)

    def __init__(self, **options):
        self.options = options

    @abstractmethod
    def render(self, ctx: VocalContext) -> Path | None:
        """Write a WAV aligned to the shanty timeline and return its path (None = no vocals)."""
