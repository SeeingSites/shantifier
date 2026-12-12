from __future__ import annotations

from pathlib import Path

from .base import VocalBackend, VocalContext


class InstrumentalBackend(VocalBackend):
    """No singer: the fiddle (calls) and crew aahs/accordion (responses) carry the tune."""

    name = "none"
    sings_calls = False

    def render(self, ctx: VocalContext) -> Path | None:
        return None
