"""Pluggable singing-voice stage.

A backend gets a :class:`VocalContext` (the finished shanty plan, the melody
as MIDI with lyric events, word-per-note lyrics as JSON, and the original
vocal stem) and returns a WAV aligned to the shanty's timeline, or None for
an instrumental shanty.

Built-in backends:

* ``none``    - instrumental: the fiddle and the crew "aahs" carry the tune.
* ``retime``  - the original singer, re-timed onto the shanty groove and
                pitch-corrected into the new mode (local, no account needed).
* ``diffsinger`` - a local DiffSinger voicebank sings the lyrics: one voice
                for the shantyman, stacked voices for the crew (free, no
                account; install a voice with ``shantify-voice install chiaki``).
* ``soulx``   - SoulX-Singer, a singing model, takes on synthetic voices
                and sings the shantyman and crew (``shantify-voice install soulx``).
* ``command`` - run any external program (a local singing synthesizer, or a
                script that calls a cloud API) through a command template.

Add your own by subclassing :class:`VocalBackend` and either registering it
in ``BACKENDS`` or passing ``--vocals my_package.module:MyBackend``.
"""

from __future__ import annotations

import importlib

from .base import VocalBackend, VocalContext
from .command import CommandBackend
from .diffsinger import DiffSingerBackend
from .instrumental import InstrumentalBackend
from .kokoro import KokoroCrewBackend, kokoro_installed
from .retime import RetimeBackend
from .soulx import SoulXCrewBackend, soulx_ready

BACKENDS: dict[str, type[VocalBackend]] = {
    "none": InstrumentalBackend,
    "instrumental": InstrumentalBackend,
    "retime": RetimeBackend,
    "command": CommandBackend,
    "diffsinger": DiffSingerBackend,
    "kokoro": KokoroCrewBackend,
    "crew": KokoroCrewBackend,
    "soulx": SoulXCrewBackend,
}


def default_backend_name() -> str:
    """``auto``: SoulX-Singer when it is installed (it needs Kokoro too, for
    its voice prompts), else the Kokoro crew, else instrumental."""
    if not kokoro_installed():
        return "none"
    return "soulx" if soulx_ready() else "kokoro"


def get_backend(name: str, **options) -> VocalBackend:
    if name == "auto":
        name = default_backend_name()
    if name in BACKENDS:
        return BACKENDS[name](**options)
    if ":" in name:
        mod_name, cls_name = name.split(":", 1)
        cls = getattr(importlib.import_module(mod_name), cls_name)
        if not (isinstance(cls, type) and issubclass(cls, VocalBackend)):
            raise TypeError(f"{name} is not a VocalBackend subclass")
        return cls(**options)
    raise ValueError(f"Unknown vocal backend {name!r}. Built in: {', '.join(sorted(BACKENDS))}")


__all__ = ["BACKENDS", "VocalBackend", "VocalContext", "default_backend_name", "get_backend"]
