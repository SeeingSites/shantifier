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
* ``speak``   - natural speaking voices (Kokoro) chant the words in rhythm
                on the shanty's beat.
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
from .soulx import SoulXCrewBackend, soulx_ready  # noqa: F401 (part of the package API)
from .speakchant import SpokenChantBackend

BACKENDS: dict[str, type[VocalBackend]] = {
    "none": InstrumentalBackend,
    "instrumental": InstrumentalBackend,
    "retime": RetimeBackend,
    "command": CommandBackend,
    "diffsinger": DiffSingerBackend,
    "kokoro": KokoroCrewBackend,
    "crew": KokoroCrewBackend,
    "soulx": SoulXCrewBackend,
    "speak": SpokenChantBackend,
}


def default_backend_name() -> str:
    """``auto``: the crew chanting in Kokoro's natural speaking voices when
    Kokoro is installed (it sounds more like people than any of the singing
    models, SoulX-Singer included, held on a chant), else instrumental."""
    if not kokoro_installed():
        return "none"
    return "speak"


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
