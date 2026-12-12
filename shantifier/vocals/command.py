from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

from ..util import log
from .base import VocalBackend, VocalContext


class CommandBackend(VocalBackend):
    """Run an external singing program.

    Configure with ``--vocal-cmd``, a command template. Placeholders:

      {midi}     melody MIDI on the shanty timeline (with lyric events)
      {notes}    JSON list of notes: start/end seconds, pitch, word, role
      {lyrics}   call-and-response lyric sheet (text)
      {stem}     original vocal stem WAV (may be empty if unavailable)
      {bpm}      shanty tempo
      {out}      WAV path the program must write

    The command runs without a shell. Secrets (API keys) belong in your
    environment, never in the repo or the template.
    """

    name = "command"

    def render(self, ctx: VocalContext) -> Path | None:
        template = self.options.get("vocal_cmd") or ctx.options.get("vocal_cmd")
        if not template:
            raise ValueError("--vocals command needs --vocal-cmd 'program {midi} {notes} {out}'")
        out = ctx.work_dir / "vocals_shanty.wav"
        values = {
            "midi": str(ctx.melody_midi),
            "notes": str(ctx.notes_json),
            "lyrics": str(ctx.lyrics_txt or ""),
            "stem": str(ctx.original_vocals or ""),
            "bpm": f"{ctx.shanty.bpm:.2f}",
            "out": str(out),
        }
        args = [part.format(**values) for part in shlex.split(template)]
        log(f"Running vocal command: {args[0]}")
        proc = subprocess.run(args, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Vocal command failed ({proc.returncode}):\n{proc.stderr[-2000:]}")
        if not out.exists():
            raise RuntimeError(f"Vocal command finished but did not write {out}")
        return out
