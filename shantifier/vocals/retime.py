from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

from ..util import fit_length, log, read_audio, run, write_audio
from .base import VocalBackend, VocalContext


class RetimeBackend(VocalBackend):
    """The original singer, moved onto the shanty.

    1. Notes whose pitch the mode change moved (e.g. the major third) are
       pitch-shifted in place, with formants kept so the voice stays natural.
    2. The whole stem is time-warped with Rubber Band's key-frame map so every
       beat (and, in 6/8, every half-beat) lands where the shanty puts it.

    Needs the `rubberband` command-line tool (apt install rubberband-cli,
    brew install rubberband). Works best on a cleanly separated vocal.
    """

    name = "retime"

    def render(self, ctx: VocalContext) -> Path | None:
        if ctx.original_vocals is None or not Path(ctx.original_vocals).exists():
            raise RuntimeError("retime needs the original vocal stem")
        if not shutil.which("rubberband"):
            raise RuntimeError("retime needs the rubberband CLI (apt install rubberband-cli / brew install rubberband)")
        sr = ctx.sample_rate
        audio, _ = read_audio(Path(ctx.original_vocals), sr=sr)
        with tempfile.TemporaryDirectory(dir=ctx.work_dir) as tmp:
            tmpd = Path(tmp)
            audio = self._correct_pitch(audio, sr, ctx, tmpd)
            out = self._warp(audio, sr, ctx, tmpd)
        path = ctx.work_dir / "vocals_shanty.wav"
        write_audio(path, out, sr)
        return path

    # -- pitch -------------------------------------------------------------
    def _correct_pitch(self, audio: np.ndarray, sr: int, ctx: VocalContext, tmpd: Path) -> np.ndarray:
        regions: list[list[float]] = []  # [start, end, shift]
        for n in sorted(ctx.shanty.melody, key=lambda n: n.src_start):
            shift = n.pitch - n.src_pitch
            if shift == 0:
                continue
            a, b = n.src_start - 0.015, n.src_end + 0.03
            if regions and regions[-1][2] == shift and a - regions[-1][1] < 0.05:
                regions[-1][1] = b
            else:
                regions.append([a, b, shift])
        if not regions:
            return audio
        log(f"Pitch-correcting {len(regions)} sung notes into the {ctx.shanty.mode} mode")
        out = audio.copy()
        pad = int(0.05 * sr)
        fade = int(0.02 * sr)
        for i, (a, b, shift) in enumerate(regions):
            s0 = max(0, int(a * sr) - pad)
            s1 = min(len(audio), int(b * sr) + pad)
            if s1 - s0 < 2 * pad + fade:
                continue
            seg_in = tmpd / f"p{i}.wav"
            seg_out = tmpd / f"p{i}o.wav"
            write_audio(seg_in, audio[s0:s1], sr)
            run(["rubberband", "-q", "-3", "-F", "-p", f"{shift:.3f}", str(seg_in), str(seg_out)])
            shifted, _ = read_audio(seg_out, sr=sr)
            shifted = fit_length(shifted, s1 - s0)
            if shifted.shape[1] != out.shape[1]:
                shifted = np.repeat(shifted[:, :1], out.shape[1], axis=1)
            # Crossfade in and out inside the padding.
            w = np.ones(s1 - s0, dtype=np.float32)
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade, dtype=np.float32))
            w[: pad - fade] = 0
            w[pad - fade : pad] = ramp
            w[len(w) - pad : len(w) - pad + fade] = ramp[::-1]
            w[len(w) - pad + fade :] = 0
            out[s0:s1] = out[s0:s1] * (1 - w[:, None]) + shifted * w[:, None]
        return out

    # -- time --------------------------------------------------------------
    def _warp(self, audio: np.ndarray, sr: int, ctx: VocalContext, tmpd: Path) -> np.ndarray:
        dur = len(audio) / sr
        pts = sorted(ctx.shanty.time_map)
        if len(pts) < 2:
            raise RuntimeError("empty time map")
        orig = np.array([p[0] for p in pts])
        new = np.array([p[1] for p in pts])
        n0 = float(np.interp(0.0, orig, new, left=new[0] - (orig[0] - 0.0) * _slope(orig, new, 0)))
        n1 = float(np.interp(dur, orig, new, right=new[-1] + (dur - orig[-1]) * _slope(orig, new, -1)))
        keep = (orig > 0.02) & (orig < dur - 0.02)
        src = np.concatenate([[0.0], orig[keep], [dur]])
        tgt = np.concatenate([[n0], new[keep], [n1]])
        offset = n0
        tgt = tgt - offset
        src_f = np.round(src * sr).astype(int)
        tgt_f = np.round(tgt * sr).astype(int)
        good = [0]
        for i in range(1, len(src_f)):
            if src_f[i] > src_f[good[-1]] and tgt_f[i] > tgt_f[good[-1]]:
                good.append(i)
        src_f, tgt_f = src_f[good], tgt_f[good]
        mapfile = tmpd / "timemap.txt"
        # Rubber Band wants interior key frames; the end is set by -D.
        mapfile.write_text("".join(f"{s} {t}\n" for s, t in zip(src_f[1:-1], tgt_f[1:-1])))
        seg_in = tmpd / "voc.wav"
        seg_out = tmpd / "voc_warp.wav"
        write_audio(seg_in, audio, sr)
        total_out = tgt_f[-1] / sr
        log(f"Re-timing the vocal onto the {ctx.shanty.style} groove")
        run(["rubberband", "-q", "-3", "--timemap", str(mapfile), "-D", f"{total_out:.4f}", str(seg_in), str(seg_out)])
        warped, _ = read_audio(seg_out, sr=sr)
        total = int(round(ctx.total_seconds * sr))
        start = int(round(offset * sr))
        out = np.zeros((max(total, start + len(warped)), warped.shape[1]), dtype=np.float32)
        if start >= 0:
            out[start : start + len(warped)] = warped
        else:
            out[: len(warped) + start] = warped[-start:]
        return out[:total] if total else out


def _slope(x: np.ndarray, y: np.ndarray, end: int) -> float:
    if len(x) < 2:
        return 1.0
    if end == 0:
        return float((y[1] - y[0]) / max(1e-9, x[1] - x[0]))
    return float((y[-1] - y[-2]) / max(1e-9, x[-1] - x[-2]))
