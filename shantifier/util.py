from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

_T0 = time.time()


def log(msg: str) -> None:
    print(f"[shantify {time.time() - _T0:6.1f}s] {msg}", file=sys.stderr, flush=True)


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    """Run a command, raising with its stderr if it fails."""
    proc = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()[-2000:]}"
        )
    return proc


def read_audio(path: Path, sr: int | None = None, mono: bool = False) -> tuple[np.ndarray, int]:
    """Read audio as float32 shaped (samples, channels)."""
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr is not None and sr != file_sr:
        import librosa

        data = librosa.resample(data.T, orig_sr=file_sr, target_sr=sr).T
        file_sr = sr
    if mono:
        data = data.mean(axis=1, keepdims=True)
    return np.ascontiguousarray(data), file_sr


def write_audio(path: Path, data: np.ndarray, sr: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if data.ndim == 1:
        data = data[:, None]
    sf.write(str(path), np.clip(data, -1.0, 1.0), sr, subtype="PCM_16")
    return path


def fit_length(data: np.ndarray, n: int) -> np.ndarray:
    """Pad with silence or trim so `data` has exactly `n` samples."""
    if len(data) >= n:
        return data[:n]
    pad = np.zeros((n - len(data),) + data.shape[1:], dtype=data.dtype)
    return np.concatenate([data, pad])
