"""Stage 2: split the song into a vocal stem and an accompaniment stem (Demucs)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .util import log, read_audio, write_audio

STEM_NAMES = ("vocals", "accompaniment")


def separate(
    mix_wav: Path,
    out_dir: Path,
    model_name: str = "htdemucs",
    device: str | None = None,
) -> dict[str, Path]:
    """Run Demucs on `mix_wav`; write vocals.wav and accompaniment.wav."""
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as exc:  # pragma: no cover - depends on install
        raise RuntimeError(
            "Demucs is not installed. Install with: pip install 'shantifier[ml]', "
            "or pass --stems-dir with your own vocals.wav and accompaniment.wav."
        ) from exc

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Separating stems with Demucs '{model_name}' on {device} (CPU can take a few minutes)")
    try:
        model = get_model(model_name)
    except Exception as exc:
        raise RuntimeError(
            f"Couldn't load the Demucs model '{model_name}' ({exc}). The first run downloads it "
            "from dl.fbaipublicfiles.com; check your connection, or pass --stems-dir with your own "
            "vocals.wav and accompaniment.wav."
        ) from exc
    model.eval()

    audio, sr = read_audio(mix_wav, sr=model.samplerate)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    wav = torch.from_numpy(audio.T.copy())  # (channels, samples)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std

    with torch.no_grad():
        sources = apply_model(model, wav[None], device=device, split=True, overlap=0.25, progress=False)[0]
    sources = sources * std + mean  # (n_sources, channels, samples)

    names = list(model.sources)
    vocals = sources[names.index("vocals")]
    accomp = sum(sources[i] for i, n in enumerate(names) if n != "vocals")

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "vocals": write_audio(out_dir / "vocals.wav", vocals.cpu().numpy().T, sr),
        "accompaniment": write_audio(out_dir / "accompaniment.wav", accomp.cpu().numpy().T, sr),
    }
    return paths


def stems_from_dir(stems_dir: Path) -> dict[str, Path]:
    """Use stems the user already has (skip Demucs).

    Needs vocals.wav. accompaniment.wav is optional; if missing, the other
    files in the folder (drums/bass/other.wav, as Demucs writes them) are mixed.
    """
    stems_dir = Path(stems_dir)
    vocals = stems_dir / "vocals.wav"
    if not vocals.exists():
        raise FileNotFoundError(f"{vocals} not found")
    accomp = stems_dir / "accompaniment.wav"
    if not accomp.exists():
        parts = [p for p in sorted(stems_dir.glob("*.wav")) if p.name not in ("vocals.wav",)]
        if not parts:
            raise FileNotFoundError(f"No accompaniment.wav (or other stems) in {stems_dir}")
        mixed = None
        sr = None
        for p in parts:
            data, sr = read_audio(p, sr=sr)
            mixed = data if mixed is None else _add(mixed, data)
        accomp = write_audio(stems_dir / "accompaniment.wav", mixed, sr)
    return {"vocals": vocals, "accompaniment": accomp}


def _add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = max(len(a), len(b))
    out = np.zeros((n, max(a.shape[1], b.shape[1])), dtype=np.float32)
    out[: len(a), : a.shape[1]] += a
    out[: len(b), : b.shape[1]] += b
    return out
