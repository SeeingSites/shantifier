"""Who sings each line of the original: a man or a woman, and how high.

For every lyric line the vocal stem is looked at twice: its pitch (librosa's
pYIN, the median of the voiced frames) and a voice classifier that tells men's
voices from women's by their sound rather than their pitch, since a man can
sing as high as a woman speaks. The classifier is "voice-gender-classifier"
by Jaesung Huh (MIT licence, https://github.com/JaesungHuh/voice-gender-classifier),
an ECAPA-TDNN trained on VoxCeleb; its 62 MB of weights are downloaded once
from Hugging Face into ``~/.cache/shantifier/gender`` and checked against a
pinned SHA-256. The model code below is its own, trimmed to what inference needs.

Pitch settles the clear cases (below 170 Hz is a man, above 420 Hz a woman);
the classifier decides the rest. Without the classifier (no torch, or
offline) a line above 255 Hz counts as a woman's.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .types import LyricLine
from .util import log, read_audio

MODEL_URL = (
    "https://huggingface.co/JaesungHuh/voice-gender-classifier/resolve/"
    "db1222153bd60337e900be22add7af180452adc0/model.safetensors"
)
MODEL_SHA256 = "2d8e0be1fdf159d60d5087416e6f6277c5e30ce9e33a61c767a9a409e6c503c5"
SURE_MAN_HZ = 170.0  # a line sung lower than this is a man's
SURE_WOMAN_HZ = 420.0  # higher than this, a woman's
PITCH_ONLY_HZ = 255.0  # the split when the classifier isn't available
MINORITY = 0.15  # the share of the singing a second singer needs


@dataclass
class LineSinger:
    hz: float | None  # median sung pitch of the line
    female: float | None  # the classifier's probability that a woman sings it
    voice: str  # "female" or "male"


def who_sings(vocals_wav: Path, lines: list[LyricLine], fetch: bool = True) -> list[LineSinger]:
    import librosa

    y = read_audio(Path(vocals_wav), sr=16000, mono=True)[0][:, 0].astype(np.float32)
    f0, voiced, prob = librosa.pyin(y, fmin=70, fmax=1000, sr=16000, frame_length=2048, hop_length=256)
    t = librosa.times_like(f0, sr=16000, hop_length=256)
    model = _classifier(fetch)
    out: list[LineSinger] = []
    for line in lines:
        m = (t >= line.start) & (t <= line.end) & voiced & (prob > 0.3)
        hz = float(np.median(f0[m])) if m.sum() >= 5 else None
        female = None
        a, b = int(line.start * 16000), int(line.end * 16000)
        if model is not None and b - a >= 8000:
            female = model(y[a:b])
        out.append(LineSinger(hz=hz, female=female, voice=_decide(hz, female)))
    smooth(out, [ln.end - ln.start for ln in lines])
    women = sum(s.voice == "female" for s in out)
    log(f"Singers: {len(out) - women} lines by a man, {women} by a woman")
    return out


def smooth(out: list[LineSinger], seconds: list[float]) -> None:
    """Most songs have one singer, some two. A line too short to judge goes
    with its neighbours, and a few stray lines that sound like the other
    singer (less than ``MINORITY`` of the singing, or unsure) go with the
    main one: a second singer needs a real share of the song."""
    for i, s in enumerate(out):
        if s.hz is None and s.female is None:
            near = [out[j].voice for j in (i - 1, i + 1) if 0 <= j < len(out) and (out[j].hz or out[j].female is not None)]
            if near:
                s.voice = near[0]
    share = {v: sum(t for s, t in zip(out, seconds) if s.voice == v) for v in ("male", "female")}
    main = max(share, key=share.get)
    other = "female" if main == "male" else "male"
    sure = {i for i, s in enumerate(out) if s.voice == other and _sure(s)}
    if sum(seconds[i] for i in sure) < MINORITY * max(sum(seconds), 1e-6):
        sure = set()
    for i, s in enumerate(out):
        if s.voice == other and i not in sure:
            s.voice = main


def _sure(s: LineSinger) -> bool:
    if s.hz is not None and (s.hz < SURE_MAN_HZ or s.hz > SURE_WOMAN_HZ):
        return True
    return s.female is not None and abs(s.female - 0.5) > 0.3


def _decide(hz: float | None, female: float | None) -> str:
    if hz is not None and hz < SURE_MAN_HZ:
        return "male"
    if hz is not None and hz > SURE_WOMAN_HZ:
        return "female"
    if female is not None:
        return "female" if female > 0.5 else "male"
    return "female" if hz is not None and hz > PITCH_ONLY_HZ else "male"


def singers_to_json(singers: list[LineSinger]) -> list[dict]:
    return [asdict(s) for s in singers]


def singers_from_json(data: list[dict]) -> list[LineSinger]:
    return [LineSinger(**d) for d in data]


def _classifier(fetch: bool):
    """A function from 16 kHz audio to P(woman), or None if it can't be had."""
    try:
        import torch
        import torchaudio
        from safetensors.torch import load_file
    except ImportError:
        return None
    from .vocals.diffsinger import shantifier_home

    path = shantifier_home() / "gender" / "model.safetensors"
    if not path.exists():
        if not fetch:
            return None
        from .voices import _download, _sha256

        log("Downloading the voice classifier (voice-gender-classifier, MIT, 62 MB; one time only)")
        try:
            _download(MODEL_URL, path)
        except Exception as exc:  # offline: fall back to pitch alone
            log(f"Couldn't download the voice classifier ({exc}); telling singers apart by pitch alone")
            return None
        if _sha256(path) != MODEL_SHA256:
            path.unlink()
            log("The voice classifier's download didn't match its checksum; telling singers apart by pitch alone")
            return None
    net = _ecapa(torch)
    net.load_state_dict(load_file(str(path)))
    net.eval()
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=512, win_length=400, hop_length=160, f_min=20, f_max=7600,
        window_fn=torch.hamming_window, n_mels=80,
    )

    def p_female(audio: np.ndarray) -> float:
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None]
            x = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], dim=1)  # pre-emphasis
            x = (mel(x) + 1e-6).log()
            x = x - x.mean(dim=-1, keepdim=True)
            return float(torch.softmax(net(x), dim=1)[0, 1])

    return p_female


def _ecapa(torch):
    """ECAPA-TDNN as in voice-gender-classifier (MIT, Jaesung Huh; after TaoRuijie/ECAPA-TDNN)."""
    nn = torch.nn

    class SE(nn.Module):
        def __init__(self, ch, bottleneck=128):
            super().__init__()
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool1d(1), nn.Conv1d(ch, bottleneck, 1), nn.ReLU(), nn.Conv1d(bottleneck, ch, 1), nn.Sigmoid()
            )

        def forward(self, x):
            return x * self.se(x)

    class Bottle2neck(nn.Module):
        def __init__(self, inplanes, planes, kernel_size, dilation, scale=8):
            super().__init__()
            width = int(math.floor(planes / scale))
            self.conv1 = nn.Conv1d(inplanes, width * scale, 1)
            self.bn1 = nn.BatchNorm1d(width * scale)
            self.nums = scale - 1
            pad = math.floor(kernel_size / 2) * dilation
            self.convs = nn.ModuleList(nn.Conv1d(width, width, kernel_size, dilation=dilation, padding=pad) for _ in range(self.nums))
            self.bns = nn.ModuleList(nn.BatchNorm1d(width) for _ in range(self.nums))
            self.conv3 = nn.Conv1d(width * scale, planes, 1)
            self.bn3 = nn.BatchNorm1d(planes)
            self.relu = nn.ReLU()
            self.width = width
            self.se = SE(planes)

        def forward(self, x):
            out = self.bn1(self.relu(self.conv1(x)))
            spx = torch.split(out, self.width, 1)
            parts = []
            sp = None
            for i in range(self.nums):
                sp = spx[i] if i == 0 else sp + spx[i]
                sp = self.bns[i](self.relu(self.convs[i](sp)))
                parts.append(sp)
            out = torch.cat([*parts, spx[self.nums]], 1)
            out = self.se(self.bn3(self.relu(self.conv3(out))))
            return out + x

    class ECAPA(nn.Module):
        def __init__(self, C=1024):
            super().__init__()
            self.conv1 = nn.Conv1d(80, C, 5, padding=2)
            self.relu = nn.ReLU()
            self.bn1 = nn.BatchNorm1d(C)
            self.layer1 = Bottle2neck(C, C, 3, 2)
            self.layer2 = Bottle2neck(C, C, 3, 3)
            self.layer3 = Bottle2neck(C, C, 3, 4)
            self.layer4 = nn.Conv1d(3 * C, 1536, 1)
            self.attention = nn.Sequential(
                nn.Conv1d(4608, 256, 1), nn.ReLU(), nn.BatchNorm1d(256), nn.Tanh(), nn.Conv1d(256, 1536, 1), nn.Softmax(dim=2)
            )
            self.bn5 = nn.BatchNorm1d(3072)
            self.fc6 = nn.Linear(3072, 192)
            self.bn6 = nn.BatchNorm1d(192)
            self.fc7 = nn.Linear(192, 2)

        def forward(self, x):  # x: log-mel features (batch, 80, frames)
            x = self.bn1(self.relu(self.conv1(x)))
            x1 = self.layer1(x)
            x2 = self.layer2(x + x1)
            x3 = self.layer3(x + x1 + x2)
            x = self.relu(self.layer4(torch.cat((x1, x2, x3), dim=1)))
            t = x.size()[-1]
            g = torch.cat(
                (x, x.mean(dim=2, keepdim=True).repeat(1, 1, t), x.var(dim=2, keepdim=True).clamp(min=1e-4).sqrt().repeat(1, 1, t)),
                dim=1,
            )
            w = self.attention(g)
            mu = (x * w).sum(dim=2)
            sg = ((x**2 * w).sum(dim=2) - mu**2).clamp(min=1e-4).sqrt()
            x = self.bn6(self.fc6(self.bn5(torch.cat((mu, sg), 1))))
            return self.fc7(self.relu(x))

    return ECAPA()
