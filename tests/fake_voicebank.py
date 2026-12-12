"""A tiny stand-in DiffSinger voicebank for tests.

It has the same files and model inputs/outputs as an OpenUtau DiffSinger
voicebank, but the "models" are a few lines of arithmetic: the acoustic model
turns each phoneme into a loud or silent frame (SP/AP are silent), and the
vocoder plays a sine wave at the f0 it is given. That lets the tests check
that the right phonemes land at the right times and pitches without real
voice weights (which can't be downloaded in CI).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PHONES = [
    "aa", "ae", "ah", "ao", "aw", "ax", "ay", "b", "ch", "d", "dh", "eh", "er", "ey", "f", "g", "hh",
    "ih", "iy", "jh", "k", "l", "m", "n", "ng", "ow", "oy", "p", "r", "s", "sh", "t", "th", "uh", "uw",
    "v", "w", "y", "z", "zh",
]  # fmt: skip
HOP, SR, MELS, SPK = 512, 44100, 8, 4


def _export(module, args, path: Path, inputs: list[str], outputs: list[str], dynamic: dict) -> None:
    import torch

    torch.onnx.export(
        module, args, str(path), input_names=inputs, output_names=outputs,
        dynamic_axes=dynamic, opset_version=17, dynamo=False,
    )  # fmt: skip


DATA = Path(__file__).parent / "data" / "fake_voicebanks"


def copy_prebuilt(name: str, dest: Path) -> Path:
    """Tests use the committed copies, so CI needs no PyTorch."""
    import shutil

    shutil.copytree(DATA / name, dest)
    return dest


def build(root: Path, variance: bool = True, speakers: bool = True) -> Path:
    """Regenerate a stand-in voicebank (needs PyTorch): python tests/fake_voicebank.py"""
    import torch

    root.mkdir(parents=True, exist_ok=True)
    tokens = ["SP", "AP"] + [f"en/{p}" for p in PHONES]
    (root / "phonemes.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}))
    (root / "languages.json").write_text(json.dumps({"en": 1, "ja": 2}))
    if speakers:
        np.array([0.1, 0.2, 0.3, 0.4], np.float32).tofile(root / "crew.emb")

    class Acoustic(torch.nn.Module):
        def forward(self, tokens, languages, durations, f0, gender, velocity, energy, breathiness, spk_embed, depth, steps):
            n_frames = f0.shape[1]
            ends = torch.cumsum(durations[0], 0)
            starts = ends - durations[0]
            t = torch.arange(n_frames).unsqueeze(1)
            onehot = ((t >= starts.unsqueeze(0)) & (t < ends.unsqueeze(0))).float()  # [T, n]
            loud = (tokens[0] >= 2).float() * 10.0 - 10.0  # 0 for phonemes, -10 for SP/AP
            frame = onehot @ loud  # [T]
            extra = (languages.float().sum() + gender.sum() + velocity.sum() + energy.sum()
                     + breathiness.sum() + spk_embed.sum() + depth + steps.float()) * 0.0  # fmt: skip
            # Mark consonants a bit quieter than vowels so tests can see them.
            vowel = torch.zeros_like(loud)
            mel = (frame + extra).unsqueeze(-1).repeat(1, MELS).unsqueeze(0)
            return mel + vowel.sum() * 0.0

    class AcousticNoSpeakers(Acoustic):
        def forward(self, tokens, languages, durations, f0, gender, velocity, energy, breathiness, depth, steps):
            return super().forward(tokens, languages, durations, f0, gender, velocity, energy, breathiness,
                                   torch.zeros(1, 1, SPK), depth, steps)  # fmt: skip

    n, T = 5, 40
    acoustic_args = (
        torch.tensor([[0, 30, 2, 22, 0]]), torch.ones(1, n, dtype=torch.long), torch.full((1, n), 8, dtype=torch.long),
        torch.full((1, T), 220.0), torch.zeros(1, T), torch.ones(1, T), torch.zeros(1, T), torch.zeros(1, T),
        torch.zeros(1, T, SPK), torch.tensor(1.0), torch.tensor(20),
    )  # fmt: skip
    names = ["tokens", "languages", "durations", "f0", "gender", "velocity", "energy", "breathiness", "spk_embed", "depth", "steps"]
    if not speakers:
        acoustic_args = acoustic_args[:8] + acoustic_args[9:]
        names.remove("spk_embed")
    _export(
        Acoustic() if speakers else AcousticNoSpeakers(), acoustic_args, root / "acoustic.onnx",
        names,
        ["mel"],
        {"tokens": {1: "n"}, "languages": {1: "n"}, "durations": {1: "n"}, "f0": {1: "T"}, "gender": {1: "T"},
         "velocity": {1: "T"}, "energy": {1: "T"}, "breathiness": {1: "T"}, "spk_embed": {1: "T"}, "mel": {1: "T"}},
    )  # fmt: skip

    cfg = {
        "phonemes": "phonemes.json",
        "languages": "languages.json",
        "acoustic": "acoustic.onnx",
        "vocoder": "fake_vocoder",
        "hop_size": HOP,
        "sample_rate": SR,
        "use_key_shift_embed": True,
        "use_energy_embed": True,
        "use_breathiness_embed": True,
        "max_depth": 0.6,
        "augmentation_args": {"random_pitch_shifting": {"range": [-5.0, 5.0], "scale": 0.75}},
    }
    if speakers:
        cfg["speakers"] = ["crew"]
    import yaml

    (root / "dsconfig.yaml").write_text(yaml.safe_dump(cfg))
    (root / "character.yaml").write_text(yaml.safe_dump({"name": "Test Sailor", "singer_type": "diffsinger"}))
    (root / "dsdict-en.yaml").write_text(
        yaml.safe_dump({
            "symbols": [{"symbol": p, "type": "vowel" if p in {"aa", "ae", "ah", "ao", "aw", "ax", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"} else "stop"} for p in PHONES],
            "entries": [{"grapheme": "shantify", "phonemes": ["sh", "ae", "n", "t", "ih", "f", "ay"]}],
        })
    )  # fmt: skip

    voc = root / "fake_vocoder"
    voc.mkdir(exist_ok=True)

    class Vocoder(torch.nn.Module):
        def forward(self, mel, f0):
            amp = torch.sigmoid(mel.mean(-1) + 5.0) * 0.3  # [1, T]
            up_f0 = f0.unsqueeze(-1).repeat(1, 1, HOP).reshape(1, -1)
            up_amp = amp.unsqueeze(-1).repeat(1, 1, HOP).reshape(1, -1)
            phase = torch.cumsum(up_f0 / SR, dim=1) * 2 * np.pi
            return up_amp * torch.sin(phase)

    _export(Vocoder(), (torch.zeros(1, T, MELS), torch.full((1, T), 220.0)), voc / "fake.onnx",
            ["mel", "f0"], ["waveform"], {"mel": {1: "T"}, "f0": {1: "T"}, "waveform": {1: "S"}})  # fmt: skip
    (voc / "vocoder.yaml").write_text(yaml.safe_dump({"name": "fake", "model": "fake.onnx", "sample_rate": SR, "hop_size": HOP, "num_mel_bins": MELS}))

    if variance:
        vd = root / "dsvariance"
        vd.mkdir(exist_ok=True)
        (vd / "phonemes.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}))
        (vd / "languages.json").write_text(json.dumps({"en": 1}))
        if speakers:
            np.array([0.1, 0.2, 0.3, 0.4], np.float32).tofile(vd / "crew.emb")

        class Linguistic(torch.nn.Module):
            def forward(self, tokens, languages, ph_dur):
                enc = (tokens.float() + languages.float() + ph_dur.float()).unsqueeze(-1).repeat(1, 1, 4)
                return enc, tokens > 0

        _export(Linguistic(), (torch.tensor([[0, 30, 2]]), torch.ones(1, 3, dtype=torch.long), torch.full((1, 3), 8, dtype=torch.long)),
                vd / "linguistic.onnx", ["tokens", "languages", "ph_dur"], ["encoder_out", "x_masks"],
                {"tokens": {1: "n"}, "languages": {1: "n"}, "ph_dur": {1: "n"}, "encoder_out": {1: "n"}, "x_masks": {1: "n"}})  # fmt: skip

        class Variance(torch.nn.Module):
            def forward(self, encoder_out, ph_dur, pitch, energy, breathiness, retake, steps, spk_embed):
                z = (encoder_out.sum() + ph_dur.sum().float() + energy.sum() + breathiness.sum()
                     + retake.float().sum() + steps.float() + spk_embed.sum()) * 0.0  # fmt: skip
                return pitch * 0.0 - 20.0 + z, pitch * 0.0 - 60.0 + z

        T2 = 24
        _export(Variance(), (torch.zeros(1, 3, 4), torch.full((1, 3), 8, dtype=torch.long), torch.full((1, T2), 60.0),
                             torch.zeros(1, T2), torch.zeros(1, T2), torch.ones(1, T2, 2, dtype=torch.bool), torch.tensor(20),
                             torch.zeros(1, T2, SPK)),
                vd / "variance.onnx",
                ["encoder_out", "ph_dur", "pitch", "energy", "breathiness", "retake", "steps", "spk_embed"],
                ["energy_pred", "breathiness_pred"],
                {"encoder_out": {1: "n"}, "ph_dur": {1: "n"}, "pitch": {1: "T"}, "energy": {1: "T"}, "breathiness": {1: "T"},
                 "retake": {1: "T"}, "spk_embed": {1: "T"}, "energy_pred": {1: "T"}, "breathiness_pred": {1: "T"}})  # fmt: skip
        vcfg = {"phonemes": "phonemes.json", "languages": "languages.json", "linguistic": "linguistic.onnx",
                "variance": "variance.onnx", "hop_size": HOP, "sample_rate": SR}  # fmt: skip
        if speakers:
            vcfg["speakers"] = ["crew"]
        (vd / "dsconfig.yaml").write_text(yaml.safe_dump(vcfg))
    return root


if __name__ == "__main__":
    import shutil

    shutil.rmtree(DATA, ignore_errors=True)
    build(DATA / "Sailor")
    build(DATA / "Plain", variance=False, speakers=False)
    print(f"Wrote {DATA}")
