"""Install singing voices.

    shantify-voice install kokoro            # the default crew voice (Kokoro-82M, Apache-2.0)
    shantify-voice list
    shantify-voice install chiaki            # a DiffSinger voicebank for --vocals diffsinger
    shantify-voice install /path/to/bank.zip # any OpenUtau DiffSinger voicebank you have
    shantify-voice path                      # where the installed voices live

Voices are downloaded and kept in ``~/.cache/shantifier`` (or
``$SHANTIFIER_HOME``); they are never part of this repository.

Kokoro-82M (by hexgrad) is released under the Apache-2.0 license; the ONNX
export comes from the kokoro-onnx project's GitHub release and is checked
against pinned SHA-256 sums. Shantifier then adds three inputs to the model
graph (phoneme durations, pitch and loudness) so it can sing; that patched
copy stays next to the download. DiffSinger voicebanks have their own terms,
which you need to read and accept before installing.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .vocals.diffsinger import default_voicebank, shantifier_home

CATALOG = {
    "chiaki": {
        "title": "CHiAKi (DiffSinger), by Suzukaze Chiaki",
        "about": "Multilingual DiffSinger voicebank trained on English among others. Shantifier pushes "
        "its 'gender' control to the deep side for a lower, boyish shantyman.",
        "terms_url": "https://chiaki.ch/en/character/chiaki",
        "terms_summary": [
            "Songs made with it may be used, also commercially, if you credit 'Vocal: CHiAKi (DiffSinger)'.",
            "Don't redistribute the voicebank itself; link to its official download instead.",
            "Don't train, fine-tune, merge or port models from its weights; don't impersonate the character or creator.",
            "Read the full terms at the link above before accepting.",
        ],
        "bank": {
            "url": "https://huggingface.co/chiakic/chiaki-diffsinger/resolve/main/Chiaki.zip",
            "sums": "https://huggingface.co/chiakic/chiaki-diffsinger/resolve/main/SHA256SUMS",
            "file": "Chiaki.zip",
        },
        "vocoder": {
            "name": "chiaki_vocoder_2026.11.1",
            "base": "https://huggingface.co/chiakic/chiaki-vocoder/resolve/main/",
            "files": ["chiaki_vocoder_2026.11.1.onnx", "vocoder.yaml", "LICENSE", "NOTICE.txt"],
            "sums": "SHA256SUMS",
            "license": "Apache-2.0",
        },
    }
}


KOKORO = {
    "title": "Kokoro-82M by hexgrad (Apache-2.0), ONNX export from the kokoro-onnx project",
    "base": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/",
    "files": {
        "kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
        "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
    },
}


def install_kokoro(dest: Path | None = None) -> Path:
    """Download Kokoro-82M (about 350 MB), check it, and make the singing copy of the model."""
    from .vocals.kokoro import kokoro_dir, patch_model

    dest = dest or kokoro_dir()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"{KOKORO['title']}\nLicense: Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0)", file=sys.stderr)
    for name, want in KOKORO["files"].items():
        f = dest / name
        if not (f.exists() and _sha256(f) == want):
            _download(KOKORO["base"] + name, f)
            if _sha256(f) != want:
                f.unlink()
                raise RuntimeError(f"Checksum mismatch for {name}; the download may be damaged. Try again.")
        print(f"  checksum ok: {name}", file=sys.stderr)
    try:
        patch_model(dest / "kokoro-v1.0.onnx", dest / "kokoro-sing.onnx")
    except ImportError as exc:
        raise SystemExit(f"{exc}. Install the voice extras first: pip install 'shantifier[voice]'") from exc
    (dest / "NOTICE.txt").write_text(
        "Kokoro-82M by hexgrad, Apache-2.0: https://github.com/hexgrad/kokoro\n"
        "ONNX export: https://github.com/thewh1teagle/kokoro-onnx (MIT)\n"
        "kokoro-sing.onnx is the same model with duration, pitch and energy exposed as inputs by Shantifier.\n"
    )
    print(f"\nInstalled Kokoro in {dest}. shantify now sings with it by default.", file=sys.stderr)
    return dest


SOULX = {
    "title": "SoulX-Singer by Soul AI Lab (Apache-2.0)",
    "code": "https://codeload.github.com/Soul-AILab/SoulX-Singer/tar.gz/81aeb3ae772c70093c3de74dc23c92d983801ae4",
    "model": "https://huggingface.co/Soul-AILab/SoulX-Singer/resolve/40493ad90286056c7a9095035164434a79daa8c9/model.pt",
    "model_sha256": "447eaf41f91a6b6659d55e9ec3c9b809221724fb8592aebaec35a23751a5b500",
}


def install_soulx(dest: Path | None = None) -> Path:
    """Download SoulX-Singer: its code (pinned to one commit) and its model
    (2.8 GB, checked against its published checksum)."""
    import tarfile

    from .vocals.soulx import soulx_dir

    dest = dest or soulx_dir()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"{SOULX['title']}\nLicense: Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0)", file=sys.stderr)
    code = dest / "code"
    if not (code / "soulxsinger").is_dir():
        tgz = _download(SOULX["code"], dest / "code.tar.gz")
        tmp = dest / "code.part"
        with tarfile.open(tgz) as tf:
            members = [m for m in tf.getmembers() if m.isfile() or m.isdir()]
            for m in members:
                parts = Path(m.name).parts[1:]
                if not parts or ".." in parts or Path(m.name).is_absolute():
                    continue
                m.name = str(Path(*parts))
                tf.extract(m, tmp, filter="data")
        tmp.replace(code)
        tgz.unlink()
    model = dest / "model.pt"
    if not (model.exists() and _sha256(model) == SOULX["model_sha256"]):
        _download(SOULX["model"], model)
        if _sha256(model) != SOULX["model_sha256"]:
            model.unlink()
            raise RuntimeError("Checksum mismatch for model.pt; the download may be damaged. Try again.")
    print("  checksum ok: model.pt", file=sys.stderr)
    (dest / "NOTICE.txt").write_text(
        "SoulX-Singer by Soul AI Lab, Apache-2.0: https://github.com/Soul-AILab/SoulX-Singer\n"
        "Model: https://huggingface.co/Soul-AILab/SoulX-Singer\n"
    )
    install_vocalset(dest)
    print(f"\nInstalled SoulX-Singer in {dest}. Sing with it:  shantify SONG --vocals soulx", file=sys.stderr)
    return dest


class _RangeFile(io.RawIOBase):
    """A remote file read with HTTP range requests, so one recording can be
    taken out of a large zip without downloading all of it."""

    def __init__(self, url: str):
        super().__init__()
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as resp:
            self.url = resp.geturl()
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(buf)) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req) as resp:
            data = resp.read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def install_vocalset(dest: Path) -> None:
    """The real singers SoulX-Singer copies its voices from: a few men from
    VocalSet (CC BY 4.0) singing and speaking "Row, Row, Row Your Boat", each taken out of
    the dataset's zip on Zenodo and checked against a pinned checksum."""
    import json

    spec = json.loads((Path(__file__).parent / "vocals" / "vocalset_prompts.json").read_text())
    out = dest / "vocalset"
    members = [(name, s) for name, s in spec["singers"].items()] + [(name + " speaking", s) for name, s in spec.get("spoken", {}).items()]
    want = {name: s for name, s in members if not ((out / Path(s["member"]).name).exists() and _sha256(out / Path(s["member"]).name) == s["sha256"])}
    if want:
        print("VocalSet by Wilkins, Seetharaman, Wahl and Pardo (CC BY 4.0, https://doi.org/10.5281/zenodo.1442513)", file=sys.stderr)
        zf = zipfile.ZipFile(io.BufferedReader(_RangeFile(spec["zip"]), buffer_size=1 << 20))
        out.mkdir(parents=True, exist_ok=True)
        for name, s in want.items():
            print(f"  {name} ({s['voice']})", file=sys.stderr)
            target = out / Path(s["member"]).name
            target.write_bytes(zf.read(s["member"]))
            if _sha256(target) != s["sha256"]:
                target.unlink()
                raise RuntimeError(f"Checksum mismatch for {target.name}; the download may be damaged. Try again.")
    (out / "NOTICE.txt").write_text(
        "VocalSet: A Singing Voice Dataset, by Julia Wilkins, Prem Seetharaman, Alison Wahl and Bryan Pardo.\n"
        "CC BY 4.0, https://doi.org/10.5281/zenodo.1442513\n"
    )
    print("  checksum ok: VocalSet singers", file=sys.stderr)


def _download(url: str, dest: Path) -> Path:
    print(f"Downloading {url}", file=sys.stderr)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / total:6.1%} of {total / 1e6:.0f} MB", end="", file=sys.stderr)
    print("", file=sys.stderr)
    tmp.replace(dest)
    return dest


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _check_sums(sums_file: Path, files: list[Path]) -> None:
    sums = {}
    for line in sums_file.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            sums[parts[-1].lstrip("*").split("/")[-1]] = parts[0].lower()
    for f in files:
        want = sums.get(f.name)
        if want is None:
            continue
        if _sha256(f) != want:
            raise RuntimeError(f"Checksum mismatch for {f.name}; the download may be damaged. Try again.")
        print(f"  checksum ok: {f.name}", file=sys.stderr)


def safe_extract(zip_path: Path, dest: Path) -> None:
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if dest not in target.parents and target != dest:
                raise RuntimeError(f"Refusing to extract {member.filename!r}: it points outside {dest}")
        zf.extractall(dest)


def _bank_root(folder: Path) -> Path:
    if (folder / "dsconfig.yaml").exists():
        return folder
    found = sorted(folder.glob("**/dsconfig.yaml"), key=lambda p: len(p.parts))
    if not found:
        raise RuntimeError(f"{folder} does not contain a DiffSinger voicebank (no dsconfig.yaml)")
    return found[0].parent


def _confirm_terms(entry: dict, accepted: bool) -> None:
    print(f"\n{entry['title']}\n{entry['about']}\n\nTerms of use: {entry['terms_url']}", file=sys.stderr)
    for line in entry["terms_summary"]:
        print(f"  - {line}", file=sys.stderr)
    if accepted:
        return
    if not sys.stdin.isatty():
        raise SystemExit("Read the voicebank's terms, then run again with --accept-terms to install it.")
    if input("\nDo you accept these terms? [y/N] ").strip().lower() not in ("y", "yes"):
        raise SystemExit("Not installed.")


def install_catalog(name: str, accepted: bool, home: Path) -> Path:
    entry = CATALOG[name]
    _confirm_terms(entry, accepted)
    dest = home / "voicebanks" / name
    with tempfile.TemporaryDirectory(dir=home) as td:
        td = Path(td)
        b = entry["bank"]
        zip_path = _download(b["url"], td / b["file"])
        _check_sums(_download(b["sums"], td / "SHA256SUMS"), [zip_path])
        unpack = td / "unpacked"
        safe_extract(zip_path, unpack)
        root = _bank_root(unpack)
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(root), str(dest))
    v = entry.get("vocoder")
    if v:
        vdir = home / "vocoders" / v["name"]
        files = [_download(v["base"] + f, vdir / f) for f in v["files"]]
        _check_sums(_download(v["base"] + v["sums"], vdir / "SHA256SUMS"), files)
    print(f"\nInstalled {entry['title']} in {dest}", file=sys.stderr)
    print("Use it with:  shantify <link> --vocals diffsinger", file=sys.stderr)
    return dest


def install_local(src: Path, home: Path, name: str | None) -> Path:
    src = src.expanduser()
    name = name or src.stem.lower().replace(" ", "-")
    dest = home / "voicebanks" / name
    with tempfile.TemporaryDirectory(dir=home) as td:
        if src.is_file():
            unpack = Path(td) / "unpacked"
            safe_extract(src, unpack)  # .zip, or an OpenUtau .vb/.oudep (zip files with another name)
            root = _bank_root(unpack)
        else:
            root = _bank_root(src)
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(root, dest)
    print(f"Installed {dest}. Make sure its vocoder is installed too (see the README).", file=sys.stderr)
    return dest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="shantify-voice", description="Install singing voices for --vocals diffsinger.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="voices Shantifier knows how to install")
    inst = sub.add_parser("install", help="install kokoro (the default), a voicebank by name, or one from a .zip or folder")
    inst.add_argument("what", help="kokoro, a catalog name (e.g. chiaki), or a path to a voicebank .zip or folder")
    inst.add_argument("--name", help="folder name for a voicebank installed from a path")
    inst.add_argument("--accept-terms", action="store_true", help="you have read and accept the voicebank's terms")
    sub.add_parser("path", help="print where the installed voices are")
    args = p.parse_args(argv)
    home = shantifier_home()
    home.mkdir(parents=True, exist_ok=True)
    if args.cmd == "list":
        print(f"{'kokoro':10s} {KOKORO['title']}\n{'':10s} the default crew voice (--vocals kokoro)")
        print(f"{'soulx':10s} {SOULX['title']}\n{'':10s} a singing model, 2.8 GB, slow on a CPU (--vocals soulx)")
        for key, e in CATALOG.items():
            print(f"{key:10s} {e['title']}\n{'':10s} terms: {e['terms_url']}")
        return 0
    if args.cmd == "path":
        from .vocals.kokoro import kokoro_dir, kokoro_installed

        bank = default_voicebank()
        if kokoro_installed():
            print(f"kokoro: {kokoro_dir()}")
        if bank:
            print(f"diffsinger: {bank}")
        if not bank and not kokoro_installed():
            print("No voice installed. Run: shantify-voice install kokoro", file=sys.stderr)
            return 1
        return 0
    if args.what == "kokoro":
        install_kokoro()
    elif args.what == "soulx":
        install_soulx()
    elif args.what in CATALOG:
        install_catalog(args.what, args.accept_terms, home)
    elif Path(args.what).expanduser().exists():
        install_local(Path(args.what), home, args.name)
    else:
        print(f"Unknown voice {args.what!r}. Known: {', '.join(CATALOG)} (or give a path)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
