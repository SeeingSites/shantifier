"""Install singing voices for ``--vocals diffsinger``.

    shantify-voice list
    shantify-voice install chiaki            # the recommended voicebank
    shantify-voice install /path/to/bank.zip # any OpenUtau DiffSinger voicebank you have
    shantify-voice path                      # where the installed voice lives

Voicebanks are downloaded from their makers' official pages and kept in
``~/.cache/shantifier`` (or ``$SHANTIFIER_HOME``); they are never part of
this repository. Each voicebank has its own terms, which you need to read and
accept before installing.
"""

from __future__ import annotations

import argparse
import hashlib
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
    sub.add_parser("list", help="voicebanks Shantifier knows how to install")
    inst = sub.add_parser("install", help="install a voicebank by name, or from a .zip or folder you have")
    inst.add_argument("what", help="catalog name (e.g. chiaki), or a path to a voicebank .zip or folder")
    inst.add_argument("--name", help="folder name for a voicebank installed from a path")
    inst.add_argument("--accept-terms", action="store_true", help="you have read and accept the voicebank's terms")
    sub.add_parser("path", help="print the folder of the voicebank --vocals diffsinger will use")
    args = p.parse_args(argv)
    home = shantifier_home()
    home.mkdir(parents=True, exist_ok=True)
    if args.cmd == "list":
        for key, e in CATALOG.items():
            print(f"{key:10s} {e['title']}\n{'':10s} terms: {e['terms_url']}")
        return 0
    if args.cmd == "path":
        bank = default_voicebank()
        if not bank:
            print("No voicebank installed. Run: shantify-voice install chiaki", file=sys.stderr)
            return 1
        print(bank)
        return 0
    if args.what in CATALOG:
        install_catalog(args.what, args.accept_terms, home)
    elif Path(args.what).expanduser().exists():
        install_local(Path(args.what), home, args.name)
    else:
        print(f"Unknown voice {args.what!r}. Known: {', '.join(CATALOG)} (or give a path)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
