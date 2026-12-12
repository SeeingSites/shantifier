"""The ./shantify wrapper's Docker path: files outside the current folder get mounted."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not Path("/bin/bash").exists(), reason="needs bash")
def test_wrapper_mounts_files_from_other_folders(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "docker.log"
    (bindir / "docker").write_text(f'#!/bin/sh\nfor a in "$@"; do echo "$a" >> {log}; done\necho --- >> {log}\nexit 0\n')
    (bindir / "docker").chmod(0o755)
    music = tmp_path / "Music"
    music.mkdir()
    (music / "My Song.mp3").write_bytes(b"x")
    here = tmp_path / "here"
    here.mkdir()
    (here / "local.wav").write_bytes(b"x")
    env = {**os.environ, "PATH": f"{bindir}:/usr/bin:/bin", "SHANTIFIER_DOCKER": "1", "HOME": str(tmp_path)}

    subprocess.run([str(ROOT / "shantify"), str(music / "My Song.mp3"), "-o", "out.wav"], cwd=here, env=env, check=True)
    run_args = log.read_text().split("---\n")[-2].splitlines()
    assert f"{music}:/in/1:ro" in run_args
    assert run_args[-3:] == ["/in/1/My Song.mp3", "-o", "out.wav"]

    subprocess.run([str(ROOT / "shantify"), "local.wav"], cwd=here, env=env, check=True)
    run_args = log.read_text().split("---\n")[-2].splitlines()
    assert run_args[-1] == "/work/local.wav" and not any(a.startswith("/in/") for a in run_args)
    assert run_args[run_args.index("--entrypoint") + 1] == "shantify"
