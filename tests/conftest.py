import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

SOUNDFONT = next(
    (p for p in ["/usr/share/sounds/sf2/FluidR3_GM.sf2", "/usr/share/soundfonts/FluidR3_GM.sf2"] if Path(p).exists()),
    None,
)

needs_fluidsynth = pytest.mark.skipif(
    not (shutil.which("fluidsynth") and SOUNDFONT), reason="needs fluidsynth and a GM soundfont"
)
needs_rubberband = pytest.mark.skipif(not shutil.which("rubberband"), reason="needs the rubberband CLI")


@pytest.fixture(scope="session")
def demo_song(tmp_path_factory):
    if not (shutil.which("fluidsynth") and SOUNDFONT):
        pytest.skip("needs fluidsynth and a GM soundfont")
    import make_test_song

    out = tmp_path_factory.mktemp("demo")
    make_test_song.build(out, SOUNDFONT)
    return out


@pytest.fixture(scope="session")
def hard_song(tmp_path_factory):
    """A human-ish singer: vibrato, slides, sharp tuning, tempo drift, stem bleed."""
    if not (shutil.which("fluidsynth") and SOUNDFONT):
        pytest.skip("needs fluidsynth and a GM soundfont")
    import make_test_song

    out = tmp_path_factory.mktemp("hard")
    make_test_song.build(out, SOUNDFONT, hard=True)
    return out


@pytest.fixture(scope="session")
def make_song(tmp_path_factory):
    """Build a variant of the test song: make_song(minor=True, transpose=9, ...)."""
    if not (shutil.which("fluidsynth") and SOUNDFONT):
        pytest.skip("needs fluidsynth and a GM soundfont")
    import make_test_song

    def build(**kw):
        out = tmp_path_factory.mktemp("song")
        make_test_song.build(out, SOUNDFONT, **kw)
        return out

    return build
