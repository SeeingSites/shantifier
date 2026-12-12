import math

from shantifier.arrange import SCALES, third_below
from shantifier.download import is_url, slug_for
from shantifier.lyrics import line_roles, read_lyrics_file, shanty_lyric_sheet
from shantifier.transform import BeatGrid, pitch_mapper, resolve_mode, swing
from shantifier.types import LyricLine


def test_swing_turns_straight_eighths_into_long_short():
    assert swing(0.0) == 0.0
    assert math.isclose(swing(0.5), 2 / 3)
    assert math.isclose(swing(0.25), 1 / 3)
    assert math.isclose(swing(0.75), 5 / 6)
    assert math.isclose(swing(3.5), 3 + 2 / 3)
    assert math.isclose(swing(-0.5), -1 / 3)  # pickups before beat 0


def test_major_song_goes_dorian_by_default():
    assert resolve_mode("auto", True) == "dorian"
    assert resolve_mode("auto", False) == "aeolian"
    f = pitch_mapper(0, True, "dorian")  # C major -> C Dorian
    assert f(64) == 63  # E -> Eb
    assert f(71) == 70  # B -> Bb
    assert f(69) == 69  # A stays (Dorian keeps the major sixth)
    assert f(67) == 67
    g = pitch_mapper(7, True, "aeolian")  # G major -> G minor
    assert [g(p) for p in (71, 76, 78)] == [70, 75, 77]


def test_beat_grid_round_trip():
    grid = BeatGrid([0.5, 1.0, 1.5, 2.1, 2.6])
    for t in (0.1, 0.5, 0.75, 2.0, 3.5):
        assert math.isclose(grid.to_seconds(grid.to_beats(t)), t, abs_tol=1e-9)
    assert grid.to_beats(0.0) < 0  # extrapolates before the first beat


def test_third_below_stays_in_mode():
    dorian = SCALES["dorian"]
    assert third_below(67, 0, dorian) == 63  # G -> Eb
    assert third_below(62, 0, dorian) == 58  # D -> Bb
    assert third_below(60, 0, dorian) == 57  # C -> A


def test_repeated_lines_go_to_the_crew():
    lines = [LyricLine(t, 0, 0) for t in ["verse one here", "chorus line yes", "verse two other", "chorus line yes"]]
    assert line_roles(lines) == ["call", "response", "call", "response"]
    sheet = shanty_lyric_sheet(lines, line_roles(lines))
    assert "SHANTYMAN: verse one here" in sheet and "CREW:      chorus line yes" in sheet


def test_lrc_and_plain_lyrics(tmp_path):
    lrc = tmp_path / "a.lrc"
    lrc.write_text("[ar:Someone]\n[00:01.00]hello there\n[00:03.50]second line\n")
    lines = read_lyrics_file(lrc, 10.0)
    assert [ln.text for ln in lines] == ["hello there", "second line"]
    assert lines[0].start == 1.0 and lines[0].end == 3.5 and lines[0].estimated
    txt = tmp_path / "b.txt"
    txt.write_text("one\ntwo\n")
    assert [ln.start for ln in read_lyrics_file(txt, 10.0)] == [0.0, 5.0]


def test_source_helpers():
    assert is_url("https://www.youtube.com/watch?v=abcdefghijk")
    assert not is_url("song.mp3")
    assert slug_for("https://www.youtube.com/watch?v=abcdefghijk&t=3") == "abcdefghijk"
    assert slug_for("https://youtu.be/abcdefghijk") == "abcdefghijk"
    assert slug_for("/tmp/My Song.mp3") == "My-Song"
