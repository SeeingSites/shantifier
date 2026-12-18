import math

import numpy as np
import pytest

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


def test_auto_mode_keeps_the_songs_tune():
    from shantifier.types import Note

    # A major tune that hardly touches its seventh goes Mixolydian (only the
    # chords change); one that leans on it keeps its major scale; minor stays
    # natural minor.
    plain = [Note(k, k + 1, p) for k, p in enumerate([60, 62, 64, 65, 67, 64, 62, 60] * 3)]
    leading = plain + [Note(30 + k, 31 + k, 71) for k in range(4)]
    assert resolve_mode("auto", True, plain, 0) == "mixolydian"
    assert resolve_mode("auto", True, leading, 0) == "keep"
    assert resolve_mode("auto", False) == "aeolian"
    assert resolve_mode("dorian", True) == "dorian"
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


def test_whisper_output_is_parsed_and_long_segments_split(monkeypatch, tmp_path):
    """Exercise our side of faster-whisper without downloading a model."""
    import sys
    import types

    from shantifier import lyrics

    W = types.SimpleNamespace

    def words(text, t0, step):
        return [W(word=" " + w, start=t0 + i * step, end=t0 + i * step + step * 0.8) for i, w in enumerate(text.split())]

    long_words = words("we sail at dawn and the wind is high", 0.0, 0.3) + words(
        "and the girls all wave goodbye", 3.2, 0.3
    )
    segs = [W(text=" we sail at dawn and the wind is high and the girls all wave goodbye", start=0.0, end=5.0, words=long_words)]

    class FakeModel:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, path, **kw):
            assert kw["word_timestamps"] is True
            return iter(segs), W(language="en")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    import numpy as np
    import soundfile as sf

    sf.write(tmp_path / "v.wav", np.zeros(16000, dtype=np.float32), 16000)
    lines = lyrics.transcribe(tmp_path / "v.wav")
    assert [ln.text for ln in lines] == ["we sail at dawn and the wind is high", "and the girls all wave goodbye"]
    assert not lines[0].estimated and lines[1].words[0].start == 3.2


def test_timed_words_land_on_their_notes():
    from shantifier.transform import assign_words, split_phrases
    from shantifier.types import ScoreNote, Word

    notes = [ScoreNote(beat=i / 3, length=1 / 3, pitch=60, velocity=90, phrase=0, src_start=i * 0.3, src_end=i * 0.3 + 0.25) for i in range(5)]
    line = LyricLine("hey ho away", 0.0, 1.5, [Word("hey", 0.0, 0.25), Word("ho", 0.3, 0.85), Word("away", 0.9, 1.45)])
    phrases = split_phrases(notes, [line], 1 / 3)
    assign_words(notes, [line], phrases)
    assert [n.word for n in notes] == ["hey", "ho", "", "away", ""]


def test_youtube_download_uses_yt_dlp(monkeypatch, tmp_path):
    import sys
    import types

    from shantifier import download

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=True):
            assert self.opts["noplaylist"] and self.opts["format"].startswith("bestaudio")
            (tmp_path / "download.webm").write_bytes(b"x")
            return {"title": "Some Song", "ext": "webm"}

        def prepare_filename(self, info):
            return str(tmp_path / "download.webm")

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    path = download._download("https://www.youtube.com/watch?v=abcdefghijk", tmp_path)
    assert path.name == "download.webm"
    assert (tmp_path / "title.txt").read_text().strip() == "Some Song"


def test_lyrics_cache_follows_whisper_settings(monkeypatch, tmp_path):
    """A different Whisper model or language transcribes again instead of reusing old lyrics."""
    from shantifier import pipeline

    calls = []

    def fake_transcribe(path, model, language):
        calls.append((model, language))
        return [LyricLine("haul away", 0.0, 1.0)]

    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)

    def lyrics(**kw):
        opts = pipeline.PipelineOptions(source="x", **kw)
        return pipeline._lyrics(opts, tmp_path, tmp_path / "vocals.wav", 10.0, False)

    assert [ln.text for ln in lyrics()] == ["haul away"]
    lyrics()
    assert calls == [("large-v3-turbo", None)]
    lyrics(whisper_model="medium")
    lyrics(whisper_model="medium", language="en")
    lyrics(whisper_model="medium", language="en")
    assert calls == [("large-v3-turbo", None), ("medium", None), ("medium", "en")]


def test_world_puts_a_drifting_vowel_back_on_its_note():
    pytest.importorskip("pyworld")
    import warnings

    from shantifier.vocals.kokoro import repitch

    sr = 24000
    t = np.arange(int(0.8 * sr)) / sr
    # A buzzy "vowel" that sags from 120 Hz to 105 Hz, as Kokoro's do.
    hz = np.linspace(120, 105, len(t))
    phase = 2 * np.pi * np.cumsum(hz) / sr
    x = sum(np.sin(k * phase) / k for k in range(1, 20)) * 0.1
    frames = 64
    want = np.full(frames, 130.8)  # C3
    sung = np.ones(frames, dtype=bool)
    y = repitch(x.astype(np.float32), want, sung, sr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pyworld as pw
    f, _ = pw.harvest(y.astype(np.float64), sr, frame_period=10)
    mid = f[10:-10]
    assert np.median(np.abs(1200 * np.log2(mid[mid > 0] / 130.8))) < 25
    assert len(y) == len(x)


def test_soulx_score_holds_words_and_rests():
    from shantifier.vocals.soulx import arpabet, meta_for, score_items

    notes = [(1.0, 1.5, 57, "rolling"), (1.5, 2.0, 59, ""), (2.5, 3.0, 60, "home")]
    items = score_items(notes, 0.5, arpabet)
    meta = meta_for(items, 0.5, 3.0)
    assert meta["phoneme"].split() == ["<SP>", "en_R-OW1-L-IH0-NG", "en_R-OW1-L-IH0-NG", "<SP>", "en_HH-OW1-M"]
    assert meta["note_type"].split() == ["1", "2", "3", "1", "2"]
    assert meta["note_pitch"].split() == ["0", "57", "59", "0", "60"]
    assert abs(sum(float(x) for x in meta["duration"].split()) - 2.5) < 1e-6


def test_soulx_human_pitch_moves_like_a_singer():
    import numpy as np

    from shantifier.vocals import soulx as S

    items = [S.Item("<SP>", 0.2, 0, 1), S.Item("en_W-EY1", 0.4, 50, 2), S.Item("en_HH-EY1", 1.2, 53, 2), S.Item("<SP>", 0.3, 0, 1)]
    n = int(sum(i.dur for i in items) * 50)
    f = S.human_f0(items, np.zeros(n), np.random.default_rng(0))
    assert len(f) == n
    assert np.all(f[:9] == 0) and np.all(f[-14:] == 0)  # rests stay unvoiced
    midi = 12 * np.log2(f[f > 0] / 440) + 69
    held = 12 * np.log2(f[45:75] / 440) + 69  # the middle of the long "hey"
    assert abs(np.median(held) - 53) < 0.3  # on the note
    assert np.std(held) > 0.08  # but not dead level: vibrato and drift
    assert midi[0] < 50  # scoops up into the line


def test_soulx_human_pitch_stops_on_unvoiced_consonants():
    import numpy as np

    from shantifier.vocals import soulx as S

    items = [S.Item("<SP>", 0.2, 0, 1), S.Item("en_S-K-IH1-P", 0.4, 50, 2), S.Item("<SP>", 0.2, 0, 1)]
    f = S.human_f0(items, np.zeros(40), np.random.default_rng(0))
    note = f[10:30]
    assert np.all(note[:3] == 0)  # s, k
    assert note[-1] == 0  # p
    assert np.all(note[6:14] > 0)  # the vowel is sung


def test_soulx_spoken_lines_let_go_of_long_notes_without_vibrato():
    import numpy as np

    from shantifier.vocals import soulx as S

    items = [S.Item("<SP>", 0.2, 0, 1), S.Item("en_OW1", 0.6, 50, 2), S.Item("en_OW1", 0.6, 55, 3), S.Item("en_N-OW1", 0.5, 57, 2), S.Item("<SP>", 0.2, 0, 1)]
    short = S.held_short(items, 0.45)
    assert abs(sum(i.dur for i in short) - sum(i.dur for i in items)) < 1e-9  # same length, so it stays in time
    assert [i.kind for i in short] == [1, 2, 1, 2, 1]
    assert short[1].dur == 0.45 and short[3].dur == 0.45
    # the tune's leap is squeezed toward speech, and the line drifts down
    starts = np.concatenate([[0.0], np.cumsum([i.dur for i in items])])
    said = S._spoken_pitch(items, starts, 0.6)
    assert said[2] - said[1] < 55 - 50
    assert said[3] < 57
    f = S.human_f0(short, np.zeros(110), np.random.default_rng(0), S.SPOKEN_LEAD)
    sung = S.human_f0(items, np.zeros(110), np.random.default_rng(0), S.LEAD_STYLE)
    assert (f > 0).sum() < (sung > 0).sum()  # words let go, not held


def test_soulx_spoken_voices_are_all_written_down():
    from shantifier.vocals import soulx as S

    spoken = S.vocalset_spec()["spoken"]
    assert S.VOCALSET_LEAD in spoken
    assert all(v in spoken for v in S.VOCALSET_SPOKEN_CREW)
    assert all(len(s["sha256"]) == 64 and s["items"] for s in spoken.values())


def test_room_reverb_waits_for_its_predelay():
    import numpy as np

    from shantifier.render import room_reverb

    x = np.zeros((48000, 2), dtype=np.float32)
    x[0] = 1.0
    y = room_reverb(x, 48000, seconds=2.4, seed=5, predelay=0.035)
    assert np.abs(y[: int(0.034 * 48000)]).max() < 1e-6
    assert np.abs(y[int(0.04 * 48000) :]).max() > 0


def test_steady_cadence_puts_a_line_on_an_even_pulse_and_keeps_where_it_starts():
    from types import SimpleNamespace as N

    from shantifier.vocals.soulx import steady_cadence

    pushed = [N(beat=b, length=ln) for b, ln in [(4.0, 1.0), (5.0, 0.5), (5.5, 1.0), (6.5, 0.75), (7.25, 1.0)]]
    nxt = [N(beat=16.0, length=1.0), N(beat=17.0, length=1.0)]
    line, last = steady_cadence([pushed, nxt], sub=2)
    beats = [b for b, _ in line]
    assert beats[0] == 4.0 and last[0][0] == 16.0  # lines start where they did
    gaps = {round(b - a, 6) for a, b in zip(beats, beats[1:])}
    assert len(gaps) == 1  # one even pulse through the line
    # a 6/8 line keeps its long-short swing
    sw, _ = steady_cadence([[N(beat=b, length=0.3) for b in (0.0, 0.6, 1.1, 1.7)], nxt], sub=3)
    assert [round(b, 3) for b, _ in sw] == [0.0, 0.667, 1.0, 1.667]
    # a line too long for its room goes to a faster pulse rather than running on
    crowded, _ = steady_cadence([[N(beat=0.0 + 0.5 * i, length=0.5) for i in range(8)], [N(beat=5.0, length=1.0)]], sub=2)
    assert crowded[-1][0] + 0.5 <= 4.5 + 1e-6


def test_whisper_contractions_split_in_two_are_joined():
    from shantifier.lyrics import _CONTRACTION_GAP, join_contractions
    from shantifier.types import Word

    words = [Word("Y", 0, 1), Word("'all're", 1, 2), Word("'cause", 2, 3), Word("we", 3, 4), Word("'re", 4, 5)]
    assert [w.text for w in join_contractions(words)] == ["Y'all're", "'cause", "we're"]
    assert _CONTRACTION_GAP.sub(r"\1'", "Y 'all're gonna, 'cause we 're here") == "Y'all're gonna, 'cause we're here"


def test_wordy_lines_may_take_a_sixteenth_a_syllable():
    from shantifier.form import _syllables_per_step, _tidy
    from shantifier.types import ScoreNote

    # eight syllables sung in two beats: four an eighth's worth of time
    line = [ScoreNote(beat=0.25 * i, length=0.25, pitch=60, velocity=80, phrase=0, word=w)
            for i, w in enumerate("we got kids here who can't write and".split())]
    assert _syllables_per_step({0: line}, 0.5) > 0.8
    slow = _tidy(line, 4, 0.5, 2.0)
    fast = _tidy(line, 4, 0.5, 2.0, syl_step=0.25)
    end = lambda ns: max(n.beat + n.length for n in ns)  # noqa: E731
    assert end(fast) < end(slow)
    assert end(fast) <= 2.0 + 1e-6


def test_the_chant_matches_the_singers_by_default_or_women_or_men_on_request():
    from shantifier.cli import build_parser
    from shantifier.vocals.speakchant import VOICE_SETS

    assert VOICE_SETS["women"]["lead"].startswith(("af_", "bf_"))
    assert all(v[1] == "m" for v in [VOICE_SETS["men"]["lead"], *VOICE_SETS["men"]["crew"]])
    assert build_parser().parse_args(["x.wav"]).voices == "auto"
    assert build_parser().parse_args(["x.wav", "--voices", "men"]).voices == "men"


def test_a_duet_gets_a_man_and_a_woman_each_in_their_range():
    from shantifier.vocals.speakchant import PALETTE, cast, speaking_pitch

    low_man = [{"hz": 110.0, "female": 0.02, "voice": "male"}] * 6
    assert cast(low_man)["lead"] == {"male": "am_onyx"}
    assert all(c in PALETTE["male"] for c in cast(low_man)["crew"])
    duet = [{"hz": 225.0, "female": 0.01, "voice": "male"}] * 6 + [{"hz": 520.0, "female": 0.95, "voice": "female"}] * 3
    c = cast(duet)
    assert c["main"] == "male" and c["by_line"][7] == "female"
    assert c["lead"]["male"] in PALETTE["male"] and c["lead"]["female"] in PALETTE["female"]
    # a higher singer gets a higher voice
    assert PALETTE["male"][c["lead"]["male"]] > PALETTE["male"]["am_onyx"]
    assert sum(v in PALETTE["female"] for v in c["crew"]) == 1 and len(c["crew"]) == 3
    assert speaking_pitch(100, "male") == 90 and abs(speaking_pitch(700, "female") - 221) < 1e-6
    assert cast([]) is None


def test_a_few_stray_lines_go_with_the_main_singer():
    from shantifier.singers import LineSinger, smooth

    lines = [LineSinger(250.0, 0.02, "male") for _ in range(9)] + [LineSinger(275.0, 0.88, "female")]
    smooth(lines, [3.0] * 10)
    assert all(s.voice == "male" for s in lines)
    duet = [LineSinger(220.0, 0.01, "male") for _ in range(6)] + [LineSinger(520.0, 0.95, "female") for _ in range(3)]
    smooth(duet, [3.0] * 9)
    assert [s.voice for s in duet].count("female") == 3


def test_the_words_drift_a_little_off_the_beat():
    import numpy as np

    from shantifier.vocals.speakchant import loosen

    rng = np.random.default_rng(1)
    assert not loosen(rng, 8, 0.0).any()
    off = np.concatenate([loosen(rng, 8, 1.0) for _ in range(50)])
    assert off.std() > 0.01 and np.abs(off).max() <= 0.06


def test_the_chant_keeps_the_songs_tempo_and_bars_on_one_steady_pulse():
    from shantifier.chant import build_chant
    from shantifier.transform import TransformOptions
    from shantifier.types import Analysis, LyricLine, Word

    def line(text, start, end):
        ws = text.split()
        step = (end - start) / len(ws)
        return LyricLine(text, start, end, [Word(w, start + i * step, start + (i + 1) * step) for i, w in enumerate(ws)])

    beats = [0.6 * k for k in range(60)]  # 100 BPM, downbeat on the first beat
    a = Analysis(44100, 36.0, 100.0, beats, 0, 9, False, 0.5, 0.0, [], [], 4)
    lines = [
        line("way hey and up she rises", 2.45, 4.6),  # about bar 2 (beat 4.08)
        line("early in the morning", 7.3, 9.0),  # about bar 4, beat 0.17
        line("what shall we do with the drunken sailor", 12.0, 14.5),  # bar 6
    ]
    s = build_chant(a, lines, TransformOptions())
    assert s.bpm == 100.0 and s.beats_per_bar == 4 and s.cadenced
    starts = [p.start_beat for p in s.phrases]
    # each line on a bar or half bar, the same distance apart as in the song
    assert all(b % 2 == 0 for b in starts)
    assert [round((b - starts[0]) / 4) for b in starts] == [0, 2, 4]
    # one steady pulse: every syllable but each line's last a slot apart
    gaps = {round(b.beat - a_.beat, 3) for a_, b in zip(s.melody, s.melody[1:]) if a_.phrase == b.phrase}
    assert len(gaps) == 1
    assert [n.word for n in s.melody if n.word][:3] == ["way", "hey", "and"]


def test_every_layout_can_still_be_picked():
    from shantifier.cli import build_parser
    from shantifier.transform import TransformOptions

    assert TransformOptions().keeps_bars()
    assert not TransformOptions(layout="form").keeps_bars()
    assert not TransformOptions(style="6/8").keeps_bars() and not TransformOptions(band="jig").keeps_bars()
    assert TransformOptions(style="6/8", layout="bars").keeps_bars()
    assert build_parser().parse_args(["x.wav", "--layout", "form"]).layout == "form"
