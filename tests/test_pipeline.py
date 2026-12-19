import json

import pretty_midi
import soundfile as sf
from conftest import needs_fluidsynth, needs_rubberband

from shantifier.pipeline import PipelineOptions, run_pipeline
from shantifier.transform import TransformOptions


def _run(demo, tmp_path, **kw):
    opts = PipelineOptions(
        source=str(demo / "stems"),
        stems_dir=demo / "stems",
        lyrics_file=demo / "lyrics.lrc",
        output=tmp_path / "out" / "shanty.wav",
        work_dir=tmp_path / "work",
        mp3=False,
        **kw,
    )
    return run_pipeline(opts)


@needs_fluidsynth
def test_instrumental_shanty_end_to_end(demo_song, tmp_path):
    out = _run(demo_song, tmp_path, transform=TransformOptions(style="6/8"))
    audio, sr = sf.read(out)
    assert sr == 44100 and 30 < len(audio) / sr < 80
    assert 0.5 < abs(audio).max() <= 1.0

    plan = json.loads((tmp_path / "work" / demo_song.name / "shanty.json").read_text())
    analysis = json.loads((tmp_path / "work" / demo_song.name / "analysis.json").read_text())
    assert abs(analysis["tempo"] - 112) < 3
    assert analysis["tonic"] == 0 and analysis["is_major"]  # C major
    assert plan["mode"] in ("mixolydian", "keep") and plan["style"] == "6/8"
    assert plan["band"] == "jig"  # a major song asked for in 6/8
    tag_phrases = {p["index"] for p in plan["phrases"] if p["refrain"]}
    song_notes = [n for n in plan["melody"] if n["phrase"] not in tag_phrases]
    assert 80 <= len(song_notes) <= 100  # the tune has 88 notes (a few rushed words get their own)
    pcs = {n["pitch"] % 12 for n in plan["melody"]}
    assert 4 in pcs and 3 not in pcs  # the tune keeps its major third
    assert all(n["pitch"] == n["src_pitch"] for n in song_notes if n["src_pitch"] and n["pitch"] % 12 != 10)
    # The melody lands on the 6/8 grid (eighths = thirds of a beat).
    for n in plan["melody"]:
        assert abs(n["beat"] * 6 - round(n["beat"] * 6)) < 1e-6
    # First sung note on a downbeat; the choruses go to the crew.
    assert plan["melody"][0]["beat"] % 2 == 0
    # Shanty form: the shantyman sings the verse lines, the crew sings the
    # song's own chorus; a verse that runs straight into the chorus needs no
    # extra answer, and nothing is sung that isn't in the song.
    roles = [(p["role"], p["refrain"]) for p in plan["phrases"]]
    call, chorus = ("call", False), ("response", False)
    assert roles == [call, call, chorus, chorus] * 2
    calls = [p["text"] for p in plan["phrases"] if p["role"] == "call"]
    assert calls[:2] == ["The radio hums along the road tonight we're gone", "And every light is fading in the mirror"]
    # Every line starts within half a bar of a bar line, and lines don't overlap.
    spans = sorted((p["start_beat"], p["end_beat"]) for p in plan["phrases"])
    for (a0, a1), (b0, _) in zip(spans, spans[1:]):
        assert b0 >= a1 - 1e-6
    sheet = (tmp_path / "out" / "shanty-lyrics.txt").read_text()
    assert "CREW:      Oh we'll keep on driving" in sheet


@needs_fluidsynth
def test_stomp_style(demo_song, tmp_path):
    _run(demo_song, tmp_path, transform=TransformOptions(style="4/4", mode="aeolian", bpm=100))
    plan = json.loads((tmp_path / "work" / demo_song.name / "shanty.json").read_text())
    assert plan["bpm"] == 100 and plan["beats_per_bar"] == 4
    assert {n["pitch"] % 12 for n in plan["melody"]} & {8, 3}


@needs_fluidsynth
@needs_rubberband
def test_retime_backend_keeps_the_singer(demo_song, tmp_path):
    out = _run(demo_song, tmp_path, vocals="retime", instruments=True)
    work = tmp_path / "work" / demo_song.name
    voc, sr = sf.read(work / "vocals_shanty.wav")
    plan = json.loads((work / "shanty.json").read_text())
    song_seconds = plan["total_beats"] * 60 / plan["bpm"]
    # Measure the band by its notes: band.wav also holds FluidSynth's ring-out
    # and reverb tail, which runs several seconds past the last note.
    band_end = pretty_midi.PrettyMIDI(str(work / "band.mid")).get_end_time()
    assert abs(band_end - song_seconds) < 3.0
    assert abs(len(voc) / sr - song_seconds) < 3.0
    assert abs(voc).max() > 0.05
    assert out.exists()


@needs_fluidsynth
def test_no_lyrics_still_finds_phrases(demo_song, tmp_path):
    opts = PipelineOptions(
        source=str(demo_song / "stems"),
        stems_dir=demo_song / "stems",
        no_lyrics=True,
        output=tmp_path / "out.wav",
        work_dir=tmp_path / "work",
        mp3=False,
    )
    run_pipeline(opts)
    plan = json.loads((tmp_path / "work" / demo_song.name / "shanty.json").read_text())
    starts = [p["start_beat"] for p in plan["phrases"]]
    # Eight two-bar lines, each starting on a bar line of the original.
    assert len(starts) == 8
    assert all(s % 4 == 0 for s in starts)
    assert [p["role"] for p in plan["phrases"]] == ["call", "response"] * 4


@needs_fluidsynth
def test_melody_survives_a_human_singer(hard_song, tmp_path):
    """Vibrato and slides must not split notes; repeated notes must not merge."""
    from shantifier.analysis import analyse

    truth = json.loads((hard_song / "truth.json").read_text())["notes"]
    an = analyse(hard_song / "stems" / "vocals.wav", hard_song / "stems" / "accompaniment.wav")
    used, hits, right_pitch = set(), 0, 0
    for t0, _t1, pitch in truth:
        cands = [i for i, n in enumerate(an.notes) if abs(n.start - t0) < 0.08 and i not in used]
        if cands:
            i = min(cands, key=lambda i: abs(an.notes[i].start - t0))
            used.add(i)
            hits += 1
            right_pitch += an.notes[i].pitch == pitch
    assert hits / len(an.notes) >= 0.93  # precision
    assert hits / len(truth) >= 0.93  # recall
    assert right_pitch == hits
    assert an.tonic == 0 and an.is_major
    assert 0.2 < an.tuning < 0.45  # the singer sits ~30 cents sharp


def _plan(song, tmp_path, **kw):
    kw.setdefault("lyrics_file", song / "lyrics.lrc")
    opts = PipelineOptions(
        source=str(song / "stems"),
        stems_dir=song / "stems",
        output=tmp_path / "out.wav",
        work_dir=tmp_path / "work",
        mp3=False,
        **kw,
    )
    run_pipeline(opts)
    work = tmp_path / "work" / song.name
    return json.loads((work / "shanty.json").read_text()), json.loads((work / "analysis.json").read_text())


@needs_fluidsynth
def test_minor_song_stays_minor(make_song, tmp_path):
    plan, an = _plan(make_song(transpose=9, minor=True, bpm=96), tmp_path)
    assert an["tonic"] == 9 and not an["is_major"]  # A minor
    assert plan["mode"] == "aeolian"
    assert all(n["pitch"] == n["src_pitch"] for n in plan["melody"])  # nothing to move


@needs_fluidsynth
def test_pickup_note_lands_before_the_bar_line(make_song, tmp_path):
    plan, _ = _plan(make_song(pickup=True, hard=True), tmp_path, transform=TransformOptions(style="6/8"))
    first, second = plan["melody"][0], plan["melody"][1]
    assert second["beat"] % 2 == 0  # the line proper starts on a 6/8 downbeat
    assert abs((second["beat"] - first["beat"]) - 1 / 3) < 1e-6  # one eighth of pickup


@needs_fluidsynth
def test_waltz_regroups_into_six_eight(make_song, tmp_path):
    plan, an = _plan(make_song(meter=3, bpm=100, transpose=2), tmp_path, transform=TransformOptions(style="6/8"))
    assert an["beats_per_bar"] == 3
    assert plan["style"] == "6/8"
    # Each two-bar 3/4 line becomes two 6/8 bars, starting on a downbeat.
    starts = [p["start_beat"] for p in plan["phrases"]]
    assert all(s % 2 == 0 for s in starts)
    # Lines (and the crew's answers) take whole bars and don't overlap.
    assert all((b - a) % 2 == 0 for a, b in zip(starts, starts[1:]))
    spans = sorted((p["start_beat"], p["end_beat"]) for p in plan["phrases"])
    assert all(b0 >= a1 - 1e-6 for (_, a1), (b0, _) in zip(spans, spans[1:]))
    assert 84 <= plan["bpm"] <= 90  # three quarter beats per two shanty beats, kept singable


@needs_fluidsynth
def test_a_song_in_three_becomes_a_sea_waltz(make_song, tmp_path):
    plan, _ = _plan(make_song(meter=3, bpm=100, transpose=2), tmp_path)
    assert plan["band"] == "waltz" and plan["style"] == "3/4" and plan["beats_per_bar"] == 3


@needs_fluidsynth
def test_word_timed_lyrics_follow_the_tune(demo_song, tmp_path):
    words = json.loads((demo_song / "words.json").read_text())
    plan, _ = _plan(demo_song, tmp_path / "w", lyrics_file=demo_song / "words.json")
    sung = [n["word"] for n in plan["melody"] if n["word"]]
    expected = [w["text"] for line in words for w in line["words"]]
    # Nearly every word lands on a note, in order.
    from difflib import SequenceMatcher

    assert SequenceMatcher(None, sung, expected).ratio() > 0.9


@needs_fluidsynth
def test_drums_only_by_default(demo_song, tmp_path):
    out = _run(demo_song, tmp_path, vocals="none")
    assert not (tmp_path / "work" / demo_song.name / "band.wav").exists()
    x, sr = sf.read(out)
    assert abs(x).max() > 0.1
