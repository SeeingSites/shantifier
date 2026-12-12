"""The shanty sound: syllable melody, band layout, crew percussion, mix, Kokoro helpers.

None of these need the Kokoro model or a soundfont.
"""

import numpy as np
import soundfile as sf

from shantifier.arrange import ArrangeOptions, Hit, bar_sections, build_arrangement
from shantifier.lyrics import read_lyrics_file
from shantifier.types import LyricLine, Note, Phrase, ScoreNote, Shanty, Word


def _plan(style="6/8"):
    bpb = 2 if style == "6/8" else 4
    sub = 3 if style == "6/8" else 2
    # intro: 2 bars; call: bars 2-3; response: bars 4-5; outro: 2 bars
    melody, phrases = [], []
    for idx, (role, bar0) in enumerate([("call", 2), ("response", 4)]):
        phrases.append(Phrase(idx, bar0 * bpb, (bar0 + 2) * bpb, role, text=f"line {idx}"))
        for k in range(2 * bpb):
            melody.append(ScoreNote(beat=bar0 * bpb + k, length=1.0, pitch=60 + k % 5, velocity=90, phrase=idx, word="la"))
    total = 8 * bpb
    chords = [(b * bpb, [36, 48, 52, 55]) for b in range(8)]
    return Shanty(style, "dorian", 0, 112.0, bpb, sub, 2 * bpb, melody, phrases, chords, float(total))


def test_bar_sections_follow_the_phrases():
    assert bar_sections(_plan()) == ["intro", "intro", "call", "call", "response", "response", "outro", "outro"]


def test_arrangement_is_a_shanty_band_with_stomps_and_claps():
    plan = _plan()
    arr = build_arrangement(plan, ArrangeOptions(vocals_present=True, humanize=False))
    names = {i.name for i in arr.midi.instruments}
    assert {"Squeezebox (chords)", "Fiddle", "Double bass", "Tambourine", "Squeezebox (drone)"} <= names
    spb = 60 / plan.bpm
    stomps = [h.time for h in arr.hits if h.kind == "stomp"]
    claps = [h.time for h in arr.hits if h.kind == "clap" and h.time < 12 * spb - 0.01]  # outro aside
    # Stomps from the first beat; claps on the second beat of each 6/8 bar once the crew is in.
    assert min(stomps) == 0.0
    assert claps and all(abs((t / spb) % 2 - 1) < 1e-6 for t in claps)
    resp_start = 8 * spb
    assert any(t >= resp_start for t in claps)
    # With singers, the fiddle stays off the shantyman's notes (it only answers after the line).
    fiddle = next(i for i in arr.midi.instruments if i.name == "Fiddle")
    call_span = (4 * spb, 8 * spb - 0.01)
    assert not [n for n in fiddle.notes if call_span[0] <= n.start < call_span[1] - 0.6]
    # The squeezebox chords land on the off-eighths in the crew lines (oom-pah).
    chords = next(i for i in arr.midi.instruments if i.name == "Squeezebox (chords)")
    resp = [n.start for n in chords.notes if 8 * spb <= n.start < 12 * spb]
    assert resp and all(round(((t / spb) % 1) * 3) in (1, 2) for t in resp)
    # The jig keeps going under the shantyman: bodhran DUM-da-da and light stabs.
    drum = [h.time / spb for h in arr.hits if h.kind in ("bodhran", "tip") and 4 * spb <= h.time < 8 * spb]
    assert sorted({round((b % 1) * 3) for b in drum}) == [0, 1, 2]
    call_stabs = [n for n in chords.notes if 4 * spb <= n.start < 8 * spb]
    assert call_stabs and max(n.velocity for n in call_stabs) < 70


def test_instrumental_arrangement_gives_the_tune_to_fiddle_and_crew():
    arr = build_arrangement(_plan("4/4"), ArrangeOptions(vocals_present=False, humanize=False))
    names = {i.name for i in arr.midi.instruments}
    assert "Crew (aahs)" in names and "Fiddle" in names
    kinds = {h.kind for h in arr.hits}
    assert kinds == {"stomp", "clap", "bodhran", "tip"}


def test_crew_percussion_renders_hits(tmp_path):
    from shantifier.percussion import render_hits

    out = render_hits([Hit(0.5, "stomp"), Hit(1.0, "clap"), Hit(1.5, "stomp", 1.2, 7)], 2.0, tmp_path / "p.wav", sr=22050)
    y, sr = sf.read(out)
    assert y.shape[1] == 2 and sr == 22050
    env = np.abs(y).mean(1)
    assert env[: int(0.45 * sr)].max() < 1e-4  # silent before the first stomp
    assert env[int(0.5 * sr) : int(0.6 * sr)].max() > 0.05
    # A clap is brighter than a stomp.
    def centroid(seg):
        spec = np.abs(np.fft.rfft(seg.mean(1)))
        f = np.fft.rfftfreq(len(seg), 1 / sr)
        return (spec * f).sum() / spec.sum()
    assert centroid(y[int(1.0 * sr) : int(1.1 * sr)]) > 2 * centroid(y[int(0.5 * sr) : int(0.6 * sr)])


def test_mix_puts_band_percussion_and_vocals_together(tmp_path):
    from shantifier.render import mix

    sr = 22050
    t = np.arange(sr * 3) / sr
    sf.write(tmp_path / "band.wav", 0.2 * np.sin(2 * np.pi * 220 * t), sr)
    sf.write(tmp_path / "voc.wav", 0.05 * np.sin(2 * np.pi * 330 * t), sr)
    sf.write(tmp_path / "perc.wav", np.zeros((len(t), 2)), sr)
    out = mix(tmp_path / "band.wav", tmp_path / "voc.wav", tmp_path / "out.wav", perc_wav=tmp_path / "perc.wav")
    y, _ = sf.read(out)
    assert y.shape[1] == 2 and 0.8 < np.abs(y).max() <= 0.9
    spec = np.abs(np.fft.rfft(y[: 2 * sr, 0]))
    f = np.fft.rfftfreq(2 * sr, 1 / sr)
    # The (quiet) vocal comes up to sit in front of the band.
    assert spec[np.argmin(abs(f - 330))] > 0.8 * spec[np.argmin(abs(f - 220))]


def test_syllable_notes_give_every_syllable_a_note():
    from shantifier.transform import syllable_notes

    notes = [Note(0.0, 0.9, 60), Note(1.0, 2.0, 64)]  # pitch tracking merged the quick syllables
    words = [Word("haul", 0.0, 0.3), Word("away", 0.3, 0.7), Word("we", 0.7, 0.9), Word("go", 1.0, 2.0)]
    line = LyricLine("haul away we go", 0.0, 2.0, words)
    out = syllable_notes(notes, [line])
    assert len(out) == 5  # haul-a-way-we-go
    assert [n.pitch for n in out] == [60, 60, 60, 60, 64]
    # Line-timed (estimated) words leave the pitch-tracked notes alone.
    est = LyricLine("away we go", 0.0, 2.0, [Word("away", 0.0, 0.6)], estimated=True)
    assert syllable_notes(notes, [est]) == notes


def test_enhanced_lrc_word_stamps(tmp_path):
    f = tmp_path / "l.lrc"
    f.write_text("[00:01.00]<00:01.00>Haul <00:01.50>away <00:02.20>joe <00:03.00>\n")
    (line,) = read_lyrics_file(f, 10.0)
    assert not line.estimated
    assert [(w.text, w.start) for w in line.words] == [("Haul", 1.0), ("away", 1.5), ("joe", 2.2)]
    assert line.words[-1].end == 3.0


def test_kokoro_syllables_and_timeline():
    from shantifier.vocals.diffsinger import Segment, SyllableSpan
    from shantifier.vocals.ds_text import Syllable
    from shantifier.vocals.kokoro import KokoroSinger, syllabify_ipa

    sy = syllabify_ipa("ɐwˈeɪ")
    assert [s.vowel for s in sy] == ["ɐ", "eɪ"] and sy[1].onset == ["ˈ", "w"]
    assert [s.vowel for s in syllabify_ipa("sˈeɪlɚ")] == ["eɪ", "ɚ"]
    seg = Segment(
        "call",
        spans=[
            SyllableSpan(Syllable(["h"], "eɪ", []), 1.0, 1.5, True),
            SyllableSpan(Syllable(["h"], "oʊ", []), 1.5, 2.5, True),
        ],
    )
    groups = [
        {"pre": [("h", "onset")], "nuc": [("e", "vowel"), ("ɪ", "glide")], "coda": []},
        {"pre": [(" ", "space"), ("h", "onset")], "nuc": [("o", "vowel"), ("ʊ", "glide")], "coda": []},
    ]
    nat = np.full(7, 0.08)
    ends, t0 = KokoroSinger._timeline(seg, groups, nat)
    assert len(ends) == 7 and all(b >= a for a, b in zip(ends, ends[1:]))
    # Each vowel starts on its note: the token before each vowel ends at the beat.
    assert abs(ends[0] - 1.0) < 0.03 and abs(ends[4] - 1.5) < 0.03
    assert abs(ends[-1] - 2.5) < 1e-6 and t0 < 1.0


def test_auto_vocals_fall_back_to_instrumental_without_the_model(monkeypatch, tmp_path):
    from shantifier import vocals

    monkeypatch.setenv("SHANTIFIER_KOKORO", str(tmp_path / "nothing"))
    assert vocals.default_backend_name() == "none"
    assert vocals.get_backend("auto").name == "none"
    (tmp_path / "k").mkdir()
    for f in ("voices-v1.0.bin", "kokoro-v1.0.onnx"):
        (tmp_path / "k" / f).write_bytes(b"x")
    monkeypatch.setenv("SHANTIFIER_KOKORO", str(tmp_path / "k"))
    assert vocals.default_backend_name() == "kokoro"


def test_short_hook_still_gives_the_crew_verse_answers():
    from shantifier.lyrics import line_roles

    texts = ["first verse line", "second one here", "third goes on", "fourth of them", "fifth line now", "sixth is last"]
    lines = [LyricLine(t, 0, 0) for t in texts + ["what do you want from me", "what do you want from me"]]
    assert line_roles(lines) == ["call", "response"] * 3 + ["response", "response"]
