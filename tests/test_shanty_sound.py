"""The shanty sound: syllable melody, band layout, crew percussion, mix, Kokoro helpers.

None of these need the Kokoro model or a soundfont.
"""

import math

import numpy as np
import soundfile as sf

from shantifier.arrange import (
    SQUEEZE_LEAD,
    ArrangeOptions,
    Hit,
    bar_sections,
    build_arrangement,
)
from shantifier.band import BANDS, choose_band
from shantifier.lyrics import read_lyrics_file
from shantifier.types import LyricLine, Note, Phrase, ScoreNote, Shanty, Word


def _plan(style="6/8", band="jig", bpm=112.0, choruses=1):
    bpb = {"6/8": 2, "4/4": 4, "3/4": 3}[style]
    sub = 3 if style == "6/8" else 2
    # intro: 2 bars; then (call: 2 bars, response: 2 bars) per chorus; outro: 2 bars
    melody, phrases = [], []
    lines = [(role, 2 + 4 * c + 2 * (role == "response")) for c in range(choruses) for role in ("call", "response")]
    for idx, (role, bar0) in enumerate(lines):
        n_bars = 4 if role == "response" and choruses > 1 and idx == len(lines) - 1 else 2
        phrases.append(Phrase(idx, bar0 * bpb, (bar0 + n_bars) * bpb, role, text=f"line {idx}"))
        for k in range(n_bars * bpb):
            melody.append(ScoreNote(beat=bar0 * bpb + k, length=1.0, pitch=60 + k % 5, velocity=90, phrase=idx, word="la"))
    total = (phrases[-1].end_beat // bpb + 2) * bpb
    chords = [(b * bpb, [36, 48, 52, 55]) for b in range(int(total // bpb))]
    return Shanty(style, "dorian", 0, bpm, bpb, sub, 2 * bpb, melody, phrases, chords, float(total), band=band)


def _named(arr, prefix):
    return next(i for i in arr.midi.instruments if i.name.startswith(prefix))


def test_bar_sections_follow_the_phrases():
    assert bar_sections(_plan()) == ["intro", "intro", "call", "call", "response", "response", "outro", "outro"]


def test_each_kind_of_song_gets_its_own_band():
    # tempo, major, beats per bar, sung notes per second
    assert choose_band(101, True, 4, 4.2) == "stomp"  # wordy (a rap)
    assert choose_band(148, True, 4, 2.0) == "stomp"  # fast
    assert choose_band(129, False, 4, 2.0) == "halyard"  # brisk minor: a slow pull
    assert choose_band(148, False, 4, 2.0) == "halyard"
    assert choose_band(102, False, 4, 2.0) == "forebitter"  # minor at a walk
    assert choose_band(112, True, 4, 2.0) == "capstan"  # steady major
    assert choose_band(135, True, 4, 2.0) == "jig"  # lively major
    assert choose_band(100, True, 3, 2.0) == "waltz"
    assert set(BANDS) == {"stomp", "halyard", "forebitter", "capstan", "jig", "waltz"}


def test_the_bands_sound_different():
    plans = {
        "jig": _plan("6/8", "jig"),
        "forebitter": _plan("6/8", "forebitter"),
        "capstan": _plan("4/4", "capstan"),
        "stomp": _plan("4/4", "stomp"),
        "halyard": _plan("4/4", "halyard"),
        "waltz": _plan("3/4", "waltz"),
    }
    lineups = {}
    for name, plan in plans.items():
        arr = build_arrangement(plan, ArrangeOptions(vocals_present=True, humanize=False))
        assert arr.band == name
        assert any(h.kind == "stomp" for h in arr.hits) and any(h.kind == "clap" for h in arr.hits)
        lineups[name] = frozenset(arr.players)
    assert len(set(lineups.values())) == len(lineups)  # no two bands share a line-up
    # The pub stomp is mostly voices and stamps: a bass and at most one colour.
    assert len(lineups["stomp"]) <= 3


def test_jig_band_strums_the_lilt():
    plan = _plan()
    arr = build_arrangement(plan, ArrangeOptions(vocals_present=True, humanize=False))
    spb = 60 / plan.bpm
    stomps = [h.time for h in arr.hits if h.kind == "stomp"]
    claps = [h.time for h in arr.hits if h.kind == "clap" and h.time < 12 * spb - 0.01]  # outro aside
    # Stomps from the first beat; claps on the second beat of each 6/8 bar once the crew is in.
    assert min(stomps) == 0.0
    assert claps and all(abs((t / spb) % 2 - 1) < 1e-6 for t in claps)
    # With singers, the lead stays off the shantyman's notes (it only answers after the line).
    lead = next(i for i in arr.midi.instruments if i.program in (40, 73, 78) and "(" not in i.name)
    assert not [n for n in lead.notes if 4 * spb <= n.start < 8 * spb - 0.6]
    # With the crew, the guitar strums down on each beat (low string first)
    # and up on its last eighth; a banjo picks a roll, a string every eighth.
    # Under the shantyman either plays once a beat, out of the voice's way.
    strings = next(i for i in arr.midi.instruments if i.program in (25, 105))
    crew_on = {round((n.start / spb) * 3) % 3 for n in strings.notes if 8 * spb - 0.1 <= n.start < 12 * spb - 0.1}
    calls_on = {round((n.start / spb) * 3) % 3 for n in strings.notes if 4 * spb - 0.1 <= n.start < 8 * spb - 0.1}
    assert crew_on == ({0, 2} if strings.program == 25 else {0, 1, 2})
    assert calls_on == {0}
    beat = [n for n in strings.notes if abs(n.start - 8 * spb) < 0.1]
    assert sorted(beat, key=lambda n: n.start)[0].pitch == min(n.pitch for n in beat)
    # The accordion (or the fiddle's double stop) holds the chord with the
    # crew (no oom-pah stabs), and is out under the shantyman.
    acc = next(i for i in arr.midi.instruments if i.program in (21, 23) or i.name == "Fiddle (double stops)")
    assert all(n.end - n.start > 1.5 * spb for n in acc.notes)
    assert not [n for n in acc.notes if 4 * spb <= n.start + SQUEEZE_LEAD < 8 * spb]
    # Under the shantyman the bodhran keeps the DUM-da-da going.
    drum = [h.time / spb for h in arr.hits if h.kind in ("bodhran", "tip") and 4 * spb <= h.time < 8 * spb]
    assert sorted({round((b % 1) * 3) for b in drum}) == [0, 1, 2]
    tamb = _named(arr, "Tambourine")
    assert tamb.notes and all(abs((n.start / spb) % 1) < 0.05 or abs((n.start / spb) % 1) > 0.95 for n in tamb.notes)


def test_fast_pub_stomp_stamps_every_other_beat():
    plan = _plan("4/4", "stomp", bpm=148)
    arr = build_arrangement(plan, ArrangeOptions(vocals_present=True, humanize=False))
    spb = 60 / plan.bpm
    body = [h for h in arr.hits if h.time < 16 * spb - 0.01]
    assert {round(h.time / spb) % 4 for h in body if h.kind == "stomp"} == {0}
    assert {round(h.time / spb) % 4 for h in body if h.kind == "clap"} == {2}
    plan = _plan("4/4", "stomp", bpm=100)
    arr = build_arrangement(plan, ArrangeOptions(vocals_present=True, humanize=False))
    spb = 60 / plan.bpm
    body = [h for h in arr.hits if h.time < 16 * spb - 0.01]
    assert {round(h.time / spb) % 4 for h in body if h.kind == "stomp"} == {0, 2}
    assert {round(h.time / spb) % 4 for h in body if h.kind == "clap"} == {1, 3}


def test_halyard_crew_heaves_on_the_first_beat():
    plan = _plan("4/4", "halyard", bpm=130)
    arr = build_arrangement(plan, ArrangeOptions(vocals_present=True, humanize=False))
    spb = 60 / plan.bpm
    crew = [h for h in arr.hits if 16 * spb <= h.time < 24 * spb]
    stomps = [h for h in crew if h.kind == "stomp"]
    assert {round(h.time / spb) % 4 for h in stomps} == {0} and min(h.level for h in stomps) > 1.1
    assert {round(h.time / spb) % 4 for h in crew if h.kind == "clap"} == {2}
    # The concertina swells into each heave.
    chords = next(i for i in arr.midi.instruments if i.program in (21, 23))
    assert [c for c in chords.control_changes if c.number == 11]


def test_instruments_change_from_song_to_song():
    lineups = set()
    for first in range(40, 52):
        plan = _plan("4/4", "capstan")
        plan.melody[0].pitch = first
        arr = build_arrangement(plan, ArrangeOptions(vocals_present=True, humanize=False))
        lineups.add(frozenset(arr.players))
    assert len(lineups) >= 3  # the strings and the chords are each picked on their own


def test_last_chorus_starts_with_the_crew_alone():
    plan = _plan(choruses=3)
    arr = build_arrangement(plan, ArrangeOptions(vocals_present=True, humanize=False))
    spb = 60 / plan.bpm
    last = plan.phrases[-1]
    gap = (last.start_beat * spb, (last.start_beat + 2 * plan.beats_per_bar) * spb - 0.1)
    band = [n for i in arr.midi.instruments for n in i.notes if gap[0] <= n.start < gap[1]]
    assert not band
    assert [h for h in arr.hits if gap[0] <= h.time < gap[1] and h.kind == "clap"]
    after = [n for i in arr.midi.instruments for n in i.notes if gap[1] + 0.1 <= n.start < last.end_beat * spb]
    assert after


def test_instrumental_arrangement_gives_the_tune_to_the_band_and_crew():
    arr = build_arrangement(_plan("4/4", "capstan"), ArrangeOptions(vocals_present=False, humanize=False))
    names = set(arr.players)
    assert "Crew (aahs)" in names and "Concertina (tune)" in names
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
    monkeypatch.setenv("SHANTIFIER_SOULX", str(tmp_path / "no-soulx"))
    assert vocals.default_backend_name() == "speak"
    # With SoulX-Singer installed too, auto still picks the natural speaking
    # voices; SoulX-Singer is there with --vocals soulx.
    (tmp_path / "sx" / "code" / "soulxsinger").mkdir(parents=True)
    (tmp_path / "sx" / "model.pt").write_bytes(b"x")
    monkeypatch.setenv("SHANTIFIER_SOULX", str(tmp_path / "sx"))
    monkeypatch.setattr("shantifier.vocals.soulx_ready", lambda: True)
    assert vocals.default_backend_name() == "speak"
    assert vocals.get_backend("speak").hall == 0.5


def test_short_hook_still_gives_the_crew_verse_answers():
    from shantifier.lyrics import line_roles

    texts = ["first verse line", "second one here", "third goes on", "fourth of them", "fifth line now", "sixth is last"]
    lines = [LyricLine(t, 0, 0) for t in texts + ["what do you want from me", "what do you want from me"]]
    assert line_roles(lines) == ["call", "response"] * 3 + ["response", "response"]


def _form_plan(lines, style="6/8"):
    """lines: (role, text, [(beat, length, word)]) laid out from bar 2."""
    bpb = 2 if style == "6/8" else 4
    sub = 3 if style == "6/8" else 2
    melody, phrases, t = [], [], 2 * bpb
    for idx, (role, text, notes) in enumerate(lines):
        for beat, length, word in notes:
            melody.append(ScoreNote(beat=t + beat, length=length, pitch=62, velocity=90, phrase=idx, word=word))
        end = t + max(b + n for b, n, _ in notes)
        phrases.append(Phrase(idx, t, end, role, text=text))
        t = math.ceil(end / bpb + 1) * bpb
    chords = [(0.0, [38, 50, 53, 57])]
    return Shanty(style, "dorian", 2, 112.0, bpb, sub, 2 * bpb, melody, phrases, chords, float(t + 2 * bpb))


def test_form_keeps_one_refrain_when_no_line_repeats():
    from shantifier.form import shape

    words = "and every light along the road is fading in the mirror".split()
    long_call = [(k * 1.0, 1.0, w) for k, w in enumerate(words)]  # 11 beats: over 5 bars of 6/8
    plan = _form_plan([("call", " ".join(words), long_call), ("call", "short line here", [(0, 1, "short"), (1, 1, "line"), (2, 1, "here")])])
    s = shape(plan, is_major=False)
    roles = [(p.role, p.text) for p in s.phrases]
    # No breath and no comma in the long line, so it isn't cut mid-sentence;
    # it is long enough to get its own answer, and so does the last line.
    assert [r for r, _ in roles] == ["call", "response", "call", "response"]
    # Nothing repeats, but the crew still sings one refrain the whole way
    # through: the end of the song's first line.
    answers = [t for r, t in roles if r == "response"]
    assert len(set(answers)) == 1 and " ".join(words).endswith(answers[0]) and 3 <= len(answers[0].split()) <= 9
    assert " ".join(t for r, t in roles if r == "call") == " ".join(words) + " short line here"
    # No two phrases overlap.
    spans = sorted((p.start_beat, p.end_beat) for p in s.phrases)
    assert all(b0 >= a1 - 1e-6 for (_, a1), (b0, _) in zip(spans, spans[1:]))


def test_crew_comes_in_at_a_new_clause_of_a_long_sentence():
    from shantifier.form import shape

    def line(text):
        words = text.split()
        return ("call", text, [(k * 6 / len(words), 6 / len(words), w) for k, w in enumerate(words)])  # 3 bars

    plan = _form_plan(
        [line("the night is dark the sea runs high"), line("because the captain sold the ship"), line("to a man who never sailed")]
    )
    s = shape(plan, is_major=False)
    # One sentence, nine bars: too long to sing through before the crew
    # answers, so they come in before "because", never before "to".
    assert [p.role for p in s.phrases] == ["call", "response", "call", "call", "response"]


def test_form_splits_a_long_line_only_at_a_breath():
    from shantifier.form import shape

    words = "the wind blows cold, and every sail is torn across the bay".split()
    notes = [(k * 1.0, 1.0, w) for k, w in enumerate(words)]  # 12 beats: 6 bars of 6/8
    plan = _form_plan([("call", " ".join(words), notes)])
    s = shape(plan, is_major=False)
    calls = [p.text for p in s.phrases if p.role == "call"]
    assert calls == ["the wind blows cold,", "and every sail is torn across the bay"]
    # One lyric line: the crew doesn't answer between its halves.
    assert [p.role for p in s.phrases] == ["call", "call", "response"]


def test_form_hook_keeps_its_tune_but_sings_its_own_words():
    from shantifier.form import shape

    w1 = "keep on driving down the lonely road".split()
    w2 = "keep on driving down the empty road".split()
    hook = [(k * 1.0, 1.0, w) for k, w in enumerate(w1)]
    hook2 = [(k * 0.5, 0.5, w) for k, w in enumerate(w2)]  # sung faster the second time
    plan = _form_plan([("response", " ".join(w1), hook), ("response", " ".join(w2), hook2)])
    s = shape(plan, is_major=False, tags=False)
    a = [n for n in s.melody if n.phrase == 0]
    b = [n for n in s.melody if n.phrase == 1]
    assert [n.length for n in a] == [n.length for n in b]  # the same tune
    assert [n.word for n in b] == w2  # with its own words


def test_form_answer_takes_two_bars_in_four_four():
    from shantifier.form import shape

    plan = _form_plan([("call", "a short line", [(0, 1, "a"), (1, 1, "short"), (2, 2, "line")])], style="4/4")
    s = shape(plan, is_major=False)
    tag = s.phrases[1]
    assert tag.refrain and tag.text == "a short line" and tag.end_beat - tag.start_beat == 8
    # The answer is spread over both bars, not squeezed into the first.
    sung = [n for n in s.melody if n.phrase == tag.index]
    assert max(n.beat for n in sung) - tag.start_beat >= 4


def test_form_starts_after_the_intro_even_when_the_song_sings_late():
    from shantifier.form import shape

    plan = _form_plan([("call", "a short line", [(0, 1, "a"), (1, 1, "short"), (2, 2, "line")])])
    plan.lead_in_beats = -20.0  # the offset a late first vocal used to leave here
    s = shape(plan, is_major=False)
    assert min(n.beat for n in s.melody) >= 4 and s.lead_in_beats >= 4


def test_form_puts_early_pop_words_on_the_beat_and_gives_each_word_an_eighth():
    from shantifier.form import shape

    third = 1 / 3
    # "we're" sung an eighth before beat 1 and held across it (a pop
    # anticipation), then "guess" squeezed into a sixteenth.
    notes = [(0, 2 * third, "and"), (2 * third, 1.0, "we're"), (5 / 3, 1 / 6, "guess"), (11 / 6, 1.5, "gone")]
    plan = _form_plan([("call", "and we're guess gone", notes)])
    s = shape(plan, is_major=False)
    sung = [n for n in s.melody if n.word and n.phrase == s.phrases[0].index]
    for n in sung:
        frac = n.beat % 1
        held_over = n.beat + n.length > math.floor(n.beat) + 1 + 1e-6
        assert not (abs(frac - 2 * third) < 1e-6 and held_over), n
        assert n.length >= third - 1e-6, n
    assert [n.word for n in sung] == ["and", "we're", "guess", "gone"]


def test_settle_key_keeps_a_minor_tune_that_rests_on_its_third():
    from shantifier.transform import settle_key
    from shantifier.types import Analysis

    # A minor: the tune lives on A, C and E but most phrases stop on C.
    seq = [(57, 1.0), (60, 0.5), (64, 0.5), (60, 1.0)] * 6 + [(57, 2.0)]
    notes, t = [], 0.0
    for k, (p, d) in enumerate(seq):
        notes.append(Note(t, t + d, p))
        t += d + (0.6 if k % 4 == 3 else 0.0)  # a pause after each C: a phrase ends there
    chroma = np.zeros((40, 12))
    chroma[:, [9, 0, 4]] = 1.0  # the band plays A minor
    chroma[:, 7] = 0.3
    a = Analysis(44100, t, 100.0, [0.6 * k for k in range(40)], 0, 9, False, 0.05, 0.0, notes, chroma.tolist(), 4)
    assert settle_key(a) == (9, False)


def test_kokoro_keeps_j_and_ch_sounds_whole():
    from shantifier.vocals.kokoro import syllabify_ipa

    sylls = syllabify_ipa("mˈɛsɪdʒɪŋ")  # "messaging"
    assert [s.onset for s in sylls][1:] == [["s"], ["d", "ʒ"]]
    sylls = syllabify_ipa("wˈɑːtʃɪŋ")  # "watching"
    assert sylls[1].onset == ["t", "ʃ"] and sylls[0].coda == []


def test_form_chords_keep_moving_and_the_refrain_cadences():
    from shantifier.form import shape

    third = 1 / 3
    # A long line that keeps coming back to the home note: the band still moves.
    words = "we sail the long road home tonight and every night we sail along the road".split()
    pitches = [62, 64, 65, 67, 69, 65, 64, 62]
    notes = [(k * 2 * third, 2 * third, w) for k, w in enumerate(words)]
    plan = _form_plan([("call", " ".join(words), notes)])
    for n, p in zip(plan.melody, pitches * 3):
        n.pitch = p
    s = shape(plan, is_major=False)
    bpb = s.beats_per_bar
    roots = {int(round(b / bpb)): c[0] % 12 for b, c in s.chords}
    sung = sorted({int(n.beat // bpb) for n in s.melody if s.phrases[[p.index for p in s.phrases].index(n.phrase)].role == "call"})
    run = best = 0
    for a, b in zip(sung, sung[1:]):
        run = run + 1 if roots[a] == roots[b] else 0
        best = max(best, run)
    assert best < 6  # never more than three changes' worth on one chord
    tag = next(p for p in s.phrases if p.role == "response")
    first = int(round(tag.start_beat / bpb))
    # The answer opens on a chord that fits its first bar and ends on one
    # that holds its last note: home, whenever the home chord holds it.
    chords = dict((int(round(b / bpb)), c) for b, c in s.chords)
    tune = sorted((n for n in s.melody if n.phrase == tag.index), key=lambda n: n.beat)
    assert tune[0].pitch % 12 in {p % 12 for p in chords[first]}
    end_chord = {p % 12 for p in chords[first + 1]}
    assert tune[-1].pitch % 12 in end_chord
    home = {(s.tonic + d) % 12 for d in (0, 3, 7)}
    if tune[-1].pitch % 12 in home:
        assert roots[first + 1] == s.tonic % 12


def test_form_crew_answers_with_the_end_of_the_songs_own_hook():
    from shantifier.form import shape

    third = 1 / 3
    hook_words = "we will sail away tonight".split()
    hook = [(k * 2 * third, 2 * third, w) for k, w in enumerate(hook_words)]

    def verse(text):
        return ("call", text, [(k * 2 * third, 2 * third, w) for k, w in enumerate(text.split())])

    plan = _form_plan(
        [verse("the wind is cold"), verse("the night is long"), verse("the sea is wide"), ("response", " ".join(hook_words), hook)]
        + [verse("the stars are out"), verse("the moon is high"), verse("the ship is fast"), ("response", " ".join(hook_words), hook)]
    )
    hook_pitches = [60, 62, 64, 65, 67]
    for n in plan.melody:
        if n.phrase in (3, 7):
            n.pitch = hook_pitches[hook_words.index(n.word)]
    s = shape(plan, is_major=True)
    roles = [p.role for p in s.phrases]
    # A couplet, the crew's answer, the third line, then the chorus itself.
    assert roles == ["call", "call", "response", "call", "response"] * 2
    refrains = [p for p in s.phrases if p.refrain]
    # The hook is short and starts after a rest: the crew sings all of it.
    assert len(refrains) == 2 and {p.text for p in refrains} == {"we will sail away tonight"}
    sung = [n for n in s.melody if n.phrase == refrains[0].index]
    assert [n.word for n in sung] == hook_words
    # The hook's own notes in the hook's own rhythm, and the band's chord
    # under its last note holds that note (the tune isn't bent to the chord).
    assert [n.pitch for n in sung] == hook_pitches
    assert abs(sung[-1].beat + sung[-1].length - refrains[0].end_beat) < 1e-6
    chord = max((c for c in s.chords if c[0] <= sung[-1].beat + 1e-6), key=lambda c: c[0])[1]
    assert sung[-1].pitch % 12 in {p % 12 for p in chord}
    # Each answer starts a pair of bars, with at most a bar's wait after
    # the line it answers.
    bpb = s.beats_per_bar
    for r in refrains:
        assert r.start_beat % (2 * bpb) == 0
        before = max(p.end_beat for p in s.phrases if p.end_beat <= r.start_beat + 1e-6)
        assert r.start_beat - before <= bpb + 1e-6


def test_form_keeps_the_songs_own_tune():
    from shantifier.form import shape

    third = 1 / 3
    words = "oh the river runs so long and wide".split()
    pitches = [64, 64, 64, 64, 67, 65, 64, 62]
    notes = [(k * 2 * third, 2 * third, w) for k, w in enumerate(words)]
    plan = _form_plan([("call", " ".join(words), notes)])
    for n, p in zip(plan.melody, pitches):
        n.pitch = p
    s = shape(plan, is_major=True)
    line = [n.pitch for n in s.melody if n.phrase == 0]
    assert line == pitches  # a run of one note is the song's, and stays


def test_lyric_sheet_answers_with_the_songs_hook():
    from shantifier.lyrics import answer_words, hook_index, shanty_lyric_sheet
    from shantifier.types import LyricLine

    texts = ["the wind is cold", "the sea is wide", "we will sail away tonight", "the stars are out",
             "the moon is high", "we will sail away tonight"]
    assert hook_index(texts) == 2
    assert answer_words("we will sail away tonight") == "away tonight"  # four syllables
    lines = [LyricLine(t, k, k + 1) for k, t in enumerate(texts)]
    roles = ["call", "call", "response", "call", "call", "response"]
    sheet = shanty_lyric_sheet(lines[:2] + lines[3:5], ["call"] * 4)
    assert "Roll" not in sheet and "Heave" not in sheet
    assert shanty_lyric_sheet(lines, roles).count("CREW:") == 2


def test_claps_can_render_to_their_own_file(tmp_path):
    from shantifier.percussion import render_hits

    hits = [Hit(0.5, "stomp", 1.0, 3), Hit(1.0, "clap", 1.0, 3)]
    drums = render_hits(hits, 2.0, tmp_path / "p.wav", 22050, claps_wav=tmp_path / "c.wav")
    d, sr = sf.read(drums)
    c, _ = sf.read(tmp_path / "c.wav")
    assert np.abs(d[int(0.5 * sr) : int(0.6 * sr)]).max() > 0.01 and np.abs(d[int(1.0 * sr) :]).max() < 1e-3
    assert np.abs(c[: int(0.9 * sr)]).max() < 1e-6 and np.abs(c[int(1.0 * sr) : int(1.1 * sr)]).max() > 0.01


def test_form_gives_a_chanted_line_a_tune():
    from shantifier.form import shape

    third = 1 / 3
    words = "people gonna hate let them do it shine like it ain't nothing".split()
    rap = [(k * third, third, w) for k, w in enumerate(words)]  # every word on one note
    plan = _form_plan([("call", " ".join(words), rap)])
    s = shape(plan, is_major=False)
    sung = [n.pitch for n in sorted(s.melody, key=lambda n: n.beat) if n.word and n.word in words]
    assert len(set(sung)) >= 4
    runs = [1]
    for a, b in zip(sung, sung[1:]):
        runs.append(runs[-1] + 1 if a == b else 1)
    assert max(runs) <= 2
    assert max(sung) - min(sung) >= 5  # it climbs to the fifth and back


def test_form_short_calls_share_one_answer():
    from shantifier.form import shape

    third = 1 / 3
    short = lambda ws: [(k * 2 * third, 2 * third, w) for k, w in enumerate(ws.split())]  # noqa: E731
    lines = [("call", t, short(t)) for t in ["haul the line", "make it fast", "pull the rope", "tie it down"]]
    s = shape(_form_plan(lines), is_major=False)
    assert [p.role for p in s.phrases] == ["call", "call", "response", "call", "call", "response"]


def test_form_waits_for_the_end_of_the_sentence():
    from shantifier.form import shape

    third = 1 / 3

    def line(text):
        return ("call", text, [(k * 2 * third, 2 * third, w) for k, w in enumerate(text.split())])

    plan = _form_plan([line("the wind is cold"), line("i am out of this habit"), line("of falling for you"), line("the sea is wide")])
    s = shape(plan, is_major=True)
    roles = [(p.role, p.text) for p in s.phrases]
    # "of falling for you" finishes the line before it: no answer between them.
    k = [t for _, t in roles].index("i am out of this habit")
    assert roles[k + 1] == ("call", "of falling for you")
    assert any(r == "response" for r, _ in roles[k + 2 :])


def test_answer_is_a_whole_phrase_of_the_line():
    from shantifier.form import _answer

    words = "when the night comes down, we sail away tonight".split()
    notes = [ScoreNote(beat=k * 1.0, length=1.0, pitch=60 + k, velocity=90, phrase=0, word=w) for k, w in enumerate(words)]
    ans = _answer(notes, " ".join(words), 1 / 3)
    assert " ".join(w for w, *_ in ans if w) == "we sail away tonight"
    assert [p for _, p, *_ in ans] == [65, 66, 67, 68]


def test_only_lone_tracker_spikes_move():
    from shantifier.form import _despike

    def ns(ps):
        return [ScoreNote(beat=k, length=1.0, pitch=p, velocity=90, phrase=0) for k, p in enumerate(ps)]

    assert [n.pitch for n in _despike(ns([60, 62, 82, 62, 60, 59]), 0, (0, 2, 4, 5, 7, 9, 11))] == [60, 62, 58, 62, 60, 59]
    dip = [60, 62, 48, 50, 62, 60]  # a real octave dip of two notes stays
    assert [n.pitch for n in _despike(ns(dip), 0, (0, 2, 4, 5, 7, 9, 11))] == dip
    off = [60, 61, 63, 61, 60]  # off-scale notes stay as sung
    assert [n.pitch for n in _despike(ns(off), 0, (0, 2, 4, 5, 7, 9, 11))] == off


def test_crew_answer_sings_every_word_of_a_long_phrase():
    from shantifier.form import _answer_rhythm, tag_notes

    for style, most in (("6/8", 10), ("4/4", 7)):
        for count in range(1, most + 1):
            r = _answer_rhythm(count, style)
            assert len(r) == count and all(b < c for (b, _), (c, _) in zip(r, r[1:]))
    words = "and we will sail away from here tonight boys".split()
    # Nine words, all crammed into the first beat: the rhythm must be rebuilt, not cut.
    answer = [(w, 62 + k % 3, k * 0.05, 0.05) for k, w in enumerate(words)]
    notes = tag_notes(answer, "6/8", 2, (0, 2, 3, 5, 7, 9, 10), 0, 4.0, 1 / 3)
    sung = " ".join(n.word for n in sorted(notes, key=lambda n: n.beat) if n.word)
    assert sung == " ".join(words)


def test_held_vowel_keeps_its_level():
    from shantifier.vocals.kokoro import SR, hold_level

    t = np.arange(int(2 * SR)) / SR
    fading = (np.sin(2 * np.pi * 200 * t) * np.linspace(1, 0.2, len(t))).astype(np.float32)
    sung = np.zeros(400, bool)
    sung[40:360] = True  # one long vowel
    out = hold_level(fading, sung)

    def db(x, at):
        seg = x[int(at * SR) : int((at + 0.1) * SR)]
        return 20 * np.log10(np.sqrt(np.mean(seg**2)))

    assert db(fading, 1.6) - db(fading, 0.3) < -6
    assert abs(db(out, 1.6) - db(out, 0.3)) < 1.0


def test_crew_doesnt_answer_with_a_single_sound():
    from shantifier.form import _answer

    oh = [ScoreNote(beat=0, length=2, pitch=62, velocity=90, phrase=0, word="oh")]
    assert _answer(oh, "oh", 1 / 3) is None


def test_rasp_is_rough_not_hissy():
    from shantifier.vocals.kokoro import roughen

    sr = 24000
    t = np.arange(sr) / sr
    voice = sum(np.sin(2 * np.pi * 150 * h * t) / h for h in range(1, 40)).astype(np.float32) * 0.3  # partials to 5.9 kHz
    rough = roughen(voice, sr, 0.4)
    f = np.fft.rfftfreq(sr, 1 / sr)
    p = np.abs(np.fft.rfft(rough)) ** 2
    # Little breath hiss above the voice's partials (the old rasp put 2.5e-4 there).
    assert p[(f > 7000) & (f < 11000)].sum() / p.sum() < 1.5e-4
    # ...but the tone itself rattles: loudness moving at 70-120 Hz.
    env = np.abs(rough)
    e = np.abs(np.fft.rfft(env - env.mean())) ** 2
    e0 = np.abs(np.fft.rfft(np.abs(voice) - np.abs(voice).mean())) ** 2
    band = (f > 70) & (f < 120)
    assert e[band].sum() > 10 * e0[band].sum()
