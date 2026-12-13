"""The DiffSinger singing step, run against a stand-in voicebank (tests/fake_voicebank.py)."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("onnxruntime")

from conftest import needs_fluidsynth  # noqa: E402
from fake_voicebank import copy_prebuilt  # noqa: E402

from shantifier.pipeline import PipelineOptions, run_pipeline  # noqa: E402
from shantifier.types import Phrase, ScoreNote, Shanty  # noqa: E402
from shantifier.vocals import ds_text  # noqa: E402
from shantifier.vocals.diffsinger import (  # noqa: E402
    Segment,
    SungNote,
    SyllableSpan,
    Voicebank,
    phone_timeline,
    plan_segments,
)


@pytest.fixture(scope="session")
def fake_bank(tmp_path_factory):
    return copy_prebuilt("Sailor", tmp_path_factory.mktemp("bank") / "Sailor")


@pytest.fixture(scope="session")
def plain_bank(tmp_path_factory):
    """No variance model and no speaker embeddings."""
    return copy_prebuilt("Plain", tmp_path_factory.mktemp("plain") / "Plain")


def test_syllables_split_on_vowels():
    vowels = ds_text.ARPA_VOWELS
    sylls = ds_text.syllabify(["r", "ey", "d", "iy", "ow"], vowels)
    assert [(s.onset, s.vowel, s.coda) for s in sylls] == [(["r"], "ey", []), (["d"], "iy", []), ([], "ow", [])]
    sylls = ds_text.syllabify(["s", "t", "aa", "r", "l", "ay", "t"], vowels)
    assert [(s.onset, s.vowel, s.coda) for s in sylls] == [(["s", "t"], "aa", ["r"]), (["l"], "ay", ["t"])]


def test_words_to_phonemes(fake_bank):
    bank = Voicebank(fake_bank)
    assert bank.word_phones("Shantify!") == ["sh", "ae", "n", "t", "ih", "f", "ay"]  # voicebank dictionary
    assert bank.word_phones("sailor") == ["s", "ey", "l", "er"]  # CMU dictionary
    made_up = bank.word_phones("blorptastic")  # neither: letter-to-sound rules
    assert made_up and any(p in ds_text.ARPA_VOWELS for p in made_up)
    assert bank.token_name("aa") == "en/aa" and bank.token_name("SP") == "SP"


def _shanty(words, pitches, beats=1.0):
    melody = [
        ScoreNote(beat=4 + k * beats, length=beats, pitch=p, velocity=90, phrase=0, word=w)
        for k, (w, p) in enumerate(zip(words, pitches))
    ]
    return Shanty(style="6/8", mode="dorian", tonic=0, bpm=120, beats_per_bar=2, subdivision=3, lead_in_beats=4,
                  melody=melody, phrases=[Phrase(index=0, start_beat=0, end_beat=99, role="call")], chords=[],
                  total_beats=40)  # fmt: skip


def test_held_notes_carry_the_vowel_and_vowels_land_on_the_beat(fake_bank):
    bank = Voicebank(fake_bank)
    sh = _shanty(["Way", "", "hey"], [62, 64, 65])
    seg = plan_segments(sh, bank, 0)[0]
    assert [n.pitch for n in seg.notes] == [62, 64, 65]
    # "Way" (w ey) is held over two notes; "hey" starts on the third.
    assert len(seg.spans) == 2 and seg.spans[0].end == pytest.approx(3.0)
    phones, t0, t1 = phone_timeline(seg)
    names = [p[0] for p in phones]
    assert names == ["SP", "w", "ey", "hh", "ey", "SP"]
    ey1 = phones[2]
    assert ey1[1] == pytest.approx(2.0)  # vowel on the first note's start (beat 4 at 120 BPM)
    assert phones[4][1] == pytest.approx(3.0)  # second vowel on its beat
    assert phones[1][2] == pytest.approx(2.0)  # the consonant comes just before


def test_more_syllables_than_notes_share_the_last_note(fake_bank):
    bank = Voicebank(fake_bank)
    seg = plan_segments(_shanty(["radio"], [60]), bank, 0)[0]
    assert [s.syl.vowel for s in seg.spans] == ["ey", "iy", "ow"]
    assert seg.spans[0].start == pytest.approx(2.0) and seg.spans[-1].end == pytest.approx(2.5)


def test_timeline_is_contiguous():
    seg = Segment(role="call", notes=[SungNote(1.0, 1.4, 60), SungNote(2.0, 2.3, 62)])
    seg.spans = [
        SyllableSpan(ds_text.Syllable(["s", "t"], "aa", ["r", "t"]), 1.0, 1.4),
        SyllableSpan(ds_text.Syllable(["s", "t"], "aa", ["r", "t"]), 2.0, 2.3),
    ]
    phones, t0, t1 = phone_timeline(seg)
    for a, b in zip(phones, phones[1:]):
        assert a[2] == pytest.approx(b[1])
    assert phones[0][1] == pytest.approx(t0) and phones[-1][2] == pytest.approx(t1)
    assert "AP" in [p[0] for p in phones]  # a breath in the half-second gap


def _sing(demo_song, tmp_path, bank, **extra):
    opts = PipelineOptions(
        source=str(demo_song / "stems"),
        stems_dir=demo_song / "stems",
        lyrics_file=demo_song / "lyrics.lrc",
        output=tmp_path / "out" / "shanty.wav",
        work_dir=tmp_path / "work",
        mp3=False,
        vocals="diffsinger",
        vocal_options={"voicebank": bank, **extra},
    )
    out = run_pipeline(opts)
    return out, tmp_path / "work" / demo_song.name


@needs_fluidsynth
def test_diffsinger_sings_the_tune(demo_song, tmp_path, fake_bank):
    import librosa

    out, work = _sing(demo_song, tmp_path, fake_bank)
    assert out.exists()
    assert (out.parent / "shanty-credits.txt").read_text().strip() == "Vocal: Test Sailor (DiffSinger)"
    notes = json.loads((work / "notes.json").read_text())
    y, sr = librosa.load(work / "vocals_shanty.wav", sr=22050)
    f0, _, _ = librosa.pyin(y, fmin=60, fmax=600, sr=sr, frame_length=2048, hop_length=256)
    t = librosa.times_like(f0, sr=sr, hop_length=256)
    pitches = [n["pitch"] for n in notes]
    shift = 12 * round((55 - float(np.median(pitches))) / 12)
    right = total = 0
    for n in notes:
        if n["role"] != "call":
            continue
        m = (t > n["start"] + 0.06) & (t < n["end"] - 0.04)
        if m.sum() < 2:
            continue
        total += 1
        est = np.nanmedian(librosa.hz_to_midi(f0[m]))
        right += bool(np.isfinite(est) and abs(est - (n["pitch"] + shift)) < 0.5)
    assert total > 30 and right / total > 0.95

    # Crew lines are a stack of voices at about the solo level (they don't cancel out).
    rms = lambda role: np.sqrt(np.mean(np.concatenate([  # noqa: E731
        y[int(n["start"] * sr) + 1000 : int(n["end"] * sr) - 500] for n in notes if n["role"] == role
    ]) ** 2))  # fmt: skip
    assert 0.8 * rms("call") < rms("response") < 2.0 * rms("call")


def test_crew_voices_differ():
    from shantifier.vocals.diffsinger import crew_voices

    vs = crew_voices(4, 0.8, np.random.default_rng(1), n_speakers=2)
    assert len({round(v.detune_cents, 2) for v in vs}) == 4
    assert len({round(v.gender, 3) for v in vs}) == 4 and all(-1 <= v.gender < 0 for v in vs)
    assert max(v.delay for v in vs) > 0.01 and {v.speaker for v in vs} == {0, 1}


@needs_fluidsynth
def test_diffsinger_without_variance_or_speakers(demo_song, tmp_path, plain_bank):
    out, work = _sing(demo_song, tmp_path, plain_bank, crew_size=2)
    voc, sr = sf.read(work / "vocals_shanty.wav")
    assert abs(voc).max() > 0.05 and out.exists()


def test_missing_voicebank_explains_how_to_install(tmp_path, monkeypatch):
    monkeypatch.setenv("SHANTIFIER_HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="shantify-voice install"):
        Voicebank(tmp_path / "nothing")


def test_install_from_zip_and_reject_unsafe_zip(tmp_path, monkeypatch, fake_bank):
    from shantifier import voices

    monkeypatch.setenv("SHANTIFIER_HOME", str(tmp_path / "home"))
    zpath = tmp_path / "Sailor.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for f in fake_bank.rglob("*"):
            if f.is_file():
                zf.write(f, Path("Sailor") / f.relative_to(fake_bank))
    assert voices.main(["install", str(zpath)]) == 0
    dest = tmp_path / "home" / "voicebanks" / "sailor"
    assert (dest / "dsconfig.yaml").exists()
    Voicebank(dest)  # loads, vocoder included

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(RuntimeError, match="outside"):
        voices.safe_extract(bad, tmp_path / "x")


def test_catalog_install_checks_terms_and_checksums(tmp_path, monkeypatch, fake_bank):
    from shantifier import voices

    monkeypatch.setenv("SHANTIFIER_HOME", str(tmp_path / "home"))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for f in fake_bank.rglob("*"):
            if f.is_file() and "fake_vocoder" not in f.parts:
                zf.write(f, Path("Chiaki") / f.relative_to(fake_bank))
    files = {"Chiaki.zip": buf.getvalue()}
    for f in (fake_bank / "fake_vocoder").iterdir():
        files[f.name] = f.read_bytes()
    entry = {
        **voices.CATALOG["chiaki"],
        "bank": {"url": "https://example.test/Chiaki.zip", "sums": "https://example.test/SUMS", "file": "Chiaki.zip"},
        "vocoder": {"name": "fake_vocoder", "base": "https://example.test/v/", "files": ["fake.onnx", "vocoder.yaml"], "sums": "VSUMS"},
    }
    monkeypatch.setitem(voices.CATALOG, "chiaki", entry)
    sums = {"SUMS": f"{hashlib.sha256(files['Chiaki.zip']).hexdigest()}  Chiaki.zip\n",
            "VSUMS": "".join(f"{hashlib.sha256(files[n]).hexdigest()}  {n}\n" for n in ("fake.onnx", "vocoder.yaml"))}  # fmt: skip

    class Resp(io.BytesIO):
        headers: dict = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(url):
        name = url.rsplit("/", 1)[-1]
        return Resp(sums[name].encode() if name in sums else files.get(name, b""))

    monkeypatch.setattr(voices.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(SystemExit, match="accept-terms"):
        voices.main(["install", "chiaki"])  # not accepted, no terminal to ask on
    assert voices.main(["install", "chiaki", "--accept-terms"]) == 0
    bank = Voicebank(tmp_path / "home" / "voicebanks" / "chiaki")
    assert bank.vocoder_dir == tmp_path / "home" / "vocoders" / "fake_vocoder"

    files["Chiaki.zip"] = b"damaged"
    with pytest.raises(RuntimeError, match="Checksum"):
        voices.main(["install", "chiaki", "--accept-terms"])
