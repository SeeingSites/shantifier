"""Runs every stage in order, caching each stage's output in a work folder."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from . import analysis as analysis_mod
from .arrange import ArrangeOptions, build_arrangement, melody_midi
from .download import content_id, fetch_audio, is_url, normalize_source, slug_for
from .lyrics import (
    lines_to_json,
    read_lyrics_file,
    shanty_lyric_sheet,
    sung_lyric_sheet,
    transcribe,
)
from .percussion import render_hits
from .render import find_soundfont, mix, render_midi, to_mp3
from .separate import separate, stems_from_dir
from .transform import TransformOptions, build_shanty
from .types import Analysis, LyricLine
from .util import log
from .vocals import VocalContext, get_backend, kokoro_installed

SAMPLE_RATE = 44100


@dataclass
class PipelineOptions:
    source: str
    output: Path | None = None
    work_dir: Path = Path("shantifier-work")
    start: float | None = None
    duration: float | None = None
    stems_dir: Path | None = None
    demucs_model: str = "htdemucs"
    lyrics_file: Path | None = None
    no_lyrics: bool = False
    whisper_model: str = "large-v3-turbo"
    language: str | None = None
    transform: TransformOptions = field(default_factory=TransformOptions)
    vocals: str = "auto"
    fetch_voice: bool = False  # with vocals="auto", download the Kokoro voice if it's missing
    vocal_cmd: str | None = None
    vocal_options: dict = field(default_factory=dict)
    vocal_gain_db: float = 0.0
    vocal_reverb: float = 1.0  # how much of the voices' hall: 0 none, 1 the default
    instruments: bool = False  # the band too; by default only the crew's drums, stamps and claps
    soundfont: str | None = None
    mp3: bool = True
    force: bool = False
    seed: int = 7


def run_pipeline(opts: PipelineOptions) -> Path:
    opts.source = normalize_source(opts.source)
    slug = slug_for(opts.source)
    work = Path(opts.work_dir) / slug
    work.mkdir(parents=True, exist_ok=True)
    out_wav = Path(opts.output) if opts.output else Path(f"{slug}-shanty.wav")
    if out_wav.suffix.lower() == ".mp3":
        out_wav = out_wav.with_suffix(".wav")

    # Cached stages are keyed on the inputs that shape them.
    # Local files and stems are keyed on their contents, so an edited file is never stale.
    if opts.stems_dir:
        src_id = "stems:" + content_id(Path(opts.stems_dir))
    elif is_url(opts.source):
        src_id = opts.source
    else:
        src_id = "file:" + content_id(Path(opts.source)) if Path(opts.source).expanduser().is_file() else opts.source
    key = json.dumps({"src": src_id, "start": opts.start, "dur": opts.duration})
    key_file = work / "input.key"
    if not opts.force and key_file.exists() and key_file.read_text() != key:
        log("Input changed since the last run in this folder; recomputing")
        force = True
    else:
        force = opts.force
    key_file.write_text(key)

    # 1. Source audio (not needed when the user brings their own stems)
    src_wav = work / "source.wav"
    if opts.stems_dir:
        log(f"Using stems from {opts.stems_dir}")
    elif force or not src_wav.exists():
        fetch_audio(opts.source, src_wav, opts.start, opts.duration, SAMPLE_RATE)
    else:
        log("Using cached source audio")

    # 2. Stems
    if opts.stems_dir:
        stems = stems_from_dir(Path(opts.stems_dir))
    else:
        stems_dir = work / "stems"
        cached = {"vocals": stems_dir / "vocals.wav", "accompaniment": stems_dir / "accompaniment.wav"}
        stems_key = work / "stems.key"
        skey = json.dumps({"demucs_model": opts.demucs_model})
        if not force and not _stage_changed(stems_key, skey) and all(p.exists() for p in cached.values()):
            log("Using cached stems")
            stems = cached
        else:
            stems = separate(src_wav, stems_dir, opts.demucs_model)
            stems_key.write_text(skey)
            force = True  # new stems: analysis and lyrics follow them

    # 3. Analysis
    an_path = work / "analysis.json"
    # Bumped when the analysis itself changes (v2: the melody tracker hears the
    # whole vocal line), so an old work folder doesn't keep a stale melody.
    an_key, akey = work / "analysis.key", "analysis-v2"
    if not force and an_path.exists() and not _stage_changed(an_key, akey):
        log("Using cached analysis")
        analysis = Analysis.from_json(json.loads(an_path.read_text()))
    else:
        analysis = analysis_mod.analyse(stems["vocals"], stems["accompaniment"])
        an_path.write_text(json.dumps(analysis.to_json()))
        an_key.write_text(akey)

    # 4. Lyrics
    lines = _lyrics(opts, work, stems["vocals"], analysis.duration, force)

    # 4b. Who sings each line: a man or a woman, and how high (the spoken
    # chant picks its voices to match)
    if lines and opts.vocals in ("auto", "speak") and (opts.vocal_options.get("voices") or "auto") == "auto":
        opts.vocal_options = {**opts.vocal_options, "singers": _singers(opts, work, stems["vocals"], lines, force)}

    # 5. Shanty plan (re-timing the original singer needs the original timeline)
    if opts.vocals == "retime" and opts.transform.shanty_form:
        opts.transform = replace(opts.transform, shanty_form=False)
    if opts.transform.keeps_bars() and lines and opts.vocals in ("auto", "speak"):
        from .chant import build_chant

        shanty = build_chant(analysis, lines, opts.transform)
    else:
        shanty = build_shanty(analysis, lines, opts.transform)
    (work / "shanty.json").write_text(json.dumps(asdict(shanty), indent=1))
    spb = 60.0 / shanty.bpm
    log(
        f"Shanty plan: {shanty.band} band in {shanty.style}, {analysis_mod.pc_name(shanty.tonic)} {shanty.mode}, "
        f"{shanty.bpm:.0f} BPM, {len(shanty.phrases)} phrases "
        f"({sum(p.role == 'response' for p in shanty.phrases)} for the crew)"
    )

    # 6. Lyric sheet and vocal-backend inputs
    title_file = work / "title.txt"
    title = title_file.read_text().strip() if title_file.exists() else ""
    sheet = None
    if lines:
        sheet = work / "lyrics_shanty.txt"
        head = (title + " (shanty)") if title else ""
        if opts.transform.shanty_form and any(p.text for p in shanty.phrases):
            sheet.write_text(sung_lyric_sheet(shanty.phrases, title=head))
        else:
            roles = _roles_for_lines(lines, shanty)
            sheet.write_text(shanty_lyric_sheet(lines, roles, title=head))
    mel_mid = work / "melody.mid"
    melody_midi(shanty).write(str(mel_mid))
    roles_by_phrase = {p.index: p.role for p in shanty.phrases}
    notes_json = work / "notes.json"
    notes_json.write_text(
        json.dumps(
            [
                {
                    "start": n.beat * spb,
                    "end": (n.beat + n.length) * spb,
                    "pitch": n.pitch,
                    "word": n.word,
                    "role": roles_by_phrase.get(n.phrase, "call"),
                }
                for n in shanty.melody
            ],
            indent=1,
        )
    )

    # 7. Vocals
    total_seconds = shanty.total_beats * spb + 2.5
    if opts.vocals == "auto" and opts.fetch_voice and not kokoro_installed():
        _fetch_kokoro()
    backend = get_backend(opts.vocals, vocal_cmd=opts.vocal_cmd)
    if opts.vocals == "auto" and backend.name == "none":
        log("No singing voice installed, so this shanty is instrumental. Install one with: shantify-voice install kokoro")
    credit = work / "vocals_credit.txt"
    credit.unlink(missing_ok=True)
    vocal_wav = backend.render(
        VocalContext(
            shanty=shanty,
            work_dir=work,
            melody_midi=mel_mid,
            notes_json=notes_json,
            lyrics_txt=sheet,
            original_vocals=stems["vocals"],
            sample_rate=SAMPLE_RATE,
            total_seconds=total_seconds,
            options={"vocal_cmd": opts.vocal_cmd, **opts.vocal_options},
        )
    )

    # 8. Band: fresh MIDI arrangement plus the crew's stomps and claps
    band_mid = work / "band.mid"
    arrangement = build_arrangement(
        shanty,
        ArrangeOptions(vocals_present=vocal_wav is not None and backend.sings_calls, seed=opts.seed),
        is_major_hint=shanty.is_major,
    )
    arrangement.midi.write(str(band_mid))
    if opts.instruments:
        log(f"Band: {', '.join(arrangement.players)}")
        band_wav = render_midi(band_mid, work / "band.wav", find_soundfont(opts.soundfont), SAMPLE_RATE)
    else:
        log("Band: drums only (bodhran, stamps and claps, twice the crew)")
        band_wav = None
    clap_wav = work / "crew_claps.wav"
    perc_wav = render_hits(
        arrangement.hits, total_seconds, work / "crew_percussion.wav", SAMPLE_RATE, seed=opts.seed, claps_wav=clap_wav,
        crowd=1.0 if opts.instruments else 2.0,
    )

    # 9. Mix
    lead_wav = work / "vocals_lead.wav"
    # Only the lead stem written with these vocals (a newer vocal render
    # by another backend leaves no lead stem of its own).
    if vocal_wav is None or not lead_wav.exists() or lead_wav.stat().st_mtime < Path(vocal_wav).stat().st_mtime - 60:
        lead_wav = None
    final = mix(
        band_wav, vocal_wav, out_wav, opts.vocal_gain_db, perc_wav=perc_wav, clap_wav=clap_wav, lead_wav=lead_wav,
        vocal_reverb=opts.vocal_reverb * getattr(backend, "hall", 1.0),
    )
    log(f"Wrote {final}")
    if opts.mp3:
        mp3 = to_mp3(final, final.with_suffix(".mp3"))
        log(f"Wrote {mp3}")
    if credit.exists():
        cred_out = final.with_name(final.stem + "-credits.txt")
        cred_out.write_text(credit.read_text())
        log(f"Credit for the singing voice: {credit.read_text().strip()} (see {cred_out})")
    if sheet:
        lyr_out = final.with_name(final.stem + "-lyrics.txt")
        lyr_out.write_text(sheet.read_text())
        log(f"Wrote {lyr_out}")
    return final


def _lyrics(opts: PipelineOptions, work: Path, vocals: Path, duration: float, force: bool) -> list[LyricLine]:
    if opts.no_lyrics:
        return []
    if opts.lyrics_file:
        return read_lyrics_file(Path(opts.lyrics_file), duration)
    cache = work / "lyrics.json"
    key_file = work / "lyrics.key"
    key = json.dumps({"whisper_model": opts.whisper_model, "language": opts.language, "reader": 3})
    if not force and cache.exists() and not _stage_changed(key_file, key):
        log("Using cached lyrics")
        return read_lyrics_file(cache, duration)
    try:
        lines = transcribe(vocals, opts.whisper_model, opts.language)
    except Exception as exc:  # transcription is a nice-to-have
        log(f"Lyrics transcription skipped: {exc}")
        return []
    cache.write_text(json.dumps(lines_to_json(lines), indent=1))
    key_file.write_text(key)
    return lines


def _singers(opts: PipelineOptions, work: Path, vocals: Path, lines: list[LyricLine], force: bool) -> list[dict]:
    from .singers import singers_to_json, who_sings

    cache = work / "singers.json"
    key_file = work / "singers.key"
    st = Path(vocals).stat()
    key = json.dumps({"lines": [[round(ln.start, 3), round(ln.end, 3)] for ln in lines], "stem": [st.st_size, int(st.st_mtime)], "v": 1})
    if not force and cache.exists() and not _stage_changed(key_file, key):
        return json.loads(cache.read_text())
    try:
        found = singers_to_json(who_sings(vocals, lines, fetch=opts.fetch_voice))
    except Exception as exc:  # a nice-to-have: the default voices chant instead
        log(f"Couldn't tell who sings: {exc}")
        return []
    cache.write_text(json.dumps(found, indent=1))
    key_file.write_text(key)
    return found


def _fetch_kokoro() -> None:
    """First run: download the default crew voice; fall back to instrumental if that fails."""
    from .voices import install_kokoro

    log("Downloading the singing voice (Kokoro-82M, Apache-2.0, about 350 MB; one time only)")
    try:
        install_kokoro()
    except (Exception, SystemExit) as exc:  # offline, missing extras, damaged download
        log(f"Couldn't install the singing voice: {exc}")


def _stage_changed(key_file: Path, key: str) -> bool:
    """True when a cached stage was made with other settings, or with none recorded."""
    return not key_file.exists() or key_file.read_text() != key


def _roles_for_lines(lines: list[LyricLine], shanty) -> list[str]:
    by_text = {p.text: p.role for p in shanty.phrases if p.text}
    if by_text:
        return [by_text.get(ln.text, "call") for ln in lines]
    from .lyrics import line_roles

    return line_roles(lines)


__all__ = ["PipelineOptions", "run_pipeline"]
