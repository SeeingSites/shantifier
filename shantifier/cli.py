"""Command line: shantify <youtube-url-or-file> [options]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .band import BANDS
from .transform import TransformOptions


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="shantify",
        description="Turn a song (YouTube link or audio file) into a recognizable sea shanty.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("source", nargs="?", help="YouTube URL (anything yt-dlp supports) or a local audio file: WAV, MP3, FLAC, M4A, or anything ffmpeg reads")
    p.add_argument("-o", "--output", type=Path, help="output WAV path (an MP3 is written next to it)")
    p.add_argument("--work-dir", type=Path, default=Path("shantifier-work"), help="where stage outputs are cached")
    p.add_argument("--start", type=float, help="start time in seconds (process part of the song)")
    p.add_argument("--duration", type=float, help="length in seconds to process")
    p.add_argument("--force", action="store_true", help="recompute every stage, ignoring the cache")

    g = p.add_argument_group("shanty style")
    g.add_argument(
        "--style",
        choices=["auto", "6/8", "4/4"],
        default="auto",
        help="meter: auto (whatever suits the band), swinging 6/8 or marching 4/4",
    )
    g.add_argument(
        "--layout",
        choices=["auto", "bars", "form"],
        default="auto",
        help="where the words go: bars keeps the original's tempo and bars and lays the words on a steady shanty "
        "cadence (spoken voices); form re-lays the lines in shanty form along the song's tune; auto (default) is "
        "bars unless --style or --band is given",
    )
    g.add_argument(
        "--band",
        choices=list(BANDS),
        default=None,
        help="which shanty band plays (default: chosen from the song's tempo, key and feel): "
        + "; ".join(f"{k}: {b.blurb}" for k, b in BANDS.items()),
    )
    g.add_argument(
        "--mode",
        choices=["auto", "dorian", "aeolian", "mixolydian", "keep"],
        default="auto",
        help="auto = keep the tune: Aeolian (natural minor) for minor songs; Mixolydian for major songs whose tune hardly uses the seventh, else major",
    )
    g.add_argument("--tempo", type=float, help="output tempo in beats per minute (default: from the song, kept between 84 and 112 for 6/8, 120 for 4/4)")
    g.add_argument("--seed", type=int, default=7, help="random seed for the humanized playing")

    g = p.add_argument_group("analysis")
    g.add_argument("--stems-dir", type=Path, help="skip Demucs: folder with vocals.wav and accompaniment.wav (or drums/bass/other.wav)")
    g.add_argument("--demucs-model", default="htdemucs", help="Demucs model name")
    g.add_argument("--lyrics-file", type=Path, help="lyrics as .lrc (timed) or .txt instead of transcribing")
    g.add_argument("--no-lyrics", action="store_true", help="skip lyrics entirely")
    g.add_argument("--whisper-model", default="large-v3-turbo", help="faster-whisper model (tiny, base, small, medium, large-v3, large-v3-turbo)")
    g.add_argument("--language", help="lyrics language code, e.g. en (default: detect)")

    g = p.add_argument_group("vocals and render")
    g.add_argument(
        "--vocals",
        default="auto",
        help="who sings: auto (speak: the crew chanting in Kokoro's natural speaking voices, whose model, about 350 MB, is downloaded on "
        "first use; instrumental if that fails), "
        "kokoro (a shantyman and a crew of male voices sing the lyrics), none (instrumental), "
        "soulx (the same crew sung by the SoulX-Singer singing model; shantify-voice install soulx), "
        "diffsinger (a DiffSinger voicebank), retime (the original singer moved onto the shanty groove), "
        "command (external program), or module.path:ClassName",
    )
    g.add_argument(
        "--no-voice-download", action="store_true", help="with --vocals auto, don't download the voice model if it's missing"
    )
    g.add_argument(
        "--voices",
        choices=["auto", "women", "men"],
        default="auto",
        help="speak: who chants. auto (default) matches the original: a man's voice where a man sings, a woman's where a "
        "woman does, each in the singer's range; women or men give every line to one set",
    )
    g.add_argument(
        "--looseness",
        type=float,
        help="speak: how far the words drift off the beat, the way a real voice does: 0 dead on the grid, 1 (default), 2 looser",
    )
    g.add_argument("--lead-voice", help="kokoro, and soulx with --soulx-prompts kokoro: Kokoro speaker for the shantyman (default am_onyx; a+b blends two)")
    g.add_argument("--grit", type=float, help="kokoro and soulx: how rough the shantyman sounds, 0 (clean) to 1 (default 0.6)")
    g.add_argument("--voicebank", type=Path, help="DiffSinger voicebank folder (default: the one shantify-voice installed)")
    g.add_argument("--vocoder", type=Path, help="DiffSinger vocoder folder, if the voicebank's isn't found")
    g.add_argument("--voice-depth", type=float, default=0.8, help="DiffSinger: how deep the timbre is pushed, 0 to 1")
    g.add_argument("--crew-size", type=int, help="voices singing the crew lines (default: 6 for kokoro, 4 for diffsinger)")
    g.add_argument(
        "--voice-center", type=float, help="MIDI note the tune is moved near by octaves (default: 54 for kokoro, 55 for diffsinger)"
    )
    g.add_argument("--soulx-steps", type=int, help="SoulX-Singer: flow steps for the crew (default 16; the shantyman sings at 32)")
    g.add_argument("--soulx-prompts", choices=["vocalset", "kokoro"], help="SoulX-Singer: copy real singers from VocalSet (default) or Kokoro voices")
    g.add_argument(
        "--delivery", choices=["chant", "spoken", "sung"],
        help="SoulX-Singer: a chant, each man on one pitch and every voice doubled (default); lines said over the tune; or sung with vibrato",
    )
    g.add_argument("--soulx-pitch", choices=["human", "score"], help="SoulX-Singer: a person's pitch curve (default) or level notes")
    g.add_argument("--ds-steps", type=int, default=20, help="DiffSinger: diffusion steps (more is slower, smoother)")
    g.add_argument("--vocal-cmd", help="command template for --vocals command, e.g. 'mysinger {midi} {notes} {out}'")
    g.add_argument("--vocal-gain", type=float, default=0.0, help="vocal level in dB relative to the band")
    g.add_argument("--instruments", action="store_true", help="bring the band back in (default: only the crew's drums, stamps and claps)")
    g.add_argument("--reverb", type=float, default=1.0, help="how much hall on the voices: 0 none, 1 the default, 2 twice as much")
    g.add_argument("--soundfont", help="General MIDI .sf2 soundfont (default: MuseScore General if installed, else FluidR3_GM)")
    g.add_argument("--no-mp3", action="store_true", help="only write the WAV")
    p.add_argument("--version", action="version", version=f"shantifier {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.source and not args.stems_dir:
        build_parser().error("give a YouTube URL or audio file (or --stems-dir)")

    from .pipeline import PipelineOptions, run_pipeline

    opts = PipelineOptions(
        source=args.source or str(args.stems_dir),
        output=args.output,
        work_dir=args.work_dir,
        start=args.start,
        duration=args.duration,
        stems_dir=args.stems_dir,
        demucs_model=args.demucs_model,
        lyrics_file=args.lyrics_file,
        no_lyrics=args.no_lyrics,
        whisper_model=args.whisper_model,
        language=args.language,
        transform=TransformOptions(style=args.style, band=args.band, mode=args.mode, bpm=args.tempo, layout=args.layout),
        vocals=args.vocals,
        fetch_voice=not args.no_voice_download,
        vocal_cmd=args.vocal_cmd,
        vocal_options={
            "voicebank": args.voicebank,
            "vocoder": args.vocoder,
            "voice_depth": args.voice_depth,
            "crew_size": args.crew_size,
            "voice_center": args.voice_center,
            "lead_voice": args.lead_voice,
            "voices": args.voices,
            "looseness": args.looseness,
            "grit": args.grit,
            "steps": args.ds_steps,
            "soulx_steps": args.soulx_steps,
            "soulx_prompts": args.soulx_prompts,
            "soulx_pitch": args.soulx_pitch,
            "delivery": args.delivery,
            "seed": args.seed,
        },
        vocal_gain_db=args.vocal_gain,
        vocal_reverb=args.reverb,
        instruments=args.instruments,
        soundfont=args.soundfont,
        mp3=not args.no_mp3,
        force=args.force,
        seed=args.seed,
    )
    try:
        run_pipeline(opts)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"shantify: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
