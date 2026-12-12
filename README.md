# Shantifier

Give it a YouTube link, get back the song as a sea shanty.

```bash
./shantify "https://www.youtube.com/watch?v=VIDEO_ID"
```

That writes `VIDEO_ID-shanty.wav`, `VIDEO_ID-shanty.mp3` and, when lyrics were
found, `VIDEO_ID-shanty-lyrics.txt` with the words reworked as shantyman and
crew lines.

> **Use audio you have the rights to.** Only process recordings you own or are
> licensed to use, and follow YouTube's Terms of Service. Shantifier does not
> host, ship or bundle any audio.

## What it does

The goal is a shanty that is still obviously *that song*. The tune stays; the
feel, the harmony and the band change.

| Stage | Tool | What happens |
| --- | --- | --- |
| 1. Download | yt-dlp, ffmpeg | Best audio stream to WAV (`--start`/`--duration` to take part of it). |
| 2. Stems | Demucs `htdemucs` | Splits vocals from the accompaniment. |
| 3. Analysis | librosa (pYIN, beat tracker, chroma) | Beat grid and bar lines, key, and the sung melody as notes. |
| 4. Lyrics | faster-whisper | Words with timings, lined up to the melody notes. |
| 5. Shanty plan | `shantifier/transform.py` | Swing to 6/8 (or stomp in 4/4), move to a modal key, new chords, call and response. |
| 6. Arrangement | pretty_midi | Fiddle, accordion, men's chorus, bass, stomps and claps as General MIDI. |
| 7. Vocals | pluggable | None by default; see [Vocals](#vocals). |
| 8. Render | FluidSynth + FluidR3_GM | MIDI to audio, mixed and normalized to WAV and MP3. |

How the song is changed, and what is kept:

- **Melody kept.** The vocal line's pitches, contour, phrase lengths and hook
  are kept note for note.
- **Rhythm feel.** Each beat of the original becomes one dotted-quarter beat of
  a swinging 6/8, so straight eighths turn into long-short pairs. `--style 4/4`
  keeps it straight with a stomp-clap groove instead.
- **Harmony.** Major songs move to the parallel Dorian mode (the major third
  and seventh drop a semitone), which gives the modal, salt-water sound. Minor
  songs stay in natural minor. `--mode` picks Dorian, Aeolian, Mixolydian or
  keeps the original. Chords are re-picked from the new mode, steered by the
  melody and by what the original accompaniment was playing.
- **Call and response.** Lines the song repeats (its chorus or hook) go to the
  crew: accordion, a men's chorus "aah" and a harmony a third below, with claps
  and tambourine. Verse lines go to the shantyman, played by the fiddle. The
  lyric sheet adds short crew answers ("Heave ho, and away!") between verse
  pairs. Without lyrics, phrases are found from breaths, held notes and bar
  lines, and alternate between shantyman and crew.
- **Waltz time.** Songs in 3/4 are detected and each bar is regrouped into
  one bar of 6/8 (`--style 4/4` gives a 3/4 stomp instead).
- **Tempo.** Taken from the song and kept between 84 and 124 beats per minute
  so it stays a singable work-song pace; `--tempo` overrides it.

## Install

### Docker (everything included)

```bash
docker build -t shantifier .
./shantify "https://www.youtube.com/watch?v=VIDEO_ID"
```

`./shantify` uses a local install if there is one and otherwise builds and runs
the image. Models are cached in `~/.cache/shantifier`. With an NVIDIA GPU and
the NVIDIA container toolkit it passes `--gpus all` automatically.

### Local

Python 3.12 or 3.13, plus system packages:

```bash
# Debian/Ubuntu
sudo apt install ffmpeg fluidsynth fluid-soundfont-gm rubberband-cli
# macOS
brew install ffmpeg fluid-synth rubberband   # and download FluidR3_GM.sf2, pass --soundfont
```

Then the pinned Python packages:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.lock
pip install --no-deps -e .
shantify "https://www.youtube.com/watch?v=VIDEO_ID"
```

`requirements.lock` is generated with `uv pip compile pyproject.toml --extra all`
for Linux x86-64. On other platforms install with `pip install -e ".[all]"`.
PyTorch from PyPI includes CUDA support; on a CPU-only machine you can install
the smaller CPU wheel from pytorch.org first.

The first run downloads the Demucs model (about 80 MB) and the Whisper model
(about 500 MB for `small`). Separation takes a few minutes per song on a CPU and
seconds on a GPU. Use `--start 30 --duration 60` to try a minute of a song.

If YouTube downloads start failing, update yt-dlp: `pip install -U "yt-dlp[default,deno]"`.

## Options

```
shantify SOURCE [-o OUT.wav] [--start S] [--duration S]
         [--style 6/8|4/4] [--mode auto|dorian|aeolian|mixolydian|keep] [--tempo BPM]
         [--vocals none|retime|command|module:Class] [--vocal-cmd TEMPLATE] [--vocal-gain DB]
         [--stems-dir DIR] [--lyrics-file FILE.lrc|.txt] [--no-lyrics]
         [--whisper-model small] [--language en] [--demucs-model htdemucs]
         [--soundfont FILE.sf2] [--work-dir DIR] [--force] [--no-mp3]
```

- `SOURCE` is a YouTube URL (anything yt-dlp supports) or a local audio file.
- Each stage caches its output in `shantifier-work/<name>/`, so changing the
  style, mode or tempo re-runs only the fast stages. `--force` starts over.
- `--stems-dir` skips Demucs if you already have `vocals.wav` and
  `accompaniment.wav` (or Demucs-style `drums/bass/other.wav`).
- `--lyrics-file` uses your own lyrics instead of transcribing: `.lrc` (timed
  lines), `.txt` (untimed lines), or `.json` in the format the transcription
  step caches as `lyrics.json` (timed words). If Whisper is unavailable the shanty is still made, without
  lyrics.
- The work folder keeps everything in between: `stems/`, `analysis.json`,
  `shanty.json` (the full plan), `band.mid`, `melody.mid`, `notes.json`.

## Vocals

The singing stage is pluggable. The default needs no account and no extra
download.

| `--vocals` | What you hear |
| --- | --- |
| `none` (default) | Instrumental shanty. The fiddle sings the shantyman lines; accordion and a men's "aah" chorus sing the crew lines. |
| `retime` | The original singer, moved onto the shanty: every beat is re-timed onto the 6/8 swing with Rubber Band, and the notes the mode change moved (for example the major third) are pitch-shifted with formants kept. Local, no account. Best on a clean vocal stem; expect some artefacts on fast or heavily processed vocals. |
| `command` | Runs any program you choose, for example a local singing synthesizer, or a script that calls a cloud singing API. |

### Plugging in a singing voice

With a command:

```bash
shantify URL --vocals command --vocal-cmd "python my_singer.py --midi {midi} --notes {notes} --out {out}"
```

Placeholders: `{midi}` (the shanty tune as MIDI, with lyric events), `{notes}`
(JSON list of `{start, end, pitch, word, role}` in seconds on the shanty
timeline; `word` is `""` for a held syllable), `{lyrics}` (the lyric sheet),
`{stem}` (the original vocal stem), `{bpm}`, and `{out}` (the WAV your program
must write). The command runs without a shell.

Or in Python, subclass `VocalBackend`:

```python
from pathlib import Path
from shantifier.vocals import VocalBackend, VocalContext

class MySinger(VocalBackend):
    name = "my-singer"

    def render(self, ctx: VocalContext) -> Path | None:
        out = ctx.work_dir / "vocals_shanty.wav"
        # ctx.shanty.melody: notes with .beat, .length, .pitch, .word
        # ctx.shanty.bpm, ctx.notes_json, ctx.melody_midi, ctx.original_vocals
        ...  # write a WAV that starts at time 0 of the shanty
        return out
```

and run `shantify URL --vocals my_package.my_module:MySinger`.

Keep API keys in environment variables. Never put keys or other secrets in
this repository or in a command template you commit.

## Try it without YouTube

`tools/make_test_song.py` writes a short, original test song (made up for this
repo: C major, 112 BPM, a repeating chorus) with separate stems, line-timed
lyrics (`lyrics.lrc`) and word-timed lyrics (`words.json`, the same format as
a transcription), so you can hear the transformation without downloading anything:

```bash
python tools/make_test_song.py demo
shantify --stems-dir demo/stems --lyrics-file demo/lyrics.lrc -o demo/shanty.wav
shantify --stems-dir demo/stems --lyrics-file demo/lyrics.lrc --vocals retime -o demo/shanty-retime.wav
```

Other variants: `--minor --transpose 9` (A minor), `--meter 3` (waltz time),
`--pickup`, `--bpm 70`. `--hard` makes the test singer more human (vibrato, slides, a sharp tuning,
a drifting tempo and some band bleed in the vocal stem); the tests check the
melody still comes through note for note.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests use the generated test song, so they need FluidSynth and a GM
soundfont, and Rubber Band for the `retime` test. They do not download
anything and do not need PyTorch.

## Layout

```
shantify               one-command wrapper (local install or Docker)
shantifier/
  cli.py               command line
  pipeline.py          runs and caches the stages
  download.py          yt-dlp / ffmpeg
  separate.py          Demucs
  analysis.py          beats, bar lines, key, melody notes
  lyrics.py            Whisper, lyric files, call-and-response sheet
  transform.py         the shanty plan: swing, mode, chords, phrase roles
  arrange.py           General MIDI band arrangement
  render.py            FluidSynth render and mix
  vocals/              pluggable singing backends
tools/make_test_song.py
tests/
```
