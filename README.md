# Shantifier

Give it a YouTube link or an audio file, get back the song as a sea shanty:
the same words and tune, sung by a shantyman and crew over a new shanty band.

```bash
./shantify "https://www.youtube.com/watch?v=VIDEO_ID"
```

That writes `VIDEO_ID-shanty.wav`, `VIDEO_ID-shanty.mp3` and, when lyrics were
found, `VIDEO_ID-shanty-lyrics.txt` with the words reworked as shantyman and
crew lines.

Audio files on your computer work the same way, with no download step:

```bash
./shantify ~/Music/"Harbour Lights.mp3"     # writes Harbour-Lights-shanty.wav/.mp3
./shantify song.wav
```

WAV, MP3, FLAC, M4A, OGG, Opus and anything else ffmpeg reads are accepted,
including the soundtrack of a video file.

> **Use audio you have the rights to.** Only process recordings you own or are
> licensed to use, and follow YouTube's Terms of Service. Shantifier does not
> host, ship or bundle any audio.

## What it does

The goal is a shanty that is still obviously *that song*: the same words on
the same tune, chanted by a shantyman and his crew over big drums and
stamping feet (`--instruments` brings a folk band back in). Nothing of the original recording is played back by
default: the song is only used for its melody, chords, key, tempo, phrase
structure and lyrics. The drums are synthesised and the voices are new.

| Stage | Tool | What happens |
| --- | --- | --- |
| 1. Download | yt-dlp, ffmpeg | Best audio stream to WAV (`--start`/`--duration` to take part of it). |
| 2. Stems | Demucs `htdemucs` | Splits vocals from the accompaniment. |
| 3. Analysis | librosa (pYIN, beat tracker, chroma) | Beat grid and bar lines, key, and the sung melody as notes. |
| 4. Lyrics | faster-whisper | Words with timings, lined up to the melody notes. |
| 5. Shanty plan | `band.py`, `transform.py`, `form.py` | Pick the kind of shanty band that suits the song, set its meter (swung 6/8, 4/4 or 3/4) and tempo, move to a modal key, lay the lines out in shanty form with the crew answering, new chords. |
| 6. Arrangement | pretty_midi, `percussion.py` | A crew stamping and clapping and two bodhran players, all synthesised. With `--instruments`, also a new band for that kind of shanty (banjo, guitar, harp, concertina, accordion, fiddle, whistle, cello, bass). |
| 7. Vocals | Kokoro-82M (pluggable) | A rough-voiced shantyman sings the verse lines and a crew of six voices, some in harmony, answers. See [Vocals](#vocals). |
| 8. Render | FluidSynth + MuseScore General | The drums get extra low end and a 1.5-second room, the size of a wooden hall or a big pub, the voices a hall of their own; a bus compressor, WAV and MP3. FluidSynth only plays the band with `--instruments`. |

How the song is changed, and what is kept:

- **Melody kept.** The song's own lyrics and tune are what the shanty sings:
  the vocal line's pitches and contour, and its hook, are kept. With
  word-timed lyrics (what Whisper gives), every sung syllable gets its own
  note, so fast lines aren't crammed onto a few long notes. The pitch
  tracker trusts pYIN's own voicing (gated by loudness) rather than its
  confidence score, which is low on rough or breathy pop vocals and used to
  drop most of the singing.
- **Drums only by default.** The shanty is just the crew's voices over the
  drums: stamps, claps and two bodhrans, made bigger, in the room a shanty is sung in.
  `--instruments` adds the band below.
- **Which shanty.** A shanty isn't one sound, so each song gets the band that
  suits it (`--band` picks one); without `--instruments` the band's rhythm
  still sets the drum pattern:

  | Band | Chosen for | What plays |
  | --- | --- | --- |
  | `stomp` | wordy songs (rap) and fast major ones | the pub shanty: voices over stamps on one and three and claps on two and four (on a fast song, a stamp on one and a clap on three), a low bass, and on the crew lines one colour: an accordion chord, a fiddle holding the fifth or a banjo chopping the offbeats |
  | `halyard` | brisk and fast minor songs | a slow pull: a bowed bass under the shantyman with a soft bodhran tip and a quiet cello fifth, one heavy stamp on the first beat, and on the crew lines a swelling concertina or fiddle double stops, cello fifths and a clap halfway through the bar |
  | `forebitter` | minor songs at a walking pace | a minor 6/8 sea ballad: fingerpicked guitar or harp, a cello, a soft bodhran, a tin whistle, fiddle or flute |
  | `capstan` | steady major songs | a 4/4 capstan march: banjo or guitar strumming, bass on one and three, a concertina or fiddle double stops with the crew, bodhran, stamps and claps |
  | `jig` | lively major songs | a 6/8 forecastle jig: a banjo rolling the lilt or a guitar strumming it down and up (under the shantyman, just one soft stroke a beat), accordion or fiddle double stops holding the chords, bass, bodhran DUM-da-da, fiddle or whistle |
  | `waltz` | songs in 3/4 | a sea waltz: harp or guitar arpeggios, concertina, bass |

  Within a band the instruments change from song to song (banjo or guitar,
  fiddle or whistle), so two songs of the same kind still sound different.
- **Rhythm feel.** In the 6/8 bands each beat of the original becomes one
  dotted-quarter beat, so straight eighths turn into long-short pairs; the
  4/4 bands keep it straight. `--style 6/8` or `--style 4/4` picks the meter
  (and a band to suit it) instead.
- **Harmony.** The mode keeps the tune: minor songs stay in natural minor
  (Aeolian); a major song goes Mixolydian (the folk and shanty major, with a
  flat seventh) when its tune hardly touches the seventh, so only the chords
  take the modal colour, and otherwise keeps its major scale. When the key finder can't tell a major key from
  its relative minor, the tune decides: the note its phrases come to rest on
  is home, as long as that key also fits the notes the tune and band use.
  `--mode` picks Dorian, Aeolian, Mixolydian or keeps the original.
  Chords are re-picked from the new mode to fit the tune, one every two bars
  of 6/8 or every bar of 4/4, and they keep moving (I-IV-V, or i-VII and i-v
  in the minor modes) even when the song sat on one chord.
- **Shanty form.** The lines are laid out the way a shanty is sung, not where
  the song had them: each line starts on a bar line, lines take two or four
  bars, no word is held longer than a bar, and rushed words get at least an
  eighth note per syllable. Words a pop singer sings an eighth early and holds
  across the beat are moved onto the beat. Every line keeps its own tune; only
  a line spoken on a single note gets one (same rhythm and words, up to the
  fifth and back down). Lines the song repeats (its chorus or hook) go to
  the crew and are sung to the same tune and chords every time, with the whole
  company (shantyman and crew) on them. A shantyman line longer than four bars
  is split in two at a breath or a comma (never mid-phrase). The shantyman's
  other lines come in pairs, and after each pair (or a single long line, or
  the last line, but never just before the chorus) the crew answers, no more
  than a bar after him, once his sentence is finished (it waits while a line
  runs on into the next with under 0.3 s between, starts with a word like
  "of" or "cause", or ends on one like "the"), though never more than eight
  bars after its last answer. A line of one or two words ("oh") isn't
  answered. The answer is a whole phrase from the
  end of the song's own hook (the line it repeats most): from the line's
  start, a breath or a comma, up to nine syllables, sung to the hook's own
  notes and rhythm in two bars of 6/8 (one of 4/4; a phrase too quick for
  that is re-timed so that every word is still sung), with the band's chord
  holding its last note. So a song whose hook is "why do you always take and
  never give" gets the crew answering with that phrase. A song that repeats
  no whole line still gets one refrain the whole way through: the end of the
  line that shares the most words with the others ("when we get scared to
  live" / "when we get scared to love"), or else of its first line, which is
  often its title. The shantyman sings alone for about ten seconds at most
  before the crew comes back in, at the end of a line, never inside one. Notes are kept as the
  song sang them; only a lone pitch-tracker spike is moved back by octaves.
  Without lyrics, phrases are found from breaths, held notes and bar lines,
  and alternate between shantyman and crew. (`--vocals retime` keeps the
  song's own timeline, since it moves the original singer.)
- **The band.** It starts with the crew stamping alone, then the band comes
  in, and its lead instrument (fiddle, whistle, cello or harmonica) plays the
  song's hook before anyone sings. Under the shantyman it thins out so his
  words carry, and the lead echoes the end of his line in the rest after it;
  on the crew lines everyone plays, the crew claps, and with singers the
  crew carries the tune alone (the band doubles it only when nobody sings).
  The last chorus opens with the band out, just the crew's voices, stamps
  and claps, for two bars. Guitar and banjo chords are strummed (each
  string a few milliseconds apart, down and up); concertinas and bowed
  strings speak a touch early, since they are slow to sound. It ends on a
  held chord and one last stamp. The bodhran, stamps and claps are
  synthesised, not samples.
- **Waltz time.** Songs in 3/4 are detected and become a sea waltz; with
  `--style 6/8` each bar is regrouped into one bar of 6/8 instead.
- **Tempo.** Taken from the song and kept at a work-song pace (at most 118
  dotted-quarter beats a minute for the jig, 108 for the sea ballad, 128
  for the capstan march, 150 for the waltz and 160 for the stomp and the
  halyard, which stamp on every other beat when it's fast); `--tempo`
  overrides it.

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
sudo apt install ffmpeg fluidsynth musescore-general-soundfont-lossless fluid-soundfont-gm rubberband-cli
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
(about 1.6 GB for the default `large-v3-turbo`, which hears more of the sung
words than `small`; `--whisper-model small` is a 500 MB download). Separation takes a few minutes per song on a CPU and
seconds on a GPU. Use `--start 30 --duration 60` to try a minute of a song.

If YouTube downloads start failing, update yt-dlp: `pip install -U "yt-dlp[default,deno]"`.

The MuseScore General soundfont (MIT license) has much better squeezebox,
fiddle and whistle sounds than FluidR3; Shantifier uses it when it's
installed. On macOS, download `MuseScore_General.sf2` from MuseScore and pass
`--soundfont`.

### The singing voice

The first run downloads the singing voice once, about 350 MB, into
`~/.cache/shantifier/kokoro/` (or run `./shantify voice install kokoro`
yourself first). It's [Kokoro-82M](https://github.com/hexgrad/kokoro) by
hexgrad, an open text-to-speech model under the Apache-2.0 license, which
Shantifier makes sing (see [Vocals](#vocals)). It comes from the kokoro-onnx
project's GitHub release and is checked against pinned SHA-256 sums. If the
download isn't possible the shanty is made instrumental instead;
`--no-voice-download` skips it.

### Optional: a DiffSinger voicebank

To use a DiffSinger voicebank instead (`--vocals diffsinger`), install one once:

```bash
./shantify voice install chiaki     # Docker or local; same as: shantify-voice install chiaki
```

It shows the voicebank's terms of use and asks you to accept them (or pass
`--accept-terms` after reading them), then downloads about 450 MB from the
voicebank's official Hugging Face page into `~/.cache/shantifier/voicebanks/`
and its vocoder into `~/.cache/shantifier/vocoders/`, checking both against
the published checksums. Nothing is added to this repository.

## Options

```
shantify SOURCE [-o OUT.wav] [--start S] [--duration S]
         [--band stomp|halyard|forebitter|capstan|jig|waltz] [--style auto|6/8|4/4] [--mode auto|dorian|aeolian|mixolydian|keep] [--tempo BPM]
         [--vocals auto|speak|soulx|kokoro|none|diffsinger|retime|command|module:Class] [--vocal-cmd TEMPLATE] [--vocal-gain DB] [--reverb 1]
         [--delivery chant|spoken|sung] [--instruments]
         [--voices auto|women|men] [--layout auto|bars|form] [--looseness 1] [--lead-voice af_kore] [--grit 0.6] [--crew-size N] [--voice-center MIDI] [--no-voice-download]
         [--voicebank DIR] [--vocoder DIR] [--voice-depth 0.8] [--ds-steps 20]
         [--stems-dir DIR] [--lyrics-file FILE.lrc|.txt] [--no-lyrics]
         [--whisper-model large-v3-turbo] [--language en] [--demucs-model htdemucs]
         [--soundfont FILE.sf2] [--work-dir DIR] [--force] [--no-mp3]
```

- `SOURCE` is a YouTube URL (anything yt-dlp supports) or a local audio file
  (WAV, MP3, FLAC, M4A, OGG, or anything ffmpeg reads). Shantifier tells them
  apart by themselves: a path that exists is a file, and a link is downloaded
  with yt-dlp. Output is named after the video ID or the file name.
- Each stage caches its output in `shantifier-work/<name>/`, so changing the
  style, mode or tempo re-runs only the fast stages. A different `--demucs-model` redoes the stems,
  and a different `--whisper-model` or `--language` redoes the lyrics. `--force` starts over.
- `--stems-dir` skips Demucs if you already have `vocals.wav` and
  `accompaniment.wav` (or Demucs-style `drums/bass/other.wav`).
- `--lyrics-file` uses your own lyrics instead of transcribing: `.lrc` (timed
  lines), `.txt` (untimed lines), or `.json` in the format the transcription
  step caches as `lyrics.json` (timed words). If Whisper is unavailable the shanty is still made, without
  lyrics.
- The work folder keeps everything in between: `stems/`, `analysis.json`,
  `shanty.json` (the full plan), `band.mid`, `melody.mid`, `notes.json`,
  `band.wav`, `crew_percussion.wav`, `crew_claps.wav`, `vocals_shanty.wav`.

### Comparing the versions

Every way Shantifier has made a shanty is still there, so one song can be
rendered each way and listened to side by side. The stems and lyrics are
cached in the work folder, so after the first run each version only redoes
the plan and the voices. Give each its own output name:

```
SONG=song.mp3
# 1. Words on the song's own tempo and bars, a steady shanty pulse, voices matched to the singers (the default)
shantify $SONG -o 1-bars.wav
# 2. The lines re-laid in shanty form along the song's tune, the crew answering between them
shantify $SONG -o 2-form.wav --layout form
# 3. As 2, but women's voices for every line and words dead on the beat
shantify $SONG -o 3-form-women.wav --layout form --voices women --looseness 0
# 4. As 2, men's voices for every line
shantify $SONG -o 4-form-men.wav --layout form --voices men
# 5. The Kokoro crew singing the tune rather than speaking it
shantify $SONG -o 5-sung-kokoro.wav --vocals kokoro
# 6. The SoulX-Singer model as a chant (after shantify-voice install soulx); --delivery spoken or sung for the others
shantify $SONG -o 6-soulx.wav --vocals soulx
# 7. With the full shanty band instead of drums only (works with any of the above)
shantify $SONG -o 7-band.wav --instruments
```

`--voices women|men`, `--looseness 0|1|2` and `--band`/`--style` combine
with any of these; `--band` or `--style` on its own also picks the shanty
form, since those shape the tune.

## Vocals

The singing stage is pluggable. Everything here runs locally, with no
account.

| `--vocals` | What you hear |
| --- | --- |
| `auto` (default) | `speak`, or `none` if no voice can be installed. |
| `speak` | The lead and crew chant the words in natural speaking voices (Kokoro's men and women, matched to the original's singers), said in rhythm on the shanty's beat rather than sung. See [A spoken chant](#a-spoken-chant). Fast: a few minutes for a song on a CPU. |
| `kokoro` | A shantyman (a deep male voice with some rasp) sings the verse lines; a crew of six other male voices, two a third below in harmony, each with their own timing, tuning and vibrato, sings the answers; on the chorus lines the shantyman sings with them, a little louder than him alone. Fresh singing on the shanty tune: none of the original singer's voice. |
| `soulx` | The same shantyman and crew, sung by [SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer), a real singing model: held notes, slides and sung vowels instead of a speaking voice made to sing. Slower (several seconds of work per second sung on a CPU) and a 2.8 GB download; see [SoulX-Singer](#soulx-singer). |
| `none` | Instrumental shanty. The band's lead instrument plays the shantyman lines; a concertina and a men's "aah" chorus sing the crew lines. |
| `diffsinger` | A local DiffSinger voice sings the reworked lyrics on the shanty tune: one voice for the shantyman lines, four slightly different copies (timbre, tuning, timing) stacked into a crew for the response lines. Free and offline after a one-time voice download; see [Singing voice](#singing-voice-diffsinger). |
| `retime` | The original singer, moved onto the shanty: every beat is re-timed onto the 6/8 swing with Rubber Band, and the notes the mode change moved (for example the major third) are pitch-shifted with formants kept. Local, no account. Best on a clean vocal stem; expect some artefacts on fast or heavily processed vocals. |
| `command` | Runs any program you choose, for example a local singing synthesizer, or a script that calls a cloud singing API. |

### A spoken chant

`--vocals speak` (the default) has Kokoro's speaking voices say the lines
the way they would speak them, with their own stresses and rises and falls,
and changes only two things. Each word starts on its beat of a steady shanty
pulse (a line still starts where the song's did), drawn out or squeezed to
fit, with the rest of the beat a pause; and the voice's intonation is
narrowed by half toward one pitch, so the line is called flat and steady
without being put on a note. Nothing is pitch-corrected afterwards, which is
what keeps it sounding like a person rather than a tuned voice.

By default (`--voices auto`) the voices match the original's singers. For
each lyric line Shantifier measures the singer's pitch in the vocal stem and
asks a voice classifier ([voice-gender-classifier](https://github.com/JaesungHuh/voice-gender-classifier)
by Jaesung Huh, MIT; its 62 MB of weights are downloaded once) whether a man
or a woman sings it, since a man can sing as high as a woman speaks. Pitch
settles the clear cases (below 170 Hz a man, above 420 Hz a woman) and the
classifier the rest; a few stray lines go with the main singer, so a second
singer needs about a sixth of the song. Each singer's register is mapped onto
the speaking range of the same kind of voice (a man singing around 100 Hz is
spoken near 90 Hz, one singing 330 Hz near 150; a woman singing 200 Hz near
140, one singing 700 Hz near 220), and the Kokoro voice nearest that pitch
calls their lines, with the crew the next nearest. In a duet each singer's
lines get their own caller and the crew is mixed, two of the main singer's
kind and one of the other's. The classifier was trained on speech and is
less sure of singing, so it can be wrong about a singer in the middle range
(about 200 to 400 Hz); `--voices women` or `--voices men` gives every line to
one set instead:

- `women`: a shantywoman lead, Kokoro's lowest woman (`af_kore`), and a crew
  of the next three (`bf_emma`, `af_river`, `af_sky`), narrowed toward about 165 Hz.
- `men`: the deepest man (`am_onyx`) and the next three deepest (`bm_lewis`,
  `am_echo`, `am_michael`), narrowed toward about 95 Hz.

Without lyrics, or without the classifier, the women chant.

Every voice is double-tracked: said twice, one take to the left of where
the singer stands and one to the right, the second blended a quarter with a
neighbouring voice so it is a second performance rather than a copy. The
voices get half the usual hall, since a hall's tail fills the pauses between
said words and blurs them. On Bad Side a speech recogniser understood all
but about 5% of the words in the full mix, with either set.
The words don't land dead on the grid, because a person's don't: each line
leans a little early or late, each word drifts a few hundredths of a second
from where the last one landed (never more than 60 ms), words take more or
less of their beat, and the last word of a line is drawn out. The crew moves
together, each a touch off the others. `--looseness 0` puts every word back
on its beat, `--looseness 2` doubles the drift.
`--lead-voice`, `--crew-size` and `--reverb` work as elsewhere.

The chant keeps the original's tempo and its bar lines (`--layout bars`, the
default unless `--style` or `--band` is given). Every lyric line starts in the bar where it was sung, to the
nearest half bar, so the song's sections stay where they were and it runs
about as long as the original. What changes is how the words sit in the
bar: rather than follow the singer's melody, swing and pushes, each line's
syllables go on one even pulse for the whole song, a syllable about every
quarter second (an eighth note at most tempos), the last word drawn out to
the bar line, the way a shantyman calls a line. A line that wouldn't fit
before the next one comes in goes at twice the pace. Melody and harmony
aren't used. The lines the song repeats go to the whole crew; a song that
repeats nothing has the crew join on the last line of every four.

`--layout form` instead re-lays the lines in shanty form, along the song's
own tune, with the crew answering between them. There a wordy song (rap) is laid out tighter: a syllable may take a sixteenth
where that is still sayable, lines may come straight back in on the next
beat, and the crew answers after four bars of calls rather than every two
lines, so the shanty doesn't run two or three times the song's length.

### How Kokoro sings

Kokoro is a speech model, not a singing model, but inside it works the way a
singing synthesizer does: it predicts how long each phoneme lasts and a pitch
and loudness curve, then a decoder turns those into sound. Shantifier adds
those three as inputs to its ONNX graph (the patched copy stays in the
cache), and for every line:

1. turns each word into phonemes with espeak-ng and splits them into
   syllables;
2. lays the syllables on the tune: consonants just before the beat (taking
   at most half of the note before, and a word's final consonants at most
   45% of its note), the vowel held for the note (a vowel over 0.3 s is sung as a run of the same vowel,
   which Kokoro keeps clearer than one long sound), glides between notes and a little vibrato on long ones;
3. asks the model how loud it would say it, lifts the held vowels, and then
   evens out any vowel held over half a second (by up to 8 dB) so it neither
   fades nor swells;
4. puts every sung vowel back on its note with the WORLD vocoder, and only
   the vowels: the consonants stay as Kokoro said them, crossfaded in over
   20 ms, so words stay clear
   ([pyworld](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder),
   MIT): Kokoro takes the pitch it's given only as a hint, so on its own
   about a third of each note drifted off and the lines sounded spoken; now
   over 90% of the vowel time is within a quarter-tone of the note.
   `SHANTIFIER_KOKORO_REPITCH=0` turns it off;
5. renders the shantyman once, roughened (soft clipping, every other cycle
   of the voice a little weaker on vowels, which the ear hears as gravel, a lifted 2-4 kHz
   edge, an irregular 70-120 Hz rattle and a slower flutter in loudness, and
   only a trace of breath, so it reads as a rough voice rather than hiss;
   `--grit 0` turns it off, `1` is roughest, default 0.6), and the crew once
   per voice: most on the tune so it carries, one a third below and a little
   quieter, one an octave down, each 20-60 ms apart and a little rough, then
   spreads them across the stereo field. The shantyman's lines also go to `vocals_lead.wav`, so
   the mix can lift them 5 dB over the voices' level (set against the band
   first, so the lift isn't evened back out), and the band steps
   aside under them however loud the crew is.

The shantyman is the `am_onyx` voice (`--lead-voice` picks another; `a+b`
blends two) and the tune is moved by octaves near F#3 (`--voice-center 54`).
Songs made with it can be used freely: Kokoro is Apache-2.0. Shantifier still
writes a credit line to `<output>-credits.txt`.

What it can't do yet: it's a spoken voice made to sing, so the tone is
still a speaking voice's, held notes are steadier than a trained singer's and
there's no real belting. A true singing model with a male English voice
under an open license would be better; the backend is pluggable for that.

### SoulX-Singer

[SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer) by Soul AI Lab
(Apache-2.0) is a zero-shot singing synthesizer: give it a few seconds of a
voice singing and a score (words on notes), and it sings the score in that
voice. Install it once (about 2.8 GB, checked against its published
checksum; the code is fetched at a pinned commit), with its Python
dependencies:

```bash
pip install 'shantifier[soulx]'
shantify-voice install soulx
shantify song.mp3 --vocals soulx
```

The voices it copies are real men: four from
[VocalSet](https://doi.org/10.5281/zenodo.1442513) (Wilkins, Seetharaman,
Wahl and Pardo, CC BY 4.0). Speaking or chanting, the shantyman is a bass-baritone
and the crew is him, a bass and a baritone, the three deepest speaking
voices in the set, each saying the whole of "Row, Row, Row Your Boat".
Singing, it is the same shantyman with two tenors, each singing both lines
of it. The install takes just those six recordings out of the dataset's
zip on Zenodo and checks them against
pinned checksums; where they sit in each recording, the notes each man
sings and the pitch he says each syllable on are written down in
`shantifier/vocals/vocalset_prompts.json`. Without them (or with
`--soulx-prompts kokoro`), Kokoro sings a shanty line for the model to copy
instead, which sounds more synthetic.

By default the crew chants (`--delivery chant`): each man stays on one
pitch of his own, a monotone speech-rap chant over the drums, and ignores
the tune. The pitch is set by the kind of voice: E2 (82 Hz) for the bass, G2
(98 Hz) for the shantyman and B2 (123 Hz) for the baritone (`CHANT_PITCH`
in `shantifier/vocals/soulx.py`), with only a small rise on
stressed words and a fall at the end of each line. Every voice is double-tracked: the same man sung twice from scratch, one
take to the left of where he stands and one to the right, at the same
level, so each line sounds like a group without the phasing of a copied
take. The words go on a steady shanty pulse rather than the song's own
pushes and pauses: each line still starts where it did, so the song's
sections stay in place, but its syllables fall evenly on the beat (or on
every half beat when a line has many words; in a 6/8 the halves keep their
long-short swing). On Bad Side a speech recogniser understood about
98% of the words, and each man stays close to his one pitch.

`--delivery spoken` speaks the lines over the tune instead, the way a
shantyman calls a line: the model copies each man's
speaking voice, the pitch has no vibrato, the tune's leaps are flattened
toward speech with the voice falling across each line and each syllable,
and no word is held longer than about half a second (the crew holds a
little longer). Said lines sit where these men speak, around A2 (110 Hz;
`--voice-center 46`), with a little more chest. `--delivery sung` gives the
sung version below, with the singing recordings, held notes and vibrato,
an octave or so higher.

After they are sung the voices get a hall of their own, longer than the
band's room (2.4 seconds, starting 35 ms after each word so the word comes
first), so the crew sounds like men heard across a ship's hold rather than
in a booth: `--reverb 0` leaves it off, `--reverb 2` doubles it.

The score goes in as the song's words in ARPAbet (CMU dictionary), one note
at a time, with held notes as continuations of their word. The pitch does
not go in as flat notes: each voice gets a pitch curve drawn the way a
person sings, scooping up into a line, sliding between notes, with vibrato
on held notes, a little wandering and a fall at the end of a line, and each
man moves differently, so the crew sounds like several people rather than a
tuned copy. The curve drops out on s, t, k, f and the other unvoiced
sounds, as a real voice does; held through them, the model voices them and
the words blur. (`--soulx-pitch score` gives the model only the notes; it
then holds each one dead level, which sounds pitch-corrected.) The shantyman
sings the verse lines at 32 flow steps for clear words; the crew, one of
them a third below, answers at `--soulx-steps` (default 16), spread across
the stereo field. On the sample songs a speech recogniser understood every
word of the shantyman's test lines and every note was within a quarter-tone
of the tune. It is slow on a CPU: most of an hour for a three-minute song.
`--crew-size` and `--voice-center` work as for Kokoro.

### Singing voice (DiffSinger)

[DiffSinger](https://github.com/openvpi/DiffSinger) is an open-source singing
synthesizer. Shantifier runs DiffSinger voicebanks in the OpenUtau format
directly with ONNX Runtime, so you don't need OpenUtau. It turns each word into
phonemes (the voicebank's dictionary, then the CMU dictionary, then
letter-to-sound rules), puts consonants just ahead of the beat so vowels land
on it, adds glides and a little vibrato, and moves the tune by octaves into a
singing range (`--voice-center`, default G3).

```bash
./shantify voice install chiaki
./shantify "https://www.youtube.com/watch?v=VIDEO_ID" --vocals diffsinger
```

The recommended voice is **CHiAKi** by Suzukaze Chiaki, an original character
voicebank that doesn't imitate a real singer. It was chosen because its terms
are written out and allow this: songs made with it may be used, also
commercially, with the credit `Vocal: CHiAKi (DiffSinger)`. Shantifier writes
that credit to `<output>-credits.txt`. You may not redistribute the voicebank
itself or train models from it. Its vocoder is Apache-2.0. Read the full terms
at <https://chiaki.ch/en/character/chiaki> before installing.

CHiAKi's natural voice is light and high (best range C3 to G5). Shantifier pushes its timbre
control toward the deep end (`--voice-depth 0.8`; 0 is its natural voice, 1
the deepest) for a lower, boyish shantyman. A true bass-baritone needs a
male voicebank: any OpenUtau DiffSinger voicebank works, so if you have one
whose terms allow this use, install it with
`shantify-voice install /path/to/voicebank.zip` (also `.vb`/`.oudep`) or pass
`--voicebank DIR`. If its vocoder isn't bundled, put the vocoder folder (with
`vocoder.yaml`) in `~/.cache/shantifier/vocoders/` or pass `--vocoder DIR`.

The crew lines are rendered once per crew voice, so they take the longest;
`--ds-steps 10` is faster and `--crew-size 2` lighter.

### Plugging in another singing voice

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

## Credits and licenses

- Singing voice: [Kokoro-82M](https://github.com/hexgrad/kokoro) by hexgrad,
  Apache-2.0; ONNX export by [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx).
  Downloaded at first use, never stored in this repository.
- Singing model (`--vocals soulx`): [SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer)
  by Soul AI Lab, Apache-2.0. Downloaded by `shantify-voice install soulx`,
  never stored in this repository.
- Voices for SoulX-Singer: [VocalSet](https://doi.org/10.5281/zenodo.1442513)
  by Julia Wilkins, Prem Seetharaman, Alison Wahl and Bryan Pardo, CC BY 4.0.
  Seven recordings are downloaded at install time, never stored here.
- Telling singers apart: [voice-gender-classifier](https://github.com/JaesungHuh/voice-gender-classifier)
  by Jaesung Huh, MIT (an ECAPA-TDNN, model code adapted in `shantifier/singers.py`).
  Its weights are downloaded from Hugging Face at first use and checked against a
  pinned SHA-256, never stored in this repository.
- Instrument sounds: MuseScore General soundfont (MIT), or FluidR3_GM (MIT).
- The stamping and clapping are synthesised by Shantifier; no samples.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests use the generated test song, so they need FluidSynth and a GM
soundfont, and Rubber Band for the `retime` test. They do not download
anything and do not need PyTorch or the Kokoro model. The DiffSinger tests run against a tiny
stand-in voicebank in `tests/data/fake_voicebanks/` (its "vocoder" plays sine
waves, so the tests can check every sung pitch); regenerate it with
`python tests/fake_voicebank.py`.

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
  form.py              shanty form: lines on bar lines, calls in pairs, the crew answering with the song's hook or one refrain from its words
  arrange.py           the new band, as General MIDI, plus the stamp and clap pattern
  percussion.py        synthesised bodhran and crew stamping and clapping
  render.py            FluidSynth render and the mix (room, compressor)
  vocals/              pluggable singing backends (kokoro.py, soulx.py, diffsinger.py, retime.py, command.py)
  voices.py            shantify-voice: installs Kokoro and DiffSinger voicebanks
tools/make_test_song.py
tests/
```
