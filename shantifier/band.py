"""Which shanty band plays a song.

A shanty isn't one sound. The working songs of a sailing ship came in kinds,
and folk bands play them in different ways, so each song gets the band that
suits its tempo, key and feel instead of one fixed accompaniment:

* **stomp**: the modern "pub" shanty, 4/4. Mostly voices over a stamping crew
  (stamp, clap), a deep bass and little else; at a fast tempo the stamps
  fall on every other beat. Suits wordy songs (rap) and fast major ones.
* **capstan**: a marching 4/4 for walking the capstan round: strummed banjo
  or guitar, a concertina holding the chords, bass on one and three,
  bodhran. Suits steady major-key songs.
* **halyard**: a slow pull, 4/4 felt in long bars: a bowed bass and cello
  under the shantyman, the crew heaving on the first beat with a
  concertina swelling under them. Suits brisk and fast minor-key songs,
  felt at half their pulse.
* **jig**: the 6/8 forecastle jig: guitar strumming the lilt, fiddle,
  accordion holding the chords, bodhran DUM-da-da. Suits lively major songs.
* **forebitter**: a minor 6/8 ballad, the song sailors sang off watch:
  fingerpicked guitar or harp, cello, a tin whistle. Suits minor songs at a
  walking tempo.
* **waltz**: songs in 3/4 keep their lilt as a sea waltz: harp or guitar
  arpeggios, concertina, bass on one.

The choice is made from the song itself; ``--band`` overrides it. Each band
also varies its instruments from song to song (banjo or guitar, fiddle or
whistle...) so two songs in the same kind still sound different.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

# General MIDI programs (MuseScore General has good ones for all of these).
ACCORDION, HARMONICA, BANDONEON = 21, 22, 23
NYLON_GUITAR, STEEL_GUITAR = 24, 25
ACOUSTIC_BASS = 32
VIOLIN, CELLO, CONTRABASS = 40, 42, 43
HARP = 46
CHOIR = 52
FLUTE, WHISTLE = 73, 78
BANJO = 105


@dataclass(frozen=True)
class Band:
    name: str
    meter: str  # "6/8", "4/4" or "3/4"
    max_bpm: float
    rhythm: tuple[int, ...]  # strummed or picked instrument choices
    chords: tuple[int, ...]  # sustained chord instrument choices
    lead: tuple[int, ...]  # the instrument that plays the hook and the echoes
    bass: tuple[int, ...]
    blurb: str


BANDS = {
    "stomp": Band("stomp", "4/4", 160, (BANJO, STEEL_GUITAR, 0), (ACCORDION, VIOLIN), (VIOLIN, HARMONICA), (ACOUSTIC_BASS, CONTRABASS), "a stamping pub shanty: voices, stamps, claps and a deep bass"),
    "capstan": Band("capstan", "4/4", 128, (BANJO, STEEL_GUITAR), (BANDONEON, ACCORDION), (VIOLIN, HARMONICA, WHISTLE), (ACOUSTIC_BASS,), "a capstan march: strummed banjo or guitar, concertina, bass and bodhran"),
    "halyard": Band("halyard", "4/4", 160, (0,), (BANDONEON, ACCORDION), (CELLO, WHISTLE, VIOLIN, HARMONICA), (CONTRABASS,), "a slow halyard pull: bowed bass and cello, the crew heaving on the beat"),
    "jig": Band("jig", "6/8", 118, (STEEL_GUITAR, BANJO), (ACCORDION, BANDONEON), (VIOLIN, WHISTLE, FLUTE), (ACOUSTIC_BASS,), "a forecastle jig: guitar, fiddle, accordion and bodhran in 6/8"),
    "forebitter": Band("forebitter", "6/8", 108, (NYLON_GUITAR, HARP), (ACCORDION, BANDONEON), (WHISTLE, VIOLIN, FLUTE), (ACOUSTIC_BASS,), "a minor 6/8 sea ballad: fingerpicked guitar or harp, cello, tin whistle"),
    "waltz": Band("waltz", "3/4", 150, (HARP, NYLON_GUITAR), (ACCORDION, BANDONEON), (VIOLIN, WHISTLE), (ACOUSTIC_BASS,), "a sea waltz: harp or guitar arpeggios, concertina and bass"),
}


def choose_band(tempo: float, is_major: bool, meter: int, notes_per_second: float) -> str:
    """The band that suits a song: its tempo (beats per minute), key, meter
    (beats per bar) and how wordy it is (sung notes per second)."""
    if meter == 3:
        return "waltz"
    if notes_per_second >= 3.5:
        return "stomp"  # wordy: voices and stamps, the band out of the way
    if not is_major:
        return "halyard" if tempo >= 118 else "forebitter"
    if tempo >= 142:
        return "stomp"  # fast: stamps on every other beat
    return "capstan" if tempo < 116 else "jig"


def band_for_style(style: str, is_major: bool) -> str:
    """The band when the user picked a meter rather than a band."""
    if style == "6/8":
        return "jig" if is_major else "forebitter"
    if style == "3/4":
        return "waltz"
    return "capstan" if is_major else "halyard"


def pick(choices: tuple[int, ...], key: int, salt: int = 0) -> int:
    """One of a band's instrument choices, fixed for a song (``key``) so a
    re-run sounds the same, but different from song to song."""
    digest = hashlib.blake2b(f"{key}:{salt}".encode(), digest_size=4).digest()
    return choices[int.from_bytes(digest, "big") % len(choices)]
