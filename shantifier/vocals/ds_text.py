"""Words to phonemes and syllables for the DiffSinger singer.

English words are looked up in the voicebank's own dictionary first
(``dsdict*.yaml``), then in the CMU Pronouncing Dictionary, and finally
spelled out with a few letter-to-sound rules so an odd word never stops a
render. Phonemes are ARPAbet in lower case (``aa``, ``sh``...), which is
what English DiffSinger voicebanks use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

ARPA_VOWELS = {
    "aa", "ae", "ah", "ao", "aw", "ax", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw",
}  # fmt: skip

# Used when the voicebank lacks a phoneme: try these instead, in order.
ALTERNATIVES = {
    "ax": ["ah"],
    "ah": ["ax", "aa"],
    "ao": ["aa", "ow"],
    "er": ["ah r", "ax r"],
    "oy": ["ow ih", "ao iy"],
    "aw": ["aa uh", "ae uw"],
    "ay": ["aa ih", "aa iy"],
    "hh": ["h"],
    "zh": ["sh", "jh"],
    "dx": ["d", "t"],
    "jh": ["d zh", "d"],
    "ch": ["t sh", "t"],
    "ng": ["n"],
    "th": ["f", "t"],
    "dh": ["d", "v"],
    "uh": ["uw", "ah"],
    "y": ["iy"],
    "w": ["uw"],
}

FILLER_SYLLABLE = ["l", "aa"]  # "la" for notes that have no lyric


@dataclass
class Syllable:
    onset: list[str] = field(default_factory=list)
    vowel: str = "aa"
    coda: list[str] = field(default_factory=list)


def clean_word(word: str) -> str:
    return re.sub(r"[^a-z']", "", word.lower().replace("’", "'")).strip("'")


@lru_cache(maxsize=1)
def _cmu() -> dict[str, list[list[str]]]:
    try:
        import cmudict

        return cmudict.dict()
    except Exception:  # the singer still works with the voicebank dictionary and rules
        return {}


def cmu_lookup(word: str) -> list[str] | None:
    prons = _cmu().get(word)
    if not prons:
        return None
    out = []
    for ph in prons[0]:
        base = re.sub(r"\d", "", ph).lower()
        if base == "ah" and ph.endswith("0"):
            base = "ax"  # unstressed schwa
        out.append(base)
    return out


_RULES = [
    ("tion", "sh ax n"), ("igh", "ay"), ("ough", "ao"), ("ight", "ay t"), ("sh", "sh"), ("ch", "ch"),
    ("th", "th"), ("ph", "f"), ("ng", "ng"), ("ck", "k"), ("qu", "k w"), ("wh", "w"), ("ee", "iy"),
    ("ea", "iy"), ("oo", "uw"), ("ai", "ey"), ("ay", "ey"), ("oa", "ow"), ("ou", "aw"), ("ow", "ow"),
    ("oy", "oy"), ("oi", "oy"), ("au", "ao"), ("aw", "ao"), ("ie", "iy"), ("ew", "uw"), ("er", "er"),
    ("ar", "aa r"), ("or", "ao r"), ("ur", "er"), ("ir", "er"),
    ("a", "ae"), ("e", "eh"), ("i", "ih"), ("o", "aa"), ("u", "ah"), ("b", "b"), ("c", "k"), ("d", "d"),
    ("f", "f"), ("g", "g"), ("h", "hh"), ("j", "jh"), ("k", "k"), ("l", "l"), ("m", "m"), ("n", "n"),
    ("p", "p"), ("q", "k"), ("r", "r"), ("s", "s"), ("t", "t"), ("v", "v"), ("w", "w"), ("x", "k s"),
    ("z", "z"),
]  # fmt: skip


def spell_out(word: str) -> list[str]:
    """Rough letter-to-sound rules for words no dictionary knows."""
    w = word.replace("'", "")
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aeiou":
        w = w[:-1]  # silent final e
    out: list[str] = []
    i = 0
    while i < len(w):
        if w[i] == "y":
            out.append("y" if i == 0 else "iy")
            i += 1
            continue
        for pat, phones in _RULES:
            if w.startswith(pat, i):
                out.extend(phones.split())
                i += len(pat)
                break
        else:
            i += 1
    if out and out[-1] not in ARPA_VOWELS and not any(p in ARPA_VOWELS for p in out):
        out.append("ax")
    return out


def syllabify(phones: list[str], vowels: set[str]) -> list[Syllable]:
    """Split a word's phonemes into syllables (one vowel each)."""
    nuclei = [i for i, p in enumerate(phones) if p in vowels]
    if not nuclei:
        return [Syllable(onset=phones[:-1] if phones else [], vowel="ax" if "ax" in vowels else "ah", coda=[])] if phones else []
    sylls: list[Syllable] = []
    start = 0
    for k, v in enumerate(nuclei):
        if k + 1 < len(nuclei):
            between = phones[v + 1 : nuclei[k + 1]]
            # One consonant goes with the next vowel; with more, the first stays here.
            n_coda = 0 if len(between) <= 1 else 1
            end = v + 1 + n_coda
        else:
            end = len(phones)
        sylls.append(Syllable(onset=phones[start:v], vowel=phones[v], coda=phones[v + 1 : end]))
        start = end
    return sylls
