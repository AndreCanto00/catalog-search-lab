"""Guess the language of a query, for monitoring only. Search results never depend on it.

The writing system decides for Arabic, Hindi, Japanese, Chinese and Korean. Languages in the Latin
alphabet are told apart by three-letter sequences counted in titles of the train splits; see
catalog_search.training.language.
"""

import json
import math
import re
import unicodedata
from collections import Counter
from functools import cache
from pathlib import Path

MODEL = Path(__file__).with_name("language.json")
SCRIPTS = {
    "ARABIC": "ar",
    "DEVANAGARI": "hi",
    "HIRAGANA": "ja",
    "KATAKANA": "ja",
    "CJK": "zh",
    "HANGUL": "ko",
}
OTHER_SCRIPT = 0.2  # titles keep brand names in Latin letters, so a fifth is enough
WORD = re.compile(r"[^\W\d_]+")


def trigrams(text: str) -> list[str]:
    padded = [f"_{word}_" for word in WORD.findall(text.casefold())]
    return [word[i : i + 3] for word in padded for i in range(len(word) - 2)]


@cache
def _model() -> dict[str, dict[str, int]]:
    loaded: dict[str, dict[str, int]] = json.loads(MODEL.read_text())
    return loaded


def _latin(text: str, counts: dict[str, dict[str, int]]) -> str:
    found = trigrams(text)
    vocabulary = len(set().union(*counts.values()))
    scores = {
        language: sum(math.log(known.get(t, 0) + 1) for t in found)
        - len(found) * math.log(sum(known.values()) + vocabulary)
        for language, known in counts.items()
    }
    return max(scores, key=lambda language: scores[language])


def _script(letter: str) -> str:
    return unicodedata.name(letter, "?").split()[0].split("-")[0]


def detect(text: str) -> str:
    """A language code from a short fixed list, or "other"."""
    words = [word for word in text.split() if any(c.isalpha() for c in word)]
    foreign = [w for w in words if any(c.isalpha() and _script(c) != "LATIN" for c in w)]
    if foreign and len(foreign) >= OTHER_SCRIPT * len(words):
        scripts = Counter(_script(c) for word in foreign for c in word if c.isalpha())
        del scripts["LATIN"]
        # Japanese mixes its own letters with Chinese characters; Chinese never uses them.
        if scripts["HIRAGANA"] + scripts["KATAKANA"]:
            return "ja"
        return SCRIPTS.get(scripts.most_common(1)[0][0], "other")
    # Units and codes such as "12 x 34 cm" say nothing about the language.
    if max(map(len, WORD.findall(text)), default=0) < 3:
        return "other"
    return _latin(text, _model())
