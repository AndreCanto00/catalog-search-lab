"""Count three-letter sequences in train titles, then check the guess on v1 validation titles."""

import argparse
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

from catalog_search.data.abo import load_manifest
from catalog_search.data.schema import Product
from catalog_search.language import MODEL, detect, trigrams

LATIN = ("en", "cs", "de", "es", "fr")
MIN_COUNT = 5  # in all languages together; rarer sequences add size, not accuracy
SHORT_WORDS = 3


def titles(products: list[Product]) -> list[tuple[str, str]]:
    english = [("en", p.title) for p in products]
    other = [((p.title_other_language or "")[:2], p.title_other or "") for p in products]
    return [(language, html.unescape(text)) for language, text in english + other if text]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/language.json"))
    options = parser.parse_args()
    v1, v2 = (load_manifest(Path(p)) for p in ("benchmark", "benchmark/v2"))

    counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for language, text in titles([p for p in v1 + v2 if p.split == "train"]):
        if language in LATIN:
            counts[language].update(trigrams(text))
    total = sum(counts.values(), Counter())
    model = {
        language: {t: n for t, n in sorted(counts[language].items()) if total[t] >= MIN_COUNT}
        for language in LATIN
    }
    MODEL.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")) + "\n")

    validation = titles([p for p in v1 if p.split == "validation"])
    result = {}
    for name, size in (("whole_title", None), (f"first_{SHORT_WORDS}_words", SHORT_WORDS)):
        guesses: defaultdict[str, Counter[str]] = defaultdict(Counter)
        for language, text in validation:
            guesses[language][detect(" ".join(text.split()[:size]))] += 1
        result[name] = {
            language: {
                "titles": seen.total(),
                "correct": round(seen[language] / seen.total(), 4),
                "guesses": dict(seen.most_common(4)),
            }
            for language, seen in sorted(guesses.items())
        }
    options.output.write_text(json.dumps(result, indent=1) + "\n")
    for name, languages in result.items():
        print(name, {language: r["correct"] for language, r in languages.items()})


if __name__ == "__main__":
    main()
