"""A rule that finds listings of one item from the main photos and the catalog data.

usage: uv run python experiments/same_product/rule.py             training pairs only
       uv run python experiments/same_product/rule.py --measure   validation pairs, once
"""

import gzip
import json
import re
import sys
from collections.abc import Iterable
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from catalog_search.data.abo import read_listings

HERE, CACHE = Path(__file__).parent, Path("artifacts/same_product/facts.json.gz")
PHOTO_LIMIT = 0.985  # the rule of the verifier experiment

COLORS = {
    "black": "black negro noir nero schwarz zwart preto siyah",
    "white": "white blanco blanc bianco weiß weiss wit",
    "grey": "grey gray gris grigio grau grijs charcoal silver argent plata plateado slate",
    "blue": "blue azul bleu blu blau blauw navy teal turquoise marino lacivert",
    "red": "red rojo rouge rosso rot rood burgundy maroon cherry",
    "green": "green verde vert grün groen olive mint seafoam",
    "brown": "brown marrón marron marrone braun bruin tan coffee espresso walnut chocolate cognac",
    "beige": "beige cream ivory natural oak camel sand birch",
    "pink": "pink rosa rose roze magenta blush",
    "yellow": "yellow amarillo jaune giallo gelb geel gold golden",
    "orange": "orange naranja arancione oranje",
    "purple": "purple morado violet viola lila violett lavender",
}
COLOR = {word: name for name, words in COLORS.items() for word in words.split()}
WORD = re.compile(r"[^\W\d_]+")
CODE = re.compile(r"\([^)]*\)")
SHOES = re.compile(r"SHOE|BOOT|SANDAL|SLIPPER|SNEAKER")
# Words that say how much, in which condition or for which market, but not what
AMOUNT = set(
    """renewed pack packs set sets of count ct pc pcs piece pieces oz ounce ounces fl lb lbs pound
    pounds g kg gram grams ml l liter litre liters litres quart quarts gallon gallons gal inch
    inches in ft feet foot cm mm m x w h d by with and for the a an to size small medium large
    extra king queen twin full xl xxl uk us eu amazon brand single pair pairs mil new
    version""".split()
)

Facts = dict[str, Any]


def read_facts(wanted: Iterable[str]) -> dict[str, Facts]:
    """Brand, English titles and colors of the products, over all their listings."""
    if CACHE.exists():
        facts: dict[str, Facts] = json.loads(gzip.decompress(CACHE.read_bytes()))
        if all(item in facts for item in wanted):
            return facts
    facts = {}
    for listing in read_listings(Path("data/abo")):
        entry = facts.setdefault(
            listing["item_id"], {"brand": [], "titles": [], "colors": [], "models": [], "type": ""}
        )
        entry["type"] = listing["product_type"][0]["value"]
        entry["brand"] += [b["value"].casefold() for b in listing.get("brand", [])]
        entry["titles"] += [
            t["value"] for t in listing["item_name"] if t["language_tag"].startswith("en")
        ]
        entry["models"] += [m["value"] for m in listing.get("model_number", [])]
        entry["colors"] += [c["value"] for c in listing.get("color", [])]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(gzip.compress(json.dumps(facts, ensure_ascii=False).encode()))
    return facts


def colors(facts: Facts) -> set[str]:
    """Color names, first from the color field. "Pink gold" is pink, not yellow."""
    for texts in (facts["colors"], facts["titles"]):
        found = {COLOR[w] for w in WORD.findall(" ".join(texts).casefold()) if w in COLOR}
        if found:
            return found - {"yellow"} if len(found) > 1 else found
    return set()


def shoe_models(facts: Facts) -> set[str]:
    """Model codes of shoes, without the size at the end: AZ-KY-352_8 gives az-ky-352."""
    if not SHOES.search(facts["type"]):
        return set()
    codes = [c.strip("()") for title in facts["titles"] for c in CODE.findall(title)]
    named = [c for c in codes if re.search(r"[A-Za-z]", c) and re.search(r"\d{2}", c)]
    named = [c for c in named if not re.search(r"\b(UK|EU|US)\b", c)]
    return {re.sub(r"[_ ]\d+$", "", c).casefold() for c in named}


def content(facts: Facts) -> set[str]:
    """Words of the first English title that name the item: no amounts, colors or codes."""
    if not facts["titles"]:
        return set()
    words = set(WORD.findall(CODE.sub(" ", facts["titles"][0]).casefold()))
    brand = set(WORD.findall(" ".join(facts["brand"])))
    return {w for w in words if w not in AMOUNT and w not in COLOR and w not in brand}


def one_item(a: Facts, b: Facts, cosine: float, photo: float, title: float) -> bool:
    first, second = colors(a), colors(b)
    if first and second and first != second:
        return False
    models = shoe_models(a), shoe_models(b)
    if all(models) and not models[0] & models[1]:
        return False
    left, right = content(a), content(b)
    if not (left and right):
        return cosine >= PHOTO_LIMIT  # no text to compare
    return cosine >= photo and len(left & right) / len(left | right) >= title


def scores(found: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    hits = int((found & truth).sum())
    precision, recall = hits / max(found.sum(), 1), hits / truth.sum()
    return {
        "found": int(found.sum()),
        "right": hits,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(2 * hits / (found.sum() + truth.sum())), 4),
    }


def main() -> None:
    pairs = json.loads((HERE / "pairs.json").read_text())
    claude = json.loads((HERE / "claude_labels.json").read_text())
    facts = read_facts([p[k] for p in pairs for k in "ab"])
    item = {"exact": True, "version": True, "different": False}

    def judge(chosen: list[dict[str, Any]], photo: float, title: float) -> np.ndarray:
        return np.array(
            [
                one_item(facts[p["a"]], facts[p["b"]], p["main_photo_cosine"], photo, title)
                for p in chosen
            ]
        )

    def simple(chosen: list[dict[str, Any]]) -> np.ndarray:
        return np.array([p["main_photo_cosine"] >= PHOTO_LIMIT for p in chosen])

    train = [p for p in pairs if p["split"] == "train" and claude[str(p["number"])] != "unclear"]
    truth = np.array([item[claude[str(p["number"])]] for p in train])
    grid = list(product((0.90, 0.92, 0.94, 0.95, 0.96, 0.97), (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)))
    f1 = {g: scores(judge(train, *g), truth)["f1"] for g in grid}
    top = max(f1.values())
    best = max(g for g in grid if f1[g] == top)  # the strictest of the best
    found = judge(train, *best)
    report: dict[str, Any] = {
        "limits": {"photo": best[0], "title": best[1]},
        "train": {
            "pairs": len(train),
            "one_item": int(truth.sum()),
            "photo_limit_only": scores(simple(train), truth),
            "rule": scores(found, truth),
        },
    }
    for p, x, y in zip(train, found, truth, strict=True):
        if x != y:
            a, b = facts[p["a"]], facts[p["b"]]
            print(
                p["number"], "found" if x else "missed", p["main_photo_cosine"],
                sorted(colors(a)), sorted(colors(b)), sorted(content(a)), sorted(content(b)),
            )  # fmt: skip
    if "--measure" in sys.argv:
        owner = json.loads((HERE / "owner_labels.json").read_text())
        held = [
            p
            for p in pairs
            if p["split"] == "validation"
            and "unclear" not in (claude[str(p["number"])], owner[str(p["number"])])
            and item[claude[str(p["number"])]] == item[owner[str(p["number"])]]
        ]
        truth = np.array([item[claude[str(p["number"])]] for p in held])
        ours, old = judge(held, *best), simple(held)
        rng = np.random.default_rng(0)
        change = []
        for _ in range(2_000):
            d = rng.integers(0, len(held), len(held))
            if truth[d].any():
                change.append(scores(ours[d], truth[d])["f1"] - scores(old[d], truth[d])["f1"])
        report["validation"] = {
            "pairs": len(held),
            "one_item": int(truth.sum()),
            "photo_limit_only": scores(old, truth),
            "rule": scores(ours, truth),
            "f1_change_interval": [round(float(x), 4) for x in np.percentile(change, [2.5, 97.5])],
            "wrong": [
                int(p["number"]) for p, x, y in zip(held, ours, truth, strict=True) if x != y
            ],
        }
        (HERE / "rule.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
