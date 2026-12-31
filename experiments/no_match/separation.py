"""How far apart the scores are with and without the right product, and the errors behind that.

Written after the first result, to check it. It computes the leaders again in a simpler way.

usage: uv run python experiments/no_match/separation.py FOLDER
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parents[1] / "catalog_scale"))
from catalog import (
    QUERY_SETS,
    SIZES,
    WEIGHTS,
    benchmark,
    descriptions,
    gallery,
    ids,
    paths,
    queries,
)

from catalog_search.baselines import LexicalIndex

IMAGES = Path("data/abo/images/small")
SAMPLE, SIDE = 40, 190


def area(good: np.ndarray, bad: np.ndarray) -> float:
    """Chance that a random right first product scores above a random wrong one."""
    ordered = np.sort(bad)
    below = np.searchsorted(ordered, good, "left") + np.searchsorted(ordered, good, "right")
    return float(below.mean() / 2 / len(bad))


out: dict[str, dict[str, object]] = {}
for size in (SIZES[0], SIZES[-1]):
    lexical = LexicalIndex(descriptions[:size])
    for name in QUERY_SETS:
        rows, vectors, texts = queries(name)
        values = []
        for query, row, text in zip(vectors, rows, texts, strict=True):
            scores = gallery[:size] @ query
            if name != "image":
                scores = scores + WEIGHTS.lexical * lexical.scores(text)
            first = int(scores.argmax())
            own, scores[row] = scores[row], -np.inf
            other = int(scores.argmax())
            values.append((first == row, own, scores[other], other))
        right = np.array([v[0] for v in values])
        own, absent = (np.array([v[i] for v in values], float) for i in (1, 2))
        present = np.maximum(own, absent)
        entry: dict[str, object] = {
            "area_under_curve_score": round(area(present[right], absent), 4),
            "median_score": {
                "right_product_first": round(float(np.median(present[right])), 4),
                "right_product_hidden": round(float(np.median(absent)), 4),
            },
        }
        for recall in (0.25, 0.5):
            limit = np.sort(present[right])[::-1][min(int(recall * len(right)), right.sum() - 1)]
            hits, wrong, false = (
                (present[right] >= limit).sum(),
                (present[~right] >= limit).sum(),
                (absent >= limit).sum(),
            )
            entry[f"at_recall_{recall}"] = {
                "precision": round(float(hits / (hits + wrong + false)), 4),
                "rejected": round(float(1 - false / len(absent)), 4),
            }
            if (name, size, recall) == ("fusion", SIZES[-1], 0.5):
                chosen = np.random.default_rng(0).permutation(np.flatnonzero(absent >= limit))[
                    :SAMPLE
                ]
                shown = [(int(rows[q]), int(values[q][3])) for q in chosen]
        out.setdefault(str(size), {})[name] = entry
        print(size, name, json.dumps(entry), flush=True)
(Path(__file__).parent / "separation.json").write_text(json.dumps(out, indent=1) + "\n")

target = Path(sys.argv[1])
target.mkdir(parents=True, exist_ok=True)
for sheet in range(0, SAMPLE, 20):
    canvas = Image.new("RGB", (4 * (3 * SIDE + 20), 5 * (SIDE + 16)), "white")
    draw = ImageDraw.Draw(canvas)
    for place, (row, other) in enumerate(shown[sheet : sheet + 20]):
        x, y = place % 4 * (3 * SIDE + 20), place // 4 * (SIDE + 16)
        draw.text((x + 2, y + 1), f"{sheet + place}: query | hidden | accepted", fill="black")
        for column, path in enumerate((benchmark[row].query_image.path, paths[row], paths[other])):
            with Image.open(IMAGES / path) as photo:
                small = photo.convert("RGB")
            small.thumbnail((SIDE - 4, SIDE - 4))
            canvas.paste(small, (x + column * SIDE, y + 14))
    canvas.save(target / f"accepted_{sheet // 20}.png")
listed = [{"number": n, "hidden": ids[r], "accepted": ids[o]} for n, (r, o) in enumerate(shown)]
(target / "accepted.json").write_text(json.dumps(listed, indent=1) + "\n")
