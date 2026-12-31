"""Draw a random sample of the photo-and-title searches that only the larger catalog gets wrong.

usage: uv run python experiments/catalog_scale/errors.py FOLDER
"""

import json
import sys
from pathlib import Path

import numpy as np
from catalog import ADDED, HERE, SIZES, benchmark, descriptions, ids, paths, queries, titles, types
from PIL import Image, ImageDraw

IMAGES = Path("data/abo/images/small")
SAMPLE, PER_SHEET, SIDE = 60, 20, 190
stored = np.load(ADDED / "ranks.npz")
rows, _, _ = queries("fusion")
small, large = (stored[f"served-fusion-{size}"] for size in (SIZES[0], SIZES[-1]))
winner = stored[f"first-fusion-{SIZES[-1]}"]
wrong = np.flatnonzero((small == 1) & (large != 1))
sample = np.random.default_rng(0).permutation(wrong)[:SAMPLE]
target = Path(sys.argv[1])
target.mkdir(parents=True, exist_ok=True)
listed = []
for sheet in range(0, SAMPLE, PER_SHEET):
    canvas = Image.new("RGB", (4 * (3 * SIDE + 20), 5 * (SIDE + 16)), "white")
    draw = ImageDraw.Draw(canvas)
    for place, query in enumerate(sample[sheet : sheet + PER_SHEET]):
        x, y = place % 4 * (3 * SIDE + 20), place // 4 * (SIDE + 16)
        right, wins = int(rows[query]), int(winner[query])
        draw.text((x + 2, y + 1), f"{sheet + place}: query | right | ranked first", fill="black")
        for column, path in enumerate(
            (benchmark[right].query_image.path, paths[right], paths[wins])
        ):
            with Image.open(IMAGES / path) as photo:
                small_photo = photo.convert("RGB")
            small_photo.thumbnail((SIDE - 4, SIDE - 4))
            canvas.paste(small_photo, (x + column * SIDE, y + 14))
        listed.append(
            {
                "number": sheet + place,
                "right": ids[right],
                "right_title": titles[right],
                "first": ids[wins],
                "first_type": types[wins],
                "first_description": descriptions[wins][:160],
            }
        )
    canvas.save(target / f"errors_{sheet // PER_SHEET}.png")
(target / "errors.json").write_text(json.dumps(listed, indent=1, ensure_ascii=False) + "\n")
print(len(wrong), "searches;", HERE.name, "sample of", len(sample))
