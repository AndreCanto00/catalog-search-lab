"""Precision at fixed recall, and the wrong answers that the region model is most sure of.

Written after the first result, to find out what stops the limit.

usage: uv run python experiments/verifier/errors.py FOLDER
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parents[1] / "catalog_scale"))
from catalog import benchmark, gallery, ids, paths

DATA, IMAGES = Path("artifacts/verifier"), Path("data/abo/images/small")
SURE, SIDE = 40, 190
s, d = np.load(DATA / "searches.npz"), np.load(DATA / "decisions.npz")
count, half = int(s["train"]), d["second_half"]
rows, top = s["rows"][count:], s["top"][count:]
out: dict[str, dict[str, dict[str, float]]] = {}
for name in ("score", "pooled", "patches"):
    right, present, absent = (d[f"{name}-joined-{k}"][half] for k in ("right", "present", "absent"))
    out[name] = {}
    for recall in (0.1, 0.25, 0.5):
        limit = np.sort(present[right])[::-1][int(recall * len(right)) - 1]
        hits, wrong = (right & (present >= limit)).sum(), (~right & (present >= limit)).sum()
        false = (absent >= limit).sum()
        out[name][str(recall)] = {
            "precision": round(float(hits / (hits + wrong + false)), 4),
            "rejected": round(float(1 - false / len(absent)), 4),
            "wrong_with_right_product_present": int(wrong),
            "wrong_with_right_product_hidden": int(false),
        }
    print(name, json.dumps(out[name]))
(Path(__file__).parent / "separation.json").write_text(json.dumps(out, indent=1) + "\n")

searches = np.flatnonzero(half)
sure = searches[np.argsort(-d["patches-joined-absent"][searches], kind="stable")][:SURE]
right = d["patches-joined-present"][half][d["patches-joined-right"][half]]
target = Path(sys.argv[1])
target.mkdir(parents=True, exist_ok=True)
listed = []
for sheet in range(0, SURE, 20):
    canvas = Image.new("RGB", (4 * (3 * SIDE + 20), 5 * (SIDE + 16)), "white")
    draw = ImageDraw.Draw(canvas)
    for place, q in enumerate(sure[sheet : sheet + 20]):
        x, y = place % 4 * (3 * SIDE + 20), place // 4 * (SIDE + 16)
        own, other = int(rows[q]), int(top[q][d["patches-joined-other"][q]])
        value = float(d["patches-joined-absent"][q])
        draw.text((x + 2, y + 1), f"{sheet + place}: query | hidden | {value:.3f}", fill="black")
        for column, path in enumerate((benchmark[own].query_image.path, paths[own], paths[other])):
            with Image.open(IMAGES / path) as photo:
                small = photo.convert("RGB")
            small.thumbnail((SIDE - 4, SIDE - 4))
            canvas.paste(small, (x + column * SIDE, y + 14))
        listed.append(
            {
                "number": sheet + place,
                "hidden": ids[own],
                "accepted": ids[other],
                "probability": round(value, 4),
                "main_photo_cosine": round(float(gallery[own] @ gallery[other]), 4),
            }
        )
    canvas.save(target / f"sure_{sheet // 20}.png")
(target / "sure.json").write_text(json.dumps(listed, indent=1) + "\n")
least = listed[-1]["probability"]
print("right answers above the 40th wrong one:", int((right >= least).sum()), "of", len(right))
