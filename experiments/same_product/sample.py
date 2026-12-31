"""Choose the pairs, and make contact sheets and a page to label them.

usage: uv run python experiments/same_product/sample.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parents[1] / "catalog_scale"))
from catalog import gallery, ids, paths

from catalog_search.data.abo import read_listings

HERE, OUT = Path(__file__).parent, Path("artifacts/same_product")
IMAGES = Path("data/abo/images/small")
EDGES, EACH, SHEET, SIDE = (-1.0, 0.90, 0.95, 0.985, 1.01), 25, 20, 230
FIELDS = ("brand", "model_name", "model_number", "color", "style", "material", "item_shape")
OUT.mkdir(parents=True, exist_ok=True)

s = np.load("artifacts/verifier/searches.npz")
count, rng = int(s["train"]), np.random.default_rng(0)
used: set[int] = set()
pairs = []
for split, searches in (("train", range(count)), ("validation", range(count, len(s["rows"])))):
    options: list[list[tuple[int, int]]] = [[] for _ in EDGES[1:]]
    for q in searches:
        own = int(s["rows"][q])
        for other in [int(r) for r in s["top"][q] if r != own][:10]:
            cosine = float(gallery[own] @ gallery[other])
            options[int(np.searchsorted(EDGES, cosine, "right")) - 1].append((own, other))
    chosen = []
    for level in reversed(range(len(options))):
        taken = 0
        for place in rng.permutation(len(options[level])):
            pair = options[level][place]
            if used & set(pair):
                continue
            used |= set(pair)
            chosen.append({"level": level, "available": len(options[level]), "rows": pair})
            taken += 1
            if taken == EACH:
                break
        assert taken == EACH
    pairs += [{"split": split, **chosen[i]} for i in rng.permutation(len(chosen))]

wanted = {ids[r] for p in pairs for r in p["rows"]}
data: dict[str, dict[str, str]] = {}
for listing in read_listings(Path("data/abo")):
    item = listing["item_id"]
    if item not in wanted:
        continue
    names = listing["item_name"]
    english = [n["value"] for n in names if n["language_tag"].startswith("en")]
    if item in data and (data[item]["english"] or not english):
        continue
    facts = {"title": (english or [names[0]["value"]])[0], "english": "yes" if english else ""}
    for field in FIELDS:
        if listing.get(field):
            facts[field] = str(listing[field][0]["value"])[:80]
    if size := listing.get("item_dimensions"):
        facts["size"] = " x ".join(
            f"{size[k]['normalized_value']['value']:g}"
            for k in ("length", "width", "height")
            if k in size and "normalized_value" in size[k]
        )
    if weight := listing.get("item_weight"):
        facts["weight"] = f"{weight[0].get('normalized_value', weight[0])['value']:g} lb"
    data[item] = facts

records = []
for number, pair in enumerate(pairs):
    left, right = pair["rows"]
    records.append(
        {
            "number": number,
            "split": pair["split"],
            "a": ids[left],
            "b": ids[right],
            "main_photo_cosine": round(float(gallery[left] @ gallery[right]), 4),
            "similarity_range": pair["level"],
            "pairs_in_range": pair["available"],
        }
    )
(HERE / "pairs.json").write_text(json.dumps(records, indent=1) + "\n")

shown = []
for record, pair in zip(records, pairs, strict=True):
    sides = [
        {"photo": paths[r], **{k: v for k, v in data[ids[r]].items() if k != "english"}}
        for r in pair["rows"]
    ]
    shown.append({"number": record["number"], "split": record["split"], "sides": sides})
(OUT / "shown.json").write_text(json.dumps(shown, indent=1, ensure_ascii=False) + "\n")
for start in range(0, len(shown), SHEET):
    canvas = Image.new("RGB", (4 * (2 * SIDE + 16), 5 * (SIDE + 16)), "white")
    draw = ImageDraw.Draw(canvas)
    for place, item in enumerate(shown[start : start + SHEET]):
        x, y = place % 4 * (2 * SIDE + 16), place // 4 * (SIDE + 16)
        draw.text((x + 2, y + 1), str(item["number"]), fill="red")
        for column, side in enumerate(item["sides"]):
            with Image.open(IMAGES / side["photo"]) as photo:
                small = photo.convert("RGB")
            small.thumbnail((SIDE - 4, SIDE - 4))
            canvas.paste(small, (x + column * SIDE, y + 14))
    canvas.save(OUT / f"sheet_{start // SHEET}.png")

mine = [x for x in shown if x["split"] == "validation"]
for item in mine:
    for side in item["sides"]:
        side["photo"] = "../../" + str(IMAGES / side["photo"])
page = (HERE / "label.html").read_text()
data_text = json.dumps(mine, ensure_ascii=False).replace("<", "\\u003c")
(OUT / "label.html").write_text(page.replace("/*PAIRS*/[]", data_text))
print(len(records), "pairs;", len(mine), "in", OUT / "label.html")
