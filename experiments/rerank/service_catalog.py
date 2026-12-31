"""The re-ranker in the conditions of the service: 10,000 products, also with the 8-bit encoder.

Written after the v4 test, and used for no choice of the network. All validation products, whose
first half chose the version, and the v4 products together with 5,000 products of the service.

usage: uv run python experiments/rerank/service_catalog.py
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "catalog_scale"))
from catalog import benchmark, descriptions, folder, gallery
from products import description
from rerank import DATA, DEPTH, HERE, Array, compare, load, places, probabilities, search

from catalog_search.baselines import LexicalIndex
from catalog_search.data.abo import read_listings
from catalog_search.data.all_photos import load_v4
from catalog_search.exported import ExportedEncoder
from catalog_search.images import decode_image
from catalog_search.model import ExportedFiles

IMAGES = Path("data/abo/images/small")
held = np.array([i for i, p in enumerate(benchmark) if p.split == "validation"])
second = np.random.default_rng(0).permutation(len(held)) >= len(held) // 2
rows = held
size = len(benchmark)
lexical = LexicalIndex(descriptions[:size])
texts = [benchmark[i].title for i in rows]
report: dict[str, object] = {"catalog": size}


def measure(photo: Array, title: Array) -> dict[str, object]:
    found = search(photo, title, texts, rows, gallery[:size], lexical, DEPTH)
    values = probabilities(load("english"), photo, title, found, gallery[:size])
    before, after = places(found["top"], rows), places(found["top"], rows, values.mean(0))
    return {
        "all": compare(before, after),
        "first_half": compare(before[~second], after[~second]),
        "second_half": compare(before[second], after[second]),
    }


stored = [np.load(folder / f"{n}.npy")[rows] for n in ("query_image", "title")]
report["full_precision"] = measure(*stored)
encoder = ExportedEncoder(ExportedFiles.inside(Path("artifacts/exported-int8")))
with ThreadPoolExecutor() as pool:
    pictures = pool.map(
        lambda i: decode_image((IMAGES / benchmark[i].query_image.path).read_bytes()), rows
    )
    photo = np.concatenate(
        [encoder.run_image(encoder.image_inputs(g)) for g in batched(pictures, 16)]
    )
title = np.concatenate([encoder.run_text(encoder.text_inputs(g)) for g in batched(texts, 16)])
report["8_bit_encoder"] = measure(photo, title)

v4 = load_v4(Path("benchmark"))
saved = np.load(DATA / "v4.npz")
some = np.sort(np.random.default_rng(0).permutation(size)[:5_000])
catalog = np.concatenate([gallery[some], saved["main"]])
wanted = {(p.product_id, p.domain) for p in v4}
text = {
    x["item_id"]: description(x)
    for x in read_listings(Path("data/abo"))
    if (x["item_id"], x["domain_name"]) in wanted
}
own = np.arange(5_000, 10_000)
found = search(
    saved["query"], saved["title"], [p.title for p in v4], own, catalog,
    LexicalIndex([descriptions[i] for i in some] + [text[p.product_id] for p in v4]), DEPTH,
)  # fmt: skip
values = probabilities(load("english"), saved["query"], saved["title"], found, catalog)
report["v4_products_full_precision"] = compare(
    places(found["top"], own), places(found["top"], own, values.mean(0))
)
(HERE / "service_catalog.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report, indent=1))
