"""The single test on v4: 5,000 unused products, added to the catalog of 100,000.

usage: uv run python experiments/rerank/test.py --rehearse   300 validation products, any time
       uv run python experiments/rerank/test.py --lock       write lock.json
       uv run python experiments/rerank/test.py --open-v4    once
"""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "catalog_scale"))
from catalog import MODEL, adapter, benchmark, descriptions, folder, gallery, ids, paths
from products import description
from rerank import DATA, DEPTH, HERE, Array, compare, load, places, probabilities, search

from catalog_search.baselines import LexicalIndex
from catalog_search.data.abo import read_listings
from catalog_search.data.all_photos import load_v4
from catalog_search.encoder import Encoder
from catalog_search.evaluation.harness import environment
from catalog_search.images import decode_image

IMAGES = Path("data/abo/images/small")
LOCK, RESULT = HERE / "lock.json", HERE / "test.json"
NAME = json.loads((HERE / "validation.json").read_text())["choice"]["chosen"]


def digests() -> dict[str, str]:
    files = [HERE / "rerank.py", HERE / "test.py", Path("benchmark/v4/test.jsonl.gz")]
    files += [DATA / f"{NAME}-{seed}.pt" for seed in (0, 1, 2)]
    return {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def photos(encoder: Encoder, files: list[str]) -> Array:
    parts = []
    with ThreadPoolExecutor() as pool:
        for group in batched(files, 512):
            parts.append(
                encoder.images(pool.map(lambda f: decode_image((IMAGES / f).read_bytes()), group))
            )
            print("photos", sum(map(len, parts)), "of", len(files), flush=True)
    return np.concatenate(parts)


def run(products: list[dict[str, str]], keep: Array) -> dict[str, object]:
    """Add the products to the rows of the catalog in keep, and search for each of them."""
    encoder = Encoder()
    encoder.set_models({MODEL: adapter})
    encoder.use(MODEL)
    query = photos(encoder, [p["query"] for p in products])
    main = photos(encoder, [p["gallery"] for p in products])
    title = encoder.texts([p["title"] for p in products])
    catalog = np.concatenate([gallery[keep], main])
    texts = [descriptions[i] for i in keep] + [p["description"] for p in products]
    rows = np.arange(len(keep), len(catalog))
    found = search(
        query, title, [p["title"] for p in products], rows, catalog, LexicalIndex(texts), DEPTH
    )
    values = probabilities(load(NAME), query, title, found, catalog)
    before, after = places(found["top"], rows), places(found["top"], rows, values.mean(0))
    english = np.array([p["language"].startswith("en") for p in products])
    described = np.array([bool(p["description"]) for p in products])
    report: dict[str, object] = {
        "catalog": len(catalog),
        "all": compare(before, after),
        "recall_at_1_change_of_each_seed": [
            compare(before, places(found["top"], rows, v))["recall_at_1"]["change"] for v in values
        ],
    }
    for name, part in (
        ("english_title", english),
        ("other_language", ~english),
        ("with_description", described),
        ("without_description", ~described),
    ):
        if part.any():
            report[name] = compare(before[part], after[part])
    np.savez(
        DATA / ("v4.npz" if "--open-v4" in sys.argv else "rehearsal.npz"),
        before=before, after=after, rows=rows, english=english, values=values,
        query=query, title=title, main=main, **found,
    )  # fmt: skip
    return report


def rehearse() -> None:
    held = [i for i, p in enumerate(benchmark) if p.split == "validation"][:300]
    products = [
        {
            "title": benchmark[i].title,
            "language": "en",
            "query": benchmark[i].query_image.path,
            "gallery": benchmark[i].gallery_image.path,
            "description": benchmark[i].description,
        }
        for i in held
    ]
    keep = np.setdiff1d(np.arange(len(ids)), held)
    report = run(products, keep)
    print(json.dumps(report, indent=1))
    # The same searches with the stored vectors must give the same places.
    rows = np.array(held)
    query, title = (np.load(folder / f"{n}.npy")[rows] for n in ("query_image", "title"))
    texts = [p["title"] for p in products]
    found = search(query, title, texts, rows, gallery, LexicalIndex(descriptions), DEPTH)
    after = places(
        found["top"], rows, probabilities(load(NAME), query, title, found, gallery).mean(0)
    )
    ours = np.load(DATA / "rehearsal.npz")
    print("same places before", float((places(found["top"], rows) == ours["before"]).mean()))
    print("same places after", float((after == ours["after"]).mean()))


def open_v4() -> None:
    if RESULT.exists():
        sys.exit("v4 has been opened already")
    if json.loads(LOCK.read_text()) != digests():
        sys.exit("A locked file has changed")
    test = load_v4(Path("benchmark"))
    wanted = {(p.product_id, p.domain) for p in test}
    text: dict[str, str] = {}
    for listing in read_listings(Path("data/abo")):
        if (listing["item_id"], listing["domain_name"]) in wanted:
            text.setdefault(listing["item_id"], description(listing))
    assert len(text) == len(test)
    assert not {p.product_id for p in test} & set(ids)
    assert not {p.gallery_image.path for p in test} & set(paths)
    products = [
        {
            "title": p.title,
            "language": p.title_language,
            "query": p.query_image.path,
            "gallery": p.gallery_image.path,
            "description": text[p.product_id],
        }
        for p in test
    ]
    report = run(products, np.arange(len(ids)))
    time_ms = json.loads((HERE / "checks.json").read_text())[
        "three_networks_10_candidates_one_cpu_thread"
    ]["p95_ms"]
    low = {k: report[k]["recall_at_1"]["change"][1] for k in ("english_title", "other_language")}
    report["rule"] = {
        "recall_at_1_rises": report["all"]["recall_at_1"]["change"][1] > 0,
        "no_language_group_loses_more_than_0.01": min(low.values()) >= -0.01,
        "adds_less_than_5_ms": time_ms < 5,
    }
    report["environment"] = environment(("numpy", "torch"))
    RESULT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if "--rehearse" in sys.argv:
    rehearse()
elif "--lock" in sys.argv:
    LOCK.write_text(json.dumps(digests(), indent=1) + "\n")
elif "--open-v4" in sys.argv:
    open_v4()
else:
    sys.exit(__doc__)
