"""Group the training photos by kind of shot, without labels, and draw contact sheets.

Subtracting the mean vector of a product should remove what the product is and leave how it was
photographed. The same k-means on the plain vectors is the control. No held-out photo is used.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from catalog_search.encoder import Encoder
from catalog_search.evaluation.harness import environment
from catalog_search.images import decode_image
from catalog_search.model import MODEL_VERSION
from catalog_search.training.data import training_photos, training_products

GROUPS, ROUNDS, SEED = 32, 100, 0
ACROSS, DOWN, SIDE = 8, 3, 128
benchmark, images = Path("benchmark"), Path("data/abo/images/small")
here, saved = Path(__file__).parent, Path("artifacts/training/shot_photos.npz")

products, photos = training_products(benchmark), training_photos(benchmark)
refs, owner, main = [], [], []
for row, (product, entry) in enumerate(zip(products, photos, strict=True)):
    own = [entry.photos[0], product.query_image, *entry.photos[1:]]
    refs += own
    owner += [row] * len(own)
    main += [True] + [False] * (len(own) - 1)
owner, main = np.array(owner), np.array(main)
types = np.unique([p.product_type for p in products], return_inverse=True)[1][owner]
names = np.array([ref.sha256 for ref in refs])

if saved.exists() and np.array_equal(np.load(saved)["sha256"], names):
    vectors = np.load(saved)["vectors"]
else:
    with ThreadPoolExecutor() as pool:
        vectors = Encoder().images(
            pool.map(lambda ref: decode_image((images / ref.path).read_bytes()), refs)
        )
    np.savez(saved, sha256=names, vectors=vectors)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def k_means(x):
    """Spherical k-means with k-means++ starting points."""
    rng = np.random.default_rng(SEED)
    centers = [x[rng.integers(len(x))]]
    distance = 1 - x @ centers[0]
    while len(centers) < GROUPS:
        chance = np.clip(distance, 0, None).astype(np.float64)
        centers.append(x[rng.choice(len(x), p=chance / chance.sum())])
        distance = np.minimum(distance, 1 - x @ centers[-1])
    centers, before = np.stack(centers), None
    for _ in range(ROUNDS):
        label = (x @ centers.T).argmax(1)
        if before is not None and np.array_equal(label, before):
            break
        before = label
        sums = np.zeros_like(centers)
        np.add.at(sums, label, x)
        centers = unit(sums)
    return label


def shared_information(a, b):
    """Normalized mutual information: 0 is unrelated, 1 is the same grouping."""
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)
    table /= table.sum()
    pa, pb = table.sum(1), table.sum(0)
    known = table > 0
    mutual = (table[known] * np.log(table[known] / np.outer(pa, pb)[known])).sum()
    entropy = [-(p[p > 0] * np.log(p[p > 0])).sum() for p in (pa, pb)]
    return round(float(mutual / np.mean(entropy)), 4)


means = np.zeros((len(products), vectors.shape[1]), np.float32)
np.add.at(means, owner, vectors)
means /= np.bincount(owner)[:, None]
grouped = {"residual": k_means(unit(vectors - means[owner])), "plain": k_means(vectors)}

report = {"model": MODEL_VERSION, "photos": len(refs), "products": len(products), "groups": GROUPS}
rng = np.random.default_rng(SEED)
for name, label in grouped.items():
    same = np.bincount(owner * GROUPS + label, minlength=len(products) * GROUPS)
    pairs = np.bincount(owner)
    details = []
    for group in range(GROUPS):
        inside = label == group
        counts = np.bincount(types[inside])
        details.append(
            {
                "group": group,
                "photos": int(inside.sum()),
                "main_photos": round(float(main[inside].mean()), 3),
                "product_types": int((counts > 0).sum()),
                "largest_type_share": round(float(counts.max() / counts.sum()), 3),
            }
        )
    report[name] = {
        "shared_information_with_product_type": shared_information(label, types),
        "shared_information_with_main_or_not": shared_information(label, main.astype(int)),
        "photo_pairs_of_one_product_in_one_group": round(
            float((same * (same - 1)).sum() / (pairs * (pairs - 1)).sum()), 4
        ),
        "groups": details,
    }
    # Each sheet row block is one group: random secondary photos, each of another product.
    for first in range(0, GROUPS, 8):
        sheet = Image.new("RGB", (ACROSS * SIDE, 8 * (DOWN * SIDE + 18)), "white")
        draw = ImageDraw.Draw(sheet)
        for block, group in enumerate(range(first, first + 8)):
            top = block * (DOWN * SIDE + 18)
            d = details[group]
            draw.text(
                (4, top + 3),
                f"{name} {group}: {d['photos']} photos, {d['main_photos']:.0%} main, "
                f"largest type {d['largest_type_share']:.0%}",
                "black",
            )
            rows = rng.permutation(np.flatnonzero((label == group) & ~main))
            rows = rows[np.unique(owner[rows], return_index=True)[1]]
            for at, row in enumerate(rng.permutation(rows)[: ACROSS * DOWN]):
                photo = decode_image((images / refs[row].path).read_bytes())
                photo.thumbnail((SIDE - 4, SIDE - 4))
                sheet.paste(photo, (at % ACROSS * SIDE, top + 18 + at // ACROSS * SIDE))
        sheet.save(here / f"{name}_{first:02d}.png")

np.savez(saved.with_name("shot_groups.npz"), sha256=names, group=grouped["residual"])
report["environment"] = environment(("numpy", "torch", "transformers"))
(here / "groups.json").write_text(json.dumps(report, indent=1) + "\n")
for name in grouped:
    print(name, {k: v for k, v in report[name].items() if k != "groups"})
    for d in report[name]["groups"]:
        print(d)
