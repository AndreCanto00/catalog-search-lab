"""Training products, batches and photo crops for fine-tuning the encoder."""

from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from catalog_search.data.abo import load_manifest
from catalog_search.data.schema import Product

RUN = 8  # products of one type that stay together in a batch


def training_products(benchmark: Path) -> list[Product]:
    """The train splits of protocols v1 and v2. Raises if they touch a held-out product or photo."""
    products = load_manifest(benchmark) + load_manifest(benchmark / "v2")
    train = [p for p in products if p.split == "train"]
    check_no_leak(train, [p for p in products if p.split != "train"])
    return train


def check_no_leak(train: Sequence[Product], held_out: Sequence[Product]) -> None:
    def keys(items: Sequence[Product]) -> set[str]:
        photos = {ref.sha256 for p in items for ref in (p.query_image, p.gallery_image)}
        return photos | {p.product_id for p in items} | {p.title.casefold() for p in items}

    if shared := keys(train) & keys(held_out):
        raise ValueError(f"{len(shared)} held-out products, photos or titles are in training")


def batches(
    products: Sequence[Product], size: int, rng: np.random.Generator, same_type: bool
) -> Iterator[list[int]]:
    """Yield shuffled batches of row numbers; the incomplete last batch is dropped.

    Every other product in a batch is a negative example. With `same_type`, products come in runs of
    one product type, so a chair is also compared with other chairs and not only with shoes.
    """
    order = [int(i) for i in rng.permutation(len(products))]
    if same_type:
        by_type: defaultdict[str, list[int]] = defaultdict(list)
        for row in order:
            by_type[products[row].product_type].append(row)
        runs = [
            rows[start : start + RUN]
            for rows in by_type.values()
            for start in range(0, len(rows), RUN)
        ]
        order = [row for i in rng.permutation(len(runs)) for row in runs[i]]
    for start in range(0, len(order) - size + 1, size):
        yield order[start : start + size]


def random_crop(image: Image.Image, rng: np.random.Generator, smallest: float = 0.5) -> Image.Image:
    """Cut out a random part that covers between `smallest` and all of the photo's area."""
    side = float(np.sqrt(rng.uniform(smallest, 1.0)))
    width, height = max(1, round(image.width * side)), max(1, round(image.height * side))
    left = int(rng.integers(0, image.width - width + 1))
    top = int(rng.integers(0, image.height - height + 1))
    return image.crop((left, top, left + width, top + height))
