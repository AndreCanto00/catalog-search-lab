"""Data rules of the fine-tuning code. The loss tests run in a child process: torch and FAISS
cannot share a process on macOS (see docs/adr/0002)."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from catalog_search.data.abo import load_manifest
from catalog_search.data.all_photos import held_out_photos, load_v4
from catalog_search.data.gallery import load_gallery
from catalog_search.training.data import (
    batches,
    check_no_leak,
    check_no_photo_leak,
    random_crop,
    training_photos,
    training_products,
)

BENCHMARK = Path(__file__).parent.parent / "benchmark"


@pytest.fixture(scope="module")
def products():
    return training_products(BENCHMARK)


def test_training_uses_only_train_splits(products):
    assert len(products) == 2_009 + 6_237
    assert {p.split for p in products} == {"train"}


def test_a_held_out_photo_in_training_is_rejected(products):
    test = next(p for p in load_manifest(BENCHMARK / "v2") if p.split == "test")
    stolen = products[0].model_copy(update={"query_image": test.gallery_image})
    with pytest.raises(ValueError, match="held-out"):
        check_no_leak([stolen], [test])


def test_all_training_photos_are_free_of_held_out_photos(products):
    photos = training_photos(BENCHMARK)
    assert [entry.product_id for entry in photos] == [p.product_id for p in products]
    assert all(
        entry.photos[0] == p.gallery_image and p.query_image not in entry.photos
        for entry, p in zip(photos, products, strict=True)
    )


def test_a_held_out_extra_photo_or_v4_title_is_rejected(products):
    v4 = load_v4(BENCHMARK)
    held_out = held_out_photos(BENCHMARK, v4)
    photos = training_photos(BENCHMARK)[:1]
    validation = {p.product_id for p in load_manifest(BENCHMARK) if p.split == "validation"}
    from_v3 = next(
        g.photos[1]
        for g in load_gallery(BENCHMARK)
        if g.product_id in validation and len(g.photos) > 1
    )
    from_v4 = next(p.other_photos[0] for p in v4 if p.other_photos)
    for stolen in (from_v3, from_v4, v4[0].query_image):
        leak = photos[0].model_copy(update={"photos": (*photos[0].photos, stolen)})
        with pytest.raises(ValueError, match="held-out photos"):
            check_no_photo_leak(products[:1], [leak], held_out, v4)
    named = products[0].model_copy(update={"title": v4[0].title.upper()})
    with pytest.raises(ValueError, match="v4 title"):
        check_no_photo_leak([named], photos, held_out, v4)


def test_batches_use_each_product_once_and_repeat_with_the_same_seed(products):
    for same_type in (False, True):
        first, again = (
            list(batches(products, 64, np.random.default_rng(1), same_type)) for _ in range(2)
        )
        rows = [row for batch in first for row in batch]
        assert first == again
        assert len(rows) == len(set(rows)) == len(products) // 64 * 64


def test_same_type_batches_hold_more_products_of_one_type(products):
    def pairs(same_type):
        total = 0
        for batch in batches(products, 64, np.random.default_rng(1), same_type):
            _, counts = np.unique([products[row].product_type for row in batch], return_counts=True)
            total += int((counts * (counts - 1)).sum())
        return total

    assert pairs(True) > 1.5 * pairs(False)


def test_crop_keeps_at_least_half_of_the_area():
    image, rng = Image.new("RGB", (200, 100)), np.random.default_rng(0)
    for _ in range(50):
        crop = random_crop(image, rng)
        assert 0.48 * 20_000 <= crop.width * crop.height <= 20_000


LOSS_CHECK = """
import torch
from torch.nn.functional import normalize
from catalog_search.training.train import product_loss
torch.manual_seed(0)
right = normalize(torch.randn(4, 8), dim=-1)
wrong = right.roll(1, 0)
rows, scale = torch.tensor([1, 3]), torch.tensor(100.0)
good = product_loss(right, right, right[rows], rows, right, scale)
bad = product_loss(wrong, wrong, wrong[rows], rows, right, scale)
none = product_loss(right, right, right[:0], rows[:0], right, scale)
assert good < 0.1 < 10 < bad, (good, bad)
assert torch.isfinite(none)
"""


@pytest.mark.skipif(find_spec("peft") is None, reason="needs the train dependency group")
def test_loss_is_low_only_when_each_query_matches_its_own_product():
    subprocess.run([sys.executable, "-c", LOSS_CHECK], check=True)
