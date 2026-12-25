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
    photo_batches,
    query_photos,
    random_crop,
    shot_batches,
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


def test_drawn_photos_leave_the_products_unchanged_and_belong_to_them(products):
    counts = [len(refs) for refs in query_photos(products, training_photos(BENCHMARK))]
    plain = list(batches(products, 64, np.random.default_rng((0, 1)), False))
    first, drawn, again = (
        list(photo_batches(products, 64, (0, 1), False, c)) for c in (None, counts, counts)
    )
    assert [[row for row, _ in batch] for batch in first] == plain
    assert [[row for row, _ in batch] for batch in drawn] == plain
    assert {k for batch in first for _, k in batch} == {0}
    assert drawn == again
    assert all(k < counts[row] for batch in drawn for row, k in batch)
    assert {k for batch in drawn for _, k in batch} > {0, 1, 2}


def owner_task(task):
    """The owner writes this function by hand. Until then its tests are expected to fail."""
    return pytest.mark.xfail(raises=NotImplementedError, reason=f"{task} is not written yet")


@pytest.fixture
def shots():
    """2,000 products with one to six query photos, each in one of 32 shot groups."""
    rng = np.random.default_rng(3)
    return [rng.integers(0, 32, rng.integers(1, 7)).tolist() for _ in range(2_000)]


@owner_task("S5")
def test_shot_batches_have_the_same_size_and_number_as_other_runs(shots):
    found = list(shot_batches(shots, 64, np.random.default_rng(0)))
    assert [len(batch) for batch in found] == [64] * (2_000 // 64)


@owner_task("S5")
def test_shot_batches_use_a_product_once_and_only_its_own_photos(shots):
    pairs = [p for batch in shot_batches(shots, 64, np.random.default_rng(0)) for p in batch]
    assert len({row for row, _ in pairs}) == len(pairs)
    assert all(0 <= k < len(shots[row]) for row, k in pairs)


@owner_task("S5")
def test_shot_batches_depend_only_on_the_seed(shots):
    first, again, other = (
        list(shot_batches(shots, 64, np.random.default_rng(seed))) for seed in (0, 0, 1)
    )
    assert first == again
    assert first != other


@owner_task("S5")
def test_shot_batches_hold_at_least_twice_as_many_pairs_of_one_group(shots):
    def pairs(found):
        total = 0
        for batch in found:
            counts = np.unique([shots[row][k] for row, k in batch], return_counts=True)[1]
            total += int((counts * (counts - 1)).sum())
        return total

    rng = np.random.default_rng(5)
    order = rng.permutation(len(shots))[: 2_000 // 64 * 64].reshape(-1, 64)
    at_random = [[(int(r), int(rng.integers(len(shots[r])))) for r in rows] for rows in order]
    assert pairs(shot_batches(shots, 64, np.random.default_rng(0))) >= 2 * pairs(at_random)


@owner_task("S5")
def test_shot_batches_reach_nearly_every_photo_over_many_epochs(shots):
    rng = np.random.default_rng(0)
    seen = {pair for _ in range(60) for batch in shot_batches(shots, 64, rng) for pair in batch}
    assert len(seen) > 0.95 * sum(map(len, shots))


PHOTO_LOSS_SETUP = """
import sys
import torch
from torch.nn.functional import normalize
from catalog_search.training.train import contrastive, photo_loss
photo = normalize(torch.tensor([[1.0, 0, 0], [0, 1, 0], [1, 1, 1]]), dim=-1)
main = normalize(torch.tensor([[1.0, 0.5, 0], [0, 1, 0.5], [0.5, 0, 1]]), dim=-1)
def loss(photo, scale=5.0):
    return photo_loss(photo, main, torch.tensor(scale))
try:
    loss(photo)
except NotImplementedError:
    sys.exit(77)
"""
PHOTO_LOSS_CHECKS = {
    # Worked out separately, one query at a time, for these three products.
    "value": """
assert abs(float(loss(photo)) - 0.5071027) < 1e-5, loss(photo)
assert abs(float(loss(photo, 1.0)) - 1.0650557) < 1e-5, loss(photo, 1.0)
""",
    "a query is not its own wrong answer": """
alone = photo_loss(photo[:1], main[:1], torch.tensor(5.0))
assert abs(float(alone)) < 1e-6, alone
""",
    "similar query photos of two products cost more": """
far = normalize(torch.tensor([[1.0, 0, 0], [0, 1, 0]]), dim=-1)
near = normalize(torch.tensor([[1.0, 0, 0.9], [0, 1, 0.9]]), dim=-1)
catalog = torch.eye(3)[:2]
scale = torch.tensor(5.0)
extra = [float(photo_loss(q, catalog, scale) - contrastive(q, catalog, scale)) for q in (far, near)]
assert 0 < extra[0] < extra[1], extra
""",
    "it can be trained": """
free = photo.clone().requires_grad_()
loss(free).backward()
assert torch.isfinite(free.grad).all() and free.grad.abs().sum() > 0
""",
}


@owner_task("S4")
@pytest.mark.skipif(find_spec("peft") is None, reason="needs the train dependency group")
@pytest.mark.parametrize("name", PHOTO_LOSS_CHECKS)
def test_photo_loss(name):
    code = PHOTO_LOSS_SETUP + PHOTO_LOSS_CHECKS[name]
    child = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if child.returncode == 77:
        raise NotImplementedError
    assert child.returncode == 0, child.stderr


SCORING_CHECK = """
import numpy as np
from catalog_search.evaluation.metrics import ranks_from_scores
from catalog_search.training.shortcut import ALL_PHOTOS, QUERY_SETS, best_photo_scores, choose
query = np.eye(3, dtype=np.float32)
main = np.array([[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]], np.float32)
none = main[:0]
others = [none, np.array([[0.9, 0, 0], [0, 0.1, 0]], np.float32), none]
scores = best_photo_scores(query, main, others)
assert np.allclose(scores, [[0.5, 0.9, 0], [0, 0.5, 0], [0, 0, 0.5]])
assert ranks_from_scores(scores, np.arange(3)).tolist() == [2, 1, 1]

def seeds(all_photos, one_photo):
    ranks = {name: np.full(50, one_photo) for name in QUERY_SETS}
    return [{**ranks, ALL_PHOTOS: np.full(50, all_photos)}] * 3
runs = {"random": seeds(4, 1), "more_photos": seeds(2, 1), "shot_negatives": seeds(1, 2)}
choice = choose(runs)
assert choice["allowed"] == ["random", "more_photos"]  # the best score loses too much elsewhere
assert choice["chosen"] == "more_photos"
assert choice["change_from_random"]["more_photos"][ALL_PHOTOS] == [0.25, 0.25, 0.25]
assert choice["change_from_previous_run"]["shot_negatives - more_photos"][ALL_PHOTOS][0] == 0.5
"""


@pytest.mark.skipif(find_spec("peft") is None, reason="needs the train dependency group")
def test_scoring_and_the_rule_for_choosing_a_run():
    subprocess.run([sys.executable, "-c", SCORING_CHECK], check=True)
