from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from catalog_search.baselines import LexicalIndex, color_histogram, top
from catalog_search.data.abo import load_manifest, rejection, select_candidates
from catalog_search.data.all_photos import load_v4, unused_listings
from catalog_search.data.gallery import check_gallery, load_gallery, other_photos, select_photos
from catalog_search.data.queries import build_queries, check_integrity, freeze_queries, load_queries
from catalog_search.data.schema import GalleryPhotos
from catalog_search.evaluation.harness import load_test
from catalog_search.evaluation.metrics import rank_of, report, summarize

BENCHMARK = Path(__file__).parent.parent / "benchmark"


@pytest.fixture(scope="module")
def products():
    return load_manifest(BENCHMARK)


def listing(item, images, title="Blue lamp", **changes):
    english = [{"language_tag": "en_US", "value": title}]
    return {
        "item_id": item,
        "domain_name": "amazon.com",
        "product_type": [{"value": "LAMP"}],
        "item_name": english,
        "bullet_point": english,
        "main_image_id": images[0],
        "other_image_id": images[1:],
        **changes,
    }


def test_committed_queries_match_the_frozen_protocol(products):
    freeze_queries(BENCHMARK, products)
    assert load_queries(BENCHMARK) == build_queries(products)


def test_integrity_check_detects_leaks(products):
    few = products[:50]
    queries = build_queries(few)
    check_integrity(few, queries)
    with pytest.raises(ValueError, match="more than once"):
        check_integrity([*few, few[0]], queries)
    other_split = "test" if queries[0].split != "test" else "train"
    with pytest.raises(ValueError, match="own split"):
        check_integrity(few, [queries[0].model_copy(update={"split": other_split}), *queries[1:]])
    stolen = few[1].model_copy(update={"gallery_image": few[0].gallery_image})
    with pytest.raises(ValueError, match="used more than once"):
        check_integrity([few[0], stolen], build_queries([few[0], stolen]))
    gallery = queries[1].model_copy(update={"image_path": few[0].gallery_image.path})
    with pytest.raises(ValueError, match="gallery photo"):
        check_integrity(few, [queries[0], gallery, *queries[2:]])


def test_variants_that_share_a_photo_or_title_collapse_to_one_product():
    rejected = Counter()
    chosen = select_candidates(
        [
            listing("A", ["1", "2"], "Red lamp"),
            listing("B", ["3", "2"], "Green lamp"),
            listing("C", ["4", "5"], "GREEN, lamp"),
            listing("D", ["6", "7"], "Oak chair"),
        ],
        rejected,
    )
    assert len(chosen) == 2
    assert rejected == {"variant_of_selected_product": 2}


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({}, None),
        ({"main_image_id": None}, "missing_main_image"),
        ({"other_image_id": ["1"]}, "missing_second_image"),
        ({"bullet_point": []}, "missing_english_description"),
        ({"item_name": [{"language_tag": "de_DE", "value": "x"}]}, "missing_english_title"),
    ],
)
def test_rejection_reasons(changes, reason):
    assert rejection(listing("A", ["1", "2"], **changes)) == reason


def test_metrics_match_hand_calculation():
    assert rank_of(["b", "a", "c"], "a") == 2
    assert rank_of(["b"], "a") == 0
    # Ranks 1, 2, 20 and not found: recall@1 = 1/4, recall@10 = 2/4,
    # MRR = (1 + 1/2 + 1/20 + 0) / 4 = 0.3875.
    result = summarize(np.array([1, 2, 20, 0]))
    assert result["recall@1"]["value"] == 0.25
    assert result["recall@10"]["value"] == 0.5
    assert result["mrr@100"]["value"] == 0.3875


def test_report_separates_slices(products):
    queries = [q for q in build_queries(products[:200]) if q.query_set == "text"]
    ranks = np.array([1 if "lookalike" in q.slices else 0 for q in queries])
    result = report(queries, ranks)
    assert result["slices"]["lookalike"]["recall@1"]["value"] == 1
    assert result["all"]["recall@1"]["value"] == round(float(ranks.mean()), 4)


def test_lexical_scores_are_cosines_and_ties_use_product_id():
    index = LexicalIndex(["blue lamp", "blue lamp", "oak chair"])
    scores = index.scores("Blue LAMP")
    assert scores == pytest.approx([1, 1, 0], abs=1e-6)
    assert top(scores, np.array(["a", "b", "c"]), 10) == ["a", "b"]
    assert not index.scores("unknown").any()


def test_histogram_is_normalized():
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), (255, 0, 0)).save(buffer, "PNG")
    assert np.linalg.norm(color_histogram(buffer.getvalue())) == pytest.approx(1)


def test_load_test_counts_errors():
    def call(value):
        if value == 3:
            raise ValueError

    result = load_test(call, list(range(5)), concurrency=2, warmup=0)
    assert result["errors"] == 1
    assert result["requests"] == 5


def test_v2_shares_no_product_photo_or_title_with_v1(products):
    v2 = load_manifest(BENCHMARK / "v2")
    freeze_queries(BENCHMARK / "v2", v2, version="2")
    assert Counter(p.split for p in v2)["test"] == 5_000

    def keys(items):
        photos = {ref.sha256 for p in items for ref in (p.query_image, p.gallery_image)}
        return photos | {p.product_id for p in items} | {p.title.casefold() for p in items}

    assert not keys(products) & keys(v2)


def test_v3_gallery_never_holds_a_query_photo(products):
    gallery = load_gallery(BENCHMARK)
    check_gallery(products, gallery)
    assert sum(len(entry.photos) for entry in gallery) > 2 * len(products)
    queries = {p.query_image.path for p in products}
    assert not queries & {ref.path for entry in gallery for ref in entry.photos}


def test_v3_leaves_out_copies_of_the_query_and_photos_of_two_products(products):
    left, right = products[:2]

    def other(name, sha, dhash="5555555555555555"):
        return left.gallery_image.model_copy(
            update={"image_id": name, "sha256": sha * 64, "dhash": dhash}
        )

    near = f"{int(left.query_image.dhash, 16) ^ 0b101:016x}"
    candidates = {
        left.product_id: [
            left.query_image,
            other("near", "a", near),
            other("shared", "b"),
            other("good", "c"),
            other("again", "c"),
        ],
        right.product_id: [other("shared", "b")],
    }
    rejected = Counter()
    chosen = select_photos([left, right], candidates, rejected)
    assert [ref.image_id for ref in chosen[0].photos[1:]] == ["good"]
    assert len(chosen[1].photos) == 1
    assert rejected == {
        "repeated_in_product": 2,
        "looks_like_the_query_photo": 1,
        "used_by_another_product": 2,
    }
    check_gallery([left, right], chosen)
    for photo in (left.query_image, right.query_image, other("near", "a", near)):
        leak = GalleryPhotos(product_id=left.product_id, photos=(left.gallery_image, photo))
        with pytest.raises(ValueError, match="query photo"):
            check_gallery([left, right], [leak, chosen[1]])


def test_v3_photos_come_from_the_listing_of_the_manifest(products):
    product = products[0]
    main, query = product.gallery_image.image_id, product.query_image.image_id
    own = listing(
        product.product_id, [main, query, "x", main, "y", "x"], domain_name=product.domain
    )
    foreign = listing(product.product_id, [main, query, "z"], domain_name="elsewhere")
    assert other_photos([foreign, own], [product]) == {product.product_id: ["x", "y"]}


def test_v4_shares_no_product_photo_or_title_with_v1_and_v2(products):
    v4, used = load_v4(BENCHMARK), products + load_manifest(BENCHMARK / "v2")
    assert len(v4) == 5_000
    entries = [
        GalleryPhotos(product_id=p.product_id, photos=(p.gallery_image, *p.other_photos))
        for p in v4
    ]
    check_gallery(v4, entries)
    photos = {ref.sha256 for p in used for ref in (p.query_image, p.gallery_image)}
    photos |= {ref.sha256 for entry in load_gallery(BENCHMARK) for ref in entry.photos}
    assert not photos & {ref.sha256 for entry in entries for ref in entry.photos}
    assert not photos & {p.query_image.sha256 for p in v4}
    assert not {p.product_id for p in used} & {p.product_id for p in v4}
    titles = {t.casefold() for p in used for t in (p.title, p.title_other) if t}
    assert not titles & {p.title.casefold() for p in v4}


def test_v4_drops_listings_linked_to_a_used_product_through_another_listing():
    german = {"item_name": [{"language_tag": "de_DE", "value": "Rote Lampe"}]}
    listings = [
        listing("USED", ["1", "2"], "Red lamp"),
        listing("BRIDGE", ["2"], "Rote Lampe"),  # not eligible: one photo
        listing("LINKED", ["3", "4"], **german),
        listing("FREE", ["5", "6"], "Oak chair"),
    ]
    rejected = Counter()
    chosen = unused_listings(listings, {"USED"}, set("123456"), rejected)
    assert [c["item_id"] for c in chosen] == ["FREE"]
    assert rejected["linked_to_a_v1_or_v2_product"] == 2
