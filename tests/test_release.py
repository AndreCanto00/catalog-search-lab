import numpy as np
import pytest
from conftest import make_artifact, unit

from catalog_search.artifacts import InvalidArtifactError, load_artifact
from catalog_search.release import check_quality, compare


def release(root, **options):
    return load_artifact(root, make_artifact(root, **options))


def test_adapter_changes_the_release_and_model_version(tmp_path):
    plain, tuned = release(tmp_path), release(tmp_path, adapter=b"adapter")
    assert plain.version != tuned.version
    assert tuned.metadata.model_version.startswith(plain.metadata.model_version + "+lora.")


def test_gate_accepts_a_tie_and_an_improvement(tmp_path):
    good = release(tmp_path)
    noisy = release(tmp_path, queries=unit(50, seed=3))
    changes = compare(good, noisy)
    assert {name: change.queries for name, change in changes.items()} == {
        "photo": 50,
        "title": 50,
        "both": 50,
        "other_language": 25,
    }
    assert all(change.candidate == 1 > change.active for change in changes.values())
    check_quality(changes)
    check_quality(compare(good, good))


def test_gate_names_the_query_types_that_got_worse(tmp_path):
    changes = compare(release(tmp_path, queries=unit(50, seed=3)), release(tmp_path))
    with pytest.raises(InvalidArtifactError, match="photo, title, both, other_language"):
        check_quality(changes)


def test_a_larger_catalog_is_not_a_quality_loss(tmp_path):
    """New products may rank above the right one; only the order of shared products counts."""
    vectors = unit(80)
    mixed = vectors[:50] + 0.9 * np.roll(vectors[:50], 1, axis=0)
    mixed /= np.linalg.norm(mixed, axis=1, keepdims=True)
    crowded = np.concatenate([mixed, unit(30, seed=4)]).astype(np.float32)
    small = release(tmp_path, count=50, queries=crowded[:50])
    large = release(tmp_path, count=80, queries=crowded)
    changes = compare(large, small)
    assert changes["photo"].queries == 50
    check_quality(changes)


def test_gate_refuses_releases_it_cannot_compare(tmp_path):
    with pytest.raises(InvalidArtifactError, match="share too few"):
        compare(release(tmp_path, count=300), release(tmp_path, count=50))
    old = release(tmp_path)
    without = type(old)(**{**vars(old), "evaluation": None})
    with pytest.raises(InvalidArtifactError, match="need evaluation"):
        compare(old, without)
