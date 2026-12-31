import json

import numpy as np
import pytest
from conftest import make_artifact, reversing_reranker, unit

from catalog_search.artifacts import InvalidArtifactError, artifact_path, load_artifact
from catalog_search.engine import Engine, check_probes
from catalog_search.model import ExportedFiles, model_version


@pytest.fixture
def exported(tmp_path_factory):
    files = ExportedFiles.inside(tmp_path_factory.mktemp("exported"))
    files.photo.write_bytes(b"photo model")
    files.title.write_bytes(b"title model")
    return files


def test_exported_model_is_part_of_the_release_and_of_its_name(tmp_path, exported):
    plain = load_artifact(tmp_path, make_artifact(tmp_path, adapter=b"adapter"))
    full = load_artifact(tmp_path, make_artifact(tmp_path, adapter=b"adapter", exported=exported))
    assert plain.exported is None
    assert full.exported.title.read_bytes() == b"title model"
    assert full.metadata.model_version.startswith(model_version(b"adapter") + "+int8.")
    assert full.version != plain.version


def test_build_is_reproducible_and_leaves_no_partial_files(tmp_path):
    first = make_artifact(tmp_path / "a")
    assert make_artifact(tmp_path / "b") == first
    assert make_artifact(tmp_path / "a") == first
    assert [path.name for path in (tmp_path / "a").iterdir()] == [f"index-{first}"]
    assert check_probes(load_artifact(tmp_path / "a", first)) == 1


def test_failed_build_publishes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(np, "savez", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        make_artifact(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "name",
    [
        "index.faiss",
        "products.jsonl",
        "probes.npz",
        "evaluation.npz",
        "adapter.safetensors",
        "reranker.safetensors",
        "photo.onnx",
        "title.onnx",
        "metadata.json",
    ],
)
@pytest.mark.parametrize("damage", ["modify", "delete"])
def test_damaged_files_are_rejected(tmp_path, exported, name, damage):
    version = make_artifact(
        tmp_path, adapter=b"adapter", exported=exported, reranker=reversing_reranker()
    )
    path = artifact_path(tmp_path, version) / name
    if damage == "delete":
        path.unlink()
    else:
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 1
        path.write_bytes(data)
    with pytest.raises(InvalidArtifactError):
        load_artifact(tmp_path, version)


def test_other_model_version_is_rejected(tmp_path, monkeypatch):
    version = make_artifact(tmp_path)
    monkeypatch.setattr("catalog_search.artifacts.model_version", lambda *parts: "other@1")
    with pytest.raises(InvalidArtifactError, match="was built for model"):
        load_artifact(tmp_path, version)


@pytest.mark.parametrize("version", ["../../etc", "", "0" * 16])
def test_unknown_or_unsafe_versions_are_rejected(tmp_path, version):
    with pytest.raises(InvalidArtifactError):
        load_artifact(tmp_path, version)


def test_probe_gate_rejects_an_index_that_misses_known_products(tmp_path):
    artifact = load_artifact(tmp_path, make_artifact(tmp_path))
    wrong = type(artifact)(**{**vars(artifact), "probe_ids": ["missing"] * 20})
    with pytest.raises(InvalidArtifactError, match="known queries"):
        check_probes(wrong)


def test_engine_scores_match_the_formula_and_handle_missing_inputs(tmp_path):
    version = make_artifact(tmp_path)
    engine = Engine(load_artifact(tmp_path, version))
    vectors = unit(50)
    hits = engine.search("word7", vectors[7], None, 5)
    assert hits[0].product_id == "P0007"
    assert hits[0].vector_score == pytest.approx(1, abs=1e-5)
    assert hits[0].score == pytest.approx(hits[0].vector_score + 0.2 * hits[0].lexical_score)
    assert engine.search(None, None, vectors[3], 1)[0].product_id == "P0003"
    assert engine.search("word9 word9", vectors[7], vectors[7], 50)[0].product_id == "P0007"
    assert len(engine.search(None, None, vectors[3], 100)) == 50
    with pytest.raises(ValueError, match="Provide"):
        engine.search(None, None, None, 5)


def test_reranker_reorders_only_the_first_ten_of_a_combined_search(tmp_path):
    plain = Engine(load_artifact(tmp_path, make_artifact(tmp_path, adapter=b"adapter")))
    version = make_artifact(tmp_path, adapter=b"adapter", reranker=reversing_reranker())
    engine = Engine(load_artifact(tmp_path, version))
    assert version != plain.version
    assert engine.model_version == plain.model_version
    vector = unit(50)[7]

    before = [hit.product_id for hit in plain.search("word7", vector, vector, 30)]
    hits = engine.search("word7", vector, vector, 30)
    assert [hit.product_id for hit in hits] == before[:10][::-1] + before[10:]
    values = [hit.rerank_score for hit in hits]
    assert values[:10] == sorted(values[:10], reverse=True)
    assert values[10:] == [None] * 20
    short = engine.search("word7", vector, vector, 3)
    assert short == hits[:3]  # the number of results does not change the order

    for query in [("word7", vector, None), (None, None, vector)]:
        assert engine.search(*query, 30) == plain.search(*query, 30)


def test_reranker_works_with_fewer_products_than_it_can_reorder(tmp_path):
    version = make_artifact(tmp_path, count=25, adapter=b"a", reranker=reversing_reranker())
    engine = Engine(load_artifact(tmp_path, version))
    engine.gallery, engine.ids = engine.gallery[:4], engine.ids[:4]
    engine.lexical.scores = lambda text: np.zeros(4, np.float32)
    engine.index = type("Index", (), {"search": lambda *a: (None, np.array([[0, 1, 2, 3, -1]]))})()
    assert len(engine.search("word", unit(4)[0], unit(4)[0], 10)) == 4


def test_reranker_needs_the_adapted_model(tmp_path):
    version = make_artifact(tmp_path, reranker=reversing_reranker())
    with pytest.raises(InvalidArtifactError, match="needs the adapted model"):
        load_artifact(tmp_path, version)


def test_unusable_reranker_is_rejected(tmp_path):
    version = make_artifact(tmp_path, adapter=b"adapter", reranker=b"not a network")
    with pytest.raises(InvalidArtifactError, match="Cannot read artifact"):
        load_artifact(tmp_path, version)


def test_metadata_names_every_identity_field(tmp_path):
    version = make_artifact(tmp_path)
    metadata = json.loads((artifact_path(tmp_path, version) / "metadata.json").read_text())
    assert {"schema_version", "model_version", "dataset_sha256", "index", "files"} <= set(metadata)
