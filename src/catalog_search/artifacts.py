"""Immutable index artifacts: build in isolation, verify on every load.

Layout of artifacts/index-<version>/:
  metadata.json   schema, model and dataset identity, parameters and SHA-256 of each file
  index.faiss     HNSW graph with the gallery vectors
  products.jsonl  one product per index row
  probes.npz      query vectors with the product each must return, to find a damaged index
  evaluation.npz  labeled queries embedded with this model, to compare quality between releases
  adapter.safetensors  change to the base model; absent when the index uses the base model
  reranker.safetensors  optional: networks that reorder the first products of a combined search
  photo.onnx, title.onnx  optional: the tuned model, complete, in 8 bits; the server then runs it

The version is the SHA-256 prefix of metadata.json, so it covers the content of every file. It
therefore names the model, the index, the fusion weights and the re-ranker together.
"""

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from catalog_search.model import DIMENSION, ExportedFiles, model_version
from catalog_search.ranking import Weights
from catalog_search.rerank import Reranker
from catalog_search.vectors import (
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
    HNSW_NEIGHBORS,
    build_hnsw,
)

SCHEMA_VERSION = 1
FILES = {"index.faiss", "products.jsonl", "probes.npz"}
EXPORTED = ("photo.onnx", "title.onnx")
OPTIONAL_FILES = {"evaluation.npz", "adapter.safetensors", "reranker.safetensors", *EXPORTED}

Vectors = npt.NDArray[np.float32]


class InvalidArtifactError(ValueError):
    """The artifact is incomplete, modified or incompatible with this code."""


class CatalogItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    product_id: str
    title: str
    product_type: str
    description: str
    image_path: str


class Metadata(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int
    model_version: str
    dimension: int
    dataset_sha256: str
    records: int
    index: dict[str, Any]
    weights: dict[str, float]
    files: dict[str, str]


@dataclass(frozen=True)
class Evaluation:
    """Labeled queries of some catalog products. Rows of all fields belong together."""

    product_ids: npt.NDArray[np.str_]
    titles: npt.NDArray[np.str_]
    titles_other: npt.NDArray[np.str_]  # empty when the product has no other title
    title_vectors: Vectors
    title_other_vectors: Vectors
    photo_vectors: Vectors
    first_photo: npt.NDArray[np.uint8]  # bytes of the photo in row 0, to check the model itself


@dataclass(frozen=True)
class Artifact:
    version: str
    metadata: Metadata
    items: list[CatalogItem]
    index: Any
    probe_vectors: Vectors
    probe_ids: list[str]
    evaluation: Evaluation | None = None
    adapter: bytes | None = None
    exported: ExportedFiles | None = None
    reranker: Reranker | None = None


def exported_digests(files: dict[str, str]) -> tuple[str, str] | None:
    photo, title = (files.get(name) for name in EXPORTED)
    return (photo, title) if photo and title else None


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def artifact_path(root: Path, version: str) -> Path:
    if not (len(version) == 16 and all(c in "0123456789abcdef" for c in version)):
        raise InvalidArtifactError("Artifact version must be 16 hexadecimal characters")
    return root / f"index-{version}"


def build_artifact(
    root: Path,
    items: list[CatalogItem],
    gallery: Vectors,
    weights: Weights,
    dataset_sha256: str,
    probe_vectors: Vectors,
    probe_ids: list[str],
    evaluation: Evaluation | None = None,
    adapter: bytes | None = None,
    exported: ExportedFiles | None = None,
    reranker: bytes | None = None,
) -> str:
    """Write a complete artifact, then publish it with one directory rename."""
    if len(items) != len(gallery) or not items:
        raise ValueError("The catalog and the vectors must have the same nonzero length")
    if [i.product_id for i in items] != sorted({i.product_id for i in items}):
        raise ValueError("Product IDs must be unique and sorted")
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".partial-", dir=root))
    try:
        # One thread makes the graph, and therefore the version, reproducible.
        faiss.omp_set_num_threads(1)
        faiss.write_index(build_hnsw(gallery), str(staging / "index.faiss"))
        (staging / "products.jsonl").write_text("".join(i.model_dump_json() + "\n" for i in items))
        np.savez(staging / "probes.npz", vectors=probe_vectors, ids=np.array(probe_ids))
        if evaluation is not None:
            np.savez(staging / "evaluation.npz", **vars(evaluation))
        if adapter is not None:
            (staging / "adapter.safetensors").write_bytes(adapter)
        if reranker is not None:
            (staging / "reranker.safetensors").write_bytes(reranker)
        if exported is not None:
            for name, source in zip(EXPORTED, (exported.photo, exported.title), strict=True):
                shutil.copyfile(source, staging / name)
        files = {path.name: file_sha256(path) for path in sorted(staging.iterdir())}
        metadata = Metadata(
            schema_version=SCHEMA_VERSION,
            model_version=model_version(adapter, exported_digests(files)),
            dimension=gallery.shape[1],
            dataset_sha256=dataset_sha256,
            records=len(items),
            index={
                "type": "HNSWFlat",
                "metric": "inner_product",
                "neighbors": HNSW_NEIGHBORS,
                "ef_construction": HNSW_EF_CONSTRUCTION,
                "ef_search": HNSW_EF_SEARCH,
            },
            weights={"image": weights.image, "lexical": weights.lexical},
            files=files,
        )
        data = metadata.model_dump_json(indent=1).encode()
        (staging / "metadata.json").write_bytes(data)
        version = hashlib.sha256(data).hexdigest()[:16]
        target = artifact_path(root, version)
        if not target.exists():
            staging.chmod(0o755)
            os.rename(staging, target)
        return version
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def load_artifact(root: Path, version: str) -> Artifact:
    """Load an artifact only if every checksum and compatibility check passes."""
    path = artifact_path(root, version)
    try:
        data = (path / "metadata.json").read_bytes()
        if hashlib.sha256(data).hexdigest()[:16] != version:
            raise InvalidArtifactError("metadata.json does not match the artifact version")
        metadata = Metadata.model_validate_json(data)
        if metadata.schema_version != SCHEMA_VERSION:
            raise InvalidArtifactError(f"Unsupported schema version {metadata.schema_version}")
        if not set(metadata.files) >= FILES or set(metadata.files) - FILES - OPTIONAL_FILES:
            raise InvalidArtifactError("Unexpected file list")
        for name, digest in metadata.files.items():
            if file_sha256(path / name) != digest:
                raise InvalidArtifactError(f"{name} does not match its checksum")
        adapter = None
        if "adapter.safetensors" in metadata.files:
            adapter = (path / "adapter.safetensors").read_bytes()
        digests = exported_digests(metadata.files)
        expected = model_version(adapter, digests)
        if metadata.model_version != expected or metadata.dimension != DIMENSION:
            raise InvalidArtifactError(f"Index was built for model {metadata.model_version}")
        reranker = None
        if "reranker.safetensors" in metadata.files:
            reranker = Reranker((path / "reranker.safetensors").read_bytes())
            if adapter is None:
                raise InvalidArtifactError("A re-ranker needs the adapted model it learned from")
        evaluation = None
        if "evaluation.npz" in metadata.files:
            with np.load(path / "evaluation.npz", allow_pickle=False) as saved:
                evaluation = Evaluation(**saved)
        elif adapter is not None:
            raise InvalidArtifactError("An adapted model needs evaluation queries")
        index = faiss.read_index(str(path / "index.faiss"))
        with (path / "products.jsonl").open() as lines:
            items = [CatalogItem.model_validate_json(line) for line in lines]
        with np.load(path / "probes.npz", allow_pickle=False) as probes:
            probe_vectors, probe_ids = probes["vectors"], probes["ids"].tolist()
    except InvalidArtifactError:
        raise
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        raise InvalidArtifactError(f"Cannot read artifact {version}") from error
    if not index.ntotal == len(items) == metadata.records or index.d != metadata.dimension:
        raise InvalidArtifactError("Record counts or dimensions disagree")
    exported = ExportedFiles.inside(path) if digests else None
    return Artifact(
        version,
        metadata,
        items,
        index,
        probe_vectors,
        probe_ids,
        evaluation,
        adapter,
        exported,
        reranker,
    )
