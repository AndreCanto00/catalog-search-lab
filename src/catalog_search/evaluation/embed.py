"""Embed every benchmark field once; the files are reused by evaluation and index builds."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from catalog_search.data.abo import load_manifest
from catalog_search.data.gallery import load_gallery
from catalog_search.encoder import Encoder
from catalog_search.evaluation.harness import environment, peak_memory_mb
from catalog_search.images import decode_image
from catalog_search.model import embedding_dir, model_version, read_adapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("benchmark"))
    parser.add_argument("--images", type=Path, default=Path("data/abo/images/small"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("results/embedding.json"))
    parser.add_argument("--adapter", type=Path, help="folder of a LoRA adapter")
    parser.add_argument(
        "--other-photos", action="store_true", help="embed only the photos that protocol v3 adds"
    )
    options = parser.parse_args()
    adapter = read_adapter(options.adapter) if options.adapter else None
    version = model_version(adapter)
    products = load_manifest(options.benchmark)
    target = embedding_dir(options.artifacts, options.benchmark, adapter)
    target.mkdir(parents=True, exist_ok=True)
    encoder = Encoder()
    if adapter is not None:
        encoder.set_models({version: adapter})
        encoder.use(version)
    timing = {}

    def save(name: str, vectors: np.ndarray, start: float) -> None:
        np.save(target / f"{name}.npy", vectors)
        seconds = time.perf_counter() - start
        timing[name] = {
            "items": len(vectors),
            "seconds": round(seconds, 1),
            "items_per_second": round(len(vectors) / seconds, 1),
        }
        print(name, timing[name], flush=True)

    photos: dict[str, list[str]] = {
        name: [getattr(p, name).path for p in products] for name in ("gallery_image", "query_image")
    }
    texts_by_name = {
        "title": [p.title for p in products],
        "title_other": [p.title_other or "" for p in products],
        "description": [p.description for p in products],
    }
    if options.other_photos:
        gallery = load_gallery(options.benchmark)
        photos = {"gallery_other": [ref.path for g in gallery for ref in g.photos[1:]]}
        texts_by_name = {}
    with ThreadPoolExecutor() as pool:
        for name, files in photos.items():
            start = time.perf_counter()
            paths = [options.images / file for file in files]
            decoded = pool.map(lambda path: decode_image(path.read_bytes()), paths)
            save(name, encoder.images(decoded), start)
    for name, texts in texts_by_name.items():
        start = time.perf_counter()
        save(name, encoder.texts(texts), start)
    report = {
        "model": version,
        "device": encoder.device,
        "batch_size": 64,
        "timing": timing,
        "peak_memory_mb": peak_memory_mb(),
        "environment": environment(("numpy", "torch", "transformers")),
    }
    options.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
