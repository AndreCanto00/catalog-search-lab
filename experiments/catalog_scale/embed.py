"""Embed the main photos of the added products with the released model.

usage: uv run python experiments/catalog_scale/embed.py
"""

import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np

from catalog_search.encoder import Encoder
from catalog_search.evaluation.harness import environment
from catalog_search.images import decode_image
from catalog_search.model import model_version, read_adapter

FOLDER = Path("artifacts/catalog_scale")
IMAGES = Path("data/abo/images/small")
PART = 6_400  # finished parts are kept, so an interrupted run continues

adapter = read_adapter(Path("models/random/epoch-3"))
version = model_version(adapter)
encoder = Encoder()
encoder.set_models({version: adapter})
encoder.use(version)
with gzip.open(FOLDER / "products.jsonl.gz", "rt", encoding="utf-8") as lines:
    paths = [json.loads(line)["path"] for line in lines]
digest = json.loads(Path("experiments/catalog_scale/products.json").read_text())["products_sha256"]
parts, seconds, embedded = [], 0.0, 0
with ThreadPoolExecutor() as pool:
    for number, group in enumerate(batched(paths, PART)):
        file = FOLDER / f"vectors-{digest[:12]}-{number:02d}.npy"
        if not file.exists():
            start = time.perf_counter()
            photos = pool.map(lambda path: decode_image((IMAGES / path).read_bytes()), group)
            vectors = encoder.images(photos)
            seconds += time.perf_counter() - start
            embedded += len(vectors)
            with file.with_suffix(".part").open("wb") as out:
                np.save(out, vectors)
            file.with_suffix(".part").rename(file)
        parts.append(np.load(file))
        print(number, sum(map(len, parts)), "of", len(paths), flush=True)
everything = np.concatenate(parts)
assert len(everything) == len(paths)
np.save(FOLDER / "vectors.npy", everything)

# The stored benchmark vectors must come from the same model and the same input pipeline.
stored = next(Path("artifacts").glob(f"embeddings-2d97efb881ea-*-{version[-12:]}"))
with gzip.open("benchmark/manifest.jsonl.gz", "rt", encoding="utf-8") as lines:
    first = [json.loads(next(lines))["gallery_image"]["path"] for _ in range(64)]
again = encoder.images(decode_image((IMAGES / path).read_bytes()) for path in first)
cosine = float((again * np.load(stored / "gallery_image.npy")[:64]).sum(axis=1).min())
report = {
    "model": version,
    "device": encoder.device,
    "vectors": len(everything),
    "embedded_in_this_run": embedded,
    "seconds": round(seconds, 1),
    "lowest_cosine_with_64_stored_benchmark_vectors": round(cosine, 7),
    "environment": environment(("numpy", "torch", "transformers")),
}
Path("experiments/catalog_scale/embedding.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report, indent=1))
