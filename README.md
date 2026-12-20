# Catalog Search Lab

> **For the Claude coding agent:** start with [the handoff](docs/CLAUDE_HANDOFF.md) and follow [the atomic milestone plan](docs/MILESTONES.md). The code below is an initial prototype, not the completed portfolio project.

An executable **system design and ML baseline** for product retrieval. The service accepts a text query, an image, or both; searches a versioned catalog; and returns ranked products with the snapshot version used. It is intentionally small enough to inspect end to end.

**Current state:** text uses TF–IDF cosine similarity; image uses a coarse color histogram. These are transparent baselines, **not learned multimodal embeddings**. The included five-record catalog is a smoke fixture, not a quality benchmark. No accuracy or scale claims are made from it.

## Run locally

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
catalog-search build examples/catalog.json
catalog-search search "blue lamp"
catalog-search serve
```

In another terminal:

```bash
curl -s localhost:8000/healthz
curl -s localhost:8000/v1/search -H 'Content-Type: application/json' \
  -d '{"text":"blue lamp","limit":3}'
```

An image query uses `image_base64` in the same JSON body. Images must be at most 1 MB after decoding; request bodies at most 2 MB. To index images, add an `image` path relative to the catalog JSON file to each catalog row.

```json
[{"id":"lamp-01","title":"Blue ceramic lamp","image":"images/lamp.jpg"}]
```

## System design

See the [target system design](docs/SYSTEM_DESIGN.md) and [implementation plan](docs/MILESTONES.md). The prototype uses a complete immutable snapshot identified by a content hash. `CURRENT` changes only after the new snapshot is fully written. A failed build leaves the prior version live. Repointing `CURRENT` to an older version performs rollback.

## Next measurable milestone

Use a documented subset of [Amazon Berkeley Objects](https://registry.opendata.aws/amazon-berkeley-objects/) with product-level train/query separation. Measure Recall@1/10, p50/p95 latency, throughput, index size and memory for text-only, image-only and fusion. Replace histogram with a learned image encoder, then compare quality and operating cost. Publish the exact dataset manifest, evaluation code, hardware, seeds and results. The dataset is **not downloaded or bundled** by this repository yet.

Run the current invariant tests with `PYTHONPATH=src python3 -m unittest discover -s tests -v`.
