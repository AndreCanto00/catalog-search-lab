# Catalog Search Lab

**Find a product in a catalog from a photo, a description, or both. This repository holds the benchmark, the
fine-tuned model and the service, and shows where the model goes wrong.**

**[Try it in your browser](https://andrecanto00.github.io/catalog-search-lab/)**: see the failure below, then search 10,000 products
with your own photo. The model runs on your device, and your photo stays there.

## More photos made the search worse

Indexing every catalog photo of a product, not only the main one, sounds like an easy gain. Instead, photo MRR fell from
0.798 to 0.704. (MRR is the mean of 1 divided by the rank of the right product.) In 478 searches the right product was first with
one photo and lost with all of them. Every time, the winner was an extra photo of another product. The extra photos fixed only
126 searches.

![Five searches. The photo ranked first shows the same kind of shot as the search photo, but another product](docs/finding.png)

**The model matches the kind of shot before it matches the product.** A detail finds a detail, a text card finds a text
card. These five examples were chosen for readability from the 478.

**Can training remove this?** The hypothesis, four variants and the rule for success were committed before the runs. Each
variant was trained with three seeds:

| MRR on validation, higher is better | Photo, all photos indexed | Photo, one photo indexed | Photo and title |
| --- | --- | --- | --- |
| Reference | 0.705 | 0.799 | 0.955 |
| More training photos | 0.705 | 0.797 | 0.956 |
| Other search photos of the batch as wrong answers | 0.730 | 0.791 | 0.939 |
| The same, with batches grouped by kind of shot | **0.739** | 0.792 | 0.936 |

- **The loss was a cause, the amount of data was not.** The new loss gains 0.025 [0.021, 0.031]; more photos alone gain nothing.
- **It was not released.** Photo and title, the best query type of the service, loses 0.016 to 0.019, and the rule allows
  0.005. The index keeps one photo per product, and the new test split stays unopened.

[The diagnosis](experiments/gallery_photos/README.md) · [The plan](docs/SHORTCUT_PLAN.md) ·
[All results](experiments/shot_shortcut/README.md)

## How well it works

On 5,000 products that no earlier experiment had used, the model in service ranks the right product first for 88% of
searches with photo and title. A LoRA adapter, trained in 12 minutes on a laptop, improved every query type at the same model size
and speed:

| Recall@1, second test split | SigLIP 2 | Fine-tuned, in service |
| --- | --- | --- |
| Photo and title | 0.835 | **0.876** |
| Title | 0.663 | **0.699** |
| Photo | 0.618 | **0.683** |
| Title in another language | 0.340 | **0.406** |

On the first test split, a baseline with TF-IDF and color histograms reaches 0.401 for photo and title, and SigLIP 2
reaches 0.841. [How it was trained](docs/TRAINING.md).

A combined query takes 23 ms at p50 and 24 ms at p95 over local HTTP, with one client, 10,000
products and an Apple M4 Pro. Model inference is about 80% of that time.
This was measured with the original SigLIP 2; the fine-tuned model has the same size and encoding speed.
[Full results, confidence intervals and limitations](docs/BENCHMARK.md).

```mermaid
flowchart LR
  Q[Photo, text or both] --> E[SigLIP 2<br/>own process]
  E --> F[Fused query vector]
  F --> V[FAISS HNSW]
  Q --> L[TF-IDF]
  V --> R[Exact hybrid score]
  L --> R
  R --> O[Ranked products<br/>+ model and index version]
  A[Build] --> G{Checksums and<br/>known queries} --> P[(PostgreSQL<br/>activation log)]
  P -. atomic swap or rollback .-> V
```

![The demo compares a photo of red boots with the best match](docs/demo.png)

## What to look at

- **Evaluation that can be checked.** Products are split before queries are built. Size and color
  variants are merged, and query and gallery share no field and no photo. Weights were chosen on
  validation and committed before the test split was used.
- **Model choices with evidence.** Perception Encoder and DINOv2 were compared with SigLIP 2 and rejected. Training
  had its success rule committed before the first full run, and a fresh test split that was opened once.
  [All 23 experiments](docs/EXPERIMENTS.md), including the ones that failed, are in one table.
- **Safe model changes.** Model, index and weights are one immutable release. The service switched to the fine-tuned
  model and back during 1,796 searches: none failed and none mixed two versions. A gate compares ranking
  with the active version and refuses a worse one. [ADR 0005](docs/adr/0005-model-and-index-release.md)
- **A second look at the first results.** With photo and title, three small networks reorder the first 10 products in 0.2 ms. On
  5,000 unused products, among 105,000, the right one comes first in 60.7% of searches instead of 56.7%. With the 10,000
  products of the service the gain is about 2 points. [ADR 0006](docs/adr/0006-reranker-in-the-release.md)
- **Monitoring without labels.** Each release sets its own limit for a weak result. Simulated changes of language,
  catalog and photo quality were detected from metrics that hold no query content.
  [Results and misses](docs/SYSTEM_DESIGN.md#monitoring-the-model)
- **Defined failure behavior.** Tests stop the real database, kill the model process, and damage index
  files. [The table](docs/SYSTEM_DESIGN.md#failure-behavior) lists what the client sees.
- **Decisions with numbers.** Vector search is 0.3 ms of 23 ms, so there is no C++ or TensorRT here.
  [ADR 0002](docs/adr/0002-encoder-index-and-fusion.md) shows when exact search would also do.

## How this was built

I set the goal, the constraints and the decisions; [Claude Code](https://claude.com/claude-code) wrote most of the
code as an agent, and every commit names it as co-author. The rules it worked under:

- A [task list](docs/MILESTONES.md) with an acceptance check per task, and a [log](docs/PROGRESS.md) with the check,
  result and commit of each one.
- No number without a result file. Rules for success were committed before each experiment, and each test split was
  opened once; a new model choice needs a new split.
- Design choices were mine: I kept SigLIP 2 alone, the single release of model, index and weights, and HNSW, and
  postponed reranking and new encoders until they can be tested on fresh data.
- Cloud work stayed in one private project, under 20 EUR per month, and was removed after the tests.

## Run it

You need [uv](https://docs.astral.sh/uv/), about 5 GB of disk, and macOS or Linux. No cloud account
and no Docker.

```bash
make setup   # Python 3.12 and locked dependencies
make data    # once: 280 MB of products, 1.5 GB model, then embeddings; about 10 minutes on an M4 Pro
make demo    # http://127.0.0.1:8000
```

```bash
curl -s localhost:8000/v1/search -H 'Content-Type: application/json' \
  -d '{"text": "blue ceramic table lamp", "top_k": 3}'
```

Checks: `make check test`.

## Status

| Part | State |
| --- | --- |
| Benchmark, retrieval, service, demo | Done, measured locally |
| Gemini and ADK query rewriting | Measured and kept offline. It raised MRR from 0.374 to 0.454 on 200 difficult queries, but 59% of calls failed and p50 was 9.5 s. [ADR 0003](docs/adr/0003-quality-workflow.md) |
| Fine-tuned encoder | Trained, tested, [documented](docs/TRAINING.md) and served locally. On Cloud Run its 8-bit export cut a text search from 292 to 149 ms and ranked the same. [Results](experiments/batching/README.md) |
| Private Google Cloud deployment | Deployed, measured, rolled back under traffic and removed. A combined query took 710 ms at p50 on 4 vCPUs without a GPU; a cold start took 31 s. [Results](docs/BENCHMARK.md#cloud-service-performance) |
| OpenTelemetry | Traces and metrics reach Cloud Trace and Cloud Monitoring, with one span per stage. Checked on Cloud Run: 183 searches, 183 traces. [Design](docs/SYSTEM_DESIGN.md#telemetry) |
| CI and deployment workflows | CI runs `make check test` on every push; its first run on GitHub passed. The deployment workflow is manual and has not run from GitHub. |

## Documents

[System design](docs/SYSTEM_DESIGN.md) ·
[Benchmark](docs/BENCHMARK.md) ·
[Experiments](docs/EXPERIMENTS.md) ·
[Training](docs/TRAINING.md) ·
[Model card](models/README.md) ·
[Dataset and license](docs/DATASET.md) ·
[Runbook](docs/RUNBOOK.md) ·
[Costs](docs/COSTS.md) ·
[Demo design](docs/DEMO_DESIGN.md) ·
[Public demo plan](docs/DEMO_PLAN.md) ·
Decisions [0001](docs/adr/0001-prototype-audit.md),
[0002](docs/adr/0002-encoder-index-and-fusion.md),
[0003](docs/adr/0003-quality-workflow.md),
[0004](docs/adr/0004-fine-tuned-encoder.md),
[0005](docs/adr/0005-model-and-index-release.md),
[0006](docs/adr/0006-reranker-in-the-release.md)

Product data and photos: [Amazon Berkeley Objects](https://registry.opendata.aws/amazon-berkeley-objects/),
credit Amazon.com, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Full credits are in
[DATASET.md](docs/DATASET.md). Code: [MIT](LICENSE). This project is independent of Amazon, Google,
Apple and Anthropic.
