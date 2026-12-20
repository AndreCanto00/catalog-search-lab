# Catalog Search Lab

Find the same product in a catalog from a photo, a description, or both. This is a complete retrieval
system: a reproducible benchmark, a learned multimodal ranker, and a service that can change its index
under load and roll it back. The task is record reconciliation: decide which catalog entry a new photo or
description refers to, with embeddings, a fine-tuned encoder and a measured quality gate.

**On 4,990 held-out products, it ranks the right product first for 84% of combined photo and text
queries. The TF-IDF and color-histogram baseline reaches 40%.**

| Queries, test split | Baseline recall@1 | This system recall@1 | This system recall@10 |
| --- | --- | --- | --- |
| Photo and title | 0.401 | **0.841** | 0.984 |
| Title | 0.384 | **0.669** | 0.918 |
| Photo | 0.109 | **0.614** | 0.821 |
| Title in another language | 0.078 | **0.362** | 0.717 |

**Fine-tuning raises this further.** A LoRA adapter trained in 12 minutes on a laptop improved every query type on
5,000 new test products, at the same model size and speed. The local demo now uses it. The
table above and the first cloud measurements are from the original model.

| Queries, second test split | Original recall@1 | Fine-tuned recall@1 |
| --- | --- | --- |
| Photo and title | 0.835 | **0.876** |
| Title | 0.663 | **0.699** |
| Photo | 0.618 | **0.683** |
| Title in another language | 0.340 | **0.406** |

[How it was trained, and the two ideas that did not help](docs/TRAINING.md).

A combined query takes 23 ms at p50 and 24 ms at p95 over local HTTP, with one client, 10,000
products and an Apple M4 Pro. Model inference is about 80% of that time.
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
  [All 17 experiments](docs/EXPERIMENTS.md), including the ones that failed, are in one table.
- **Safe model changes.** Model, index and weights are one immutable release. The service switched to the fine-tuned
  model and back during 1,796 searches: none failed and none mixed two versions. A gate compares ranking
  with the active version and refuses a worse one. [ADR 0005](docs/adr/0005-model-and-index-release.md)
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
[Walkthrough](docs/WALKTHROUGH.md) ·
Decisions [0001](docs/adr/0001-prototype-audit.md),
[0002](docs/adr/0002-encoder-index-and-fusion.md),
[0003](docs/adr/0003-quality-workflow.md),
[0004](docs/adr/0004-fine-tuned-encoder.md),
[0005](docs/adr/0005-model-and-index-release.md)

Product data and photos: [Amazon Berkeley Objects](https://registry.opendata.aws/amazon-berkeley-objects/),
credit Amazon.com, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Full credits are in
[DATASET.md](docs/DATASET.md). Code: [MIT](LICENSE). This project is independent of Amazon, Google,
Apple and Anthropic.
