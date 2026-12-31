# System design

This document describes the implemented system. Model, index and fusion choices are in
[ADR 0002](adr/0002-encoder-index-and-fusion.md) and [ADR 0004](adr/0004-fine-tuned-encoder.md). The dataset is described in
[DATASET.md](DATASET.md).

```mermaid
flowchart LR
  subgraph Offline
    A[ABO metadata and photos<br/>pinned by hash] --> B[Manifest, splits, queries]
    B --> C[SigLIP 2 embeddings]
    C --> D[Artifact<br/>HNSW, weights, LoRA adapter,<br/>re-ranker, labeled queries]
  end
  D --> G{Gate: integrity,<br/>ranking against<br/>the active version}
  G -->|one INSERT| R[(PostgreSQL<br/>activations, products)]
  subgraph Service process
    W[Refresh thread] -->|swap one reference| E[Immutable engine]
    S[FastAPI] --> E
  end
  R --> W
  D --> W
  S <--> M[Encoder child process]
  S -->|titles| R
  U[Client] --> S
  S --> T[OpenTelemetry traces and metrics,<br/>JSON logs]
```

## Request path

1. Middleware caps the body while it streams and assigns a request ID.
2. The service reads its engine reference once. The whole request uses that engine.
3. The encoder process selects the model that this engine names. It decodes the photo, checks its pixel count and embeds photo and text.
4. The fused vector retrieves 100 candidates from HNSW. TF-IDF adds its own top 100.
5. All candidates get an exact hybrid score. Ties go to the lower product ID.
6. With photo and text, three small networks reorder the first 10, if the release holds them
   ([ADR 0006](adr/0006-reranker-in-the-release.md)).
7. PostgreSQL supplies titles for the engine's version.

## Artifacts, activation and rollback

An artifact directory is written under a temporary name and published with one rename. Its version is
a hash of its metadata, and the metadata has the SHA-256 of every file. Loading checks the hashes,
schema, model version, dimension and record counts. `promote` also runs 200 known queries from the
train split and needs 95% of them to find their product in the top 10.

An artifact also holds 1,000 labeled validation products, embedded with its own model. `promote` ranks them with
the candidate and the active version, and refuses a candidate that loses more than 0.01 MRR for any query type. Both
catalogs are reduced to their shared products first, so a larger catalog does not count as worse.

The LoRA adapter of a tuned model is part of the artifact. Before a server switches, it loads the adapter beside the
current model and checks that it reproduces a stored photo and title vector.
[ADR 0005](adr/0005-model-and-index-release.md) has the reasons and measurements.

`activations` is append-only, and its newest row is the active version. Activation and rollback are
each one `INSERT`. Servers poll every 5 seconds, load the new artifact beside the old one, then
swap one reference. Different server processes can therefore serve different versions for a few
seconds. Each response names its version, so this is visible and each response stays coherent.

PostgreSQL holds the activation history and display metadata. It is not a second search index.

## Failure behavior

Each row has a test in `tests/test_service.py`, `tests/test_encoder.py`, `tests/test_release.py` or
`tests/test_artifacts.py`.

| Failure | Behavior |
| --- | --- |
| Corrupt, oversized or unsupported image | 422 `invalid_image`; more bytes than allowed gives 413 |
| Malformed request | 422 `invalid_request`, without repeating the input |
| Model too slow | 503 `model_unavailable`; the process is killed and replaced |
| Queue too long | 503 `overloaded`; the process is not killed |
| No active index | 503 `index_unavailable`, not ready |
| Corrupt candidate | `promote` fails, nothing changes |
| Candidate ranks worse than the active version | `promote` names the query types and changes nothing |
| Model does not match its index | The old engine keeps serving; `/readyz` shows the reason |
| Artifact damaged after activation | The old engine keeps serving; `/readyz` shows the reason |
| Database outage | Results without titles and `degraded: ["product_metadata"]`; the service retries after 5 seconds |
| Product missing from metadata | The result has a null title |

### When a new server takes traffic

Cloud Run sends requests to a server only after `GET /startupz` succeeds. The model must be loaded, and then:

| Registry says | Takes traffic | Reason |
| --- | --- | --- |
| A version is active, and it is loaded | Yes | Normal start |
| A version is active, but it cannot be loaded | No | A new revision fails, and the old one keeps the traffic |
| Nothing is active, or the tables do not exist yet | Yes, searches get 503 `index_unavailable` | First deployment: it must succeed before anything can be promoted, and the operator job creates the tables after it |
| No answer | No, it asks again every 5 seconds | It cannot learn which version is active |

Cloud Run stops a server that is not admitted after 120 seconds of checks. With no other server running, callers wait
during a database outage instead of getting a quick 503. The check applies only to the start: a running server keeps
its engine and its traffic when the database fails.

## Capacity

Vector storage is `products x 768 x 4` bytes: 30.7 MB for 10,000 products. The HNSW file is
33.4 MB, 9% more. The engine also keeps one decoded copy of the vectors for exact scoring. By the
same arithmetic, 1 million products need about 3.3 GB for the index and 3.1 GB for that copy. This
is an estimate and was not tested. At that size the copy should go, and sharding or
quantization would need its own measurement.

Measured on an Apple M4 Pro with the encoder on its GPU, 10,000 products, over local HTTP
(`results/load_local_mps.json`):

| Request | p50 / p95, 1 client | p50 / p95, 8 clients | Throughput, 8 clients |
| --- | --- | --- | --- |
| Text | 8.3 / 9.0 ms | 46.3 / 47.3 ms | 172 /s |
| Image | 17.3 / 17.9 ms | 119.7 / 121.1 ms | 67 /s |
| Text and image | 23.0 / 23.7 ms | 167.3 / 176.8 ms | 47 /s |

Model inference takes 18.6 ms of a combined request. Vector search takes 0.3 ms, ranking 0.2 ms and
metadata 0.4 ms. The encoder embeds waiting requests for the same model together, up to 8. That raised throughput
with 8 clients from 50 to 71 combined searches per second on the laptop GPU, at the same latency for
one client. More replicas would be the next step. A C++ search path would speed up about 2% of the request. TensorRT needs an NVIDIA GPU,
which neither the development machine nor the Cloud Run service has. Neither is built.

On Cloud Run with 4 vCPUs and no GPU, a combined request took 710 ms at p50 with the original model in the first
deployment. With the fine-tuned model exported in 8 bits it took 479 ms, against 582 ms with PyTorch on the same
instance. [Batches and the 8-bit model](../experiments/batching/README.md) [The benchmark report](BENCHMARK.md#cloud-service-performance) has the details.

## Telemetry

Each search creates one trace, metrics and one JSON log line.

| Signal | Content | In the cloud |
| --- | --- | --- |
| Trace | A `search` span with a child span for each stage, at its real start time | Cloud Trace |
| Metrics | Histograms `catalog_search.request.duration` and `catalog_search.stage.duration`, in seconds, by outcome, modality, index version or stage | Cloud Monitoring, queried with PromQL |
| Log | Request ID, trace ID, outcome, versions, stage times, best similarity and language | Cloud Logging, linked to the trace |
| Model metrics | Histogram `catalog_search.result.score` and counter `catalog_search.result.count`, see below | Cloud Monitoring |

The encoder runs in another process, so it returns the wall-clock start of each of its stages with the
vectors. Time spent waiting for it has no span, because it is a sum of gaps. It is the attribute
`stage.encoder_wait.ms`, and the gap is visible in the trace.

`CATALOG_TELEMETRY_EXPORT=true` sends traces and metrics straight to `telemetry.googleapis.com` with
OTLP over HTTP, in background threads. There is no collector to run. The session refreshes its own
token. If the endpoint fails, searches continue. `CATALOG_TRACE_CONSOLE=true` prints spans locally.

Design choices:

- **Every request is traced.** The default sampler follows the caller, and Cloud Run marks most
  requests as not sampled. At high traffic, sample by ratio instead.
- **The caller's trace continues**, through the `traceparent` header.
- **Only listed fields leave the process.** The telemetry module has no field for query text or images.
  FastAPI's own telemetry is off, because it records query strings and error messages. A test checks
  both, and checks that no payload appears in spans or logs.
- **Histogram buckets run from 1 ms to 10 s.** The SDK's default buckets would put every request in one.
- **Shutdown flushes explicitly**, because uvicorn ends the process in a way that skips exit handlers.

Cloud Trace stores the spans in a bucket in the `us` location. `Server-Timing` returns the stage times to
the client.

## Monitoring the model

A search always returns products, so a model that fails does not cause errors. Three signals show it, without labels
and without the query:

| Signal | Meaning |
| --- | --- |
| Best similarity | The highest cosine between the query and a returned product, by input type and index version |
| Weak result | The best similarity is below the release's own limit. There are no empty results: vector search always finds a nearest product, so this takes their place |
| Query language | A guess, from the writing system or from letter sequences |

**The limit comes from the release.** Cosines of text, photos and different models have different ranges. When a server
loads a release, it takes the 1,000 labeled queries inside it and sets each limit at the 5th percentile of their best
similarity. On validation, the 5% of queries below the limit found their product first less often than the rest:
0.31 against 0.58 for titles and 0.21 against 0.64 for photos, with vector scores only.

**Simulated changes.** There is no real traffic. `results/monitoring.json` has 600 searches for each case, on the real
model and index, read back from the metrics. An alert means more than 10% weak results, or a change of more than 15
points in the share of one language. The rates are for windows of 200 searches, resampled from those 600.

| Simulated change | Weak results | Alert, all traffic changed | Half changed | A quarter changed |
| --- | --- | --- | --- | --- |
| None | 6.0% | 1% false alerts | - | - |
| Titles in other languages | 13.7% | 100%, by language | 100% | 100% |
| Products that are not in the catalog | 22.3% | 100% | 96% | 45% |
| Dark, blurred photos | 13.8% | 94% | 43% | 11% |

So the score rule finds large changes and misses small ones. Larger windows help only when the change is strong enough
to pass 10%. The language guess is right for 92% to 99% of whole validation titles, depending on the language, but only
55% to 100% for their first three words. Its errors stay the same from day to day, so the rule looks at changes and not
at the share itself. Languages without training titles, such as Italian, get the label of a similar one.

The language is guessed inside the process. Only its code leaves, never the text.

## Known weak points

Found in a review of the code on 2026-12-20. Three others are fixed: the fixed model version and a gate that could not
find a worse model, with [ADR 0005](adr/0005-model-and-index-release.md), and a server that took traffic before it was
ready, with `/startupz`.

| Weak point | Effect | Planned change |
| --- | --- | --- |
| One instance with 8 clients refuses some 8-bit requests after 2 s in the queue | 21% to 27% of photo and combined requests refused in that test | Set the queue limit, requests per instance and autoscaling together |

## API

The service publishes its schema at `/openapi.json`, with examples for text, image and combined
requests. `GET /healthz` is liveness. `GET /startupz` decides when a new server takes traffic. `GET /readyz` needs a loaded index and model. Activation is a
CLI command and is not exposed over HTTP. The API has no authentication of its own: it listens on
localhost, and in the cloud it relies on Cloud Run IAM.
