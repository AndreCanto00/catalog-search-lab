# System design specification

## Logical architecture

```mermaid
flowchart LR
  A[ABO manifest and assets] --> B[Validation and feature extraction]
  B --> C[Immutable model and FAISS index artifacts]
  C --> D[Version registry / activation pointer]
  U[Client] --> E[FastAPI retrieval service]
  D --> E
  E --> F[Candidate retrieval]
  F --> G[Ranking / fusion]
  G --> U
  E --> H[OpenTelemetry]
  I[Gemini + ADK quality workflow] --> E
  I --> J[Offline evaluation report]
  P[(PostgreSQL metadata)] --> E
```

## Required design decisions to document before implementation

1. Query/gallery semantics, product ID stability and metadata schema.
2. Encoder choice and preprocessing, embedding dimensionality/normalization, model license and version.
3. FAISS index type, exact-search reference, recall/latency tradeoff, rebuild strategy and memory estimate.
4. Fusion and ranking formula, treatment of missing image/text, score calibration and top-K behavior.
5. Artifact format, checksums, atomic activation, multi-process consistency and rollback semantics.
6. PostgreSQL's role: product metadata and artifact/version registry, not a second unexplained search index.
7. Failure behavior: corrupted image, missing asset, model timeout, stale index, database outage, partial build and Gemini/API failure.
8. Deployment topology and why each managed GCP service is used; local-to-cloud differences.

## API contract target

`POST /v1/search` accepts a validated text and/or image request with `top_k`; returns ordered product IDs, score components, model version, index version and request ID. `GET /healthz` is liveness; `GET /readyz` checks loaded model/index compatibility and required dependencies. Define a typed error schema and size limits. Keep an OpenAPI example in the repository. Do not expose index activation as an unauthenticated public endpoint.

## Update and rollback invariant

Build candidate artifacts in isolation. Validate schema, checksum, record counts, known-query results and benchmark gates. Publish the artifact, then atomically update a single activation reference. A request must use one coherent model/index pair. Preserve the previous working version until the new one is proven. Rollback changes only the activation reference and is tested end to end.

## Performance and capacity analysis

Calculate storage as product count × embedding dimension × bytes per element, plus FAISS and metadata overhead. Estimate index build time and query complexity for exact and ANN search. Benchmark at specified concurrency, catalog size and hardware; include decode, preprocessing, model inference, ANN and metadata fetch timings. Record p50/p95 latency, throughput, errors, memory and cold start. SLO targets should be justified from actual baseline measurements before they become release gates.

## Cloud design constraints

Use a private Cloud Run service if it supports the selected serving path within budget; keep heavyweight index builds offline or in a bounded job. Evaluate Vertex AI only for a clear purpose (for example Gemini access), and document the alternative. Terraform owns project services, IAM, artifact storage, service deployment, monitoring/budget resources where supported, and teardown. Use GitHub Actions for lint/test/build/plan without requiring public deployment. A deployment workflow must be manual and target the dedicated project only. No long-lived service-account key in GitHub.
