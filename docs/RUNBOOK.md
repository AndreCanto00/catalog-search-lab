# Operations runbook

## Local

| Task | Command |
| --- | --- |
| Install | `make setup` |
| Download data and model, embed the catalog | `make data` |
| Run everything | `make demo`, then open http://127.0.0.1:8000 |
| Checks | `make check test` |

With your own PostgreSQL, set `CATALOG_DATABASE_URL` and use the operator commands:

```bash
catalog-search migrate
catalog-search build            # prints the artifact version; nothing is served yet
catalog-search promote VERSION  # checks the artifact, then activates it
catalog-search status
catalog-search rollback         # activates the previous different version
catalog-search serve
```

## Release a new index or model

To release the fine-tuned model with its re-ranker, embed the catalog with it, then build with its adapter and weights:

```bash
uv run python -m catalog_search.evaluation.embed --adapter models/random/epoch-3 \
  --output results/training/embedding.json
catalog-search build --adapter models/random/epoch-3 --weights results/training/selection.json \
  --reranker models/reranker/reranker.safetensors
```

Servers from before ADR 0006 refuse a release with a re-ranker and keep the current one. Update the image first.

1. `build` writes an artifact next to the old ones. It cannot affect traffic.
2. `promote` checks checksums, compatibility and 200 known queries. Then it prints the MRR of the active version and
   of the candidate for each query type. If one check fails, it exits with an error and the active version
   does not change.
3. Watch `/readyz` until `index_version` is the new version. Servers poll every 5 seconds.
4. If quality or errors get worse, run `rollback`. It only adds one row.

Two rollbacks in a row return to the newer version, because each one selects the previous different
version. `rollback` skips the quality comparison. `promote VERSION` selects a version yourself, but refuses one that
ranks worse than the active version.

Keep old artifact directories: a rollback needs the files.

## Cloud

Create `infra/gcp/dev.env` from the example. `infra/gcp/deploy.sh` runs `guard.sh` first. The guard
refuses to continue unless the account, the application default credentials, the project number and
the billing account all match that file.

```bash
infra/gcp/deploy.sh bootstrap
infra/gcp/deploy.sh plan && infra/gcp/deploy.sh apply         # storage, registry, budget
IMAGE=$(infra/gcp/deploy.sh build)
infra/gcp/deploy.sh plan "$IMAGE" && infra/gcp/deploy.sh apply  # database, service, job
infra/gcp/deploy.sh publish VERSION
infra/gcp/deploy.sh operate rollback
```

Read each plan before `apply`. The cloud service gets CPU only during requests, so it notices a new
activation on the first requests after it. Those requests may still get the old version.
A new revision takes traffic only when its model and index are loaded (`/startupz`). The first deployment is the
exception: it starts with no index and possibly no tables, so searches fail until the first `publish`. On CPU, promote
the release that holds the exported 8-bit model (`catalog-search build --exported`): it is faster on Cloud Run.
Switching a running service to it takes over a minute, because it reads the model files from the bucket.
After the very first activation, the service returned 503 `index_unavailable` for over 7 seconds of
requests. Under steady traffic, the two later changes caused no errors.

Cleanup is described in [COSTS.md](COSTS.md).

## Traces and metrics

In the cloud, export is on. To send local searches to the project as well, set
`CATALOG_TELEMETRY_EXPORT=true`, `CATALOG_GCP_PROJECT` and `CATALOG_GCP_REGION`, and point
`GOOGLE_APPLICATION_CREDENTIALS` to the isolated credentials.

- Open a trace from a log line: in Logs Explorer, filter on `jsonPayload.request_id` and follow the trace
  link. Every response has that ID in `X-Request-ID`.
- 95th percentile of each stage, in Metrics Explorer with PromQL:

  ```promql
  histogram_quantile(0.95, sum by (le, stage) (rate({"catalog_search.stage.duration_bucket"}[5m])))
  ```

- Failed requests:

  ```promql
  sum by (outcome) (rate({"catalog_search.request.duration_count", outcome!="ok"}[5m]))
  ```

- Share of weak results. Alert above 0.10, with at least 200 searches in the window:

  ```promql
  sum(increase({"catalog_search.result.count", weak="true"}[1h]))
    / sum(increase({"catalog_search.result.count"}[1h]))
  ```

- Change in the share of each language since last week. Alert above 0.15 in either direction:

  ```promql
  abs(
    sum by (language) (increase({"catalog_search.result.count", language!="none"}[1d]))
      / scalar(sum(increase({"catalog_search.result.count", language!="none"}[1d])))
    - sum by (language) (increase({"catalog_search.result.count", language!="none"}[1d] offset 7d))
      / scalar(sum(increase({"catalog_search.result.count", language!="none"}[1d] offset 7d)))
  )
  ```

The last two queries are written but have not run on Google Cloud. The same rules were tested on simulated traffic with
`uv run python -m catalog_search.evaluation.run_monitoring --version VERSION`.

## Symptoms

| Symptom | Meaning | Action |
| --- | --- | --- |
| `/readyz` 503, `model: loading` | The encoder is starting or was replaced after a timeout | Wait. If it repeats, look for `model_unavailable` in the logs. |
| `/readyz` 503, `index_version: null` | Nothing is active, or the database was down at start | `status`, then `promote` |
| `/startupz` 503 for longer than a minute, or a Cloud Run revision that does not start | The database is down, or the active artifact cannot be loaded | Read the `refresh_failed` log line. Restore the database, or `rollback`. |
| `refresh_error`: `The model does not reproduce the vectors of this index` | The artifact was embedded with another model or library version | `rollback`, then embed and build again |
| `refresh_error` with a checksum message | The active artifact is damaged; the old engine still serves | `rollback`, then build again |
| Many weak results | New kinds of queries, products that are not sold here, bad photos, or a broken model input | Compare input types and languages in the metrics. If it began with a release, `rollback`. |
| `degraded: ["product_metadata"]` | The database is unavailable | Restore it; the service recovers without a restart |
| Export succeeds but Cloud Trace is empty | `observability.googleapis.com` is off, so the project has no bucket for traces. Google drops them without an error. | Apply the Terraform plan, which enables it; the bucket appears within a minute |
| 503 `overloaded` | Requests queue for longer than `CATALOG_QUEUE_TIMEOUT_SECONDS` | Add replicas |
