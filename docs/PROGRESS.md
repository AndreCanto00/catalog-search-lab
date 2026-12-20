# Progress log

One entry per completed task: task ID, commit, check that was run, observed result and any blocker. No acceptance criterion is marked passed without evidence.

| Task | Commit | Verification | Result / blocker |
| --- | --- | --- | --- |
| M0.1 | aa156d3 | `python -m unittest discover -s tests -v`; CLI `build` and `search`; HTTP probes | 2 of 2 tests pass, smoke search ranks `lamp-01` first. Probes found dropped connections on bad types, an unverified snapshot and an 843 MB memory peak from a 164 KB PNG. Details in ADR 0001. |
| M0.2 | 94e38f5 | Review plus reproduction of the findings marked *observed* | 10 ranked findings and decisions in `docs/adr/0001-prototype-audit.md`. |
| M0.3 | c431138 | `git clone`, then `make setup check test` in the clone | Exit 0, 9 tests pass. `94e38f5` was committed with mypy failing; `c431138` fixes the gate by exempting the two prototype modules until they are replaced. |
| M0.4 | c431138 | `actionlint` and the local equivalents of every CI step | Pass locally. The workflow has not run on GitHub, because there is no remote. |
| M0.5 | 94e38f5 | `pytest tests/test_config.py` | 7 pass. Invalid values fail at start, and the database password is absent from errors and `repr`. |
| M1.1 | 0fcb702 | Read the bucket's `README.md` and license file | CC BY 4.0. Credit and storage rules in `docs/DATASET.md`. |
| M1.2 | 0fcb702 | `SIGKILL` during a partial download at 16,087 of 21,000 images, then a second run | Second run finished with the same manifest SHA-256, `2d97efb8...`. Images verified by S3 MD5, metadata by pinned SHA-256. |
| M1.3 | 0fcb702 | `benchmark/data_report.json`; `pytest tests/test_benchmark.py` | 10,000 products accepted, rejections counted by reason. |
| M1.4, M1.5 | 0fcb702 | `check_integrity`, with tests that inject leaks | 2,009 / 3,001 / 4,990 products in train / validation / test. No photo is used twice. Query counts are in `benchmark/protocol.json`. |
| M1.6, M1.7 | 0fcb702 | Metric test against a hand calculation; load harness test | Pass. |
| M1.8 | 0fcb702 | `python -m catalog_search.evaluation.run_baselines --output results/baseline_validation.json` | Validation MRR@100: text 0.474, image 0.166, fusion 0.489. |
| M2.1 | 0fcb702 | Model card read; ADR 0002 | SigLIP 2 base, Apache 2.0, pinned revision. No other checkpoint was compared. |
| M2.2 | 0fcb702 | `pytest tests/test_encoder.py tests/test_vectors.py` with the real model | Pass. torch and faiss abort in one process on macOS, so the encoder has its own process. `results/embedding.json` reports `git_dirty: true`, because other files were edited during that run. |
| M2.3, M2.4 | 0fcb702 | `results/learned_validation.json`, section `ann` | HNSW recall@10 against exact search is 0.9996 at efSearch 128 on 10,000 vectors. |
| M2.5 | 0fcb702 | Ablation on validation | Table in ADR 0002. |
| M2.6 | 0fcb702 | `pytest tests/test_artifacts.py` | Modified or missing files and another model version are rejected. |
| M2.7 | see log | Test split run once after ADR 0002 was committed, with `--weights-from results/learned_validation.json` | Fusion recall@1 0.401 for the baseline and 0.841 as served. MRR@100 0.469 and 0.898. Files `results/*_test.json`. |
| M2.8 | see log | `results/load_local_mps.json`, stage timings from the service | Model inference is 18.6 of about 23 ms for a fusion request. Vector search is 0.3 ms. C++ and TensorRT are not justified. |
| M3.1 - M3.7 | see log | `pytest`, 82 tests, with a real PostgreSQL 16 server that the outage test stops and restarts | Pass. Includes activation and rollback while four readers run. |
| M3.8 | see log | `make demo`, then `python -m catalog_search.evaluation.run_load` | 1,800 measured requests at concurrency 1, 4 and 8 without errors. Fusion p95 is 23.7 ms at concurrency 1 and 168 ms at 8; throughput levels off near 48 requests/s. |
| Correction | cf445e6 | `make data` in a fresh clone failed | The ignore rule `data/` also excluded `src/catalog_search/data/`, so commits from the benchmark up to `cf445e6` did not contain that package, and `git_dirty: false` in the first result files was wrong. All result files were then generated again from a clean clone of `cf445e6`. Quality numbers were identical and the index artifact had the same version, `2b29d2c4539a1061`. The commits named above for M1 and M2 need `cf445e6` to run. |
| M4.1, M4.3 | see log | `docs/QUALITY_WORKFLOW.md`, `benchmark/hard_queries.json` | Contract documented. Holdout has 200 test queries; recall@1 is 0.218 for flagged and 0.715 for other test text queries. |
| M4.2 | see log | `pytest tests/test_quality_agent.py` | 10 pass with a simulated model: valid, malformed, failing and slow output. |
| M5.4 preparation | see log | Image run locally with 4 CPUs, 4 GB, read-only artifacts, no internet, PostgreSQL 16 | Ready in 4 seconds as a non-root user, same results as outside the container. This was arm64; Cloud Run uses amd64. |
| M5.5 | see log | `actionlint`, `shellcheck` | Pass. The workflow has never run, because there is no GitHub repository. |
| M6.1, M6.5 | see log | Numbers compared with `results/` | README and application texts use only measured values and name what is not measured. |
| M6.2 | see log | Clone, `make setup check test data`, then the demo command | 94 tests pass; data preparation took 7 min 11 s with the model already cached. |
| M6.2a | see log | `docs/DEMO_DESIGN.md`, checks in headless Chrome | Pass. Screen reader, Safari and Firefox were not checked. |
| M4.4 | 992f64d, then see log | `run_agent` on validation, weights committed, then test once | MRR 0.374 to 0.454 on 200 queries; 118 calls failed (quota and time limit); p95 15.1 s. The test was not repeated. |
| M4.5 | see log | `docs/adr/0003-quality-workflow.md` | Workflow stays offline. |
| M5.1 | see log | `infra/gcp/guard.sh` | Pass: personal account, project `ml-1-518312`. The project had no buckets before. |
| M5.2 | see log | `gcloud billing budgets list` | Budget of 15 EUR active, alerts at 25, 50, 90 and 100 percent, and on a forecast of 100 percent. |
| M5.3 | see log | Two plans read and applied: 15 resources, then 4 | The first apply failed because the IAM API was not in the list. Added, applied again. |
| M5.4 | see log | Plan of 9 resources applied, `deploy.sh publish`, authenticated queries, `/readyz` | Ready; same top 3 products as locally. A request without a token gets 403. The first queries after the first activation got 503. |
| M5.6 | see log | `results/load_cloud_run.json`, `results/cold_start_cloud_run.json` | 900 requests, 0 errors; combined p50 710 ms with one client; cold start 30.6 s, one sample. Open: observed spend, which billing reports later. |
| M5.7 | see log | `results/rollback_cloud_run.json`; `deploy.sh destroy-plan`, `apply`, `inventory` | Rollback under traffic: 365 responses, all 200. The first teardown stopped because PostgreSQL would not drop a user and database in use. Fixed with `deletion_policy = "ABANDON"` and run again: only the Terraform state bucket remains. |
| M6.3, M6.4 | see log | Documents compared with the code and `results/` | Cloud results, cold start and the missing telemetry exporter are stated. |
| M6.6 | see log | `make check`, 95 tests, `shellcheck`, `actionlint`, secret scan of files and history | Pass; scan findings are placeholders and hashes. The email address is gone from every commit. |
| M3.7, telemetry export | see log | `tests/test_telemetry.py`, `tests/test_service.py`; stored traces compared with logs | 98 tests pass. Local: 930 of 930 traces stored. Cloud Run: 183 of 183, joined to Cloud Run's own trace. |
| Findings | see log | Reading the data back from Google Cloud | Without the Observability API, exports return success and the traces are dropped; Terraform now enables it. FastAPI's own telemetry recorded query strings, so it is off and a test checks that. |
| Photo search errors, exploratory | see log | `experiments/photo_errors/`, run twice with identical results | On validation, reranking the top 20 by patch similarity adds 0.0120 MRR for photos and 0.0048 for photo and title. Cropping white-background photos lowers MRR. The test split was not used, and the service is unchanged. |
| Release review | see log | `src/catalog_search/cli.py`, `artifacts.py`, `infra/gcp/terraform/service.tf` read | Three weak points found and not yet fixed: the release gate checks index integrity but not quality; the model version is fixed in the code, so a model change is not one atomic release; the startup probe passes before the service is ready. |
| Protocol v2 | 26ff7cb | `catalog_search.data.holdout`, `tests/test_benchmark.py` | 5,000 new test and 6,237 new training products, no product, photo or title shared with v1. Frozen before the comparison below and not yet embedded. |
| Encoder comparison | see log | `experiments/encoder_comparison/` | SigLIP 2 stays. PE Core ties it in English and drops from 0.416 to 0.181 recall@1 in other languages. DINOv2 alone is far behind on photos. SigLIP 2 and PE Core together add 0.028 MRR on photos, at about twice the model time. Validation only. |
| M7.1 Fine-tuning plan and code | 3730482, 5c6d1c2 | `tests/test_training.py`; gradients in half and full precision compared | Plan and success rule committed before the runs. First attempt with 12 layers filled the memory and was stopped; 6 layers train at 33 products per second. |
| M7.2 Three training runs | abed05f | `results/training/`, v1 validation | Mean MRR 0.7533 to 0.8054 for the simplest run. Batches of similar products and a two-encoder teacher did not help. |
| M7.3 One test on v2 | see log | `results/training/test.json` | Photo and title recall@1 0.835 to 0.876. Both conditions of the rule hold. The small `title_in_description` slice lost 0.023 MRR. |
| M7.4 Speed | see log | `experiments/encoder_comparison/tuned_speed.json` | Same number of parameters, same CPU time. |
| M7.5 Documents | see log | Every number compared with its result file | `docs/TRAINING.md`, `docs/EXPERIMENTS.md`, ADR 0004, model card, README, application texts. |
| M7.6 Model and index as one release | 404da41 | `tests/test_release.py`, `tests/test_service.py`, `results/release.json`, Linux container check | 1,796 searches during a switch and a rollback with real models: 0 failed, 0 mixed. The gate refused the original model over the tuned one. First threshold for the model check, 0.999, was too loose for some titles; measured and set to 0.99999. |
| M7.7 CPU runtimes | see log | `experiments/cpu_runtime/results.json` | ONNX Runtime with 8-bit blocks: photo 96.3 to 50.3 ms, title 36.1 to 15.6 ms, passes the release gate. The usual 8-bit conversion fails it, with photo MRR 0.691 to 0.213. Local arm64 container only; the service is unchanged. The Cloud Run part of the original task is now M7.8. |
| M8.1 Startup readiness | see log | `tests/test_service.py`; three starts with the real model and index; `terraform fmt` | 122 tests pass. Normal start: admitted after 8.6 s, first search 200. First deployment: admitted after 7.6 s, not ready, search 503. Database outage: refused until the database returned, then admitted and first search 200. The new probe has not run on Cloud Run. |
| M8.2 Model monitoring | d6b4ea1 | `results/monitoring.json`, `results/language.json`, `tests/test_service.py`, `tests/test_language.py`, `tests/test_telemetry.py` | 137 tests pass. Three simulated changes raise an alert, normal traffic does not. A test checks that metrics hold no query text. The alert queries for Google Cloud have not run there. |
| M8.3 Several photos per product | see log | `benchmark/v3`, `tests/test_benchmark.py`, `experiments/gallery_photos/` | Rule committed before the results. No variant passes: photo MRR 0.798 to 0.704 with all photos. Cause checked: the model matches the kind of shot. The index keeps one photo. |
| M8.5 New demo design | see log | `docs/DEMO_DESIGN.md`; scripted checks and screenshots in headless Chrome; `make check` tests | Pass: keyboard, contrast, four screen widths, 200% text and nine error or empty states. 148 tests pass. Screen reader, Safari and Firefox were not checked. |
| M7.8, M8.4 8-bit model on Cloud Run, batches | see log | `experiments/batching/results.json`, `results/`; same-instance runs in the order PyTorch, 8-bit, 8-bit, PyTorch; Cloud Run job for thread settings; teardown with `destroy-plan`, `apply`, `inventory` | 8-bit: text 292 to 149 ms, combined 582 to 479 ms with one client; MRR change at most 0.0013, intervals contain 0; start 23 s against 36 s, one sample each. Batches of 8 help in three of four settings and are the default. Only the state bucket remains. Billing not yet read. |
| Findings of the cloud test | see log | Cloud Run logs, `tests/test_service.py`, `tests/test_config.py` | The first real deployment was refused by `/startupz`: no tables yet. Fixed, with a test that fails without the fix. ONNX Runtime threads spun between the two models; fixed with 4 threads that do not spin. ONNX Runtime sent one telemetry event at import; now disabled before import. Two of my load runs mixed two releases because the switch took 78 s; they are not used. 150 tests pass. |
| M8.6 Prepare publication | see log | Fresh clone: `make setup check test`; link check of every Markdown file; history search; copy script tried on a clone | 147 passed, 1 skipped (needs local model files). No broken links after one fix. Secrets: none found in any commit. The copy for GitHub drops the two planning documents and other organizations' names from all 55 commits. No LICENSE yet. Not published. |
| M8.6 Publish on GitHub | see log | Owner chose MIT, name `catalog-search-lab`, public. `make check test`; history scan of the copy for other organizations' names, personal email, tokens and keys; first CI run | 150 tests pass. Copy: 59 commits, no match. Pushed to `AndreCanto00/catalog-search-lab` over HTTPS. First CI run passed in 1m16s, with a warning that `actions/checkout@v4` and `astral-sh/setup-uv@v6` target Node.js 20. `deploy.yml` not run. |
| README: how this was built | see log | `make check`; history and copy scan | README says who decided and who wrote the code. Task list and log no longer address the agent or name the two unpublished planning files. |

## Commit identifiers

On 2026-12-20 the history was rewritten once, to remove a personal email address from two planning
documents. No code or result changed, but every commit got a new identifier. The documents use the
new ones. The result files keep the identifier recorded when they were produced:

| Recorded in result file | Same commit now | Files |
| --- | --- | --- |
| `c5a83b018d5d` | `992f64da1ce8` | `results/agent_test.json` |
| `c0e3675c6306` | `04731e124277` | `results/agent_validation.json` |
| `6a604f2771b4` | `cf445e65370d` | `results/baseline_test.json`, `results/baseline_validation.json`, `results/embedding.json`, `results/learned_test.json`, `results/learned_validation.json`, `results/load_local_mps.json` |
| `2ff39a891a11` | `aed7a3dfcf42` | `results/load_cloud_run.json` |
