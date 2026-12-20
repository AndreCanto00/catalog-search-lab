# Progress log

Claude: append one entry per completed task with task ID, commit, command/check, observed result and any blocker. Do not mark an acceptance criterion passed without evidence.

| Task | Commit | Verification | Result / blocker |
| --- | --- | --- | --- |
| M0.1 | 77ec459 | `python -m unittest discover -s tests -v`; CLI `build` and `search`; HTTP probes | 2 of 2 tests pass, smoke search ranks `lamp-01` first. Probes found dropped connections on bad types, an unverified snapshot and an 843 MB memory peak from a 164 KB PNG. Details in ADR 0001. |
| M0.2 | a47a6ac | Review plus reproduction of the findings marked *observed* | 10 ranked findings and decisions in `docs/adr/0001-prototype-audit.md`. |
| M0.3 | 99fa572 | `git clone`, then `make setup check test` in the clone | Exit 0, 9 tests pass. `a47a6ac` was committed with mypy failing; `99fa572` fixes the gate by exempting the two prototype modules until they are replaced. |
| M0.4 | 99fa572 | `actionlint` and the local equivalents of every CI step | Pass locally. The workflow has not run on GitHub, because there is no remote. |
| M0.5 | a47a6ac | `pytest tests/test_config.py` | 7 pass. Invalid values fail at start, and the database password is absent from errors and `repr`. |
| M1.1 | 8545c4c | Read the bucket's `README.md` and license file | CC BY 4.0. Credit and storage rules in `docs/DATASET.md`. |
| M1.2 | 8545c4c | `SIGKILL` during a partial download at 16,087 of 21,000 images, then a second run | Second run finished with the same manifest SHA-256, `2d97efb8...`. Images verified by S3 MD5, metadata by pinned SHA-256. |
| M1.3 | 8545c4c | `benchmark/data_report.json`; `pytest tests/test_benchmark.py` | 10,000 products accepted, rejections counted by reason. |
| M1.4, M1.5 | 8545c4c | `check_integrity`, with tests that inject leaks | 2,009 / 3,001 / 4,990 products in train / validation / test. No photo is used twice. Query counts are in `benchmark/protocol.json`. |
| M1.6, M1.7 | 8545c4c | Metric test against a hand calculation; load harness test | Pass. |
| M1.8 | 8545c4c | `python -m catalog_search.evaluation.run_baselines --output results/baseline_validation.json` | Validation MRR@100: text 0.474, image 0.166, fusion 0.489. |
| M2.1 | 8545c4c | Model card read; ADR 0002 | SigLIP 2 base, Apache 2.0, pinned revision. No other checkpoint was compared. |
| M2.2 | 8545c4c | `pytest tests/test_encoder.py tests/test_vectors.py` with the real model | Pass. torch and faiss abort in one process on macOS, so the encoder has its own process. `results/embedding.json` reports `git_dirty: true`, because other files were edited during that run. |
| M2.3, M2.4 | 8545c4c | `results/learned_validation.json`, section `ann` | HNSW recall@10 against exact search is 0.9996 at efSearch 128 on 10,000 vectors. |
| M2.5 | 8545c4c | Ablation on validation | Table in ADR 0002. |
| M2.6 | 8545c4c | `pytest tests/test_artifacts.py` | Modified or missing files and another model version are rejected. |
| M2.7 | see log | Test split run once after ADR 0002 was committed, with `--weights-from results/learned_validation.json` | Fusion recall@1 0.401 for the baseline and 0.841 as served. MRR@100 0.469 and 0.898. Files `results/*_test.json`. |
| M2.8 | see log | `results/load_local_mps.json`, stage timings from the service | Model inference is 18.6 of about 23 ms for a fusion request. Vector search is 0.3 ms. C++ and TensorRT are not justified. |
| M3.1 - M3.7 | see log | `pytest`, 82 tests, with a real PostgreSQL 16 server that the outage test stops and restarts | Pass. Includes activation and rollback while four readers run. |
| M3.8 | see log | `make demo`, then `python -m catalog_search.evaluation.run_load` | 1,800 measured requests at concurrency 1, 4 and 8 without errors. Fusion p95 is 23.7 ms at concurrency 1 and 168 ms at 8; throughput levels off near 48 requests/s. |
