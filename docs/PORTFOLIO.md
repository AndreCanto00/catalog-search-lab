# Application texts

Every number comes from the file in brackets. Remove the brackets before use.

## CV bullets

- Built a multimodal product search system (SigLIP 2, FAISS, FastAPI, PostgreSQL) that raised recall@1
  from 40% to 84% over a TF-IDF and color-histogram baseline on 4,990 held-out products, using a
  leakage-checked benchmark. [`results/baseline_test.json`, `results/learned_test.json`]
- Designed content-addressed index releases with validation gates, atomic activation and rollback under
  concurrent reads; served 10,000 products at 24 ms p95 for one client on a laptop, and used stage
  timings to rule out a C++ rewrite of vector search. [`results/load_local_mps.json`,
  `tests/test_service.py`]

## Short description

Catalog Search Lab finds the same product from a photo, a description, or both. It covers the full
path from a hashed public dataset to a service with versioned indexes, tested failure behavior and
OpenTelemetry tracing of every stage. The benchmark report states confidence intervals, typical
errors and limitations.

## Do not claim yet

- A Gemini gain without its failure rate: MRR rose from 0.374 to 0.454 on 200 difficult queries, but
  59% of the calls failed. The workflow is not part of the service.
- Laptop latency as cloud latency: on Cloud Run a combined query took 710 ms at p50, not 23 ms. The
  service ran privately for about an hour and was then removed.
- Production traffic or scale beyond 10,000 products.
