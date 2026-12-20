# Evaluation protocol

This document defines measurements before model selection. Implement the protocol and lock its version in the benchmark output.

## Dataset and splits

- Create a deterministic ABO subset manifest with source URL, date, product IDs, image IDs, metadata fields and cryptographic hashes. Respect attribution. Do not check large images into Git.
- Split **product IDs** into train, validation and test. Products cannot cross these splits. Within each split, construct query/gallery pairs from different images or modalities of the **same** product so positives exist. Document how products with only one image are handled.
- Define at least: text→image, image→image and combined text+image→product. Prevent identical image bytes appearing on both sides of an image query. Specify relevance by product ID and report the number of queries with valid positives.
- Predeclare a small challenge slice: visually similar products, sparse or multilingual titles, missing image/text, and ambiguous color/shape. Do not tune on test labels.

## Quality and system metrics

- Primary: Recall@1, Recall@10 and MRR by modality and slice. Include confidence intervals or per-query bootstrap uncertainty where practical.
- Retrieval engineering: candidate recall versus exact search, p50/p95 end-to-end latency, throughput at fixed concurrency, error rate, peak memory, index size and build time.
- Reproducibility: dataset manifest hash, split seed, model weights/version, dependency lock, hardware, batch size, index parameters and exact command.
- Cost: local hardware description; for cloud, record actual billing usage and per-1,000-query estimate with its assumptions.

## Required comparisons

1. Current lexical and visual baselines (or corrected equivalents).
2. Learned text/image encoder with exact vector search.
3. Same encoder with FAISS ANN, showing quality/performance tradeoff.
4. Text/image fusion against the best single modality.
5. Baseline retrieval versus Gemini + ADK workflow on a fixed difficult-query holdout, reporting quality gain/loss, latency, error rate and cost. Bound calls per query and include a no-op/fallback on failure.

No fabricated results. A negative result is still a valid result if its cause is investigated. Keep evaluation code and machine-readable outputs in the repository; large predictions may live in ignored artifacts with a reproducible generation command.
