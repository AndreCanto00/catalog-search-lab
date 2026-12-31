# ADR 0006: A re-ranker inside the release

Status: accepted, 2026-12-31. Builds on [ADR 0005](0005-model-and-index-release.md).

## Problem

With photo and title the right product is often among the first results, but not first.
[An experiment](../../experiments/rerank/README.md) showed that three small networks put it first more often, on 5,000 products that no
earlier experiment had used. The service needs them without a new way to deploy or to fail.

## Decision

1. **One file in the artifact.** `reranker.safetensors` (1.6 MB) holds the three networks. The artifact hash covers it, so it is activated
   and rolled back together with model, index and weights. Releases without the file work as before.
2. **NumPy, in the server process.** That process holds FAISS and cannot load torch. Going through the encoder process would add a second
   trip for a step of 0.2 ms.
3. **Only photo and text together, and only the first 10 results.** This is what the networks learned and what was tested. The order does not
   depend on `top_k`.
4. **The gate needs no change.** `promote` ranks its queries with the same engine, so it refuses a re-ranker that ranks worse.
5. **It needs the tuned model.** The networks learned from its vectors. `build` and the server refuse it with the base model.
6. **The API shows it.** `components.rerank` orders the reordered results and is null for all others. `score` stays the search score, so it may
   rise again within the first 10. The web page describes the difference in similarity in words that fit both cases.

## Evidence

| Check | Result |
| --- | --- |
| NumPy against the tested PyTorch networks, 5,000 searches of the v4 test | Same order in all, largest difference 0.000002 |
| Recall@1 with 10,000 products and the 8-bit model, 3,001 validation searches | 0.819 to 0.842, +0.022 [0.009, 0.034] |
| Recall@1 of the 5,000 v4 products in a catalog of 10,000 | 0.714 to 0.739, +0.024 [0.013, 0.035] |
| Real service: gate, activation, rollback | All work. 105 searches during the switch, none failed |
| Time of the step in the service, M4 Pro | p50 0.21 ms, p95 0.23 ms, of 53 ms for the request |

Sources: [`service_catalog.json`](../../experiments/rerank/service_catalog.json) and
[`release.json`](../../experiments/rerank/release.json).

## Limits

- The gain is smaller with 10,000 products (0.02) than with 105,000 (0.04), because the search makes fewer errors there.
- The gate saw a gain of only 0.003 MRR on its 1,000 queries, with a 95% interval of -0.009 to 0.015. So it protects against damage but does not
  prove the gain. The engine and the offline code gave the same rank in all 1,000.
- The validation products also chose the version of the networks. The v4 products did not, but the comparison with 10,000 products was made after
  the v4 test.
- A server image from before this change refuses a release with a re-ranker and keeps its current one. Deploy the image first, then promote.
- Not deployed to the cloud, and not measured on Cloud Run.
- The static demo on GitHub Pages does not use it.
