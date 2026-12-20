# Benchmark report

Protocol version 1, described in [DATASET.md](DATASET.md). The catalog for each query is its own split.
Every query has one relevant product. Brackets are 95% percentile-bootstrap intervals over queries,
from 1,000 resamples.

## Quality on the test split

Weights were chosen on validation and committed in `0fcb702` before this split was evaluated.

| Queries | System | Recall@1 | Recall@10 | MRR@100 |
| --- | --- | --- | --- | --- |
| text (4990) | Baseline | 0.384 [0.371, 0.398] | 0.563 [0.550, 0.577] | 0.453 [0.441, 0.465] |
| text (4990) | SigLIP 2 only, exact | 0.600 [0.588, 0.614] | 0.905 [0.897, 0.913] | 0.712 [0.702, 0.722] |
| text (4990) | Hybrid, exact | 0.669 [0.656, 0.682] | 0.918 [0.910, 0.925] | 0.763 [0.753, 0.773] |
| text (4990) | Hybrid, as served | 0.669 [0.656, 0.682] | 0.918 [0.910, 0.925] | 0.763 [0.753, 0.773] |
| image (4990) | Baseline | 0.109 [0.100, 0.118] | 0.206 [0.194, 0.216] | 0.142 [0.134, 0.151] |
| image (4990) | SigLIP 2 only, exact | 0.614 [0.601, 0.627] | 0.821 [0.810, 0.832] | 0.690 [0.678, 0.701] |
| image (4990) | Hybrid, exact | 0.614 [0.601, 0.627] | 0.821 [0.810, 0.832] | 0.690 [0.678, 0.701] |
| image (4990) | Hybrid, as served | 0.614 [0.601, 0.627] | 0.821 [0.810, 0.831] | 0.689 [0.677, 0.700] |
| fusion (4990) | Baseline | 0.401 [0.388, 0.416] | 0.580 [0.567, 0.594] | 0.469 [0.457, 0.482] |
| fusion (4990) | SigLIP 2 only, exact | 0.800 [0.789, 0.810] | 0.979 [0.975, 0.983] | 0.870 [0.863, 0.877] |
| fusion (4990) | Hybrid, exact | 0.841 [0.831, 0.851] | 0.984 [0.981, 0.988] | 0.898 [0.892, 0.905] |
| fusion (4990) | Hybrid, as served | 0.841 [0.831, 0.851] | 0.984 [0.980, 0.987] | 0.898 [0.892, 0.905] |
| text_multilingual (2430) | Baseline | 0.078 [0.067, 0.088] | 0.170 [0.155, 0.186] | 0.108 [0.097, 0.119] |
| text_multilingual (2430) | SigLIP 2 only, exact | 0.331 [0.312, 0.347] | 0.697 [0.679, 0.715] | 0.451 [0.435, 0.467] |
| text_multilingual (2430) | Hybrid, exact | 0.362 [0.343, 0.380] | 0.718 [0.699, 0.735] | 0.483 [0.467, 0.498] |
| text_multilingual (2430) | Hybrid, as served | 0.362 [0.343, 0.380] | 0.717 [0.699, 0.735] | 0.482 [0.467, 0.498] |
| fusion_incomplete (494) | Baseline | 0.243 [0.204, 0.279] | 0.395 [0.352, 0.437] | 0.298 [0.261, 0.333] |
| fusion_incomplete (494) | SigLIP 2 only, exact | 0.636 [0.593, 0.680] | 0.864 [0.832, 0.893] | 0.716 [0.681, 0.751] |
| fusion_incomplete (494) | Hybrid, exact | 0.652 [0.607, 0.694] | 0.878 [0.850, 0.905] | 0.732 [0.698, 0.767] |
| fusion_incomplete (494) | Hybrid, as served | 0.652 [0.607, 0.694] | 0.878 [0.850, 0.905] | 0.732 [0.698, 0.767] |

| Slice, combined queries | Queries | Baseline MRR | Served MRR |
| --- | --- | --- | --- |
| color_or_shape_variant | 137 | 0.593 [0.522, 0.664] | 0.894 [0.854, 0.935] |
| lookalike | 2549 | 0.379 [0.361, 0.396] | 0.871 [0.861, 0.881] |
| near_identical_photo | 61 | 0.633 [0.528, 0.739] | 0.965 [0.929, 0.992] |
| sparse_title | 52 | 0.419 [0.298, 0.558] | 0.819 [0.738, 0.902] |
| title_in_description | 42 | 1.000 [1.000, 1.000] | 0.960 [0.917, 1.000] |

"Hybrid" adds a TF-IDF score on product descriptions to the SigLIP 2 score. For photo-only queries it
equals SigLIP 2, because there are no words. "As served" uses approximate search and the two-stage
code of the service; the others score every product exactly.

## Errors

Of 4,990 combined queries, 795 do not rank the right product first. In 591 of these, the product
ranked first has the same product type. Shoes are 169 of the 795, 20% of all shoe queries. Examples
from the logs:

- A ring in size 6 loses to the same ring in size 1, sold as a separate product whose photos and
  exact title differ. The benchmark counts this as an error.
- "Men's Black Canvas Sneakers" loses to "Men's Black PU Sneakers": the material is hard to see.
- "Casual Daypack - Navy Blue" loses to another backpack of the same brand.

Title-only queries in other languages are the weakest set, at 0.362 recall@1.

On the 42 queries whose title is repeated in the description, the word baseline is perfect and this
system is not (0.960 MRR). Exact text matches get only a small weight.

## Approximate search

HNSW with efSearch 128 returns 99.98% of the exact top 10 on 10,000 vectors and 500 combined test
queries. It takes 0.126 ms at p50 against 0.42 ms for exact FAISS search, with one thread. All
efSearch settings are in `results/learned_*.json`, section `ann`.

## Service performance

`results/load_local_mps.json`: Apple M4 Pro with 12 logical CPUs and 24 GB, encoder on its GPU,
10,000 products, 200 requests per cell after 10 for warm-up. Clients send the next request when the
previous one returns. Times include HTTP, JSON and Base64.

| Request | Clients | p50 | p95 | Requests/s | Errors |
| --- | --- | --- | --- | --- | --- |
| Text | 1 | 8.3 ms | 9.0 ms | 120.2 | 0 |
| Text | 4 | 23.1 ms | 23.8 ms | 172.1 | 0 |
| Text | 8 | 46.3 ms | 47.3 ms | 172.2 | 0 |
| Photo | 1 | 17.3 ms | 17.9 ms | 57.8 | 0 |
| Photo | 4 | 59.9 ms | 60.8 ms | 66.7 | 0 |
| Photo | 8 | 119.7 ms | 121.1 ms | 66.8 | 0 |
| Both | 1 | 23.0 ms | 23.7 ms | 43.4 | 0 |
| Both | 4 | 82.3 ms | 86.4 ms | 48.2 | 0 |
| Both | 8 | 167.3 ms | 176.8 ms | 47.4 | 0 |

Resident memory after the test was 272 MB for the server and 884 MB for the encoder process. GPU
allocations may not be included. The index file is 33.4 MB and builds in under 2 seconds. Embedding
10,000 photos took 96 seconds.

The baseline answers in under 1 ms, because it runs no neural model. Its time excludes HTTP.

## Cloud service performance

`results/load_cloud_run.json`: private Cloud Run service in europe-west1, 4 vCPU and 4 GiB, one
instance, encoder on CPU, the same index, 100 requests per cell after 10 for warm-up. The client was
a laptop on a home network in Italy, so times include the internet round trip and TLS.

| Request | Clients | p50 | p95 | Requests/s | Errors |
| --- | --- | --- | --- | --- | --- |
| Text | 1 | 260 ms | 307 ms | 3.9 | 0 |
| Text | 4 | 894 ms | 1018 ms | 4.5 | 0 |
| Text | 8 | 1729 ms | 1957 ms | 4.4 | 0 |
| Photo | 1 | 521 ms | 561 ms | 2.0 | 0 |
| Photo | 4 | 1782 ms | 1953 ms | 2.2 | 0 |
| Photo | 8 | 3510 ms | 3672 ms | 2.3 | 0 |
| Both | 1 | 710 ms | 1022 ms | 1.3 | 0 |
| Both | 4 | 2939 ms | 3636 ms | 1.3 | 0 |
| Both | 8 | 5119 ms | 5505 ms | 1.6 | 0 |

A combined request is 31 times slower than on the laptop at p50. Model inference takes 667 ms of it
on 4 cloud vCPUs, against 18.6 ms on the laptop GPU. Vector search is under 1 ms in both.

**Cold start** (`results/cold_start_cloud_run.json`, one sample): after scaling to zero, the first text
query took 30.6 seconds. The container took 6 seconds to start Python, the index 2 seconds, and the
encoder process 21 seconds, mostly before it began to read the weights. The next 11 queries took 0.19 to
0.37 seconds.

**Index change under traffic** (`results/rollback_cloud_run.json`): two clients sent 365 requests while the
operator job activated a 5,000-product index and then rolled back. All returned 200, and every
response came from one version. One request was held up on the client side for more than 26 seconds;
the server received it after the rollback.

**Telemetry** (`results/telemetry.json`): on Cloud Run, all 183 logged searches had a stored trace. With
export on, p50 rose by 0.2 to 0.35 ms on the laptop, measured with 300 requests per type.

That second deployment, with 50 requests per type, had a combined p50 of 554 ms against 710 ms in the
first. The code for search was the same, so treat cloud latency as varying by at least this much.

## Fine-tuned encoder

Measured on the v2 test split, 5,000 products that the results above did not use. Recall@1 for photo and title rises
from 0.835 to 0.876. The local demo uses this model; the performance tables below are
from the original one, which has the same size and speed. [Training report](TRAINING.md).

## Faster inference on CPU

In a local arm64 container, 8-bit weights in blocks cut the model time for a photo from 96.3 to 50.3 ms and for a title from
36.1 to 15.6 ms, with MRR within 0.002. [Comparison of seven variants](../experiments/cpu_runtime/README.md).

On Cloud Run, with both releases served in turn by one instance, the 8-bit model took text search from 292 to 149 ms
at p50 with one client, and a combined search from 582 to 479 ms. It started in 23 s against 36 s, one sample each.
MRR on 300 queries per type changed by at most 0.0013, with every interval containing 0. With 8 clients one instance
refused up to 27% of combined requests after 2 s in its queue; PyTorch kept them waiting at Cloud Run instead.
[Results and the thread setting that made the difference](../experiments/batching/README.md).

## Query rewriting with Gemini

On 200 difficult text queries, the workflow raised MRR from 0.374 to 0.454, failures included. 59% of
the calls failed and p50 latency was 9.5 s, so it stays offline. Details, the control without a model
and the cost are in [ADR 0003](adr/0003-quality-workflow.md).

## Limitations

- SigLIP 2 was trained on web data that may include these product photos. That could raise the scores.
- Products with one photo, without English text, and phone cases were excluded. Results do not
  describe the whole ABO catalog.
- The query photo is another photo from the same listing, not one taken by a customer.
- The test catalog has 4,990 products. A larger one is harder, and no larger one was tested.
- The tables above cover one learned model. [Two others](../experiments/encoder_comparison/README.md) were compared on
  validation only.
- Local latency has client and server on one laptop. Cloud latency has one client location and one
  short run.
- The service applies its weights to its full catalog of 10,000 products; they were tuned on 3,001.

## Reproduce

```bash
make setup data
uv run python -m catalog_search.evaluation.run_baselines --output results/baseline_validation.json
uv run python -m catalog_search.evaluation.run_learned --output results/learned_validation.json
uv run python -m catalog_search.evaluation.run_baselines --split test --text-weight 0.9 \
  --output results/baseline_test.json
uv run python -m catalog_search.evaluation.run_learned --split test \
  --weights-from results/learned_validation.json --output results/learned_test.json
uv run python -m catalog_search.evaluation.tables
make demo   # in another terminal:
uv run python -m catalog_search.evaluation.run_load --requests 200 \
  --output results/load_local_mps.json
```

Each result file records the manifest and query hashes, commit, hardware and package versions.
