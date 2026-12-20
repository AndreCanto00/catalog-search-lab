# 8-bit model on Cloud Run, and batches in the encoder

**Questions.** (1) Is the 8-bit model of [CPU runtimes](../cpu_runtime/README.md) faster than PyTorch in the real
service on Cloud Run, at the same quality? (2) Does the encoder serve more searches if it embeds several waiting
searches together?

**Answers.** (1) **Yes, on CPU.** On Cloud Run it halves text search time, makes a combined search about 18% faster
with one client, serves about 70% more text searches with four clients, and ranks the same. A first version gave
no gain for combined searches. The cause: its idle threads kept the cores busy. (2) **Yes, mostly.** Batches of up to 8
add throughput with several clients on the laptop GPU and CPU, and for the 8-bit model on Cloud Run. They cost nothing
with one client. For PyTorch on Cloud Run the result is unclear. The service now uses batches of up to 8.

## Cloud Run: 8-bit against PyTorch

Private service in europe-west1, 4 vCPU and 4 GiB, one instance, 10,000 products, release `c255989271ecefdf`
(PyTorch) against `f3ba169ffaa2b046` (the same model, exported with 8-bit weights in blocks). Both releases were
active in turn on the **same instance**, in the order PyTorch, 8-bit, 8-bit, PyTorch. Each cell is the mean of these
two runs, 50 requests per run after 10 for warm-up. The client was a laptop on a home network in Italy, so times include
the internet round trip.

| Request | Clients | PyTorch p50 / p95 | 8-bit p50 / p95 | PyTorch req/s | 8-bit req/s |
| --- | --- | --- | --- | --- | --- |
| Text | 1 | 292 / 380 ms | **149 / 198 ms** | 3.5 | **6.4** |
| Text | 4 | 714 / 849 ms | **437 / 509 ms** | 5.4 | **9.1** |
| Text | 8 | 1325 / 1511 ms | **831 / 911 ms** | 5.9 | **9.4** |
| Photo | 1 | 383 / 481 ms | 345 / 437 ms | 2.5 | 2.8 |
| Photo | 4 | 1337 / 1562 ms | 1263 / 1715 ms | 3.0 | 3.0 |
| Photo | 8 | 2513 / 2865 ms | 2132 / 2417 ms | 3.2 | 3.6, 21 of 100 refused |
| Photo and title | 1 | 582 / 716 ms | **479 / 594 ms** | 1.7 | **2.1** |
| Photo and title | 4 | 1901 / 2322 ms | 1231 ms / see below | 2.0 | 1.8 |
| Photo and title | 8 | 3616 / 4472 ms | 2147 / 2438 ms | 2.0 | 3.6, 27 of 100 refused |

Model time inside the service, p50 with one client: text 215 ms against 92 ms, photo 295 ms against 273 ms.

Two cells need care:

- **Refused requests.** With 8 clients the 8-bit service answered some requests with 503 `overloaded`: they waited in
  its queue longer than the limit of 2 seconds. PyTorch had none. Cloud Run's request log explains it. With PyTorch the
  container held about one request at a time on average, and the others waited in front of it, at Cloud Run. With the
  8-bit model it held up to eight, so the queue formed inside the service, where the limit applies. A likely cause is
  that PyTorch's threads keep the processor busy between calls, so Cloud Run sends fewer requests; this was not checked.
  The service-side latency of PyTorch therefore hides most of the wait that its clients see.
- **One slow run.** In one 8-bit run with 4 clients, 2 combined requests failed on the client side after 25 to 49
  seconds, which sets that p95. The service logged no failure in that minute. The other run of that cell had none.

**Quality.** 300 validation queries per type, 4 clients, ranks compared query by query:

| Queries | PyTorch MRR@10 | 8-bit MRR@10 | Change, 95% interval | Same rank |
| --- | --- | --- | --- | --- |
| Text | 0.7533 | 0.7545 | +0.0013 [-0.0004, 0.0033] | 98% |
| Photo | 0.6594 | 0.6583 | -0.0011 [-0.0056, 0.0024] | 96% |
| Photo and title | 0.8871 | 0.8871 | 0.0000 [-0.0050, 0.0050] | 99% |

On x86 the service's own check compared the 8-bit vectors of its known queries with the release: cosine 0.99993 to
0.99996, above the limit of 0.995.

**Start.** From "Starting new instance" to a successful `/startupz`, on a new revision, with the release already active:
PyTorch 36.1 s, 8-bit 23.0 s, one sample each. The very first start after a new image took 60.2 s. Switching a running
instance to the 8-bit release took 78 s after the operator job ended, because it reads 434 MB from the bucket while it
keeps serving.

## The threads of the exported model

The first 8-bit deployment used ONNX Runtime's default settings. With one client a combined search was no faster than
PyTorch, because its title part took 187 ms instead of 83 ms. The photo model had just finished, and its idle threads
kept spinning on all cores while the title model ran.

`threads.py` timed six settings on a Cloud Run job with 4 vCPU, each in its own process, twice, in opposite order.
Median model time for a photo followed at once by its title, in the two runs:

| Setting | Photo then title |
| --- | --- |
| PyTorch | 456, 461 ms |
| ONNX Runtime, default | 592, 552 ms |
| No spinning | 476, 528 ms |
| 4 threads | 567, 500 ms |
| **4 threads, no spinning** | **395, 428 ms** |
| 2 threads, no spinning | 631, 648 ms |

The container reports 5 processors for a limit of 4, so the default is wrong there. The service now uses 4 threads
that do not spin (`CATALOG_MODEL_THREADS=4` in Terraform). The cloud table above uses this setting. The runs with
default settings are kept in `results/cloud-*-b1-*.json`.

Measuring on the job also showed that the gain is not the same on every Cloud Run machine. There, a photo alone took
297 to 321 ms with the 8-bit model and 252 to 277 ms with PyTorch, while in the service the 8-bit photo was faster.

## Batches

The encoder takes the oldest waiting search and up to `max_batch - 1` others waiting for the same model, and embeds
them in one call. Nobody waits for a batch to fill. A photo that cannot be read fails only its own search
(`tests/test_encoder.py`).

Laptop, Apple M4 Pro, 150 requests per cell, p50 and requests per second:

| Request | Clients | GPU, batch 1 | GPU, batch 8 | 8-bit CPU, batch 1 | 8-bit CPU, batch 8 |
| --- | --- | --- | --- | --- | --- |
| Text | 1 | 7.9 ms, 126/s | 7.8 ms, 127/s | 13.8 ms, 71/s | 14.1 ms, 70/s |
| Text | 8 | 42.5 ms, 187/s | **35.3 ms, 244/s** | 95.4 ms, 84/s | **84.1 ms, 94/s** |
| Photo | 8 | 116.0 ms, 69/s | **85.3 ms, 91/s** | 276.1 ms, 29/s | 261.7 ms, 31/s |
| Photo and title | 8 | 159.7 ms, 50/s | **111.3 ms, 71/s** | 447.2 ms, 18/s | **353.8 ms, 23/s** |

MRR was identical with and without batches. The encoder process used 881 MB and 914 MB on the GPU, and
1,071 MB and 1,293 MB with the 8-bit model.

Cloud Run, batch 8, one run of 50 requests per cell, on a later revision of the service. That revision may run on
another machine, so compare with care:

| Request | Clients | PyTorch, batch 1 / 8, req/s | 8-bit, batch 1 / 8, req/s |
| --- | --- | --- | --- |
| Text | 4 | 5.4 / 4.8 | 9.1 / **12.1** |
| Text | 8 | 5.9 / 5.7 | 9.4 / **11.6** |
| Photo | 8 | 3.2 / 2.8 | 3.6 / 3.5, none refused |
| Photo and title | 8 | 2.0 / 2.2 | 3.6 with 27% refused / 2.7, none refused |

Batches did not help PyTorch on Cloud Run. One likely reason is the one above: the container rarely held more than one
PyTorch request, so there was little to batch. This was not checked.

## Decision

- **Serve the 8-bit release on CPU.** It is faster on Cloud Run, starts sooner and ranks the same. Keep PyTorch for the
  laptop GPU, where it is faster: a combined search takes 22 ms there against 57 ms for the 8-bit model on the CPU.
  Both are ordinary releases. The one that is promoted decides.
- **Use batches of up to 8** (`CATALOG_MAX_BATCH`, now the default). They helped in three of the four settings and cost nothing
  for a single client.
- **Open.** With one instance and 8 clients the 8-bit service refuses some requests after 2 seconds instead of keeping
  them waiting. That is the overload rule working, but the limit, the number of requests per instance (8) and
  autoscaling should be set together. They were not tuned here.

## Limits

- One instance, one region, a home network. Two runs per cell for the main comparison, one for batches.
- Cloud Run machines differ. Comparisons are only made on one instance, except the batch rows marked above.
- Cold start has one sample per variant.
- The quality check reuses validation queries. It shows that the 8-bit model ranks like PyTorch, not how good the model
  is.
- PyTorch on CPU under `catalog-search serve` stops on macOS. torch and faiss use two OpenMP libraries, and the model
  process imports both. This does not happen on Linux, so the PyTorch CPU numbers come from Cloud Run only.

## Reproduce

Local: with the data, both releases built and `pgserver` installed,

```bash
uv run python experiments/batching/run_local.py OUT \
  gpu:c255989271ecefdf:mps:1 gpu8:c255989271ecefdf:mps:8 int8:f3ba169ffaa2b046:cpu:1 int8-8:f3ba169ffaa2b046:cpu:8
```

Cloud: deploy as in the [runbook](../../docs/RUNBOOK.md), publish both releases, then for each release run
`python -m catalog_search.evaluation.run_load --url URL --token TOKEN --requests 50 --concurrency 1 4 8 --output FILE`,
switching with `deploy.sh operate promote` and `operate rollback`. Wait until `/readyz` names the new version.
`summarize.py` joins the files into [`results.json`](results.json). The individual reports are in `results/`.
