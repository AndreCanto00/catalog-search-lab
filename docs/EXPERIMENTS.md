# Experiment log

Every question asked of the model, in order, with the answer and what was done about it. Negative results are kept.
MRR is the mean of 1 divided by the rank of the right product; higher is better.

| # | Question | Answer | Decision | Evidence |
| --- | --- | --- | --- | --- |
| 1 | Does a learned model beat simple word and color matching? | Yes. Recall@1 for photo and title: 0.401 to 0.841 | Serve SigLIP 2 | [Benchmark](BENCHMARK.md) |
| 2 | Does approximate search lose quality? | Almost none: 99.98% of the exact top 10 | Keep HNSW; exact search would also do at this size | [ADR 0002](adr/0002-encoder-index-and-fusion.md) |
| 3 | Can Gemini rewrite difficult queries? | Yes, MRR 0.374 to 0.454, but 59% of calls failed and p50 was 9.5 s | Keep offline | [ADR 0003](adr/0003-quality-workflow.md) |
| 4 | Where does photo search fail? | Many query photos show labels or textures, not the whole product | Do not start with background removal | [Photo errors](../experiments/photo_errors/README.md) |
| 5 | Does cropping to the product help? | **No.** MRR falls by 0.008 to 0.011 | Dropped | [Photo errors](../experiments/photo_errors/README.md) |
| 6 | Do inner layers of the model help? | Alone, no. To rerank the top 20, yes: +0.012 on photos | Open, needs compression and a latency test | [Photo errors](../experiments/photo_errors/README.md) |
| 7 | Is Perception Encoder better? | **No.** Equal in English, much worse in other languages | Keep SigLIP 2 | [Encoders](../experiments/encoder_comparison/README.md) |
| 8 | Does DINOv2 help with photos? | **No.** Far behind alone, almost nothing when added | Dropped | [Encoders](../experiments/encoder_comparison/README.md) |
| 9 | Does training on the catalog help? | **Yes.** Recall@1 0.835 to 0.876 on new test products, same speed | Released, [ADR 0005](adr/0005-model-and-index-release.md) | [Training](TRAINING.md) |
| 10 | Do batches of similar products train it better? | **No**, slightly worse overall | Keep random batches | [Training](TRAINING.md) |
| 11 | Can it learn from two encoders at once? | **No**, it was already better than that teacher on photos | Dropped | [Training](TRAINING.md) |
| 12 | Does another CPU runtime make the model faster? | Little: 3% to 21% with ONNX Runtime or OpenVINO | Not enough alone | [CPU runtimes](../experiments/cpu_runtime/README.md) |
| 13 | Can the model run in 8 bits? | In blocks, yes: about twice as fast, MRR within 0.002. The usual conversion, **no**: photo MRR falls from 0.691 to 0.213 | Measured on Cloud Run, see 16 | [CPU runtimes](../experiments/cpu_runtime/README.md) |
| 14 | Can the service notice a change of the queries without labels? | Large changes, yes: 94% to 100% of windows of 200 searches, with 1% false alerts. If a quarter of the photos turn bad, only 11%. Simulated | In the service | [Monitoring](SYSTEM_DESIGN.md#monitoring-the-model) |
| 15 | Do several catalog photos per product help? | **No.** Photo MRR falls from 0.798 to 0.704: details and text cards match those of other products | Keep one photo | [Gallery photos](../experiments/gallery_photos/README.md) |
| 16 | Is the 8-bit model faster on Cloud Run? | Yes, once its idle threads stop spinning: text 292 to 149 ms, combined 582 to 479 ms with one client, same ranks | Serve the 8-bit release on CPU | [Batching](../experiments/batching/README.md) |
| 17 | Do batches in the encoder help? | Yes in three of four settings: 8 clients on the laptop GPU, 50 to 71 combined searches per second. Unclear for PyTorch on Cloud Run | Batches of up to 8 by default | [Batching](../experiments/batching/README.md) |
| 18 | Can training stop the model from matching the kind of shot? | Partly. With all catalog photos, photo MRR rises from 0.705 to 0.739, but photo and title falls from 0.955 to 0.936 | Not released: the rule allows a loss of 0.005 | [Shot shortcut](../experiments/shot_shortcut/README.md) |
| 19 | What happens with 100,000 products? | Search stays fast: 1.24 ms at p95 for the whole ranking step. Ranking gets worse: recall@1 for photo and title falls from 0.820 to 0.712, partly because of repeated listings | Keep HNSW | [Catalog scale](../experiments/catalog_scale/README.md) |
| 20 | Can the scores tell that a product is not in the catalog? | **No.** With 100,000 products, a limit that keeps 95% of accepted products right finds only 0.8% of the right products | Not added. Scores are not confidence | [No match](../experiments/no_match/README.md) |
| 21 | Can a second model decide "same product or not"? | **Not at 95% precision**: it accepts almost nothing. It separates better than the score (AUC 0.73 to 0.85), and most of its surest errors are the same item in another size or pack | Not added. Define "same product" first | [Verifier](../experiments/verifier/README.md) |
| 22 | Can "same product" be defined, and found by a rule on the catalog data? | **Defined, yes**: two readers agree with a kappa of 0.89. **The rule fails**: F1 0.70, against 0.89 for a limit on photo similarity | Rule not used | [Same product](../experiments/same_product/README.md) |
| 23 | Can a small network reorder the first 10 products? | **Yes.** On 5,000 unused products, recall@1 for photo and title rises from 0.567 to 0.607, for 0.28 ms on one CPU thread | In the service, [ADR 0006](adr/0006-reranker-in-the-release.md) | [Rerank](../experiments/rerank/README.md) |

## Rules used

- Products are split before anything else. Photos, titles and variants never cross a split.
- Weights and models are chosen on train or validation. A test split is opened once, after the choice is committed.
- Experiments 1 to 3 used the v1 test split. For experiment 9, a new one was frozen before any other encoder was tried.
- Changes are reported with 95% intervals over the same queries. They are not corrected for the number of comparisons.

## Not tested

SAM for removing real backgrounds, DINOv3, TIPSv2, EmbeddingGemma 2, training with all catalog photos, and reading text in
photos.
