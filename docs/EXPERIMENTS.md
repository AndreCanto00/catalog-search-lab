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

## Rules used

- Products are split before anything else. Photos, titles and variants never cross a split.
- Weights and models are chosen on train or validation. A test split is opened once, after the choice is committed.
- Experiments 1 to 3 used the v1 test split. For experiment 9, a new one was frozen before any other encoder was tried.
- Changes are reported with 95% intervals over the same queries. They are not corrected for the number of comparisons.

## Not tested

SAM for removing real backgrounds, DINOv3, TIPSv2, EmbeddingGemma 2, several catalog photos per product, reading text
in photos, and quantized inference on CPU.
