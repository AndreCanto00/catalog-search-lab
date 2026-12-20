# ADR 0004: Encoder after comparison and fine-tuning

Status: accepted, 2026-12-20. In service locally through
[ADR 0005](0005-model-and-index-release.md). Extends [ADR 0002](0002-encoder-index-and-fusion.md), which chose
SigLIP 2 without comparing other models.

## Decision

Keep SigLIP 2 base as the architecture and use the version tuned with LoRA as the next model to release. Do not
add a second encoder.

## Evidence

| Option | Photo, MRR change | Photo and title, MRR change | Model time per photo | Result |
| --- | --- | --- | --- | --- |
| Replace with Perception Encoder Core B/16 | +0.007 [-0.003, 0.018] | -0.002 [-0.009, 0.006] | 1.1x | Rejected: other languages fall from 0.416 to 0.181 recall@1 |
| Replace with DINOv2 base, photos only | -0.234 [-0.249, -0.219] | - | 1.2x | Rejected |
| SigLIP 2 and Perception Encoder together | +0.028 [0.020, 0.036] | +0.005 [0.003, 0.008] | about 2x | Rejected: less gain than tuning, at twice the time |
| Rerank the top 20 by patch similarity | +0.012 [0.007, 0.017] | +0.005 [0.002, 0.008] | not measured | Open: 750 MB more memory per 10,000 products |
| **Tune SigLIP 2 with LoRA** | **+0.063 [0.057, 0.070]** | **+0.028 [0.023, 0.033]** | 1.0x | **Accepted** |

The last row is from the untouched v2 test split. The others are from v1 validation, so compare their size only
roughly. On validation, tuning changed MRR by +0.068 for photos and, with its new weights, by +0.027 for photo and title.

## Consequences

The first two were implemented the same day in [ADR 0005](0005-model-and-index-release.md). They describe the state before it.

- The model version must move out of the code and into the release, together with the index and the weights. Today an
  index for another model is refused, so a switch needs a new image and a new index in two steps.
- The release gate must compare quality with the active version. Today it uses queries that the candidate already
  answers, so it finds a damaged index but not a worse model.
- Every later model choice needs a third test split, because v2 has now been opened.

## When to reconsider

If queries become customer photos, or if reranking shows a gain on top of the tuned model at an acceptable latency.
