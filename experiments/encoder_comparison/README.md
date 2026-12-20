# Encoder comparison

Run on 2026-12-20 on an Apple M4 Pro. Question: should another encoder replace SigLIP 2, or help it?
Protocol v1 only: weights were chosen on train (2,009 products) and results are on validation (3,001).
The v2 test split was frozen first and has not been embedded.

| Model | Checkpoint | License |
| --- | --- | --- |
| SigLIP 2 base, in the service | `google/siglip2-base-patch16-224` | Apache 2.0 |
| Perception Encoder Core B/16 | `timm/PE-Core-B-16`, a conversion of Meta's weights | Apache 2.0 |
| DINOv2 base, photos only | `facebook/dinov2-base` | Apache 2.0 |

## One model alone

Recall@1, then the MRR change against SigLIP 2 with its 95% paired bootstrap interval.

| Query | SigLIP 2 | PE Core | DINOv2 |
| --- | --- | --- | --- |
| Photo | 0.658 | 0.668, +0.007 [-0.003, 0.018] | 0.424, -0.234 [-0.249, -0.219] |
| Title | 0.734 | 0.720, -0.009 [-0.017, 0.000] | - |
| Title in another language | 0.416 | 0.181, -0.306 [-0.328, -0.286] | - |
| Photo and title | 0.881 | 0.879, -0.002 [-0.009, 0.006] | - |
| CPU time, photo / title | 28 / 14 ms | 30 / 30 ms | 33 ms |

## Added to SigLIP 2

| Addition | Photo, MRR change | Photo and title, MRR change |
| --- | --- | --- |
| PE Core photo vector | +0.028 [0.020, 0.036] | +0.005 [0.003, 0.008] |
| DINOv2 photo vector | +0.005 [0.001, 0.010] | train chose weight 0 |
| Rerank top 20, SigLIP 2 patches, layer 11 | +0.012 [0.007, 0.017] | +0.004 [0.001, 0.007] |
| Rerank top 20, DINOv2 patches | +0.003 [-0.001, 0.007] | +0.002 [0.000, 0.004] |
| Rerank top 20, PE Core patches | +0.001 [-0.002, 0.004] | +0.004 [0.002, 0.006] |

## Reading

- SigLIP 2 stays. PE Core equals it in English and loses most of the other languages.
- DINOv2 is not useful here as it is. Its input handling is not the cause: resize, padding and its own crop
  give 0.448, 0.451 and 0.428 recall@1 on train (`dino_input_check.json`).
- PE Core finds different photo matches. Together they reach 0.688 recall@1 on photos, but every photo would
  need a second encoder, about twice the model time. One trained model could try to learn from both.

## Limits

Intervals are not corrected for the number of comparisons. Only one size of each model was tested, without
training. DINOv3 was not tested. Times are medians of 30 single requests on 4 threads of an ARM laptop and do
not predict Cloud Run.

```bash
uv run python experiments/encoder_comparison/embed.py embed siglip2   # then dinov2
uv run --with open_clip_torch==4.3.0 python experiments/encoder_comparison/embed.py embed pe_core
uv run python experiments/encoder_comparison/compare.py
```

The vectors take 2.7 GB in `artifacts/experiments/`, which Git ignores.

`tuned_speed.py` compares the CPU time of the original and the fine-tuned model, and `teacher.py` makes the teacher
vectors for one training run. Both belong to [the training report](../../docs/TRAINING.md).
