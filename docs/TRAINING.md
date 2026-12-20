# Fine-tuning the encoder

## Plan, written before the first full run

**Question.** Can SigLIP 2 learn this kind of catalog, and rank better, without getting slower?

**Method.** LoRA on the query and value matrices of the last 6 of 12 layers, in both the photo and the text
encoder. This trains 589,824 parameters, 0.16% of the model. The learned change is added to the original weights,
so the tuned model has the same size and speed.

**Data.** 8,246 products: the train splits of protocols v1 and v2. The code stops if a validation or test
product, photo or title appears among them.

**Runs.** Three, with equal settings apart from the column "Difference": 3 epochs, batches of 64 products, learning
rate 1e-4, rank 16, seed 0.

| Run | Difference | Reason |
| --- | --- | --- |
| `random` | Random batches | Reference |
| `same_type` | Products of one type come in runs of 8 | 591 of 795 errors on the v1 test split confuse two products of one type |
| `same_type_teacher` | The same, and the photo ranking also follows SigLIP 2 plus Perception Encoder | That pair ranks photos best, but needs two encoders |

**Choice.** The run and epoch with the highest mean MRR@100 over four query sets on v1 validation: photo, title,
title in another language, photo and title. Fusion weights stay as served while choosing.

**Rule for success, on the v2 test split, opened once.** Compared with the served model:

1. MRR for photo and title rises on the `lookalike` slice, with a 95% interval above zero.
2. No query set loses more than 0.005 MRR.

**Limits known in advance.** The laptop has 24 GB of memory. All 12 layers with 64 products needed more and ran
from swap, so only 6 layers learn. Half precision is used in the layers; on one batch its gradients had a cosine
of at least 0.998 with full precision.
