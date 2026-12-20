# Fine-tuning the encoder

**Result.** Fine-tuning raised recall@1 for photo and title from 0.835 to 0.876 on 5,000 products that no earlier
experiment had used. It also improved the three other query types, with no change in model size or speed. Training
took 12 minutes on a laptop. The service does not use the tuned model yet: see [what is left](#what-is-left).

The plan below was committed before the runs (`3730482`), the choice of model before the test (`abed05f`).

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

## Results on validation

Mean MRR@100 of the four query sets after each epoch. The original model scores 0.7533.

| Run | Epoch 1 | Epoch 2 | Epoch 3 |
| --- | --- | --- | --- |
| `random` | 0.7960 | 0.8051 | **0.8054** |
| `same_type` | 0.7966 | 0.8028 | 0.8031 |
| `same_type_teacher` | 0.7948 | 0.8016 | 0.8024 |

The simplest run won. **Neither extra idea helped:**

- Batches of similar products raised the photo score slightly, 0.7996 against 0.7979, and lowered photo and title,
  0.9367 against 0.9420. A possible reason: different listings of one type can be nearly the same item, so
  some "wrong" examples are too close to the right one. This was not checked.
- Following the pair of encoders gave the lowest photo score of the three, 0.7793. The tuned model was already
  better on photos than its teacher (0.7576 with both encoders).

The differences between runs are small, and each run used one seed. They support keeping the simple recipe, not a
general claim about these methods.

With `random` at epoch 3, validation chose new fusion weights: photo 0.4 and words 0.05, instead of 0.3 and 0.1.

## Results on the v2 test split

5,000 products, opened once, after the choice was committed. Intervals are 95% bootstrap intervals; those on the
change compare the same queries.

| Query | Recall@1, original | Recall@1, tuned | MRR@100, original | MRR@100, tuned | MRR change |
| --- | --- | --- | --- | --- | --- |
| Photo and title | 0.835 | **0.876** | 0.898 | 0.925 | +0.028 [0.023, 0.033] |
| Title | 0.663 | **0.699** | 0.759 | 0.790 | +0.032 [0.026, 0.037] |
| Photo | 0.618 | **0.683** | 0.692 | 0.756 | +0.063 [0.057, 0.070] |
| Title in another language | 0.340 | **0.406** | 0.462 | 0.535 | +0.073 [0.063, 0.084] |

Each system uses its own fusion weights. Both conditions of the rule hold: `lookalike` products gain 0.039
[0.031, 0.047], and no query set loses.

| Slice, photo and title | Queries | Original MRR | Tuned MRR | Change |
| --- | --- | --- | --- | --- |
| lookalike | 2,554 | 0.864 | 0.903 | +0.039 [0.031, 0.047] |
| color_or_shape_variant | 136 | 0.879 | 0.901 | +0.021 [-0.007, 0.049] |
| near_identical_photo | 66 | 0.942 | 0.950 | +0.008 [-0.015, 0.038] |
| sparse_title | 52 | 0.893 | 0.905 | +0.012 [-0.019, 0.048] |
| title_in_description | 54 | 0.968 | 0.944 | **-0.023 [-0.056, 0.000]** |

The last slice got worse. Its titles are repeated word for word in the description, and the new weights count shared
words half as much. With 54 queries the size of the loss is uncertain.

## Speed and size

| | Original | Tuned, after merging |
| --- | --- | --- |
| Parameters | 375,187,970 | 375,187,970 |
| Photo, 4 CPU threads, p50 | 27.4 ms | 27.5 ms |
| Title, 4 CPU threads, p50 | 13.9 ms | 13.9 ms |

Merging did not change the output: the lowest cosine between both forms was 1.000000 on 35 photos.

## Limits

- Training and test products come from the same marketplace and the same kind of photos. The gain for photos taken by
  customers is unknown.
- Training pairs use the same fields as the benchmark queries, so the model learned exactly this task. Other uses
  of the encoder were not checked.
- One seed, one learning rate and one rank. No search for better values was made.
- SigLIP 2 may have seen ABO photos in its own training. That affects both columns.
- Exact search was used here. The service adds approximate search, which matched exact search within 0.001 in the
  [benchmark](BENCHMARK.md).

## What is left

The service accepts only indexes made with the model that is fixed in its code. Putting the tuned model in service
needs a release that carries model, index and weights as one unit, and a gate that compares its quality with the
active version. [ADR 0004](adr/0004-fine-tuned-encoder.md) has the decision.

## Reproduce

```bash
make setup data
uv run python -m catalog_search.data.holdout                                # protocol v2, 164 MB of photos
uv run --group train python -m catalog_search.training.train random         # about 17 minutes on an M4 Pro
uv run --group train python -m catalog_search.training.final select
uv run --group train python -m catalog_search.training.final test --results /tmp/check --adapters models
```

The last command needs a copy of `results/training/selection.json` in the folder given by `--results`. It refuses to
overwrite the committed `test.json`. The adapter used for the test is in [`models/`](../models/README.md), because
training again on a GPU may not give identical weights.

`same_type_teacher` also needs
`uv run --with open_clip_torch==4.3.0 --group train python experiments/encoder_comparison/teacher.py`.
