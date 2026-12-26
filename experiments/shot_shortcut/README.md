# Can training stop the model from matching the kind of shot?

**Answer. Partly, but at too high a price, so nothing was released.** Using the other query photos of a batch as wrong answers
raises photo MRR with all catalog photos from 0.705 to 0.730, and to 0.739 when the batch groups photos by kind of shot. More
photos alone change nothing. But every other query type loses more than the 0.005 MRR that the rule allows. The rule was
committed before the runs, and it keeps the reference.

v1 validation, 3,001 products, mean of three seeds, MRR@100:

| Run | Photo, all photos | Photo, one photo | Title | Other language | Photo and title | Allowed |
| --- | --- | --- | --- | --- | --- | --- |
| `random` | 0.7050 | 0.7986 | 0.8432 | 0.6233 | 0.9550 | reference |
| `more_photos` | 0.7049 | 0.7973 | 0.8435 | 0.6240 | 0.9559 | yes |
| `shot_negatives` | 0.7304 | 0.7913 | 0.8312 | 0.6150 | 0.9392 | **no** |
| `same_shot` | **0.7386** | 0.7919 | 0.8307 | 0.6113 | 0.9364 | **no** |

- **The hypothesis is supported on validation.** `shot_negatives` against `more_photos`: +0.025 [0.021, 0.031], with a gain in all three
  seeds. The loss matters, not the extra photos.
- **The sampler adds a little:** `same_shot` against `shot_negatives`, +0.008 [0.006, 0.010], also in all three seeds.
- **The shortcut is smaller, not gone.** The gap between one photo and all photos falls from 0.094 to 0.053. A small part of
  that is the one-photo score getting worse.
- **One photo is still better.** The best score with all photos, 0.739, stays below `random` with one photo, 0.799.
- **The cost is highest where the service is best:** photo and title loses 0.016 to 0.019.

Why the other queries lose was not tested. The v4 test split was not opened: the rule chose the reference, so there was no
new model to test. Intervals are 95% bootstrap intervals over queries and are not corrected for the number of comparisons.
All values are in [`choice.json`](../../results/shot_shortcut/choice.json).

```bash
experiments/shot_shortcut/run.sh   # 12 runs, scores and choice; about 3.5 hours
```

## Kinds of shot, without labels

Step S3 of the [plan](../../docs/SHORTCUT_PLAN.md). No held-out photo was used.

**Question.** Can the training photos be grouped by how they were taken, and not by what they show?

**Method.** Embed all 46,048 photos of the 8,246 training products with the original model. Subtract the mean vector of
each product, then run k-means with 32 groups. The control is the same k-means on the plain vectors.

| | Product mean subtracted | Plain vectors |
| --- | --- | --- |
| Shared information with the product type (0 to 1) | 0.253 | 0.500 |
| Photo pairs of one product that land in one group | 9.1% | 61.8% |

Plain vectors group products. After the subtraction, photos of one product spread over many groups.

**Contact sheets**, 24 random secondary photos per group, read once by Claude:

- Clear kinds of shot across many product types: ingredient lists (2), close-ups of parts (7, 30), textures (8), size
  drawings (12), size silhouettes (13), rooms (22), nutrition tables (28).
- Kinds of shot that exist mostly for shoes: from above (0), pair on gray (5), pair on white (9), toe close-up (10), two
  views (16), from the side (27). In these groups 75% to 96% of photos are shoes.
- Mixed groups without one clear kind: 6, 14, 15, 18, 20, 21, 23.

**Limits.** The product type still leaks through, mostly for shoes. A batch from a shoe group therefore also holds
similar products, so `same_shot` partly repeats the earlier `same_type` run, which did not help. One seed and one number
of groups were tried.

**Decision of the owner, 2026-12-25:** keep `same_shot`. `shot_negatives` tests the loss without these groups.

```bash
uv run --group train python experiments/shot_shortcut/groups.py   # writes groups.json and the contact sheets
```
