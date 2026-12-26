# Plan: stop the model from matching the kind of shot

**Status: done on validation. The rule chose `random`, so v4 stays closed. [Results](../experiments/shot_shortcut/README.md).** Later changes go in the
section [Changes](#changes), with a date and a reason.

## Question

With all catalog photos in the index, photo MRR falls from 0.798 to 0.704
([gallery photos](../experiments/gallery_photos/README.md)). In all 478 searches that turned wrong, the winner was an
extra photo of another product. The model seems to match the kind of shot (detail, text card, silhouette) before the
product.

Can training remove this shortcut, so that extra catalog photos stop hurting and start to help?

## Hypothesis

The training loss never punishes the shortcut. It compares each query photo only with main photos, which are nearly all
whole products on white. Two details of different products are never pushed apart.

If this is right, using the other query photos of the batch as wrong answers should help. They are already embedded,
so this costs almost no time. It should help more when those photos show the same kind of shot: then the right answer
looks different from the query and the wrong answers look alike.

## Runs

Each run adds one change to the previous one.

| Run | Change | What it isolates |
| --- | --- | --- |
| `random` | None: the released recipe, trained again | Reference |
| `more_photos` | The query photo is drawn from all secondary photos of the product | More data alone |
| `shot_negatives` | Also, the other query photos of the batch are wrong answers | The loss |
| `same_shot` | Also, a batch groups query photos of the same kind of shot | The sampler |

- The comparison that tests the hypothesis is `shot_negatives` against `more_photos`, not against `random`.
- Three seeds per run: 0, 1, 2. Always epoch 3, so no epoch is chosen by its score.
- All other settings stay as in [TRAINING.md](TRAINING.md): LoRA rank 16 on 6 layers, batches of 64, learning rate 1e-4.
- The right answer stays the main photo. The losses for titles and for photo and title do not change.

**Kinds of shot without labels.** Embed the training photos with the original model, subtract the mean vector of each
product, and run k-means with 32 groups on the training photos only. The subtraction should remove what the product is
and leave how it was photographed. Check this by eye on contact sheets before training. If the groups follow product
types instead, drop `same_shot` and record that here.

## Data

**Training.** The same 8,246 products. Their listings name 29,737 more photos (median 4 per product); 7,800 products have
at least one. About 22,400 are not on disk yet, roughly 160 MB at the average size of the v3 photos.

**Choice.** v1 validation with the v3 gallery: 3,001 products, 13,661 photos.

**Test: a new split, v4.** Both earlier test splits have been opened, and v1 and v2 used all but 2 of the listings that
pass their rules. A new split therefore needs different rules:

| | v1 and v2 | v4 |
| --- | --- | --- |
| Title | English required | Any language |
| Description | English required | Not used, so there is no word score |
| Variants joined by | Product ID, photo, English title | Product ID, photo, title in any language |

Counted from the local metadata, 9,655 product groups pass these rules and share nothing with v1 or v2. That is before
the image checks. The first 5,000 in the seeded order become the v4 test. The rest stay unopened for a later question.

v4 is a harder and different population: only about 1,900 of the 9,655 have an English title. Its scores must not be compared
with those of v1 or v2. Only differences between models on v4 count.

**Leak check.** No product, photo or title of a held-out split may appear in training. This now covers the extra
photos on both sides, by SHA-256.

## Measures

- **Primary:** photo MRR@100 with all photos of each product in the gallery, scored by the best photo (`max_all`).
- **Shortcut gap:** photo MRR with one photo minus photo MRR with all photos. Today 0.094. Report it only next to both
  scores, because it also shrinks when the one-photo score gets worse.
- **Guard:** MRR of the four query types with one photo per product, with the served weights.

Average the reciprocal ranks of the three seeds for each query, then compute 95% paired bootstrap intervals over
queries. These intervals do not cover the variation between seeds, so every seed is also reported.

## Rules

**Choice, on validation.** Take the run with the best primary score, averaged over seeds, among those that lose no more than 0.005
MRR against `random` on every query type of the guard. Commit the choice, then open v4 once.

**Results on v4, each against the three `random` seeds:**

| Claim | Condition |
| --- | --- |
| The shortcut is reduced | Primary score rises, interval above zero, and all three seeds rise against `random` with the same seed |
| Several photos are worth indexing | The new model with all photos beats `random` with one photo, interval above zero |
| Nothing else broke | No query type of v4 loses more than 0.005 MRR with one photo |

- All three hold: release the model with the multi-photo index, after the release gate and a latency test.
- Only the first and third hold: the cause is confirmed, but the index keeps one photo.
- The first fails: publish the negative result. The next suspect would be the frozen lower layers.

If `more_photos` does as well as `shot_negatives`, the explanation is more data, and the hypothesis is not supported.

## Tasks

- [x] **S1** Freeze v4 in `benchmark/v4`. It needs its own record type, because `Product` requires an English title and
  a description. **Accept:** the leak check passes, and a second build gives the same hashes.
- [x] **S2** Freeze the extra training photos. **Accept:** a test injects a held-out photo and training refuses it.
- [x] **S3** Make the shot groups and contact sheets. **Accept:** the owner has looked at them and recorded a decision.
- [x] **S4** `photo_loss(photo, gallery, scale)`: cross-entropy over the main photos and the other query photos,
  leaving out the query itself. **Accept:**
  - it equals a slow version written with loops on a small batch;
  - a query never counts as its own wrong answer;
  - the loss rises when two query photos of different products move closer.
- [x] **S5** `shot_batches(shots, size, rng)`: yields pairs of product and query photo.
  **Accept:**
  - each product appears at most once per epoch;
  - the same seed gives the same batches;
  - batches hold clearly more pairs of the same shot group than random ones.
- [x] **S6** Add the runs, seeds and all-photo scoring to the training code. **Accept:** the released adapter gives
  0.798 and 0.704 again on validation.
- [x] **S7** Train the 12 runs, then choose. **Accept:** every run has a result file, and the choice is committed.
- [ ] **S8** (not needed: no new model was chosen) Open v4 once and write the report. **Accept:** each rule above is answered yes or no.

**Compute.** The released recipe trained for 246 seconds per epoch, so 12 runs of 3 epochs are about 2.5 hours on the M4
Pro, plus validation. No cloud is needed.

## Limits known in advance

- Query and gallery photos come from the same listing. Customer photos remain untested and are the next step.
- Some wrong answers in a batch may be nearly the same item sold twice. Grouping by shot could make this worse.
- SigLIP 2 may have seen these photos during its own training. That affects all runs.
- This tests one catalog and one base model. It does not show that other models share the shortcut.

## Changes

2026-12-25, before any training run. No rule changed.

- v4 is frozen in `benchmark/v4`: 5,000 test products with 21,050 gallery photos. The final count of unused product groups
  is 9,657, not 9,655.
- After the checks, 29,556 extra training photos remain of 29,737. Four were dropped because a held-out product uses them.
- The leak check does not cover secondary photos of v2 test products that no evaluation uses.
- The shot groups are described in [`experiments/shot_shortcut`](../experiments/shot_shortcut/README.md). The owner keeps
  `same_shot`.
- `shot_batches` takes only the shot groups, listed by product. The photo list was redundant.
- `photo_loss` changes one direction only: from query photo to catalog. The direction from catalog to query photo stays
  as in the released recipe, so that `shot_negatives` differs from `more_photos` by one thing.
- The guard uses the released weights: 0.4 for the photo and 0.05 for words.
- S6 passes: scored with the new code, the released adapter gives 0.7979 with one photo and 0.7039 with all.
- S4 and S5 were planned as the owner's own code. The owner asked Claude to write them instead.
- `shot_batches` keeps 8 photos of one kind of shot together, the same length as the earlier `same_type` run. It was fixed
  before any result.

2026-12-26, during and after the runs. No rule changed.

- A cleaned `uv` cache stopped the script between runs 8 and 9. The eight finished adapters matched their checksums, and the
  last four runs started again with the same code and settings.
