# Several catalog photos for each product

**Question.** A query photo often shows another side, a label or a detail. Does the search improve when the index holds all
catalog photos of a product and not only the main one?

**Answer. No, it makes the search worse.** With all photos, photo MRR falls from 0.798 to 0.704, and photo and title from
0.955 to 0.914. No variant passes the rule, so the index keeps one photo per product.

| Variant | Vectors, validation | Photo | Title | Other language | Photo and title | Mean MRR |
| --- | --- | --- | --- | --- | --- | --- |
| **`one`, in service** | 3,001 | **0.798** | 0.842 | **0.622** | **0.955** | **0.804** |
| `max2` | 5,823 | 0.712 | 0.842 | 0.613 | 0.924 | 0.772 |
| `max3` | 8,446 | 0.708 | 0.846 | 0.615 | 0.917 | 0.771 |
| `max4` | 10,656 | 0.705 | 0.847 | 0.615 | 0.913 | 0.770 |
| `max_all` | 13,661 | 0.704 | **0.848** | 0.614 | 0.914 | 0.770 |
| `mean` | 3,001 | 0.752 | 0.832 | 0.613 | 0.919 | 0.779 |

With all photos, the 95% interval of the change is [-0.106, -0.082] for photos and [-0.048, -0.034] for photo and title.
Only titles gain, +0.006 [0.000, 0.012]. Intervals for the others are in [`results.json`](results.json).

## Why

The result was unexpected, so an error was the first suspect. Sixty-four stored vectors were made again from their
files and match with a cosine of 0.9999998. The original model, before fine-tuning, shows the same loss: 0.730 to 0.631.

The cause is visible in the photos. **The model matches the kind of shot before it matches the product.** Top: query
photos. Bottom: the photos of other products that beat the right answer.

![A chair detail matches another chair's detail, a tea text card matches another tea text card](same_kind_of_shot.png)

A main photo shows a whole product on white, so it only competes on what the product is. Details, text cards and
silhouettes also compete on how the photo was taken. In all 478 searches that were right before and are wrong now, the
winner is such an extra photo of another product. The median similarity of the best wrong photo rises from 0.878 to
0.920, while that of the right product rises only from 0.914 to 0.931.

**Can the extra photos count less?** Tried afterwards, so this is exploratory. The best setting gives them 10% of the score.
Chosen on half of the queries and measured on the other half, it changes photo MRR by -0.001 [-0.007, 0.004]: nothing.

## Cost of the index

| 10,000 products | Vectors | HNSW file | Search and rank, p50 / p95 |
| --- | --- | --- | --- |
| One photo | 10,000 | 33.4 MB | 0.22 / 0.33 ms |
| All photos | 45,674 | 152.7 MB | 0.56 / 0.79 ms |

One thread on an Apple M4 Pro. Speed would not have been a problem.

## Limits

- The query photos come from the same catalog, so they share its styles: details, text cards, silhouettes. Photos taken by
  customers may behave differently. That needs a set of customer photos, which this project does not have.
- Validation only. No test split was used.
- The model was trained to match a second photo with the main photo, never with other second photos. Training with
  all photos, so that two details of different products move apart, was not tried.

## Plan, written before the first result

**Data.** Protocol v3 (`benchmark/v3`): the products and queries of v1, and a gallery with every other photo of the same
listing. The query photo, almost identical copies of it and photos shared by two products are left out. Only the
validation split is used. The model is the released fine-tuned one.

**Variants.**

| Name | Score of a product |
| --- | --- |
| `one` | Its main photo, as in the service today |
| `max2`, `max3`, `max4`, `max_all` | The best of its first 2, 3, 4 or all photos |
| `mean` | One vector: the mean of all its photos. The index keeps its size |

**Fair comparison.** The weights for photo and shared words are chosen again for each variant with the same method as
before: the best MRR for photo and title together.

**Rule.** Adopt a variant only if all of these hold against `one`:

1. The 95% interval of the MRR change is above zero for photos and for photo and title.
2. No query type loses more than 0.01 MRR, the same limit as in the release gate.
3. With 10,000 products in the HNSW index, vector search and ranking together stay below 5 ms at p95, about 20% of a
   local request.

Among the variants that pass, take the best mean MRR over the four query types. If a variant with a smaller index is
within 0.005 of it, take the smaller one.

## Reproduce

```bash
uv run python -m catalog_search.data.gallery      # 35,892 photos, about 260 MB
uv run python -m catalog_search.evaluation.embed --adapter models/random/epoch-3 --other-photos \
  --output results/training/embedding_other_photos.json
uv run python experiments/gallery_photos/compare.py experiments/gallery_photos/results.json
uv run python experiments/gallery_photos/diagnose.py experiments/gallery_photos/diagnosis.json FOLDER
uv run python experiments/gallery_photos/figure.py docs/finding.png
uv run python experiments/gallery_photos/lower_weight.py experiments/gallery_photos/lower_weight.json FOLDER
uv run python experiments/gallery_photos/index_cost.py experiments/gallery_photos/index_cost.json
```
