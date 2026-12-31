# A second model that decides "same product or not"

**Question.** The scores of the search [cannot tell](../no_match/README.md) that a product is missing from the catalog. Can a
small model that looks at the query and one candidate together do it?

**Answer. Not at the required precision.** With 95% precision as the target it accepts 0.1% of the right products, and the rule
asks for 50%. It is better than the score of the search at telling the two cases apart, but its surest errors are mostly the
same product in another size or pack. It also ranks the first 10 better. Nothing changes in the service.

## Results

Photo and title, 100,000 products, 1,501 searches of the second half. Repeated listings count as one item.

| | `score` | `pooled` | `patches` |
| --- | --- | --- | --- |
| Recall at the limit for 95% precision | 0.011 | 0.001 | 0.001 |
| Precision when 25% of right products are accepted | 0.65 | 0.86 | **0.89** |
| Precision when 50% of right products are accepted | 0.53 | 0.70 | **0.72** |
| Chance that a right answer scores above a wrong one (AUC) | 0.73 | 0.84 | **0.85** |
| Right product first, without a limit | 0.744 | 0.777 | **0.783** |

- **The rule fails** on recall. On the first half both models reached the same recall, 0.002, so the rule could not tell them apart
  and the code took the first, `pooled`. It accepts 2 of 1,501 searches, so its precision means nothing.
- With the *strict* labels the picture is the same: the AUC is 0.70, 0.81 and 0.82.
- The three seeds of each model agree: AUC 0.82 for `pooled`, and 0.83 to 0.84 for `patches`.
- **Comparing regions adds little.** `patches` is slightly ahead, but it needs 100 KB per photo, about 10 GB for this catalog.

## What stops the limit

A limit for 95% precision depends on the few wrong answers with the highest probability. These are the 40 surest ones of
`patches`, with the right product hidden:

| | All 40 | The 10 surest |
| --- | --- | --- |
| The same item, or the same in another size, pack or condition | 19 | 8 |
| Possibly the same item | 4 | 2 |
| Another product | 17 | 0 |

One reader labeled them, Claude, and nobody checked the labels ([`sure.json`](sure.json)).

So two problems are mixed:

- **The labels.** The photo rule for repeated listings misses many. "8 fl oz" and "16 fl oz" of one bottle count as different here.
- **The task.** Is another size the same product? A catalog must decide that before a model can learn it, and the size is often
  only in the text.

Better labels alone would probably not be enough: 17 of the 40 are other products, such as a
triangular wall vase in place of a round one.

## Better ranking

The verifier puts the right product first in 77.7% (`pooled`) and 78.3% (`patches`) of the searches, against 74.4%: +0.033 [0.014, 0.051] and +0.039 [0.021, 0.059].
Checking 10 candidates takes 1.3 ms with one `pooled` network and 3.8 ms with one `patches` network, on the GPU of an M4 Pro.
The results use the mean of three networks. This was not the question, so it is a reason for a separate test, not for a release.

## What to try next

Define first what counts as the same product: an item with its sizes and packs as one group, and the exact version as a second
decision. Label a set of pairs by hand with that definition, with two readers. Then train and measure again.

## Limits

- Validation products only, whose fusion weights were tuned on them. v4 stays closed.
- 3,257 products to train on is little. Both models start to overfit after 4 to 7 epochs.
- The 0.985 limit for repeated listings comes from labels on the same validation products.

## Changes to the plan

- The plan asks to check the wrongly accepted products by eye. The limit accepted none, so the 40 surest wrong answers of the
  better model were checked instead. [`errors.py`](errors.py) was written after the first result.

## Plan, written before the first result

**Question.** The scores of the search [cannot tell](../no_match/README.md) that a product is missing from the catalog. Can a
small model that looks at the query and one candidate together do it?

**Task.** Searches with photo and title among 100,000 products. The search returns its first 10 products. The verifier gives
each one a probability of being the right product. The best one wins, and is accepted if it passes a limit. Otherwise the
answer is "not in the catalog".

**Repeated listings.** Two listings count as one item if their main photos are almost identical: a cosine of at least 0.985.
This limit was read from the 100 pairs labeled by eye in the two earlier experiments. There it finds 17 of the 26 pairs with
the same item and joins 1 of the 60 pairs with different ones. So it removes a part of the wrong labels, not all. All results are
also given without this rule, as *strict*.

**Training data.** The 3,957 products of the v2 test split that are in the catalog. The encoder never trained on them. It was
trained on the v1 and v2 train products, so its scores there are too good to learn from. This split was opened to judge
the encoder, and after this it can no longer test anything. For each product: itself as the right answer, and the first 10 other
products of the search as wrong ones, without its repeated listings. 700 products are kept apart to choose the epoch.

**Models.**

| Name | Sees |
| --- | --- |
| `score` | The score of the search, as before: the reference |
| `pooled` | One vector for each photo and text, compared in a small network |
| `patches` | Also 196 vectors for each photo, one per region, so that it can compare details |

Both read the query photo and title, and the main photo and description of the candidate. The encoder does not change.
Three seeds each. Their probabilities are averaged for the result, and each seed is also reported.

**Evaluation.** The v1 validation products, in the same two halves as before. Each search runs with its product in the catalog,
and with that product and its repeated listings hidden. On the first half: the limit, with a target precision of 95%, and the
choice of the model with the higher recall. On the second half: the result.

**Rule**, the same as before. On the second half

1. precision is at least 0.90 at the lower end of its 95% interval, and
2. recall is at least 0.50.

If a model passes, the next step is a single test on v4, which stays closed here. All products that the chosen model accepts
wrongly on the second half are checked by eye, up to 60.

**Also measured.** Whether the verifier ranks the first 10 better than the search does, the time to check 10 candidates, and the
storage for the region vectors.

## Reproduce

Needs the products and vectors of the [scale experiment](../catalog_scale/README.md#reproduce), and 3.4 GB of disk.

```bash
uv run python experiments/verifier/data.py       # 7 minutes on an M4 Pro
uv run python experiments/verifier/train.py      # 17 minutes
uv run python experiments/verifier/evaluate.py
uv run python experiments/verifier/errors.py FOLDER
```
