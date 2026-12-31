# Can the search say "not in the catalog"?

**Question.** The service always returns a product, also when the right one is missing. Can its scores tell the two cases
apart well enough to answer "not in the catalog"?

**Answer. No.** With 100,000 products, a limit on the score that keeps accepted products 95% right accepts almost nothing: it
finds 0.8% of the right products. The rule asks for 50%. Nothing changes in the service, and its scores must not be shown as
confidence.

## Results

Photo and title, limits chosen on one half of the validation products and measured on the other. Half of the searches have
no right product. 95% intervals in brackets.

| Catalog | Signal | Precision | Recall | Without a limit |
| --- | --- | --- | --- | --- |
| 10,000 | `score` | 1.00 [1.00, 1.00] | 0.010 [0.005, 0.015] | 0.819 |
| 10,000 | `gap` | 0.76 [0.55, 0.94] | 0.009 [0.004, 0.014] | |
| 10,000 | `both` | 0.83 [0.64, 1.00] | 0.010 [0.005, 0.015] | |
| 100,000 | `score` | 0.92 [0.78, 1.00] | 0.008 [0.004, 0.013] | 0.705 |
| 100,000 | `gap` | 0.68 [0.47, 0.89] | 0.009 [0.005, 0.014] | |
| 100,000 | `both` | 0.56 [0.22, 0.89] | 0.003 [0.001, 0.007] | |

*Without a limit* is the share of searches whose right product comes first when it is in the catalog. No signal passes either
part of the rule at 100,000, and `both` is not better than `score`. Photos alone and titles alone are no better: recall is at
most 0.017 in every case. So few products are accepted that the precision values are uncertain.

## Why

The scores overlap. The best wrong product scores almost as high as the right one. All validation products, `score` only:

| Photo and title | 10,000 | 100,000 |
| --- | --- | --- |
| Median score, right product first | 0.622 | 0.624 |
| Median score, right product hidden | 0.591 | 0.603 |
| Chance that a right first product scores above a wrong one (AUC) | 0.76 | 0.70 |
| Precision when half of the right products are accepted | 0.62 | 0.47 |

- **A larger catalog makes it harder.** It more often holds something similar, so the score of the best wrong product rises.
- **Repeated listings are only part of it.** Of 40 wrongly accepted products, 9 are the same item or the same in another size,
  pack or condition, 3 are unclear, and 28 are other products, often of the same brand and type. That is 22% [12%, 38%]. One
  reader labeled them, Claude, and nobody checked the labels ([`accepted.json`](accepted.json)).
- A likely reason: the model was trained to order products within one search, and never to give scores that mean the same in
  two searches. This was not tested.

## What to try next

A model that looks at the query and one candidate together and answers "same product or not", trained on pairs with similar
products as wrong answers. It needs its own plan, and labels that treat repeated listings as the same product.

## Limits

- Validation products only, whose weights were tuned on them. No test split was used.
- Hiding the right product is a simulation. Real searches for missing products may be further from the catalog, and easier.

## Changes to the plan

- The plan asks for a sample of 40 wrongly accepted products. The chosen limits accept fewer than 10 of them, so the sample
  comes from the limit that accepts half of the right products.
- [`separation.py`](separation.py) was written after the first result, to check it with simpler, separate code. It agrees.

## Plan, written before the first result

**Question.** The service always returns a product, also when the right one is missing. Can its scores tell the two cases
apart well enough to answer "not in the catalog"?

**Searches.** The 3,001 validation products of v1, the released model and weights, the catalogs of the
[scale experiment](../catalog_scale/README.md) with 10,000 and 100,000 products. No test split is used. Each search runs
twice: with the full catalog, and with its right product hidden. So half of the searches have no right answer.

**Two halves.** The products are divided at random. Everything is chosen on the first half and measured on the second.

**Signals.** One limit for each query type, because scores of photos and text cannot be compared.

| Name | Accept the first product if |
| --- | --- |
| `score` | Its score is high enough |
| `gap` | It is far enough ahead of the second |
| `both` | A logistic regression on score and gap is high enough |

Repeated listings may hurt `gap`: two records of one item have almost the same score.

**Choice of the limit.** On the first half, the limit that accepts the most right products while at least 95% of the accepted
ones are right.

**Measures.** *Precision*: the share of accepted products that are right. *Recall*: the share of searches with a right
product in the catalog that return it and accept it. *Rejected*: the share of searches without a right product that are
answered "not in the catalog". Also the precision if only 10% of the searches have no right product.

**Rule.** For photo and title with 100,000 products, a signal is good enough for the service if on the second half

1. precision is at least 0.90 at the lower end of its 95% interval, and
2. recall is at least 0.50.

`both` replaces `score` only if its recall is higher with a 95% interval above zero. The limit chosen with 10,000 products is
also tried with 100,000, to see whether it must be set again when the catalog grows. A change of the service is a separate
task.

**Known problem of the labels.** With the right product hidden, a repeated listing of the same item counts as a wrong
answer. A random sample of 40 wrongly accepted products will be labeled by eye.

## Reproduce

Needs the products and vectors of the [scale experiment](../catalog_scale/README.md#reproduce).

```bash
uv run python experiments/no_match/measure.py
uv run python experiments/no_match/separation.py FOLDER
```
