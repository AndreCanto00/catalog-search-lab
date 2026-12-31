# What counts as the same product?

**Question.** The [verifier](../verifier/README.md) failed partly because its labels call two sizes of one bottle different
products. Can a written definition be applied in the same way by two readers, and then by a rule on the catalog data?

**Answer. By two readers, yes. By the rule, no.** The readers agree with a kappa of 0.89, and 0.70 was needed. The rule on
the catalog data finds pairs of one item worse than a simple limit on photo similarity, so it is not used.

## Results

**Two readers, 100 validation pairs.** 89 pairs are clear for both. On 86 of them the answer to "one item or not" is the same:
kappa 0.89 [0.75, 1.00]. The owner called 11 pairs unclear, Claude 1.

**Rule on the catalog data.** It compares colors, words of the title, model codes of shoes, and the main photos. Its code and its
two limits were written with the 100 training pairs. It was then measured once, on the 86 validation pairs with the same answer:

| | Photo limit of 0.985 | Rule |
| --- | --- | --- |
| F1 on the training pairs | 0.56 | 0.74 |
| **F1 on the validation pairs** | **0.89** | **0.70** |
| Precision | 0.80 | 0.56 |
| Recall | 1.00 | 0.94 |

The 95% interval for the change in F1 is -0.36 to -0.05.

**Why the rule fails.** It accepts less similar photos than the limit does, and trusts the text to reject the wrong ones. The text often
hides the difference in a single word: round or rectangular, teriyaki or original, 3 lights or 4. The training pairs contain
only 18 positive examples, too few to show this.

**What follows.** The photo limit stays. The verifier is not trained again, because its labels would be the same as before.

## What to try next

Read by hand only the pairs that decide the result: the wrong answers that the verifier is surest of. The definition is reliable
enough for that. It needs a new set of searches, because the validation pairs here have been read.

## Limits

- Claude and the owner are the two readers. Claude also wrote the definition and the rule.
- While labeling, the owner asked Claude how the definition applies to 16 cases that match pairs of the set. Claude explained
  the rules, and in several cases that settled the label. Without these pairs kappa is 0.90, on 75 pairs.
- Claude had read the validation pairs before writing the rule. That could only help the rule, which failed anyway.
- The pairs are spread evenly over four ranges of similarity. Precision and recall here are not those of a normal search.
- The validation comparison leaves out pairs that are unclear or answered differently, which are the hard ones.

## Definition

Two listings get one of four labels.

| Label | Meaning | Examples |
| --- | --- | --- |
| `exact` | The same version, listed twice | New and renewed, two countries, two shoe sizes of one shoe |
| `version` | The same item in another amount: size, length, volume, weight, capacity or number of pieces | 8 oz and 16 oz of one oil, a pack of 3 and of 10 |
| `different` | Anything else | Another color, pattern, flavor, material, shape, frame or model |
| `unclear` | Photos and data do not allow a decision | |

`exact` and `version` together are one *item*. Three rules for hard cases:

1. Color, pattern and flavor make another item, because a buyer with a photo asked for that one.
2. Another amount that also changes the design makes another item: a lamp with two heads and one with three.
3. If the data contradicts the photo, the data decides. If a difference appears in neither, it does not count.

Shoe and clothing sizes are `exact`: they never show in a photo, and a shop lists them on one page.

## Plan, written before the first label

**Pairs.** 200 pairs of a product and one of the first 10 other products in its search among 100,000: 100 from the products
that train the verifier, and 100 from v1 validation. Each half has 25 pairs from each of four ranges of similarity between the
main photos: below 0.90, 0.90 to 0.95, 0.95 to 0.985, and above. No product appears twice.

**Readers.** Claude labels all 200. The owner of the project labels the 100 validation pairs without seeing Claude's labels.
Neither sees the similarity or a model score. Both see the main photos and the catalog data.

**Rule for the definition.** It is usable if Cohen's kappa for *item* or not is at least 0.70 on the 100 pairs that both read,
without the pairs that one of them calls `unclear`. Otherwise the definition is rewritten, and new pairs are labeled.

**Rule on the catalog data.** If the definition is usable, a rule that finds pairs of one item is written with the 100 training
pairs only. It is measured once on the validation pairs, with the labels on which both readers agree. It can replace the photo limit
of 0.985 if it has a higher F1. The verifier is then trained and measured again, with a plan of its own.

**Not touched.** The v4 test split.

## Reproduce

Needs the files of the [verifier](../verifier/README.md#reproduce).

```bash
uv run python experiments/same_product/sample.py
uv run python experiments/same_product/agreement.py experiments/same_product/owner_labels.json
uv run python experiments/same_product/rule.py --measure
```
