# Reorder the first 10 products with a small network

**Question.** The [verifier](../verifier/README.md) cannot say that a product is missing, but it puts the right product first more
often than the search does. Does that hold on products that no experiment has used, and is it fast enough for the service?

**Answer. Yes to both.** On 5,000 products that no experiment had used, the right product comes first in 60.7% of the photo and title
searches instead of 56.7%. Three small networks need 0.28 ms on one CPU thread. All three parts of the rule hold, so the network can go
into the service. [ADR 0006](../../docs/adr/0006-reranker-in-the-release.md) describes how it was added.

## Results on v4, opened once

Searches with photo and title among 105,000 products. Recall@1, exact product only:

| Searches | Number | Search | Reordered | Change |
| --- | --- | --- | --- | --- |
| **All** | 5,000 | 0.567 | **0.607** | **+0.040 [0.029, 0.051]** |
| English title | 1,014 | 0.404 | 0.436 | +0.032 [0.008, 0.055] |
| Title in another language | 3,986 | 0.608 | 0.650 | +0.042 [0.031, 0.054] |
| Product with a description | 2,877 | 0.693 | 0.736 | +0.043 [0.030, 0.057] |
| Product without one | 2,123 | 0.396 | 0.432 | +0.036 [0.020, 0.052] |

- MRR@10 rises from 0.678 to 0.708.
- 485 searches gain the right product in first place, and 284 lose it. So it is a clear gain on average, not in every search.
- The right product is among the first 10 in 89.8% of the searches. Reordering cannot help the others.

| Rule | Result |
| --- | --- |
| Recall@1 rises, interval above zero | Yes |
| No language group loses more than 0.01 | Yes, both gain |
| Less than 5 ms at p95 on one CPU thread | Yes, 0.28 ms |

## The gain comes from averaging

| Networks | Change in recall@1 on v4 |
| --- | --- |
| One | +0.004 to +0.012 |
| Two | +0.031 |
| Three | +0.040 |

Such a large effect looked like a mistake, so the result was computed again with separate code in NumPy: the probabilities are the same
to 0.00001. The reason is noise. Two networks choose the same product in only 67% to 69% of the searches, and the average removes a part
of the errors that they do not share. The rows with one and two networks were computed after v4 was opened. They explain the result and
were not used to choose anything.

## Choice on validation

| Version | English titles, first half | Other languages, first half |
| --- | --- | --- |
| **`english`** | +0.023 | +0.050 |
| `mixed` | -0.059 | +0.036 |

`mixed` was meant for products without a description, but it is worse. In half of its training searches the right product had a word score of
zero, and the wrong ones did not. It probably learned that a low word score is a good sign.

On the second half `english` gains 0.035 [0.015, 0.055] and 0.051 [0.020, 0.081], so the gate was passed.

## With the catalog of the service

Measured after the test on v4. The service holds 10,000 products and can run the encoder in 8 bits. There the search makes fewer errors, so there is
less to gain:

| Searches | Search | Reordered | Change in recall@1 |
| --- | --- | --- | --- |
| 3,001 of validation, 8-bit encoder | 0.819 | 0.842 | +0.022 [0.009, 0.034] |
| 5,000 products of v4, with 5,000 of the service | 0.714 | 0.739 | +0.024 [0.013, 0.035] |

## Limits

- v4 is now used, and cannot test anything again.
- Its products were added to a catalog without their variants, which makes the search easier than in a real catalog.
- 3,257 products to train on is little. The noise of a single network suggests that more data would help.
- The time covers the networks only, on an M4 Pro. Cloud Run is slower and was not measured.
- Nothing changes for searches with only a photo or only a title.

## Changes to the plan

- [`checks.py`](checks.py) was added before v4 was opened. It repeats validation as if the right products had no description, because
  many v4 products have none. The gain stays: +0.037 and +0.048.
- The paths in [`lock.json`](lock.json) were shortened after the test. The SHA-256 values are the original ones.

## Known before the plan

On validation the verifier raised recall@1 for photo and title from 0.705 to 0.734 among 100,000 products, when only the exact
product counts as right. All right products there have an English description, and 7% of the wrong ones do not. The network could have
learned "no description, so wrong". It did not: trained without descriptions it reaches the same 0.734. So descriptions are left out
here, and the network only sees the word score of the search.

## Plan, written before the first result

**What changes.** Only searches with photo and title. The search returns its first 10 products, and the network reorders them. The
products below place 10 stay where they are. The encoder does not change.

**Inputs.** The query photo and title, the main photo of the candidate, the score of the search and its word score.

**Training data.** The 3,957 products of the v2 test split that are in the catalog, with 700 of them apart to choose the epoch, as for
the verifier. Two versions:

| Name | Training searches |
| --- | --- |
| `english` | English titles |
| `mixed` | Also titles in other languages, and half of the searches as if the right product had no description |

Three seeds each. The mean of their probabilities gives the order.

**Choice, on the first half of validation.** The version with the higher mean gain in recall@1 over two sets of searches: photo with
the English title, and photo with the title in another language.

**Gate, on the second half of validation.** v4 is opened only if the chosen version gains with English titles, with the 95% interval
above zero, and does not lose more than 0.01 with other languages at the lower end of its interval. This half has been used to
measure the verifier, so it is a check and not the result.

**Test, opened once: v4.** 5,000 products that share no photo, title or product with training or validation. They are added to the
100,000 products, so the search is among 105,000. Most have no English title, so v4 is a different population: only the difference
between the two orders counts, not the level.

**Rule.** The network can go into the service if, on v4,

1. recall@1 for photo and title rises, with the 95% interval above zero,
2. neither English titles nor other languages lose more than 0.01 at the lower end of their interval, and
3. it adds less than 5 ms at p95 on one CPU thread.

Only the exact product counts as right. MRR@10 and the results of each seed are also reported. The network, its settings and the
test code are fixed by their SHA-256 before v4 is opened.

## Reproduce

Needs the files of the [verifier](../verifier/README.md#reproduce).

```bash
uv run python experiments/rerank/train.py      # 1 minute on an M4 Pro
uv run python experiments/rerank/checks.py
uv run python experiments/rerank/test.py --rehearse
uv run python experiments/rerank/export.py           # the file for the release
uv run python experiments/rerank/service_catalog.py  # 2 minutes
uv run python experiments/rerank/release.py          # needs artifacts/exported-int8
```

`test.py --open-v4` stops if a result exists.
