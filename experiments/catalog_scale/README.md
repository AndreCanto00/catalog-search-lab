# From 10,000 to 100,000 products

**Question.** The service was measured with 10,000 products. What happens to ranking, search time, memory and build time
with ten times as many, and is HNSW still the right index?

**Answer. Search stays fast, ranking gets worse, and the kind of product added matters more than the number.** HNSW stays: at
100,000 products it finds 99.96% of the exact top 10, and the whole ranking step takes 1.24 ms at p95, against a limit of 5 ms.
For photo and title, the right product comes first in 71% of searches, down from 82%, and is in the top 10 in 96%, down from 99%.

## Ranking

3,001 validation products, the released model and weights, exact scoring. Recall@1, with MRR in brackets:

| Catalog | Photo and title | Title | Photo | Title in another language |
| --- | --- | --- | --- | --- |
| 10,000 | 0.820 (0.889) | 0.623 (0.731) | 0.620 (0.702) | 0.325 (0.461) |
| 20,000 | 0.766 (0.849) | 0.568 (0.682) | 0.555 (0.642) | 0.258 (0.388) |
| 36,256, no phone cases | 0.715 (0.810) | 0.510 (0.632) | 0.510 (0.597) | 0.211 (0.331) |
| 100,000 | 0.712 (0.809) | 0.509 (0.631) | 0.510 (0.596) | 0.210 (0.329) |

- **The last 63,744 products are phone cases, and they change almost nothing.** The 26,256 products before them cause nearly
  all of the loss. "100,000 products" alone would hide this.
- From 10,000 to 100,000, MRR for photo and title falls by 0.081 [0.074, 0.087].
- Shared words are not the cause. Without them, MRR for photo and title falls more, by 0.103.
- These numbers cannot be compared with the 88% in the README, which comes from a test split with 5,000 products.

**Part of the loss is not a mistake.** In 325 searches with photo and title the right product was first and no longer is. In a
random sample of 60:

| What is ranked first now | Searches |
| --- | --- |
| The same item, or the same in another size, pack or condition | 17 |
| Possibly the same item | 5 |
| A fabric sample instead of the furniture or blanket made of it | 6 |
| Another product | 32 |

So 28% [19%, 41%] of these errors are a second right answer that the rules below did not catch, for example because the other
listing has its title in another language. One reader labeled them, Claude, and nobody checked the labels
([`errors.json`](errors.json)). The fabric samples are the [known shortcut](../gallery_photos/README.md): a photo of cloth
finds a photo of cloth.

## Speed and size

One search thread, 1,000 photo-and-title queries, Apple M4 Pro on battery.

| Products | Exact, p95 | HNSW, p95 | HNSW, share of exact top 10 | Whole ranking step, p50 / p95 | HNSW file | Build, 1 thread |
| --- | --- | --- | --- | --- | --- | --- |
| 10,000 | 0.43 ms | 0.17 ms | 99.97% | 0.32 / 0.39 ms | 33 MB | 1.5 s |
| 20,000 | 0.88 ms | 0.27 ms | 99.99% | 0.44 / 0.54 ms | 67 MB | 4.3 s |
| 36,256 | 1.60 ms | 0.28 ms | 99.94% | 0.52 / 0.68 ms | 121 MB | 9.7 s |
| 100,000 | 4.37 ms | 0.28 ms | 99.96% | 0.77 / 1.24 ms | 334 MB | 35.4 s |

- **HNSW now has a reason.** At 10,000 products exact search would also do. At 100,000 it takes 16 times as long as HNSW at p95.
- **Word matching, not vector search, now takes most of the ranking step.** Scoring and sorting take 0.53 of 0.77 ms at p50. The
  word score visits the whole catalog, so it grows with it, and it is the first part to change for a larger one.
- With 10 threads the HNSW build takes 5.7 s, but the graph is then not reproducible.

**IVF-PQ** at 100,000 needs 14 MB instead of 334 MB. With 32 lists searched it finds 99.6% of the exact top 10 in 0.25 ms at p95.
Its candidates are scored again with the full vectors, another 307 MB that this test held in memory. It saves
memory only if those stay on disk, which was not measured.

## Decision

Keep HNSW and its settings: both parts of the rule hold. Nothing changes in the service. What limits a larger catalog is telling
similar products apart, not the index.

## Limits

- Real catalogs do not consist of 64% phone cases. The row without them is the better guide to ranking.
- Search and ranking only: one thread, no HTTP, no model, no parallel clients. The model takes about 18 ms more per search.
- 4,757 added products have no description and cannot gain from shared words.
- Validation products, whose weights were tuned on them. No test split was used, and v4 is still unopened.

## Plan, written before the first result

**Question.** The service was measured with 10,000 products. What happens to ranking, search time, memory and build time
with ten times as many, and is HNSW still the right index?

**Queries.** The 3,001 validation products of v1, with the released fine-tuned model and its weights (photo 0.4, words
0.05). Nothing is tuned again, and no test split is used. Each query still has one right product.

**Catalogs.** Each one contains the previous one.

| Name | Content |
| --- | --- |
| 10,000 | The catalog of the service |
| 20,000 | Plus other products, without phone cases |
| No phone cases | Plus every other product that passes the rules, about 36,000 |
| 100,000 | Plus phone cases |

ABO is 44% phone cases. They are easy to tell from other products, so the step to 100,000 says a lot about speed and little
about ranking. The catalog without phone cases is the harder test per added product, and both are reported.

**Products left out**, because they could be a second right answer or spoil a later test:

- variants of a benchmark product: a shared photo or title in any language, directly or through other listings;
- products whose main photo is already in the catalog, by ID or by SHA-256;
- the v4 test products and their variants, because v4 has not been opened.

Added products need only a main photo. Their description is in English, or in another language if there is no English one.
Some have none, so shared words may favor the benchmark products. Results without the word score show how much.

**Indexes.** Exact, HNSW with the settings of the service, and IVF-PQ (1,024 lists, 96 bytes per vector), whose 100
candidates are scored again with the full vectors, as the service does. IVF-PQ is measured only at 100,000, where it has
enough vectors to train on.

**Measures.** MRR and recall@1 per query type with exact scoring; share of the exact top 10 that each index finds; p50 and
p95 of one search with one thread; time of the whole ranking step in the service, with words; build time; file size.

**Rule.** Keep HNSW with its current settings at 100,000 if it finds at least 99% of the exact top 10 and the whole ranking
step stays below 5 ms at p95, the limit used in the [gallery experiment](../gallery_photos/README.md). If a part breaks the
limit, name the part. A change of the service is a separate task with its own test.

## Reproduce

```bash
uv run python experiments/catalog_scale/products.py   # 90,000 photos, about 610 MB
uv run python experiments/catalog_scale/embed.py      # 16 minutes on an M4 Pro
uv run python experiments/catalog_scale/quality.py
uv run python experiments/catalog_scale/index.py      # with no other load
uv run python experiments/catalog_scale/errors.py FOLDER
```
