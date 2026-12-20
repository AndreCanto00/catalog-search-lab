# Several catalog photos for each product

**Question.** A query photo often shows another side, a label or a detail. Does the search improve when the index holds all
catalog photos of a product and not only the main one?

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
