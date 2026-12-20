# Photo search errors

Exploratory, run on 2026-12-20 on an Apple M4 Pro with the SigLIP 2 checkpoint of the service. The test
split was not used. Layers and weights were chosen on train; results are on validation (3,001 products).

| Change | Photo only, MRR change | Photo and title, MRR change |
| --- | --- | --- |
| Crop white-background query photos to the product | -0.0075 [-0.0115, -0.0037] | not run |
| Same crop on query and catalog photos | -0.0106 [-0.0172, -0.0040] | not run |
| Add mean patch features of layer 11 | +0.0042 [0.0001, 0.0084] | train chose weight 0 |
| Rerank the top 20 by patch similarity | +0.0120 [0.0068, 0.0172] | +0.0048 [0.0020, 0.0078] |

Brackets are 95% paired bootstrap intervals, not corrected for the number of comparisons. The crop tests
framing only. It does not test background removal on photos taken in rooms.

Photos without a white border are 33% of queries and 42% of recall@1 errors. Of 24 of these errors, picked at
random and labeled once by Claude, 9 show a label or the back of a pack, 7 a texture or detail, 6 a room, person
or use, and 2 a silhouette. The contact sheets that `background.py` writes are ignored by Git.

Reranking keeps 49 averaged patches per photo. For 10,000 products that is about 750 MB in float16. Its
latency was not measured.

```bash
uv run python experiments/photo_errors/background.py   # about 1 minute
uv run python experiments/photo_errors/layers.py       # about 3 minutes
```
