# Kinds of shot, without labels

Step S3 of the [plan](../../docs/SHORTCUT_PLAN.md). No model was trained and no held-out photo was used.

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
