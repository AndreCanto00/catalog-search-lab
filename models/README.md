# Model card: SigLIP 2 tuned for catalog search

`random/epoch-3` is a LoRA adapter of 2.4 MB for `google/siglip2-base-patch16-224` at revision
`75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`.

| Item | Value |
| --- | --- |
| Use | Find the same product from a photo, a title or both, among catalog photos |
| Training data | 8,246 products of Amazon Berkeley Objects, credit Amazon.com, CC BY 4.0 |
| Method | LoRA of rank 16 on the last 6 layers of both encoders, 589,824 learned parameters |
| Result on 5,000 unseen products | Recall@1 for photo and title 0.835 to 0.876; photo 0.618 to 0.683 |
| Speed | Same as the original once merged |
| License of the base model | Apache 2.0 |
| State | Evaluated offline. The search service still uses the original model. |

Do not assume it helps elsewhere. It was trained and tested on studio and listing photos of one marketplace, not
on photos taken by customers, and its effect on tasks other than this search was not measured.

Training, results and limits: [docs/TRAINING.md](../docs/TRAINING.md).

```python
from pathlib import Path
from catalog_search.training.final import tuned_encoder

encoder = tuned_encoder(Path("models/random/epoch-3"))
```
