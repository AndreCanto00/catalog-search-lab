"""Vectors of the training photos from SigLIP 2 and PE Core, the teacher for one training run."""

from pathlib import Path

import numpy as np
import torch
from embed import IMAGES, Pe, Siglip

from catalog_search.images import decode_image
from catalog_search.training.data import training_products

products = training_products(Path("benchmark"))
out = {"ids": np.array([p.product_id for p in products])}
with torch.inference_mode():
    for name, kind in (("siglip2", Siglip), ("pe", Pe)):
        model = kind("mps")
        for side in ("query", "gallery"):
            parts = []
            for start in range(0, len(products), 64):
                paths = [getattr(p, f"{side}_image").path for p in products[start : start + 64]]
                images = [decode_image((IMAGES / path).read_bytes()) for path in paths]
                parts.append(model.image(model.prepare(images))["image"].float().cpu().numpy())
            out[f"{name}_{side}"] = np.concatenate(parts)
target = Path("artifacts/training/teacher.npz")
target.parent.mkdir(parents=True, exist_ok=True)
np.savez(target, **out)
