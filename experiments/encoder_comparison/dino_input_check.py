"""Does DINOv2 do better with its own center crop, or with padding, than with a plain resize?"""

import json
from pathlib import Path

import numpy as np
import torch
from embed import DINO, IMAGES, Dino
from PIL import ImageOps
from transformers import AutoImageProcessor

from catalog_search.data.abo import load_manifest
from catalog_search.images import decode_image

products = [p for p in load_manifest(Path("benchmark")) if p.split == "train"]
model, own = Dino("mps"), AutoImageProcessor.from_pretrained(DINO[0], revision=DINO[1])


def padded(images):
    return model.prepare(
        [ImageOps.pad(im.convert("RGB"), (224, 224), color="white") for im in images]
    )


def cropped(images):
    return own(images=[im.convert("RGB") for im in images], return_tensors="pt")["pixel_values"]


@torch.inference_mode()
def vectors(prepare, side):
    parts = []
    for start in range(0, len(products), 64):
        group = products[start : start + 64]
        images = [decode_image((IMAGES / getattr(p, side).path).read_bytes()) for p in group]
        parts.append(model.image(prepare(images))["image"].cpu().numpy())
    return np.concatenate(parts)


out = {}
for name, prepare in {"resize": model.prepare, "own_crop": cropped, "pad": padded}.items():
    s = vectors(prepare, "query_image") @ vectors(prepare, "gallery_image").T
    r = (s > np.diag(s)[:, None]).sum(1) + 1
    out[name] = {
        "recall@1": round(float((r == 1).mean()), 4),
        "mrr": round(float((1 / r).mean()), 4),
    }
(Path(__file__).parent / "dino_input_check.json").write_text(json.dumps(out, indent=1) + "\n")
print("train split", out)
