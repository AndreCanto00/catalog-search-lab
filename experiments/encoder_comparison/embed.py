"""Embed the v1 train and validation products with one model.

Every model gets the whole photo resized to 224 x 224, as SigLIP 2 and PE Core do. DINOv2's own
processor would crop the edges, which would remove parts of the product.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import avg_pool2d, normalize

from catalog_search.data.abo import load_manifest
from catalog_search.images import decode_image

IMAGES, OUT = Path("data/abo/images/small"), Path("artifacts/experiments")
DINO = ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415")
PE = ("timm/PE-Core-B-16", "0038414f37721c5eafc1a5e0da802d291c909de3")


def pool(tokens, size):
    """Average 2 x 2 neighboring patches, then scale each to unit length."""
    grid = tokens.transpose(1, 2).reshape(len(tokens), -1, size, size)
    return normalize(avg_pool2d(grid, 2).flatten(2).transpose(1, 2), dim=-1)


def pixels(images, mean, std, resample):
    arrays = [np.asarray(im.convert("RGB").resize((224, 224), resample)) for im in images]
    x = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float() / 255
    return (x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)


class Siglip:
    def __init__(self, device):
        from catalog_search.encoder import Encoder

        self.e, self.device = Encoder(device), device

    def prepare(self, images):
        return self.e.image_inputs(images)

    def image(self, x):
        o = self.e.model.vision_model(**x.to(self.device), output_hidden_states=True)
        return {
            "image": normalize(o.pooler_output, dim=-1),
            "patch9": pool(o.hidden_states[9], 14),
            "patch11": pool(o.hidden_states[11], 14),
        }

    def text(self, texts):
        return torch.from_numpy(self.e.run_text(self.e.text_inputs(texts)))


class Dino:
    text = None

    def __init__(self, device):
        from transformers import AutoModel

        self.device = device
        self.m = AutoModel.from_pretrained(DINO[0], revision=DINO[1]).to(device).eval()

    def prepare(self, images):
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        return pixels(images, mean, std, Image.Resampling.BICUBIC)

    def image(self, x):
        h = self.m(pixel_values=x.to(self.device)).last_hidden_state
        cls, patches = normalize(h[:, 0], dim=-1), h[:, 1:]
        both = torch.cat([cls, normalize(patches.mean(1), dim=-1)], 1)
        return {"image": cls, "image_mean": normalize(both, dim=-1), "patch12": pool(patches, 16)}


class Pe:
    def __init__(self, device):
        import open_clip
        from huggingface_hub import hf_hub_download

        self.device = device
        weights = hf_hub_download(PE[0], "open_clip_model.safetensors", revision=PE[1])
        self.m = open_clip.create_model("PE-Core-B-16", pretrained=weights).to(device).eval()
        self.tokenizer = open_clip.get_tokenizer("PE-Core-B-16")

    def prepare(self, images):
        return pixels(images, (0.5,) * 3, (0.5,) * 3, Image.Resampling.BILINEAR)

    def image(self, x):
        trunk = self.m.visual.trunk
        tokens = trunk.forward_features(x.to(self.device))
        vector = self.m.visual.head(trunk.forward_head(tokens))
        patches = tokens[:, trunk.num_prefix_tokens :]
        return {"image": normalize(vector, dim=-1), "patch12": pool(patches, 14)}

    def text(self, texts):
        return normalize(self.m.encode_text(self.tokenizer(texts).to(self.device)), dim=-1)


MODELS = {"siglip2": Siglip, "dinov2": Dino, "pe_core": Pe}


@torch.inference_mode()
def embed(name):
    model = MODELS[name]("mps")
    products = [p for p in load_manifest(Path("benchmark")) if p.split != "test"]
    parts = {}

    def keep(key, value):
        value = value.half() if "patch" in key else value.float()
        parts.setdefault(key, []).append(value.cpu().numpy())

    with ThreadPoolExecutor() as workers:
        for side in ("query", "gallery"):
            paths = [IMAGES / getattr(p, f"{side}_image").path for p in products]
            for group in batched(
                workers.map(lambda path: decode_image(path.read_bytes()), paths), 64
            ):
                for key, value in model.image(model.prepare(list(group))).items():
                    keep(f"{side}_{key}", value)
    if model.text:
        for field in ("title", "title_other"):
            for group in batched(products, 64):
                keep(field, model.text([getattr(p, field) or "" for p in group]))
    OUT.mkdir(parents=True, exist_ok=True)
    for key, value in parts.items():
        np.save(OUT / f"{name}-{key}.npy", np.concatenate(value))


@torch.inference_mode()
def latency(name, repeats=30):
    """Single requests on 4 CPU threads. Useful to compare models, not to predict Cloud Run."""
    torch.set_num_threads(4)
    model = MODELS[name]("cpu")
    products = load_manifest(Path("benchmark"))[: repeats + 5]
    images = [decode_image((IMAGES / p.query_image.path).read_bytes()) for p in products]
    prepared = [model.prepare([image]) for image in images]

    def p50(run, items):
        seconds = []
        for item in items:
            start = time.perf_counter()
            run(item)
            seconds.append(time.perf_counter() - start)
        return round(float(np.median(seconds[5:])) * 1000, 1)

    out = {"image_p50_ms": p50(model.image, prepared)}
    if model.text:
        out["text_p50_ms"] = p50(lambda title: model.text([title]), [p.title for p in products])
    (Path(__file__).parent / f"latency_{name}.json").write_text(json.dumps(out) + "\n")
    print(name, out)


if __name__ == "__main__":
    {"embed": embed, "latency": latency}[sys.argv[1]](sys.argv[2])
