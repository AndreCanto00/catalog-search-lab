"""Candidates of every search, their photo regions and their descriptions.

usage: uv run python experiments/verifier/data.py     About 10 minutes on an M4 Pro.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "catalog_scale"))
from catalog import MODEL, WEIGHTS, adapter, benchmark, descriptions, folder, gallery, ids, paths

from catalog_search.baselines import LexicalIndex
from catalog_search.data.abo import load_manifest
from catalog_search.encoder import Encoder
from catalog_search.images import decode_image
from catalog_search.ranking import fuse

OUT = Path("artifacts/verifier")
IMAGES = Path("data/abo/images/small")
SAME_ITEM = 0.985  # cosine of two main photos; see README.md
DEPTH = 40  # enough to have 10 products left when the right one and its repeats are hidden
LAYERS = (9, 12)
REGION = 128  # numbers kept per region and layer, by PCA
OUT.mkdir(parents=True, exist_ok=True)
position = {item: row for row, item in enumerate(ids)}

train = [
    p for p in load_manifest(Path("benchmark/v2")) if p.split == "test" and p.product_id in position
]
held = [p for p in benchmark if p.split == "validation"]
products = train + held
rows = np.array([position[p.product_id] for p in products])

encoder = Encoder()
encoder.set_models({MODEL: adapter})
encoder.use(MODEL)
vision = encoder.model.vision_model


@torch.inference_mode()
def regions(files: list[str]) -> tuple[np.ndarray, list[torch.Tensor]]:
    """Pooled vectors, and the region vectors of LAYERS on the GPU, for one batch."""
    with ThreadPoolExecutor() as pool:
        photos = list(pool.map(lambda f: decode_image((IMAGES / f).read_bytes()), files))
    result = vision(**encoder.image_inputs(photos).to(encoder.device), output_hidden_states=True)
    pooled = torch.nn.functional.normalize(result.pooler_output, dim=-1).cpu().numpy()
    return pooled, [
        torch.nn.functional.normalize(result.hidden_states[layer], dim=-1) for layer in LAYERS
    ]


started = time.perf_counter()
query_paths = [p.query_image.path for p in products]
sample = np.random.default_rng(0).permutation(len(train))[:512]
parts: list[list[torch.Tensor]] = [[], []]
for group in batched([query_paths[i] for i in sample] + [paths[rows[i]] for i in sample], 64):
    for store, values in zip(parts, regions(list(group))[1], strict=True):
        store.append(values.reshape(-1, values.shape[-1])[::4].cpu())
bases = []
for store in parts:  # PCA on training photos only
    values = torch.cat(store).double()
    mean = values.mean(0)
    _, vectors = torch.linalg.eigh((values - mean).T @ (values - mean))
    basis = vectors[:, -REGION:].float()
    kept = ((values - mean).float() @ basis).square().sum() / (values - mean).square().sum()
    print(f"PCA keeps {float(kept):.3f}")
    bases.append((mean.float().to(encoder.device), basis.to(encoder.device)))


def embed(files: list[str], name: str) -> np.ndarray:
    pooled = np.zeros((len(files), 768), np.float32)
    target = np.lib.format.open_memmap(
        OUT / f"{name}.npy", "w+", np.float16, (len(files), 196, REGION * len(LAYERS))
    )
    for number, group in enumerate(batched(range(len(files)), 64)):
        index = list(group)
        pooled[index], layers = regions([files[i] for i in index])
        small = [(v - m) @ b for v, (m, b) in zip(layers, bases, strict=True)]
        target[index] = torch.cat(small, dim=-1).half().cpu().numpy()
        if number % 100 == 0:
            print(
                name, index[0], "of", len(files), round(time.perf_counter() - started), flush=True
            )
    target.flush()
    return pooled


query_photo = embed(query_paths, "query_regions")
stored = np.load(folder / "query_image.npy")[rows[len(train) :]]
assert (query_photo[len(train) :] * stored).sum(1).min() > 0.9999
title = encoder.texts([p.title for p in products])
vectors = fuse(title, query_photo, WEIGHTS.image)
lexical = LexicalIndex(descriptions)
top = np.zeros((len(products), DEPTH), np.int64)
score = np.zeros((len(products), DEPTH), np.float32)
words = np.zeros((len(products), DEPTH), np.float32)
same = np.zeros((len(products), DEPTH), bool)
for at in range(0, len(products), 250):
    part = slice(at, at + 250)
    shared = np.stack([lexical.scores(p.title) for p in products[part]])
    total = vectors[part] @ gallery.T + WEIGHTS.lexical * shared
    some = np.argpartition(-total, DEPTH, axis=1)[:, :DEPTH]
    order = np.argsort(-np.take_along_axis(total, some, 1), axis=1, kind="stable")
    top[part] = np.take_along_axis(some, order, 1)
    score[part] = np.take_along_axis(total, top[part], 1)
    words[part] = np.take_along_axis(shared, top[part], 1)
    same[part] = np.einsum("nd,nkd->nk", gallery[rows[part]], gallery[top[part]]) >= SAME_ITEM
own_words = np.array([lexical.scores(p.title)[r] for p, r in zip(products, rows, strict=True)])
own_score = (vectors * gallery[rows]).sum(1) + WEIGHTS.lexical * own_words

# Only products that some search can use: its own, and the first 10 with and without repeats.
needed = set(rows.tolist())
for candidates, own, repeats in zip(top, rows, same, strict=True):
    needed |= set(candidates[:10].tolist())
    needed |= set(candidates[(candidates != own) & ~repeats][:10].tolist())
    needed |= set(candidates[candidates != own][:10].tolist())
used = np.array(sorted(needed))
embed([paths[r] for r in used], "candidate_regions")
np.savez(
    OUT / "searches.npz",
    train=len(train),
    rows=rows,
    top=top,
    score=score,
    words=words,
    same=same,
    own_score=own_score,
    own_words=own_words,
    query_photo=query_photo,
    title=title,
    used=used,
    candidate_photo=gallery[used],
    description=encoder.texts([descriptions[r] for r in used]),
    has_description=np.array([bool(descriptions[r]) for r in used]),
)
print(
    json.dumps(
        {
            "train": len(train),
            "validation": len(held),
            "candidates": len(used),
            "right_or_repeat_in_top_10": round(
                float(((top[:, :10] == rows[:, None]) | same[:, :10]).any(1)[len(train) :].mean()),
                4,
            ),
            "validation_with_repeat_in_top_40": round(
                float((same & (top != rows[:, None])).any(1)[len(train) :].mean()), 4
            ),
            "seconds": round(time.perf_counter() - started),
        }
    )
)
