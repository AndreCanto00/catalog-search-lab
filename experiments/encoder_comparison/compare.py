"""Compare encoders on v1. Every weight is chosen on train; results are on validation."""

import json
from pathlib import Path

import numpy as np
import torch

from catalog_search.baselines import LexicalIndex
from catalog_search.data.abo import load_manifest

OUT, SPLITS = Path("artifacts/experiments"), ("train", "validation")
IMAGE_WEIGHTS = [round(x, 1) for x in np.arange(0.1, 1, 0.1)]
LEXICAL = [0, 0.05, 0.1, 0.2, 0.3, 0.5]
EXTRA = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3]
TOP = 20
P = [p for p in load_manifest(Path("benchmark")) if p.split != "test"]
ROWS = {s: np.array([i for i, p in enumerate(P) if p.split == s]) for s in SPLITS}
OTHER = {s: np.array([bool(P[i].title_other) for i in ROWS[s]]) for s in SPLITS}


def load(model, key):
    return np.load(OUT / f"{model}-{key}.npy", mmap_mode="r")


def ranks(scores, keep=None):
    target = np.diag(scores)[:, None]
    columns = np.arange(len(scores))
    r = ((scores > target) | ((scores == target) & (columns < columns[:, None]))).sum(1) + 1
    return r if keep is None else r[keep]


def mrr(r):
    return float((1 / r).mean())


def summary(r, base=None):
    out = {
        "recall@1": round(float((r == 1).mean()), 4),
        "recall@10": round(float((r <= 10).mean()), 4),
        "mrr": round(mrr(r), 4),
    }
    if base is not None:
        d = 1 / r - 1 / base
        picks = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
        low, high = np.percentile(d[picks].mean(1), [2.5, 97.5])
        out["mrr_change"] = [round(float(x), 4) for x in (d.mean(), low, high)]
    return out


LEX = {}
for s in SPLITS:
    index = LexicalIndex([P[i].description for i in ROWS[s]])
    LEX[s] = {
        f: np.stack([index.scores(getattr(P[i], f) or "") for i in ROWS[s]])
        for f in ("title", "title_other")
    }


def cosine(model, query, gallery, s):
    return load(model, query)[ROWS[s]] @ load(model, gallery)[ROWS[s]].T


def fused(model, text, s, w):
    q = w * load(model, "query_image")[ROWS[s]] + (1 - w) * load(model, text)[ROWS[s]]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q @ load(model, "gallery_image")[ROWS[s]].T


def patch_scores(model, layer, base, s):
    """Mean best-match similarity of patches, both directions, for the top candidates only."""
    q = torch.from_numpy(load(model, f"query_{layer}")[ROWS[s]]).to("mps").float()
    g = torch.from_numpy(load(model, f"gallery_{layer}")[ROWS[s]]).to("mps").float()
    top = np.argsort(-base, 1, kind="stable")[:, :TOP]
    z = np.empty(top.shape, np.float32)
    for i in range(len(q)):
        sim = torch.einsum("pd,cgd->cpg", q[i], g[torch.as_tensor(top[i])])
        z[i] = ((sim.amax(2).mean(1) + sim.amax(1).mean(1)) / 2).cpu().numpy()
    return top, z


def rerank(base, top, z, w):
    out = base - 10
    values = np.take_along_axis(base, top, 1) + w * z
    np.put_along_axis(out, top, values, 1)
    return out


result, best = {}, {}
for model in ("siglip2", "pe_core"):
    grid = {
        (w, x): mrr(ranks(dense + x * LEX["train"]["title"]))
        for w in IMAGE_WEIGHTS
        for dense in [fused(model, "title", "train", w)]
        for x in LEXICAL
    }
    w, x = max(grid, key=grid.get)
    scores = {
        s: {
            "photo": cosine(model, "query_image", "gallery_image", s),
            "title": cosine(model, "title", "gallery_image", s) + x * LEX[s]["title"],
            "title_other_language": cosine(model, "title_other", "gallery_image", s)
            + x * LEX[s]["title_other"],
            "photo_and_title": fused(model, "title", s, w) + x * LEX[s]["title"],
        }
        for s in SPLITS
    }
    best[model] = scores
    result[model] = {"image_weight": w, "lexical_weight": x}
BASE = {
    q: ranks(v, OTHER["validation"] if q == "title_other_language" else None)
    for q, v in best["siglip2"]["validation"].items()
}
for model, scores in best.items():
    for q, v in scores["validation"].items():
        keep = OTHER["validation"] if q == "title_other_language" else None
        result[model][q] = summary(ranks(v, keep), BASE[q])
for key in ("image", "image_mean"):
    v = cosine("dinov2", f"query_{key}", f"gallery_{key}", "validation")
    result[f"dinov2_{key}"] = {"photo": summary(ranks(v), BASE["photo"])}

added = result["added_to_siglip2"] = {}
for q in ("photo", "photo_and_title"):
    base = {s: best["siglip2"][s][q] for s in SPLITS}
    for model, key in (("dinov2", "image"), ("dinov2", "image_mean"), ("pe_core", "image")):
        extra = {s: cosine(model, f"query_{key}", f"gallery_{key}", s) for s in SPLITS}
        w = max(EXTRA, key=lambda w: mrr(ranks(base["train"] + w * extra["train"])))
        r = ranks(base["validation"] + w * extra["validation"])
        added[f"{q}: {model} {key} vector"] = {"weight": w, **summary(r, BASE[q])}
    for model, layer in (
        ("siglip2", "patch9"),
        ("siglip2", "patch11"),
        ("dinov2", "patch12"),
        ("pe_core", "patch12"),
    ):
        z = {s: patch_scores(model, layer, base[s], s) for s in SPLITS}
        w = max(EXTRA, key=lambda w: mrr(ranks(rerank(base["train"], *z["train"], w))))
        r = ranks(rerank(base["validation"], *z["validation"], w))
        train = round(mrr(ranks(rerank(base["train"], *z["train"], w))), 4)
        name = f"{q}: {model} {layer} rerank"
        added[name] = {"weight": w, "train_mrr": train, **summary(r, BASE[q])}
(Path(__file__).parent / "results.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
