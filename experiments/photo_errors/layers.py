"""Intermediate SigLIP 2 layers for photo search. Choices on train, report on validation."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from catalog_search.baselines import LexicalIndex
from catalog_search.data.abo import load_manifest
from catalog_search.encoder import Encoder
from catalog_search.images import decode_image
from catalog_search.model import embedding_dir

S = Path(__file__).parent
B = Path("benchmark")
IMAGES = Path("data/abo/images/small")
P = load_manifest(B)
V = {p.stem: np.load(p) for p in embedding_dir(Path("artifacts"), B).glob("*.npy")}
enc = Encoder()
vm = enc.model.vision_model
N = torch.nn.functional.normalize
PL = (6, 9, 11)  # patch tokens kept for reranking (hidden_states index; 12 = last block)


@torch.inference_mode()
def run(paths):
    pooled, patch, final = [], {layer: [] for layer in PL}, []
    with ThreadPoolExecutor() as ex:
        ims = ex.map(lambda p: decode_image((IMAGES / p).read_bytes()), paths)
        for b in batched(ims, 64):
            x = enc.image_inputs(b).to("mps")
            o = vm(**x, output_hidden_states=True)
            final.append(N(o.pooler_output, dim=-1).cpu())
            pooled.append(torch.stack([h.mean(1) for h in o.hidden_states], 1).cpu())
            for layer in PL:
                patch[layer].append(
                    N(
                        torch.nn.functional.avg_pool2d(
                            o.hidden_states[layer].transpose(1, 2).reshape(len(b), 768, 14, 14), 2
                        )
                        .flatten(2)
                        .transpose(1, 2),
                        dim=-1,
                    )
                    .half()
                    .cpu()
                )
    return (
        torch.cat(final).numpy(),
        torch.cat(pooled).numpy(),
        {layer: torch.cat(v) for layer, v in patch.items()},
    )


def ranks(s):
    d = np.diag(s)[:, None]
    return (s > d).sum(1) + 1


def m(r):
    return {
        "r1": round(float((r == 1).mean()), 4),
        "r10": round(float((r <= 10).mean()), 4),
        "mrr": round(float((1 / r).mean()), 4),
    }


def ci(r, b):
    d = 1 / r - 1 / b
    g = np.random.default_rng(0)
    bs = d[g.integers(0, len(d), (2000, len(d)))].mean(1)
    return {
        "delta_mrr": round(float(d.mean()), 4),
        "ci95": [round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])],
    }


D = {}
t0 = time.time()
for sp in ("train", "validation"):
    k = [i for i, p in enumerate(P) if p.split == sp]
    D[sp] = dict(
        k=k, q=run([P[i].query_image.path for i in k]), g=run([P[i].gallery_image.path for i in k])
    )
    assert np.abs(D[sp]["q"][0] - V["query_image"][k]).max() < 1e-2
mean = np.concatenate([D["train"]["q"][1], D["train"]["g"][1]]).mean(0)


def u(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def lay(sp, layer):
    a = u(D[sp]["q"][1][:, layer] - mean[layer])
    b = u(D[sp]["g"][1][:, layer] - mean[layer])
    return a @ b.T


def rer(sp, layer, base, w, top=20):
    q, g = D[sp]["q"][2][layer].to("mps").float(), D[sp]["g"][2][layer].to("mps").float()
    c = np.argsort(-base, 1, kind="stable")[:, :top]
    out = base.copy()
    for i in range(len(q)):
        s = torch.einsum("pd,cgd->cpg", q[i], g[torch.as_tensor(c[i])])
        z = ((s.amax(2).mean(1) + s.amax(1).mean(1)) / 2).cpu().numpy()
        out[i] -= 10
        out[i, c[i]] = base[i, c[i]] + w * z
    return out


out = {"layers_photo_only": {}}
for sp in D:
    k = D[sp]["k"]
    D[sp]["img"] = V["query_image"][k] @ V["gallery_image"][k].T
    f = u(0.3 * V["query_image"][k] + 0.7 * V["title"][k])
    lx = LexicalIndex([P[i].description for i in k])
    D[sp]["fus"] = f @ V["gallery_image"][k].T + 0.1 * np.stack([lx.scores(P[i].title) for i in k])
for layer in range(13):
    out["layers_photo_only"][layer] = {sp: m(ranks(lay(sp, layer))) for sp in D}
W = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2]
for mode in ("img", "fus"):
    base = {sp: ranks(D[sp][mode]) for sp in D}
    o = out[mode] = {"base": {sp: m(base[sp]) for sp in D}}
    best = max(
        (m(ranks(D["train"][mode] + w * lay("train", layer)))["mrr"], layer, w)
        for layer in range(13)
        for w in W
    )
    r = ranks(D["validation"][mode] + best[2] * lay("validation", best[1]))
    o["blend_layer"] = {
        "layer": best[1],
        "weight": best[2],
        "train_mrr": best[0],
        "validation": m(r),
        **ci(r, base["validation"]),
    }
    best = max(
        (m(ranks(rer("train", layer, D["train"][mode], w)))["mrr"], layer, w)
        for layer in PL
        for w in W[1:]
    )
    r = ranks(rer("validation", best[1], D["validation"][mode], best[2]))
    o["patch_rerank_top20"] = {
        "layer": best[1],
        "weight": best[2],
        "train_mrr": best[0],
        "validation": m(r),
        **ci(r, base["validation"]),
    }
out["seconds"] = round(time.time() - t0)
(S / "layers.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
