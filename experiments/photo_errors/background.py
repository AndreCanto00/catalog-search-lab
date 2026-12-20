"""Validation only: does background or framing explain photo-search errors?"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from catalog_search.data.abo import load_manifest
from catalog_search.encoder import Encoder
from catalog_search.images import decode_image
from catalog_search.model import embedding_dir

S = Path(__file__).parent
B = Path("benchmark")
IMAGES = Path("data/abo/images/small")
P = load_manifest(B)
V = {p.stem: np.load(p) for p in embedding_dir(Path("artifacts"), B).glob("*.npy")}
k = [i for i, p in enumerate(P) if p.split == "validation"]


def feat(path):
    im = decode_image((IMAGES / path).read_bytes())
    a = np.asarray(im).astype(int)
    bg = a.min(2) >= 240
    e = np.concatenate([bg[:2].ravel(), bg[-2:].ravel(), bg[:, :2].ravel(), bg[:, -2:].ravel()])
    ys, xs = np.where(~bg)
    box = (
        (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else (0, 0, im.width, im.height)
    )
    return im, e.mean(), (box[2] - box[0]) * (box[3] - box[1]) / (im.width * im.height), box


def square(im, box):
    c = im.crop(box)
    s = int(max(c.size) * 1.06) + 1
    o = Image.new("RGB", (s, s), "white")
    o.paste(c, ((s - c.width) // 2, (s - c.height) // 2))
    return o


Q = [feat(P[i].query_image.path) for i in k]
G = [feat(P[i].gallery_image.path) for i in k]
qw = np.array([f[1] for f in Q])
gw = np.array([f[1] for f in G])
qa = np.array([f[2] for f in Q])
g = V["gallery_image"][k]
q = V["query_image"][k]
t = V["title"][k]


def ranks(a, b):
    s = a @ b.T
    d = np.diag(s)[:, None]
    return (s > d).sum(1) + 1


def m(r):
    return (
        {
            "n": len(r),
            "r1": round(float((r == 1).mean()), 4),
            "r10": round(float((r <= 10).mean()), 4),
            "mrr": round(float((1 / r).mean()), 4),
        }
        if len(r)
        else {"n": 0}
    )


r = ranks(q, g)
f = 0.3 * q + 0.7 * t
f /= np.linalg.norm(f, axis=1, keepdims=True)
rf = ranks(f, g)
white = qw >= 0.95
scene = qw < 0.5
mid = ~white & ~scene
out = {"gallery_white": float((gw >= 0.95).mean())}
for n, x in dict(
    white=white,
    mixed=mid,
    scene=scene,
    white_small=white & (qa < 0.5),
    white_large=white & (qa >= 0.5),
).items():
    out[n] = {
        "share": round(float(x.mean()), 4),
        "photo": m(r[x]),
        "share_of_errors_r1": round(float((x & (r > 1)).sum() / (r > 1).sum()), 4),
        "photo+title_dense": m(rf[x]),
    }
out["all"] = m(r)
enc = Encoder()


def sq(F):
    return enc.images([square(f[0], f[3]) if f[1] >= 0.95 else f[0] for f in F])


q2 = sq(Q)
g2 = sq(G)
for n, (a, b) in {"crop_query": (q2, g), "crop_both": (q2, g2)}.items():
    rr = ranks(a, b)
    d = 1 / rr - 1 / r
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    out[n] = {
        "all": m(rr),
        "white": m(rr[white]),
        "delta_mrr": round(float(d.mean()), 4),
        "ci95": [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
    }
(S / "background.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
rng = np.random.default_rng(1)
top = (q @ g.T).argmax(1)
for n, x in dict(scene=scene & (r > 1), white=white & (r > 1)).items():
    pick = rng.permutation(np.where(x)[0])[:24]
    sh = Image.new("RGB", (8 * 3 * 110, 3 * 130), "white")
    d = ImageDraw.Draw(sh)
    for j, c in enumerate(pick):
        X = (j % 8) * 330
        Y = (j // 8) * 130
        for z, im in enumerate((Q[c][0], G[c][0], G[top[c]][0])):
            u = im.copy()
            u.thumbnail((104, 104))
            sh.paste(u, (X + z * 108, Y + 14))
        d.text((X, Y), f"{P[k[c]].product_type[:20]} rank {r[c]}", fill="red")
    sh.save(S / f"sheet_{n}.png")
