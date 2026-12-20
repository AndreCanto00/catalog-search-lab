"""Why do more gallery photos hurt? Checks for an error first, then for the cause."""

import json
import sys
from pathlib import Path

import numpy as np

from catalog_search.data.abo import load_manifest
from catalog_search.data.gallery import load_gallery
from catalog_search.encoder import Encoder
from catalog_search.evaluation.metrics import ranks_from_scores
from catalog_search.images import decode_image
from catalog_search.model import embedding_dir, model_version, read_adapter
from catalog_search.training.evaluate import mrr_change, reciprocal

benchmark, images = Path("benchmark"), Path("data/abo/images/small")
adapter = read_adapter(Path("models/random/epoch-3"))
folder = embedding_dir(Path("artifacts"), benchmark, adapter)
base_folder = embedding_dir(Path("artifacts"), benchmark)
everything, gallery = load_manifest(benchmark), load_gallery(benchmark)
kept = np.array([row for row, p in enumerate(everything) if p.split == "validation"])
at = np.cumsum([0, *(len(g.photos) - 1 for g in gallery)])
other_rows = np.concatenate([np.arange(at[r], at[r + 1]) for r in kept])
owner = np.concatenate([np.full(at[r + 1] - at[r], n) for n, r in enumerate(kept)])
paths = [ref.path for r in kept for ref in gallery[r].photos[1:]]
many = np.isin(np.arange(len(kept)), owner)
target = np.arange(len(kept))
encoder = Encoder()


def embed(files):
    return encoder.images(decode_image((images / f).read_bytes()) for f in files)


def best_other(query, others):
    """Best score among the other photos of each product, -1 without any."""
    scores = np.full((len(query), len(kept)), -1.0, np.float32)
    present, starts = np.unique(owner, return_index=True)
    scores[:, present] = np.maximum.reduceat(query @ others.T, starts, axis=1)
    return scores


out = {}
others = np.load(folder / "gallery_other.npy")[other_rows]
encoder.set_models({model_version(adapter): adapter})
encoder.use(model_version(adapter))
sample = np.random.default_rng(0).choice(len(paths), 64, replace=False)
again = embed([paths[i] for i in sample])
out["stored_vectors_match_their_files_min_cosine"] = float((again * others[sample]).sum(1).min())

for name, where in (("tuned", folder), ("original", base_folder)):
    query = np.load(where / "query_image.npy")[kept]
    main = np.load(where / "gallery_image.npy")[kept]
    if name == "original":
        encoder.use("google/siglip2-base-patch16-224@75de2d55ec2d")
        others = embed(paths)
    to_main, to_other = query @ main.T, best_other(query, others)
    one = ranks_from_scores(to_main, target)
    all_photos = ranks_from_scores(np.maximum(to_main, to_other), target)
    only_other = ranks_from_scores(to_other[many], target[many])
    wrong = np.maximum(to_main, to_other).argmax(1) != target
    winner = np.maximum(to_main, to_other).argmax(1)
    lost = wrong & (one == 1)
    masked_main, masked_other = to_main.copy(), to_other.copy()
    masked_main[target, target] = masked_other[target, target] = -1
    out[name] = {
        "photo_mrr_main_only": round(float(reciprocal(one).mean()), 4),
        "photo_mrr_all_photos": round(float(reciprocal(all_photos).mean()), 4),
        "change": mrr_change(all_photos, one),
        "photo_mrr_other_photos_only": round(float(reciprocal(only_other).mean()), 4),
        "right_before_and_wrong_now": int(lost.sum()),
        "of_these_beaten_by_another_photo": int((to_other > to_main)[target, winner][lost].sum()),
        "median_cosine": {
            "own_main": round(float(np.median(np.diag(to_main))), 3),
            "own_best_other": round(float(np.median(np.diag(to_other)[many])), 3),
            "best_wrong_main": round(float(np.median(masked_main.max(1))), 3),
            "best_wrong_other": round(float(np.median(masked_other.max(1))), 3),
        },
    }
    np.savez(f"{sys.argv[2]}/{name}.npz", to_main=to_main, to_other=to_other)
    lost_rows = np.flatnonzero(lost)[:6]
    best = (query[lost_rows] @ others.T).argmax(1)
    print(
        name,
        [
            (everything[kept[r]].query_image.path, paths[b])
            for r, b in zip(lost_rows, best, strict=True)
        ],
    )
    print(json.dumps(out[name]), flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
print(out["stored_vectors_match_their_files_min_cosine"])
