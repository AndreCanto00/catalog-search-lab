"""Score and choose the runs of docs/SHORTCUT_PLAN.md on v1 validation. No test split is read.

python -m catalog_search.training.shortcut score   # every trained run without a score
python -m catalog_search.training.shortcut choose  # writes choice.json; commit it
"""

import argparse
import json
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from catalog_search.data.abo import load_manifest
from catalog_search.data.gallery import load_gallery
from catalog_search.data.schema import ImageRef
from catalog_search.encoder import Encoder
from catalog_search.evaluation.harness import environment
from catalog_search.evaluation.metrics import Ranks, ranks_from_scores
from catalog_search.images import decode_image
from catalog_search.ranking import Weights
from catalog_search.training.evaluate import (
    QUERY_SETS,
    HeldOut,
    Vectors,
    embed_products,
    interval,
    mrr,
    reciprocal,
)
from catalog_search.training.final import PACKAGES, tuned_encoder
from catalog_search.training.train import STUDY

ORDER = ("random", "more_photos", "shot_negatives", "same_shot")
SEEDS = (0, 1, 2)
ALL_PHOTOS = "image_all_photos"  # the primary measure
ALLOWED_LOSS = 0.005

Reciprocal = npt.NDArray[np.float64]


def best_photo_scores(query: Vectors, main: Vectors, others: Sequence[Vectors]) -> Vectors:
    """Score of each product: its photo most similar to the query. `others` may be empty."""
    photos = [np.concatenate([m[None], more]) for m, more in zip(main, others, strict=True)]
    starts = np.cumsum([0, *(len(group) for group in photos)])[:-1]
    scores: Vectors = np.maximum.reduceat(query @ np.concatenate(photos).T, starts, axis=1)
    return scores


def score(
    encoder: Encoder, benchmark: Path, images: Path, weights: Weights
) -> tuple[dict[str, Any], dict[str, Ranks]]:
    """MRR with one photo per product for each query type, and for photos with all photos."""
    products = [p for p in load_manifest(benchmark) if p.split == "validation"]
    gallery = {entry.product_id: entry.photos[1:] for entry in load_gallery(benchmark)}
    more: list[tuple[ImageRef, ...]] = [gallery[p.product_id] for p in products]
    vectors = embed_products(encoder, products, images)
    ranks = HeldOut(products).ranks(vectors, weights)
    flat = encoder.images(
        decode_image((images / ref.path).read_bytes()) for refs in more for ref in refs
    )
    ends = np.cumsum([0, *(len(refs) for refs in more)])
    others = [flat[start:end] for start, end in pairwise(ends)]
    scores = best_photo_scores(vectors["query_image"], vectors["gallery_image"], others)
    ranks[ALL_PHOTOS] = ranks_from_scores(scores, np.arange(len(products)))
    values = {name: value for name, value in mrr(ranks).items() if name != "mean"}
    return {**values, "gap": round(values["image"] - values[ALL_PHOTOS], 4)}, ranks


def choose(ranks: dict[str, list[dict[str, Ranks]]]) -> dict[str, Any]:
    """Apply the rule of the plan. `ranks` holds, for each run, one entry per seed."""
    by_seed: dict[str, dict[str, list[Reciprocal]]] = {
        run: {name: [reciprocal(seed[name]) for seed in seeds] for name in seeds[0]}
        for run, seeds in ranks.items()
    }
    mean: dict[str, dict[str, Reciprocal]] = {
        run: {name: np.mean(values, axis=0) for name, values in sets.items()}
        for run, sets in by_seed.items()
    }

    def change(run: str, reference: str) -> dict[str, Any]:
        pairs = zip(by_seed[run][ALL_PHOTOS], by_seed[reference][ALL_PHOTOS], strict=True)
        return {
            **{n: interval(mean[run][n] - mean[reference][n]) for n in mean[run]},
            "all_photos_each_seed": [round(float((a - b).mean()), 4) for a, b in pairs],
        }

    allowed = [
        run
        for run in mean
        if all(
            float((mean[run][name] - mean["random"][name]).mean()) >= -ALLOWED_LOSS
            for name in QUERY_SETS
        )
    ]
    return {
        "chosen": max(allowed, key=lambda run: float(mean[run][ALL_PHOTOS].mean())),
        "allowed": allowed,
        "mrr": {
            run: {n: round(float(v.mean()), 4) for n, v in sets.items()}
            for run, sets in mean.items()
        },
        "change_from_random": {run: change(run, "random") for run in mean if run != "random"},
        "change_from_previous_run": {
            f"{run} - {before}": change(run, before) for before, run in pairwise(ranks)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["score", "choose"])
    parser.add_argument("--benchmark", type=Path, default=Path("benchmark"))
    parser.add_argument("--images", type=Path, default=Path("data/abo/images/small"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts") / STUDY)
    parser.add_argument("--results", type=Path, default=Path("results") / STUDY)
    parser.add_argument("--adapter", type=Path, help="score only this adapter; writes nothing")
    options = parser.parse_args()
    released = json.loads(Path("results/training/selection.json").read_text())
    weights = Weights(**released["weights"])
    if options.adapter:
        found, _ = score(tuned_encoder(options.adapter), options.benchmark, options.images, weights)
        print(json.dumps(found, indent=1))
        return
    names = {run: [f"{run}-seed{seed}" for seed in SEEDS] for run in ORDER}
    if options.step == "score":
        for name in (n for group in names.values() for n in group):
            path, saved = options.results / f"{name}.json", options.artifacts / name / "ranks.npz"
            if not path.exists() or saved.exists():
                continue
            encoder = tuned_encoder(options.artifacts / name / "epoch-3")
            found, ranks = score(encoder, options.benchmark, options.images, weights)
            result = json.loads(path.read_text())
            path.write_text(json.dumps({**result, "validation_mrr": found}, indent=1) + "\n")
            np.savez(saved, **ranks)  # type: ignore[arg-type]
            print(name, json.dumps(found), flush=True)
        return
    target = options.results / "choice.json"
    if target.exists():
        parser.error(f"{target} exists")
    everything = {}
    for run, group in names.items():
        everything[run] = [dict(np.load(options.artifacts / n / "ranks.npz")) for n in group]
    choice = {**choose(everything), "seeds": SEEDS, "environment": environment(PACKAGES)}
    target.write_text(json.dumps(choice, indent=1) + "\n")
    print(json.dumps(choice, indent=1))


if __name__ == "__main__":
    main()
