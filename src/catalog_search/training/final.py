"""Choose a tuned model on validation, then compare it once with the served model on v2 test.

python -m catalog_search.training.final select   # writes selection.json; commit it
python -m catalog_search.training.final test     # opens the v2 test split; refuses a second run
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from peft import PeftModel

from catalog_search.data.abo import load_manifest
from catalog_search.data.schema import Product
from catalog_search.encoder import Encoder
from catalog_search.evaluation.harness import environment
from catalog_search.evaluation.metrics import report
from catalog_search.ranking import Weights
from catalog_search.training.evaluate import HeldOut, embed_products, mrr, mrr_change
from catalog_search.training.train import SERVED

IMAGE_WEIGHTS = [round(w, 1) for w in np.arange(0.1, 1.0, 0.1)]
LEXICAL_WEIGHTS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
ALLOWED_LOSS = 0.005
PACKAGES = ("numpy", "torch", "transformers", "peft")


def tuned_encoder(adapter: Path, device: str | None = None) -> Encoder:
    """The original model with the learned change added to its weights."""
    encoder = Encoder(device)
    encoder.model = PeftModel.from_pretrained(encoder.model, str(adapter)).merge_and_unload().eval()
    return encoder


def best_epoch(results: Path) -> dict[str, Any]:
    """Highest mean validation MRR over all runs; on a tie, the first run in name order."""
    epochs = [
        {"run": path.stem, "epoch": epoch["epoch"], "validation_mrr": epoch["validation_mrr"]}
        for path in sorted(results.glob("*.json"))
        if path.stem not in ("selection", "test")
        for epoch in json.loads(path.read_text())["history"]
    ]
    return max(epochs, key=lambda item: item["validation_mrr"]["mean"])


def select(products: list[Product], images: Path, adapters: Path, results: Path) -> dict[str, Any]:
    chosen = best_epoch(results)
    held_out = HeldOut(products)
    base = held_out.ranks(embed_products(Encoder(), products, images), SERVED)
    encoder = tuned_encoder(adapters / chosen["run"] / f"epoch-{chosen['epoch']}")
    vectors = embed_products(encoder, products, images)
    # As for the served model: the weights that maximize MRR for photo and title together.
    grid = {
        (w, x): mrr(held_out.ranks(vectors, Weights(w, x)))["fusion"]
        for w in IMAGE_WEIGHTS
        for x in LEXICAL_WEIGHTS
    }
    weights = Weights(*max(grid, key=lambda key: grid[key]))
    return {
        **chosen,
        "weights": vars(weights),
        "served_model_validation_mrr": mrr(base),
        "validation_mrr_with_new_weights": mrr(held_out.ranks(vectors, weights)),
        "environment": environment(PACKAGES),
    }


def test(
    products: list[Product], images: Path, adapters: Path, selection: dict[str, Any]
) -> dict[str, Any]:
    held_out = HeldOut(products)
    tuned = tuned_encoder(adapters / selection["run"] / f"epoch-{selection['epoch']}")
    ranks = {
        "served": held_out.ranks(embed_products(Encoder(), products, images), SERVED),
        "tuned": held_out.ranks(
            embed_products(tuned, products, images), Weights(**selection["weights"])
        ),
    }
    change = {
        name: mrr_change(ranks["tuned"][name], ranks["served"][name]) for name in held_out.queries
    }
    slices = {
        name: mrr_change(ranks["tuned"]["fusion"][chosen], ranks["served"]["fusion"][chosen])
        for name in sorted({s for q in held_out.queries["fusion"] for s in q.slices})
        for chosen in [np.array([name in q.slices for q in held_out.queries["fusion"]])]
    }
    return {
        "split": "v2 test",
        "products": len(products),
        "selection": {key: selection[key] for key in ("run", "epoch", "weights")},
        "quality": {
            system: {name: report(held_out.queries[name], r) for name, r in sets.items()}
            for system, sets in ranks.items()
        },
        "mrr_change": change,
        "mrr_change_photo_and_title_by_slice": slices,
        "rule": {
            "lookalike_interval_above_zero": slices["lookalike"][1] > 0,
            "no_query_set_loses_too_much": min(c[0] for c in change.values()) >= -ALLOWED_LOSS,
        },
        "environment": environment(PACKAGES),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["select", "test"])
    parser.add_argument("--benchmark", type=Path, default=Path("benchmark"))
    parser.add_argument("--images", type=Path, default=Path("data/abo/images/small"))
    parser.add_argument("--adapters", type=Path, default=Path("artifacts/training"))
    parser.add_argument("--results", type=Path, default=Path("results/training"))
    options = parser.parse_args()
    target = options.results / ("selection.json" if options.step == "select" else "test.json")
    if options.step == "select":
        products = [p for p in load_manifest(options.benchmark) if p.split == "validation"]
        result = select(products, options.images, options.adapters, options.results)
    else:
        if target.exists():
            parser.error(f"{target} exists: the test split is for one run")
        products = [p for p in load_manifest(options.benchmark / "v2") if p.split == "test"]
        selection = json.loads((options.results / "selection.json").read_text())
        result = test(products, options.images, options.adapters, selection)
    target.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "quality"}, indent=1))


if __name__ == "__main__":
    main()
