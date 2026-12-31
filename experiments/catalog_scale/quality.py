"""Ranking quality of the validation queries in catalogs of growing size, with exact scoring.

usage: uv run python experiments/catalog_scale/quality.py
"""

import json
from collections import Counter

import numpy as np
from catalog import HERE, MODEL, QUERY_SETS, SIZES, WEIGHTS, descriptions, gallery, queries, types

from catalog_search.baselines import LexicalIndex
from catalog_search.evaluation.harness import environment
from catalog_search.evaluation.metrics import ranks_from_scores, summarize
from catalog_search.training.evaluate import mrr_change

CHUNK = 250
ranks: dict[tuple[str, str, int], np.ndarray] = {}
first: dict[str, list[int]] = {}
for size in SIZES:
    lexical = LexicalIndex(descriptions[:size])
    for name in QUERY_SETS:
        rows, vectors, texts = queries(name)
        found: dict[str, list[np.ndarray]] = {"vectors": [], "served": []}
        winners: list[int] = []
        for at in range(0, len(rows), CHUNK):
            part = slice(at, at + CHUNK)
            scores = vectors[part] @ gallery[:size].T
            found["vectors"].append(ranks_from_scores(scores, rows[part]))
            if name != "image":
                scores += WEIGHTS.lexical * np.stack([lexical.scores(t) for t in texts[part]])
            found["served"].append(ranks_from_scores(scores, rows[part]))
            winners += scores.argmax(axis=1).tolist()
        for system, parts in found.items():
            ranks[system, name, size] = np.concatenate(parts)
        first[f"{name}-{size}"] = winners
    print(size, {n: summarize(ranks["served", n, size])["mrr@100"]["value"] for n in QUERY_SETS})

report = {
    "model": MODEL,
    "weights": vars(WEIGHTS),
    "split": "validation",
    "sizes": SIZES,
    "quality": {
        system: {
            name: {
                size: {
                    **summarize(ranks[system, name, size]),
                    "mrr_change_from_10000": mrr_change(
                        ranks[system, name, size], ranks[system, name, SIZES[0]]
                    ),
                }
                for size in SIZES
            }
            for name in QUERY_SETS
        }
        for system in ("served", "vectors")
    },
    # Searches that were right with 10,000 products and are wrong now, by type of the new winner.
    "new_errors_at_full_size": {
        name: {
            "searches": int(
                (
                    (ranks["served", name, SIZES[0]] == 1) & (ranks["served", name, SIZES[-1]] != 1)
                ).sum()
            ),
            "winner_types": Counter(
                types[w]
                for w, a, b in zip(
                    first[f"{name}-{SIZES[-1]}"],
                    ranks["served", name, SIZES[0]],
                    ranks["served", name, SIZES[-1]],
                    strict=True,
                )
                if a == 1 and b != 1
            ).most_common(8),
        }
        for name in QUERY_SETS
    },
    "environment": environment(("numpy",)),
}
(HERE / "quality.json").write_text(json.dumps(report, indent=1) + "\n")
np.savez(
    "artifacts/catalog_scale/ranks.npz",
    **{f"{s}-{n}-{z}": r for (s, n, z), r in ranks.items()},
    **{f"first-{k}": np.array(v) for k, v in first.items()},
)
