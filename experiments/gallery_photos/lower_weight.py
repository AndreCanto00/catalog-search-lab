"""Exploratory, after the plan: let other photos count less than the main photo.

The setting is chosen on one half of the validation queries and measured on the other half.
"""

import json
import sys
from pathlib import Path

import numpy as np

from catalog_search.evaluation.metrics import ranks_from_scores
from catalog_search.training.evaluate import mrr_change, reciprocal

out = {}
for name in ("tuned", "original"):
    with np.load(f"{sys.argv[2]}/{name}.npz") as saved:
        main, other = saved["to_main"], saved["to_other"]
    other = np.where(other < 0, main, other)  # no other photo: the main photo counts twice
    target = np.arange(len(main))
    first = np.random.default_rng(0).permutation(len(main)) < len(main) // 2
    one = ranks_from_scores(main, target)
    rules = {f"max(main, other - {d})": np.maximum(main, other - d) for d in (0.02, 0.05, 0.1)}
    rules |= {
        f"{1 - b:.1f} main + {b} other": (1 - b) * main + b * other for b in (0.1, 0.2, 0.3, 0.5)
    }
    ranks = {rule: ranks_from_scores(scores, target) for rule, scores in rules.items()}
    mrr = {r: round(float(reciprocal(v[first]).mean()), 4) for r, v in ranks.items()}
    best = max(mrr, key=lambda rule: mrr[rule])
    out[name] = {
        "main_only_first_half": round(float(reciprocal(one[first]).mean()), 4),
        "first_half": mrr,
        "chosen": best,
        "change_on_second_half": mrr_change(ranks[best][~first], one[~first]),
    }
    print(name, json.dumps(out[name]))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
