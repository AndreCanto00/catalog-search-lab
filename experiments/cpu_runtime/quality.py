"""Ranking loss of each variant, with the release gate and the index of the full-precision model."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from catalog_search.artifacts import load_artifact
from catalog_search.release import ALLOWED_LOSS, compare

artifact = load_artifact(Path("artifacts"), "c255989271ecefdf")
folder = Path(sys.argv[1])
stored = np.load(folder / "reference.npz")
out = {}
for path in sorted(folder.glob("vectors-*.npz")):
    made = np.load(path)
    rows = len(made["photo"])
    out[path.stem.removeprefix("vectors-")] = entry = {
        "queries": rows,
        "cosine_to_stored": {
            k: {"lowest": round(float(c.min()), 6), "median": round(float(np.median(c)), 6)}
            for k in made
            for c in [(made[k] * stored[k][:rows]).sum(1)]
        },
    }
    if rows < len(stored["photo"]):
        continue  # full precision: the cosine already shows that nothing changed
    changed = replace(
        artifact,
        evaluation=replace(
            artifact.evaluation,
            photo_vectors=made["photo"],
            title_vectors=made["title"],
            title_other_vectors=made["other"],
        ),
    )
    changes = compare(changed, artifact)
    entry["mrr"] = {
        k: {"full": round(c.active, 4), "variant": round(c.candidate, 4)}
        for k, c in changes.items()
    }
    entry["passes_gate"] = all(c.candidate >= c.active - ALLOWED_LOSS for c in changes.values())
print(json.dumps(out, indent=1))
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
