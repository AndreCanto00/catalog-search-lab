"""Agreement of the two readers on the validation pairs.

usage: uv run python experiments/same_product/agreement.py OWNER_LABELS.json
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ITEM = {"exact": True, "version": True, "different": False}
pairs = [p for p in json.loads((HERE / "pairs.json").read_text()) if p["split"] == "validation"]
claude = json.loads((HERE / "claude_labels.json").read_text())
owner = json.loads(Path(sys.argv[1]).read_text())
numbers = [str(p["number"]) for p in pairs]
missing = [n for n in numbers if n not in owner]
if missing:
    sys.exit(f"{len(missing)} pairs have no label yet: {', '.join(missing)}")


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    agreed = (a == b).mean()
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((agreed - chance) / (1 - chance))


clear = [n for n in numbers if "unclear" not in (claude[n], owner[n])]
a, b = (np.array([ITEM[x[n]] for n in clear]) for x in (claude, owner))
rng = np.random.default_rng(0)
draws = [rng.integers(0, len(a), len(a)) for _ in range(2_000)]
low, high = np.nanpercentile([kappa(a[d], b[d]) for d in draws], [2.5, 97.5])
report = {
    "pairs": len(numbers),
    "clear_for_both": len(clear),
    "same_answer_item_or_not": round(float((a == b).mean()), 4),
    "kappa_item_or_not": [round(float(x), 4) for x in (kappa(a, b), low, high)],
    "usable_kappa_at_least_0.70": bool(kappa(a, b) >= 0.70),
    "labels_claude_owner": {
        f"{x} / {y}": n for (x, y), n in Counter((claude[n], owner[n]) for n in numbers).items()
    },
    "disagreements": [int(n) for n, x, y in zip(clear, a, b, strict=True) if x != y],
}
(HERE / "agreement.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report, indent=1))
