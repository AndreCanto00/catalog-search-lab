"""Combine all speed runs and the quality check into results.json."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

folder = Path(sys.argv[1])
runs = defaultdict(list)
for line in (folder / "speed.jsonl").read_text().splitlines():
    run = json.loads(line)
    runs[run["runtime"]].append(run)
quality = json.loads((folder / "quality.json").read_text())
report = {
    "export": json.loads((folder / "export.json").read_text()),
    "environment": json.loads((folder / "environment.json").read_text()),
    "variants": {
        name: {
            "runs": len(group),
            "start_seconds": round(float(np.median([r["start_seconds"] for r in group])), 2),
            "memory_mb": round(float(np.median([r["memory_mb"] for r in group]))),
            "peak_memory_mb": max(r["peak_memory_mb"] for r in group),
            **{
                f"{kind}_ms": {
                    "p50": round(float(np.percentile(times, 50)), 1),
                    "p95": round(float(np.percentile(times, 95)), 1),
                    "p50_of_each_run": [round(float(np.median(r[f"{kind}_ms"])), 1) for r in group],
                }
                for kind in ("photo", "title")
                for times in [np.concatenate([r[f"{kind}_ms"] for r in group])]
            },
            "quality": quality.get(name),
        }
        for name, group in runs.items()
    },
}
Path(sys.argv[2]).write_text(json.dumps(report, indent=1) + "\n")
for name, v in report["variants"].items():
    print(name, {k: v[k] for k in v if k != "quality"})
