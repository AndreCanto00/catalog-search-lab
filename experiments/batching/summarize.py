"""Join the load reports of one comparison into results.json.

usage: summarize.py RESULTS_JSON GROUP=REPORT.json[,REPORT.json...] ...

Reports of one group are repeated runs; their percentiles and rates are averaged.
"""

import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any


def summary(paths: list[Path]) -> dict[str, Any]:
    reports = [json.loads(path.read_text()) for path in paths]
    cells: dict[str, dict[str, list[float]]] = {}
    for report in reports:
        for run in report["load"]:
            cell = cells.setdefault(f"{run['modality']} x{run['concurrency']}", {})
            for key in ("p50_ms", "p95_ms", "throughput_rps", "errors"):
                cell.setdefault(key, []).append(run[key])
    model = {
        modality: {
            stage: round(
                mean(r["stages_at_concurrency_1"][modality][stage]["p50_ms"] for r in reports), 1
            )
            for stage in reports[0]["stages_at_concurrency_1"][modality]
            if stage.endswith("inference")
        }
        for modality in reports[0]["stages_at_concurrency_1"]
    }
    return {
        "runs": [report["measured_at"] for report in reports],
        "workload": reports[0]["workload"],
        "index_version": sorted({report["service"]["index_version"] for report in reports}),
        "load": {
            name: {
                key: (sum(values) if key == "errors" else round(mean(values), 1))
                for key, values in cell.items()
            }
            for name, cell in cells.items()
        },
        "model_p50_ms_at_concurrency_1": model,
        "mrr@10": reports[0]["mrr@10"],
        "resident_memory_mb": reports[0].get("resident_memory_mb"),
    }


if __name__ == "__main__":
    groups = dict(argument.split("=", 1) for argument in sys.argv[2:])
    result = {name: summary([Path(p) for p in paths.split(",")]) for name, paths in groups.items()}
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1) + "\n")
