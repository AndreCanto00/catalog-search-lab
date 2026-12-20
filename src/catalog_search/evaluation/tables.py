"""Print the quality tables of docs/BENCHMARK.md from the files in results/."""

import json
from pathlib import Path
from typing import Any


def cell(metric: dict[str, Any]) -> str:
    low, high = metric["ci95"]
    return f"{metric['value']:.3f} [{low:.3f}, {high:.3f}]"


def main() -> None:
    baseline = json.loads(Path("results/baseline_test.json").read_text())["quality"]
    learned = json.loads(Path("results/learned_test.json").read_text())["quality"]
    systems = {
        "Baseline": baseline,
        "SigLIP 2 only, exact": learned["dense"],
        "Hybrid, exact": learned["hybrid"],
        "Hybrid, as served": learned["served"],
    }
    names = ("text", "image", "fusion", "text_multilingual", "fusion_incomplete")
    print("| Queries | System | Recall@1 | Recall@10 | MRR@100 |\n| --- | --- | --- | --- | --- |")
    for name in names:
        for system, quality in systems.items():
            summary = quality[name]["all"]
            label = f"{name} ({summary['queries']})"
            values = [cell(summary[m]) for m in ("recall@1", "recall@10", "mrr@100")]
            print(f"| {label} | {system} | {' | '.join(values)} |")
    print("\n| Slice, combined queries | Queries | Baseline MRR | Served MRR |")
    print("| --- | --- | --- | --- |")
    for name, summary in learned["served"]["fusion"]["slices"].items():
        before = cell(baseline["fusion"]["slices"][name]["mrr@100"])
        print(f"| {name} | {summary['queries']} | {before} | {cell(summary['mrr@100'])} |")


if __name__ == "__main__":
    main()
