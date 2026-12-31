"""Choose limits and the model on the first half of validation, and measure on the second.

usage: uv run python experiments/verifier/evaluate.py
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

HERE, DATA = Path(__file__).parent, Path("artifacts/verifier")
TARGET, SAMPLES = 0.95, 2_000
Array = np.ndarray

s = dict(np.load(DATA / "searches.npz"))
count = int(s["train"])
top, rows, same = s["top"][count:], s["rows"][count:], s["same"][count:]
own = top == rows[:, None]
first_half = np.random.default_rng(0).permutation(len(rows)) < len(rows) // 2  # as in no_match
a, b = first_half, ~first_half


def best(values: Array, hidden: Array) -> tuple[Array, Array]:
    """Place and value of the best of the first 10 candidates that are not hidden."""
    open_ = ~hidden & ((~hidden).cumsum(1) <= 10)
    masked = np.where(open_, values, -np.inf)
    assert np.isfinite(masked.max(1)).all()
    place = masked.argmax(1)
    return place, masked[np.arange(len(place)), place]


def choose(present: Array, right: Array, absent: Array) -> float:
    """Lowest limit from which precision stays at TARGET or above; it accepts the most."""
    value = np.concatenate([present, absent])
    good = np.concatenate([right, np.zeros(len(absent), bool)])
    order = np.argsort(-value, kind="stable")
    precision = np.cumsum(good[order]) / np.arange(1, len(value) + 1)
    enough = np.flatnonzero(precision >= TARGET)
    return float(value[order][enough[-1]]) if len(enough) else float("inf")


def rates(accepted: Array, right: Array, absent: Array) -> dict[str, float]:
    hits, wrong, false = (accepted & right).mean(), (accepted & ~right).mean(), absent.mean()
    total = hits + wrong + false
    often = 0.9 * (hits + wrong) + 0.1 * false
    return {
        "precision": float(hits / total) if total else float("nan"),
        "precision_if_10_percent_missing": float(0.9 * hits / often) if often else float("nan"),
        "recall": float(hits),
        "rejected": float(1 - false),
    }


def with_intervals(accepted: Array, right: Array, absent: Array) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(right), len(right)) for _ in range(SAMPLES)]
    samples = [rates(accepted[d], right[d], absent[d]) for d in draws]
    out = {}
    for key, value in rates(accepted, right, absent).items():
        spread = np.array([x[key] for x in samples])
        low, high = np.nanpercentile(spread, [2.5, 97.5]) if np.isfinite(value) else (value, value)
        out[key] = [round(float(x), 4) if np.isfinite(x) else None for x in (value, low, high)]
    return out


def area(good: Array, bad: Array) -> float:
    ordered = np.sort(bad)
    sides = [np.searchsorted(ordered, good, side) for side in ("left", "right")]
    return round(float(np.mean(sides) / len(bad)), 4)


def measure(values: Array, labels: str) -> tuple[dict[str, Any], dict[str, Array]]:
    joined = labels == "joined"
    place, present = best(values, np.zeros_like(own))
    chosen = np.arange(len(rows)), place
    right = own[chosen] | same[chosen] if joined else own[chosen]
    other, absent = best(values, own | same if joined else own)
    limit = choose(present[a], right[a], absent[a])
    first = {
        "recall_on_first_half": round(float((right & (present >= limit))[a].mean()), 4),
        "limit": round(limit, 4) if np.isfinite(limit) else None,
    }
    result = {
        **first,
        **with_intervals(present[b] >= limit, right[b], absent[b] >= limit),
        "right_first_without_a_limit": round(float(right[b].mean()), 4),
        "area_under_curve": area(present[b][right[b]], absent[b]),
    }
    detail = {
        "right": right, "present": present, "absent": absent, "place": place, "other": other,
        "limit": np.array(limit),
    }  # fmt: skip
    return result, detail


def table(name: str, logits: Array | None) -> Array:
    if logits is None:
        return s["score"][count:]
    stored = np.load(DATA / f"{name}.npz")
    values = np.full(top.shape, -np.inf)
    values[stored["query"] - count, stored["place"]] = logits
    return values


results: dict[str, Any] = {}
details: dict[str, dict[str, Array]] = {}
for name in ("score", "pooled", "patches"):
    logits = None if name == "score" else np.load(DATA / f"{name}.npz")["logits"]
    average = None if logits is None else (1 / (1 + np.exp(-logits))).mean(0)
    results[name] = {}
    for labels in ("joined", "strict"):
        results[name][labels], detail = measure(table(name, average), labels)
        details[f"{name}-{labels}"] = detail
        if logits is not None:
            results[name][labels]["each_seed"] = [
                {
                    key: value
                    for key, value in measure(table(name, one), labels)[0].items()
                    if key in ("precision", "recall", "area_under_curve")
                }
                for one in logits
            ]
        print(name, labels, json.dumps(results[name][labels]), flush=True)

chosen = max(("pooled", "patches"), key=lambda n: results[n]["joined"]["recall_on_first_half"])
final = results[chosen]["joined"]
changes = {}
for name in ("pooled", "patches"):
    change = (
        details[f"{name}-joined"]["right"][b].astype(float) - details["score-joined"]["right"][b]
    )
    rng = np.random.default_rng(0)
    means = [change[rng.integers(0, len(change), len(change))].mean() for _ in range(SAMPLES)]
    changes[name] = [
        round(float(x), 4) for x in (change.mean(), *np.percentile(means, [2.5, 97.5]))
    ]
report = {
    "split": "v1 validation; chosen on one half and measured on the other",
    "searches_in_second_half": int(b.sum()),
    "results": results,
    "chosen_on_first_half": chosen,
    "right_first_change_from_search": changes,
    "rule": {
        "precision_low_at_least_0.90": bool((final["precision"][1] or 0) >= 0.90),
        "recall_at_least_0.50": final["recall"][0] >= 0.50,
    },
}
(HERE / "results.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=1))
np.savez(
    DATA / "decisions.npz",
    second_half=b,
    **{f"{k}-{n}": v for k, d in details.items() for n, v in d.items()},
)
