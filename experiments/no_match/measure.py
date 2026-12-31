"""Accept or refuse the first product, from its score and its lead over the second.

usage: uv run python experiments/no_match/measure.py
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "catalog_scale"))
from catalog import MODEL, QUERY_SETS, SIZES, WEIGHTS, descriptions, gallery, queries

from catalog_search.baselines import LexicalIndex
from catalog_search.evaluation.harness import environment

HERE = Path(__file__).parent
TARGET = 0.95
SAMPLES = 1_000
CHUNK = 250
SIGNALS = ("score", "gap", "both")
Array = np.ndarray


def leaders(name: str, size: int, lexical: LexicalIndex) -> dict[str, Array]:
    """First product, its score and its lead, with the right product present and hidden."""
    rows, vectors, texts = queries(name)
    tops, values = [], []
    for at in range(0, len(rows), CHUNK):
        part = slice(at, at + CHUNK)
        scores = vectors[part] @ gallery[:size].T
        if name != "image":
            scores += WEIGHTS.lexical * np.stack([lexical.scores(t) for t in texts[part]])
        some = np.argpartition(-scores, 3, axis=1)[:, :3]
        kept = np.take_along_axis(scores, some, axis=1)
        order = np.argsort(-kept, axis=1)
        tops.append(np.take_along_axis(some, order, axis=1))
        values.append(np.take_along_axis(kept, order, axis=1))
    top, value = np.concatenate(tops), np.concatenate(values)
    out = {"rows": rows, "present_first": top[:, 0], "present_score": value[:, 0]}
    out["present_gap"] = value[:, 0] - value[:, 1]
    others = np.argsort(top == rows[:, None], axis=1, kind="stable")[:, :2]  # without the right one
    left = np.take_along_axis(value, others, axis=1)
    out["absent_first"] = np.take_along_axis(top, others, axis=1)[:, 0]
    out["absent_score"], out["absent_gap"] = left[:, 0], left[:, 0] - left[:, 1]
    return out


def finite(value: Any) -> Any:
    """JSON has no NaN or infinity: nothing was accepted, so there is no value."""
    if isinstance(value, dict):
        return {key: finite(v) for key, v in value.items()}
    if isinstance(value, list):
        return [finite(v) for v in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def fit(features: Array, labels: Array) -> tuple[Array, Array, Array]:
    """Logistic regression by Newton's method, on standardized features."""
    mean, spread = features.mean(axis=0), features.std(axis=0)
    x = np.column_stack([np.ones(len(features)), (features - mean) / spread])
    w = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-(x @ w)))
        hessian = (x * (p * (1 - p))[:, None]).T @ x + 1e-6 * np.eye(len(w))
        step = np.linalg.solve(hessian, x.T @ (labels - p) - 1e-6 * w)
        w += step
    return mean, spread, w


def signal(name: str, score: Array, gap: Array, model: tuple[Array, Array, Array]) -> Array:
    if name != "both":
        return score if name == "score" else gap
    mean, spread, w = model
    both: Array = w[0] + ((np.column_stack([score, gap]) - mean) / spread) @ w[1:]
    return both


def choose(present: Array, right: Array, absent: Array) -> float:
    """Lowest limit from which precision stays at TARGET or above; it accepts the most."""
    value = np.concatenate([present, absent])
    good = np.concatenate([right, np.zeros(len(absent), bool)])
    order = np.argsort(-value, kind="stable")
    precision = np.cumsum(good[order]) / np.arange(1, len(value) + 1)
    enough = np.flatnonzero(precision >= TARGET)
    return float(value[order][enough[-1]]) if len(enough) else float("inf")


def rates(accepted: Array, right: Array, accepted_absent: Array) -> dict[str, float]:
    hits, wrong, false = (
        (accepted & right).mean(),
        (accepted & ~right).mean(),
        accepted_absent.mean(),
    )

    def precision(missing: float) -> float:
        total = (1 - missing) * (hits + wrong) + missing * false
        return float((1 - missing) * hits / total) if total else float("nan")

    return {
        "precision": precision(0.5),
        "precision_if_10_percent_missing": precision(0.1),
        "recall": float(hits),
        "rejected": float(1 - false),
    }


def with_intervals(accepted: Array, right: Array, absent: Array) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(right), len(right)) for _ in range(SAMPLES)]
    samples = [rates(accepted[d], right[d], absent[d]) for d in draws]
    return {
        key: [
            round(value, 4),
            *(round(float(np.nanpercentile([s[key] for s in samples], q)), 4) for q in (2.5, 97.5)),
        ]
        for key, value in rates(accepted, right, absent).items()
    }


out: dict[str, Any] = {}
limits: dict[tuple[str, str, int], float] = {}
models: dict[tuple[str, int], Any] = {}
saved: dict[str, Array] = {}
for size in (SIZES[0], SIZES[-1]):
    lexical = LexicalIndex(descriptions[:size])
    for name in QUERY_SETS:
        d = leaders(name, size, lexical)
        first_half = np.random.default_rng(0).permutation(len(d["rows"])) < len(d["rows"]) // 2
        right = d["present_first"] == d["rows"]
        a, b = first_half, ~first_half
        features = np.concatenate(
            [np.column_stack([d[f"{c}_score"], d[f"{c}_gap"]])[a] for c in ("present", "absent")]
        )
        models[name, size] = fit(
            features, np.concatenate([right[a], np.zeros(a.sum())]).astype(float)
        )
        entry: dict[str, Any] = {"right_first_without_a_limit": round(float(right[b].mean()), 4)}
        accepted: dict[str, Array] = {}
        for kind in SIGNALS:
            present, absent = (
                signal(kind, d[f"{c}_score"], d[f"{c}_gap"], models[name, size])
                for c in ("present", "absent")
            )
            limit = limits[kind, name, size] = choose(present[a], right[a], absent[a])
            accepted[kind] = present[b] >= limit
            entry[kind] = {
                "limit": round(limit, 4),
                **with_intervals(accepted[kind], right[b], absent[b] >= limit),
            }
            saved[f"{kind}-{name}-{size}"] = np.flatnonzero(b)[absent[b] >= limit]
            if size != SIZES[0]:
                old = limits[kind, name, SIZES[0]]
                present, absent = (
                    signal(kind, d[f"{c}_score"], d[f"{c}_gap"], models[name, SIZES[0]])
                    for c in ("present", "absent")
                )
                entry[kind]["with_the_limit_of_10000"] = with_intervals(
                    present[b] >= old, right[b], absent[b] >= old
                )
        change = (accepted["both"] & right[b]).astype(float) - (accepted["score"] & right[b])
        rng = np.random.default_rng(0)
        means = [change[rng.integers(0, len(change), len(change))].mean() for _ in range(SAMPLES)]
        entry["recall_of_both_minus_score"] = [
            round(float(v), 4) for v in (change.mean(), *np.percentile(means, [2.5, 97.5]))
        ]
        out.setdefault(str(size), {})[name] = entry
        saved[f"first-{name}-{size}"], saved[f"rows-{name}"] = d["absent_first"], d["rows"]
        print(size, name, json.dumps(entry), flush=True)

report = {
    "model": MODEL,
    "split": "validation, chosen on one half and measured on the other",
    "precision_target": TARGET,
    "results": out,
    "environment": environment(("numpy",)),
}
(HERE / "results.json").write_text(json.dumps(finite(report), indent=1, allow_nan=False) + "\n")
np.savez("artifacts/catalog_scale/no_match.npz", **saved)
