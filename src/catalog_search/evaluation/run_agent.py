"""Compare the Gemini + ADK workflow with plain retrieval on the frozen difficult queries.

Validation chooses the weight of the original ranking from recorded rewrites. Test uses that
weight. Set GOOGLE_GENAI_USE_VERTEXAI, GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION first.
"""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np

from catalog_search.data.abo import load_manifest
from catalog_search.data.queries import check_integrity, load_queries
from catalog_search.encoder_process import EncoderProcess
from catalog_search.engine import Hit
from catalog_search.evaluation.hard_queries import split_engine
from catalog_search.evaluation.harness import environment, percentiles
from catalog_search.evaluation.metrics import BOOTSTRAP_SAMPLES, DEPTH, rank_of, report
from catalog_search.quality_agent import MAX_MODEL_CALLS, MAX_REWRITES, Report, improve, merge

WEIGHTS = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
CONCURRENCY = 4


def reciprocal(ranks: np.ndarray) -> np.ndarray:
    values: np.ndarray = np.divide(1.0, ranks, out=np.zeros(len(ranks)), where=ranks > 0)
    return values


def paired_difference(before: np.ndarray, after: np.ndarray) -> dict[str, Any]:
    """Mean per-query difference with a 95% bootstrap interval over queries."""
    delta = after - before
    generator = np.random.default_rng(0)
    means = [
        delta[generator.integers(0, len(delta), len(delta))].mean()
        for _ in range(BOOTSTRAP_SAMPLES)
    ]
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(delta.mean()), 4),
        "ci95": [round(float(low), 4), round(float(high), 4)],
    }


async def run(options: argparse.Namespace) -> None:
    benchmark = Path("benchmark")
    frozen = json.loads((benchmark / "hard_queries.json").read_text())
    products = load_manifest(benchmark)
    all_queries = load_queries(benchmark)
    check_integrity(products, all_queries)
    wanted = set(frozen[options.split]["query_ids"])
    queries = [q for q in all_queries if q.query_id in wanted]
    if {q.split for q in queries} != {options.split} or len(queries) != len(wanted):
        raise ValueError("The holdout does not belong to the requested split")
    engine = split_engine(options.split, products, Path("artifacts"), benchmark)
    encoder = EncoderProcess()
    if not encoder.wait_ready(120):
        raise RuntimeError("The encoder did not start")

    def search(text: str) -> list[Hit]:
        encoding = encoder.encode(text, None, max_pixels=1, timeout=30)
        return engine.search(text, encoding.text, None, DEPTH)

    async def retrieve(text: str) -> list[Hit]:
        return await asyncio.to_thread(search, text)

    weight = 1.0
    if options.split == "test":
        validation = json.loads(options.weight_from.read_text())
        if validation["model"] != options.model:
            raise ValueError("The weight was tuned for another model")
        weight = validation["original_weight"]

    plain_seconds = []
    for query in queries:  # alone, so that the latency has no queueing in it
        start = asyncio.get_running_loop().time()
        await retrieve(query.text or "")
        plain_seconds.append(asyncio.get_running_loop().time() - start)

    slots = asyncio.Semaphore(CONCURRENCY)

    async def one(text: str) -> Report:
        async with slots:
            return await improve(
                text, retrieve, options.model, margin=frozen["margin"], original_weight=weight
            )

    reports = await asyncio.gather(*(one(q.text or "") for q in queries))
    tuning = {}
    rankings = [r.ranking for r in reports]
    if options.split == "validation":
        originals = {q.query_id: [h.product_id for h in search(q.text or "")] for q in queries}
        rewritten = {
            q.query_id: [[h.product_id for h in search(e.query)] for e in r.rewrites]
            for q, r in zip(queries, reports, strict=True)
        }
        merged = {
            w: [merge(originals[q.query_id], rewritten[q.query_id], w) for q in queries]
            for w in WEIGHTS
        }
        for w, lists in merged.items():
            found = [rank_of(x, q.product_id) for x, q in zip(lists, queries, strict=True)]
            tuning[w] = round(float(reciprocal(np.array(found)).mean()), 4)
        weight = max(WEIGHTS, key=lambda w: tuning[w])
        rankings = merged[weight]
    baseline = [[h.product_id for h in search(q.text or "")] for q in queries]
    encoder.close()

    before = np.array([rank_of(x, q.product_id) for x, q in zip(baseline, queries, strict=True)])
    after = np.array([rank_of(x, q.product_id) for x, q in zip(rankings, queries, strict=True)])
    called = [r for r in reports if r.outcome != "not_triggered"]
    tokens = (sum(r.input_tokens for r in reports), sum(r.output_tokens for r in reports))
    cost = (tokens[0] * options.input_price + tokens[1] * options.output_price) / 1e6
    failures = [r.failure for r in reports if r.failure]
    result = {
        "split": options.split,
        "model": options.model,
        "limits": {"model_calls": MAX_MODEL_CALLS, "rewrites": MAX_REWRITES},
        "margin": frozen["margin"],
        "original_weight": weight,
        "mrr_by_original_weight": tuning,
        "baseline": report(queries, before),
        "workflow": report(queries, after),
        "difference": {
            "mrr@100": paired_difference(reciprocal(before), reciprocal(after)),
            "recall@1": paired_difference((before == 1).astype(float), (after == 1).astype(float)),
            "recall@10": paired_difference(
                ((before > 0) & (before <= 10)).astype(float),
                ((after > 0) & (after <= 10)).astype(float),
            ),
            "queries_better": int((reciprocal(after) > reciprocal(before)).sum()),
            "queries_worse": int((reciprocal(after) < reciprocal(before)).sum()),
        },
        "latency": {
            "baseline": percentiles(plain_seconds),
            "workflow": percentiles([r.seconds for r in called]),
            "workflow_concurrency": CONCURRENCY,
        },
        "failures": {
            "count": len(failures),
            "rate": len(failures) / len(reports),
            "types": sorted(set(failures)),
        },
        "cost": {
            "input_tokens": tokens[0],
            "output_tokens_with_thinking": tokens[1],
            "usd_per_million": [options.input_price, options.output_price],
            "usd_total": round(cost, 5),
            "usd_per_1000_calls": round(1000 * cost / max(1, len(called)), 4),
        },
        "queries": [
            {
                "query_id": q.query_id,
                "rank_before": int(b),
                "rank_after": int(a),
                "outcome": r.outcome,
                "rewrites": [e.query for e in r.rewrites],
            }
            for q, r, b, a in zip(queries, reports, before, after, strict=True)
        ],
        "environment": environment(("google-adk", "google-genai", "faiss-cpu")),
    }
    options.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("queries", "environment")}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--input-price", type=float, required=True, help="USD per million tokens")
    parser.add_argument("--output-price", type=float, required=True, help="USD per million tokens")
    parser.add_argument("--weight-from", type=Path, help="validation result; required for test")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if (options.split == "test") != (options.weight_from is not None):
        parser.error("--weight-from is required for test and not allowed for validation")
    asyncio.run(run(options))


if __name__ == "__main__":
    main()
