"""Load-test a running service over HTTP with real benchmark queries."""

import argparse
import base64
import json
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from catalog_search.data.queries import load_queries
from catalog_search.evaluation.harness import environment, load_test, percentiles


def resident_mb(port: int) -> dict[str, float]:
    """Resident memory of the server process and of its children, such as the encoder."""

    def run(*command: str) -> list[str]:
        return subprocess.run(command, capture_output=True, text=True, check=False).stdout.split()  # noqa: S603

    found = run("/usr/sbin/lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN")
    if not found:
        return {}
    children = run("/usr/bin/pgrep", "-P", found[0])
    sizes = {
        pid: int(run("/bin/ps", "-o", "rss=", "-p", pid)[0]) / 1024 for pid in found + children
    }
    return {
        "server": round(sizes[found[0]], 1),
        "children": round(sum(sizes[pid] for pid in children), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--images", type=Path, default=Path("data/abo/images/small"))
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--token", help="bearer token for a private service")
    parser.add_argument("--workload", default="local")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    headers = {"Authorization": f"Bearer {options.token}"} if options.token else {}
    client = httpx.Client(
        base_url=options.url,
        headers=headers,
        timeout=60,
        limits=httpx.Limits(max_connections=max(options.concurrency)),
    )
    ready = client.get("/readyz").raise_for_status().json()
    queries = [q for q in load_queries(Path("benchmark")) if q.split == "validation"]
    runs, stages = [], {}
    rank_lists: dict[str, list[int]] = {}
    for name in ("text", "image", "fusion"):
        bodies: list[dict[str, Any]] = []
        for query in [q for q in queries if q.query_set == name][: options.requests]:
            body: dict[str, Any] = {"top_k": 10}
            if query.text:
                body["text"] = query.text[:500]
            if query.image_path:
                data = (options.images / query.image_path).read_bytes()
                body["image_base64"] = base64.b64encode(data).decode()
            bodies.append(body)
        expected = [q.product_id for q in queries if q.query_set == name][: options.requests]
        right = {id(body): product for body, product in zip(bodies, expected, strict=True)}
        for concurrency in options.concurrency:
            ranks: dict[int, int] = {}
            timings: defaultdict[str, list[float]] = defaultdict(list)
            statuses: defaultdict[int, int] = defaultdict(int)
            lock = threading.Lock()

            def call(
                body: dict[str, Any],
                timings: dict[str, list[float]] = timings,
                statuses: dict[int, int] = statuses,
                lock: threading.Lock = lock,
                right: dict[int, str] = right,
                ranks: dict[int, int] = ranks,
            ) -> None:
                response = client.post("/v1/search", json=body)
                found = [r["product_id"] for r in response.json().get("results", [])]
                product = right[id(body)]
                ranks[id(body)] = found.index(product) + 1 if product in found else 0
                with lock:
                    statuses[response.status_code] += 1
                    for part in response.headers.get("server-timing", "").split(", "):
                        if ";dur=" in part:
                            stage, value = part.split(";dur=")
                            timings[stage].append(float(value) / 1000)
                response.raise_for_status()

            result = load_test(call, bodies, concurrency)
            runs.append({"modality": name, **result, "statuses": dict(statuses)})
            if concurrency == options.concurrency[0]:
                rank_lists[name] = [ranks[id(body)] for body in bodies]  # 0: not in the top 10
            print(runs[-1], flush=True)
            if concurrency == 1:
                stages[name] = {
                    stage: {**percentiles(v), "mean_ms": round(float(np.mean(v)) * 1000, 3)}
                    for stage, v in timings.items()
                }
    port = httpx.URL(options.url).port
    report = {
        "workload": options.workload,
        "service": ready,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "load": runs,
        "stages_at_concurrency_1": stages,
        "mrr@10": {
            name: round(float(np.mean([1 / r if r else 0 for r in ranks])), 4)
            for name, ranks in rank_lists.items()
        },
        "ranks": rank_lists,
        "resident_memory_mb": resident_mb(port) if port else None,
        "client_environment": environment(("httpx",)),
    }
    options.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(stages, indent=1))


if __name__ == "__main__":
    main()
