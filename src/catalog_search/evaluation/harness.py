"""Latency, throughput, memory and environment measurement."""

import os
import platform
import resource
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from typing import Any

import numpy as np


def environment(packages: Sequence[str] = ("numpy", "pillow")) -> dict[str, Any]:
    def command(*arguments: str) -> str:
        result = subprocess.run(arguments, capture_output=True, text=True, check=False)  # noqa: S603
        return result.stdout.strip()

    if sys.platform == "darwin":
        processor = command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string")
        memory = int(command("/usr/sbin/sysctl", "-n", "hw.memsize"))
    else:
        with open("/proc/cpuinfo") as lines:
            processor = next((x.split(":")[1].strip() for x in lines if "model name" in x), "")
        with open("/proc/meminfo") as lines:
            memory = int(lines.readline().split()[1]) * 1024
    return {
        "processor": processor or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "memory_gb": round(memory / 2**30, 1),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in packages},
        "git_commit": command("git", "rev-parse", "HEAD"),
        "git_dirty": bool(command("git", "status", "--porcelain", "--", "src", "uv.lock")),
    }


def peak_memory_mb() -> float:
    """Peak resident memory of this process since it started."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (2**20 if sys.platform == "darwin" else 2**10), 1)


def percentiles(seconds: Sequence[float]) -> dict[str, float]:
    p50, p95 = np.percentile(seconds, [50, 95])
    return {"p50_ms": round(p50 * 1000, 3), "p95_ms": round(p95 * 1000, 3)}


def load_test[T](
    call: Callable[[T], object], requests: Sequence[T], concurrency: int, warmup: int = 10
) -> dict[str, Any]:
    """Closed-loop load: each of `concurrency` workers sends its next request after a reply."""
    for request in requests[:warmup]:
        call(request)

    def timed(request: T) -> tuple[float, bool]:
        start = time.perf_counter()
        try:
            call(request)
        except Exception:
            return time.perf_counter() - start, False
        return time.perf_counter() - start, True

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        outcomes = list(pool.map(timed, requests))
    elapsed = time.perf_counter() - start
    return {
        "requests": len(requests),
        "concurrency": concurrency,
        **percentiles([seconds for seconds, _ in outcomes]),
        "throughput_rps": round(len(requests) / elapsed, 1),
        "errors": sum(not ok for _, ok in outcomes),
    }
