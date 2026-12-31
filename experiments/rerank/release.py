"""Release the re-ranker to a running service: gate, switch, searches and rollback.

usage: uv run python experiments/rerank/release.py     About 2 minutes. Uses a private database.
"""

import base64
import contextlib
import io
import json
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pgserver
import psycopg
from fastapi.testclient import TestClient
from pydantic import SecretStr

from catalog_search.app import create_app
from catalog_search.artifacts import load_artifact
from catalog_search.cli import build, promote
from catalog_search.config import Settings
from catalog_search.data.abo import load_manifest
from catalog_search.evaluation.harness import environment, percentiles
from catalog_search.registry import Registry, migrate

HERE, IMAGES = Path(__file__).parent, Path("data/abo/images/small")
RERANKER = Path("models/reranker/reranker.safetensors")


def main() -> None:
    settings = Settings(refresh_seconds=0.5)
    options = (settings, Path("benchmark"), Path("results/training/selection.json"), None)
    model = (Path("models/random/epoch-3"), Path("artifacts/exported-int8"))
    plain, reranked = build(*options, *model), build(*options, *model, RERANKER)
    held = [p for p in load_manifest(Path("benchmark")) if p.split == "validation"][-120:]
    bodies = [
        {
            "text": p.title[:200],
            "image_base64": base64.b64encode((IMAGES / p.query_image.path).read_bytes()).decode(),
        }
        for p in held
    ]
    report: dict[str, object] = {"plain": plain, "reranked": reranked}
    folder = tempfile.mkdtemp(prefix="cs-rr-")
    server = pgserver.get_server(folder, cleanup_mode="delete")
    try:
        url = server.get_uri()
        with psycopg.connect(url) as connection:
            migrate(connection)
        registry = Registry(url)
        promote(settings, registry, plain)
        app = create_app(settings.model_copy(update={"database_url": SecretStr(url)}))
        with TestClient(app) as client:

            def wait(version: str) -> None:
                limit = time.monotonic() + 90
                while client.get("/readyz").json()["index_version"] != version:
                    assert time.monotonic() < limit, "the version was not activated"
                    time.sleep(0.1)

            def run() -> dict[str, object]:
                places, steps, total = [], [], []
                for product, body in zip(held, bodies, strict=True):
                    begin = time.perf_counter()
                    answer = client.post("/v1/search", json=body)
                    total.append(time.perf_counter() - begin)
                    assert answer.status_code == 200, answer.text
                    results = answer.json()["results"]
                    places.append(
                        [r["product_id"] for r in results].index(product.product_id)
                        if product.product_id in [r["product_id"] for r in results]
                        else -1
                    )
                    timing = dict(
                        p.split(";dur=") for p in answer.headers["Server-Timing"].split(", ")
                    )
                    steps.append(float(timing.get("rerank", 0)) / 1000)
                    assert (results[0]["components"]["rerank"] is None) == ("rerank" not in timing)
                return {
                    "recall_at_1": round(float(np.mean(np.array(places) == 0)), 4),
                    "rerank_step": percentiles(steps[5:]),
                    "request": percentiles(total[5:]),
                }

            wait(plain)
            report["before"] = run()
            statuses, stop = [], threading.Event()

            def keep_searching() -> None:
                while not stop.is_set():
                    statuses.append(client.post("/v1/search", json=bodies[0]).status_code)

            thread = threading.Thread(target=keep_searching)
            thread.start()
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                promote(settings, registry, reranked)
            report["gate"] = printed.getvalue().splitlines()
            wait(reranked)
            time.sleep(1)
            stop.set()
            thread.join()
            report["searches_during_switch"] = len(statuses)
            report["failed_during_switch"] = sum(s != 200 for s in statuses)
            report["after"] = run()
            text = client.post("/v1/search", json={"text": held[0].title[:200]}).json()
            assert all(r["components"]["rerank"] is None for r in text["results"])
            assert registry.rollback() == plain
            wait(plain)
            report["after_rollback"] = run()
        registry.close()
    finally:
        server.cleanup()
    size = [
        sum(f.stat().st_size for f in Path(f"artifacts/index-{v}").iterdir())
        for v in (plain, reranked)
    ]
    assert load_artifact(settings.artifact_dir, reranked).reranker is not None
    report["added_bytes"] = size[1] - size[0]
    report["environment"] = environment(("numpy", "onnxruntime"))
    (HERE / "release.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
