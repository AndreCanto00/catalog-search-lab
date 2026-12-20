"""Release drill with the real models: switch the running service and roll it back under load.

Every answer during the drill must equal the answer that one of the two releases gives alone.
"""

import argparse
import base64
import json
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import pgserver
import psycopg
import uvicorn
from pydantic import SecretStr

from catalog_search.app import create_app
from catalog_search.artifacts import InvalidArtifactError, load_artifact
from catalog_search.cli import build, promote
from catalog_search.config import Settings
from catalog_search.data.queries import load_queries
from catalog_search.evaluation.harness import environment, percentiles
from catalog_search.evaluation.run_load import resident_mb
from catalog_search.registry import Registry, migrate
from catalog_search.release import compare

BENCHMARK = Path("benchmark")
ORIGINAL = (Path("results/learned_validation.json"), None)
TUNED = (Path("results/training/selection.json"), Path("models/random/epoch-3"))
CLIENTS = 2
QUERIES = 40
STEADY_SECONDS = 8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument("--output", type=Path, default=Path("results/release.json"))
    options = parser.parse_args()
    settings = Settings()
    original, tuned = (
        build(settings, BENCHMARK, weights, adapter_folder=adapter)
        for weights, adapter in (ORIGINAL, TUNED)
    )
    images = settings.data_dir / "abo/images/small"
    bodies = [
        {
            "text": query.text,
            "image_base64": base64.b64encode((images / query.image_path).read_bytes()).decode(),
        }
        for query in load_queries(BENCHMARK)
        if query.split == "validation" and query.query_set == "fusion" and query.image_path
    ][:QUERIES]

    with tempfile.TemporaryDirectory() as folder:
        database = pgserver.get_server(folder)  # type: ignore[attr-defined]
        url = database.get_uri()
        with psycopg.connect(url) as connection:
            migrate(connection)
        registry = Registry(url)
        promote(settings, registry, original)
        app = create_app(settings.model_copy(update={"database_url": SecretStr(url)}))
        server = uvicorn.Server(uvicorn.Config(app, port=options.port, log_level="warning"))
        thread = threading.Thread(target=server.run)
        thread.start()
        client = httpx.Client(base_url=f"http://127.0.0.1:{options.port}", timeout=60)

        def wait_for(version: str) -> float:
            start = time.perf_counter()
            while time.perf_counter() - start < 120:
                try:
                    if client.get("/readyz").json()["index_version"] == version:
                        return time.perf_counter() - start
                except httpx.TransportError:
                    pass
                time.sleep(0.05)
            raise RuntimeError(f"{version} was not served in time")

        def ask(number: int) -> tuple[int, dict[str, Any]]:
            response = client.post("/v1/search", json=bodies[number])
            return response.status_code, response.json()

        def answers() -> list[list[str]]:
            return [[r["product_id"] for r in ask(n)[1]["results"]] for n in range(len(bodies))]

        calls: list[tuple[float, float, int, int, dict[str, Any]]] = []
        stop = threading.Event()

        def read(offset: int) -> None:
            number = offset
            while not stop.is_set():
                start = time.perf_counter()
                status, data = ask(number % len(bodies))
                calls.append((start, time.perf_counter(), number % len(bodies), status, data))
                number += 1

        events: dict[str, float | str] = {}
        try:
            wait_for(original)
            alone = {original: answers()}
            memory = {"original": resident_mb(options.port)}
            readers = [threading.Thread(target=read, args=(n * 7,)) for n in range(CLIENTS)]
            for reader in readers:
                reader.start()
            time.sleep(STEADY_SECONDS)
            start = time.perf_counter()
            promote(settings, registry, tuned)
            events["gate_and_activation_seconds"] = round(time.perf_counter() - start, 2)
            events["activation_to_served_seconds"] = round(wait_for(tuned), 2)
            time.sleep(STEADY_SECONDS)
            try:
                promote(settings, registry, original)
                raise RuntimeError("The gate accepted a release that ranks worse")
            except InvalidArtifactError as refusal:
                events["promote_original_again"] = str(refusal)
            registry.rollback()
            events["rollback_to_served_seconds"] = round(wait_for(original), 2)
            time.sleep(STEADY_SECONDS)
            stop.set()
            for reader in readers:
                reader.join()
            memory["both_models"] = resident_mb(options.port)
            promote(settings, registry, tuned)
            wait_for(tuned)
            alone[tuned] = answers()
        finally:
            stop.set()
            server.should_exit = True
            thread.join()
            registry.close()
            database.cleanup()

    good = [call for call in calls if call[3] == 200]
    mixed = [
        n
        for _, _, n, _, data in good
        if [r["product_id"] for r in data["results"]] != alone[data["index_version"]][n]
    ]
    served = {v: sum(data["index_version"] == v for *_, data in good) for v in (original, tuned)}
    gate = compare(
        load_artifact(settings.artifact_dir, tuned), load_artifact(settings.artifact_dir, original)
    )
    report = {
        "original": original,
        "tuned": tuned,
        "clients": CLIENTS,
        "requests": len(calls),
        "failed_requests": len(calls) - len(good),
        "answers_that_match_neither_release": len(mixed),
        "answers_by_release": served,
        "queries_with_different_answers": sum(
            a != b for a, b in zip(alone[original], alone[tuned], strict=True)
        ),
        "latency": {
            **percentiles([end - start for start, end, *_ in calls]),
            "max_ms": round(max(end - start for start, end, *_ in calls) * 1000, 1),
        },
        "events": events,
        "gate": {name: asdict(change) for name, change in gate.items()},
        "resident_memory_mb": memory,
        "environment": environment(("torch", "faiss-cpu", "uvicorn")),
    }
    options.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
