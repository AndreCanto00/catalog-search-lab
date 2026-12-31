"""Simulate changes of the queries and check whether the exported metrics show them.

There is no real traffic in this project. Queries are validation products that the release did not
use to set its limits. Each search runs on the real model and index, and the decision uses only
numbers that the metrics contain. The rules are the ones in docs/RUNBOOK.md.
"""

import argparse
import io
import json
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from PIL import Image, ImageEnhance, ImageFilter

from catalog_search import telemetry
from catalog_search.artifacts import Artifact, build_artifact, load_artifact
from catalog_search.config import Settings
from catalog_search.data.abo import load_manifest
from catalog_search.data.schema import Product
from catalog_search.encoder_process import EncoderProcess
from catalog_search.engine import Engine
from catalog_search.evaluation.harness import environment
from catalog_search.registry import Registry
from catalog_search.service import SearchService

SEARCHES = 600  # for each scenario
WINDOW = 200
WEAK_SHARE = 0.10  # twice the share that a release has on its own queries
LANGUAGE_CHANGE = 0.15  # in the share of one language among searches with text
MIXTURES = (0.0, 0.25, 0.5, 1.0)  # part of the window that has changed
SAMPLES = 2_000

Seen = tuple[str, str, bool]  # modality, language, weak: the labels of one counted search


@dataclass(frozen=True)
class Request:
    text: str | None
    photo: bytes | None


def language_shares(searches: Counter[Seen]) -> dict[str, float]:
    texts: Counter[str] = Counter()
    for (_, language, _), count in searches.items():
        if language != "none":
            texts[language] += count
    return {language: count / texts.total() for language, count in texts.items()}


def alerts(window: Counter[Seen], before: Counter[Seen]) -> list[str]:
    """The alert rules, on counts that both windows exported."""
    found = []
    if sum(n for (_, _, weak), n in window.items() if weak) > WEAK_SHARE * window.total():
        found.append("weak_results")
    new, old = language_shares(window), language_shares(before)
    if any(abs(new.get(x, 0) - old.get(x, 0)) > LANGUAGE_CHANGE for x in new | old):
        found.append("language")
    return found


def bad_camera(photo: bytes) -> bytes:
    """A dark and blurred version of a photo."""
    image = Image.open(io.BytesIO(photo)).convert("RGB")
    image = ImageEnhance.Brightness(image.filter(ImageFilter.GaussianBlur(4))).enhance(0.35)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=60)
    return out.getvalue()


def without(artifact: Artifact, removed: set[str], root: Path) -> Engine:
    """The same release without some products. It keeps its limits, because only queries change."""
    original = Engine(artifact)
    kept = [row for row, item in enumerate(artifact.items) if item.product_id not in removed]
    version = build_artifact(
        root,
        [artifact.items[row] for row in kept],
        original.gallery[kept],
        original.weights,
        artifact.metadata.dataset_sha256,
        original.gallery[:1],
        [],
        artifact.evaluation,
        artifact.adapter,
    )
    engine = Engine(load_artifact(root, version))
    engine.weak_below, engine.reranker = original.weak_below, original.reranker
    return engine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="artifact to search")
    parser.add_argument("--output", type=Path, default=Path("results/monitoring.json"))
    options = parser.parse_args()

    settings = Settings()
    artifact = load_artifact(settings.artifact_dir, options.version)
    assert artifact.evaluation is not None  # noqa: S101 - needed for the limits
    known = set(artifact.evaluation.product_ids.tolist())
    validation = [
        p
        for p in load_manifest(Path("benchmark"))
        if p.split == "validation" and p.product_id not in known
    ]
    rng = np.random.default_rng(0)
    images = settings.data_dir / "abo/images/small"

    def traffic(
        products: Sequence[Product],
        text: Callable[[Product], str] = lambda p: p.title,
        camera: Callable[[bytes], bytes] = lambda photo: photo,
    ) -> list[Request]:
        """40% text, 30% photo, 30% both."""
        out = []
        for row in rng.choice(len(products), SEARCHES, replace=False):
            product, kind = products[row], rng.random()
            photo = camera((images / product.query_image.path).read_bytes())
            out.append(
                Request(text(product) if kind < 0.7 else None, photo if kind >= 0.4 else None)
            )
        return out

    encoder = EncoderProcess(settings.model_device)
    service = SearchService(settings, cast(Registry, None), encoder)
    encoder.wait_ready(110)
    encoder.add_model(artifact.metadata.model_version, artifact.adapter)

    def run(engine: Engine, requests: list[Request]) -> tuple[Counter[Seen], list[Seen]]:
        """Search, then read the counts back from the metrics. Also return each search's labels."""
        reader = InMemoryMetricReader()
        meter = MeterProvider([reader]).get_meter("simulation")
        telemetry.result_count = meter.create_counter("count")
        service.engine = engine
        labels = []
        for number, request in enumerate(requests):
            with telemetry.observe_search(str(number)) as record:
                record.modality = (
                    "fusion"
                    if request.text and request.photo
                    else "text"
                    if request.text
                    else "image"
                )
                service.search(request.text, request.photo, 10, record)
                record.status, record.outcome = 200, "ok"
            labels.append((record.modality, record.language, bool(record.weak)))
        data = reader.get_metrics_data()
        assert data is not None  # noqa: S101
        points = data.resource_metrics[0].scope_metrics[0].metrics[0].data.data_points
        exported: Counter[Seen] = Counter()
        for p in points:
            at = cast(dict[str, str], p.attributes)
            exported[at["modality"], at["language"], at["weak"] == "true"] += int(
                getattr(p, "value")  # noqa: B009 - the SDK types this as any kind of point
            )
        return exported, labels

    start = time.perf_counter()
    telemetry.logger.disabled = True
    engine = Engine(artifact)
    other = [p for p in validation if p.title_other]
    with tempfile.TemporaryDirectory() as folder:
        smaller = without(artifact, {p.product_id for p in validation}, Path(folder))
    scenarios: dict[str, tuple[Engine, list[Request]]] = {
        "no_change": (engine, traffic(validation)),
        "other_languages": (engine, traffic(other, text=lambda p: p.title_other or "")),
        "products_not_in_catalog": (smaller, traffic(validation)),
        "dark_blurred_photos": (engine, traffic(validation, camera=bad_camera)),
    }
    before, _ = run(engine, traffic(validation))  # an earlier normal period
    runs = {name: run(*scenario) for name, scenario in scenarios.items()}
    encoder.close()

    normal = runs["no_change"][1]
    result: dict[str, Any] = {}
    for name, (exported, labels) in runs.items():
        share = {}
        for kind in ("text", "image", "fusion"):
            group = {k: n for k, n in exported.items() if k[0] == kind}
            share[kind] = round(sum(n for k, n in group.items() if k[2]) / sum(group.values()), 3)
        detected = {}
        for part in MIXTURES if name != "no_change" else (0.0,):
            changed = round(part * WINDOW)
            hits: Counter[str] = Counter()
            for _ in range(SAMPLES):
                rows = [labels[i] for i in rng.integers(0, len(labels), changed)]
                rows += [normal[i] for i in rng.integers(0, len(normal), WINDOW - changed)]
                found = alerts(Counter(rows), before)
                hits.update([*found, *(["any"] if found else [])])
            detected[f"{part:.0%}"] = {
                rule: round(hits[rule] / SAMPLES, 3) for rule in ("weak_results", "language", "any")
            }
        result[name] = {
            "searches": exported.total(),
            "weak_share": share
            | {"all": round(sum(n for k, n in exported.items() if k[2]) / exported.total(), 3)},
            "languages": {
                k: round(v, 3)
                for k, v in sorted(language_shares(exported).items(), key=lambda x: -x[1])
            },
            "alerts": alerts(exported, before),
            f"alert_rate_in_windows_of_{WINDOW}": detected,
        }
    output = {
        "note": "Simulated. There is no real traffic.",
        "index_version": artifact.version,
        "model": artifact.metadata.model_version,
        "limits": {k: round(v, 4) for k, v in engine.weak_below.items()},
        "rules": {"weak_share_above": WEAK_SHARE, "language_share_change_above": LANGUAGE_CHANGE},
        "scenarios": result,
        "seconds": round(time.perf_counter() - start, 1),
        "environment": environment(),
    }
    options.output.write_text(json.dumps(output, indent=1) + "\n")
    for name, summary in result.items():
        print(name, json.dumps(summary))
    print(output["seconds"], "s")


if __name__ == "__main__":
    main()
