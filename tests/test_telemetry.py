from collections import Counter

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from pydantic import ValidationError

from catalog_search import telemetry
from catalog_search.config import Settings
from catalog_search.encoder_process import Models, Query, _encode
from catalog_search.evaluation.run_monitoring import alerts


def test_export_needs_a_project_and_a_region():
    with pytest.raises(ValidationError, match="gcp_region"):
        Settings(telemetry_export=True, gcp_project="p")


def test_histogram_buckets_separate_fast_from_slow_requests():
    reader = InMemoryMetricReader()
    histogram = (
        MeterProvider([reader])
        .get_meter("test")
        .create_histogram("x", unit="s", explicit_bucket_boundaries_advisory=telemetry.BUCKETS)
    )
    histogram.record(0.008)
    histogram.record(0.7)
    point = reader.get_metrics_data().resource_metrics[0].scope_metrics[0].metrics[0].data
    counts = point.data_points[0].bucket_counts
    assert sorted(counts)[-2:] == [1, 1]


def test_encoder_reports_when_each_stage_started(monkeypatch):
    class Fake:
        def text_inputs(self, texts):
            return texts

        def run_text(self, inputs):
            return [[1.0]]

    monkeypatch.setattr("catalog_search.encoder_process._models", Models(None), raising=False)
    monkeypatch.setattr(Models, "use", lambda self, version: Fake())
    (result,) = _encode([Query("lamp", None, 1)], "any")
    assert result.started_ns["text_preprocess"] <= result.started_ns["text_inference"]
    assert set(result.started_ns) == set(result.seconds)


def test_alert_rules_need_a_large_change():
    normal = Counter({("text", "en", False): 95, ("text", "en", True): 5})
    assert alerts(normal, normal) == []
    assert alerts(Counter({**normal, ("image", "none", True): 15}), normal) == ["weak_results"]
    other = Counter({("text", "en", False): 80, ("text", "hi", False): 20})
    assert alerts(other, normal) == ["language"]
