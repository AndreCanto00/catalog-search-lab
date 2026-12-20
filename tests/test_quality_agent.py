import asyncio
import json

import pytest

pytest.importorskip("google.adk")

from google.adk.models import BaseLlm, LlmResponse
from google.genai import types
from pydantic import Field

from catalog_search.engine import Hit
from catalog_search.evaluation.run_agent import strip_codes
from catalog_search.quality_agent import MAX_REWRITES, improve, is_hard, merge


def hits(*ids, step=0.001):
    return [Hit(product, 1 - rank * step, 0, 0) for rank, product in enumerate(ids)]


CATALOG = {"mesa azul": hits("a", "b", "c"), "blue table": hits("c", "d"), "table": hits("c", "a")}


class FakeModel(BaseLlm):
    model: str = "fake"
    reply: str = ""
    delay: float = 0
    failure: bool = False
    requests: list = Field(default_factory=list)

    async def generate_content_async(self, llm_request, stream=False):
        self.requests.append(llm_request)
        await asyncio.sleep(self.delay)
        if self.failure:
            raise ConnectionError("secret endpoint detail")
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=self.reply)]),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=100, candidates_token_count=20, thoughts_token_count=5
            ),
        )


def run(model, text="mesa azul", calls=None, **options):
    async def retrieve(query):
        if calls is not None:
            calls.append(query)
        return CATALOG.get(query, [])

    settings = {"margin": 0.01, "original_weight": 1.0, **options}
    return asyncio.run(improve(text, retrieve, model, **settings))


def test_valid_output_merges_rankings_and_reports_evidence():
    model = FakeModel(reply=json.dumps({"queries": ["blue table", "table"]}), requests=[])
    calls = []
    report = run(model, calls=calls)
    assert report.outcome == "merged"
    assert report.ranking[0] == "c"
    assert calls == ["mesa azul", "blue table", "table"]
    assert [item.query for item in report.rewrites] == ["blue table", "table"]
    assert report.promoted == ["d"]
    assert (report.input_tokens, report.output_tokens) == (100, 25)
    assert len(model.requests) == 1


@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        "{}",
        '{"queries": []}',
        '{"queries": "table"}',
        json.dumps({"queries": ["q"] * (MAX_REWRITES + 1)}),
        '{"queries": ["table"], "ranking": ["z"]}',
    ],
)
def test_malformed_output_falls_back_to_the_original_ranking(reply):
    report = run(FakeModel(reply=reply))
    assert (report.outcome, report.ranking) == ("fallback", ["a", "b", "c"])
    assert report.failure == "malformed_output"


def test_model_error_and_timeout_fall_back():
    failed = run(FakeModel(failure=True))
    assert (failed.outcome, failed.ranking) == ("fallback", ["a", "b", "c"])
    assert "secret" not in failed.model_dump_json()
    slow = run(FakeModel(reply="{}", delay=5), timeout=0.05)
    assert (slow.outcome, slow.failure) == ("fallback", "TimeoutError")
    assert slow.seconds < 2


def test_confident_query_does_not_call_the_model():
    model = FakeModel(requests=[])
    assert run(model, margin=0.0001).outcome == "not_triggered"
    assert model.requests == []


def test_trigger_rule_and_merge_order():
    assert is_hard([], 0.1)
    assert is_hard(hits("a", "b"), 0.1)
    assert not is_hard(hits("a", "b", step=0.5), 0.1)
    assert merge(["a", "b"], [], 1) == ["a", "b"]
    assert merge(["a", "b"], [["b", "a"]], 1) == ["a", "b"]
    assert merge(["a", "b"], [["b"]], 100) == ["a", "b"]


def test_control_removes_codes_and_sizes():
    assert strip_codes("Men's Boots-9 UK (43 EU) Black [X1]") == "Men's UK Black"
    assert strip_codes("123 456") == "123 456"
