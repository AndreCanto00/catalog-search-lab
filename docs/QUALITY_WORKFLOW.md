# Gemini and ADK quality workflow

State: measured once on the test holdout. [ADR 0003](adr/0003-quality-workflow.md) has the results and
the decision to keep it offline. It is not connected to the search service.

## Contract

| Item | Value |
| --- | --- |
| Input | One text query of at most 500 characters |
| Trigger | No result, or a gap under 0.00531 between the two best scores (see `benchmark/hard_queries.json`) |
| Model call | At most 1, `gemini-3.8-flash`, temperature 0, at most 1,024 output tokens |
| Model output | `{"queries": [...]}` with 1 to 3 strings; anything else is rejected |
| Retrieval | At most 3 extra searches, run by this code and not by the model |
| Merge | Weighted reciprocal rank fusion; validation chooses the weight of the original ranking |
| Report | Original and rewritten queries, top products for each, promoted products, tokens, time |
| Time limit | 15 seconds |
| Fallback | Timeout, API error or malformed output returns the original ranking |

The model gets no tools, so text in a product title cannot make it search, change the index or
select a product. ADK runs the rewriting agent, its session and the call limit. The parent agent is
a small `BaseAgent`, because ADK 2 marks `SequentialAgent` as deprecated.

## Holdout

The trigger flags the 25% of validation text queries with the smallest score gap. It uses no labels,
but it does find hard queries: recall@1 on test is 0.218 for flagged queries and 0.715 for the rest.
`benchmark/hard_queries.json` freezes 200 flagged test queries and 100 flagged validation queries,
chosen by a seeded hash. Validation is for the prompt and the merge weight. Test is for one final run.

## Run the measurement

The test holdout has been used. Running it again reproduces the method; it is not new evidence.

This sends product titles to Vertex AI in the dedicated project and costs under $1.

```bash
export GOOGLE_GENAI_USE_VERTEXAI=true GOOGLE_CLOUD_PROJECT=... GOOGLE_CLOUD_LOCATION=eu
uv run --group agent python -m catalog_search.evaluation.run_agent --split validation \
  --input-price 0.825 --output-price 4.125 --output results/agent_validation.json
uv run --group agent python -m catalog_search.evaluation.run_agent --split test \
  --weight-from results/agent_validation.json \
  --input-price 0.825 --output-price 4.125 --output results/agent_test.json
```
