# ADR 0003: Keep the Gemini workflow offline

Status: accepted, 2026-12-20. Based on `results/agent_validation.json` and `results/agent_test.json`.

## Decision

The workflow stays an offline evaluation tool. The search service does not call it.

## Evidence

200 difficult text queries from the test split, evaluated once, with four workflows running at a
time. The merge weight was committed in `c5a83b0` before the run. Brackets are 95% bootstrap intervals.

| System | Recall@1 | Recall@10 | MRR@100 |
| --- | --- | --- | --- |
| Search as served | 0.210 [0.150, 0.270] | 0.660 [0.595, 0.725] | 0.374 [0.321, 0.429] |
| Control: sizes and codes removed, no model | 0.220 [0.160, 0.280] | 0.660 [0.595, 0.725] | 0.380 [0.327, 0.434] |
| Gemini workflow, failures included | 0.305 [0.240, 0.365] | 0.715 [0.650, 0.770] | 0.454 [0.396, 0.508] |

| Operation | Search | Workflow |
| --- | --- | --- |
| p50 / p95 latency | 6.2 / 7.0 ms | 9.5 / 15.1 s |
| Failed and fell back to search | - | 118 of 200, 59% |

The gain in MRR is 0.080 [0.045, 0.112] over search and 0.074 [0.038, 0.106] over the control. 49
queries improved and 10 got worse.

Failures were exhausted quota (`_ResourceExhaustedError`) and the 15-second limit (`TimeoutError`).
The result file does not count them separately. On validation, about 10 minutes earlier, the same code failed on
4 of 100 queries and took 1.6 s at p50. So the failure rate depends on the model capacity available
at that moment, which this project does not control.

On the 82 queries that did complete, MRR went from 0.431 to 0.626. This is not an estimate for all
queries: capacity chose the subset, and its queries were easier for plain search too.

Reported tokens cost $0.032 for the run, or $0.40 per 1,000 completed calls. Calls that timed out
report no tokens and may still be billed, so the true cost can be higher.

## Reasons

1. Rewriting helps difficult queries, and removing sizes and codes does not explain the gain.
2. Even without failures, it adds over a second to a search that takes 7 ms.
3. In the only test run, more than half of the calls failed. The fallback kept the results usable,
   but users would wait up to 15 seconds for them.

## What was not done

The test was not repeated after the failures, because the protocol allows one run. Validation was
run twice: the first run had no control and fewer merge weights. The chosen weight, 0, is the end of
the tested range, so a completed rewrite replaces the original ranking.

## When to reconsider

Provisioned throughput, or rewrites computed ahead of time for frequent queries. Either needs a new
holdout, because this one has been used.
