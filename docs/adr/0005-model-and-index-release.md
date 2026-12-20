# ADR 0005: One release for model, index and weights

Status: accepted, 2026-12-20. Implements the consequence of [ADR 0004](0004-fine-tuned-encoder.md).

## Problem

Vectors from two models cannot be compared. The model version was a constant in the code, so a new model needed a
new image and a new index in two steps. Between them, an instance that restarted had nothing valid to serve. A
rollback had the same gap. The release gate could not help with the choice either: its known queries were ones that the
candidate already answered, so it found damaged indexes but not worse models.

## Decision

1. **The adapter travels in the artifact.** The base model stays in the container image. An artifact holds the index,
   the fusion weights and, if the model is tuned, its 2.4 MB LoRA adapter. One content hash names them all.
2. **Each request names its model.** The encoder process keeps the base model and up to three adapters. It stores
   only the weights that an adapter changes. A request takes its index and model name from the same
   reference, so it cannot mix two releases.
3. **The server proves the pair before it switches.** It embeds one stored title and photo and compares them with the
   stored vectors. The limit is a cosine of 0.99999. CPU and GPU agree to 0.9999999, and across 10,000 titles the two
   models never came closer than 0.9998.
4. **The gate compares quality.** Each artifact holds 1,000 labeled validation products, embedded with its own model.
   `promote` ranks them with the candidate and with the active version, and refuses the candidate if any query type
   loses more than 0.01 MRR. It needs no model in memory.

## Evidence

`results/release.json`, real models, two clients that search without pause on an M4 Pro:

| Check | Result |
| --- | --- |
| Searches during one switch and one rollback | 1,796 |
| Failed searches | 0 |
| Answers that match neither release | 0. For 38 of the 40 queries the two releases answer differently, so a mix would show |
| Gate, then activation | 4.3 s |
| Activation to first use, rollback to first use | 2.2 s and 3.1 s, with polling every 5 s |
| Latency p50, p95, longest | 40 ms, 42 ms, 369 ms |
| Memory of the encoder process, before and after | 904 MB and 911 MB |
| Promote the original model over the tuned one | Refused: all four query types rank worse |

In a Linux container on 4 CPUs, loading the adapter took 41 ms and both stored vectors came back with a cosine of 1.0.

## Alternatives

- **One container image per model.** Cloud Run can move traffic between revisions. But image and active index would
  still change separately, each model adds 1.5 GB, and a rollback needs a cold start of about 30 s.
- **Two complete models in memory.** Simple, but it doubles the memory.
- **Shadow traffic.** It would test real queries. There is no real traffic here, so it would prove nothing.

## Limits

- A new base model, or a change other than LoRA, still needs a new image.
- The gate uses validation queries. They were also used to choose the tuned model, so its gain at the gate is not an
  unbiased estimate. That estimate is the [v2 test](../TRAINING.md#results-on-the-v2-test-split).
- The gate does not measure latency. An adapter cannot change it, but a larger index can.
- `rollback` skips the gate on purpose: in an incident it must always work.
- If the active artifact is damaged, or older than this format, `promote` says so and continues without comparison.
- Measured with one server process on a laptop. This version has not been deployed to the cloud.
