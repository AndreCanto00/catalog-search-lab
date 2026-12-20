# ADR 0001: Prototype audit and keep/refactor/replace decisions

Status: accepted, 2026-12-20

## Evidence

Python 3.11, Pillow 12.3.0, Apple M4 Pro. The two existing unit tests pass. The CLI build and
search commands work on the five-record fixture. Findings marked *observed* were reproduced by
running the code; findings marked *by inspection* were not.

## Findings, most severe first

| # | Finding | Basis |
| --- | --- | --- |
| 1 | A snapshot is loaded without checking its content against its hash. A hand-written `deadbeefdeadbeef.json` was served with HTTP 200. | observed |
| 2 | A 164 KB PNG of 13,000 x 13,000 pixels passes the 1 MB limit and raises peak memory to 843 MB. Size is limited in bytes, not in pixels. | observed |
| 3 | A JSON body of `[]` or `{"text": 5}` raises `AttributeError`. The client gets a closed connection, not a 4xx response. | observed |
| 4 | A missing `CURRENT` file breaks every request, although a valid index is already in memory. | observed |
| 5 | `build` always activates its result. There is no validation gate between build and activation, and no rollback command. | by inspection |
| 6 | One lock covers reload, image decode and scoring, so requests run one at a time. Without that lock, `SearchIndex.reload` would expose new `idf` with old `docs`. | by inspection |
| 7 | Type errors leak interpreter text, such as `'<=' not supported between instances of 'int' and 'str'`. `"limit": true` is accepted as 1. | observed |
| 8 | Document weights and norms are recomputed for each query in pure Python. | by inspection |
| 9 | The histogram has a high floor: pure red against pure blue scores 0.33, because two of three channels agree on empty values. Averaging this with TF-IDF cosine mixes uncalibrated scales. | observed |
| 10 | There is no readiness endpoint, request ID, model version, socket timeout or telemetry. | by inspection |

## Decisions

| Component | Decision | Reason |
| --- | --- | --- |
| Content-addressed immutable snapshot, single activation reference | Keep the idea, replace the code | Correct invariant. It needs checksum validation, a build/activate split and a multi-file artifact. |
| `tokenize`, TF-IDF, RGB histogram | Refactor | Useful, explainable baselines. Vectorize and precompute them. |
| Score fusion by plain average | Replace | See finding 9. Choose fusion on validation data. |
| `http.server` API | Replace with FastAPI | Typed validation and stable errors address findings 3, 7 and 10. |
| `CURRENT` file | Replace with a PostgreSQL registry | Required by the specification; gives transactional activation and history. |
| Toy catalog | Keep for smoke tests only | It is not a benchmark. |

The prototype code stays until its replacement lands, so each change can be reviewed on its own.
