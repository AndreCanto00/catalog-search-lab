# Atomic implementation plan

This is the authoritative task list for Claude. Execute in order unless a task is explicitly independent. Mark each checkbox only after its acceptance check passes. Record command, result, commit and blockers in `PROGRESS.md`. Keep work local; private GCP tests are authorized under `CLAUDE_HANDOFF.md`.

## M0 — Audit and establish engineering baseline

- [x] **M0.1** Inventory current files and run existing tests and CLI smoke command. **Accept:** actual outputs and limitations recorded.
- [x] **M0.2** Review the prototype for correctness, concurrency, error handling and security. **Accept:** issues ranked with keep/refactor/replace decisions in ADR 0001.
- [x] **M0.3** Establish package layout, dependency lock, format/lint/type-check commands and a single local setup command. **Accept:** clean checkout setup works.
- [x] **M0.4** Add CI that runs deterministic unit tests and static checks without cloud secrets. **Accept:** workflow and local equivalents pass.
- [x] **M0.5** Define configuration schema and separate local, test and cloud settings. **Accept:** invalid settings fail early; no secrets in Git.

## M1 — Data contract and reproducible benchmark

- [x] **M1.1** Review ABO's current distribution terms and record attribution and allowed artifact handling. **Accept:** source and license documented.
- [x] **M1.2** Write a deterministic, resumable downloader for a bounded ABO subset with hashes and a size limit. **Accept:** repeated runs produce the same manifest; interrupted run resumes.
- [x] **M1.3** Normalize product IDs, titles, images and missing fields into a typed schema. **Accept:** schema validation and rejected-record report.
- [x] **M1.4** Create product-disjoint train/validation/test splits and distinct query/gallery views within each split. **Accept:** automated leakage and positive-coverage checks pass.
- [x] **M1.5** Generate fixed text→image, image→image and fusion query sets. **Accept:** counts and relevance labels saved with protocol version.
- [x] **M1.6** Implement Recall@1/10 and MRR plus per-slice reporting. **Accept:** metric tests on hand-calculated rankings pass.
- [x] **M1.7** Implement latency, throughput, memory, build-time and artifact-size harness. **Accept:** output records hardware, concurrency and full request timing.
- [x] **M1.8** Run existing baselines on the frozen validation protocol. **Accept:** machine-readable results and honest caveats committed; no test-set tuning.

## M2 — Learned multimodal retrieval

- [x] **M2.1** Select one licensed SigLIP or CLIP checkpoint and document model card, preprocessing, dimension, inference requirements and rationale. **Accept:** ADR 0002.
- [x] **M2.2** Implement reproducible batched text/image embedding extraction with PyTorch/Hugging Face. **Accept:** shape, normalization, deterministic ordering and corrupt-image tests.
- [x] **M2.3** Build an exact vector-search reference and validate IDs and scores. **Accept:** known-neighbor tests and baseline report.
- [x] **M2.4** Add a FAISS index with documented index type and parameters. **Accept:** ANN candidate recall versus exact search measured.
- [x] **M2.5** Implement text-only, image-only and fusion ranking, including missing modality behavior. **Accept:** unit tests and ablation results.
- [x] **M2.6** Add artifact metadata: dataset hash, model version, index parameters, schema version and checksums. **Accept:** incompatible artifact rejected before serving.
- [x] **M2.7** Run the frozen test protocol once after validation choices are locked. **Accept:** results table, per-slice error analysis and reproduction command.
- [x] **M2.8** Profile preprocessing, inference, vector search and metadata lookup. **Accept:** a trace or timing breakdown identifies the dominant cost; C++/TensorRT decision documented.

## M3 — Service and system design

- [x] **M3.1** Write typed FastAPI request/response/error models and OpenAPI examples for text, image and fusion. **Accept:** schema tests for bounds and malformed input.
- [x] **M3.2** Integrate model, FAISS and metadata lookup in a local service. **Accept:** end-to-end queries return product IDs and both version IDs.
- [x] **M3.3** Put product metadata and activation registry in PostgreSQL with migrations. **Accept:** fresh database setup and migration test pass.
- [x] **M3.4** Implement isolated artifact build, validation gate and atomic activation of a compatible model/index pair. **Accept:** concurrent reads never observe partial artifacts.
- [x] **M3.5** Implement rollback to the last validated version. **Accept:** integration test changes active version back while queries continue.
- [x] **M3.6** Define failure behavior for bad images, missing products, corrupt index, database outage and model timeout. **Accept:** fault tests return documented status or safe fallback.
- [x] **M3.7** Add OpenTelemetry traces/metrics for stages, request outcome, latency and version. **Accept:** local trace export and no image/text payload leakage in logs.
- [x] **M3.8** Run local concurrency and load tests at a stated catalog size. **Accept:** p50/p95, throughput, memory and error-rate report; design doc updated with actual tradeoffs.

## M4 — Measured Gemini + ADK quality workflow

- [x] **M4.1** Define a bounded task: for hard or zero-result queries, Gemini proposes up to N structured rewrites; ADK orchestrates rewrite, retrieval and evidence report. **Accept:** input/output schema, trigger rule, max calls and fallback documented.
- [x] **M4.2** Implement the workflow with explicit tool boundaries and timeouts. **Accept:** local mocked tests cover valid, malformed and failed model output.
- [x] **M4.3** Create a fixed difficult-query holdout separate from model tuning. **Accept:** query IDs, relevance labels and no-leakage check.
- [x] **M4.4** Run a no-agent baseline and the agent workflow on the same holdout. **Accept:** Recall@K/MRR, p95 latency, failure rate, token/API cost and per-query delta reported.
- [x] **M4.5** Analyze failures and decide whether the workflow remains user-facing, offline-only or disabled. **Accept:** evidence-based ADR 0003; no unsupported improvement claim.

## M5 — Private GCP deployment and operations

- [x] **M5.1** Verify active identity is `OWNER_EMAIL`, create a new dedicated project, and record project ID. **Accept:** no resource of another account touched.
- [x] **M5.2** Estimate cost for each planned service and configure budget alerts below the €20/month ceiling. **Accept:** cost worksheet and cleanup plan; stop if projected cost exceeds ceiling.
- [x] **M5.3** Write Terraform for required APIs, private artifact storage, service accounts/IAM, Cloud Run, monitoring and budget configuration where supported. **Accept:** `terraform fmt`, validation and reviewed plan.
- [x] **M5.4** Build and deploy a private service with a small index; use Vertex AI/Gemini only for the measured M4 workflow. **Accept:** authenticated smoke queries and readiness check pass.
- [x] **M5.5** Configure GitHub Actions for build/test and a manual cloud deployment path using short-lived credentials. **Accept:** workflow definitions validate; no public GitHub publication required now.
- [ ] **M5.6** Measure cloud cold start, p50/p95 latency, errors and observed spend; compare to local results. **Accept:** report identifies environment and workload.
- [x] **M5.7** Test rollback and teardown on the dedicated project. **Accept:** rollback proof, cleanup command and inventory of any intentionally retained resources; stop billable resources after tests.

## M6 — Portfolio presentation and final review

- [x] **M6.1** Rewrite the English README first screen with problem, contribution, architecture and verified headline results. **Accept:** no unmeasured scale/performance claims.
- [x] **M6.2** Add a one-command local demo and a 2–3 minute scripted walkthrough or recording plan. **Accept:** fresh-checkout dry run succeeds.
- [x] **M6.2a** Design and implement the demo UI using the installed Apple and Anthropic design skills. **Accept:** design rationale references applied principles; responsive, keyboard and loading/error/empty-state checks pass.
- [x] **M6.3** Finalize architecture diagram, capacity math, ADRs, failure modes, rollout and rollback runbook. **Accept:** documents match code and observed behavior.
- [x] **M6.4** Add a benchmark report with all baselines, ablations, environment, uncertainty and limitations. **Accept:** another engineer can reproduce from manifest and commands.
- [x] **M6.5** Draft two truthful CV bullets and a short project description for applications. **Accept:** every number is traceable to benchmark output.
- [x] **M6.6** Run final local checks, secret scan, private-cloud cleanup audit and repository review. **Accept:** final handoff lists passed checks, unresolved risks and exact next steps for later public release.

## M7 — Model improvement

- [x] **M7.0** Freeze a second test split and compare other encoders on validation. **Accept:** no product, photo or title shared with v1; results for each query type.
- [x] **M7.1** Write the training code and a plan with a success rule before the first run. **Accept:** plan committed first; leakage test.
- [x] **M7.2** Train and choose on validation. **Accept:** every run recorded, including the ones that did not help.
- [x] **M7.3** Compare once on the new test split. **Accept:** intervals on paired changes, slices, rule evaluated.
- [x] **M7.4** Check speed and size of the tuned model.
- [x] **M7.5** Document for reviewers: training report, experiment log, model card, ADR 0004.
- [x] **M7.6** Release model, index and weights as one unit, with a gate that compares quality with the active version. **Accept:** switch and rollback between two models under concurrent reads.
- [x] **M7.7** Compare faster CPU inference for the tuned model locally. **Accept:** latency, start time, memory and ranking quality of each variant in one container.
- [x] **M7.8** Serve the 8-bit model and measure it on Cloud Run. **Accept:** latency, cold start and quality against PyTorch in one deployment.

## M8 — Operations and publication

Approved by the owner on 2026-12-20. The order of work is in `docs/SESSION_HANDOVER.md`.

- [x] **M8.1** Admit traffic only when model and index are loaded, with a rule for the first deployment, when nothing is active. **Accept:** tests for a normal start, a start without an active release and a start during a database outage.
- [x] **M8.2** Monitor the model: score distribution, weak or empty results, query language. **Accept:** metrics without query content; a simulated change of the queries is detected; documented as simulated.
- [x] **M8.3** Index several photos per product, never the query photo. **Accept:** new protocol version, leakage test, comparison on validation, index size and latency.
- [x] **M8.4** Measure small batches in the encoder. **Accept:** latency and throughput at 1, 4 and 8 clients; a bad request does not fail its batch; adopt only if it helps.
- [x] **M8.5** Redesign the demo UI with the Apple and Anthropic design skills. **Accept:** keyboard, contrast, small screen and error states checked.
- [x] **M8.6** Prepare publication: planning documents, secret scan, first run of the GitHub workflows. **Accept:** owner approves before any repository or push.
