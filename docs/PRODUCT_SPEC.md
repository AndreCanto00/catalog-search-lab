# Product specification: Catalog Search Lab

## Problem and audience

Given a product description, catalog image, or both, return the correct products from a catalog quickly and explain which model/index version produced the result. A developer can build an index, evaluate retrieval quality, deploy a private service and roll back a bad index. The primary audience is an engineering reviewer assessing ML, software engineering and system design skill.

The intended dataset is [Amazon Berkeley Objects (ABO)](https://registry.opendata.aws/amazon-berkeley-objects/): product listings, metadata and catalog images. Record the exact source, license/attribution, subset manifest and download commands. Keep large assets out of Git. The synthetic five-record fixture is only for smoke tests.

The role alignment comes from current Google descriptions for [SWE III ML Infrastructure](https://www.google.com/about/careers/applications/jobs/results/99945252952908486-software-engineer-iii-ml-infrastructure?hl=en&location=Switzerland&page=2), [SWE III Computer Vision](https://www.google.com/about/careers/applications/jobs/results/117503494528606918-software-engineer-iii/) and [Search Content Identity](https://www.google.com/about/careers/applications/jobs/results/95668237546463942-software-engineer-iii-search-content-identity). These roles respectively emphasize scalable serving and reliability, CV plus ML deployment, and stable identity/reconciliation. This project targets their shared engineering skills; it is not tailored to one requisition.

## Required user journeys

1. A developer downloads a deterministic ABO subset and builds a versioned index with one documented command.
2. A user sends text, an image, or both and receives ranked product IDs, scores, model version and index version.
3. An evaluator reruns the same split and obtains comparable Recall@K, MRR, latency, throughput, memory, artifact size and cost reports.
4. An operator builds a candidate index, validates it, switches traffic to it, and rolls back without serving a partial build.
5. A quality engineer runs a **Gemini + Google ADK** workflow on difficult queries. The workflow proposes bounded query rewrites, reruns retrieval, and generates a structured report with evidence. A holdout experiment measures changes in retrieval quality, latency and API cost against the no-agent baseline. It must not silently alter the primary benchmark or claim an improvement without measured evidence.
6. An operator deploys and tests a **private** GCP service through Terraform and GitHub Actions configuration, with an explicit cleanup path.

## Scope and stack

Required: Python, PyTorch/Hugging Face, SigLIP or CLIP image/text encoder, FAISS, PostgreSQL, FastAPI, GCP (Cloud Run and Vertex AI where justified), Terraform, GitHub Actions, pytest, OpenTelemetry, Gemini, Google ADK. The learned retrieval model must be compared against the simple baseline. Use Gemini and ADK for the measured quality workflow, not decorative integration. C++ and TensorRT are optional only after profiling demonstrates a relevant bottleneck and compatible hardware exists.

## Nonfunctional requirements

- Explicit API schemas, validation and stable errors; bounded image and request sizes.
- Deterministic dataset and evaluation protocol; no training/test product leakage.
- Immutable index artifacts, versioned model metadata, atomic activation and verified rollback.
- Observable request rate, errors and latency, with model/index version in logs and traces; no raw user images in logs.
- Private cloud access, least privilege and a documented €20/month operational ceiling.
- A local path that works without cloud credentials, and a cloud path that can be torn down.

## Out of scope for the first complete version

Training a foundation model, claiming Google-scale traffic, broad product catalog ingestion, public release, generic chatbot behavior, or C++/TensorRT without measured need. Extend scope only after the required evidence exists.

## Portfolio deliverables

An English README with a 30-second pitch, architecture diagram, reproducible demo and measured results; a short demo recording or scripted walkthrough; design document and ADRs; benchmark report with environment and limitations; and honest CV bullet drafts using only observed numbers.

The demo must have a polished, current UI/UX. Apply the installed Apple design and Anthropic design skills during UI planning and implementation; document concrete design decisions and check keyboard access, responsive layout, loading/error/empty states, and accessibility. Do not copy proprietary branding or imply affiliation with either company.
