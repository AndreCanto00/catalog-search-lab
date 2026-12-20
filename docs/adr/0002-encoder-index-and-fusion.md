# ADR 0002: Encoder, vector index and fusion

Status: accepted, 2026-12-20. Written after the validation run and before the test run.

## Encoder

`google/siglip2-base-patch16-224` at revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`.

| Property | Value |
| --- | --- |
| License | Apache 2.0, from the model card |
| Pretraining data | WebLI, from the model card |
| Output | 768 dimensions, normalized to unit length |
| Image input | 224 x 224, with the checkpoint's own processor |
| Text input | Lowercased, padded or truncated to 64 tokens |
| Weights | float32; CPU and Apple GPU embeddings agree to a cosine of 0.9999999 on 128 products |

Reasons: the ABO images are at most 256 pixels, so a larger input size would upsample them. About
half of the products have a non-English title, and SigLIP 2 is multilingual. One model covers both
modalities, so there is one embedding space and one index. No other checkpoint was benchmarked, so
this is a reasoned choice and not a measured best. [ADR 0004](0004-fine-tuned-encoder.md) later compared two others.

Risk: WebLI is a web crawl. It may contain ABO product photos, which would raise the scores. This
cannot be checked from public information.

## Process boundary

The encoder runs in a child process. The macOS wheels of torch and faiss-cpu each bundle their own
`libomp`, and a process that loads both aborts. `KMP_DUPLICATE_LIB_OK` hides the error but its own
message calls it unsafe. The child process costs one pickle round trip. It also makes the model
timeout enforceable, because a stuck process can be killed.

## Index

FAISS `IndexHNSWFlat`, inner product, M = 32, efConstruction = 200, efSearch = 128, built with one
thread so that the graph is reproducible. Measured with one thread on 10,000 vectors and 500
fused validation queries (`results/learned_validation.json`):

| Search | Recall@10 against exact | p50 | p95 |
| --- | --- | --- | --- |
| Exact (`IndexFlatIP`) | 1.0000 | 0.422 ms | 0.502 ms |
| HNSW, efSearch 32 | 0.9902 | 0.039 ms | 0.068 ms |
| HNSW, efSearch 128 | 0.9996 | 0.131 ms | 0.220 ms |

At 10,000 products the saving is 0.3 ms per query, which is small next to model inference. Exact
search would also be a sound choice at this size. HNSW is kept because exact cost grows linearly
with the catalog, and the index is 9% larger than the raw vectors.

## Fusion

The query vector is `normalize(0.3 * image + 0.7 * text)`. The gallery has one photo vector per
product, so the score of the fused vector is a weighted sum of the two cosines. One index search
therefore serves text, image and combined requests, and a missing input needs no special score.

Final score: vector cosine + 0.1 x TF-IDF cosine between the query text and the description.
Candidates are the top 100 of each index. Scores order results within one request. They are not
probabilities and are not comparable between requests.

Both weights maximize fusion MRR@100 on validation, over 63 grid points. Ablation, validation MRR:

| System | Text | Image | Fusion | Other language |
| --- | --- | --- | --- | --- |
| TF-IDF and histogram baseline | 0.474 | 0.166 | 0.489 | 0.110 |
| SigLIP 2 only | 0.770 | 0.730 | 0.914 | 0.513 |
| SigLIP 2 + TF-IDF, exact | 0.812 | 0.730 | 0.928 | 0.543 |
| Same, as served with HNSW | 0.812 | 0.729 | 0.928 | 0.543 |
