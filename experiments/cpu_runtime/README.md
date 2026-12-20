# Faster inference on CPU

**Question.** On Cloud Run without a GPU the model takes most of the 710 ms of a search. Can another runtime or 8-bit
arithmetic make the fine-tuned model faster without ranking worse?

**Answer.** Changing the runtime alone gives little. **8-bit weights in blocks halve the model time and pass the release
gate.** The usual 8-bit conversion is faster still, but it ruins photo search.

| Variant | Photo p50 | Title p50 | Start | Memory | Photo MRR | Photo and title MRR | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PyTorch, as in the service | 96.3 ms | 36.1 ms | 2.6 s | 1,433 MB | 0.691 | 0.891 | - |
| ONNX Runtime | 93.8 ms | 30.8 ms | 1.0 s | 1,799 MB | same vectors | same vectors | - |
| OpenVINO | 87.5 ms | 28.5 ms | 1.5 s | 2,592 MB | same vectors | same vectors | - |
| ONNX Runtime, 8-bit per tensor | 35.8 ms | 11.3 ms | 0.5 s | 554 MB | **0.213** | 0.752 | **Refused** |
| **ONNX Runtime, 8-bit in blocks** | **50.3 ms** | **15.6 ms** | 0.7 s | 1,146 MB | 0.690 | 0.889 | Passes |
| OpenVINO, 8-bit in blocks | 46.2 ms | 15.4 ms | 3.4 s | 1,443 MB | 0.689 | 0.887 | Passes |
| OpenVINO, 8-bit per tensor | 235.4 ms | 66.2 ms | 2.0 s | 2,613 MB | not measured | not measured | - |

Measured on an Apple M4 Pro in an arm64 Linux container with 4 fixed CPUs. Time is for the model only: 300 photos and 300
titles in three alternating runs, 100 of each for the last row. Start is from the Python process to the first two
answers, with the files already in the disk cache. MRR uses the 1,000 validation products of the release gate, and the
index of the full-precision model. "Same vectors" means a cosine of at least 0.999999 on 200 products. All numbers are in
[`results.json`](results.json).

## Why one 8-bit conversion fails and the other does not

Both store the weights of the matrix products in 8 bits. They differ in how they round the values that flow through
the model. The common conversion uses one scale for a whole tensor. The other uses a separate scale for small blocks
of each token. A likely cause is that a few very large values in the photo encoder set the scale and erase
the small ones; this was not checked. The median cosine to the correct photo vector is 0.848 for the first and 0.9998
for the second.

A speed test alone would have chosen the broken model. The release gate refuses it.

## Decision

Keep PyTorch in the service for now. ONNX Runtime with 8-bit blocks is the candidate, with two open points:

1. **Cloud Run uses x86 processors.** These times are from arm64, and the gain can differ. It has to be measured there,
   against PyTorch in the same deployment.
2. **Releases would grow.** PyTorch adds a 2.4 MB adapter to the base model in the image. An exported model
   contains everything: 114 MB for photos and 885 MB for text, most of it a word table that is still in full precision.
   Converting that table too should make it much smaller. This was not measured in combination.

OpenVINO is slightly faster here but starts more slowly and uses more memory. Its 8-bit runs used its default
precision, so its vectors are up to 0.03% longer than 1 at the median.

## Limits

- One machine and one request at a time. The start time is not a Cloud Run cold start.
- The quality check reuses validation queries. It shows that the variant stays close to the original, not how
  good the model is.
- Vectors from an 8-bit model do not pass the service's check for matching models (cosine 0.99999). Using it needs a limit
  for each variant, or an index made with the same variant.
- The ONNX Runtime package has a telemetry component. All measurements ran without network access. Check how to turn it
  off before using it in the service.

## Reproduce

Install `onnxruntime==1.32.0 onnx==1.24.0 onnx-ir==1.2.0 openvino==2026.5.1` and their dependencies in a folder outside the
project, mount it in the service image with `PYTHONPATH`, and give the container 4 fixed CPUs (`--cpuset-cpus 0-3`).
The export needs 6 GB of memory. Then, with `OUT` as a folder for about 4 GB of files:

```bash
python export.py OUT models/random/epoch-3
python export_blocks.py OUT
python inputs.py artifacts c255989271ecefdf data/abo/images/small benchmark OUT
ADAPTER=models/random/epoch-3 python measure.py RUNTIME speed OUT OUT/speed.jsonl   # one process for each variant
python measure.py RUNTIME quality OUT OUT
python quality.py OUT OUT/quality.json                                              # in the project environment
python summarize.py OUT results.json
```

`RUNTIME` is `torch`, `onnxruntime` or `openvino`, and the last two also take `-int8` or `-blocks8`. `summarize.py`
also reads `OUT/environment.json`, which holds the package versions.
