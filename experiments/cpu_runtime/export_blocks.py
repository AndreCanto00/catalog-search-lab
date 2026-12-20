"""8-bit weights in blocks; activations are rounded per token and block instead of per tensor."""

import sys
from pathlib import Path

import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

for kind in ("photo", "title"):
    model = onnx.load(Path(sys.argv[1]) / f"{kind}.onnx")
    tool = MatMulNBitsQuantizer(model, bits=8, block_size=32, is_symmetric=True, accuracy_level=4)
    tool.process()
    path = Path(sys.argv[1]) / f"{kind}.blocks8.onnx"
    tool.model.save_model_to_file(str(path), use_external_data_format=False)
    print(kind, round(path.stat().st_size / 1e6), "MB", flush=True)
