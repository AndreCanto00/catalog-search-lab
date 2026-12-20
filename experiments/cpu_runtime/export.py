"""Export both encoders of the released model to ONNX, in full precision and in 8 bits."""

import json
import sys
import time
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from catalog_search.encoder import Encoder
from catalog_search.model import model_version, read_adapter

OUT = Path(sys.argv[1])
adapter = read_adapter(Path(sys.argv[2]))
version = model_version(adapter)
encoder = Encoder("cpu")
encoder.set_models({version: adapter})
encoder.use(version)


class Tower(torch.nn.Module):
    """One encoder with the same normalization as the service."""

    def __init__(self, kind):
        super().__init__()
        self.model, self.kind = encoder.model, kind

    def forward(self, value):
        if self.kind == "photo":
            features = self.model.get_image_features(pixel_values=value)
        else:
            features = self.model.get_text_features(input_ids=value)
        return torch.nn.functional.normalize(getattr(features, "pooler_output", features), dim=-1)


examples = {"photo": torch.zeros(1, 3, 224, 224), "title": encoder.text_inputs(["lamp"]).input_ids}
report = {"model": version}
for kind, example in examples.items():
    start = time.perf_counter()
    path = OUT / f"{kind}.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            Tower(kind).eval(),
            (example,),
            str(path),
            input_names=["input"],
            output_names=["vector"],
            dynamic_axes={"input": {0: "batch"}, "vector": {0: "batch"}},
            opset_version=18,
            dynamo=False,
        )
    onnx.checker.check_model(str(path))
    quantize_dynamic(
        path,
        OUT / f"{kind}.int8.onnx",
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
    )
    report[kind] = {
        "export_seconds": round(time.perf_counter() - start, 1),
        "full_mb": round(path.stat().st_size / 1e6),
        "int8_mb": round((OUT / f"{kind}.int8.onnx").stat().st_size / 1e6),
    }
    print(kind, report[kind], flush=True)
(OUT / "export.json").write_text(json.dumps(report, indent=1) + "\n")
