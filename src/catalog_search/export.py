"""Export a tuned model to ONNX with 8-bit weights in blocks. See experiments/cpu_runtime.

Needs the `export` dependency group, 6 GB of memory and 3 GB of temporary disk space.
"""

import argparse
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import (  # type: ignore[import-untyped]
    MatMulNBitsQuantizer,
)

from catalog_search.encoder import Encoder
from catalog_search.model import ExportedFiles, model_version, read_adapter

BLOCK = 32


class Tower(torch.nn.Module):
    """One encoder with the same normalization as the service."""

    def __init__(self, encoder: Encoder, kind: str) -> None:
        super().__init__()
        self.model, self.kind = encoder.model, kind

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if self.kind == "photo":
            features = self.model.get_image_features(pixel_values=value)
        else:
            features = self.model.get_text_features(input_ids=value)
        return torch.nn.functional.normalize(getattr(features, "pooler_output", features), dim=-1)


def quantize_word_table(model: Any) -> None:
    """Store the word table in 8 bits, with a scale for every 32 numbers. It is 70% of the model."""
    graph = model.graph
    tables = {i.name: i for i in graph.initializer if np.prod(i.dims) > 1e8}
    ((at, node),) = [
        (at, node)
        for at, node in enumerate(graph.node)
        if node.op_type == "Gather" and node.input[0] in tables
    ]
    table = tables[node.input[0]]
    words, output = node.input[1], node.output[0]
    values = numpy_helper.to_array(table).astype(np.float32)
    blocks = values.reshape(len(values), -1, BLOCK)
    scale = np.abs(blocks).max(axis=2, keepdims=True) / 127
    scale[scale == 0] = 1
    graph.initializer.remove(table)
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.round(blocks / scale).astype(np.int8), "word_table"),
            numpy_helper.from_array(scale, "word_scale"),
            numpy_helper.from_array(np.array([0, 0, -1], np.int64), "word_shape"),
        ]
    )
    graph.node.remove(node)
    steps = [
        helper.make_node("Gather", ["word_table", words], ["word_rounded"]),
        helper.make_node("Cast", ["word_rounded"], ["word_number"], to=onnx.TensorProto.FLOAT),
        helper.make_node("Gather", ["word_scale", words], ["word_factor"]),
        helper.make_node("Mul", ["word_number", "word_factor"], ["word_blocks"]),
        helper.make_node("Reshape", ["word_blocks", "word_shape"], [output]),
    ]
    for offset, step in enumerate(steps):
        graph.node.insert(at + offset, step)


def export(adapter: bytes, folder: Path) -> ExportedFiles:
    version = model_version(adapter)
    encoder = Encoder("cpu")
    encoder.set_models({version: adapter})
    encoder.use(version)
    folder.mkdir(parents=True, exist_ok=True)
    files = ExportedFiles.inside(folder)
    examples = {
        "photo": (torch.zeros(1, 3, 224, 224), files.photo),
        "title": (encoder.text_inputs(["lamp"]).input_ids, files.title),
    }
    for kind, (example, target) in examples.items():
        with tempfile.TemporaryDirectory(dir=folder) as temporary, torch.inference_mode():
            full = Path(temporary) / "full.onnx"
            torch.onnx.export(
                Tower(encoder, kind).eval(),
                (example,),
                str(full),
                input_names=["input"],
                output_names=["vector"],
                dynamic_axes={"input": {0: "batch"}, "vector": {0: "batch"}},
                opset_version=18,
                dynamo=False,
            )
            tool = MatMulNBitsQuantizer(
                onnx.load(full), bits=8, block_size=BLOCK, is_symmetric=True, accuracy_level=4
            )
        tool.process()
        model = tool.model.model
        if kind == "title":
            quantize_word_table(model)
        onnx.save(model, target)
        print(f"{target} {target.stat().st_size / 1e6:.0f} MB", flush=True)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path, help="folder of a LoRA adapter")
    parser.add_argument("output", type=Path, help="folder for photo.onnx and title.onnx")
    options = parser.parse_args()
    export(read_adapter(options.adapter), options.output)


if __name__ == "__main__":
    main()
