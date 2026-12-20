"""Measure one runtime in its own process: start, memory, latency and the vectors it returns."""

import json
import os
import sys
import time
from pathlib import Path

START = time.perf_counter()
THREADS = 4
WARM_UP, TIMED = 10, 100


def load(runtime, folder):
    """Return a function that embeds one preprocessed photo or title."""
    if runtime == "torch":
        import torch

        from catalog_search.encoder import Encoder
        from catalog_search.model import model_version, read_adapter

        torch.set_num_threads(THREADS)
        adapter = read_adapter(Path(os.environ["ADAPTER"]))
        encoder = Encoder("cpu")
        encoder.set_models({model_version(adapter): adapter})
        encoder.use(model_version(adapter))

        @torch.inference_mode()
        def run(kind, value):
            tensor = torch.from_numpy(value)
            if kind == "photo":
                output = encoder.model.get_image_features(pixel_values=tensor)
            else:
                output = encoder.model.get_text_features(input_ids=tensor)
            return encoder._normalize(output)

        return run
    variant = runtime.partition("-")[2]
    suffix = f".{variant}.onnx" if variant else ".onnx"
    paths = {kind: folder / f"{kind}{suffix}" for kind in ("photo", "title")}
    if runtime.startswith("onnxruntime"):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = THREADS
        models = {
            kind: onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
            for kind, path in paths.items()
        }
        return lambda kind, value: models[kind].run(None, {"input": value})[0]
    import openvino

    core = openvino.Core()
    options = {"INFERENCE_NUM_THREADS": THREADS, "PERFORMANCE_HINT": "LATENCY"}
    if runtime == "openvino":
        options["INFERENCE_PRECISION_HINT"] = os.environ.get("OV_PRECISION", "f32")
    models = {
        kind: core.compile_model(core.read_model(path), "CPU", options)
        for kind, path in paths.items()
    }
    return lambda kind, value: models[kind](value)[0]


def memory_mb(field):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field):
            return round(int(line.split()[1]) / 1024)


def main():
    import numpy as np

    runtime, mode, folder, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    inputs = {k: np.load(folder / f"{k}.npy", mmap_mode="r") for k in ("photo", "title", "other")}
    run = load(runtime, folder)
    for kind in ("photo", "title"):
        run(kind, np.array(inputs[kind][:1]))
    if mode == "speed":
        report = {
            "runtime": runtime,
            "start_seconds": time.perf_counter() - START,
            "memory_mb": memory_mb("VmRSS"),
            "peak_memory_mb": memory_mb("VmHWM"),
        }
        for kind in ("photo", "title"):
            times = []
            for row in range(WARM_UP + TIMED):
                value = np.array(inputs[kind][row : row + 1])
                start = time.perf_counter()
                run(kind, value)
                times.append(time.perf_counter() - start)
            report[f"{kind}_ms"] = [round(t * 1000, 2) for t in times[WARM_UP:]]
        with out.open("a") as file:
            file.write(json.dumps(report) + "\n")
        print(
            runtime,
            {k: v for k, v in report.items() if not k.endswith("_ms")},
            {k: float(np.median(report[k])) for k in ("photo_ms", "title_ms")},
            flush=True,
        )
        return
    vectors = {
        name: np.concatenate(
            [
                run("photo" if name == "photo" else "title", np.array(rows[i : i + 1]))
                for i in range(int(os.environ.get("ROWS", len(rows))))
            ]
        )
        for name, rows in inputs.items()
    }
    np.savez(out / f"vectors-{runtime}.npz", **vectors)


main()
