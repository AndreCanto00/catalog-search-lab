"""Time the 8-bit model with different thread settings, on the machine that will serve it.

usage: threads.py RELEASE_FOLDER ADAPTER_FILE      each setting runs in its own process, twice
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SETTINGS: dict[str, dict[str, Any]] = {
    "torch": {},
    "default": {},
    "no-spin": {"spin": "0"},
    "4-threads": {"threads": 4},
    "4-threads-no-spin": {"threads": 4, "spin": "0"},
    "2-threads-no-spin": {"threads": 2, "spin": "0"},
}


def measure(name: str, release: Path, adapter: Path) -> None:
    from PIL import Image

    photos = [
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (256, 256, 3), np.uint8))
        for i in range(4)
    ]
    titles = [f"Blue ceramic table lamp number {i}" for i in range(4)]
    encoder: Any
    if name == "torch":
        from catalog_search.encoder import Encoder

        encoder = Encoder("cpu")
        encoder.set_models({"tuned": adapter.read_bytes()})
        encoder.use("tuned")
    else:
        import onnxruntime as ort  # type: ignore[import-untyped]

        from catalog_search.exported import ExportedEncoder
        from catalog_search.model import ExportedFiles

        def open_model(path: Path, _: int | None) -> Any:
            options = ort.SessionOptions()
            if "threads" in SETTINGS[name]:
                options.intra_op_num_threads = SETTINGS[name]["threads"]
            if "spin" in SETTINGS[name]:
                options.add_session_config_entry(
                    "session.intra_op.allow_spinning", SETTINGS[name]["spin"]
                )
            return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

        ExportedEncoder._open = staticmethod(open_model)  # type: ignore[method-assign]
        encoder = ExportedEncoder(ExportedFiles.inside(release))
    inputs = [encoder.image_inputs([p]) for p in photos], [encoder.text_inputs([t]) for t in titles]
    times: dict[str, list[float]] = {"photo": [], "title": [], "both_photo": [], "both_title": []}

    def timed(kind: str, run: Any, value: Any) -> None:
        start = time.perf_counter()
        run(value)
        times[kind].append((time.perf_counter() - start) * 1000)

    for i in range(18):
        photo, title = inputs[0][i % 4], inputs[1][i % 4]
        timed("photo", encoder.run_image, photo)
        time.sleep(0.1)  # as between two requests; spinning threads have stopped by then
        timed("title", encoder.run_text, title)
        time.sleep(0.1)
        timed("both_photo", encoder.run_image, photo)
        timed("both_title", encoder.run_text, title)
        time.sleep(0.1)
    result = {kind: round(float(np.median(values[3:])), 1) for kind, values in times.items()}
    print(json.dumps({"setting": name, "cpus": os.cpu_count(), **result}), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        measure(sys.argv[3], Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        for name in [*SETTINGS, *reversed(SETTINGS)]:
            subprocess.run([sys.executable, *sys.argv, name], check=False)  # noqa: S603
