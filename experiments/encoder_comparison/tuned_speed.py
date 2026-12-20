"""Does adding the learned change to the weights keep the output and the CPU speed?"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from embed import IMAGES
from peft import PeftModel

from catalog_search.data.abo import load_manifest
from catalog_search.encoder import Encoder
from catalog_search.images import decode_image

ADAPTER = "artifacts/training/random/epoch-3"
torch.set_num_threads(4)
products = load_manifest(Path("benchmark"))[:35]
photos = [decode_image((IMAGES / p.query_image.path).read_bytes()) for p in products]
encoders = {"original": Encoder("cpu"), "tuned": Encoder("cpu")}
model = PeftModel.from_pretrained(encoders["tuned"].model, ADAPTER).eval()
encoders["tuned"].model = model
separate = encoders["tuned"].images(photos)
encoders["tuned"].model = model.merge_and_unload()
merged = encoders["tuned"].images(photos)
out = {
    "lowest_cosine_separate_vs_merged": round(float((separate * merged).sum(1).min()), 6),
    "parameters": {n: sum(p.numel() for p in e.model.parameters()) for n, e in encoders.items()},
}
times = {(n, k): [] for n in encoders for k in ("photo", "title")}
for photo, product in zip(photos, products, strict=True):  # alternate, so drift hits both equally
    for name, encoder in encoders.items():
        image, text = encoder.image_inputs([photo]), encoder.text_inputs([product.title])
        for kind, run, inputs in (
            ("photo", encoder.run_image, image),
            ("title", encoder.run_text, text),
        ):
            start = time.perf_counter()
            run(inputs)
            times[name, kind].append(time.perf_counter() - start)
out["cpu_p50_ms"] = {f"{n} {k}": round(np.median(t[5:]) * 1000, 1) for (n, k), t in times.items()}
(Path(__file__).parent / "tuned_speed.json").write_text(json.dumps(out, indent=1) + "\n")
print(out)
