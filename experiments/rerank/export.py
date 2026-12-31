"""Write the three tested networks as one file that a release can hold.

usage: uv run python experiments/rerank/export.py
"""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

FILES = [Path(f"artifacts/rerank/english-{seed}.pt") for seed in (0, 1, 2)]
TARGET = Path("models/reranker/reranker.safetensors")

locked = json.loads((Path(__file__).parent / "lock.json").read_text())
for file in FILES:
    if hashlib.sha256(file.read_bytes()).hexdigest() != locked[str(file)]:
        raise SystemExit(f"{file} is not the network that was tested")
networks = [torch.load(file, map_location="cpu") for file in FILES]
TARGET.parent.mkdir(parents=True, exist_ok=True)
save_file(
    {name: torch.stack([n[name] for n in networks]).contiguous() for name in networks[0]}, TARGET
)
print(TARGET, TARGET.stat().st_size, hashlib.sha256(TARGET.read_bytes()).hexdigest())
