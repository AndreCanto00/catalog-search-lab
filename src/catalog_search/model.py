"""Identity of the encoder. This module must not import torch (see encoder_process).

A model is the pinned base checkpoint, or that checkpoint plus a LoRA adapter. The base is part of
the container image. An adapter is a few megabytes and travels inside an index artifact. An artifact
can also hold the tuned model exported with 8-bit weights, about 430 MB; then the server runs that.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

MODEL_ID = "google/siglip2-base-patch16-224"
MODEL_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
MODEL_VERSION = f"{MODEL_ID}@{MODEL_REVISION[:12]}"
DIMENSION = 768
TEXT_TOKENS = 64  # SigLIP was trained with fixed-length padding; other lengths lower quality


@dataclass(frozen=True)
class ExportedFiles:
    photo: Path
    title: Path

    @classmethod
    def inside(cls, folder: Path) -> "ExportedFiles":
        return cls(folder / "photo.onnx", folder / "title.onnx")


def model_version(adapter: bytes | None, exported_sha256: tuple[str, str] | None = None) -> str:
    """`exported_sha256` are the digests of photo.onnx and title.onnx."""
    if adapter is None:
        return MODEL_VERSION
    version = f"{MODEL_VERSION}+lora.{hashlib.sha256(adapter).hexdigest()[:12]}"
    if exported_sha256 is None:
        return version
    return f"{version}+int8.{hashlib.sha256(''.join(exported_sha256).encode()).hexdigest()[:12]}"


def read_adapter(folder: Path) -> bytes:
    """Read an adapter written by the training code, if this service can apply it."""
    config = json.loads((folder / "adapter_config.json").read_text())
    if config["base_model_name_or_path"] != MODEL_ID or config["lora_alpha"] != config["r"]:
        raise ValueError("The adapter needs the pinned base model and a LoRA scale of 1")
    return (folder / "adapter_model.safetensors").read_bytes()


def embedding_dir(artifacts: Path, benchmark: Path, adapter: bytes | None = None) -> Path:
    manifest = json.loads((benchmark / "protocol.json").read_text())["manifest_sha256"]
    name = f"embeddings-{manifest[:12]}-{MODEL_REVISION[:12]}"
    return artifacts / (name if adapter is None else f"{name}-{model_version(adapter)[-12:]}")
