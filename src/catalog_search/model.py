"""Identity of the pinned encoder. This module must not import torch (see encoder_process)."""

import json
from pathlib import Path

MODEL_ID = "google/siglip2-base-patch16-224"
MODEL_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
MODEL_VERSION = f"{MODEL_ID}@{MODEL_REVISION[:12]}"
DIMENSION = 768


def embedding_dir(artifacts: Path, benchmark: Path) -> Path:
    manifest = json.loads((benchmark / "protocol.json").read_text())["manifest_sha256"]
    return artifacts / f"embeddings-{manifest[:12]}-{MODEL_REVISION[:12]}"
