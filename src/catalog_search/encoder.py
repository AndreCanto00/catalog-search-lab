"""SigLIP 2 text and image embeddings with a pinned checkpoint."""

from collections.abc import Iterable, Iterator, Sequence
from itertools import batched
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

MODEL_ID = "google/siglip2-base-patch16-224"
MODEL_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
MODEL_VERSION = f"{MODEL_ID}@{MODEL_REVISION[:12]}"
DIMENSION = 768
TEXT_TOKENS = 64  # SigLIP was trained with fixed-length padding; other lengths lower quality

Vectors = npt.NDArray[np.float32]


def default_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Encoder:
    """Embeddings are unit length, so a dot product is a cosine similarity."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device or default_device()
        self.processor: Any = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        self.model: Any = (
            AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=torch.float32)
            .to(self.device)
            .eval()
        )

    def text_inputs(self, texts: Sequence[str]) -> Any:
        return self.processor(
            text=[text.lower() for text in texts],
            padding="max_length",
            truncation=True,
            max_length=TEXT_TOKENS,
            return_tensors="pt",
        )

    def image_inputs(self, images: Sequence[Image.Image]) -> Any:
        return self.processor(images=list(images), return_tensors="pt")

    @torch.inference_mode()
    def run_text(self, inputs: Any) -> Vectors:
        return self._normalize(self.model.get_text_features(**inputs.to(self.device)))

    @torch.inference_mode()
    def run_image(self, inputs: Any) -> Vectors:
        return self._normalize(self.model.get_image_features(**inputs.to(self.device)))

    def texts(self, texts: Iterable[str], batch: int = 64) -> Vectors:
        return _stack(self.run_text(self.text_inputs(group)) for group in batched(texts, batch))

    def images(self, images: Iterable[Image.Image], batch: int = 64) -> Vectors:
        return _stack(self.run_image(self.image_inputs(group)) for group in batched(images, batch))

    @staticmethod
    def _normalize(output: Any) -> Vectors:
        features = getattr(output, "pooler_output", output)
        unit = torch.nn.functional.normalize(features, dim=-1)
        vectors: Vectors = unit.cpu().numpy().astype(np.float32)
        return vectors


def _stack(groups: Iterator[Vectors]) -> Vectors:
    parts = list(groups)
    return np.concatenate(parts) if parts else np.empty((0, DIMENSION), dtype=np.float32)
