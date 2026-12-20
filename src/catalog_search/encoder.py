"""SigLIP 2 text and image embeddings with a pinned checkpoint and optional LoRA adapters."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import batched
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from safetensors.torch import load
from transformers import AutoModel, AutoProcessor

from catalog_search.model import DIMENSION, MODEL_ID, MODEL_REVISION, MODEL_VERSION

TEXT_TOKENS = 64  # SigLIP was trained with fixed-length padding; other lengths lower quality

Vectors = npt.NDArray[np.float32]


def default_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Encoder:
    """Embeddings are unit length, so a dot product is a cosine similarity."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device or default_device()
        self.processor: Any = AutoProcessor.from_pretrained(  # type: ignore[no-untyped-call]
            MODEL_ID, revision=MODEL_REVISION
        )
        self.model: Any = (
            AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=torch.float32)
            .to(self.device)
            .eval()
        )
        self._parameters = dict(self.model.named_parameters())
        self._original: dict[str, torch.Tensor] = {}  # base weights that some adapter changes
        self._models: dict[str, dict[str, torch.Tensor]] = {MODEL_VERSION: {}}
        self._active = MODEL_VERSION

    def set_models(self, adapters: Mapping[str, bytes]) -> None:
        """Hold the base model and exactly these adapters. Only changed weights are stored twice."""
        models = {
            version: self._models[version] if version in self._models else self._changed(adapter)
            for version, adapter in adapters.items()
        }
        self._models = {MODEL_VERSION: {}, **models}
        if self._active not in self._models:
            self.use(MODEL_VERSION)

    def use(self, version: str) -> None:
        """Point the network at one model's weights. Nothing is copied."""
        if version != self._active:
            changed = self._models[version]
            for name, original in self._original.items():
                self._parameters[name].data = changed.get(name, original)
            self._active = version

    def _changed(self, adapter: bytes) -> dict[str, torch.Tensor]:
        tensors, changed = load(adapter), {}
        for key, down in tensors.items():
            if not key.endswith(".lora_A.weight"):
                continue
            name = key.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight")
            original = self._original.setdefault(name, self._parameters[name].data)
            up = tensors[key.replace(".lora_A.", ".lora_B.")]
            changed[name] = original + (up @ down).to(original)
        return changed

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
