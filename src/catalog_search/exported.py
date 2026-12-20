"""The encoder as two exported ONNX files with 8-bit weights, without torch and transformers.

The files hold the complete model, so the adapter is already inside them. catalog_search.export
writes them.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime  # type: ignore[import-untyped]
from huggingface_hub import hf_hub_download
from PIL import Image
from tokenizers import Tokenizer

from catalog_search.model import MODEL_ID, MODEL_REVISION, TEXT_TOKENS, ExportedFiles

IMAGE_SIZE = 224
Vectors = npt.NDArray[np.float32]


class ExportedEncoder:
    """Same steps and results as catalog_search.encoder.Encoder, apart from rounding."""

    def __init__(self, files: ExportedFiles, threads: int | None = None) -> None:
        self._photo, self._title = (self._open(p, threads) for p in (files.photo, files.title))
        path = hf_hub_download(MODEL_ID, "tokenizer.json", revision=MODEL_REVISION)
        self._tokenizer = Tokenizer.from_file(path)
        self._tokenizer.enable_truncation(TEXT_TOKENS)
        self._tokenizer.enable_padding(length=TEXT_TOKENS, pad_id=0, pad_token="<pad>")  # noqa: S106

    @staticmethod
    def _open(path: Path, threads: int | None) -> onnxruntime.InferenceSession:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads or 0  # 0: one for each core that it sees
        # Idle threads of one model would keep the cores busy while the other model runs.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def text_inputs(self, texts: Sequence[str]) -> npt.NDArray[np.int64]:
        encoded = self._tokenizer.encode_batch([text.lower() for text in texts])
        return np.array([item.ids for item in encoded], dtype=np.int64)

    def image_inputs(self, images: Sequence[Image.Image]) -> Vectors:
        size = (IMAGE_SIZE, IMAGE_SIZE)
        pixels = [np.asarray(i.resize(size, Image.Resampling.BILINEAR), np.float32) for i in images]
        return (np.stack(pixels) / 127.5 - 1).transpose(0, 3, 1, 2)

    def run_text(self, inputs: npt.NDArray[np.int64]) -> Vectors:
        vectors: Vectors = self._title.run(None, {"input": inputs})[0]
        return vectors

    def run_image(self, inputs: Vectors) -> Vectors:
        vectors: Vectors = self._photo.run(None, {"input": inputs})[0]
        return vectors
