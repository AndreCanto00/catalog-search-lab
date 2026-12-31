"""The network, its inputs and the search, shared by train.py, latency.py and test.py."""

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

sys.path.insert(0, str(Path(__file__).parents[1] / "catalog_scale"))
from catalog import WEIGHTS

from catalog_search.baselines import LexicalIndex
from catalog_search.ranking import fuse

HERE, DATA = Path(__file__).parent, Path("artifacts/rerank")
DEPTH, SAMPLES = 10, 2_000
Array = np.ndarray


class Reranker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(4))
        self.register_buffer("spread", torch.ones(4))
        self.photo, self.text = nn.Linear(768, 64), nn.Linear(768, 64)
        width = 4 + 4 * 64
        self.decide = nn.Sequential(
            nn.LayerNorm(width), nn.Dropout(0.3), nn.Linear(width, 128), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(128, 1),
        )  # fmt: skip

    def forward(
        self, photo: torch.Tensor, title: torch.Tensor, other: torch.Tensor, numbers: torch.Tensor
    ) -> torch.Tensor:
        """Rows are pairs. Numbers are the search score and the word score."""
        cosines = torch.stack([(photo * other).sum(1), (title * other).sum(1)], dim=1)
        parts = [(torch.cat([numbers, cosines], dim=1) - self.mean) / self.spread]
        candidate = normalize(self.photo(other), dim=-1) * 8
        for query in (self.photo(photo), self.text(title)):
            mine = normalize(query, dim=-1) * 8
            parts += [mine * candidate / 8, (mine - candidate).abs()]
        return self.decide(torch.cat(parts, dim=1)).squeeze(1)


def search(
    photo: Array, title: Array, texts: list[str], rows: Array, gallery: Array,
    lexical: LexicalIndex, depth: int,
) -> dict[str, Array]:  # fmt: skip
    """First products of each photo and title search, and the scores of the right product."""
    vectors = fuse(title, photo, WEIGHTS.image)
    out: dict[str, list[Array]] = {k: [] for k in ("top", "score", "words", "own", "own_words")}
    for at in range(0, len(rows), 250):
        part = slice(at, at + 250)
        words = np.stack([lexical.scores(t) for t in texts[part]])
        total = vectors[part] @ gallery.T + WEIGHTS.lexical * words
        some = np.argpartition(-total, depth, axis=1)[:, :depth]
        order = np.argsort(-np.take_along_axis(total, some, 1), axis=1, kind="stable")
        top = np.take_along_axis(some, order, 1)
        line = np.arange(len(top))
        out["top"].append(top)
        out["score"].append(np.take_along_axis(total, top, 1))
        out["words"].append(np.take_along_axis(words, top, 1))
        out["own"].append(total[line, rows[part]])
        out["own_words"].append(words[line, rows[part]])
    return {k: np.concatenate(v) for k, v in out.items()}


@torch.inference_mode()
def probabilities(
    models: list[Reranker], photo: Array, title: Array, found: dict[str, Array], gallery: Array
) -> Array:
    """Models x searches x first DEPTH candidates."""
    top = found["top"][:, :DEPTH]
    line = np.repeat(np.arange(len(top)), DEPTH)
    numbers = np.stack([found[k][:, :DEPTH].ravel() for k in ("score", "words")], 1)
    device = next(models[0].parameters()).device
    out = []
    for at in range(0, len(line), 8_192):
        part = slice(at, at + 8_192)
        mine, other = line[part], gallery[top.ravel()[part]]
        inputs = [
            torch.from_numpy(x.astype(np.float32)).to(device)
            for x in (photo[mine], title[mine], other, numbers[part])
        ]
        out.append(torch.stack([torch.sigmoid(m(*inputs)) for m in models]).cpu())
    return torch.cat(out, dim=1).numpy().reshape(len(models), -1, DEPTH)


def places(top: Array, rows: Array, values: Array | None = None) -> Array:
    """Place of the right product in the first DEPTH, or 0 if it is not there."""
    first = top[:, :DEPTH]
    if values is not None:
        order = np.argsort(-values, axis=1, kind="stable")
        first = np.take_along_axis(first, order, 1)
    right = first == rows[:, None]
    return np.where(right.any(1), right.argmax(1) + 1, 0)


def compare(before: Array, after: Array) -> dict[str, Any]:
    """Recall@1 and MRR@10 of both orders, and the change with a 95% paired bootstrap interval."""
    out: dict[str, Any] = {"searches": len(before)}
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(before), len(before)) for _ in range(SAMPLES)]
    for name, measure in (
        ("recall_at_1", lambda p: (p == 1).astype(float)),
        ("mrr_at_10", lambda p: np.where(p > 0, 1 / np.maximum(p, 1), 0.0)),
    ):
        old, new = measure(before), measure(after)
        change = new - old
        interval = np.percentile([change[d].mean() for d in draws], [2.5, 97.5])
        out[name] = {
            "search": round(float(old.mean()), 4),
            "reranked": round(float(new.mean()), 4),
            "change": [round(float(x), 4) for x in (change.mean(), *interval)],
        }
    out["right_product_in_first_10"] = round(float((before > 0).mean()), 4)
    return out


def load(name: str, seeds: tuple[int, ...] = (0, 1, 2)) -> list[Reranker]:
    models = []
    for seed in seeds:
        model = Reranker()
        model.load_state_dict(torch.load(DATA / f"{name}-{seed}.pt", map_location="cpu"))
        models.append(model.eval())
    return models
