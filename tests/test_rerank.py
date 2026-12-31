from pathlib import Path

import numpy as np
import pytest
from conftest import reversing_reranker, unit
from safetensors.numpy import load, save

from catalog_search.rerank import Reranker

EXPECTED = [0.06554669, 0.02361152, 0.0283996, 0.01286126, 0.02249957]
RELEASED = Path(__file__).parents[1] / "models/reranker/reranker.safetensors"


def test_released_networks_give_the_values_of_the_training_code():
    """EXPECTED comes from the PyTorch networks in experiments/rerank, for the same input."""
    vectors = unit(7, seed=11)
    values = Reranker(RELEASED.read_bytes()).scores(
        vectors[0],
        vectors[1],
        vectors[2:],
        np.array([0.6, 0.5, 0.4, 0.3, 0.2], np.float32),
        np.array([0.3, 0, 0.1, 0, 0.5], np.float32),
    )
    assert values == pytest.approx(EXPECTED, rel=1e-3)


@pytest.mark.parametrize("problem", ["missing", "shape", "not finite", "different count"])
def test_wrong_weights_are_rejected(problem):
    weights = load(reversing_reranker())
    if problem == "missing":
        del weights["mean"]
    elif problem == "shape":
        weights["mean"] = np.zeros((2, 5), np.float32)
    elif problem == "not finite":
        weights["mean"][0, 0] = np.nan
    else:
        weights["mean"] = weights["mean"][:1]
    with pytest.raises(ValueError, match="re-ranker"):
        Reranker(save(weights))
