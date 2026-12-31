"""Before v4 is opened: right products without a description, and the time on one CPU thread.

usage: uv run python experiments/rerank/checks.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "catalog_scale"))
from catalog import benchmark, descriptions, folder, gallery
from rerank import DEPTH, HERE, compare, load, places, probabilities, search

from catalog_search.baselines import LexicalIndex
from catalog_search.evaluation.harness import environment, percentiles

torch.set_num_threads(1)
name = json.loads((HERE / "validation.json").read_text())["choice"]["chosen"]
models = load(name)
held = np.array([i for i, p in enumerate(benchmark) if p.split == "validation"])
photo = np.load(folder / "query_image.npy")[held]
second = np.random.default_rng(0).permutation(len(held)) >= len(held) // 2
gone = set(held.tolist())
lexical = LexicalIndex(["" if i in gone else text for i, text in enumerate(descriptions)])
report: dict[str, object] = {"model": name, "right_product_without_description": {}}
for language, file in (("english", "title"), ("other_language", "title_other")):
    use = np.array([n for n, i in enumerate(held) if getattr(benchmark[i], file)])
    rows, texts = held[use], [getattr(benchmark[held[n]], file) for n in use]
    title = np.load(folder / f"{file}.npy")[rows]
    found = search(photo[use], title, texts, rows, gallery, lexical, DEPTH)
    before, half = places(found["top"], rows), second[use]
    after = places(
        found["top"], rows, probabilities(models, photo[use], title, found, gallery).mean(0)
    )
    result = compare(before[half], after[half])
    report["right_product_without_description"][language] = result
    print(language, json.dumps(result), flush=True)

spent = []
title = np.load(folder / "title.npy")[held]
for n in range(1_100):
    row = n % len(found["top"])
    one = {k: v[row : row + 1] for k, v in found.items()}
    begin = time.perf_counter()
    values = probabilities(models, photo[n : n + 1], title[n : n + 1], one, gallery)
    np.argsort(-values.mean(0), axis=1, kind="stable")
    spent.append(time.perf_counter() - begin)
report["three_networks_10_candidates_one_cpu_thread"] = {
    k: round(float(v), 3) for k, v in percentiles(spent[100:]).items()
}
report["environment"] = environment(("numpy", "torch"))
(HERE / "checks.json").write_text(json.dumps(report, indent=1) + "\n")
print(report["three_networks_10_candidates_one_cpu_thread"])
