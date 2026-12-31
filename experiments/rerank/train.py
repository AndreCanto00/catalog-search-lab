"""Train both versions, choose one on half of validation, and check it on the other half.

usage: uv run python experiments/rerank/train.py     About 4 minutes on an M4 Pro.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "catalog_scale"))
from catalog import MODEL, WEIGHTS, adapter, benchmark, descriptions, folder, gallery, ids
from rerank import DATA, HERE, Array, Reranker, compare, places, probabilities, search
from torch.nn.functional import binary_cross_entropy_with_logits

from catalog_search.baselines import LexicalIndex
from catalog_search.data.abo import load_manifest
from catalog_search.encoder import Encoder
from catalog_search.evaluation.harness import environment

WRONG, APART, SEEDS, EPOCHS, BATCH = 10, 700, (0, 1, 2), 12, 24
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

DATA.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
position = {item: row for row, item in enumerate(ids)}
stored = np.load("artifacts/verifier/searches.npz")  # photo and title vectors of the products
count = int(stored["train"])
products = [
    p for p in load_manifest(Path("benchmark/v2")) if p.split == "test" and p.product_id in position
]
assert [position[p.product_id] for p in products] == stored["rows"][:count].tolist()
rows, photo = stored["rows"][:count], stored["query_photo"][:count]
foreign = np.array([i for i, p in enumerate(products) if p.title_other])
encoder = Encoder()
encoder.set_models({MODEL: adapter})
encoder.use(MODEL)
other_title = encoder.texts([products[i].title_other for i in foreign])
del encoder
lexical = LexicalIndex(descriptions)

held = np.array([i for i, p in enumerate(benchmark) if p.split == "validation"])
assert held.tolist() == stored["rows"][count:].tolist()
held_photo = np.load(folder / "query_image.npy")[held]
first_half = np.random.default_rng(0).permutation(len(held)) < len(held) // 2


def pairs(product: Array, title: Array, texts: list[str]) -> dict[str, Array]:
    """The right product and the first WRONG others of each search, one search after another."""
    found = search(photo[product], title, texts, rows[product], gallery, lexical, 40)
    keep = {k: [] for k in ("search", "row", "score", "words", "label")}
    near = np.einsum("nd,nkd->nk", gallery[rows[product]], gallery[found["top"]]) >= 0.985
    for i, p in enumerate(product):
        wrong = np.flatnonzero((found["top"][i] != rows[p]) & ~near[i])[:WRONG]
        assert len(wrong) == WRONG
        keep["search"] += [i] * (WRONG + 1)
        keep["row"] += [rows[p], *found["top"][i][wrong]]
        keep["score"] += [found["own"][i], *found["score"][i][wrong]]
        keep["words"] += [found["own_words"][i], *found["words"][i][wrong]]
        keep["label"] += [1.0] + [0.0] * WRONG
    return {k: np.array(v) for k, v in keep.items()}


english = pairs(np.arange(count), stored["title"][:count], [p.title for p in products])
other = pairs(foreign, other_title, [products[i].title_other or "" for i in foreign])
print("training searches", count, "and", len(foreign), round(time.perf_counter() - started), "s")
other["search"] = other["search"] + count
both = {k: np.concatenate([english[k], other[k]]) for k in english}
product_of = np.concatenate([np.arange(count), foreign])
title_of = np.concatenate([stored["title"][:count], other_title])
apart = np.random.default_rng(0).permutation(count)[:APART]


def train(name: str, seed: int) -> dict[str, object]:
    data = {k: v.copy() for k, v in (english if name == "english" else both).items()}
    if name == "mixed":  # as if the right product had no description
        hidden = np.random.default_rng(1).random(len(product_of)) < 0.5
        gone = hidden[data["search"]] & (data["label"] == 1)
        data["score"][gone] -= WEIGHTS.lexical * data["words"][gone]
        data["words"][gone] = 0
    numbers = np.stack([data["score"], data["words"]], 1)
    line = data["search"]

    def inputs(at: Array) -> list[torch.Tensor]:
        columns = (
            photo[product_of[line[at]]], title_of[line[at]], gallery[data["row"][at]], numbers[at]
        )  # fmt: skip
        return [torch.from_numpy(np.asarray(c, np.float32)).to(DEVICE) for c in columns]

    label = torch.from_numpy(data["label"].astype(np.float32)).to(DEVICE)
    searches = np.arange(len(line) // (WRONG + 1))
    is_apart = np.isin(product_of[searches], apart)
    steps = np.arange(WRONG + 1)
    dev = (searches[is_apart][:, None] * (WRONG + 1) + steps).ravel()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Reranker().to(DEVICE)
    sample = inputs((searches[~is_apart][:, None] * (WRONG + 1) + steps).ravel()[::4])
    cosines = [(sample[i] * sample[2]).sum(1) for i in (0, 1)]
    seen = torch.cat([sample[3], torch.stack(cosines, dim=1)], dim=1)
    model.mean.copy_(seen.mean(0))
    model.spread.copy_(seen.std(0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05)
    learn = searches[~is_apart]
    total = EPOCHS * -(-len(learn) // BATCH)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 5e-4, total_steps=total)
    best, losses = (np.inf, 0), []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        shuffled = rng.permutation(learn)
        for at in range(0, len(shuffled), BATCH):
            take = (shuffled[at : at + BATCH][:, None] * (WRONG + 1) + steps).ravel()
            loss = binary_cross_entropy_with_logits(model(*inputs(take)), label[take])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            plan.step()
        model.eval()
        with torch.inference_mode():
            value = float(binary_cross_entropy_with_logits(model(*inputs(dev)), label[dev]))
        losses.append(round(value, 4))
        if value < best[0]:
            best = (value, epoch)
            torch.save(model.cpu().state_dict(), DATA / f"{name}-{seed}.pt")
            model.to(DEVICE)
    return {"seed": seed, "epoch": best[1], "loss_on_products_apart": losses}


report: dict[str, object] = {"training": {}, "validation": {}}
for name in ("english", "mixed"):
    report["training"][name] = [train(name, seed) for seed in SEEDS]
    print(name, report["training"][name], round(time.perf_counter() - started), "s", flush=True)

from rerank import load  # noqa: E402

sets = {
    "english": (np.arange(len(held)), "title", [benchmark[i].title for i in held]),
    "other_language": (
        np.array([n for n, i in enumerate(held) if benchmark[i].title_other]),
        "title_other",
        [benchmark[i].title_other for i in held if benchmark[i].title_other],
    ),
}
gain: dict[str, list[float]] = {"english": [], "mixed": []}
for language, (chosen, file, texts) in sets.items():
    right, query = held[chosen], held_photo[chosen]
    title = np.load(folder / f"{file}.npy")[right]
    found = search(query, title, texts, right, gallery, lexical, 10)
    before, half = places(found["top"], right), first_half[chosen]
    report["validation"][language] = {}
    for name in ("english", "mixed"):
        values = probabilities(load(name), query, title, found, gallery)
        after = places(found["top"], right, values.mean(0))
        first, second = compare(before[half], after[half]), compare(before[~half], after[~half])
        gain[name].append(first["recall_at_1"]["change"][0])
        report["validation"][language][name] = {
            "first_half": first,
            "second_half": second,
            "second_half_change_of_each_seed": [
                compare(before[~half], places(found["top"], right, v)[~half])["recall_at_1"][
                    "change"
                ][0]
                for v in values
            ],
        }
        print(language, name, json.dumps(report["validation"][language][name]), flush=True)
choice = max(gain, key=lambda name: float(np.mean(gain[name])))
check = {
    language: report["validation"][language][choice]["second_half"]["recall_at_1"]["change"]
    for language in sets
}
report["choice"] = {"mean_gain_on_first_half": gain, "chosen": choice}
report["gate"] = {
    "change_on_second_half": check,
    "open_v4": check["english"][1] > 0 and check["other_language"][1] >= -0.01,
}
report["parameters"] = sum(p.numel() for p in Reranker().parameters())
report["environment"] = environment(("numpy", "torch"))
(HERE / "validation.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps({"choice": report["choice"], "gate": report["gate"]}, indent=1))
