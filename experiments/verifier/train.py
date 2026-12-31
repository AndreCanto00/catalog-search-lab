"""Train both verifiers and score the candidates of the validation searches.

usage: uv run python experiments/verifier/train.py [pooled] [patches]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits, normalize

from catalog_search.evaluation.harness import environment, percentiles

HERE, DATA = Path(__file__).parent, Path("artifacts/verifier")
WRONG, APART, SEEDS = 10, 700, (0, 1, 2)
EPOCHS = {"pooled": 30, "patches": 8}
PRODUCTS_PER_BATCH = 24
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

s = dict(np.load(DATA / "searches.npz"))
count = int(s["train"])
place = np.full(int(s["used"].max()) + 1, -1)
place[s["used"]] = np.arange(len(s["used"]))
query_photo, title, candidate_photo, description = (
    torch.from_numpy(s[n]) for n in ("query_photo", "title", "candidate_photo", "description")
)
has_description = torch.from_numpy(s["has_description"]).float()


class Pairs:
    """Inputs of the network for pairs of one search and one candidate."""

    def __init__(self, with_regions: bool) -> None:
        self.regions = None
        if with_regions:
            self.regions = [
                torch.from_numpy(np.load(DATA / f"{n}_regions.npy")) for n in ("query", "candidate")
            ]

    def __call__(self, query: np.ndarray, row: np.ndarray, score: np.ndarray, words: np.ndarray):
        q, c = torch.from_numpy(query), torch.from_numpy(place[row])
        assert (c >= 0).all()
        photo, text, other, about = query_photo[q], title[q], candidate_photo[c], description[c]
        known = has_description[c]
        numbers = torch.stack(
            [
                torch.from_numpy(score),
                torch.from_numpy(words),
                (photo * other).sum(1),
                (text * other).sum(1),
                (text * about).sum(1) * known,
                (photo * about).sum(1) * known,
                known,
            ],
            dim=1,
        ).float()
        inputs = [numbers, photo, text, other, about * known[:, None]]
        if self.regions:
            inputs += [self.regions[0][q].float(), self.regions[1][c].float()]
        return [x.to(DEVICE) for x in inputs]


class Verifier(nn.Module):
    def __init__(self, regions: bool, numbers: tuple[torch.Tensor, torch.Tensor]) -> None:
        super().__init__()
        self.register_buffer("mean", numbers[0])
        self.register_buffer("spread", numbers[1])
        self.photo, self.text = nn.Linear(768, 64), nn.Linear(768, 64)
        width = 7 + 3 * 128
        self.regions = regions
        if regions:
            size = 128
            self.region = nn.Linear(256, size)
            self.where = nn.Parameter(torch.randn(1, 196, size) * 0.02)
            self.side = nn.Parameter(torch.randn(2, 1, size) * 0.02)
            self.start = nn.Parameter(torch.randn(1, 1, size) * 0.02)
            self.words = nn.Linear(128, 2 * size)
            layer = nn.TransformerEncoderLayer(
                size, 4, 2 * size, dropout=0.1, batch_first=True, norm_first=True
            )
            self.compare = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            width += size
        self.decide = nn.Sequential(
            nn.LayerNorm(width), nn.Dropout(0.3), nn.Linear(width, 128), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(128, 1),
        )  # fmt: skip

    def forward(self, numbers, photo, text, other, about, left=None, right=None):
        a, b = normalize(self.photo(photo), dim=-1) * 8, normalize(self.photo(other), dim=-1) * 8
        t, d = normalize(self.text(text), dim=-1) * 8, self.text(about)
        parts = [(numbers - self.mean) / self.spread]
        for x, y in ((a, b), (t, b), (t, d)):
            parts += [x * y / 8, (x - y).abs()]
        if self.regions:
            words = self.words(torch.cat([t, d], dim=1)).reshape(len(t), 2, -1)
            tokens = torch.cat(
                [
                    self.start.expand(len(t), -1, -1),
                    words,
                    self.region(left) + self.where + self.side[0],
                    self.region(right) + self.where + self.side[1],
                ],
                dim=1,
            )
            parts.append(self.compare(tokens)[:, 0])
        return self.decide(torch.cat(parts, dim=1)).squeeze(1)


def training_pairs() -> tuple[np.ndarray, ...]:
    """Each product as its own right answer, then the first other products of its search."""
    query, row, score, words, label = [], [], [], [], []
    for q in range(count):
        wrong = np.flatnonzero((s["top"][q] != s["rows"][q]) & ~s["same"][q])[:WRONG]
        assert len(wrong) == WRONG
        query += [q] * (WRONG + 1)
        row += [s["rows"][q], *s["top"][q][wrong]]
        score += [s["own_score"][q], *s["score"][q][wrong]]
        words += [s["own_words"][q], *s["words"][q][wrong]]
        label += [1.0] + [0.0] * WRONG
    return (
        np.array(query),
        np.array(row),
        np.array(score, np.float32),
        np.array(words, np.float32),
        np.array(label, np.float32),
    )


def validation_pairs() -> tuple[np.ndarray, np.ndarray]:
    """Places in the candidate lists that some variant of a search needs."""
    asked = np.zeros(s["top"].shape, bool)
    own = s["top"] == s["rows"][:, None]
    for hidden in (np.zeros_like(own), own, own | s["same"]):
        asked |= ~hidden & ((~hidden).cumsum(1) <= 10)
    asked[:count] = False
    return np.nonzero(asked)


@torch.inference_mode()
def predict(model: Verifier, pairs: Pairs, *columns: np.ndarray) -> np.ndarray:
    model.eval()
    out = [
        model(*pairs(*(c[at : at + 512] for c in columns))).cpu()
        for at in range(0, len(columns[0]), 512)
    ]
    return torch.cat(out).numpy()


def run(name: str) -> dict[str, object]:
    pairs = Pairs(name == "patches")
    query, row, score, words, label = training_pairs()
    order = np.random.default_rng(0).permutation(count)
    apart = np.isin(query, order[:APART])
    dev = [c[apart] for c in (query, row, score, words)]
    first = pairs(*(c[~apart][:20_000:4] for c in (query, row, score, words)))[0]
    numbers = first.mean(0), first.std(0)
    where = validation_pairs()
    held = where[0], s["top"][where], s["score"][where], s["words"][where]
    logits, log = np.zeros((len(SEEDS), len(where[0])), np.float32), []
    for index, seed in enumerate(SEEDS):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = Verifier(name == "patches", numbers).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05)
        products = order[APART:]
        steps = EPOCHS[name] * -(-len(products) // PRODUCTS_PER_BATCH)
        plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 5e-4, total_steps=steps)
        best, started, losses = (np.inf, -1, {}), time.perf_counter(), []
        for epoch in range(EPOCHS[name]):
            model.train()
            shuffled = rng.permutation(products)
            for at in range(0, len(shuffled), PRODUCTS_PER_BATCH):
                group = shuffled[at : at + PRODUCTS_PER_BATCH]
                take = (group[:, None] * (WRONG + 1) + np.arange(WRONG + 1)).ravel()
                output = model(*pairs(query[take], row[take], score[take], words[take]))
                loss = binary_cross_entropy_with_logits(
                    output, torch.from_numpy(label[take]).to(DEVICE)
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                plan.step()
            guess = torch.from_numpy(predict(model, pairs, *dev))
            value = float(binary_cross_entropy_with_logits(guess, torch.from_numpy(label[apart])))
            losses.append(round(value, 4))
            if value < best[0]:
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best = (value, epoch, state)
        model.load_state_dict(best[2])
        torch.save(best[2], DATA / f"{name}-{seed}.pt")
        logits[index] = predict(model, pairs, *held)
        log.append(
            {
                "seed": seed,
                "epoch": best[1] + 1,
                "loss_on_products_apart": losses,
                "seconds": round(time.perf_counter() - started),
            }
        )
        print(name, log[-1], flush=True)
    np.savez(DATA / f"{name}.npz", query=where[0], place=where[1], logits=logits)

    spent = []
    model.eval()
    for q in range(count, count + 110):
        columns = np.full(10, q), s["top"][q][:10], s["score"][q][:10], s["words"][q][:10]
        started = time.perf_counter()
        predict(model, pairs, *columns)
        spent.append(time.perf_counter() - started)
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "runs": log,
        "check_10_candidates_one_seed": {"device": DEVICE, **percentiles(spent[10:])},
    }


path = HERE / "training.json"
report = json.loads(path.read_text()) if path.exists() else {}
for chosen in sys.argv[1:] or ["pooled", "patches"]:
    report[chosen] = run(chosen)
report["pairs"] = {"products": count - APART, "products_apart": APART, "wrong_per_product": WRONG}
report["region_kb_per_photo"] = round(196 * 256 * 2 / 1000, 1)
report["environment"] = environment(("numpy", "torch"))
path.write_text(json.dumps(report, indent=1) + "\n")
