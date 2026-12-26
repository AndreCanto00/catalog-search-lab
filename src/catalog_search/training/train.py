"""Fine-tune SigLIP 2 on catalog products with LoRA.

LoRA freezes the original weights and learns a small low-rank change for the query and value
matrices of each attention layer. The change can be added to the weights afterwards, so the tuned
model has the same size and speed as the original.

Each product gives up to four queries that must find its catalog photo among the photos of the whole
batch: another photo, the title, both together, and the title in another language.
"""

import argparse
import hashlib
import json
import math
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch.nn.functional import cross_entropy, kl_div, log_softmax, normalize, softmax

from catalog_search.data.abo import load_manifest
from catalog_search.data.schema import ImageRef, Product
from catalog_search.encoder import Encoder
from catalog_search.evaluation.harness import environment
from catalog_search.images import decode_image
from catalog_search.model import MODEL_VERSION
from catalog_search.ranking import Weights
from catalog_search.training.data import (
    Pairs,
    photo_batches,
    query_photos,
    random_crop,
    shot_batches,
    shot_groups,
    training_photos,
    training_products,
)
from catalog_search.training.evaluate import HeldOut, embed_products, mrr

SERVED = Weights(image=0.3, lexical=0.1)
SHOT_GROUPS = Path("artifacts/training/shot_groups.npz")
STUDY = "shot_shortcut"  # folder of the runs in docs/SHORTCUT_PLAN.md


@dataclass(frozen=True)
class Config:
    name: str
    same_type: bool = False  # put similar products in the same batch
    teacher_weight: float = 0.0  # follow the photo ranking of SigLIP 2 plus Perception Encoder
    all_photos: bool = False  # draw the query photo from all secondary photos of the product
    shot_negatives: bool = False  # the other query photos of the batch are wrong answers too
    same_shot: bool = False  # put query photos of the same kind of shot in the same batch
    epochs: int = 3
    batch: int = 64
    learning_rate: float = 1e-4
    rank: int = 16
    layers: int = 6  # how many of the 12 layers learn, counted from the output
    seed: int = 0


RUNS = {
    run.name: run
    for run in (
        Config("random"),
        Config("same_type", same_type=True),
        Config("same_type_teacher", same_type=True, teacher_weight=1.0),
        # docs/SHORTCUT_PLAN.md: each run adds one change to the previous one.
        Config("more_photos", all_photos=True),
        Config("shot_negatives", all_photos=True, shot_negatives=True),
        Config("same_shot", all_photos=True, shot_negatives=True, same_shot=True),
    )
}


def contrastive(queries: torch.Tensor, gallery: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Each query must pick its own product, and each product its own query."""
    logits = scale * queries @ gallery.T
    target = torch.arange(len(queries), device=queries.device)
    return (cross_entropy(logits, target) + cross_entropy(logits.T, target)) / 2


def photo_loss(photo: torch.Tensor, gallery: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """`contrastive`, with the other query photos of the batch as extra wrong answers.

    Row `i` of `photo` and of `gallery` is the same product; all vectors have length 1.

    - Photo to catalog: each query photo must pick its own main photo among all main photos and all
      other query photos of the batch. It is never compared with itself.
    - Catalog to photo: exactly as in `contrastive`.
    - The result is the mean of the two directions.
    """
    to_catalog = scale * photo @ gallery.T
    itself = torch.eye(len(photo), dtype=torch.bool, device=photo.device)
    to_photos = (scale * photo @ photo.T).masked_fill(itself, -torch.inf)
    target = torch.arange(len(photo), device=photo.device)
    from_photo = cross_entropy(torch.cat([to_catalog, to_photos], dim=1), target)
    return (from_photo + cross_entropy(to_catalog.T, target)) / 2


def product_loss(
    photo: torch.Tensor,
    title: torch.Tensor,
    other: torch.Tensor,
    other_rows: torch.Tensor,
    gallery: torch.Tensor,
    scale: torch.Tensor,
    shot_negatives: bool = False,
) -> torch.Tensor:
    """Mean loss over the query types. `other` holds only products that have such a title."""
    both = normalize(SERVED.image * photo + (1 - SERVED.image) * title, dim=-1)
    photos_only = photo_loss if shot_negatives else contrastive
    losses = [photos_only(photo, gallery, scale)]
    losses += [contrastive(q, gallery, scale) for q in (title, both)]
    if len(other):
        losses.append(cross_entropy(scale * other @ gallery.T, other_rows))
    return torch.stack(losses).mean()


def add_lora(encoder: Encoder, config: Config) -> None:
    lora = LoraConfig(
        r=config.rank,
        lora_alpha=config.rank,
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=list(range(12 - config.layers, 12)),
        layers_pattern="layers",
    )
    encoder.model = get_peft_model(encoder.model, lora)


def prepared(
    encoder: Encoder,
    products: Sequence[Product],
    queries: Sequence[Sequence[ImageRef]],
    images: Path,
    config: Config,
    epoch: int,
    order: Iterator[Pairs],
) -> Iterator[tuple[list[int], Any, Any, Any, Any]]:
    """Decode, crop and tokenize on worker threads, a few batches ahead of the GPU."""

    def prepare(step: int, pairs: Pairs) -> tuple[list[int], Any, Any, Any, Any]:
        rows = [row for row, _ in pairs]
        rng = np.random.default_rng([config.seed, epoch, step])
        group = [products[row] for row in rows]
        crops = [
            random_crop(decode_image((images / queries[row][k].path).read_bytes()), rng)
            for row, k in pairs
        ]
        gallery = [decode_image((images / p.gallery_image.path).read_bytes()) for p in group]
        others = [p.title_other for p in group if p.title_other]
        return (
            rows,
            encoder.image_inputs(crops),
            encoder.image_inputs(gallery),
            encoder.text_inputs([p.title for p in group]),
            encoder.text_inputs(others) if others else None,
        )

    with ThreadPoolExecutor(4) as pool:
        waiting = []
        for step, pairs in enumerate(order):
            waiting.append(pool.submit(prepare, step, pairs))
            if len(waiting) > 6:
                yield waiting.pop(0).result()
        for future in waiting:
            yield future.result()


def train(
    config: Config,
    benchmark: Path,
    images: Path,
    output: Path,
    max_steps: int | None = None,
    validate: bool = True,
    groups: Path = SHOT_GROUPS,
) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    products = training_products(benchmark)
    queries: list[tuple[ImageRef, ...]] = [(p.query_image,) for p in products]
    if config.all_photos:
        queries = query_photos(products, training_photos(benchmark))
    shots = shot_groups(queries, groups) if config.same_shot else None

    def order(epoch: int) -> Iterator[Pairs]:
        if shots is not None:
            return shot_batches(shots, config.batch, np.random.default_rng([config.seed, epoch]))
        counts = [len(refs) for refs in queries] if config.all_photos else None
        return photo_batches(products, config.batch, (config.seed, epoch), config.same_type, counts)

    validation = [p for p in load_manifest(benchmark) if p.split == "validation"]
    held_out = HeldOut(validation)
    encoder = Encoder()
    add_lora(encoder, config)
    model, device = encoder.model, encoder.device
    learned = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(learned, lr=config.learning_rate, weight_decay=0.01)
    steps = config.epochs * (len(products) // config.batch)
    warmup = max(1, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))),
    )
    scale = model.logit_scale.exp().detach()
    teacher = None
    if config.teacher_weight:
        saved = np.load(output / "teacher.npz")
        if saved["ids"].tolist() != [p.product_id for p in products]:
            raise ValueError("teacher.npz was made for other products")
        teacher = {key: torch.from_numpy(saved[key]).to(device) for key in saved if key != "ids"}

    def vectors(inputs: Any, kind: str) -> torch.Tensor:
        # Half precision in the layers, full precision for the similarities and the loss.
        with torch.autocast(device, torch.float16, enabled=device != "cpu"):
            features = getattr(model, f"get_{kind}_features")(**inputs.to(device))
        return normalize(getattr(features, "pooler_output", features).float(), dim=-1)

    history, done = [], 0
    for epoch in range(config.epochs):
        model.train()
        start, losses = time.perf_counter(), []
        for rows, query, gallery, title, other in prepared(
            encoder, products, queries, images, config, epoch, order(epoch)
        ):
            has_other = [i for i, row in enumerate(rows) if products[row].title_other]
            photo, catalog = vectors(query, "image"), vectors(gallery, "image")
            words = vectors(title, "text")
            foreign = vectors(other, "text") if other is not None else words[:0]
            loss = product_loss(
                photo,
                words,
                foreign,
                torch.tensor(has_other, device=device),
                catalog,
                scale,
                config.shot_negatives,
            )
            if teacher is not None:
                at = torch.tensor(rows, device=device)
                target = sum(
                    teacher[f"{m}_query"][at] @ teacher[f"{m}_gallery"][at].T
                    for m in ("siglip2", "pe")
                )
                loss = loss + config.teacher_weight * kl_div(
                    log_softmax(scale * photo @ catalog.T, dim=-1),
                    softmax(scale * target / 2, dim=-1),
                    reduction="batchmean",
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(learned, 1.0)
            optimizer.step()
            schedule.step()
            losses.append(loss.detach())
            done += 1
            if done % 20 == 0 or done == max_steps:
                rate = len(losses) * config.batch / (time.perf_counter() - start)
                recent = float(torch.stack(losses[-20:]).mean())
                print(f"step {done}/{steps} loss {recent:.4f} {rate:.0f} products/s", flush=True)
            if done == max_steps:
                return {}
        seconds = time.perf_counter() - start
        model.eval()
        entry: dict[str, Any] = {
            "epoch": epoch + 1,
            "loss": round(float(torch.stack(losses).mean()), 4),
            "train_seconds": round(seconds),
        }
        if validate:
            ranks = held_out.ranks(embed_products(encoder, validation, images), SERVED)
            entry["validation_mrr"] = mrr(ranks)
        history.append(entry)
        print(json.dumps(history[-1]), flush=True)
        model.save_pretrained(output / config.name / f"epoch-{epoch + 1}")
    weights = output / config.name / f"epoch-{config.epochs}" / "adapter_model.safetensors"
    return {
        "base_model": MODEL_VERSION,
        "config": asdict(config),
        "training_products": len(products),
        "learned_parameters": sum(p.numel() for p in learned),
        "adapter_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "history": history,
        "environment": environment(("numpy", "torch", "transformers", "peft")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=sorted(RUNS))
    parser.add_argument("--benchmark", type=Path, default=Path("benchmark"))
    parser.add_argument("--images", type=Path, default=Path("data/abo/images/small"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--max-steps", type=int, help="stop early, to check speed; writes nothing")
    parser.add_argument(
        "--seed",
        type=int,
        help=f"run for docs/SHORTCUT_PLAN.md: writes to {STUDY}/RUN-seedN and leaves validation "
        "to catalog_search.training.shortcut",
    )
    options = parser.parse_args()
    config, study = RUNS[options.run], options.seed is not None
    if study:
        config = replace(config, name=f"{config.name}-seed{options.seed}", seed=options.seed)
    folder = STUDY if study else "training"
    target = options.results / folder / f"{config.name}.json"
    if study and target.exists() and not options.max_steps:
        parser.error(f"{target} exists")
    result = train(
        config,
        options.benchmark,
        options.images,
        options.output / folder,
        options.max_steps,
        validate=not study,
    )
    if result:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
