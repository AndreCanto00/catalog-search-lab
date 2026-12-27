"""Write the static demo site. It holds only the files listed here, never a copy of a folder.

usage: uv run python demo/build.py [OUTPUT]     OUTPUT is replaced if an earlier build made it.
"""

import base64
import hashlib
import html
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image

from catalog_search.data.abo import load_manifest
from catalog_search.data.gallery import load_gallery
from catalog_search.evaluation.metrics import ranks_from_scores
from catalog_search.images import decode_image
from catalog_search.model import embedding_dir, read_adapter
from catalog_search.training.evaluate import reciprocal

HERE = Path(__file__).parent
WEB = Path("src/catalog_search/web")
IMAGES = Path("data/abo/images/small")
MODEL = Path("artifacts/exported-int8/photo.onnx")
PART = 60_000_000  # GitHub refuses files above 100 MB
SHOWN = 5

RUNTIME = "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz"
RUNTIME_SHA512 = (
    "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
)
RUNTIME_FILES = (
    "ort.webgpu.bundle.min.mjs",
    "ort-wasm-simd-threaded.asyncify.mjs",
    "ort-wasm-simd-threaded.asyncify.wasm",
)

# Query photos chosen by hand for readability: six of the searches that extra photos break and two
# of those that they fix.
CASES = {
    "4c/4c497c7f.jpg": "The back of a chair",
    "8f/8f095f87.jpg": "A text card for tea",
    "d6/d60369d9.jpg": "A piece of wicker",
    "e5/e574e6a9.jpg": "An earring on a silhouette",
    "a9/a9dc27b3.jpg": "The border of a towel",
    "02/02a845ff.jpg": "A bracelet on a silhouette",
    "f0/f0df31da.jpg": "The fabric of a cover",
    "3a/3a039a68.jpg": "The back of a jar",
}


def embeddings(benchmark: Path) -> Path:
    adapter = read_adapter(Path("models/random/epoch-3"))
    return embedding_dir(Path("artifacts"), benchmark, adapter)


def finding() -> tuple[dict[str, Any], set[str]]:
    """The stored searches of the validation split, and the photos that they show."""
    benchmark = Path("benchmark")
    everything, gallery = load_manifest(benchmark), load_gallery(benchmark)
    folder = embeddings(benchmark)
    kept = [row for row, product in enumerate(everything) if product.split == "validation"]
    at = np.cumsum([0, *(len(g.photos) - 1 for g in gallery)])
    query = np.load(folder / "query_image.npy")[kept]
    main = query @ np.load(folder / "gallery_image.npy")[kept].T
    others = np.load(folder / "gallery_other.npy", mmap_mode="r")
    every = main.copy()
    best_photo = np.zeros(main.shape, np.int32)  # 0 is the main photo
    for column, row in enumerate(kept):
        if at[row] == at[row + 1]:
            continue
        scores = query @ others[at[row] : at[row + 1]].T
        best = scores.max(axis=1)
        better = best > every[:, column]
        every[better, column] = best[better]
        best_photo[better, column] = scores.argmax(axis=1)[better] + 1

    target = np.arange(len(kept))
    ranks = {"one": ranks_from_scores(main, target), "all": ranks_from_scores(every, target)}
    broken = int(((ranks["one"] == 1) & (ranks["all"] != 1)).sum())
    mrr = {name: round(float(reciprocal(value).mean()), 4) for name, value in ranks.items()}
    known = json.loads(Path("experiments/gallery_photos/diagnosis.json").read_text())["tuned"]
    if (mrr["one"], mrr["all"], broken) != (
        known["photo_mrr_main_only"],
        known["photo_mrr_all_photos"],
        known["right_before_and_wrong_now"],
    ):
        raise SystemExit(f"The stored searches differ from diagnosis.json: {mrr}, {broken}")

    row_of = {everything[row].query_image.path: n for n, row in enumerate(kept)}
    shown: set[str] = set()

    def result(case: int, column: int, scores: Any, photo: int) -> dict[str, Any]:
        product = gallery[kept[column]]
        path = product.photos[photo].path
        shown.add(path)
        return {
            "title": html.unescape(everything[kept[column]].title),
            "photo": path,
            "score": round(float(scores[case, column]), 4),
            "right": column == case,
        }

    cases = []
    for path, label in CASES.items():
        case = row_of[path]
        shown.add(path)
        entry: dict[str, Any] = {"label": label, "photo": path}
        entry["product"] = result(case, case, main, 0)
        for name, scores in (("one", main), ("all", every)):
            top = np.argsort(-scores[case], kind="stable")[:SHOWN]
            entry[name] = {
                "rank": int((scores[case] > scores[case, case]).sum()) + 1,
                "top": [
                    result(case, c, scores, int(best_photo[case, c]) if name == "all" else 0)
                    for c in top.tolist()
                ],
            }
        cases.append(entry)
    totals = {
        "searches": len(kept),
        "mrr": mrr,
        "first": {name: int((value == 1).sum()) for name, value in ranks.items()},
        "broken": broken,
        "fixed": int(((ranks["one"] != 1) & (ranks["all"] == 1)).sum()),
    }
    return {"totals": totals, "cases": cases}, shown


def runtime(target: Path) -> None:
    """Copy ONNX Runtime Web from the npm registry, checked against the pinned digest."""
    cached = Path("artifacts/onnxruntime-web-1.31.1.tgz")
    if not cached.exists():
        cached.write_bytes(httpx.get(RUNTIME, timeout=120).raise_for_status().content)
    data = cached.read_bytes()
    if base64.b64encode(hashlib.sha512(data).digest()).decode() != RUNTIME_SHA512:
        raise SystemExit(f"{cached} does not match its pinned digest. Delete it and try again.")
    target.mkdir()
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for name in RUNTIME_FILES:
            member = archive.extractfile(f"package/dist/{name}")
            if member is None:
                raise SystemExit(f"{name} is not in {cached}")
            (target / name).write_bytes(member.read())


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def build(site: Path) -> None:
    stored, shown = finding()
    if site.exists():
        if not (site / "data/site.json").exists():
            raise SystemExit(f"{site} exists and is not an earlier build")
        shutil.rmtree(site)
    for name in ("data", "model"):
        (site / name).mkdir(parents=True)
    for name in ("index.html", "style.css", "app.js", "worker.js", "photo.js"):
        shutil.copyfile(HERE / "web" / name, site / name)
    for name in ("icon.svg", "archivo-narrow-600.woff2", "archivo-narrow-OFL.txt"):
        shutil.copyfile(WEB / name, site / name)
    for name in ("onnxruntime-MIT.txt", "Apache-2.0.txt"):
        shutil.copyfile(HERE / "licenses" / name, site / name)
    runtime(site / "runtime")

    write_json(site / "data/finding.json", stored)

    benchmark = Path("benchmark")
    products = load_manifest(benchmark)
    folder = embeddings(benchmark)
    vectors = np.load(folder / "gallery_image.npy")
    # 16 bits: with 8, the first result changes for 2.5% of 200 validation photos.
    largest = np.abs(vectors).max(axis=1, keepdims=True)
    rounded = np.round(vectors * 32767 / largest).astype("<i2")
    (site / "data/vectors.bin").write_bytes(rounded.tobytes())
    write_json(
        site / "data/products.json",
        [[html.unescape(p.title), p.gallery_image.path] for p in products],
    )

    # After loading, the page runs the model once on these pixels, to find a device that computes
    # wrong numbers. They are not a JPEG file, because browsers decode those slightly differently.
    photo = decode_image((IMAGES / products[0].query_image.path).read_bytes())
    pixels = np.asarray(photo.resize((224, 224), Image.Resampling.BILINEAR))
    (site / "data/check-pixels.bin").write_bytes(pixels.tobytes())
    np.load(folder / "query_image.npy")[0].astype("<f4").tofile(site / "data/check.bin")
    for path in sorted(shown | {p.gallery_image.path for p in products}):
        (site / "images" / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(IMAGES / path, site / "images" / path)

    model = MODEL.read_bytes()
    parts = [model[start : start + PART] for start in range(0, len(model), PART)]
    for number, part in enumerate(parts):
        (site / f"model/photo.{number}").write_bytes(part)
    write_json(
        site / "data/site.json",
        {
            "model": hashlib.sha256(model).hexdigest(),
            "parts": [len(part) for part in parts],
            "products": len(products),
            "size": vectors.shape[1],
        },
    )

    files = sorted(path for path in site.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    for path in files:
        digest.update(f"{path.relative_to(site)} ".encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    size = sum(path.stat().st_size for path in files) / 1e6
    print(json.dumps(stored["totals"]))
    print(f"{site}: {len(files)} files, {size:.0f} MB, digest {digest.hexdigest()[:16]}")


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/demo-site"))
