"""Preprocess the evaluation queries of a release once, so that only the model is measured later."""

import sys
from pathlib import Path

import numpy as np

from catalog_search.artifacts import load_artifact
from catalog_search.data.abo import load_manifest
from catalog_search.encoder import Encoder
from catalog_search.images import decode_image

artifacts, version, images, benchmark, out = (
    Path(sys.argv[1]),
    sys.argv[2],
    *(Path(a) for a in sys.argv[3:6]),
)
known = load_artifact(artifacts, version).evaluation
products = {p.product_id: p for p in load_manifest(benchmark)}
encoder = Encoder("cpu")
photos = [
    decode_image((images / products[i].query_image.path).read_bytes())
    for i in known.product_ids.tolist()
]
pixels = [encoder.image_inputs([photo]).pixel_values.numpy() for photo in photos]
np.save(out / "photo.npy", np.concatenate(pixels))
for name, texts in (("title", known.titles), ("other", known.titles_other)):
    np.save(out / f"{name}.npy", encoder.text_inputs(texts.tolist()).input_ids.numpy())
np.savez(
    out / "reference.npz",
    photo=known.photo_vectors,
    title=known.title_vectors,
    other=known.title_other_vectors,
)
