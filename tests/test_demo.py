"""The public demo prepares photos in JavaScript. They must equal what Python gives the model."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PHOTO_JS = Path(__file__).parents[1] / "demo/web/photo.js"
SCRIPT = """
import { readFileSync, writeFileSync } from "node:fs";
const { resize, toInput } = await import(process.argv[1]);
const [folder, width, height] = process.argv.slice(2);
const rgb = resize(readFileSync(`${folder}/in`), +width, +height, 3);
writeFileSync(`${folder}/rgb`, rgb);
writeFileSync(`${folder}/input`, new Uint8Array(toInput(rgb).buffer));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
@pytest.mark.parametrize(
    ("width", "height"), [(256, 256), (256, 171), (224, 224), (97, 256), (1, 3), (1500, 1001)]
)
def test_browser_resize_equals_pillow(width: int, height: int, tmp_path: Path) -> None:
    pixels = np.random.default_rng(0).integers(0, 256, (height, width, 3), np.uint8)
    (tmp_path / "in").write_bytes(pixels.tobytes())
    command = ["node", "--input-type=module", "-e", SCRIPT, PHOTO_JS.as_uri()]
    subprocess.run([*command, str(tmp_path), str(width), str(height)], check=True)
    expected = np.asarray(Image.fromarray(pixels).resize((224, 224), Image.Resampling.BILINEAR))
    actual = np.frombuffer((tmp_path / "rgb").read_bytes(), np.uint8).reshape(224, 224, 3)
    np.testing.assert_array_equal(actual, expected)
    model_input = np.frombuffer((tmp_path / "input").read_bytes(), "<f4").reshape(3, 224, 224)
    wanted = (expected.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)
    np.testing.assert_allclose(model_input, wanted, atol=1e-6)


def test_build_copies_nothing_from_private_or_document_folders() -> None:
    source = (PHOTO_JS.parents[1] / "build.py").read_text()
    for word in ("docs/", "copytree"):
        assert word not in source, json.dumps(word)
