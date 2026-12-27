"""Compare the demo in a real browser with Python on validation photos, and record the result.

usage: uv run python demo/check.py DEVICE COUNT OUTPUT [safari]     DEVICE is webgpu or wasm.

Chrome runs without a window. Safari opens a tab, which can be closed afterwards.
"""

import functools
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

from catalog_search.data.abo import load_manifest
from catalog_search.exported import ExportedEncoder
from catalog_search.images import decode_image
from catalog_search.model import ExportedFiles, embedding_dir, read_adapter

SITE, IMAGES = Path("artifacts/demo-site"), Path("data/abo/images/small")
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
PAGE = """<!doctype html><script type="module">
const [device, paths] = SETTINGS;
const worker = new Worker("/worker.js", { type: "module" });
const ask = (message) => new Promise((resolve, reject) => {
  worker.onmessage = ({ data }) => data.type === "done" ? resolve(data)
    : data.type === "failed" && reject(new Error(data.message));
  worker.postMessage(message);
});
const out = { agent: navigator.userAgent, results: [] };
try {
  const start = performance.now();
  await ask({ type: "load", device });
  out.load_seconds = (performance.now() - start) / 1000;
  for (const path of paths) {
    const photo = await (await fetch(`/check/${path}`)).blob();
    const { hits, vector, milliseconds } = await ask({ type: "search", photo, count: 10 });
    out.results.push({ rows: hits.map((hit) => hit.row), vector: [...vector], milliseconds });
  }
} catch (error) { out.error = String(error); }
await fetch("/report", { method: "POST", body: JSON.stringify(out) });
</script>"""


def main() -> None:
    device, count, output = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    products = load_manifest(Path("benchmark"))
    kept = [row for row, product in enumerate(products) if product.split == "validation"]
    chosen = np.random.default_rng(0).choice(kept, count, replace=False).tolist()
    paths = [products[row].query_image.path for row in chosen]
    report: dict[str, Any] = {}
    finished = threading.Event()

    class Handler(http.server.SimpleHTTPRequestHandler):
        extensions_map = {  # noqa: RUF012
            **http.server.SimpleHTTPRequestHandler.extensions_map,
            ".mjs": "text/javascript",
            ".wasm": "application/wasm",
        }

        def do_GET(self) -> None:
            if self.path == "/check.html":
                body = PAGE.replace("SETTINGS", json.dumps([device, paths])).encode()
            elif self.path.startswith("/check/") and self.path[7:] in paths:
                body = (IMAGES / self.path[7:]).read_bytes()
            else:
                return super().do_GET()
            self.send_response(200)
            self.send_header("Content-Type", "text/html" if body[:1] == b"<" else "image/jpeg")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            report.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()
            finished.set()

        def log_message(self, *_: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(SITE))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    profile = tempfile.mkdtemp()
    options = ["--headless=new", f"--user-data-dir={profile}", "--no-first-run"]
    page = f"http://127.0.0.1:{server.server_port}/check.html"
    safari = sys.argv[4:] == ["safari"]
    command = ["open", "-a", "Safari", page] if safari else [CHROME, *options, page]
    browser = subprocess.Popen(  # noqa: S603
        command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        if not finished.wait(300) or "error" in report:
            raise SystemExit(f"The browser did not finish: {report.get('error', 'timeout')}")
    finally:
        browser.terminate()
        browser.wait()
        server.shutdown()
        shutil.rmtree(profile, ignore_errors=True)

    benchmark = Path("benchmark")
    adapter = read_adapter(Path("models/random/epoch-3"))
    folder = embedding_dir(Path("artifacts"), benchmark, adapter)
    gallery = np.load(folder / "gallery_image.npy")
    encoder = ExportedEncoder(ExportedFiles.inside(Path("artifacts/exported-int8")))
    photos = [decode_image((IMAGES / path).read_bytes()) for path in paths]
    exported = np.concatenate([encoder.run_image(encoder.image_inputs([p])) for p in photos])
    served = np.load(folder / "query_image.npy")[chosen]
    browser_vectors = np.array([r["vector"] for r in report["results"]], np.float32)
    first = np.array([r["rows"][0] for r in report["results"]])
    times = [r["milliseconds"] for r in report["results"]]
    cosines = (browser_vectors * exported).sum(axis=1)
    summary = {
        "browser": report["agent"],
        "device": device,
        "photos": count,
        "same_first_as_python_8_bit": float((first == (exported @ gallery.T).argmax(1)).mean()),
        "same_first_as_python_full": float((first == (served @ gallery.T).argmax(1)).mean()),
        "lowest_cosine_with_python_8_bit": round(float(cosines.min()), 5),
        "python_8_bit_same_first_as_python_full": float(
            ((exported @ gallery.T).argmax(1) == (served @ gallery.T).argmax(1)).mean()
        ),
        "right_product_first": {
            "browser": float((first == chosen).mean()),
            "python_8_bit": float(((exported @ gallery.T).argmax(1) == chosen).mean()),
            "python_full": float(((served @ gallery.T).argmax(1) == chosen).mean()),
        },
        "load_seconds_from_local_server": round(report["load_seconds"], 1),
        "search_ms": {f"p{q}": round(float(np.percentile(times, q)), 1) for q in (50, 95)},
    }
    output.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
