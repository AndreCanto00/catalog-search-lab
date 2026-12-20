"""CLI and small HTTP service. One process serves one loaded snapshot at a time."""

import argparse
import base64
import binascii
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .core import SearchIndex, build_snapshot

MAX_BODY = 2_000_000


def handler_for(index: SearchIndex):
    lock = threading.RLock()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: int, payload: dict):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/healthz":
                self.respond(200, {"status": "ok", "version": index.version})
            else:
                self.respond(404, {"error": "Not found"})

        def do_POST(self):
            if self.path != "/v1/search":
                return self.respond(404, {"error": "Not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > MAX_BODY:
                    return self.respond(413, {"error": "Body must be 1..2000000 bytes"})
                body = json.loads(self.rfile.read(length))
                raw = (
                    base64.b64decode(body["image_base64"], validate=True)
                    if "image_base64" in body
                    else None
                )
                if raw is not None and len(raw) > 1_000_000:
                    return self.respond(413, {"error": "Image too large"})
                with lock:
                    index.reload()
                    result = index.search(body.get("text", ""), raw, body.get("limit", 5))
                self.respond(200, result)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError, binascii.Error) as exc:
                self.respond(400, {"error": str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("catalog", type=Path)
    build.add_argument("--store", type=Path, default=Path(".index"))
    search = sub.add_parser("search")
    search.add_argument("query")
    search.add_argument("--store", type=Path, default=Path(".index"))
    serve = sub.add_parser("serve")
    serve.add_argument("--store", type=Path, default=Path(".index"))
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "build":
        print(build_snapshot(args.catalog, args.store))
    elif args.command == "search":
        print(json.dumps(SearchIndex(args.store).search(args.query), indent=2))
    else:
        index = SearchIndex(args.store)
        print(f"Serving snapshot {index.version} on :{args.port}")
        ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(index)).serve_forever()


if __name__ == "__main__":
    main()
