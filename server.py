"""Tiny stdlib server for the BenchReset local UI. No dependencies.

Run:  python3 server.py [port]     (default 8765)
Then open http://127.0.0.1:8765
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from benchreset.dataset import CATALOG, generate
from benchreset.diff import apply_corrections, diff_inventories
from benchreset.model_adapter import MockAdapter

DATA = ROOT / "data"
if not (DATA / "manifest.json").exists():
    generate(DATA)
ADAPTER = MockAdapter(DATA / "recorded")
MANIFEST = json.loads((DATA / "manifest.json").read_text())
REF_GT = MANIFEST["scenes"]["reference"]["items"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body, ctype="application/json", status=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self._send((ROOT / "web" / "index.html").read_text(),
                       "text/html; charset=utf-8")
        elif url.path == "/api/scenes":
            self._send({"catalog": CATALOG,
                        "scenes": {k: v["note"] for k, v in
                                   MANIFEST["scenes"].items()}})
        elif url.path == "/api/analyze":
            scene = parse_qs(url.query).get("scene", ["clean_match"])[0]
            if scene not in MANIFEST["scenes"]:
                self._send({"error": "unknown scene"}, status=404)
                return
            inv = ADAPTER.analyze(DATA / "scenes" / f"{scene}.png", CATALOG)
            report = diff_inventories(REF_GT, inv.items)
            self._send({"scene": scene, "inventory": inv.to_dict(),
                        "report": report,
                        "ground_truth": MANIFEST["scenes"][scene]["items"]})
        elif url.path.startswith("/scenes/"):
            name = Path(url.path).name
            path = DATA / "scenes" / name
            if path.exists() and path.suffix == ".png":
                self._send(path.read_bytes(), "image/png")
            else:
                self._send({"error": "not found"}, status=404)
        else:
            self._send({"error": "not found"}, status=404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/correct":
            self._send({"error": "not found"}, status=404)
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        final = apply_corrections(payload["report"], payload["corrections"])
        self._send({"final": final})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"BenchReset UI at http://127.0.0.1:{port}  (adapter: {ADAPTER.name})")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
