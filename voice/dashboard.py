"""Read-only local console. The HTTP interface exposes no audio, logs or controls."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

WEB = Path(__file__).with_name("web")


def handler(work):
    class Console(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            if route == "/":
                body = (WEB / "index.html").read_bytes()
                mime = "text/html; charset=utf-8"
            elif route == "/status":
                p = work / "status.json"
                body = (
                    p.read_bytes()
                    if p.is_file()
                    else json.dumps(
                        {"state": "Waiting", "message": "Waiting for a worker"}
                    ).encode()
                )
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", mime)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'",
            )
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Console


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("experiments/field"))
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    print(f"Read-only dashboard on http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), handler(a.work)).serve_forever()
