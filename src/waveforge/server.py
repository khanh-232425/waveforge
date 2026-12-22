"""Single-user loopback server. Browser retains source files between requests."""

import hashlib
import json
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from waveforge.studio import preview, read_clip, render, save

runs: dict[str, Path] = {}


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, status=200, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path not in ("/", "/studio.js", "/studio.css"):
            return self.send_error(404)
        self.reply(
            (Path(__file__).parent / "web" / (self.path[1:] or "studio.html")).read_bytes(),
            mime={"/": "text/html", "/studio.js": "text/javascript", "/studio.css": "text/css"}[
                self.path
            ],
        )

    def do_POST(self):
        if (
            self.headers.get("Origin") not in ("http://localhost:8551", "http://127.0.0.1:8551")
            or "X-Settings" not in self.headers
        ):
            return self.send_error(403)
        try:
            options = json.loads(unquote(self.headers["X-Settings"]))
            size = int(self.headers["Content-Length"])
            if size > 128 * 1024**2 or size <= 0:
                raise ValueError("Choose a nonempty file up to 128 MiB")
            data = self.rfile.read(size)
            key = (
                hashlib.sha256(data).hexdigest()
                + ":"
                + options["name"]
                + ":"
                + str(options["copy"])
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "clip.wav"
                path.write_bytes(data)
                audio = read_clip(path)
            response = dict(key=key, rate=audio.sample_rate, channels=len(audio.samples))
            if self.path != "/inspect":
                if options["key"] != key:
                    raise ValueError("File changed. Import again.")
                settings = options["settings"]
                result = render(audio, key, **settings)
                if self.path == "/preview":
                    response = dict(
                        original=preview(render(audio, key, {})), edited=preview(result)
                    )
                elif self.path == "/save":
                    run = options["run"]
                    if run not in runs:
                        root = Path.cwd() / "exports"
                        root.mkdir(exist_ok=True)
                        runs[run] = Path(tempfile.mkdtemp(prefix="batch-", dir=root))
                    folder = Path(tempfile.mkdtemp(prefix="clip-", dir=runs[run]))
                    save(folder, options["name"], result, dict(settings, key=key))
                    response = dict(folder=str(runs[run]))
        except Exception as exc:
            return self.reply(json.dumps(str(exc)[:450]).encode(), 400)
        self.reply(json.dumps(response).encode())


def main() -> None:
    print("Open http://localhost:8551", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8551), Handler).serve_forever()
