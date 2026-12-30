"""ROC-only HTTP service that loads and runs the book-spine SAM3 model only."""
from __future__ import annotations

import json
import os
import signal
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from detection.pro_handbook.sam3_runtime.service.model_loader import load_model
from detection.pro_handbook.sam3_runtime.service.predictor import infer_to_npz


HOST = "127.0.0.1"
PORT = int(os.getenv("ROC_SAM3_SPINE_PORT", "8766"))
STATE = {
    "loaded": None,
    "error": None,
    "started": time.time(),
    "model_load_count": 0,
    "inference_count": 0,
}
INFERENCE_LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path != "/health":
            self._send(404, {"error": "not found"})
            return
        loaded = STATE["loaded"]
        self._send(
            200 if loaded else 503,
            {
                "ready": bool(loaded),
                "error": STATE["error"],
                "capabilities": ["roc_book_spine_only"],
                "model_role": "book_spine",
                "book_spine_model_loaded": bool(loaded),
                "book_end_model_loaded": False,
                "model_load_count": STATE["model_load_count"],
                "book_spine_inference_count": STATE["inference_count"],
                "book_end_inference_count": 0,
                "uptime_seconds": time.time() - STATE["started"],
            },
        )

    def do_POST(self) -> None:
        request_id = self.headers.get("X-Request-ID", str(uuid.uuid4()))
        if self.path != "/infer":
            self._send(404, {"request_id": request_id, "error": "not found"})
            return
        if not STATE["loaded"]:
            self._send(
                503,
                {"request_id": request_id, "error": STATE["error"] or "model not loaded"},
            )
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > 65536:
                raise ValueError("invalid request size")
            body = json.loads(self.rfile.read(size))
            input_path = Path(body["input_npy"]).resolve()
            output_path = Path(body["output_npz"]).resolve()
            allowed_roots = (Path("/tmp").resolve(), Path("/dev/shm").resolve())
            if not any(
                input_path.is_relative_to(root) and output_path.is_relative_to(root)
                for root in allowed_roots
            ):
                raise ValueError("I/O paths must be under /tmp or /dev/shm")
            with INFERENCE_LOCK:
                metadata = infer_to_npz(
                    STATE["loaded"],
                    input_path,
                    output_path,
                    "book spine",
                )
                STATE["inference_count"] += 1
            self._send(
                200,
                {
                    "request_id": request_id,
                    "output_npz": str(output_path),
                    "model_role": "book_spine",
                    "book_spine_inference_count": 1,
                    "book_end_inference_count": 0,
                    **metadata,
                },
            )
        except Exception as exc:
            self._send(400, {"request_id": request_id, "error": str(exc)})

    def log_message(self, format_string: str, *args: object) -> None:
        print(format_string % args, flush=True)


def main() -> None:
    try:
        # Deliberately no warm-up inference: the one ROC image request is the
        # service's only inference.  No book-end model is loaded or referenced.
        STATE["loaded"] = load_model()
        STATE["model_load_count"] = 1
    except Exception as exc:
        STATE["error"] = str(exc)
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    signal.signal(
        signal.SIGTERM,
        lambda *_: threading.Thread(target=server.shutdown, daemon=True).start(),
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
