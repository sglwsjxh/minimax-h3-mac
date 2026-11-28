"""End-to-end test for the stdlib HTTP adapter.

Starts a real ThreadingHTTPServer on an ephemeral port and drives it with
``urllib`` so the httpd glue (headers, content-length, multipart upload) is
exercised without MLX. The renderer is a fake, so no model is loaded.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.server.app import VideoApp
from minimax_h3_mlx.server.httpd import make_server
from minimax_h3_mlx.server.jobs import JobStore


def assert_case(name: str, ok: bool, detail: str = "") -> None:
    if not ok:
        raise AssertionError(f"{name} failed{(': ' + detail) if detail else ''}")
    print(f"ok  {name}{(' — ' + detail) if detail else ''}")


class FakeRenderer:
    def render(self, request) -> bytes:
        return b"MP4DATA"


def main() -> int:
    store = JobStore(FakeRenderer())
    app = VideoApp(store, default_model="minimax-h3")
    httpd = make_server(app, host="127.0.0.1", port=0)
    host, port = httpd.server_address
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(base + "/health", timeout=5) as resp:
            payload = json.loads(resp.read().decode())
        assert_case("health over http", payload["status"] == "ok")

        body = json.dumps({"prompt": "a fox", "seconds": "8"}).encode()
        req = urllib.request.Request(
            base + "/v1/videos", data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            job = json.loads(resp.read().decode())
        assert_case("create over http", job["object"] == "video")
        job_id = job["id"]

        deadline = time.time() + 5
        status = job["status"]
        while time.time() < deadline and status not in ("completed", "failed"):
            time.sleep(0.02)
            with urllib.request.urlopen(base + f"/v1/videos/{job_id}", timeout=5) as resp:
                status = json.loads(resp.read().decode())["status"]
        assert_case("job completed over http", status == "completed")

        with urllib.request.urlopen(base + f"/v1/videos/{job_id}/content", timeout=5) as resp:
            data = resp.read()
        assert_case("content bytes over http", data == b"MP4DATA")
    finally:
        httpd.shutdown()
        httpd.server_close()
        store.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())