"""Routing and job-lifecycle tests for the Videos API app.

Uses a fake renderer and a real background JobStore, so create -> poll ->
content works end to end without MLX, ffmpeg or a model. Exercises auth,
validation errors, list/delete, and the download contract.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.server.app import Request, VideoApp
from minimax_h3_mlx.server.jobs import JobStore


def assert_case(name: str, ok: bool, detail: str = "") -> None:
    if not ok:
        raise AssertionError(f"{name} failed{(': ' + detail) if detail else ''}")
    print(f"ok  {name}{(' — ' + detail) if detail else ''}")


class FakeRenderer:
    def render(self, request) -> bytes:
        return b"FAKE-MP4-BYTES"


def make_app(*, api_key: str | None = None) -> VideoApp:
    store = JobStore(FakeRenderer())
    return VideoApp(store, default_model="minimax-h3", api_key=api_key)


def json_of(response) -> dict:
    return json.loads(response.body.decode("utf-8"))


def wait_for(store: JobStore, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = store.get(job_id)
        if job is not None and job.status in ("completed", "failed"):
            return job.video()
        time.sleep(0.01)
    raise AssertionError("job did not finish in time")


def test_health_and_models() -> None:
    app = make_app()
    health = app.handle(Request("GET", "/health"))
    assert_case("health 200", health.status == 200)
    assert_case("health model", json_of(health)["model"] == "minimax-h3")
    models = app.handle(Request("GET", "/v1/models"))
    data = json_of(models)["data"]
    assert_case("models list", any(m["id"] == "minimax-h3" for m in data))


def test_create_poll_content() -> None:
    app = make_app()
    created = app.handle(
        Request("POST", "/v1/videos", body=json.dumps({"prompt": "a fox", "seconds": "8"}).encode())
    )
    assert_case("create 200", created.status == 200)
    job = json_of(created)
    assert_case("object video", job["object"] == "video")
    assert_case("starts queued", job["status"] in ("queued", "in_progress", "completed"))
    job_id = job["id"]

    final = wait_for(app.store, job_id)
    assert_case("completed", final["status"] == "completed")
    assert_case("progress 100", final["progress"] == 100)

    content = app.handle(Request("GET", f"/v1/videos/{job_id}/content"))
    assert_case("content 200", content.status == 200)
    assert_case("content bytes", content.body == b"FAKE-MP4-BYTES")
    assert_case("content type video", content.content_type == "video/mp4")


def test_retrieve_list_delete() -> None:
    app = make_app()
    job = json_of(app.handle(Request("POST", "/v1/videos", body=json.dumps({"prompt": "x"}).encode())))
    job_id = job["id"]
    wait_for(app.store, job_id)

    retrieved = app.handle(Request("GET", f"/v1/videos/{job_id}"))
    assert_case("retrieve 200", retrieved.status == 200)
    listing = json_of(app.handle(Request("GET", "/v1/videos")))
    assert_case("list contains job", any(v["id"] == job_id for v in listing["data"]))
    deleted = app.handle(Request("DELETE", f"/v1/videos/{job_id}"))
    assert_case("delete 200", deleted.status == 200)
    assert_case("delete flag", json_of(deleted)["deleted"] is True)
    missing = app.handle(Request("GET", f"/v1/videos/{job_id}"))
    assert_case("retrieve after delete 404", missing.status == 404)


def test_validation_and_errors() -> None:
    app = make_app()
    bad = app.handle(Request("POST", "/v1/videos", body=json.dumps({"prompt": ""}).encode()))
    assert_case("empty prompt 400", bad.status == 400)
    assert_case("error shape", "error" in json_of(bad))
    bad_size = app.handle(
        Request("POST", "/v1/videos", body=json.dumps({"prompt": "x", "size": "huge"}).encode())
    )
    assert_case("bad size 400", bad_size.status == 400)
    not_found = app.handle(Request("GET", "/v1/videos/nope"))
    assert_case("missing video 404", not_found.status == 404)
    unknown = app.handle(Request("GET", "/v1/other"))
    assert_case("unknown route 404", unknown.status == 404)


def test_content_before_ready_is_409() -> None:
    store = JobStore(FakeRenderer(), autostart=False)  # never drains the queue
    app = VideoApp(store, default_model="minimax-h3")
    job = json_of(app.handle(Request("POST", "/v1/videos", body=json.dumps({"prompt": "x"}).encode())))
    content = app.handle(Request("GET", f"/v1/videos/{job['id']}/content"))
    assert_case("content before ready 409", content.status == 409)


def test_auth_required() -> None:
    app = make_app(api_key="secret")
    unauth = app.handle(Request("POST", "/v1/videos", body=json.dumps({"prompt": "x"}).encode()))
    assert_case("missing key 401", unauth.status == 401)
    ok = app.handle(
        Request(
            "POST",
            "/v1/videos",
            headers={"Authorization": "Bearer secret"},
            body=json.dumps({"prompt": "x"}).encode(),
        )
    )
    assert_case("valid key passes", ok.status == 200)


def main() -> int:
    test_health_and_models()
    test_create_poll_content()
    test_retrieve_list_delete()
    test_validation_and_errors()
    test_content_before_ready_is_409()
    test_auth_required()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())