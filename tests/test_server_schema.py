"""Validation and serialization tests for the Videos API wire contract.

Import-light: never loads MLX or the pipeline. Verifies OpenAI ``size`` /
``seconds`` parsing, request validation, and the Video object shape.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.server.schema import (
    RequestError,
    build_create_request,
    parse_seconds,
    parse_size,
    serialize_video,
)


def assert_case(name: str, ok: bool, detail: str = "") -> None:
    if not ok:
        raise AssertionError(f"{name} failed{(': ' + detail) if detail else ''}")
    print(f"ok  {name}{(' — ' + detail) if detail else ''}")


def expect_request_error(name: str, fn) -> None:
    try:
        fn()
    except RequestError:
        assert_case(name, True)
        return
    raise AssertionError(f"{name} expected RequestError")


def test_parse_size() -> None:
    assert_case("default size", parse_size(None) == (1280, 736))
    assert_case("parses 720x1280 snaps to grid", parse_size("720x1280") == (736, 1280))
    assert_case("case insensitive x", parse_size("1792X1024") == (1792, 1024))
    assert_case("already on grid kept", parse_size("1280x704") == (1280, 704))
    expect_request_error("rejects garbage", lambda: parse_size("big"))
    expect_request_error("rejects zero", lambda: parse_size("0x1280"))


def test_parse_seconds() -> None:
    assert_case("default seconds", parse_seconds(None) == 5.0)
    assert_case("string seconds", parse_seconds("8") == 8.0)
    assert_case("numeric seconds", parse_seconds(12) == 12.0)
    expect_request_error("rejects negative", lambda: parse_seconds("-4"))
    expect_request_error("rejects non-number", lambda: parse_seconds("soon"))


def test_build_create_request() -> None:
    req = build_create_request(
        {"prompt": "a red fox", "size": "1280x720", "seconds": "8", "model": "sora-2"},
        default_model="minimax-h3",
        allowed_models={"minimax-h3", "sora-2"},
    )
    assert_case("prompt kept", req.prompt == "a red fox")
    assert_case("model kept", req.model == "sora-2")
    assert_case("seconds parsed", req.seconds == 8.0)
    assert_case("size snapped to grid", req.size == "1280x736")
    expect_request_error("rejects empty prompt", lambda: build_create_request({"prompt": "  "}, default_model="m"))
    expect_request_error(
        "rejects unserved model",
        lambda: build_create_request({"prompt": "x", "model": "other"}, default_model="m", allowed_models={"m"}),
    )
    default_model_req = build_create_request({"prompt": "x"}, default_model="minimax-h3")
    assert_case("default model applied", default_model_req.model == "minimax-h3")
    extra_req = build_create_request({"prompt": "x", "steps": "9"}, default_model="m")
    assert_case("unknown fields preserved in extra", extra_req.extra.get("steps") == "9")


def test_serialize_video() -> None:
    job = {
        "id": "video_1",
        "model": "minimax-h3",
        "status": "queued",
        "progress": 0,
        "created_at": 1712697600,
        "completed_at": None,
        "prompt": "a calico cat",
        "size": "1280x720",
        "seconds": "8",
    }
    video = serialize_video(job)
    assert_case("object literal", video["object"] == "video")
    assert_case("seconds stringified", video["seconds"] == "8")
    assert_case("error defaults null", video["error"] is None)
    assert_case("remixed defaults null", video["remixed_from_video_id"] is None)


def main() -> int:
    test_parse_size()
    test_parse_seconds()
    test_build_create_request()
    test_serialize_video()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())