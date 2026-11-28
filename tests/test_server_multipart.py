"""Tests for the stdlib multipart/form-data parser.

Builds bodies by hand so the parser is exercised without the OpenAI SDK.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.server.multipart import parse_content_type, parse_multipart


def assert_case(name: str, ok: bool, detail: str = "") -> None:
    if not ok:
        raise AssertionError(f"{name} failed{(': ' + detail) if detail else ''}")
    print(f"ok  {name}{(' — ' + detail) if detail else ''}")


BOUNDARY = "----abc123"


def build_body(parts: list[tuple[str, str, bytes | None]]) -> bytes:
    chunks: list[bytes] = []
    for name, filename, data in parts:
        chunks.append(b"--" + BOUNDARY.encode())
        disposition = f'Content-Disposition: form-data; name="{name}"'
        if filename is not None:
            disposition += f'; filename="{filename}"'
        chunks.append(disposition.encode())
        if filename is not None:
            chunks.append(b"Content-Type: image/png")
        chunks.append(b"")
        chunks.append(data if data is not None else b"")
    chunks.append(b"--" + BOUNDARY.encode() + b"--")
    chunks.append(b"")
    return b"\r\n".join(chunks)


def test_parse_content_type() -> None:
    assert_case(
        "extracts boundary",
        parse_content_type(f"multipart/form-data; boundary={BOUNDARY}") == BOUNDARY,
    )
    assert_case(
        "quoted boundary",
        parse_content_type(f'multipart/form-data; boundary="{BOUNDARY}"') == BOUNDARY,
    )
    assert_case("non-multipart returns None", parse_content_type("application/json") is None)


def test_parse_text_fields() -> None:
    body = build_body([("prompt", None, b"a red fox"), ("seconds", None, b"8")])
    form = parse_multipart(body, BOUNDARY)
    assert_case("prompt field", form.fields.get("prompt") == "a red fox")
    assert_case("seconds field", form.fields.get("seconds") == "8")
    assert_case("no files", form.files == {})


def test_parse_file_part() -> None:
    payload = b"\x89PNG\r\n\x1a\n fake bytes"
    body = build_body([("prompt", None, b"x"), ("input_reference", "ref.png", payload)])
    form = parse_multipart(body, BOUNDARY)
    assert_case("file parsed", "input_reference" in form.files)
    ref = form.files["input_reference"]
    assert_case("filename kept", ref.filename == "ref.png")
    assert_case("content type kept", ref.content_type == "image/png")
    assert_case("bytes preserved", ref.data == payload)
    assert_case("text field still parsed", form.fields.get("prompt") == "x")


def main() -> int:
    test_parse_content_type()
    test_parse_text_fields()
    test_parse_file_part()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())