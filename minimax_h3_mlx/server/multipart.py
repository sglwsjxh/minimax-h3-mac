"""Minimal ``multipart/form-data`` parser for the Videos API.

The OpenAI SDK uploads ``POST /v1/videos`` as multipart/form-data. This parser
covers the subset the API needs: text fields plus a single optional file part
(``input_reference``). It uses only the standard library so the server has no
third-party dependency.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_BOUNDARY_RE = re.compile(r'boundary="?([^";]+)"?', re.IGNORECASE)


@dataclass
class FilePart:
    filename: str
    content_type: str | None
    data: bytes


@dataclass
class MultipartForm:
    fields: dict[str, str]
    files: dict[str, FilePart]


def parse_content_type(content_type: str) -> str | None:
    """Return the multipart boundary from a Content-Type header, or ``None``."""

    if not content_type or "multipart/form-data" not in content_type.lower():
        return None
    match = _BOUNDARY_RE.search(content_type)
    return match.group(1) if match else None


def _parse_headers(block: str) -> tuple[dict[str, str], dict[str, str]]:
    headers: dict[str, str] = {}
    params: dict[str, str] = {}
    for line in block.splitlines():
        if ":" not in line:
            continue
        name, _, value = line.partition(":")
        name = name.strip().lower()
        value = value.strip()
        headers[name] = value
        if name == "content-disposition":
            for key, raw in re.findall(r'(\w+)="([^"]*)"', value):
                params[key.lower()] = raw
    return headers, params


def parse_multipart(body: bytes, boundary: str) -> MultipartForm:
    """Parse a multipart body into text fields and file parts."""

    delimiter = b"--" + boundary.encode("latin-1")
    fields: dict[str, str] = {}
    files: dict[str, FilePart] = {}

    segments = body.split(delimiter)
    for segment in segments:
        # The first split is the preamble; the closing "--" segment is empty.
        if not segment or segment in (b"--\r\n", b"--", b"\r\n"):
            continue
        chunk = segment
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        elif chunk.startswith(b"\n"):
            chunk = chunk[1:]
        if chunk.endswith(b"\r\n"):
            chunk = chunk[:-2]
        elif chunk.endswith(b"\n"):
            chunk = chunk[:-1]

        head, sep, data = chunk.partition(b"\r\n\r\n")
        if not sep:
            head, sep, data = chunk.partition(b"\n\n")
            if not sep:
                continue
        headers, params = _parse_headers(head.decode("utf-8", "replace"))
        name = params.get("name")
        if not name:
            continue
        filename = params.get("filename")
        if filename is not None:
            files[name] = FilePart(
                filename=filename,
                content_type=headers.get("content-type"),
                data=data,
            )
        else:
            fields[name] = data.decode("utf-8", "replace")

    return MultipartForm(fields=fields, files=files)


__all__ = ["FilePart", "MultipartForm", "parse_content_type", "parse_multipart"]