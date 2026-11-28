"""OpenAI Videos API (v1) request validation and response serialization.

This module is deliberately import-light: it never imports MLX or the pipeline,
so the server's wire contract can be unit-tested on any platform. The Video
object shape mirrors ``POST /v1/videos`` from the OpenAI reference.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

VIDEO_OBJECT = "video"

# Lifecycle states exposed by the OpenAI Videos API.
STATUS_QUEUED = "queued"
STATUS_IN_PROGRESS = "in_progress"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

# H3 was released for a 768 short edge; canvas dimensions must be multiples of 32.
CANVAS_MULTIPLE = 32
DEFAULT_SECONDS = 5.0
DEFAULT_SIZE = "1280x720"

_SIZE_RE = re.compile(r"^\s*(\d+)\s*x\s*(\d+)\s*$", re.IGNORECASE)


class RequestError(ValueError):
    """A client error that maps to an OpenAI-style 400 response."""

    def __init__(self, message: str, *, param: str | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.param = param
        self.code = code

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": "invalid_request_error",
                "param": self.param,
                "code": self.code,
            }
        }


@dataclass
class CreateVideoRequest:
    """A validated ``POST /v1/videos`` payload."""

    prompt: str
    model: str
    seconds: float
    width: int
    height: int
    seed: int
    input_reference: bytes | None = None
    input_reference_filename: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> str:
        return f"{self.width}x{self.height}"


def _snap_dimension(value: int) -> int:
    """Round to the nearest positive multiple of the H3 canvas grid (32).

    Half rounds up so the mapping is deterministic (e.g. 720 -> 736).
    """

    snapped = int(value / CANVAS_MULTIPLE + 0.5) * CANVAS_MULTIPLE
    return max(snapped, CANVAS_MULTIPLE)


def parse_size(value: Any) -> tuple[int, int]:
    """Parse an OpenAI ``size`` (``WIDTHxHEIGHT``) into a canvas on the 32 grid.

    H3 only accepts dimensions that are multiples of 32, but the OpenAI standard
    sizes (e.g. ``720x1280``) are not. To stay wire-compatible the dimensions are
    snapped to the nearest valid canvas rather than rejected.
    """

    if value is None:
        value = DEFAULT_SIZE
    match = _SIZE_RE.match(str(value))
    if not match:
        raise RequestError(
            f"size must look like WIDTHxHEIGHT, e.g. {DEFAULT_SIZE}",
            param="size",
        )
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        raise RequestError("size dimensions must be positive", param="size")
    return _snap_dimension(width), _snap_dimension(height)


def parse_seconds(value: Any) -> float:
    """Parse the ``seconds`` field (string or number) into a positive duration."""

    if value is None or value == "":
        return DEFAULT_SECONDS
    try:
        seconds = float(value)
    except (TypeError, ValueError) as exc:
        raise RequestError("seconds must be a number", param="seconds") from exc
    if seconds <= 0:
        raise RequestError("seconds must be positive", param="seconds")
    return seconds


def build_create_request(
    fields: dict[str, Any],
    *,
    default_model: str,
    allowed_models: set[str] | None = None,
) -> CreateVideoRequest:
    """Validate raw form/JSON fields into a :class:`CreateVideoRequest`.

    ``fields`` values may be strings (multipart) or native JSON types. Unknown
    keys are preserved in ``extra`` so the pipeline can honor forward-compatible
    parameters without breaking the wire contract.
    """

    prompt = fields.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise RequestError("prompt is required and must be a non-empty string", param="prompt")
    if len(prompt) > 32000:
        raise RequestError("prompt exceeds the 32000 character limit", param="prompt")

    model = fields.get("model") or default_model
    if not isinstance(model, str) or not model.strip():
        raise RequestError("model must be a non-empty string", param="model")
    if allowed_models is not None and model not in allowed_models:
        raise RequestError(
            f"model {model!r} is not served; available: {', '.join(sorted(allowed_models))}",
            param="model",
        )

    width, height = parse_size(fields.get("size"))
    seconds = parse_seconds(fields.get("seconds"))

    seed_raw = fields.get("seed")
    if seed_raw is None or seed_raw == "":
        seed = 0
    else:
        try:
            seed = int(seed_raw)
        except (TypeError, ValueError) as exc:
            raise RequestError("seed must be an integer", param="seed") from exc

    known = {"prompt", "model", "size", "seconds", "seed", "input_reference"}
    extra = {key: value for key, value in fields.items() if key not in known}

    return CreateVideoRequest(
        prompt=prompt,
        model=model,
        seconds=seconds,
        width=width,
        height=height,
        seed=seed,
        extra=extra,
    )


def serialize_video(job: dict[str, Any]) -> dict[str, Any]:
    """Render an internal job record as the public OpenAI Video object."""

    return {
        "id": job["id"],
        "object": VIDEO_OBJECT,
        "model": job["model"],
        "status": job["status"],
        "progress": int(job.get("progress", 0)),
        "created_at": int(job["created_at"]),
        "completed_at": job.get("completed_at"),
        "expires_at": job.get("expires_at"),
        "prompt": job.get("prompt"),
        "size": job["size"],
        "seconds": str(job["seconds"]),
        "error": job.get("error"),
        "remixed_from_video_id": job.get("remixed_from_video_id"),
    }


def error_response(message: str, *, status: int = 400, param: str | None = None, code: str | None = None) -> tuple[int, dict[str, Any]]:
    """Build an OpenAI-style error body for non-validation failures."""

    return status, {
        "error": {
            "message": message,
            "type": "invalid_request_error" if status < 500 else "server_error",
            "param": param,
            "code": code,
        }
    }


__all__ = [
    "CANVAS_MULTIPLE",
    "DEFAULT_SECONDS",
    "DEFAULT_SIZE",
    "STATUS_COMPLETED",
    "STATUS_FAILED",
    "STATUS_IN_PROGRESS",
    "STATUS_QUEUED",
    "VIDEO_OBJECT",
    "CreateVideoRequest",
    "RequestError",
    "build_create_request",
    "error_response",
    "parse_seconds",
    "parse_size",
    "serialize_video",
]