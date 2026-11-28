"""Framework-agnostic router for the OpenAI-compatible Videos API.

``handle`` takes a transport-neutral request and returns ``(status, headers,
body_bytes)``. The stdlib HTTP adapter in :mod:`minimax_h3_mlx.server.httpd`
and the unit tests both call this, so routing, auth, validation and job
lifecycle are exercised without opening a socket.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .jobs import JobStore
from .multipart import parse_content_type, parse_multipart
from .schema import (
    STATUS_COMPLETED,
    RequestError,
    build_create_request,
    error_response,
    serialize_video,
)


@dataclass
class Request:
    method: str
    path: str
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""
    query: dict[str, str] = field(default_factory=dict)

    def header(self, name: str) -> str | None:
        for key, value in self.headers.items():
            if key.lower() == name.lower():
                return value
        return None


@dataclass
class Response:
    status: int
    body: bytes
    content_type: str = "application/json"
    headers: dict[str, str] = field(default_factory=dict)


def _json_response(payload: Any, *, status: int = 200) -> Response:
    body = json.dumps(payload).encode("utf-8")
    return Response(status=status, body=body)


class VideoApp:
    """Routes ``/v1/videos`` requests onto a :class:`JobStore`."""

    def __init__(
        self,
        store: JobStore,
        *,
        default_model: str,
        allowed_models: set[str] | None = None,
        api_key: str | None = None,
    ) -> None:
        self.store = store
        self.default_model = default_model
        self.allowed_models = allowed_models
        self.api_key = api_key

    # -- auth ---------------------------------------------------------------------------------

    def _authorized(self, request: Request) -> bool:
        if not self.api_key:
            return True
        provided = request.header("authorization") or ""
        if provided.lower().startswith("bearer "):
            provided = provided[7:]
        return provided.strip() == self.api_key

    # -- dispatch -----------------------------------------------------------------------------

    def handle(self, request: Request) -> Response:
        if request.path in ("/", "/health"):
            return _json_response({"status": "ok", "model": self.default_model})
        if request.path == "/v1/models":
            return _json_response({"object": "list", "data": self._models()})

        if not request.path.startswith("/v1/videos"):
            return _json_response(error_response("not found", status=404)[1], status=404)

        if not self._authorized(request):
            return _json_response(error_response("invalid api key", status=401)[1], status=401)

        if request.method == "POST" and request.path == "/v1/videos":
            return self._create(request)
        if request.method == "GET" and request.path == "/v1/videos":
            return self._list(request)
        if request.method == "GET" and request.path.endswith("/content"):
            return self._content(request)
        if request.method == "GET":
            return self._retrieve(request)
        if request.method == "DELETE":
            return self._delete(request)
        return _json_response(error_response("method not allowed", status=405)[1], status=405)

    def _models(self) -> list[dict[str, str]]:
        names = self.allowed_models if self.allowed_models else {self.default_model}
        return [{"id": name, "object": "model", "owned_by": "minimax-h3-mac"} for name in sorted(names)]

    # -- handlers -----------------------------------------------------------------------------

    def _create(self, request: Request) -> Response:
        try:
            fields, files = self._collect_fields(request)
            create = build_create_request(
                fields,
                default_model=self.default_model,
                allowed_models=self.allowed_models,
            )
            ref = files.get("input_reference")
            if ref is not None:
                create.input_reference = ref.data
                create.input_reference_filename = ref.filename
        except RequestError as exc:
            return _json_response(exc.to_dict(), status=400)

        job = self.store.create(create, model=create.model, size=create.size, seconds=str(create.seconds))
        return _json_response(job.video(), status=200)

    def _collect_fields(self, request: Request) -> tuple[dict[str, Any], dict[str, Any]]:
        content_type = request.header("content-type") or ""
        boundary = parse_content_type(content_type)
        if boundary is not None:
            form = parse_multipart(request.body, boundary)
            return dict(form.fields), dict(form.files)
        if not request.body:
            return {}, {}
        try:
            payload = json.loads(request.body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise RequestError("request body must be valid JSON or multipart/form-data") from exc
        if not isinstance(payload, dict):
            raise RequestError("request body must be a JSON object")
        return payload, {}

    def _video_id(self, request: Request) -> str:
        parts = request.path.strip("/").split("/")
        # ["v1", "videos", "<id>", ...]
        return parts[2] if len(parts) >= 3 else ""

    def _retrieve(self, request: Request) -> Response:
        job = self.store.get(self._video_id(request))
        if job is None:
            return _json_response(error_response("video not found", status=404)[1], status=404)
        return _json_response(job.video())

    def _list(self, request: Request) -> Response:
        limit_raw = request.query.get("limit")
        limit: int | None = None
        if limit_raw:
            try:
                limit = max(int(limit_raw), 0)
            except ValueError:
                return _json_response(error_response("limit must be an integer", status=400)[1], status=400)
        order = request.query.get("order", "desc")
        jobs = self.store.list(limit=limit, order=order)
        return _json_response({"object": "list", "data": [job.video() for job in jobs]})

    def _delete(self, request: Request) -> Response:
        job_id = self._video_id(request)
        if not self.store.delete(job_id):
            return _json_response(error_response("video not found", status=404)[1], status=404)
        return _json_response({"id": job_id, "object": "video", "deleted": True})

    def _content(self, request: Request) -> Response:
        job = self.store.get(self._video_id(request))
        if job is None:
            return _json_response(error_response("video not found", status=404)[1], status=404)
        if job.status != STATUS_COMPLETED or job.content is None:
            return _json_response(
                error_response(f"video is not ready (status={job.status})", status=409)[1],
                status=409,
            )
        return Response(
            status=200,
            body=job.content,
            content_type="video/mp4",
            headers={"Content-Disposition": f'attachment; filename="{job.id}.mp4"'},
        )


__all__ = ["Request", "Response", "VideoApp"]