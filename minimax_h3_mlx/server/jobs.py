"""In-memory job store and background renderer for the Videos API.

The OpenAI Videos API is asynchronous: ``POST /v1/videos`` returns a ``queued``
job immediately and the client polls ``GET /v1/videos/{id}`` until it reaches
``completed`` or ``failed``. Generation is heavy (minutes per clip) and the
pipeline is a single shared resource, so one worker thread drains the queue in
FIFO order. The renderer is injected, which keeps this module free of MLX and
unit-testable with a fake backend.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .schema import (
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_IN_PROGRESS,
    STATUS_QUEUED,
    serialize_video,
)


class VideoRenderer(Protocol):
    """Backend contract: render one request to MP4 bytes."""

    def render(self, request: Any) -> bytes:
        ...


@dataclass
class Job:
    """Internal job record; ``video()`` renders the public object."""

    id: str
    model: str
    prompt: str
    size: str
    seconds: str
    created_at: int
    request: Any
    status: str = STATUS_QUEUED
    progress: int = 0
    completed_at: int | None = None
    expires_at: int | None = None
    error: dict[str, Any] | None = None
    remixed_from_video_id: str | None = None
    content: bytes | None = None
    content_variant: str = "video"

    def video(self) -> dict[str, Any]:
        return serialize_video(
            {
                "id": self.id,
                "model": self.model,
                "status": self.status,
                "progress": self.progress,
                "created_at": self.created_at,
                "completed_at": self.completed_at,
                "expires_at": self.expires_at,
                "prompt": self.prompt,
                "size": self.size,
                "seconds": self.seconds,
                "error": self.error,
                "remixed_from_video_id": self.remixed_from_video_id,
            }
        )


class JobStore:
    """Thread-safe store of jobs plus a single FIFO render worker."""

    def __init__(self, renderer: VideoRenderer, *, autostart: bool = True) -> None:
        self._renderer = renderer
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._queue: list[str] = []
        self._worker: threading.Thread | None = None
        self._stop = threading.Event()
        if autostart:
            self.start()

    # -- lifecycle ----------------------------------------------------------------------------

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self._run, name="minimax-h3-render", daemon=True)
        self._worker.start()

    def stop(self, *, timeout: float | None = 5.0) -> None:
        self._stop.set()
        worker = self._worker
        if worker is not None:
            worker.join(timeout=timeout)
        self._worker = None

    # -- queue worker -------------------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            job_id = self._next_queued()
            if job_id is None:
                self._stop.wait(0.05)
                continue
            self._render(job_id)

    def _next_queued(self) -> str | None:
        with self._lock:
            if not self._queue:
                return None
            return self._queue.pop(0)

    def _render(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return
        job.status = STATUS_IN_PROGRESS
        job.progress = 1
        try:
            content = self._renderer.render(job.request)
        except Exception as exc:  # noqa: BLE001 - surface any backend failure to the client
            job.status = STATUS_FAILED
            job.error = {"code": "generation_failed", "message": f"{type(exc).__name__}: {exc}"}
            job.completed_at = int(time.time())
            return
        job.content = content
        job.status = STATUS_COMPLETED
        job.progress = 100
        job.completed_at = int(time.time())

    # -- CRUD ---------------------------------------------------------------------------------

    def create(self, request: Any, *, model: str, size: str, seconds: str) -> Job:
        job = Job(
            id=f"video_{uuid.uuid4().hex}",
            model=model,
            prompt=request.prompt,
            size=size,
            seconds=seconds,
            created_at=int(time.time()),
            request=request,
        )
        with self._lock:
            self._jobs[job.id] = job
            self._queue.append(job.id)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self, *, limit: int | None = None, order: str = "desc") -> list[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        jobs.sort(key=lambda job: job.created_at, reverse=(order != "asc"))
        if limit is not None:
            jobs = jobs[:limit]
        return jobs

    def delete(self, job_id: str) -> bool:
        with self._lock:
            return self._jobs.pop(job_id, None) is not None


__all__ = ["Job", "JobStore", "VideoRenderer"]