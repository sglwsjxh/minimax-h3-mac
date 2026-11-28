"""Backend that renders a validated request to MP4 bytes via the H3 pipeline.

This is the only server module that touches MLX, and it does so lazily inside
``render`` so importing the server never requires a Metal device. The pipeline
is loaded once at server start (see :mod:`minimax_h3_mlx.server.cli`) and
reused across jobs; generation is serialized by the single job worker.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any


class PipelineRenderer:
    """Adapts a loaded ``MiniMaxH3Pipeline`` to the job renderer contract."""

    def __init__(self, pipeline: Any, *, ffmpeg: str | None = None, require_muxed_mp4: bool = True) -> None:
        self.pipeline = pipeline
        self.ffmpeg = ffmpeg
        self.require_muxed_mp4 = require_muxed_mp4

    def render(self, request: Any) -> bytes:
        from PIL import Image, ImageOps

        from minimax_h3_mlx.media import save_mp4

        images = None
        anchors: tuple[str, ...] = ()
        if request.input_reference:
            import io

            image = ImageOps.exif_transpose(Image.open(io.BytesIO(request.input_reference)).convert("RGB"))
            images = [image]
            anchors = ("first",)

        result = self.pipeline(
            request.prompt,
            duration_seconds=request.seconds,
            num_inference_steps=self._steps(request),
            seed=request.seed,
            images=images,
            keyframe_anchors=anchors,
            height=request.height,
            width=request.width,
        )

        with tempfile.TemporaryDirectory(prefix="minimax_h3_server_") as tmp:
            output = Path(tmp) / "out.mp4"
            save_mp4(output, result.video, result.fps, result.audio, result.sample_rate, ffmpeg=self.ffmpeg)
            return output.read_bytes()

    @staticmethod
    def _steps(request: Any) -> int:
        """Resolve sigma grid points from request extras, defaulting to 5."""

        raw = request.extra.get("steps") if request.extra else None
        if raw is None:
            return 5
        try:
            steps = int(raw)
        except (TypeError, ValueError):
            return 5
        return steps if steps >= 2 else 5


__all__ = ["PipelineRenderer"]