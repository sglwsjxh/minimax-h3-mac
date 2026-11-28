"""OpenAI-compatible Videos API server for MiniMax-H3 on Apple Silicon.

Start the v1-compatible server (loads the model, then serves)::

    minimax-h3-server --checkpoint models/MiniMax-H3/FL2VA \
        --transformer models/MiniMax-H3-MLX-4bit \
        --host 0.0.0.0 --port 8080

The server exposes the OpenAI Videos API (``POST /v1/videos`` and friends).
The model is loaded once at startup using the same low-memory / streamed-block
path as the generation CLI, then reused for every job.
"""

from __future__ import annotations

import argparse
import sys
from typing import Mapping, Sequence

from minimax_h3_mlx.generate_cli import (
    CHECKPOINT_ENV_VAR,
    TEXT_ENCODER_ENV_VAR,
    TRANSFORMER_ENV_VAR,
    TURBO_LORA_ENV_VAR,
    _validate_canvas_dimension,
    profile_contracts,
    generation_schedule_contract,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_MODEL = "minimax-h3"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"bind address (default {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"TCP port (default {DEFAULT_PORT})")
    parser.add_argument(
        "--version",
        action="version",
        version=f"minimax-h3-server {__import__('minimax_h3_mlx').__version__}",
        help="print the server version and exit",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"model id reported by the API (default {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="optional bearer token required on /v1 requests; unset disables auth",
    )

    # Model location and loading parameters, mirroring the generation CLI.
    parser.add_argument(
        "-c",
        "--checkpoint",
        default=None,
        help=f"upstream release directory supplying VAEs/text encoder; required unless {CHECKPOINT_ENV_VAR} is set",
    )
    parser.add_argument(
        "-t",
        "--transformer",
        default=None,
        help=f"quantized transformer directory; may also be set with {TRANSFORMER_ENV_VAR}",
    )
    parser.add_argument(
        "--text-encoder",
        default=None,
        help=f"H3 text encoder directory; may also be set with {TEXT_ENCODER_ENV_VAR}",
    )
    parser.add_argument(
        "--turbo-lora",
        default=None,
        help=f"Turbo adapter file or native MLX adapter directory; may also be set with {TURBO_LORA_ENV_VAR}",
    )
    parser.add_argument("--turbo-lora-alpha", type=float, default=None, help="legacy PEFT training alpha")
    parser.add_argument("--turbo-lora-scale", type=float, default=1.0, help="runtime multiplier for --turbo-lora")
    parser.add_argument(
        "--sigma-shift-video",
        "--video-shift",
        type=float,
        default=None,
        help="video scheduler shift override required by some Turbo adapters",
    )
    parser.add_argument(
        "--sigma-shift-audio",
        "--audio-shift",
        type=float,
        default=None,
        help="audio scheduler shift override required by some Turbo adapters",
    )
    parser.add_argument(
        "--low-memory",
        dest="low_memory",
        action="store_true",
        default=True,
        help="stage text encoder, streamed DiT, video VAE and audio VAE (default)",
    )
    parser.add_argument(
        "--no-low-memory",
        dest="low_memory",
        action="store_false",
        help="use the legacy resident-load path instead of low-memory staging",
    )
    parser.add_argument(
        "--stream-blocks",
        dest="stream_blocks",
        action="store_true",
        default=True,
        help="load one quantized DiT block at a time from safetensors (default)",
    )
    parser.add_argument(
        "--no-stream-blocks",
        dest="stream_blocks",
        action="store_false",
        help="keep DiT blocks resident when possible",
    )
    parser.add_argument("--memory-limit-gb", type=float, default=16.0, help="MLX allocation guideline for --low-memory")
    parser.add_argument(
        "--memory-pressure-guard",
        action="store_true",
        help="experimental guard: zero MLX cache, set memory/wired limits, drain caches at stage boundaries",
    )
    parser.add_argument(
        "--stream-block-group-size",
        type=int,
        default=1,
        help="opt-in streamed DiT residency group size; 1 preserves one-block-at-a-time loading",
    )
    parser.add_argument(
        "--dense-dequant-profile",
        choices=("off", "qkv-only-tiled", "ffn-fc2-tiled", "qkv-fc2-out-resident", "qkv-fc2-out-tiled"),
        default="off",
        help="disabled-by-default dense-dequant profile for main DiT blocks",
    )
    parser.add_argument("--attention-qkv-tile-size", type=int, default=2048, help="transient dense-dequant qkv tile rows")
    parser.add_argument("--ffn-fc2-tile-size", type=int, default=1024, help="transient dense-dequant fc2 tile rows")
    parser.add_argument("--attention-out-tile-size", type=int, default=2048, help="transient dense-dequant out tile rows")
    parser.add_argument("--ffmpeg", default=None, help="ffmpeg executable used for MP4 muxing")
    parser.add_argument(
        "--require-muxed-mp4",
        action="store_true",
        help="fail the job instead of writing a frames+WAV fallback if MP4 muxing fails",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None, *, env: Mapping[str, str] | None = None) -> argparse.Namespace:
    import os

    parser = build_parser()
    args = parser.parse_args(argv)
    env_map = os.environ if env is None else env

    if args.checkpoint is None:
        args.checkpoint = env_map.get(CHECKPOINT_ENV_VAR)
    if args.transformer is None:
        args.transformer = env_map.get(TRANSFORMER_ENV_VAR)
    if args.text_encoder is None:
        args.text_encoder = env_map.get(TEXT_ENCODER_ENV_VAR)
    if args.turbo_lora is None:
        args.turbo_lora = env_map.get(TURBO_LORA_ENV_VAR)

    if args.checkpoint is None or not str(args.checkpoint).strip():
        parser.error(f"--checkpoint is required (or set {CHECKPOINT_ENV_VAR}); no local model path is assumed")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.memory_limit_gb <= 0:
        parser.error("--memory-limit-gb must be positive")
    if args.stream_block_group_size <= 0:
        parser.error("--stream-block-group-size must be positive")
    for name in ("sigma_shift_video", "sigma_shift_audio"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    # Fail early on canvas/tile validation that the pipeline would reject anyway.
    for name in ("attention_qkv_tile_size", "ffn_fc2_tile_size", "attention_out_tile_size"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(line_buffering=True)
            except (OSError, ValueError):
                pass

    args = parse_args(argv)

    from minimax_h3_mlx.loading import load_pipeline_from_args
    from minimax_h3_mlx.server.app import VideoApp
    from minimax_h3_mlx.server.httpd import serve
    from minimax_h3_mlx.server.jobs import JobStore
    from minimax_h3_mlx.server.renderer import PipelineRenderer

    print(f"loading MiniMax-H3 model from {args.checkpoint} ...", flush=True)
    pipeline = load_pipeline_from_args(args, load_vision=True)
    print("model loaded; starting server", flush=True)

    renderer = PipelineRenderer(pipeline, ffmpeg=args.ffmpeg, require_muxed_mp4=args.require_muxed_mp4)
    store = JobStore(renderer)
    app = VideoApp(store, default_model=args.model, api_key=args.api_key)
    print(f"OpenAI Videos API listening on http://{args.host}:{args.port}/v1/videos", flush=True)
    try:
        serve(app, host=args.host, port=args.port)
    finally:
        store.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main", "parse_args"]