"""Shared pipeline construction split out of the generation CLI.

Both ``generate_cli`` and the OpenAI-compatible server build the heavy pipeline
through :func:`load_pipeline_from_args`, so the low-memory and streamed-block
loading paths stay defined in one place. The MLX pipeline import is deferred so
parser-only callers and tests never need a Metal device.
"""

from __future__ import annotations

from typing import Any


def load_pipeline_from_args(args: Any, *, load_vision: bool = False, verbose: bool = True):
    """Build a :class:`MiniMaxH3Pipeline` from a parsed argument namespace.

    ``args`` is any object exposing the generation CLI fields (checkpoint,
    transformer, text_encoder, turbo_lora, low_memory, stream_blocks, ...).
    """

    from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline

    return MiniMaxH3Pipeline.from_pretrained(
        args.checkpoint,
        transformer_dir=args.transformer,
        load_vision=load_vision,
        stream_blocks=args.stream_blocks or args.low_memory,
        low_memory=args.low_memory,
        text_encoder_dir=args.text_encoder,
        turbo_lora_path=args.turbo_lora,
        turbo_lora_alpha=args.turbo_lora_alpha,
        turbo_lora_scale=args.turbo_lora_scale,
        sigma_shift_video=args.sigma_shift_video,
        sigma_shift_audio=args.sigma_shift_audio,
        memory_limit_gb=args.memory_limit_gb,
        stream_block_group_size=args.stream_block_group_size,
        dense_dequant_profile=args.dense_dequant_profile,
        dense_dequant_attention_qkv_tile_size=args.attention_qkv_tile_size,
        dense_dequant_ffn_fc2_tile_size=args.ffn_fc2_tile_size,
        dense_dequant_attention_out_tile_size=args.attention_out_tile_size,
        memory_pressure_guard=args.memory_pressure_guard,
        verbose=verbose,
    )


__all__ = ["load_pipeline_from_args"]