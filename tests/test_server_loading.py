"""Tests for the shared pipeline loader extracted from the generation CLI.

Injects a fake ``minimax_h3_mlx.pipeline`` module so no MLX device or weights
are needed. Verifies the server/CLI arg namespace maps 1:1 onto the pipeline
keyword arguments, including the low-memory / streamed-block defaults.
"""

from __future__ import annotations

import sys
import types
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def assert_case(name: str, ok: bool, detail: str = "") -> None:
    if not ok:
        raise AssertionError(f"{name} failed{(': ' + detail) if detail else ''}")
    print(f"ok  {name}{(' — ' + detail) if detail else ''}")


def base_args(**overrides) -> Namespace:
    values = dict(
        checkpoint="ckpt",
        transformer="tx",
        text_encoder="te",
        turbo_lora=None,
        turbo_lora_alpha=None,
        turbo_lora_scale=1.0,
        sigma_shift_video=None,
        sigma_shift_audio=None,
        memory_limit_gb=16.0,
        stream_block_group_size=1,
        dense_dequant_profile="off",
        attention_qkv_tile_size=2048,
        ffn_fc2_tile_size=1024,
        attention_out_tile_size=2048,
        memory_pressure_guard=False,
        low_memory=True,
        stream_blocks=True,
    )
    values.update(overrides)
    return Namespace(**values)


class _Captured:
    def __init__(self) -> None:
        self.kwargs: dict = {}
        self.checkpoint_dir = None


def install_fake_pipeline(captured: _Captured) -> None:
    class FakePipeline:
        @classmethod
        def from_pretrained(cls, checkpoint_dir, **kwargs):
            captured.checkpoint_dir = checkpoint_dir
            captured.kwargs.clear()
            captured.kwargs.update(kwargs)
            return cls()

    module = types.ModuleType("minimax_h3_mlx.pipeline")
    module.MiniMaxH3Pipeline = FakePipeline
    sys.modules["minimax_h3_mlx.pipeline"] = module


def test_loader_forwards_args() -> None:
    captured = _Captured()
    install_fake_pipeline(captured)
    from minimax_h3_mlx.loading import load_pipeline_from_args

    args = base_args(low_memory=True, stream_blocks=False)
    load_pipeline_from_args(args, load_vision=True)

    assert_case("checkpoint forwarded", captured.checkpoint_dir == "ckpt")
    assert_case("transformer forwarded", captured.kwargs["transformer_dir"] == "tx")
    assert_case("text encoder forwarded", captured.kwargs["text_encoder_dir"] == "te")
    assert_case("load_vision forwarded", captured.kwargs["load_vision"] is True)
    assert_case("low memory forwarded", captured.kwargs["low_memory"] is True)
    assert_case("stream blocks OR low memory", captured.kwargs["stream_blocks"] is True)
    assert_case("memory limit forwarded", captured.kwargs["memory_limit_gb"] == 16.0)
    assert_case("dense dequant forwarded", captured.kwargs["dense_dequant_profile"] == "off")


def test_loader_respects_no_low_memory() -> None:
    captured = _Captured()
    install_fake_pipeline(captured)
    from minimax_h3_mlx.loading import load_pipeline_from_args

    args = base_args(low_memory=False, stream_blocks=True)
    load_pipeline_from_args(args)
    assert_case("resident path low_memory False", captured.kwargs["low_memory"] is False)
    assert_case("resident path stream True", captured.kwargs["stream_blocks"] is True)


def main() -> int:
    test_loader_forwards_args()
    test_loader_respects_no_low_memory()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())