"""Parser-only tests for the server CLI.

Never loads MLX or starts a socket. Verifies host/port/version/help, model-path
sourcing from env, and early validation that mirrors the generation CLI.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.server import cli


def assert_case(name: str, ok: bool, detail: str = "") -> None:
    if not ok:
        raise AssertionError(f"{name} failed{(': ' + detail) if detail else ''}")
    print(f"ok  {name}{(' — ' + detail) if detail else ''}")


def assert_parse_error(argv: list[str], *, env: dict[str, str] | None = None) -> None:
    try:
        cli.parse_args(argv, env={} if env is None else env)
    except SystemExit as exc:
        assert_case(f"parse error for {' '.join(argv)}", exc.code == 2, f"exit={exc.code}")
        return
    raise AssertionError(f"expected parse error for {argv!r}")


def test_defaults_and_required_checkpoint() -> None:
    args = cli.parse_args(
        ["--checkpoint", "models/upstream"],
        env={},
    )
    assert_case("default host", args.host == cli.DEFAULT_HOST)
    assert_case("default port", args.port == cli.DEFAULT_PORT)
    assert_case("default model", args.model == cli.DEFAULT_MODEL)
    assert_case("low memory default on", args.low_memory is True)
    assert_case("stream blocks default on", args.stream_blocks is True)
    assert_case("api key default off", args.api_key is None)
    assert_parse_error([], env={})
    env_args = cli.parse_args([], env={cli.CHECKPOINT_ENV_VAR: "models/env"})
    assert_case("checkpoint from env", env_args.checkpoint == "models/env")


def test_host_port_and_flags() -> None:
    args = cli.parse_args(
        [
            "--checkpoint", "models/upstream",
            "--host", "0.0.0.0",
            "--port", "9000",
            "--model", "sora-2",
            "--api-key", "topsecret",
            "--no-low-memory",
            "--no-stream-blocks",
        ],
        env={},
    )
    assert_case("host override", args.host == "0.0.0.0")
    assert_case("port override", args.port == 9000)
    assert_case("model override", args.model == "sora-2")
    assert_case("api key set", args.api_key == "topsecret")
    assert_case("no low memory", args.low_memory is False)
    assert_case("no stream blocks", args.stream_blocks is False)
    assert_parse_error(["--checkpoint", "x", "--port", "0"], env={})
    assert_parse_error(["--checkpoint", "x", "--port", "70000"], env={})


def test_model_path_flags_and_env() -> None:
    args = cli.parse_args(
        [
            "--checkpoint", "ckpt",
            "--transformer", "tx",
            "--text-encoder", "te",
            "--turbo-lora", "lora.safetensors",
            "--video-shift", "6",
            "--audio-shift", "3",
        ],
        env={},
    )
    assert_case("transformer set", args.transformer == "tx")
    assert_case("text encoder set", args.text_encoder == "te")
    assert_case("turbo lora set", args.turbo_lora == "lora.safetensors")
    assert_case("video shift alias", args.sigma_shift_video == 6.0)
    assert_case("audio shift alias", args.sigma_shift_audio == 3.0)
    env_args = cli.parse_args(
        ["--checkpoint", "ckpt"],
        env={cli.TRANSFORMER_ENV_VAR: "env-tx", cli.TURBO_LORA_ENV_VAR: "env-lora"},
    )
    assert_case("transformer from env", env_args.transformer == "env-tx")
    assert_case("turbo lora from env", env_args.turbo_lora == "env-lora")


def test_version_action() -> None:
    try:
        cli.parse_args(["--version"], env={})
    except SystemExit as exc:
        assert_case("version exits 0", exc.code == 0)
        return
    raise AssertionError("expected --version to exit")


def main() -> int:
    test_defaults_and_required_checkpoint()
    test_host_port_and_flags()
    test_model_path_flags_and_env()
    test_version_action()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())