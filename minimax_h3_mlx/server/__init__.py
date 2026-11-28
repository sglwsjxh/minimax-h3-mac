"""OpenAI-compatible Videos API (v1) server for MiniMax-H3.

Import-light: submodules defer MLX/pipeline imports so the wire contract and
routing can be tested on any platform. Start the server with
``minimax-h3-server`` or ``python -m minimax_h3_mlx.server``.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"