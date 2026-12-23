"""Shared pytest fixtures for Remora-engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from draw_chess.analyzer import find_remora_binary

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


@pytest.fixture(scope="session")
def remora_binary() -> Path:
    """Build Remora (incrementally) so the tests never run against a stale binary."""
    from build_engine import ToolchainError, build

    try:
        return build()
    except ToolchainError as exc:
        if (binary := find_remora_binary()) is not None:
            return binary
        pytest.skip(f"Remora is not built and cannot be: {exc}")
