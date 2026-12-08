"""Shared test helpers: asset gating, runtime detection, hardware opt-in."""
from __future__ import annotations

import importlib.util
import os

import pytest

from g1_teleop.assets import AssetMissing, asset_path


def require_asset(name: str):
    """Path of a manifest asset; skips the test if the asset is absent (a sha256 mismatch still fails)."""
    try:
        return asset_path(name)
    except AssetMissing as e:
        pytest.skip(f"asset not available: {e}")


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def cuda_available() -> bool:
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "CUDAExecutionProvider" in ort.get_available_providers()


def pytest_collection_modifyitems(config, items):
    if os.environ.get("G1T_HARDWARE") == "1":
        return
    skip_hw = pytest.mark.skip(reason="hardware test: set G1T_HARDWARE=1 to run (operator decision)")
    for item in items:
        if "hardware" in item.keywords:
            item.add_marker(skip_hw)
