"""Configuration loading: g1_teleop/configs/<name>.json. JSON only (the robot runtime has no YAML parser).

Configs hold parameters, thresholds and repo-relative asset NAMES (resolved through g1_teleop.assets), never
machine-specific absolute paths; g1_teleop/tests/test_isolation.py enforces this.
"""
from __future__ import annotations

import json
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
CONFIG_DIR = PACKAGE_ROOT / "configs"


def config_path(name: str) -> Path:
    if "/" in name or "\\" in name or name.endswith(".json"):
        raise ValueError(f"config name must be a bare name like 'robot_g1_29dof', got {name!r}")
    return CONFIG_DIR / f"{name}.json"


def load_config(name: str) -> dict:
    path = config_path(name)
    if not path.exists():
        raise FileNotFoundError(f"missing config {path}")
    return json.loads(path.read_text(encoding="utf-8"))
