#!/usr/bin/env python3
"""Backward-compatible alias for `scripts/teleopctl.py`.

All unified CLI functionality (G1 EDU + Roban 2.2) now lives in `scripts/teleopctl.py`
(`teleopctl`). This thin shim keeps `g1ctl` CLI invocations and `from scripts import g1ctl`
imports 100% compatible with existing scripts and tests.
"""
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts import teleopctl as _impl  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(_impl.main())
else:
    sys.modules[__name__] = _impl
