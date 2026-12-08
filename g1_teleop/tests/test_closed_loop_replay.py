"""tools/closed_loop_replay.py smoke test: a few seconds of recorded skeletons -> retargeter (GMR default, keypoint_ik
baseline) -> TWIST2 -> MuJoCo physics. Simulation only; skips without the recorded log or the TWIST2 assets."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("mink")
pytest.importorskip("onnxruntime")

from .conftest import require_asset  # noqa: E402


@pytest.mark.parametrize("retargeter", ["gmr", "keypoint_ik"])
def test_closed_loop_replay_runs_and_writes_summary(retargeter, tmp_path, monkeypatch):
    for name in ("live_frames_dqzero", "twist2_1017_20k_onnx", "twist2_mjcf_sim2sim_29dof"):
        require_asset(name)
    monkeypatch.setenv("G1_TELEOP_OUTPUT_ROOT", str(tmp_path))
    from g1_teleop.tools import closed_loop_replay
    assert closed_loop_replay.main(["--retargeter", retargeter, "--seconds", "6", "--run-name", "smoke"]) == 0
    d = json.loads((tmp_path / "closed_loop" / "smoke" / "summary.json").read_text(encoding="utf-8"))
    r = d["results"][retargeter]
    assert r["retargeter"] == retargeter
    assert r["status_counts"].get("tracking", 0) > 0          # operator calibration completed inside the window
    assert r["completed"] and r["survived"], r.get("primary_reason")
    assert r["retarget_ms"]["n"] > 100
    assert "SIMULATION ONLY" in d["meta"]["label"]
