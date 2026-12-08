"""tools/retarget_ab.py on a short window of the recorded live log (asset live_frames_dqzero, frames 7900-8150): the run
writes its files under G1_TELEOP_OUTPUT_ROOT, both retargeters calibrate on the same frame and track, and every metric
section is present and sane. Replay of recorded data, kinematic references only. Vision runtime (mink)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

pytest.importorskip("mink")

from g1_teleop.tools import retarget_ab                                  # noqa: E402

from .conftest import require_asset                                      # noqa: E402


def test_short_ab_run_writes_complete_metrics(tmp_path, monkeypatch):
    require_asset("live_frames_dqzero")
    require_asset("g1_mjcf_sonic_scene43")
    require_asset("g1_mjcf_sonic_body")
    monkeypatch.setenv("G1_TELEOP_OUTPUT_ROOT", str(tmp_path))
    out = retarget_ab.main(["--asset", "live_frames_dqzero", "--segment", "range", "--start", "7900", "--stop", "8150",
                            "--run-name", "pytest_ab", "--min-run", "30", "--collision-stride", "5"])
    run_dir = tmp_path / "retarget_ab" / "pytest_ab"
    assert (run_dir / "metrics.json").exists() and (run_dir / "references.npz").exists()
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "not a real-robot result" in m["label"]
    # thresholds of 2026-11-12 (>= 3 supporting views): measured 87 common tracking frames, tracking fraction 0.348,
    # scale 0.8182, 23 frames with both wrists tracked (before: > 100, > 0.4, 0.7955, > 100 with 2 views)
    assert m["frames"]["n"] == 250 and m["frames"]["n_common_tracking"] > 80
    for n in retarget_ab.NAMES:
        assert m["status_fraction"][n]["tracking"] > 0.3
        assert m["calibration"][n]["scale"] == pytest.approx(0.8182, abs=1e-3)
        assert m["timing_ms"][n]["step_common_tracking"]["n"] == m["frames"]["n_common_tracking"]
        assert m["jitter_common"][n]["n_runs"] >= 1
        assert 0.0 <= m["joint_limit_hits"][n]["frames_any_joint_at_limit"] <= 1.0
        for key in ("native", "libccd", "agreed"):
            assert m["self_collision"][n][key]["min_m"] <= 0.1
        geo = m["geometry"][n]
        assert geo["limb_direction_angle_deg"]["all_segments"]["p50"] < 10.0      # limbs follow the observed segments
        assert all(v["agreement_fraction"] == 1.0 for v in geo["lateral_order"].values() if v["n_separated"])
        assert geo["left_minus_right_correlation"]["wrist"]["n_frames"] >= 20
    assert m["calibration"]["keypoint_ik"]["t_end_s"] == m["calibration"]["gmr"]["t_end_s"]
    assert m["gmr_ik"]["iterations_stage1"]["max"] <= 11 and m["gmr_ik"]["iterations_stage2"]["max"] <= 11
    assert math.isfinite(m["gmr_vs_keypoint_ik"]["all_joints_rmse_rad"])
    z = np.load(run_dir / "references.npz")
    assert z["q36_gmr"].shape == z["q36_keypoint_ik"].shape == (250, 36)
    assert out["run_dir"] == str(run_dir)
