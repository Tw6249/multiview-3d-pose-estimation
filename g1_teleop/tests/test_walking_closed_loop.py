"""Closed-loop MuJoCo walking regression tests for g1_teleop.tools.walking_benchmark.

SIMULATION ONLY (MuJoCo TwistPlant, 1 ms PGS). These tests verify:
  1. Module importability without mink/cv2/torch (robot runtime compatibility) and deterministic XY/error contracts.
  2. End-to-end G1Controller(stage='ground') + Twist2Policy + TwistPlant closed-loop engage-and-walk on real recorded
     indoor 4-camera data (walk_w2: WAIT_STATE -> RAMP -> STANCE -> PoseAlignmentGate -> CLUTCH -> TRACK).
  3. CLI path-mode closed-loop walking displacement and posture stability on walk_w4.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from g1_teleop.contracts.keypoints import KP, NUM_KEYPOINTS, TRUNK
from g1_teleop.contracts.messages import Skeleton3D
from g1_teleop.tools import walking_benchmark

from .conftest import require_asset


def _synthetic_walk_skeletons() -> list[Skeleton3D]:
    out: list[Skeleton3D] = []
    for k, x in enumerate((0.0, 0.3, 0.7)):
        pts = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float64)
        pts[KP["left_shoulder"]] = [x, 0.18, 1.40]
        pts[KP["right_shoulder"]] = [x, -0.18, 1.40]
        pts[KP["left_hip"]] = [x, 0.10, 0.90]
        pts[KP["right_hip"]] = [x, -0.10, 0.90]
        valid = np.zeros(NUM_KEYPOINTS, dtype=bool)
        nv = np.zeros(NUM_KEYPOINTS, dtype=np.int64)
        for n in TRUNK:
            valid[KP[n]] = True
            nv[KP[n]] = 4
        out.append(Skeleton3D(
            seq=k, t_capture_s=0.04 * k, points_m=pts, valid=valid, n_views=nv,
            reproj_px=np.ones(NUM_KEYPOINTS), tracking_state="OK", filtered="one_euro", backend="test",
        ))
    return out


def test_operator_xy_summary_and_input_validation_work_without_mink():
    xy = walking_benchmark.operator_xy_summary(_synthetic_walk_skeletons(), min_views=3)
    assert xy["n_frames"] == 3
    assert xy["human_net_m"] == pytest.approx(0.7, abs=1e-3)
    assert xy["human_path_m"] == pytest.approx(0.7, abs=1e-3)
    with pytest.raises(ValueError, match="unknown episode"):
        walking_benchmark.load_episode_skeletons("not_an_episode")


def test_end_to_end_controller_engages_and_walks_on_recorded_episode():
    pytest.importorskip("mink")
    pytest.importorskip("mujoco")
    pytest.importorskip("onnxruntime")
    require_asset("live_frames_walk_20261113")
    require_asset("twist2_1017_20k_onnx")
    require_asset("twist2_mjcf_sim2sim_29dof")

    report = walking_benchmark.run_benchmark(
        modes=("controller",),
        controller_episodes=("walk_w2",),
    )
    assert "SIMULATION ONLY" in report["label"]
    assert report["policy"] == "twist2"
    r = report["results"]["controller"]["walk_w2"]
    assert r["completed"] is True
    assert r["survived_primary"] is True
    assert r["damping_reason"] is None
    assert r["final_phase"] == "TRACK"
    assert r["phase_times_s"]["stance_entered_s"] is not None
    assert r["phase_times_s"]["alignment_passed_s"] is not None
    assert r["phase_times_s"]["clutch_entered_s"] is not None
    assert r["phase_times_s"]["track_entered_s"] is not None
    assert r["phys_path_m"] > 1.8
    assert r["phys_net_m"] > 0.6
    assert r["knee_rom_rad"] > 0.30
    assert r["tilt_p95_deg"] < 15.0


def test_cli_path_mode_writes_summary_and_tracks_forward_walk(tmp_path):
    pytest.importorskip("mink")
    pytest.importorskip("mujoco")
    pytest.importorskip("onnxruntime")
    require_asset("live_frames_walk_20261113")
    require_asset("twist2_1017_20k_onnx")
    require_asset("twist2_mjcf_sim2sim_29dof")

    out_path = tmp_path / "wb_summary.json"
    rc = walking_benchmark.main(["--mode", "path", "--episodes", "walk_w4", "--out", str(out_path), "--quiet"])
    assert rc == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert "SIMULATION ONLY" in report["label"]
    assert report["policy"] == "twist2"
    r = report["results"]["path"]["walk_w4"]
    assert r["completed"] is True
    assert r["survived_primary"] is True
    assert r["phys_net_m"] > 0.60
    assert r["net_ratio"] > 0.65
    assert r["phys_path_m"] > 1.25
    assert r["knee_rom_rad"] > 0.30
    assert r["lag_ms"] <= 80.0
    assert r["tilt_p95_deg"] < 10.0
