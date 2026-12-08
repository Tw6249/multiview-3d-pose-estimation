"""Retarget replay tool (tools/retarget_replay.py) on a short window of the recorded live log; preview rendering in a
subprocess with MUJOCO_GL=egl. Outputs go to a temporary G1_TELEOP_OUTPUT_ROOT. Vision runtime (mink, cv2)."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("mink")

from g1_teleop.config import REPO_ROOT                       # noqa: E402

from .conftest import require_asset                          # noqa: E402


def test_replay_window_writes_references_and_metrics(tmp_path, monkeypatch):
    require_asset("live_frames_dqzero")
    require_asset("replay_refs_raw")
    monkeypatch.setenv("G1_TELEOP_OUTPUT_ROOT", str(tmp_path))
    from g1_teleop.tools import retarget_replay
    # old view thresholds (2) so the calibration reproduces the old run's 16 samples (defaults are 3 since 2026-11-12)
    retarget_replay.main(["--asset", "live_frames_dqzero", "--start", "7950", "--stop", "8250", "--run-name", "t",
                          "--compare-replay-refs", "replay_refs_raw", "--collision-stride", "5",
                          "--set", "min_views_for_new_motion=2", "--set", "operator_calibration.min_trunk_views=2",
                          "--set", "operator_calibration.min_point_views=2"])
    run = tmp_path / "retarget" / "t"
    m = json.loads((run / "metrics.json").read_text())
    for key in ("label", "status_fraction", "solve_ms_tracking", "jitter_new", "jitter_logged",
                "vs_logged_reference", "vs_replay_refs_raw", "self_collision_new", "calibration"):
        assert key in m, key
    assert "not a real-robot result" in m["label"]
    assert m["frames"]["n"] == 300 and sum(m["status_fraction"].values()) == pytest.approx(1.0)
    assert m["calibration"]["n_samples"] == 16
    assert set(m["jitter_new"]["groups"]) == {"left_leg", "right_leg", "waist", "left_arm", "right_arm",
                                              "left_wrist", "right_wrist"}
    assert m["vs_logged_reference"]["n_frames"] > 200
    d = np.load(run / "references.npz")
    assert d["q36"].shape == (300, 36) and d["dq35"].shape == (300, 35) and d["status_code"].shape == (300,)
    assert np.all(np.diff(d["t_s"]) > 0)


def test_replay_set_override_and_preview_video(tmp_path):
    pytest.importorskip("cv2")
    require_asset("live_frames_dqzero")
    env = dict(os.environ, G1_TELEOP_OUTPUT_ROOT=str(tmp_path), MUJOCO_GL="egl", OPENBLAS_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "g1_teleop.tools.retarget_replay", "--asset", "live_frames_dqzero", "--start", "7980",
           "--stop", "8060", "--run-name", "p", "--preview-frames", "30", "--preview-start", "8010",
           "--set", "self_collision_avoidance.enabled=false"]
    res = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)
    if res.returncode != 0 and ("EGL" in res.stderr or "renderer unavailable" in res.stderr):
        pytest.skip(f"no EGL offscreen rendering here: {res.stderr[-300:]}")
    assert res.returncode == 0, res.stderr[-2000:]
    m = json.loads((tmp_path / "retarget" / "p" / "metrics.json").read_text())
    assert m["overrides"] == {"self_collision_avoidance.enabled": False}
    assert m["preview"]["frames"] == 30 and m["preview"]["first_seq"] == 8010
    import cv2
    cap = cv2.VideoCapture(str(tmp_path / "retarget" / "p" / "preview.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, img = cap.read()
    cap.release()
    assert n == 30 and ok and img.shape == (480, 640, 3) and img.std() > 1.0
