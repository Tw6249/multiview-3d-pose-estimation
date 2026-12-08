"""600 recorded live frames (asset live_frames_dqzero, frames 7900-8500: false-positive / standing calibration, then
tracking) through the keypoint IK: no exception, every RobotReference.validate() passes, limits and time order hold.
Replay of recorded data, kinematic reference only. Vision runtime (mink)."""
from __future__ import annotations

import copy

import numpy as np
import pytest

pytest.importorskip("mink")

from g1_teleop.config import load_config                                # noqa: E402
from g1_teleop.contracts.robot_spec import load_robot_spec              # noqa: E402
from g1_teleop.eval.datasets import iter_live_frame_log                 # noqa: E402
from g1_teleop.retargeting.keypoint_ik import KeypointIKRetargeter       # noqa: E402

from .conftest import require_asset                                     # noqa: E402


def test_600_live_frames_give_valid_references():
    require_asset("live_frames_dqzero")
    require_asset("g1_mjcf_sonic_scene43")
    spec = load_robot_spec()
    # Fidelity to the old live run: run at the old view thresholds (2 views; the defaults are 3 since 2026-11-12, see
    # configs/retarget_keypoint_ik.json min_views_note), so calibration frames, samples and scale match the old run.
    cfg = copy.deepcopy(load_config("retarget_keypoint_ik"))
    cfg["min_views_for_new_motion"] = 2
    cfg["operator_calibration"].update(min_trunk_views=2, min_point_views=2)
    rt = KeypointIKRetargeter(cfg)
    stats: dict = {}
    refs, ms = [], []
    for fr in iter_live_frame_log("live_frames_dqzero", start=7900, stop=8500, stats=stats):
        ref = rt.step(fr.skeleton)
        ref.validate()
        refs.append(ref)
        ms.append(rt.last_diagnostics.solve_ms)
    assert len(refs) + stats["bad_lines"] == 600 and len(refs) > 590
    status = [r.status for r in refs]
    assert status[0] == "calibrating" and "tracking" in status
    first = status.index("tracking")
    assert set(status[:first]) == {"calibrating"}
    assert refs[first].seq == 8001                      # same frame as the old live run's first tracking reference
    q = np.array([r.joint_pos_rad for r in refs])
    assert np.all(q >= spec.lower) and np.all(q <= spec.upper)
    t = np.array([r.t_capture_s for r in refs])
    assert np.all(np.diff(t) > 0)
    assert np.all(np.isfinite(ms))
    assert rt.scale == pytest.approx(0.7955, abs=1e-3)   # equals the old run's scale (same 16 standing frames)
