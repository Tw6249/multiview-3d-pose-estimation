"""300 recorded live frames (asset live_frames_dqzero, frames 7900-8200: standing calibration on the same frames as the
keypoint_ik baseline, then tracking) through GmrRetargeter: no exception, every RobotReference.validate() passes,
statuses follow the interface, limits / time order / per-frame velocity box hold. Replay of recorded data, kinematic
reference only (not a dynamics or real-robot result). Vision runtime (mink)."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mink")

from g1_teleop.contracts.robot_spec import load_robot_spec              # noqa: E402
from g1_teleop.eval.datasets import iter_live_frame_log                 # noqa: E402
from g1_teleop.retargeting.gmr_backend import GmrRetargeter             # noqa: E402

from .conftest import require_asset                                     # noqa: E402


def test_300_live_frames_give_valid_references():
    require_asset("live_frames_dqzero")
    require_asset("g1_mjcf_sonic_scene43")
    require_asset("g1_mjcf_sonic_body")
    spec = load_robot_spec()
    rt = GmrRetargeter()
    stats: dict = {}
    refs, held, ik_q = [], [], []
    for fr in iter_live_frame_log("live_frames_dqzero", start=7900, stop=8200, stats=stats):
        ref = rt.step(fr.skeleton)
        ref.validate()
        assert ref.source == "gmr"
        refs.append(ref)
        held.append(rt.last_diagnostics.held_groups)
        ik_q.append(rt.core.q)
    assert len(refs) + stats["bad_lines"] == 300 and len(refs) > 290
    status = [r.status for r in refs]
    first = status.index("tracking")
    assert set(status[:first]) == {"calibrating"}
    # 2026-11-12: points need >= 3 supporting views (min_views_for_new_motion, operator_calibration min_trunk_views /
    # min_point_views); on this recording of the old rig the first standing sample with a 3-view trunk and legs is later
    # (calibration complete at 8046; it was 8000 with 2 views) and the medians use 3-view points only (scale 0.8182 vs
    # 0.7955). Measured: 106 tracking / 47 held (2-view trunk) / 147 calibrating of 300.
    assert refs[first].seq == 8047
    assert rt.scale == pytest.approx(0.8182, abs=1e-3)
    assert status.count("tracking") >= 100
    q = np.array([r.joint_pos_rad for r in refs])
    assert np.all(q >= spec.lower) and np.all(q <= spec.upper)
    t = np.array([r.t_capture_s for r in refs])
    assert np.all(np.diff(t) > 0)
    for r in refs:
        if r.status != "tracking":
            assert np.all(r.to_dq35() == 0.0)            # calibrating / held references carry no velocity
    # per-frame velocity box on the IK solution between consecutive tracking frames
    vmax = rt.v_max
    ik = np.array(ik_q)
    for k in range(first + 1, len(refs)):
        if status[k] == "tracking" and status[k - 1] == "tracking":
            step = np.abs(ik[k, 7:] - ik[k - 1, 7:])
            assert np.all(step <= vmax * (t[k] - t[k - 1]) + 1e-6)
