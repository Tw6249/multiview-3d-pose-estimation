"""GMR core port (retargeting/gmr_backend.GmrCore) against GMR's own golden regression, plus unit tests of the ported
helpers. The synthetic marching motion below is ported from outputs/third_party/GMR/tests/synthetic_motion.py
(YanjieZe/GMR git 25f56db79ac411258b377b6d4ccba0c8ff3372ac, MIT; clone of 2026-11-11). Changes: none to the values;
written as a function of this module. Vision runtime (mink)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

mink = pytest.importorskip("mink")
mujoco = pytest.importorskip("mujoco")

from g1_teleop.retargeting.gmr_backend import GmrCore, gmr_scale_human_data, validate_ik_config  # noqa: E402

from .conftest import require_asset                                                            # noqa: E402

FPS, NUM_FRAMES, STRIDE_HZ, FORWARD_SPEED = 30, 90, 1.0, 0.3
TPOSE_QUAT = (0.5, 0.5, 0.5, 0.5)
TPOSE_POSITIONS = {
    "pelvis": (0.0, 0.0, 0.95), "spine3": (0.0, 0.0, 1.25), "left_hip": (0.0, 0.09, 0.90),
    "right_hip": (0.0, -0.09, 0.90), "left_knee": (0.0, 0.10, 0.50), "right_knee": (0.0, -0.10, 0.50),
    "left_foot": (0.0, 0.11, 0.08), "right_foot": (0.0, -0.11, 0.08), "left_shoulder": (0.0, 0.18, 1.40),
    "right_shoulder": (0.0, -0.18, 1.40), "left_elbow": (0.0, 0.45, 1.40), "right_elbow": (0.0, -0.45, 1.40),
    "left_wrist": (0.0, 0.70, 1.40), "right_wrist": (0.0, -0.70, 1.40),
}


def _gmr_frame(t: float) -> dict:
    phase = 2.0 * math.pi * STRIDE_HZ * t
    swing = math.sin(phase)
    forward = FORWARD_SPEED * t
    bob = 0.03 * math.sin(2.0 * phase)
    frame = {}
    for body, (x, y, z) in TPOSE_POSITIONS.items():
        px, py, pz = x + forward, y, z + bob
        if body == "left_foot":
            pz += 0.06 * max(0.0, swing)
            px += 0.08 * swing
        if body == "right_foot":
            pz += 0.06 * max(0.0, -swing)
            px -= 0.08 * swing
        if body in ("left_elbow", "left_wrist"):
            px -= 0.10 * swing
        if body in ("right_elbow", "right_wrist"):
            px += 0.10 * swing
        frame[body] = (np.array([round(v, 6) for v in (px, py, pz)]), np.array(TPOSE_QUAT))
    return frame


def test_port_reproduces_gmr_golden_trajectory():
    """GMR 25f56db smplx_to_g1 + g1_mocap_29dof.xml, its default solver settings (daqp, damping 0.5, dt = model
    timestep, ConfigurationLimit only): measured 2026-11-11 max |port - golden| = 1.0e-9 (GMR's own test allows 1e-4
    for BLAS differences)."""
    xml = require_asset("gmr_g1_mocap_xml")
    ik = json.loads(require_asset("gmr_smplx_to_g1_config").read_text(encoding="utf-8"))
    golden = np.load(require_asset("gmr_golden_qpos_g1"))
    model = mujoco.MjModel.from_xml_path(str(xml))
    core = GmrCore(model, ik)                                   # GMR defaults
    scale = {k: float(v) for k, v in ik["human_scale_table"].items()}       # actual_human_height None -> ratio 1
    qpos = []
    for i in range(NUM_FRAMES):
        scaled = gmr_scale_human_data(_gmr_frame(i / FPS), ik["human_root_name"], scale)
        core.set_targets(scaled)
        core.solve()
        qpos.append(core.q)
    qpos = np.array(qpos)
    assert qpos.shape == golden.shape == (NUM_FRAMES, 36)
    np.testing.assert_allclose(qpos, golden, rtol=0.0, atol=1e-6)


def test_scale_human_data_matches_gmr_definition():
    data = {"pelvis": (np.array([1.0, 2.0, 1.0]), None), "a": (np.array([1.5, 2.0, 0.0]), np.array([1.0, 0, 0, 0])),
            "unscaled": (np.zeros(3), None)}
    out = gmr_scale_human_data(data, "pelvis", {"pelvis": 0.5, "a": 2.0})
    assert np.allclose(out["pelvis"][0], [0.5, 1.0, 0.5])                    # root scaled about the world origin
    assert np.allclose(out["a"][0], [0.5 + 1.0, 1.0, 0.5 - 2.0])             # (p - root) x 2 + scaled root
    assert "unscaled" not in out                                             # GMR drops bodies without a factor
    assert out["a"][1] is data["a"][1]


def test_validate_ik_config_rejects_bad_entries():
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body name='pelvis'><freejoint/><geom size='0.1'/>"
        "<body name='link'><joint type='hinge'/><geom size='0.1'/></body></body></worldbody></mujoco>")
    good = {"robot_root_name": "pelvis", "human_root_name": "pelvis", "ground_height": 0.0,
            "use_ik_match_table1": True, "use_ik_match_table2": True, "human_scale_table": {"pelvis": 1.0},
            "ik_match_table1": {"pelvis": ["pelvis", 1, 1, [0, 0, 0], [1, 0, 0, 0]]},
            "ik_match_table2": {"pelvis": ["pelvis", 1, 1, [0, 0, 0], [1, 0, 0, 0]]}}
    validate_ik_config(good, model, strict_offsets=True)
    for path, value in ((("ik_match_table1", "nolink"), ["pelvis", 1, 1, [0, 0, 0], [1, 0, 0, 0]]),
                        (("ik_match_table1", "link"), ["pelvis", 1, 1, [0, 0, 0], [1, 0, 0, 0]]),      # mapped twice
                        (("ik_match_table1", "pelvis"), ["pelvis", -1, 1, [0, 0, 0], [1, 0, 0, 0]]),
                        (("ik_match_table1", "pelvis"), ["pelvis", 1, 1, [0, 0, 0], [2, 0, 0, 0]]),
                        (("ik_match_table2", "link"), ["other", 1, 1, [0, 0, 0], [1, 0, 0, 0]])):
        bad = json.loads(json.dumps(good))
        bad[path[0]][path[1]] = value
        with pytest.raises(ValueError):
            validate_ik_config(bad, model, strict_offsets=True)
    differing = json.loads(json.dumps(good))
    differing["ik_match_table2"]["pelvis"][3] = [0.0, 0.0, 0.1]
    validate_ik_config(differing, model)                     # GMR semantics: table2 offsets are ignored
    with pytest.raises(ValueError):
        validate_ik_config(differing, model, strict_offsets=True)
