"""configs/retarget_gmr.json + configs/gmr_ik/g1_from_body_frames.json: the configuration loads, every mapped robot
link exists in the G1 kinematic model, the offsets are exactly the ones derived from the contract frame conventions and
the robot model (computed, not hand-tuned), the weights follow 重构方案 §4.2.3, and the velocity limits are the ones of
the Unitree URDF they cite. Vision runtime (mink)."""
from __future__ import annotations

import re

import numpy as np
import pytest

pytest.importorskip("mink")
mujoco = pytest.importorskip("mujoco")

from g1_teleop.config import load_config                                                   # noqa: E402
from g1_teleop.contracts.messages import BODY_FRAMES_6D, BODY_POINTS_3D                    # noqa: E402
from g1_teleop.contracts.robot_spec import load_robot_spec                                 # noqa: E402
from g1_teleop.retargeting.gmr_backend import (HAND_AXES_IN_LINK, HUMAN_BODIES, derive_ik_offsets,  # noqa: E402
                                               load_effective_config, load_ik_config, validate_ik_config)
from g1_teleop.retargeting.robot_model import load_kinematic_model, retarget_geometry       # noqa: E402

from .conftest import require_asset                                                        # noqa: E402

SPEC = load_robot_spec()


@pytest.fixture(scope="module")
def model():
    require_asset("g1_mjcf_sonic_scene43")
    require_asset("g1_mjcf_sonic_body")
    return load_kinematic_model(load_effective_config()["shared"]["robot"], SPEC)


def test_configs_load_and_every_link_exists(model):
    cfg = load_effective_config()
    assert cfg["shared_config"] == "retarget_keypoint_ik" and cfg["source"] and cfg["notes"]
    shared = load_config("retarget_keypoint_ik")
    for key in cfg["shared_keys"]:
        assert cfg["shared"][key] == shared[key]                   # no override in the default configuration
    ik = load_ik_config(cfg["ik_config"])
    validate_ik_config(ik, model, HUMAN_BODIES, strict_offsets=True)
    assert set(HUMAN_BODIES) == set(BODY_FRAMES_6D) | set(BODY_POINTS_3D)
    for table in ("ik_match_table1", "ik_match_table2"):
        bodies = [e[0] for e in ik[table].values()]
        assert sorted(bodies) == sorted(HUMAN_BODIES)              # every BodyFrames body, each once
        for link in ik[table]:
            assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link) >= 0, link


def test_weights_follow_the_mixed_dimension_rule(model):
    ik = load_ik_config(load_effective_config()["ik_config"])
    for table in ("ik_match_table1", "ik_match_table2"):
        for link, (body, pw, rw, _po, _ro) in ik[table].items():
            if body in BODY_POINTS_3D:
                assert rw == 0 and pw > 0, (table, link)           # elbows / knees: position only
            elif body == "torso":
                assert rw > 0                                      # GMR tracks the spine by rotation only
            else:
                assert pw > 0 and rw > 0, (table, link)            # pelvis, feet, hands: full 6D


def test_offsets_are_the_derived_ones(model):
    """A hand edit of an offset in the JSON makes this fail: offsets come from derive_ik_offsets only."""
    cfg = load_effective_config()
    ik = load_ik_config(cfg["ik_config"])
    derived = derive_ik_offsets(model, retarget_geometry(model, cfg["shared"]["robot"]["bodies"]))
    for table in ("ik_match_table1", "ik_match_table2"):
        for link, (body, _pw, _rw, po, ro) in ik[table].items():
            d = derived[body]
            assert d["link"] == link
            np.testing.assert_allclose(po, d["pos_offset"], atol=1e-12)
            np.testing.assert_allclose(ro, d["rot_offset_wxyz"], atol=1e-12)


def test_derived_offsets_reproduce_the_reference_pose(model):
    """Applying the offsets to the human frames of the reference pose gives the robot link poses at q = 0."""
    geom = retarget_geometry(model, load_effective_config()["shared"]["robot"]["bodies"])
    off = derive_ik_offsets(model, geom)
    d = mujoco.MjData(model)
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0
    mujoco.mj_kinematics(model, d)
    body = lambda n: (d.xpos[model.body(n).id].copy(), d.xmat[model.body(n).id].reshape(3, 3).copy())  # noqa: E731
    p_pelvis, _ = body("pelvis")
    p_torso, _ = body("torso_link")
    human = {"pelvis": (p_pelvis + 0.5 * (geom.hip_off["left"] + geom.hip_off["right"]), np.eye(3)),
             "torso": (p_torso + 0.5 * (geom.sh_off["left"] + geom.sh_off["right"]), np.eye(3))}
    for s in ("left", "right"):
        human[f"{s}_foot"] = (body(f"{s}_ankle_pitch_link")[0], np.eye(3))
        p_h, R_link = body(f"{s}_wrist_yaw_link")
        human[f"{s}_hand"] = (p_h, R_link @ HAND_AXES_IN_LINK[s])
    for name, (p_h, R_h) in human.items():
        o = off[name]
        w, x, y, z = o["rot_offset_wxyz"]
        R_off = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        R_target = R_h @ R_off
        p_target = p_h + R_target @ o["pos_offset"]
        p_link, R_link = body(o["link"])
        np.testing.assert_allclose(p_target, p_link, atol=1e-9, err_msg=name)
        np.testing.assert_allclose(R_target, R_link, atol=1e-9, err_msg=name)


def test_hand_axes_assumption_is_a_proper_rotation_and_mirrored():
    for s in ("left", "right"):
        R = HAND_AXES_IN_LINK[s]
        assert np.allclose(R.T @ R, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)
    # Mirror through the XZ plane (M = diag(1, -1, 1)): right link frame = M R_link_left M, right hand frame =
    # M R_hand_left diag(1, -1, 1) (contract: the hand Y axis is pinky -> index on the left, index -> pinky on the
    # right), hence H_right = R_link_right^T R_hand_right = M H_left diag(1, -1, 1).
    M = np.diag([1.0, -1.0, 1.0])
    assert np.allclose(M @ HAND_AXES_IN_LINK["left"] @ np.diag([1.0, -1.0, 1.0]), HAND_AXES_IN_LINK["right"])
    # same as keypoint_ik's (unverified) hand_frame_to_wrist_link assumption: R_link = R_hand @ R_offset
    kp = load_config("retarget_keypoint_ik")["hand_frame_to_wrist_link"]
    for s in ("left", "right"):
        assert np.allclose(HAND_AXES_IN_LINK[s].T, np.asarray(kp[s]))


def test_velocity_limits_are_the_cited_urdf_values():
    urdf = require_asset("gmr_g1_urdf").read_text(encoding="utf-8")
    vl = load_config("retarget_gmr")["velocity_limit"]
    assert vl["enabled"] and len(vl["rad_s"]) == SPEC.n
    for name, v in zip(SPEC.joint_names, vl["rad_s"]):
        m = re.search(r'<joint name="%s"[^>]*>(.*?)</joint>' % name, urdf, re.S)
        assert m is not None, name
        assert float(re.search(r'velocity="([0-9.]+)"', m.group(1)).group(1)) == pytest.approx(v), name
