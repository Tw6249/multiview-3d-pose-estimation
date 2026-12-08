"""G1 kinematic model for retargeting (retargeting/robot_model.py): joint order, spec limits, geometry symmetry,
collision pairs. mujoco only (vision and robot runtimes)."""
from __future__ import annotations

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from g1_teleop.config import load_config                                        # noqa: E402
from g1_teleop.contracts.robot_spec import load_robot_spec                      # noqa: E402
from g1_teleop.retargeting.robot_model import (                                 # noqa: E402
    build_body_kinematic_model, collision_geom_groups, collision_group_geom_pairs, forward_kinematics,
    limit_mismatch_rad, load_kinematic_model, min_geom_pair_distance, retarget_geometry,
)

from .conftest import require_asset                                             # noqa: E402

CFG = load_config("retarget_keypoint_ik")
SPEC = load_robot_spec()


@pytest.fixture(scope="module")
def model():
    require_asset("g1_mjcf_sonic_scene43")
    require_asset("g1_mjcf_sonic_body")
    return load_kinematic_model(CFG["robot"], SPEC)


def test_model_is_the_29_joint_g1_in_sdk_order_with_spec_limits(model):
    assert model.nq == 36 and model.nv == 35
    assert [model.joint(i).name for i in range(1, model.njnt)] == list(SPEC.joint_names)
    assert np.array_equal(model.jnt_range[1:, 0], SPEC.lower) and np.array_equal(model.jnt_range[1:, 1], SPEC.upper)
    raw = build_body_kinematic_model(require_asset("g1_mjcf_sonic_scene43"), CFG["robot"]["removed_subtree_roots"],
                                     SPEC.joint_names)
    assert limit_mismatch_rad(raw, SPEC) < 1e-4          # measured 3.3e-5 rad (spec rounds to 4 decimals)
    assert not any("hand_thumb" in model.body(i).name for i in range(model.nbody))


def test_geometry_is_left_right_symmetric_and_matches_the_old_rest_height(model):
    g = retarget_geometry(model, CFG["robot"]["bodies"])
    for key in ("hip_off", "sh_off", "ankle_roll_off"):
        a, b = getattr(g, key)["left"], getattr(g, key)["right"]
        assert np.allclose(a * [1, -1, 1], b, atol=2e-5), key        # MJCF left/right offsets differ by <= 1e-5 m
    for seg in ("thigh", "shank", "upper", "fore"):
        assert math.isclose(g.lengths["left"][seg], g.lengths["right"][seg], abs_tol=2e-5)
    assert np.allclose(g.sole_local["left"], g.sole_local["right"]) and g.sole_local["left"].shape == (4, 3)
    # the old live stream's calibration stance root height (q_ref_root z of the 2026-11-11 log) is 0.79186 m
    assert g.pelvis_rest_z == pytest.approx(0.79186, abs=1e-5)
    assert g.robot_leg_length_m == pytest.approx(g.lengths["left"]["thigh"] + g.lengths["left"]["shank"])


def test_collision_groups_pairs_and_distance(model):
    groups = collision_geom_groups(model, CFG["robot"]["collision_body_groups"])
    assert all(groups[k] for k in ("left_arm", "right_arm", "trunk", "left_leg", "right_leg"))
    pairs = collision_group_geom_pairs(model, CFG["robot"]["collision_body_groups"],
                                       CFG["robot"]["collision_group_pairs"])
    assert len(pairs) == 4
    q = np.r_[0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0, np.zeros(29)]
    q[7 + SPEC.index("left_shoulder_roll_joint")] = 1.2            # arms away from the trunk
    q[7 + SPEC.index("right_shoulder_roll_joint")] = -1.2
    d = forward_kinematics(model, q)
    flat = [(a, b) for ga, gb in pairs[:2] for a in ga for b in gb]
    dist, pair = min_geom_pair_distance(model, d, flat, 0.2)
    assert dist > 0.0 and pair is not None
    with pytest.raises(ValueError):
        forward_kinematics(model, np.zeros(35))


def test_known_defect_native_ccd_zero_distance_and_libccd_option(model):
    """Documents a measured defect (MuJoCo 3.3.7 native convex collision, 2026-11-11), not a desired behaviour: at the
    IK posture default the torso_link vs left_shoulder_yaw_link distance is 0.0417 m with the pelvis at z = 0.79 but
    exactly 0.0 (with a 5.5 cm closest-point segment) at z = 0.79186, the same relative pose. libccd
    (robot.disable_native_ccd) gives 0.0417 m at both. If this test fails after an upgrade, re-run the collision part of
    the retarget replay before changing the limit configuration."""
    q_def = CFG["posture_default_q_sdk_order"]["values"]
    torso = collision_geom_groups(model, {"t": ["torso_link"]})["t"]
    link = collision_geom_groups(model, {"a": ["left_shoulder_yaw_link"]})["a"]

    def min_dist(m, z):
        d = forward_kinematics(m, np.r_[0.0, 0.0, z, 1.0, 0.0, 0.0, 0.0, q_def])
        fromto = np.empty(6)
        best = (1.0, 0.0)
        for a in torso:
            for b in link:
                dist = mujoco.mj_geomDistance(m, d, a, b, 0.08, fromto)
                if dist < best[0]:
                    best = (float(dist), float(np.linalg.norm(fromto[3:] - fromto[:3])))
        return best

    native_hi, native_lo = min_dist(model, 0.7918637524221748), min_dist(model, 0.79)
    assert native_hi[0] == 0.0 and native_hi[1] > 0.04                 # bogus: zero distance, 5.5 cm segment
    assert native_lo[0] == pytest.approx(0.0417, abs=1e-3)
    ccd_cfg = dict(CFG["robot"], disable_native_ccd=True)
    libccd = load_kinematic_model(ccd_cfg, SPEC)
    assert libccd.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    assert not model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)   # cached base not mutated
    for z in (0.7918637524221748, 0.79):
        assert min_dist(libccd, z)[0] == pytest.approx(0.0417, abs=1e-3)
