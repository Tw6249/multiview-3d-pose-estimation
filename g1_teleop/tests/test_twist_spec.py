"""TWIST adapter spec: joint order, joint maps, gains, defaults, observation layout and the default reference, each
checked against an independent transcription of the TWIST sources (YanjieZe/TWIST@42d8c134). Robot and vision runtime."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.robot_spec import JointIndexMap, load_robot_spec
from g1_teleop.wbc_deploy.policies.twist import TwistPolicy, default_reference

from .conftest import require_asset

# ---- independent transcription of deploy_real/robot_control/configs/g1.yaml (motor index = SDK index) ---------------
YAML_LEG_IDX = list(range(12))
YAML_LEG_KP = [100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40]
YAML_LEG_KD = [2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2]
YAML_LEG_DEFAULT = [-0.2, 0.0, 0.0, 0.4, -0.2, 0.0, -0.2, 0.0, 0.0, 0.4, -0.2, 0.0]
YAML_ARM_WAIST_IDX = [12, 13, 14, 15, 16, 17, 18, 22, 23, 24, 25]
YAML_ARM_WAIST_KP = [150, 150, 150, 40, 40, 40, 40, 40, 40, 40, 40]
YAML_ARM_WAIST_KD = [4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5]
YAML_ARM_WAIST_TARGET = [0, 0, 0, 0, 0.4, 0, 1.2, 0, -0.4, 0, 1.2]
YAML_WRIST_IDX = [19, 20, 21, 26, 27, 28]
YAML_WRIST_KP = [20] * 6
YAML_WRIST_KD = [1] * 6
YAML_WRIST_TARGET = [0.0] * 6
# deploy_real/data_utils/params.py:4-18 DEFAULT_MIMIC_OBS_G1 (33 = 8 + 25 dof incl. wrist roll at 19 / 24)
TWIST_DEFAULT_MIMIC_OBS_G1 = np.concatenate([
    [0.793], [0, 0, 0], [0, 0, 0], [0.0],
    [-0.2, 0.0, 0.0, 0.4, -0.2, 0.0, -0.2, 0.0, 0.0, 0.4, -0.2, 0.0, 0.0, 0.0, 0.0,
     0.0, 0.2, 0.0, 1.2, 0.0, 0.0, -0.2, 0.0, 1.2, 0.0]])


def _stub(obs):
    return np.zeros((1, 23), dtype=np.float32)


@pytest.fixture(scope="module")
def pol():
    return TwistPolicy(infer=_stub)


def test_policy_order_is_the_23dof_subset_and_maps_are_bijective(pol):
    spec = load_robot_spec()
    assert pol.policy_joint_names == spec.subsets["body_23dof_no_wrist"]
    m = JointIndexMap(spec.joint_names, pol.policy_joint_names, allow_subset=True)
    idx = m.dst_from_src
    assert len(set(idx.tolist())) == 23                       # injective
    assert np.array_equal(idx, pol.policy_sdk_idx)
    # bijective on the subset: policy -> sdk -> policy is the identity, sdk -> policy -> sdk keeps the 23 entries
    y = np.arange(23, dtype=np.float64) + 0.5
    assert np.array_equal(m.to_dst(m.to_src(y, fill=np.nan)), y)
    x = np.random.default_rng(0).normal(size=29)
    back = m.to_src(m.to_dst(x), fill=np.nan)
    assert np.array_equal(back[idx], x[idx])
    wrists = sorted(set(range(29)) - set(idx.tolist()))
    assert [spec.joint_names[i] for i in wrists] == [
        "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
    assert np.all(np.isnan(back[wrists]))
    # every name maps to the same name
    for j, name in enumerate(pol.policy_joint_names):
        assert spec.joint_names[idx[j]] == name


def test_gains_and_defaults_equal_the_real_robot_yaml(pol):
    kp, kd, q0 = np.full(29, np.nan), np.full(29, np.nan), np.full(29, np.nan)
    for idx, kps, kds, tgt in ((YAML_LEG_IDX, YAML_LEG_KP, YAML_LEG_KD, YAML_LEG_DEFAULT),
                               (YAML_ARM_WAIST_IDX, YAML_ARM_WAIST_KP, YAML_ARM_WAIST_KD, YAML_ARM_WAIST_TARGET),
                               (YAML_WRIST_IDX, YAML_WRIST_KP, YAML_WRIST_KD, YAML_WRIST_TARGET)):
        kp[idx], kd[idx], q0[idx] = kps, kds, tgt
    assert not np.any(np.isnan(kp))                            # the three groups cover all 29 motors
    assert np.array_equal(pol.kp, kp)
    assert np.array_equal(pol.kd, kd)
    assert np.allclose(pol.default_q, q0, atol=0.0)
    # the policy's action offset is the leg default + arm/waist target in policy order (REAL:61-62)
    assert np.allclose(pol.default_q_policy, np.array(YAML_LEG_DEFAULT + YAML_ARM_WAIST_TARGET, dtype=float))
    assert pol.kp.shape == pol.kd.shape == pol.default_q.shape == (29,)


def test_gains_equal_the_twist_sim_lists(pol):
    cfg = load_config("wbc_twist")
    sim = cfg["twist_sim"]
    spec = load_robot_spec()
    idx = spec.indices(sim["mjcf_joint_order"])
    assert np.array_equal(pol.kp[idx], np.array(sim["stiffness"], dtype=float))
    assert np.array_equal(pol.kd[idx], np.array(sim["damping"], dtype=float))
    # SIM:127-133 default_dof_pos (23) = the policy default
    assert np.allclose(pol.default_q_policy, [-0.2, 0.0, 0.0, 0.4, -0.2, 0.0, -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
                                              0.0, 0.0, 0.0, 0.0, 0.4, 0.0, 1.2, 0.0, -0.4, 0.0, 1.2])


def test_observation_layout_and_scales(pol):
    cfg = load_config("wbc_twist")["observation"]
    assert (pol.mimic_dim, pol.proprio_dim, pol.single_dim, pol.history_len, pol.obs_dim) == (31, 74, 105, 10, 1155)
    terms = cfg["mimic_terms"] + cfg["proprio_terms"]
    edges = [t["slice"] for t in terms]
    assert edges[0][0] == 0 and edges[-1][1] == 105
    assert all(a[1] == b[0] for a, b in zip(edges[:-1], edges[1:]))       # contiguous, no gaps
    assert (pol.ang_vel_scale, pol.dof_pos_scale, pol.dof_vel_scale) == (0.25, 1.0, 0.05)
    assert pol.zero_dof_vel_policy_idx.tolist() == [4, 5, 10, 11]          # SIM:177 ankle_idx
    assert (pol.action_scale, pol.action_clip) == (0.5, 10.0)
    assert pol.name == "twist_general_v1" and pol.control_dt_s == 0.02


def test_default_reference_reproduces_twist_default_mimic_obs(pol):
    ref = default_reference()
    m = pol.mimic_terms(ref)
    twist31 = np.delete(TWIST_DEFAULT_MIMIC_OBS_G1, [27, 32])            # SIM:51-58 drops the wrist roll
    assert np.allclose(m, twist31, atol=1e-12)
    spec = load_robot_spec()
    wr = spec.indices(("left_wrist_roll_joint", "right_wrist_roll_joint"))
    assert np.allclose(ref.joint_pos_rad[wr], TWIST_DEFAULT_MIMIC_OBS_G1[[27, 32]])
    ref.validate()


def test_policy_order_matches_the_training_urdf(pol):
    path = require_asset("twist_urdf_fixed_hand")
    root = ET.parse(path).getroot()
    revolute = [j.get("name") for j in root.iter("joint") if j.get("type") == "revolute"]
    assert tuple(revolute) == pol.policy_joint_names
    fixed = {j.get("name") for j in root.iter("joint") if j.get("type") == "fixed"}
    for side in ("left", "right"):
        for ax in ("roll", "pitch", "yaw"):
            assert f"{side}_wrist_{ax}_joint" in fixed                     # wrists rigid in training


def test_twist_mjcf_joint_and_actuator_order(pol):
    path = require_asset("twist_mjcf_sim2sim_wrist_roll")
    cfg = load_config("wbc_twist")
    root = ET.parse(path).getroot()
    hinges = [j.get("name") for j in root.iter("joint") if j.get("name")]     # skips the <default> joint class
    motors = [m.get("joint") for m in root.iter("motor")]
    assert hinges == cfg["twist_sim"]["mjcf_joint_order"]
    assert motors == cfg["twist_sim"]["mjcf_joint_order"]
    # SIM:192-197 body_ids (MJCF index of each policy joint) skip the wrist rolls at 19 and 24
    body_ids = [hinges.index(n) for n in pol.policy_joint_names]
    assert body_ids == [i for i in range(25) if i not in (19, 24)]
