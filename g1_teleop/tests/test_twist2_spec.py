"""TWIST2 adapter spec: 29-DoF joint order, gains, defaults, 1432-d observation layout, and default reference,
checked against an independent transcription of amazon-far/TWIST2@b06178f. Robot and vision runtime."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.robot_spec import JointIndexMap, load_robot_spec
from g1_teleop.wbc_deploy.policies.twist2 import Twist2Policy, default_reference

from .conftest import require_asset

# ---- independent transcription of amazon-far/TWIST2@b06178f deploy_real/robot_control/configs/g1.yaml ----------
YAML_KPS = (
    [100, 100, 100, 150, 40, 40] * 2
    + [150, 150, 150]
    + [40, 40, 40, 40, 20, 20, 20] * 2
)
YAML_KDS = (
    [2, 2, 2, 4, 2, 2] * 2
    + [4, 4, 4]
    + [5, 5, 5, 5, 1, 1, 1] * 2
)
SIM_WRIST_KP = [100, 100, 100, 150, 40, 40] * 2 + [150, 150, 150] + [40, 40, 40, 40, 4.0, 4.0, 4.0] * 2
SIM_WRIST_KD = [2, 2, 2, 4, 2, 2] * 2 + [4, 4, 4] + [5, 5, 5, 5, 0.2, 0.2, 0.2] * 2
DEFAULT_ANGLES_29 = (
    [-0.2, 0.0, 0.0, 0.4, -0.2, 0.0] * 2
    + [0.0, 0.0, 0.0]
    + [0.0, 0.4, 0.0, 1.2, 0.0, 0.0, 0.0]
    + [0.0, -0.4, 0.0, 1.2, 0.0, 0.0, 0.0]
)
# deploy_real/data_utils/params.py:3-15 DEFAULT_MIMIC_OBS["unitree_g1"]
# [vx=0, vy=0, z=0.8, roll=0, pitch=0, yaw_rate=0, 29 dofs]
TWIST2_DEFAULT_MIMIC_OBS_G1 = np.concatenate([[0.0, 0.0, 0.8, 0.0, 0.0, 0.0], DEFAULT_ANGLES_29])


def _stub(obs):
    return np.zeros((1, 29), dtype=np.float32)


@pytest.fixture(scope="module")
def pol():
    return Twist2Policy(infer=_stub)


def test_policy_order_spans_all_29_sdk_joints(pol):
    spec = load_robot_spec()
    assert list(pol.policy_joint_names) == list(spec.joint_names)
    m = JointIndexMap(spec.joint_names, pol.policy_joint_names, allow_subset=False)
    assert np.array_equal(m.dst_from_src, np.arange(29, dtype=np.int64))
    assert np.array_equal(pol.policy_sdk_idx, np.arange(29, dtype=np.int64))


def test_gains_and_defaults_equal_real_yaml_and_sim_mujoco():
    pol_real = Twist2Policy(gains_variant="real_robot_yaml", infer=_stub)
    assert np.array_equal(pol_real.kp, np.array(YAML_KPS, dtype=float))
    assert np.array_equal(pol_real.kd, np.array(YAML_KDS, dtype=float))
    assert np.allclose(pol_real.default_q, np.array(DEFAULT_ANGLES_29, dtype=float), atol=0.0)

    pol_sim = Twist2Policy(gains_variant="sim_mujoco", infer=_stub)
    assert np.array_equal(pol_sim.kp, np.array(SIM_WRIST_KP, dtype=float))
    assert np.array_equal(pol_sim.kd, np.array(SIM_WRIST_KD, dtype=float))
    assert np.allclose(pol_sim.default_q, np.array(DEFAULT_ANGLES_29, dtype=float), atol=0.0)


def test_gains_equal_wbc_twist2_sim_lists():
    cfg = load_config("wbc_twist2")
    sim = cfg["sim"]
    spec = load_robot_spec()
    idx = spec.indices(sim["mjcf_joint_order"])
    assert np.array_equal(idx, np.arange(29, dtype=np.int64))
    pol_sim = Twist2Policy(gains_variant="sim_mujoco", infer=_stub)
    assert np.array_equal(pol_sim.kp[idx], np.array(sim["stiffness"], dtype=float))
    assert np.array_equal(pol_sim.kd[idx], np.array(sim["damping"], dtype=float))


def test_observation_layout_and_scales(pol):
    cfg = load_config("wbc_twist2")["observation"]
    assert (pol.mimic_dim, pol.proprio_dim, pol.single_dim, pol.history_len, pol.future_dim, pol.obs_dim) == (
        35, 92, 127, 10, 35, 1432
    )
    terms = cfg["mimic_terms"] + cfg["proprio_terms"]
    edges = [t["slice"] for t in terms]
    assert edges[0][0] == 0 and edges[-1][1] == 127
    assert all(a[1] == b[0] for a, b in zip(edges[:-1], edges[1:]))
    assert (pol.ang_vel_scale, pol.dof_pos_scale, pol.dof_vel_scale) == (0.25, 1.0, 0.05)
    assert pol.zero_dof_vel_policy_idx.tolist() == [4, 5, 10, 11]
    assert (pol.action_scale, pol.action_clip) == (0.5, 10.0)
    assert pol.name == "twist2_1017_20k" and pol.control_dt_s == 0.02


def test_default_reference_reproduces_twist2_default_mimic_obs(pol):
    ref = default_reference()
    m = pol.mimic_terms(ref)
    assert np.allclose(m, TWIST2_DEFAULT_MIMIC_OBS_G1, atol=1e-12)
    ref.validate()


def test_policy_order_matches_twist2_urdf_and_mjcf(pol):
    urdf = require_asset("twist2_urdf_29dof")
    root_u = ET.parse(urdf).getroot()
    revolute = [j.get("name") for j in root_u.iter("joint") if j.get("type") == "revolute"]
    assert tuple(revolute) == pol.policy_joint_names

    mjcf = require_asset("twist2_mjcf_sim2sim_29dof")
    cfg = load_config("wbc_twist2")
    root_m = ET.parse(mjcf).getroot()
    hinges = [j.get("name") for j in root_m.iter("joint") if j.get("name")]
    motors = [m.get("joint") for m in root_m.iter("motor")]
    assert hinges == cfg["sim"]["mjcf_joint_order"]
    assert motors == cfg["sim"]["mjcf_joint_order"]
