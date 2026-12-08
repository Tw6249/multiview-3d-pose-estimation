"""TWIST adapter against a literal transcription of TWIST's own MuJoCo deploy loop, plus a short sim2sim stand.

The transcription below copies, line by line in numpy (no torch, no Redis, no viewer), what
deploy_real/server_low_level_g1_sim.py (lines 51-68, 119-288) and server_high_level_motion_lib.py (lines 44-72) of
YanjieZe/TWIST@42d8c134 do. Both loops run side by side on the same simulated states; the observation fed to the
network and the 25 PD targets must agree. SIMULATION ONLY.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.conventions import matrix_from_quat_wxyz, quat_wxyz_from_rotation
from g1_teleop.contracts.messages import RobotReference
from g1_teleop.contracts.robot_spec import load_robot_spec

from .conftest import require_asset

mujoco = pytest.importorskip("mujoco")


# ---- literal transcription of the TWIST deploy code ------------------------------------------------------------------
def quatToEuler(quat):                                             # rot_utils.py:3-20 (wxyz)
    eulerVec = np.zeros(3)
    qw, qx, qy, qz = quat
    sinr_cosp = 2 * (qw * qx + qy * qz)
    cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
    eulerVec[0] = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (qw * qy - qz * qx)
    if np.abs(sinp) >= 1:
        eulerVec[1] = np.copysign(np.pi / 2, sinp)
    else:
        eulerVec[1] = np.arcsin(sinp)
    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
    eulerVec[2] = np.arctan2(siny_cosp, cosy_cosp)
    return eulerVec


def quat_rotate_inverse(q, v):                                     # rot_utils.py:24-40 (q (N, 4) xyzw)
    q = np.asarray(q)
    v = np.asarray(v)
    q_w = q[:, -1]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w ** 2 - 1.0)[:, np.newaxis]
    b = np.cross(q_vec, v) * (2.0 * q_w)[:, np.newaxis]
    dot = np.sum(q_vec * v, axis=1, keepdims=True)
    c = q_vec * (2.0 * dot)
    return a - b + c


def euler_from_quaternion(quat_angle):                             # rot_utils.py:55-75 (xyzw), numpy port of torch
    x = quat_angle[:, 0]; y = quat_angle[:, 1]; z = quat_angle[:, 2]; w = quat_angle[:, 3]   # noqa: E702
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = np.arctan2(t0, t1)
    t2 = +2.0 * (w * y - z * x)
    t2 = np.clip(t2, -1, 1)
    pitch_y = np.arcsin(t2)
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = np.arctan2(t3, t4)
    return roll_x, pitch_y, yaw_z


def build_mimic_obs(root_pos, root_rot_xyzw, root_vel_w, root_ang_vel_w, dof_pos_25):   # HIGH:44-72
    root_rot = root_rot_xyzw.reshape(1, 4)
    roll, pitch, yaw = euler_from_quaternion(root_rot)
    root_vel = quat_rotate_inverse(root_rot, root_vel_w.reshape(1, 3)).reshape(3)
    root_ang_vel = quat_rotate_inverse(root_rot, root_ang_vel_w.reshape(1, 3)).reshape(3)
    return np.concatenate([root_pos[2:3], roll, pitch, yaw, root_vel, root_ang_vel[2:3], dof_pos_25])


def extract_mimic_obs_to_body_and_wrist(mimic_obs):               # SIM:51-58
    total_degrees = 33
    wrist_ids = [27, 32]
    other_ids = [f for f in range(total_degrees) if f not in wrist_ids]
    return mimic_obs[other_ids], mimic_obs[wrist_ids]


def aggregate_wrist_dof_pos(body_dof_pos, wrist_dof_pos):          # SIM:60-68
    total_degrees = 25
    wrist_ids = [19, 24]
    other_ids = [f for f in range(total_degrees) if f not in wrist_ids]
    whole_body_pd_target = np.zeros(total_degrees)
    whole_body_pd_target[other_ids] = body_dof_pos
    whole_body_pd_target[wrist_ids] = wrist_dof_pos
    return whole_body_pd_target


class TwistSimLoop:                                                 # SIM:119-288 without Redis / viewer
    def __init__(self, policy):
        self.policy = policy
        self.num_actions = 23
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.default_dof_pos = np.array([-0.2, 0.0, 0.0, 0.4, -0.2, 0.0, -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
                                         0.0, 0.0, 0.0, 0.0, 0.4, 0.0, 1.2, 0.0, -0.4, 0.0, 1.2])
        self.action_scale = 0.5
        self.ankle_idx = [4, 5, 10, 11]
        self.n_mimic_obs = 31
        self.n_proprio = self.n_mimic_obs + 3 + 2 + 3 * self.num_actions
        self.proprio_history_buf = deque(maxlen=10)
        for _ in range(10):
            self.proprio_history_buf.append(np.zeros(self.n_proprio))

    def extract_data(self, data):                                   # SIM:188-209
        qpos = data.qpos.astype(np.float32)
        qvel = data.qvel.astype(np.float32)
        body_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23]
        wrist_ids = [19, 24]
        whole_body_dof = qpos[7:]
        whole_body_dof_vel = qvel[6:]
        body_dof_pos = qpos[[f + 7 for f in body_ids]]
        body_dof_vel = qvel[[f + 6 for f in body_ids]]
        wrist_dof_pos = qpos[[f + 7 for f in wrist_ids]]
        wrist_dof_vel = qvel[[f + 6 for f in wrist_ids]]
        quat = data.sensor("orientation").data.astype(np.float32)
        ang_vel = data.sensor("angular-velocity").data.astype(np.float32)
        return whole_body_dof, whole_body_dof_vel, body_dof_pos, body_dof_vel, wrist_dof_pos, wrist_dof_vel, quat, ang_vel

    def step(self, data, mimic33):                                  # SIM:244-288
        _, _, body_dof_pos, body_dof_vel, _, _, quat, ang_vel = self.extract_data(data)
        rpy = quatToEuler(quat)
        obs_body_dof_vel = body_dof_vel.copy()
        obs_body_dof_vel[self.ankle_idx] = 0.
        obs_proprio = np.concatenate([ang_vel * 0.25, rpy[:2], (body_dof_pos - self.default_dof_pos),
                                      obs_body_dof_vel * 0.05, self.last_action])
        action_mimic = np.array(list(mimic33), dtype=np.float32)
        action_mimic, wrist_dof_pos = extract_mimic_obs_to_body_and_wrist(action_mimic)
        obs_full = np.concatenate([action_mimic, obs_proprio])
        obs_hist = np.array(self.proprio_history_buf).flatten()
        obs_buf = np.concatenate([obs_full, obs_hist])
        self.proprio_history_buf.append(obs_full)
        obs_tensor = obs_buf.astype(np.float32)[None, :]            # torch.from_numpy(obs_buf).float().unsqueeze(0)
        raw_action = np.asarray(self.policy(obs_tensor)).squeeze()
        self.last_action = raw_action
        raw_action = np.clip(raw_action, -10., 10.)
        scaled_actions = raw_action * self.action_scale
        pd_target = scaled_actions + self.default_dof_pos
        pd_target = aggregate_wrist_dof_pos(pd_target, wrist_dof_pos)
        return obs_tensor[0], pd_target


# ---- helpers ----------------------------------------------------------------------------------------------------------
def _policy_fn():
    """The exported ONNX if present, else a fixed nonlinear stub (the comparison holds for any network)."""
    from g1_teleop.assets import AssetMissing, asset_path
    try:
        path = asset_path("twist_general_tracker_onnx")
        ort = pytest.importorskip("onnxruntime")
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return lambda obs: sess.run(["actions"], {"obs": np.asarray(obs, np.float32)})[0], "onnx"
    except AssetMissing:
        w = np.random.default_rng(0).normal(0, 0.02, (1155, 23)).astype(np.float32)
        return lambda obs: np.tanh(np.asarray(obs, np.float32) @ w) * 2.0, "stub"


def _reference(t: float, spec, base: np.ndarray) -> RobotReference:
    from scipy.spatial.transform import Rotation

    yaw, pitch, roll = 0.4 * math.sin(0.7 * t), 0.08 * math.sin(1.3 * t), 0.05 * math.sin(0.9 * t)
    r = Rotation.from_euler("ZYX", [yaw, pitch, roll])
    q = base.copy()
    q += 0.15 * np.sin(1.1 * t + np.arange(29))
    q[spec.index("left_wrist_roll_joint")] = 0.3 * math.sin(t)
    q[spec.index("right_wrist_roll_joint")] = -0.2 * math.sin(0.5 * t)
    return RobotReference(seq=int(t * 50), t_capture_s=t, t_host_publish_s=math.nan,
                          root_pos_m=np.array([0.1 * t, 0.02 * t, 0.75 + 0.03 * math.sin(t)]),
                          root_quat_wxyz=quat_wxyz_from_rotation(r), joint_pos_rad=q,
                          root_lin_vel_m_s=np.array([0.1, 0.02, 0.03 * math.cos(t)]),
                          root_ang_vel_rad_s=np.array([0.05, -0.1, 0.28 * math.cos(0.7 * t)]),
                          joint_vel_rad_s=np.zeros(29), status="tracking", source="synthetic")


@pytest.fixture(scope="module")
def plant_and_cfg():
    require_asset("twist_mjcf_sim2sim_wrist_roll")
    require_asset("twist_g1_meshes")
    from g1_teleop.tools.twist_sim_check import TwistPlant, prepare_sim_assets
    cfg = load_config("wbc_twist")
    spec = load_robot_spec()
    xml, info = prepare_sim_assets(cfg)
    assert info["mjcf_sha256"] == "2f3eecedd64e9ec8b187bbb2e1cbfb297c13a3b6d588f2bb235c47e2d10181ad"
    return TwistPlant(xml, cfg, spec), cfg, spec


def test_adapter_equals_literal_twist_sim_loop(plant_and_cfg):
    from g1_teleop.tools.twist_sim_check import initial_joints
    from g1_teleop.wbc_deploy.policies.twist import TwistPolicy, default_reference

    plant, cfg, spec = plant_and_cfg
    fn, kind = _policy_fn()
    adapter = TwistPolicy(infer=fn)
    literal = TwistSimLoop(fn)
    mjcf_sdk = plant.sdk_idx
    base = default_reference().joint_pos_rad
    plant.reset([0.0, 0.0, 0.793], [1.0, 0.0, 0.0, 0.0], initial_joints(cfg, spec))
    worst_obs = worst_tgt = 0.0
    for k in range(60):                                             # 1.2 s at 50 Hz
        t = 0.02 * k
        ref = _reference(t, spec, base)
        rq = np.asarray(ref.root_quat_wxyz)
        omega_w = matrix_from_quat_wxyz(rq) @ ref.root_ang_vel_rad_s      # TWIST's motion lib stores world omega
        mimic33 = build_mimic_obs(ref.root_pos_m, np.r_[rq[1:], rq[0]], ref.root_lin_vel_m_s, omega_w,
                                  ref.joint_pos_rad[mjcf_sdk])
        obs_twist, pd_twist = literal.step(plant.data, mimic33)
        state = plant.read_state(t)
        obs_ad = adapter.observation(state, ref)
        tgt = adapter.step(state, ref)
        worst_obs = max(worst_obs, float(np.max(np.abs(obs_ad - obs_twist))))
        worst_tgt = max(worst_tgt, float(np.max(np.abs(tgt[mjcf_sdk] - pd_twist))))
        plant.step_pd(tgt, adapter.kp, adapter.kd, 20)
    assert worst_obs < 1e-5, (kind, worst_obs)
    assert worst_tgt < 1e-5, (kind, worst_tgt)


def test_plant_state_is_sensor_level_and_valid(plant_and_cfg):
    from g1_teleop.tools.twist_sim_check import initial_joints

    plant, cfg, spec = plant_and_cfg
    q0 = initial_joints(cfg, spec)
    plant.reset([0.0, 0.0, 0.793], [1.0, 0.0, 0.0, 0.0], q0)
    st = plant.read_state(0.0)
    st.validate()
    welded = spec.indices(("left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_pitch_joint",
                           "right_wrist_yaw_joint"))
    assert np.all(st.q[welded] == 0.0) and np.all(st.dq[welded] == 0.0)
    assert np.allclose(st.q[plant.sdk_idx], q0[plant.sdk_idx])
    assert np.allclose(st.quat_wxyz, [1.0, 0.0, 0.0, 0.0], atol=1e-9)


def test_short_default_stand_survives(plant_and_cfg):
    require_asset("twist_general_tracker_onnx")
    from g1_teleop.tools.twist_sim_check import initial_joints, run_case
    from g1_teleop.wbc_deploy.policies.twist import TwistPolicy, default_reference

    plant, cfg, spec = plant_and_cfg
    pol = TwistPolicy()
    ref = default_reference()
    res = run_case("default_stand", pol, plant, lambda tau, seq: (ref, -1), 3.0, eval_start_s=0.0,
                   init_root_pos=[0.0, 0.0, 0.793], init_root_quat=ref.root_quat_wxyz,
                   init_q29=initial_joints(cfg, spec))
    s = res.summary
    assert s["survived"] and s["error"] is None
    assert s["tilt_deg"]["max"] < 20.0
    assert np.isfinite(s["joint_rmse_rad"]["at_best_lag"])


def test_causal_velocities_are_backward_differences():
    from g1_teleop.tools.twist_sim_check import causal_velocities
    from scipy.spatial.transform import Rotation

    t = np.array([0.0, 0.03, 0.07, 0.10])
    yaws = np.array([0.0, 0.03, 0.09, 0.12])
    q36 = np.zeros((4, 36))
    q36[:, 0] = [0.0, 0.03, 0.11, 0.14]
    q36[:, 3:7] = [quat_wxyz_from_rotation(Rotation.from_euler("z", y)) for y in yaws]
    q36[:, 7] = [0.0, 0.3, 0.3, 0.6]
    v, w, dq = causal_velocities(t, q36, "raw")
    assert np.allclose(v[:, 0], [0.0, 1.0, 2.0, 1.0])
    assert np.allclose(w[:, 2], [0.0, 1.0, 1.5, 1.0])               # body z, rad/s
    assert np.allclose(dq[:, 0], [0.0, 10.0, 0.0, 10.0])
    v5, _, _ = causal_velocities(t, q36, "box5")
    assert np.allclose(v5[:, 0], [0.0, 1.0, 1.5, 4.0 / 3.0])         # mean of the available differences
    vz, wz, dqz = causal_velocities(t, q36, "zero")
    assert not np.any(vz) and not np.any(wz) and not np.any(dqz)
