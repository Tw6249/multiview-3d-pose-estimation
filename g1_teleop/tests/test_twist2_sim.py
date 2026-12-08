"""TWIST2 adapter against a literal transcription of TWIST2's MuJoCo sim2sim loop, plus short sim2sim stand & walk.

Checks observation and 29-joint PD targets side-by-side against numpy-ported lines from
amazon-far/TWIST2@b06178f deploy_real/server_low_level_g1_sim.py and server_motion_lib.py. SIMULATION ONLY.
"""
from __future__ import annotations

import math
import pickle
from collections import deque

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.conventions import matrix_from_quat_wxyz, quat_wxyz_from_rotation
from g1_teleop.contracts.messages import RobotReference
from g1_teleop.contracts.robot_spec import load_robot_spec

from .conftest import require_asset

mujoco = pytest.importorskip("mujoco")


def _quat_to_euler_wxyz(quat):  # rot_utils.py:3-20 (wxyz)
    euler = np.zeros(3)
    qw, qx, qy, qz = quat
    sinr_cosp = 2 * (qw * qx + qy * qz)
    cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
    euler[0] = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (qw * qy - qz * qx)
    euler[1] = np.copysign(np.pi / 2, sinp) if np.abs(sinp) >= 1 else np.arcsin(sinp)
    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
    euler[2] = np.arctan2(siny_cosp, cosy_cosp)
    return euler


def _quat_rotate_inverse_xyzw(q, v):  # rot_utils.py:24-40
    q = np.asarray(q)
    v = np.asarray(v)
    q_w = q[:, -1]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w ** 2 - 1.0)[:, np.newaxis]
    b = np.cross(q_vec, v) * (2.0 * q_w)[:, np.newaxis]
    dot = np.sum(q_vec * v, axis=1, keepdims=True)
    c = q_vec * (2.0 * dot)
    return a - b + c


def _euler_from_quat_xyzw(quat_angle):  # rot_utils.py:55-75
    x, y, z, w = quat_angle[:, 0], quat_angle[:, 1], quat_angle[:, 2], quat_angle[:, 3]
    roll_x = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    t2 = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch_y = np.arcsin(t2)
    yaw_z = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll_x, pitch_y, yaw_z


def _build_mimic_obs_35(root_pos, root_rot_xyzw, root_vel_w, root_ang_vel_w, dof_pos_29):  # server_motion_lib.py:83-91
    r = root_rot_xyzw.reshape(1, 4)
    roll, pitch, _ = _euler_from_quat_xyzw(r)
    rv = _quat_rotate_inverse_xyzw(r, root_vel_w.reshape(1, 3)).reshape(3)
    rw = _quat_rotate_inverse_xyzw(r, root_ang_vel_w.reshape(1, 3)).reshape(3)
    return np.concatenate([rv[0:2], root_pos[2:3], roll, pitch, rw[2:3], dof_pos_29])


class LiteralTwist2SimLoop:  # deploy_real/server_low_level_g1_sim.py (29-DoF)
    def __init__(self, policy_fn):
        self.policy = policy_fn
        self.num_actions = 29
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.default_dof_pos = np.array([
            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.4, 0.0, 1.2, 0.0, 0.0, 0.0,
            0.0, -0.4, 0.0, 1.2, 0.0, 0.0, 0.0,
        ])
        self.action_scale = 0.5
        self.ankle_idx = [4, 5, 10, 11]
        self.n_mimic_obs = 35
        self.n_proprio = 92
        self.n_single = 127
        self.history_buf = deque(maxlen=10)
        for _ in range(10):
            self.history_buf.append(np.zeros(self.n_single, dtype=np.float32))

    def step(self, data, mimic35):
        dof_pos = data.qpos[7:].astype(np.float32)
        dof_vel = data.qvel[6:].astype(np.float32)
        quat = data.sensor("orientation").data.astype(np.float32)
        ang_vel = data.sensor("angular-velocity").data.astype(np.float32)

        rpy = _quat_to_euler_wxyz(quat)
        dv = dof_vel.copy()
        dv[self.ankle_idx] = 0.0
        obs_proprio = np.concatenate([
            ang_vel * 0.25,
            rpy[:2],
            dof_pos - self.default_dof_pos,
            dv * 0.05,
            self.last_action,
        ])
        obs_mimic = np.asarray(mimic35, dtype=np.float32)
        obs_full = np.concatenate([obs_mimic, obs_proprio])
        obs_hist = np.array(self.history_buf).flatten()
        future_obs = obs_mimic.copy()
        obs_buf = np.concatenate([obs_full, obs_hist, future_obs]).astype(np.float32)[None, :]
        self.history_buf.append(obs_full)

        raw = np.asarray(self.policy(obs_buf)).squeeze()
        self.last_action = raw.copy()
        clipped = np.clip(raw, -10.0, 10.0)
        pd_target = clipped * self.action_scale + self.default_dof_pos
        return obs_buf[0], pd_target


def _policy_fn():
    from g1_teleop.assets import AssetMissing, asset_path

    try:
        path = asset_path("twist2_1017_20k_onnx")
        ort = pytest.importorskip("onnxruntime")
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        return lambda obs: sess.run([out_name], {in_name: np.asarray(obs, np.float32)})[0], "onnx"
    except AssetMissing:
        w = np.random.default_rng(0).normal(0, 0.02, (1432, 29)).astype(np.float32)
        return lambda obs: np.tanh(np.asarray(obs, np.float32) @ w) * 2.0, "stub"


def _reference(t: float, base: np.ndarray) -> RobotReference:
    from scipy.spatial.transform import Rotation

    yaw, pitch, roll = 0.4 * math.sin(0.7 * t), 0.08 * math.sin(1.3 * t), 0.05 * math.sin(0.9 * t)
    r = Rotation.from_euler("ZYX", [yaw, pitch, roll])
    q = base.copy() + 0.15 * np.sin(1.1 * t + np.arange(29))
    return RobotReference(
        seq=int(t * 50),
        t_capture_s=t,
        t_host_publish_s=math.nan,
        root_pos_m=np.array([0.1 * t, 0.02 * t, 0.78 + 0.03 * math.sin(t)]),
        root_quat_wxyz=quat_wxyz_from_rotation(r),
        joint_pos_rad=q,
        root_lin_vel_m_s=np.array([0.1, 0.02, 0.03 * math.cos(t)]),
        root_ang_vel_rad_s=np.array([0.05, -0.1, 0.28 * math.cos(0.7 * t)]),
        joint_vel_rad_s=np.zeros(29),
        status="tracking",
        source="synthetic",
    )


@pytest.fixture(scope="module")
def twist2_plant_and_cfg():
    require_asset("twist2_mjcf_sim2sim_29dof")
    require_asset("twist2_g1_meshes")
    from g1_teleop.tools.twist_sim_check import TwistPlant, prepare_sim_assets

    cfg = load_config("wbc_twist2")
    spec = load_robot_spec(cfg["robot_config"])
    xml, info = prepare_sim_assets(cfg)
    assert info["mjcf_sha256"] == "8e185a84604f2a05eaa6f13efd96bc162a68368b933605fb164e8159cd3593d2"
    return TwistPlant(xml, cfg, spec), cfg, spec


def test_adapter_equals_literal_twist2_sim_loop(twist2_plant_and_cfg):
    from g1_teleop.tools.twist_sim_check import initial_joints
    from g1_teleop.wbc_deploy.policies.twist2 import Twist2Policy, default_reference

    plant, cfg, spec = twist2_plant_and_cfg
    fn, kind = _policy_fn()
    adapter = Twist2Policy(gains_variant="sim_mujoco", infer=fn)
    literal = LiteralTwist2SimLoop(fn)
    base = default_reference().joint_pos_rad
    plant.reset([0.0, 0.0, 0.8], [1.0, 0.0, 0.0, 0.0], initial_joints(cfg, spec))
    worst_obs = worst_tgt = 0.0
    for k in range(60):
        t = 0.02 * k
        ref = _reference(t, base)
        rq = np.asarray(ref.root_quat_wxyz)
        omega_w = matrix_from_quat_wxyz(rq) @ ref.root_ang_vel_rad_s
        mimic35 = _build_mimic_obs_35(
            ref.root_pos_m, np.r_[rq[1:], rq[0]], ref.root_lin_vel_m_s, omega_w, ref.joint_pos_rad
        )
        obs_lit, pd_lit = literal.step(plant.data, mimic35)
        state = plant.read_state(t)
        obs_ad = adapter.observation(state, ref)
        tgt = adapter.step(state, ref)
        worst_obs = max(worst_obs, float(np.max(np.abs(obs_ad - obs_lit))))
        worst_tgt = max(worst_tgt, float(np.max(np.abs(tgt - pd_lit))))
        plant.step_pd(tgt, adapter.kp, adapter.kd, 20)
    assert worst_obs < 1e-5, (kind, worst_obs)
    assert worst_tgt < 1e-5, (kind, worst_tgt)


def test_short_default_stand_and_example_walk_survive(twist2_plant_and_cfg):
    require_asset("twist2_1017_20k_onnx")
    from g1_teleop.tools.twist_sim_check import initial_joints, run_case
    from g1_teleop.wbc_deploy.policies.twist2 import Twist2Policy, default_reference

    plant, cfg, spec = twist2_plant_and_cfg
    pol = Twist2Policy(gains_variant="sim_mujoco")
    ref = default_reference()
    res = run_case(
        "twist2_default_stand",
        pol,
        plant,
        lambda tau, seq: (ref, -1),
        3.0,
        eval_start_s=0.0,
        init_root_pos=cfg["sim"]["initial_root_pos_m"],
        init_root_quat=ref.root_quat_wxyz,
        init_q29=initial_joints(cfg, spec),
    )
    s = res.summary
    assert s["survived"] and s["error"] is None
    assert s["tilt_deg"]["max"] < 15.0
    assert np.isfinite(s["joint_rmse_rad"]["at_best_lag"])

    # Verify bundled TWIST2 walking example motion completes cleanly without falling
    pkl_path = require_asset("twist2_example_walk_001")
    with open(pkl_path, "rb") as f:
        m = pickle.load(f)
    from g1_teleop.contracts.conventions import heading_quat_wxyz, yaw_from_quat_wxyz
    from g1_teleop.tools.twist_sim_check import ReplaySchedule, causal_velocities

    t = np.arange(len(m["root_pos"]), dtype=np.float64) / float(m["fps"])
    r0 = np.asarray(m["root_rot"], dtype=np.float64)
    q_wxyz = np.concatenate([r0[:, 3:4], r0[:, :3]], axis=1)
    q36 = np.concatenate([m["root_pos"], q_wxyz, m["dof_pos"]], axis=1)
    vel = causal_velocities(t, q36, "box5")
    dref = default_reference(root_xy=q36[0, 0:2], yaw_rad=yaw_from_quat_wxyz(q36[0, 3:7]))
    sched = ReplaySchedule(t=t, q36=q36, vel=vel, default_ref=dref)
    res_w = run_case(
        "twist2_example_walk_001",
        pol,
        plant,
        sched,
        sched.duration_s,
        eval_start_s=sched.start_s,
        init_root_pos=[float(q36[0, 0]), float(q36[0, 1]), float(cfg["sim"]["initial_root_pos_m"][2])],
        init_root_quat=heading_quat_wxyz(q36[0, 3:7]),
        init_q29=initial_joints(cfg, spec),
    )
    sw = res_w.summary
    assert sw["survived"] and sw["error"] is None
    assert sw["tilt_deg"]["p95"] < 15.0
