"""TWIST2 adapter observation / action tests with a stub network (no model needed; robot and vision runtime).

Every 1432-d observation term is checked against an independent scipy/name-lookup calculation, plus the 10-step
history buffer order (zeros & training rules), future_obs append rule, action scale/clip, unclipped last_action,
failure behavior on malformed/non-finite inputs, and WholeBodyPolicy protocol compliance."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.contracts.conventions import quat_wxyz_from_rotation
from g1_teleop.contracts.messages import RobotReference, RobotState
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.wbc_deploy.interfaces import WholeBodyPolicy
from g1_teleop.wbc_deploy.policies.twist2 import Twist2Policy

SPEC = load_robot_spec()
ANKLES = ("left_ankle_pitch_joint", "left_ankle_roll_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint")
DEFAULT_BY_NAME = {
    "left_hip_pitch_joint": -0.2,
    "left_knee_joint": 0.4,
    "left_ankle_pitch_joint": -0.2,
    "right_hip_pitch_joint": -0.2,
    "right_knee_joint": 0.4,
    "right_ankle_pitch_joint": -0.2,
    "left_shoulder_roll_joint": 0.4,
    "left_elbow_joint": 1.2,
    "right_shoulder_roll_joint": -0.4,
    "right_elbow_joint": 1.2,
}


class SeqStub29:
    def __init__(self, actions):
        self.actions = [np.asarray(a, dtype=np.float32) for a in actions]
        self.inputs = []

    def __call__(self, obs):
        self.inputs.append(np.array(obs, copy=True))
        return self.actions[(len(self.inputs) - 1) % len(self.actions)][None, :]


def _rand_quat(rng, tilt=0.4):
    return quat_wxyz_from_rotation(
        Rotation.from_euler("ZYX", [rng.uniform(-math.pi, math.pi), rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt)])
    )


def _state(rng) -> RobotState:
    return RobotState(
        t_rx_s=0.0,
        q=rng.uniform(SPEC.lower, SPEC.upper),
        dq=rng.normal(0, 3, 29),
        quat_wxyz=_rand_quat(rng),
        gyro_body=rng.normal(0, 1, 3),
    )


def _reference(rng) -> RobotReference:
    return RobotReference(
        seq=1,
        t_capture_s=1.0,
        t_host_publish_s=math.nan,
        root_pos_m=np.array([rng.normal(), rng.normal(), rng.uniform(0.4, 0.9)]),
        root_quat_wxyz=_rand_quat(rng, 0.6),
        joint_pos_rad=rng.uniform(SPEC.lower, SPEC.upper),
        root_lin_vel_m_s=rng.normal(0, 1, 3),
        root_ang_vel_rad_s=rng.normal(0, 1, 3),
        joint_vel_rad_s=rng.normal(0, 1, 29),
        status="tracking",
        source="synthetic",
    )


def _independent_obs_full(state: RobotState, ref: RobotReference, last_action: np.ndarray) -> np.ndarray:
    """The 127-d [mimic(35) | proprio(92)] built from scipy and joint name lookups only."""
    r_ref = Rotation.from_quat(np.r_[ref.root_quat_wxyz[1:], ref.root_quat_wxyz[0]])
    _yaw, pitch, roll = r_ref.as_euler("ZYX")
    v_body = r_ref.apply(ref.root_lin_vel_m_s, inverse=True)
    mimic = [
        v_body[0],
        v_body[1],
        ref.root_pos_m[2],
        roll,
        pitch,
        ref.root_ang_vel_rad_s[2],
        *[ref.joint_pos_rad[SPEC.index(n)] for n in SPEC.joint_names],
    ]
    r_rob = Rotation.from_quat(np.r_[state.quat_wxyz[1:], state.quat_wxyz[0]])
    _, p_rob, r_rob_roll = r_rob.as_euler("ZYX")
    dof_pos = [state.q[SPEC.index(n)] - DEFAULT_BY_NAME.get(n, 0.0) for n in SPEC.joint_names]
    dof_vel = [0.0 if n in ANKLES else 0.05 * state.dq[SPEC.index(n)] for n in SPEC.joint_names]
    proprio = [*(0.25 * np.asarray(state.gyro_body)), r_rob_roll, p_rob, *dof_pos, *dof_vel, *last_action]
    return np.array(mimic + proprio, dtype=np.float64)


def test_protocol_and_attributes():
    pol = Twist2Policy(infer=SeqStub29([np.zeros(29)]))
    assert isinstance(pol, WholeBodyPolicy)
    assert pol.name == "twist2_1017_20k" and pol.control_dt_s == 0.02
    for a in (pol.kp, pol.kd, pol.default_q):
        assert a.shape == (29,) and np.all(np.isfinite(a))


def test_every_observation_term_matches_independent_computation():
    rng = np.random.default_rng(13)
    actions = [rng.normal(0, 2, 29) for _ in range(4)]
    stub = SeqStub29(actions)
    pol = Twist2Policy(infer=stub)
    last = np.zeros(29)
    for k in range(4):
        st, ref = _state(rng), _reference(rng)
        obs = pol.observation(st, ref)
        expected = _independent_obs_full(st, ref, last)
        assert obs.dtype == np.float32 and obs.shape == (1432,)
        assert np.allclose(obs[:127], expected.astype(np.float32), atol=1e-6), np.abs(obs[:127] - expected).max()
        assert np.allclose(obs[1397:1432], expected[:35].astype(np.float32), atol=1e-6)
        parts = pol.split_observation(obs)
        assert parts["ref_root_height"][0] == pytest.approx(ref.root_pos_m[2], abs=1e-6)
        assert np.all(parts["dof_vel"][[4, 5, 10, 11]] == 0.0)
        assert np.allclose(parts["last_action"], last.astype(np.float32))
        pol.step(st, ref)
        assert np.array_equal(stub.inputs[-1][0], obs)
        last = actions[k].astype(np.float32)


def test_mimic_terms_are_yaw_invariant_in_world_and_use_body_xy_velocity():
    pol = Twist2Policy(infer=SeqStub29([np.zeros(29)]))
    rng = np.random.default_rng(7)
    j = rng.uniform(SPEC.lower, SPEC.upper)
    m_list = []
    for yaw in (-1.2, 0.0, 2.3):
        r = Rotation.from_euler("ZYX", [yaw, 0.12, -0.08])
        v_world = r.apply([0.6, -0.2, 0.0])  # same body-frame velocity regardless of heading
        ref = RobotReference(
            seq=0,
            t_capture_s=0.0,
            t_host_publish_s=math.nan,
            root_pos_m=np.array([1.2, -0.5, 0.78]),
            root_quat_wxyz=quat_wxyz_from_rotation(r),
            joint_pos_rad=j,
            root_lin_vel_m_s=v_world,
            root_ang_vel_rad_s=np.array([0.05, -0.02, 0.4]),
            joint_vel_rad_s=np.zeros(29),
            status="tracking",
            source="synthetic",
        )
        m_list.append(pol.mimic_terms(ref))
    for m in m_list:
        assert np.allclose(m, m_list[0], atol=1e-12)
        assert np.allclose(m[0:2], [0.6, -0.2], atol=1e-12)
        assert m[2] == pytest.approx(0.78)
        assert np.allclose(m[3:6], [-0.08, 0.12, 0.4], atol=1e-12)


def test_history_is_oldest_first_and_excludes_current_frame():
    rng = np.random.default_rng(4)
    stub = SeqStub29([rng.normal(0, 1, 29) for _ in range(13)])
    pol = Twist2Policy(infer=stub, history_init="zeros")
    fulls = []
    for k in range(13):
        st, ref = _state(rng), _reference(rng)
        obs = pol.observation(st, ref)
        hist = obs[127:1397].reshape(10, 127)
        for j in range(10):
            src = k - 10 + j
            expect = np.zeros(127, np.float32) if src < 0 else fulls[src].astype(np.float32)
            assert np.array_equal(hist[j], expect), (k, j)
        fulls.append(obs[:127].astype(np.float64))
        pol.step(st, ref)
    assert pol.n_steps == 13


def test_history_training_rule():
    rng = np.random.default_rng(5)
    pol = Twist2Policy(infer=SeqStub29([rng.normal(0, 1, 29) for _ in range(5)]), history_init="training")
    fulls = []
    for k in range(5):
        st, ref = _state(rng), _reference(rng)
        obs = pol.observation(st, ref)
        hist = obs[127:1397].reshape(10, 127)
        if k == 0:
            assert np.all(hist == 0.0)
        elif k == 1:
            assert np.all(hist == fulls[0][None, :])
        else:
            assert np.all(hist[: max(0, 10 - (k - 1))] == fulls[0][None, :])
            for i in range(1, k):
                assert np.array_equal(hist[10 - (k - 1) + (i - 1)], fulls[i])
        fulls.append(obs[:127].copy())
        pol.step(st, ref)


def test_action_rule_clip_and_unclipped_last_action():
    raw = np.linspace(-12.0, 12.0, 29)
    pol = Twist2Policy(infer=SeqStub29([raw]))
    rng = np.random.default_rng(9)
    st, ref = _state(rng), _reference(rng)
    tgt = pol.step(st, ref)
    expected = pol.default_q + 0.5 * np.clip(raw.astype(np.float32), -10.0, 10.0)
    assert np.allclose(tgt, expected)
    assert np.allclose(pol.last_raw_action, raw.astype(np.float32))  # unclipped!


def test_rejects_nonfinite_and_bad_shapes():
    rng = np.random.default_rng(11)
    pol = Twist2Policy(infer=SeqStub29([np.zeros(29)]))
    st, ref = _state(rng), _reference(rng)

    bad_st = RobotState(t_rx_s=0.0, q=np.where(np.arange(29) == 0, np.nan, st.q), dq=st.dq,
                        quat_wxyz=st.quat_wxyz, gyro_body=st.gyro_body)
    with pytest.raises(ValueError):
        pol.step(bad_st, ref)

    bad_q = RobotState(t_rx_s=0.0, q=st.q, dq=st.dq, quat_wxyz=np.zeros(4), gyro_body=st.gyro_body)
    with pytest.raises(ValueError):
        pol.step(bad_q, ref)

    bad_out = Twist2Policy(infer=lambda obs: np.zeros((1, 23), np.float32))
    with pytest.raises(ValueError):
        bad_out.step(st, ref)

    nan_out = Twist2Policy(infer=lambda obs: np.full((1, 29), np.nan, np.float32))
    with pytest.raises(ValueError):
        nan_out.step(st, ref)
