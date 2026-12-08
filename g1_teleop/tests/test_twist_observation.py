"""TWIST adapter observation / action tests with a stub network (no model needed; robot and vision runtime).

Every observation term is checked against an independent computation (scipy rotations, joint lookups by NAME, scales
written out here), plus the history order of both start-up rules, the action / clip / last-action rule, the wrist rule,
failure behaviour and the WholeBodyPolicy protocol."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.contracts.conventions import quat_wxyz_from_rotation
from g1_teleop.contracts.messages import RobotReference, RobotState
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.wbc_deploy.interfaces import WholeBodyPolicy
from g1_teleop.wbc_deploy.policies.twist import TwistPolicy, rotate_world_to_body, twist_rpy_from_quat_wxyz

SPEC = load_robot_spec()
POLICY_NAMES = SPEC.subsets["body_23dof_no_wrist"]
ANKLES = ("left_ankle_pitch_joint", "left_ankle_roll_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint")
# TWIST default action pose by name (g1_mimic_distill_config.py:69-97)
DEFAULT_BY_NAME = {"left_hip_pitch_joint": -0.2, "left_knee_joint": 0.4, "left_ankle_pitch_joint": -0.2,
                   "right_hip_pitch_joint": -0.2, "right_knee_joint": 0.4, "right_ankle_pitch_joint": -0.2,
                   "left_shoulder_roll_joint": 0.4, "left_elbow_joint": 1.2,
                   "right_shoulder_roll_joint": -0.4, "right_elbow_joint": 1.2}


class SeqStub:
    """Deterministic stand-in network: returns a known action per call and records the inputs."""

    def __init__(self, actions):
        self.actions = [np.asarray(a, dtype=np.float32) for a in actions]
        self.inputs = []

    def __call__(self, obs):
        self.inputs.append(np.array(obs, copy=True))
        return self.actions[(len(self.inputs) - 1) % len(self.actions)][None, :]


def _rand_quat(rng, tilt=0.4):
    return quat_wxyz_from_rotation(Rotation.from_euler("ZYX", [rng.uniform(-math.pi, math.pi),
                                                               rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt)]))


def _state(rng) -> RobotState:
    return RobotState(t_rx_s=0.0, q=rng.uniform(SPEC.lower, SPEC.upper), dq=rng.normal(0, 3, 29),
                      quat_wxyz=_rand_quat(rng), gyro_body=rng.normal(0, 1, 3))


def _reference(rng) -> RobotReference:
    return RobotReference(seq=1, t_capture_s=1.0, t_host_publish_s=math.nan,
                          root_pos_m=np.array([rng.normal(), rng.normal(), rng.uniform(0.4, 0.9)]),
                          root_quat_wxyz=_rand_quat(rng, 0.6), joint_pos_rad=rng.uniform(SPEC.lower, SPEC.upper),
                          root_lin_vel_m_s=rng.normal(0, 1, 3), root_ang_vel_rad_s=rng.normal(0, 1, 3),
                          joint_vel_rad_s=rng.normal(0, 1, 29), status="tracking", source="synthetic")


def _independent_obs_full(state: RobotState, ref: RobotReference, last_action: np.ndarray) -> np.ndarray:
    """The 105-d [mimic | proprio] written from the TWIST spec with scipy and name lookups only."""
    r_ref = Rotation.from_quat(np.r_[ref.root_quat_wxyz[1:], ref.root_quat_wxyz[0]])
    yaw, pitch, roll = r_ref.as_euler("ZYX")
    omega_world = r_ref.apply(ref.root_ang_vel_rad_s)                        # what TWIST's motion lib stores
    mimic = [ref.root_pos_m[2], roll, pitch, yaw, *r_ref.apply(ref.root_lin_vel_m_s, inverse=True),
             r_ref.apply(omega_world, inverse=True)[2],
             *[ref.joint_pos_rad[SPEC.index(n)] for n in POLICY_NAMES]]
    r_rob = Rotation.from_quat(np.r_[state.quat_wxyz[1:], state.quat_wxyz[0]])
    _, p_rob, r_rob_roll = r_rob.as_euler("ZYX")
    dof_pos = [state.q[SPEC.index(n)] - DEFAULT_BY_NAME.get(n, 0.0) for n in POLICY_NAMES]
    dof_vel = [0.0 if n in ANKLES else 0.05 * state.dq[SPEC.index(n)] for n in POLICY_NAMES]
    proprio = [*(0.25 * np.asarray(state.gyro_body)), r_rob_roll, p_rob, *dof_pos, *dof_vel, *last_action]
    return np.array(mimic + proprio, dtype=np.float64)


def test_protocol_and_attributes():
    pol = TwistPolicy(infer=SeqStub([np.zeros(23)]))
    assert isinstance(pol, WholeBodyPolicy)
    assert pol.name == "twist_general_v1" and pol.control_dt_s == 0.02
    for a in (pol.kp, pol.kd, pol.default_q):
        assert a.shape == (29,) and np.all(np.isfinite(a))


def test_rpy_formula_matches_scipy_and_saturates():
    rng = np.random.default_rng(1)
    for _ in range(500):
        r = Rotation.from_euler("ZYX", [rng.uniform(-3.1, 3.1), rng.uniform(-1.5, 1.5), rng.uniform(-3.1, 3.1)])
        yaw, pitch, roll = r.as_euler("ZYX")
        assert np.allclose(twist_rpy_from_quat_wxyz(quat_wxyz_from_rotation(r)), [roll, pitch, yaw], atol=1e-9)
    q = quat_wxyz_from_rotation(Rotation.from_euler("Y", math.pi / 2))
    assert twist_rpy_from_quat_wxyz(q)[1] == pytest.approx(math.pi / 2, abs=1e-6)


def test_rotate_world_to_body_matches_scipy():
    rng = np.random.default_rng(2)
    for _ in range(200):
        r = Rotation.from_rotvec(rng.normal(size=3))
        v = rng.normal(size=3)
        assert np.allclose(rotate_world_to_body(quat_wxyz_from_rotation(r), v), r.apply(v, inverse=True), atol=1e-12)


def test_every_observation_term_matches_an_independent_computation():
    rng = np.random.default_rng(3)
    actions = [rng.normal(0, 2, 23) for _ in range(4)]
    stub = SeqStub(actions)
    pol = TwistPolicy(infer=stub)
    last = np.zeros(23)
    for k in range(4):
        st, ref = _state(rng), _reference(rng)
        obs = pol.observation(st, ref)
        expected = _independent_obs_full(st, ref, last)
        assert obs.dtype == np.float32 and obs.shape == (1155,)
        assert np.allclose(obs[:105], expected.astype(np.float32), atol=1e-6), np.abs(obs[:105] - expected).max()
        parts = pol.split_observation(obs)
        assert parts["ref_root_height"][0] == pytest.approx(ref.root_pos_m[2], abs=1e-6)
        assert np.all(parts["dof_vel"][[4, 5, 10, 11]] == 0.0)
        assert np.allclose(parts["last_action"], last.astype(np.float32))
        pol.step(st, ref)
        assert np.array_equal(stub.inputs[-1][0], obs)                  # the network saw exactly this observation
        last = actions[k].astype(np.float32)


def test_reference_velocity_frames():
    """Root linear velocity enters in the reference ROOT frame, the yaw rate is the body-frame z component."""
    pol = TwistPolicy(infer=SeqStub([np.zeros(23)]))
    yaw = 0.7
    r = Rotation.from_euler("z", yaw)
    ref = RobotReference(seq=0, t_capture_s=0.0, t_host_publish_s=math.nan, root_pos_m=np.array([0, 0, 0.75]),
                         root_quat_wxyz=quat_wxyz_from_rotation(r), joint_pos_rad=np.zeros(29),
                         root_lin_vel_m_s=np.array([np.cos(yaw), np.sin(yaw), 0.0]),   # 1 m/s along the heading
                         root_ang_vel_rad_s=np.array([0.0, 0.0, 0.5]), joint_vel_rad_s=np.zeros(29),
                         status="tracking", source="synthetic")
    m = pol.mimic_terms(ref)
    assert np.allclose(m[4:7], [1.0, 0.0, 0.0], atol=1e-12)                 # forward in the root frame
    assert m[7] == pytest.approx(0.5)
    assert m[3] == pytest.approx(yaw)


def test_history_is_oldest_first_and_excludes_the_current_frame():
    rng = np.random.default_rng(4)
    stub = SeqStub([rng.normal(0, 1, 23) for _ in range(13)])
    pol = TwistPolicy(infer=stub, history_init="zeros")
    fulls = []
    for k in range(13):
        st, ref = _state(rng), _reference(rng)
        obs = pol.observation(st, ref)
        hist = obs[105:].reshape(10, 105)
        for j in range(10):
            src = k - 10 + j                       # slot j holds the obs_full of step k - 10 + j
            expect = np.zeros(105, np.float32) if src < 0 else fulls[src].astype(np.float32)
            assert np.array_equal(hist[j], expect), (k, j)
        fulls.append(obs[:105].astype(np.float64))
        pol.step(st, ref)
    assert pol.n_steps == 13


def test_history_training_rule():
    rng = np.random.default_rng(5)
    pol = TwistPolicy(infer=SeqStub([rng.normal(0, 1, 23) for _ in range(5)]), history_init="training")
    fulls = []
    for k in range(5):
        st, ref = _state(rng), _reference(rng)
        obs = pol.observation(st, ref)
        hist = obs[105:].reshape(10, 105)
        if k == 0:
            assert np.all(hist == 0.0)
        elif k in (1, 2):
            assert np.all(hist == fulls[k - 1][None, :])          # refilled with copies of the newest vector
        else:                                                     # [full_1 x (10 - n_new), full_2 .. full_{k-1}]
            n_new = k - 2
            assert np.all(hist[:10 - n_new] == fulls[1][None, :])
            for i in range(2, k):
                assert np.array_equal(hist[10 - n_new + (i - 2)], fulls[i])
        fulls.append(obs[:105].copy())
        pol.step(st, ref)


def test_action_rule_clip_and_unclipped_last_action():
    raw = np.linspace(-12.0, 12.0, 23)
    pol = TwistPolicy(infer=SeqStub([raw]))
    rng = np.random.default_rng(6)
    st, ref = _state(rng), _reference(rng)
    tgt = pol.step(st, ref)
    for j, name in enumerate(POLICY_NAMES):
        i = SPEC.index(name)
        assert tgt[i] == pytest.approx(DEFAULT_BY_NAME.get(name, 0.0) + 0.5 * float(np.clip(raw[j], -10, 10)),
                                       abs=1e-6)
    nxt = pol.split_observation(pol.observation(st, ref))
    assert np.allclose(nxt["last_action"], raw.astype(np.float32))     # unclipped (-12 and 12 survive)
    assert np.allclose(pol.last_raw_action, raw.astype(np.float32))


def test_wrist_rules():
    rng = np.random.default_rng(7)
    st, ref = _state(rng), _reference(rng)
    for rule in ("reference", "zero"):
        pol = TwistPolicy(infer=SeqStub([np.zeros(23)]), wrist_roll_target=rule)
        tgt = pol.step(st, ref)
        for side in ("left", "right"):
            roll = SPEC.index(f"{side}_wrist_roll_joint")
            assert tgt[roll] == (ref.joint_pos_rad[roll] if rule == "reference" else 0.0)
            assert tgt[SPEC.index(f"{side}_wrist_pitch_joint")] == 0.0
            assert tgt[SPEC.index(f"{side}_wrist_yaw_joint")] == 0.0
    with pytest.raises(ValueError):
        TwistPolicy(infer=SeqStub([np.zeros(23)]), wrist_roll_target="copy_all")


def test_failures_raise_and_do_not_advance_the_policy():
    rng = np.random.default_rng(8)
    good = rng.normal(0, 1, 23)
    stub = SeqStub([good, np.full(23, np.nan)])
    pol = TwistPolicy(infer=stub)
    st, ref = _state(rng), _reference(rng)
    pol.step(st, ref)
    before = pol.observation(st, ref)
    with pytest.raises(ValueError):
        pol.step(st, ref)                                     # NaN network output
    assert pol.n_steps == 1
    assert np.array_equal(pol.observation(st, ref), before)   # history and last action unchanged
    bad_q = st.q.copy()
    bad_q[3] = np.nan
    with pytest.raises(ValueError):
        pol.step(RobotState(t_rx_s=0.0, q=bad_q, dq=st.dq, quat_wxyz=st.quat_wxyz, gyro_body=st.gyro_body), ref)
    with pytest.raises(ValueError):
        pol.step(RobotState(t_rx_s=0.0, q=st.q, dq=st.dq, quat_wxyz=np.zeros(4), gyro_body=st.gyro_body), ref)
    bad_ref = _reference(rng)
    bad_ref.root_quat_wxyz = np.array([2.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        pol.step(st, bad_ref)
    with pytest.raises(ValueError):
        pol.step(RobotState(t_rx_s=0.0, q=st.q[:23], dq=st.dq, quat_wxyz=st.quat_wxyz, gyro_body=st.gyro_body), ref)
    assert pol.n_steps == 1
    wrong_shape = TwistPolicy(infer=lambda obs: np.zeros((1, 22), np.float32))
    with pytest.raises(ValueError):
        wrong_shape.step(st, ref)


def test_reset_clears_history_and_last_action():
    rng = np.random.default_rng(9)
    pol = TwistPolicy(infer=SeqStub([rng.normal(0, 1, 23)]))
    st, ref = _state(rng), _reference(rng)
    first = pol.observation(st, ref)
    for _ in range(3):
        pol.step(st, ref)
    assert not np.array_equal(pol.observation(st, ref), first)
    pol.reset()
    assert np.array_equal(pol.observation(st, ref), first) and pol.n_steps == 0


def test_robot_yaw_is_not_observed():
    """Only roll / pitch of the robot enter: rotating the robot about world z leaves the observation unchanged."""
    rng = np.random.default_rng(10)
    pol = TwistPolicy(infer=SeqStub([np.zeros(23)]))
    st, ref = _state(rng), _reference(rng)
    r = Rotation.from_quat(np.r_[st.quat_wxyz[1:], st.quat_wxyz[0]])
    turned = quat_wxyz_from_rotation(Rotation.from_euler("z", 1.234) * r)
    st2 = RobotState(t_rx_s=0.0, q=st.q, dq=st.dq, quat_wxyz=turned, gyro_body=st.gyro_body)
    assert np.allclose(pol.observation(st, ref), pol.observation(st2, ref), atol=1e-6)
