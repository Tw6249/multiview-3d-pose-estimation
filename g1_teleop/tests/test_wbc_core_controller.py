"""Ported from tests/test_r5_g1_lowlevel.py (state machine and safety monitor tests) (git 97c45ce + working tree
2026-11-11). Changes: contracts API (RobotState / RobotReference / MotorCommand) and a fake policy on
step(state, reference); an ideal synthetic plant (measured q = last commanded q) where tracking matters; references
must pass the NEW pose-alignment gate before engaging; NEW tests for the gantry engage rule, reference validity
reasons, malformed states, policy exceptions, conditioned references, XY / velocity alignment and two-thread use.
Not ported here (other packages): MuJoCo bench closed loops with SONIC, shared-memory bus, DDS endpoint resolution.

wbc_core: G1Controller state machine. Simulated clock only: no physics, no hardware."""
from __future__ import annotations

import copy
import json
import math
import threading
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.config import load_config
from g1_teleop.contracts.conventions import host_now_s
from g1_teleop.contracts.messages import MotorCommand, RobotReference, RobotState
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.wbc_deploy.controller import PHASES, G1Controller
from g1_teleop.wbc_deploy.interfaces import ControllerApi, WholeBodyPolicy
from g1_teleop.wbc_deploy.ramp import build_ramp_plan
from g1_teleop.wbc_deploy.safety import heading_yaw

SPEC = load_robot_spec()
CFG = load_config("wbc_controller")
STANCE = SPEC.default_stance.copy()
J = SPEC.index
DT = 0.002


class EchoPolicy:
    """Stand-in policy: returns the conditioned reference joints and records every reference it was given, with the
    receive time of the state it got (= the policy tick time on the simulated clock of _advance)."""
    name = "echo"
    control_dt_s = 0.02

    def __init__(self, kp: float = 50.0, kd: float = 2.0):
        self.kp = np.full(29, kp)
        self.kd = np.full(29, kd)
        self.default_q = STANCE.copy()
        self.calls: list[RobotReference] = []
        self.tick_times: list[float] = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def step(self, state, reference):
        reference.validate()
        self.calls.append(reference)
        self.tick_times.append(float(state.t_rx_s))
        return reference.joint_pos_rad.copy()


class NoCollision:
    """Stub self-collision checker (the MuJoCo one is tested in test_wbc_core_ramp_collision.py)."""

    def __init__(self, ok: bool = True):
        self.ok, self.calls = ok, 0

    def verify_ramp_plan(self, plan, **kw):
        self.calls += 1
        return self.ok, {"stub": True, "violations": [] if self.ok else [{"kind": "new_collision"}]}


def _quat(yaw=0.0, roll=0.0):
    return Rotation.from_euler("ZYX", [yaw, 0.0, roll]).as_quat()[[3, 0, 1, 2]]


def _state(t, q=None, dq=None, quat=None, buttons=(), mode_machine=5, tau_est=None, motor_temp_c=None,
           motor_error=None, t_rx=None):
    return RobotState(t_rx_s=t if t_rx is None else t_rx, q=STANCE.copy() if q is None else np.asarray(q, float),
                      dq=np.zeros(29) if dq is None else np.asarray(dq, float),
                      quat_wxyz=np.array([1.0, 0, 0, 0]) if quat is None else np.asarray(quat, float),
                      gyro_body=np.zeros(3), mode_machine=mode_machine, buttons=frozenset(buttons), tau_est=tau_est,
                      motor_temp_c=motor_temp_c, motor_error=motor_error)


def _ref(t, joints=None, yaw=0.0, xy=(0.0, 0.0), z=0.75, status="tracking", age_s=0.03, lin_vel=(0.0, 0.0, 0.0)):
    q = np.r_[xy[0], xy[1], z, _quat(yaw), STANCE if joints is None else joints]
    dq = np.r_[lin_vel, np.zeros(3), np.zeros(29)]
    return RobotReference.from_q36_dq35(q, dq, seq=int(round(t * 30)), t_capture_s=t - 0.05, status=status,
                                        source="synthetic", t_host_publish_s=t - age_s)


def _with(joints=None, **offsets):
    q = STANCE.copy() if joints is None else np.asarray(joints, float).copy()
    for name, v in offsets.items():
        q[J(name)] += v
    return q


class Plant:
    """Ideal plant: measured q = last commanded q (perfect PD), dq = 0; extra state fields via `kw`."""

    def __init__(self, q0=None, **kw):
        self.q = STANCE.copy() if q0 is None else np.asarray(q0, float).copy()
        self.kw = kw

    def state(self, t):
        return _state(t, q=self.q, **self.kw)

    def apply(self, cmd):
        if cmd is not None:
            cmd.validate()
            if cmd.phase != "DAMPING":
                self.q = cmd.q.copy()


def _ctrl(stage="ground", control="policy", cfg=CFG, policy=None, checker=None, **kw):
    return G1Controller(policy or EchoPolicy(), stage=stage, control=control, cfg=cfg,
                        collision_checker=checker or NoCollision(), **kw)


def _advance(ctrl, t0, duration, plant=None, ref_fn=None, state_fn=None, decim=10, cmds=None):
    """Command ticks every DT (policy tick every `decim`) on a simulated clock; returns the last tick time."""
    n = int(round(duration / DT))
    t = t0
    for k in range(n):
        t = t0 + (k + 1) * DT
        st = state_fn(t) if state_fn else (plant.state(t) if plant else _state(t))
        if k % decim == 0:
            ctrl.policy_tick(st, ref_fn(t) if ref_fn else None, t)
        cmd = ctrl.command_tick(st, t)
        if plant is not None:
            plant.apply(cmd)
        elif cmd is not None:
            cmd.validate()
        if cmds is not None:
            cmds.append((t, cmd))
    return t


def _to_stance(ctrl, plant=None, t0=0.0, ref_fn=None, state_fn=None):
    t = t0
    for _ in range(200):
        t = _advance(ctrl, t, 0.1, plant, ref_fn, state_fn)
        if ctrl.phase != "RAMP" and ctrl.phase != "WAIT_STATE":
            break
    assert ctrl.phase == "STANCE", ctrl.events
    return t


def _phases(ctrl):
    return [e["to"] for e in ctrl.events if "to" in e]


def _rejections(ctrl):
    return [e["engage_rejected"] for e in ctrl.events if "engage_rejected" in e]


def _engaged(ctrl, plant, t, ref_fn=lambda tt: _ref(tt), align_s=1.2):
    t = _advance(ctrl, t, align_s, plant, ref_fn)
    ctrl.request_engage()
    t = _advance(ctrl, t, 0.04, plant, ref_fn)
    assert ctrl.phase == "CLUTCH", (ctrl.events[-3:], ctrl.alignment_status.summary())
    return t


# ---- interfaces ---------------------------------------------------------------------------------------------------
def test_controller_and_fake_policy_match_the_interfaces():
    ctrl = _ctrl()
    assert isinstance(ctrl, ControllerApi) and isinstance(EchoPolicy(), WholeBodyPolicy)
    assert ctrl.phase == "WAIT_STATE" and ctrl.ref_mode == "rate_match"
    assert np.allclose(ctrl.stance_q, STANCE) and ctrl.stance_height_m == CFG["stance"]["height_m"]


# ---- WAIT_STATE / RAMP / STANCE ------------------------------------------------------------------------------------
def test_nothing_sent_before_state_then_ramp_from_measured_to_stance():
    ctrl = _ctrl()
    assert ctrl.command_tick(None, 0.002) is None
    assert ctrl.command_tick(_state(0.0), 0.05) is None and ctrl.phase == "WAIT_STATE"   # 50 ms old state: not heard
    q0 = np.clip(STANCE + 0.03 * np.sign(np.arange(29) % 2 - 0.5), SPEC.lower, SPEC.upper)
    c = ctrl.command_tick(_state(0.054, q=q0), 0.054)
    assert ctrl.phase == "RAMP" and np.allclose(c.q, q0) and ctrl.mode_machine == 5
    plan = build_ramp_plan(q0, STANCE, SPEC.lower, SPEC.upper, CFG["startup"], joint_names=SPEC.joint_names)
    n_mid = int(round((plan.stage1_s + 0.5 * plan.stage2_s) / DT))
    cmds = []
    t = _advance(ctrl, 0.054, n_mid * DT, state_fn=lambda tt: _state(tt, q=q0), cmds=cmds)
    assert np.allclose(cmds[-1][1].q, plan.evaluate(t - 0.054)[0])
    assert np.allclose(cmds[-1][1].q, 0.5 * (plan.q_clear + plan.q_stance), atol=2e-3)   # stage-2 cosine midpoint
    _advance(ctrl, t, plan.total_s - (t - 0.054) + 0.1, state_fn=lambda tt: _state(tt))
    assert ctrl.phase == "STANCE" and ctrl.policy.resets == 1
    assert _phases(ctrl) == ["RAMP", "STANCE"]


def test_gain_soft_start_and_open_loop_waist_floor_in_ramp():
    ctrl = _ctrl(stage="hang")
    c0 = ctrl.command_tick(_state(0.002), 0.002)
    assert ctrl.phase == "RAMP" and np.allclose(c0.kp, 0.0) and np.allclose(c0.kd, 0.0)
    cmds = []
    _advance(ctrl, 0.002, CFG["startup"]["gain_ramp_s"] + 0.01, cmds=cmds)
    c = cmds[-1][1]
    waist = SPEC.group_indices("waist")
    other = np.setdiff1d(np.arange(29), waist)
    assert np.allclose(c.kp[waist], CFG["startup"]["open_loop_waist_kp_min"]) and np.allclose(c.kp[other], 50.0)
    assert np.allclose(c.kd[waist], CFG["startup"]["open_loop_waist_kd_min"]) and np.allclose(c.kd[other], 2.0)
    kps = [cmd.kp[0] for _, cmd in cmds]
    assert all(b >= a - 1e-12 for a, b in zip(kps, kps[1:]))                # monotonic soft start
    zg = _ctrl(stage="zero_gain")
    cmds = []
    zg.command_tick(_state(0.002), 0.002)
    _advance(zg, 0.002, CFG["startup"]["gain_ramp_s"] + 0.2, cmds=cmds)
    assert zg.phase == "RAMP" and all(np.all(c.kp == 0.0) and np.all(c.kd == 0.0) for _, c in cmds)


# ---- engage / track / disengage --------------------------------------------------------------------------------------
def test_full_phase_sequence_and_conditioned_references():
    pol = EchoPolicy()
    plant = Plant()
    ctrl = _ctrl(policy=pol)
    t = _to_stance(ctrl, plant)
    stance_refs = list(pol.calls)
    assert stance_refs and all(r.status == "stance" and r.source == "stance" for r in stance_refs)
    assert np.allclose(stance_refs[-1].joint_pos_rad, STANCE) and stance_refs[-1].root_pos_m[2] == ctrl.stance_height_m
    t = _engaged(ctrl, plant, t)
    t = _advance(ctrl, t, CFG["engage"]["clutch_s"] + 0.1, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "TRACK"
    ctrl.request_disengage()
    t = _advance(ctrl, t, CFG["engage"]["clutch_s"] + 0.1, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "STANCE" and ctrl.damping_reason is None
    assert _phases(ctrl) == ["RAMP", "STANCE", "CLUTCH", "TRACK", "UNCLUTCH", "STANCE"]
    statuses = [r.status for r in pol.calls]
    assert statuses[0] == "stance" and statuses[-1] == "stance"
    assert "tracking" in statuses and "returning_to_stance" in statuses and pol.resets == 1
    # stamped with the policy tick that produced it (state t_rx_s = tick time here), never with the bus reference's
    # publish time (tick - 30 ms); the former "<= last tick" check could not fail (review 2026-11-12)
    assert [r.t_host_publish_s for r in pol.calls] == pol.tick_times
    engage_ev = next(e for e in ctrl.events if e.get("to") == "CLUTCH")
    assert engage_ev["reason"] == "operator_engage" and engage_ev["alignment_held_s"] >= CFG["pose_alignment"]["hold_s"]
    assert any(e.get("alignment") == "passed" for e in ctrl.events)


def test_engage_rejections_follow_the_check_order():
    plant = Plant()
    ctrl = _ctrl()
    ctrl.command_tick(plant.state(0.002), 0.002)
    assert ctrl.phase == "RAMP"
    ctrl.request_engage()                                                    # before STANCE: dropped
    t = _advance(ctrl, 0.002, 0.1, plant, lambda tt: _ref(tt))
    t = _to_stance(ctrl, plant, t, ref_fn=lambda tt: _ref(tt))
    t = _advance(ctrl, t, 1.5, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "STANCE" and not _rejections(ctrl)                  # the dropped request did not survive

    def attempt(ref_fn, settle_s=0.04):
        """New rejection reason of one engage request, or None if it was accepted."""
        nonlocal t
        t = _advance(ctrl, t, settle_s, plant, ref_fn)
        n = len(_rejections(ctrl))
        ctrl.request_engage()
        t = _advance(ctrl, t, 0.04, plant, ref_fn)
        rej = _rejections(ctrl)
        return rej[-1] if len(rej) > n else None

    assert attempt(lambda tt: _ref(tt, status="calibrating")) == "reference_calibrating_stale_or_invalid"
    assert attempt(lambda tt: _ref(tt, age_s=0.5)) == "reference_tracking_stale_or_invalid"
    assert attempt(lambda tt: _ref(tt, status="recovering")) == "reference_recovering_fresh"
    assert attempt(lambda tt: _ref(tt), settle_s=0.1) == "reference_fallback_recovering"   # loss fallback blending
    assert attempt(lambda tt: _ref(tt), settle_s=0.4) == "pose_alignment_holding"
    assert attempt(lambda tt: _ref(tt, joints=_with(left_elbow_joint=0.6)), settle_s=0.5) == "pose_alignment_deviation"
    ev = [e for e in ctrl.events if e.get("engage_rejected") == "pose_alignment_deviation"][-1]
    assert ev["alignment"]["worst_joint"] == "left_elbow_joint" and "left_elbow_joint" in ev["alignment"][
        "blocking_dev_thr_rad"]
    assert ctrl.phase == "STANCE"
    assert attempt(lambda tt: _ref(tt), settle_s=1.5) is None and ctrl.phase == "CLUTCH"
    assert attempt(lambda tt: _ref(tt)) == "phase_CLUTCH"
    ctrl.request_safe_stop(t)
    assert attempt(lambda tt: _ref(tt)) == "safe_stop_active"
    assert ctrl.stats()["engage_rejected"]["pose_alignment_deviation"] == 1


def test_rl_policy_engage_is_forbidden_on_the_gantry_but_pd_reference_may_engage():
    pol = EchoPolicy()
    plant = Plant()
    ctrl = _ctrl(stage="hang", policy=pol)
    t = _to_stance(ctrl, plant)
    t = _advance(ctrl, t, 1.2, plant, lambda tt: _ref(tt))
    assert ctrl.alignment_status.passed
    ctrl.request_engage()
    _advance(ctrl, t, 0.1, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "STANCE" and _rejections(ctrl) == ["policy_engage_forbidden_in_stage_hang"]
    assert ctrl.stats()["policy_engage_allowed"] is False and pol.calls     # the policy still holds the stance
    pd_pol = EchoPolicy()
    plant = Plant()
    pd = _ctrl(stage="hang", control="pd_reference", policy=pd_pol)
    t = _to_stance(pd, plant)
    _engaged(pd, plant, t)
    assert pd.phase == "CLUTCH" and not pd_pol.calls                        # pd_reference never calls the policy


def test_yaw_offset_fixed_at_engage_and_xy_relative_to_the_engage_point():
    imu_yaw = math.radians(-30.0)
    pol = EchoPolicy()
    plant = Plant(quat=_quat(imu_yaw))
    ctrl = _ctrl(policy=pol)
    t = _to_stance(ctrl, plant)
    assert abs(heading_yaw(pol.calls[-1].root_quat_wxyz) - imu_yaw) < 1e-9   # stance at the robot's heading
    move = {"t0": None}

    def ref(tt):
        dt = 0.0 if move["t0"] is None or tt < move["t0"] else tt - move["t0"]
        moving = move["t0"] is not None and tt >= move["t0"]
        return _ref(tt, yaw=math.pi / 2 + 0.1 * dt, xy=(3.9 + 0.2 * dt, 0.4),
                    lin_vel=(0.2, 0.0, 0.0) if moving else (0.0, 0.0, 0.0))

    t = _engaged(ctrl, plant, t, ref)
    move["t0"] = t + 0.2
    ev = next(e for e in ctrl.events if e.get("to") == "CLUTCH")
    assert ev["yaw_offset_rad"] == pytest.approx(imu_yaw - math.pi / 2, abs=1e-3)
    t = _advance(ctrl, t, 3.0, plant, ref)
    assert ctrl.phase == "TRACK"
    last = pol.calls[-1]
    elapsed = max(0.0, last.t_host_publish_s - move["t0"])                  # time of the last policy tick
    expected_yaw = imu_yaw + 0.1 * elapsed                                   # later turns pass through
    assert abs(np.angle(np.exp(1j * (heading_yaw(last.root_quat_wxyz) - expected_yaw)))) < math.radians(2.0)
    off = imu_yaw - math.pi / 2
    disp = 0.2 * elapsed
    expected_xy = np.array([math.cos(off) * disp, math.sin(off) * disp])    # starts at 0, rotated displacement
    assert np.linalg.norm(last.root_pos_m[:2] - expected_xy) < 0.06
    assert np.allclose(last.root_lin_vel_m_s, [0.2 * math.cos(off), 0.2 * math.sin(off), 0.0], atol=1e-9)
    assert last.root_pos_m[2] == pytest.approx(0.75, abs=1e-6) and last.status == "tracking"
    clutch = [r for r in pol.calls if r.status == "tracking"][0]
    assert np.linalg.norm(clutch.root_pos_m[:2]) < 1e-6                     # no jump towards the camera-world XY


def test_reference_loss_in_track_goes_through_the_fallback_not_damping():
    pol = EchoPolicy()
    plant = Plant()
    ctrl = _ctrl(policy=pol)
    t = _engaged(ctrl, plant, _to_stance(ctrl, plant))
    t = _advance(ctrl, t, 2.2, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "TRACK"
    t_up = t

    def raised(tt):
        a = min(1.0, (tt - t_up) / 2.0)
        return _ref(tt, joints=_with(left_shoulder_roll_joint=0.8 * a))
    t = _advance(ctrl, t, 3.0, plant, raised)
    arm = J("left_shoulder_roll_joint")
    assert abs(plant.q[arm] - (STANCE[arm] + 0.8)) < 0.01
    t_cut = t
    cmds = []
    t = _advance(ctrl, t, 0.3, plant, lambda tt: None, cmds=cmds)            # within hold_s: held
    assert abs(cmds[-1][1].q[arm] - (STANCE[arm] + 0.8)) < 0.01
    t = _advance(ctrl, t, 2.5, plant, lambda tt: None, cmds=cmds)            # after hold + return: stance
    assert ctrl.phase == "TRACK" and ctrl.damping_reason is None
    assert abs(cmds[-1][1].q[arm] - STANCE[arm]) < 1e-6
    after = [r.status for r in pol.calls if r.t_host_publish_s > t_cut]
    assert after[0] == "hold" and "returning_to_stance" in after and after[-1] == "stance"
    ctrl.request_disengage()
    _advance(ctrl, t, 2.2, plant)
    assert ctrl.phase == "STANCE" and ctrl.damping_reason is None


def test_reference_validity_reasons():
    plant = Plant()
    ctrl = _ctrl()
    t = _to_stance(ctrl, plant)

    def tick(ref):
        nonlocal t
        t += 0.02
        return ctrl.policy_tick(plant.state(t), ref, t)
    d = tick(None)
    assert d["ref_valid"] is False and d["ref_invalid"] == "no_reference" and d["ref_status"] == "none"
    r = _ref(t + 0.02)
    r.t_host_publish_s = float("nan")
    assert tick(r)["ref_invalid"] == "not_published"
    assert tick(_ref(t + 0.02, age_s=0.2))["ref_invalid"] == "stale"
    assert tick(_ref(t + 0.02, age_s=-0.02))["ref_invalid"] == "published_in_future"
    d = tick(_ref(t + 0.02, age_s=-0.003))
    assert d["ref_valid"] is True and d["ref_age_ms"] == pytest.approx(-3.0)
    d = tick(_ref(t + 0.02, status="hold"))
    assert d["ref_invalid"] == "status_hold" and d["ref_status"] == "hold"
    r = _ref(t + 0.02)
    r.joint_pos_rad[5] = float("inf")
    assert tick(r)["ref_invalid"] == "nonfinite"
    r = _ref(t + 0.02)
    r.root_quat_wxyz = r.root_quat_wxyz * 1.1
    assert tick(r)["ref_invalid"] == "root_quaternion_not_unit"
    r = _ref(t + 0.02)
    r.joint_pos_rad = r.joint_pos_rad[:28]
    assert tick(r)["ref_invalid"] == "malformed"
    assert ctrl.phase == "STANCE" and ctrl.damping_reason is None


# ---- faults ----------------------------------------------------------------------------------------------------------
def _stall_ticks(ctrl, t0, duration, state_fn):
    """Command ticks only (every thread but the 500 Hz one frozen), states from state_fn(t)."""
    out, t = [], t0
    for k in range(int(round(duration / DT))):
        t = t0 + (k + 1) * DT
        out.append(ctrl.command_tick(state_fn(t), t))
    return t, out


def test_short_lowstate_stall_holds_the_last_command_then_continues():
    """2026-11-17 real robot: a 20.8 ms garbage collection made the LowState 23.4 ms old; that must not drop a
    standing robot. The last command is repeated unchanged and the run continues."""
    plant = Plant()
    ctrl = _ctrl()
    t = _to_stance(ctrl, plant)
    q_last, (kp_last, kd_last) = ctrl._last_cmd_q.copy(), ctrl._last_cmd_gains
    t_frozen = t
    t, cmds = _stall_ticks(ctrl, t, 0.04, lambda tt: plant.state(t_frozen))      # LowState up to 40 ms old
    held = [c for c in cmds if c is not None and np.array_equal(c.q, q_last)]
    assert ctrl.phase == "STANCE" and ctrl.damping_reason is None
    assert len(held) >= 9 and all(np.array_equal(c.kp, kp_last) and np.array_equal(c.kd, kd_last) for c in held)
    t = _advance(ctrl, t, 0.2, plant)
    assert ctrl.phase == "STANCE" and ctrl.damping_reason is None
    stalls = [e for e in ctrl.events if "stall" in e]
    ends = [e for e in ctrl.events if "stall_end" in e]
    assert stalls[0]["stall"] == "lowstate_stale" and ends and ends[0]["held_ms"] > 0.0
    assert 9 <= ctrl.stats()["stall_hold_ticks"] <= 11              # the ticks with a LowState older than 20 ms


def test_long_lowstate_stall_still_latches_damping():
    plant = Plant()
    ctrl = _ctrl()
    t = _to_stance(ctrl, plant)
    t_frozen = t
    t, cmds = _stall_ticks(ctrl, t, 0.15, lambda tt: plant.state(t_frozen))      # 20 ms stale + 80 ms hold < 150
    assert ctrl.phase == "DAMPING" and ctrl.damping_reason == "lowstate_stale"
    damp_ev = [e for e in ctrl.events if e.get("to") == "DAMPING"][0]
    assert damp_ev["stall_held_ms"] > 79.0
    c = cmds[-1]
    assert np.all(c.kp == 0.0) and np.all(c.kd == CFG["damping_kd"]) and c.phase == "DAMPING"
    _advance(ctrl, t, 0.5, plant, lambda tt: _ref(tt))                   # healthy afterwards: still latched
    assert ctrl.phase == "DAMPING"
    ctrl2 = _ctrl()
    t = _to_stance(ctrl2, Plant())
    t, cmds = _stall_ticks(ctrl2, t, 0.15, lambda tt: None)               # no LowState at all
    assert ctrl2.damping_reason == "lowstate_stale" and cmds[-1].phase == "DAMPING" and np.all(cmds[-1].q == 0.0)


def test_stall_while_following_blends_back_to_the_stance():
    plant = Plant()
    ctrl = _ctrl()
    t = _to_stance(ctrl, plant, ref_fn=lambda tt: _ref(tt))
    t = _engaged(ctrl, plant, t)
    t = _advance(ctrl, t, CFG["engage"]["clutch_s"] + 0.1, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "TRACK"
    t_frozen = t
    t, _ = _stall_ticks(ctrl, t, 0.04, lambda tt: plant.state(t_frozen))
    assert ctrl.phase == "TRACK"                                          # held, not damped
    t = _advance(ctrl, t, 0.1, plant, lambda tt: _ref(tt))
    ev = [e for e in ctrl.events if e.get("to") == "UNCLUTCH"]
    assert ev and ev[-1]["reason"] == "stall_recovered" and ctrl.phase == "UNCLUTCH"
    t = _advance(ctrl, t, CFG["engage"]["clutch_s"] + 0.1, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "STANCE" and ctrl.damping_reason is None


def test_stall_hold_zero_restores_immediate_damping():
    cfg = json.loads(json.dumps(CFG))
    cfg["watchdog"]["stall_hold_ms"] = 0.0
    plant = Plant()
    ctrl = _ctrl(cfg=cfg)
    t = _to_stance(ctrl, plant)
    c = ctrl.command_tick(_state(t + DT, t_rx=t + DT - 0.05), t + DT)
    assert ctrl.phase == "DAMPING" and ctrl.damping_reason == "lowstate_stale"
    assert np.all(c.kp == 0.0) and c.phase == "DAMPING"
    bad = json.loads(json.dumps(CFG))
    bad["watchdog"]["stall_hold_ms"] = -1.0
    with pytest.raises(ValueError):
        _ctrl(cfg=bad)


_BAD_Q = STANCE.copy()
_BAD_Q[J("left_knee_joint")] = 3.2
_FAST = np.zeros(29)
_FAST[J("right_elbow_joint")] = 25.0


@pytest.mark.parametrize("stage,kw,expected", [
    ("ground", {"quat": _quat(roll=math.radians(40.0))}, "tilt_exceeded"),
    ("hang", {"quat": _quat(roll=math.radians(30.0))}, "tilt_exceeded"),
    ("ground", {"buttons": {"L2", "B"}}, "remote_damping_combo"),
    ("ground", {"q": _BAD_Q}, "joint_outside_limits"),
    ("ground", {"dq": _FAST}, "joint_speed_exceeded"),
    ("hang", {"motor_temp_c": np.r_[np.full(28, 35.0), 78.0]}, "motor_overtemp"),
    ("hang", {"tau_est": np.r_[200.0, np.zeros(28)]}, "motor_overtorque"),
    ("hang", {"motor_error": np.r_[0, 4, np.zeros(27, dtype=int)]}, "motor_driver_fault"),
    ("ground", {"q": np.r_[np.nan, STANCE[1:]]}, "state_nonfinite"),
    ("ground", {"q": STANCE[:28]}, "state_malformed"),
])
def test_every_state_monitor_latches_damping(stage, kw, expected):
    plant = Plant()
    ctrl = _ctrl(stage=stage)
    t = _to_stance(ctrl, plant)
    c = ctrl.command_tick(_state(t + DT, **kw), t + DT)
    assert ctrl.phase == "DAMPING" and ctrl.damping_reason == expected
    c.validate()
    assert np.all(c.kp == 0.0) and np.all(c.kd == CFG["damping_kd"])
    _advance(ctrl, t + DT, 0.3, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "DAMPING" and ctrl.damping_reason == expected


@pytest.mark.parametrize("kw,expected", [({"q": STANCE[:28]}, "state_malformed"),
                                         ({"q": np.r_[np.nan, STANCE[1:]]}, "state_nonfinite"),
                                         ({"quat": np.zeros(4)}, "tilt_exceeded")])
def test_faulty_first_state_latches_damping_without_startup_diagnosis(kw, expected):
    checker = NoCollision()
    ctrl = _ctrl(stage="ground", checker=checker)
    c = ctrl.command_tick(_state(0.002, **kw), 0.002)
    assert ctrl.phase == "DAMPING" and ctrl.damping_reason == expected and c.phase == "DAMPING"
    c.validate()
    d = ctrl.policy_tick(_state(0.004, **kw), _ref(0.004), 0.004)
    assert d["phase"] == "DAMPING"
    assert checker.calls == (1 if expected == "tilt_exceeded" else 0)


def test_policy_target_stale_and_mode_machine_mismatch():
    plant = Plant()
    ctrl = _ctrl()
    t = _to_stance(ctrl, plant)
    for k in range(40):                                                      # command ticks only: no policy for 80 ms
        ctrl.command_tick(plant.state(t + DT * (k + 1)), t + DT * (k + 1))
    assert ctrl.phase == "STANCE" and ctrl.damping_reason is None             # 20 ms past the limit: held
    t = _advance(ctrl, t + DT * 40, 0.1, plant)                                # the policy is back
    assert ctrl.phase == "STANCE" and any(e.get("stall_end") == "policy_target_stale" for e in ctrl.events)
    for k in range(100):                                                     # no policy for 200 ms
        ctrl.command_tick(plant.state(t + DT * (k + 1)), t + DT * (k + 1))
    assert ctrl.damping_reason == "policy_target_stale"
    ctrl = _ctrl(mode_machine_expected=6)
    ctrl.command_tick(_state(0.002), 0.002)
    assert ctrl.damping_reason == "mode_machine_mismatch"
    ok = _ctrl(mode_machine_expected=5)
    ok.command_tick(_state(0.002), 0.002)
    assert ok.phase == "RAMP"


def test_tracking_error_only_in_powered_stages_and_startup_advisory_in_zero_gain():
    limp_q = STANCE.copy()
    limp_q[J("left_hip_yaw_joint")] = -1.9          # > 1.50 rad startup gate and > 1.2 rad tracking error
    zg = _ctrl(stage="zero_gain")
    cmds = []
    t = _to_stance(zg, state_fn=lambda tt: _state(tt, q=limp_q))
    _advance(zg, t, 0.5, state_fn=lambda tt: _state(tt, q=limp_q), cmds=cmds)
    assert zg.phase == "STANCE" and all(np.all(c.kp == 0) and np.all(c.kd == 0) for _, c in cmds)
    assert any(e.get("startup_advisory") == "startup_pose_unsafe" for e in zg.events)
    stuck_q = STANCE.copy()
    stuck_q[J("left_hip_yaw_joint")] = -1.35        # passes the 1.50 rad startup gate, fails the tracking check
    hang = _ctrl(stage="hang")
    t = 0.0
    for _ in range(100):
        t = _advance(hang, t, 0.1, state_fn=lambda tt: _state(tt, q=stuck_q))
        if hang.phase == "DAMPING":
            break
    assert hang.damping_reason == "tracking_error_exceeded"
    dry = _ctrl(stage="dry_run")
    t = _to_stance(dry, state_fn=lambda tt: _state(tt, q=stuck_q))
    _advance(dry, t, 0.5, state_fn=lambda tt: _state(tt, q=stuck_q))
    assert dry.phase == "STANCE"


class _NaNPolicy(EchoPolicy):
    def step(self, state, reference):
        return np.full(29, np.nan)


class _ShortPolicy(EchoPolicy):
    def step(self, state, reference):
        return np.zeros(28)


class _RaisingPolicy(EchoPolicy):
    def step(self, state, reference):
        raise RuntimeError("onnx session died")


@pytest.mark.parametrize("policy,reason", [(_NaNPolicy(), "policy_nonfinite"), (_ShortPolicy(), "policy_nonfinite"),
                                           (_RaisingPolicy(), "policy_exception:RuntimeError")])
def test_policy_failures_latch_damping(policy, reason):
    ctrl = _ctrl(policy=policy)
    t = 0.0
    for _ in range(100):
        t = _advance(ctrl, t, 0.1)
        if ctrl.phase == "DAMPING":
            break
    assert ctrl.damping_reason == reason
    if reason.startswith("policy_exception"):
        assert "onnx session died" in next(e for e in ctrl.events if e.get("to") == "DAMPING")["error"]


def test_startup_gate_faults_in_powered_stages_only():
    twisted = STANCE.copy()
    twisted[J("left_hip_yaw_joint")] = -1.9053
    ctrl = _ctrl(stage="hang")
    c = ctrl.command_tick(_state(0.002, q=twisted), 0.002)
    assert ctrl.phase == "DAMPING" and ctrl.damping_reason == "startup_pose_unsafe" and np.all(c.kp == 0.0)
    assert ctrl.startup_detail["joints_exceeding_deviation_gate"][0]["joint"] == "left_hip_yaw_joint"
    swing = np.zeros(29)
    swing[0] = 1.4
    ctrl = _ctrl(stage="hang")
    ctrl.command_tick(_state(0.002, dq=swing), 0.002)
    assert ctrl.damping_reason == "startup_motion_unsafe"
    bad = NoCollision(ok=False)
    ctrl = _ctrl(stage="ground", checker=bad)
    ctrl.command_tick(_state(0.002), 0.002)
    assert ctrl.damping_reason == "startup_self_collision_risk" and bad.calls == 1
    for stage in ("dry_run", "zero_gain"):
        unused = NoCollision(ok=False)
        ctrl = _ctrl(stage=stage, checker=unused)
        ctrl.command_tick(_state(0.002, q=twisted), 0.002)
        assert ctrl.phase == "RAMP" and unused.calls == 0


# ---- safe stop ---------------------------------------------------------------------------------------------------
def test_safe_stop_from_track_unclutches_holds_stance_then_softly_decays_gains():
    plant = Plant()
    ctrl = _ctrl(stage="ground")
    t = _engaged(ctrl, plant, _to_stance(ctrl, plant))
    t = _advance(ctrl, t, 2.2, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "TRACK"
    ctrl.request_safe_stop(t)
    cmds = []
    for _ in range(100):
        t = _advance(ctrl, t, 0.1, plant, lambda tt: _ref(tt), cmds=cmds)
        if ctrl.phase == "DAMPING":
            break
    assert _phases(ctrl) == ["RAMP", "STANCE", "CLUTCH", "TRACK", "UNCLUTCH", "STANCE", "SOFT_STOP", "DAMPING"]
    assert ctrl.damping_reason == "safe_stop"
    ev = {e["to"]: e["t_s"] for e in ctrl.events if "to" in e and e["t_s"] > 0.0 and e["to"] in ("SOFT_STOP",
                                                                                             "DAMPING")}
    stance_t = [e["t_s"] for e in ctrl.events if e.get("to") == "STANCE"][-1]
    assert ev["SOFT_STOP"] - stance_t >= CFG["shutdown"]["stance_hold_s"] - 1e-6
    assert ev["DAMPING"] - ev["SOFT_STOP"] == pytest.approx(CFG["shutdown"]["gain_decay_s"], abs=2 * DT)
    soft = [c for _, c in cmds if c.phase == "SOFT_STOP"]
    kp = np.array([c.kp[0] for c in soft])
    kd = np.array([c.kd[0] for c in soft])
    assert kp[0] == pytest.approx(50.0) and np.all(np.diff(kp) <= 1e-12) and kp[-1] < 0.5
    assert kd[0] == pytest.approx(2.0) and kd[-1] == pytest.approx(CFG["damping_kd"], abs=0.01)
    assert all(np.allclose(c.q, soft[0].q) for c in soft)                   # holds the last commanded pose
    assert not ctrl.is_safe_stop_done(ev["DAMPING"] + 0.4)
    assert ctrl.is_safe_stop_done(ev["DAMPING"] + CFG["shutdown"]["final_damping_s"])


def test_safe_stop_in_dry_run_zero_gain_ramp_and_wait_state():
    for stage in ("dry_run", "zero_gain"):
        ctrl = _ctrl(stage=stage)
        t = _to_stance(ctrl, Plant())
        ctrl.request_safe_stop(t)
        assert ctrl.phase == "DAMPING" and ctrl.damping_reason == "safe_stop"
        assert ctrl.is_safe_stop_done(t) == (stage == "dry_run")
    ramp = _ctrl(stage="ground")
    t = _advance(ramp, 0.0, 0.5)
    assert ramp.phase == "RAMP"
    ramp.request_safe_stop(t)
    assert ramp.phase == "SOFT_STOP"
    _advance(ramp, t, CFG["shutdown"]["gain_decay_s"] + 0.05)
    assert ramp.phase == "DAMPING" and ramp.damping_reason == "safe_stop"
    assert [e.get("reason") for e in ramp.events if e.get("to") == "SOFT_STOP"] == ["safe_stop_from_ramp"]
    wait = _ctrl(stage="ground")
    wait.request_safe_stop(0.001)
    assert wait.is_safe_stop_done(0.001)
    wait.command_tick(_state(0.002), 0.002)
    assert wait.phase == "DAMPING" and wait.damping_reason == "safe_stop"


# ---- stages and controls ---------------------------------------------------------------------------------------------
def test_pd_reference_stage_restrictions_gains_and_conditioning():
    with pytest.raises(ValueError):
        _ctrl(stage="ground", control="pd_reference")
    for stage in ("dry_run", "zero_gain", "hang"):
        _ctrl(stage=stage, control="pd_reference")
    for key, stage in (("pd_reference_stages", "ground"), ("policy_engage_stages", "hang"),
                       ("release_mode_allowed_stages", "ground")):
        cfg = copy.deepcopy(CFG)
        cfg["safety"][key] = list(cfg["safety"][key]) + [stage]
        with pytest.raises(ValueError):
            _ctrl(stage="dry_run", cfg=cfg)
    with pytest.raises(ValueError):
        _ctrl(stage="gantry")
    with pytest.raises(ValueError):
        _ctrl(control="sonic")
    pol = EchoPolicy()
    plant = Plant()
    pd = _ctrl(stage="hang", control="pd_reference", policy=pol)
    assert pd.ref_mode == "off"
    cmds = []
    t = _to_stance(pd, plant)
    _advance(pd, t, 0.2, plant, cmds=cmds)
    c = cmds[-1][1]
    waist = SPEC.group_indices("waist")
    assert np.allclose(c.kp[waist], 80.0) and np.allclose(c.kd[waist], 4.0) and np.allclose(c.q, STANCE)
    assert not pol.calls


def test_remote_combos_are_rising_edge():
    plant = Plant()
    ctrl = _ctrl()
    t = _to_stance(ctrl, plant)
    t = _advance(ctrl, t, 1.2, plant, lambda tt: _ref(tt))
    plant.kw = {"buttons": {"R1", "A"}}                                       # held for 1 s
    t = _advance(ctrl, t, 1.0, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "CLUTCH" and not _rejections(ctrl)                   # one request, no repeats while held
    plant.kw = {}
    t = _advance(ctrl, t, 1.5, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "TRACK"
    plant.kw = {"buttons": {"R1", "B"}}
    _advance(ctrl, t, 0.1, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "UNCLUTCH"


class _SpikePolicy(EchoPolicy):
    def __init__(self, joint, offset):
        super().__init__()
        self.joint, self.offset = joint, offset

    def step(self, state, reference):
        out = super().step(state, reference)
        out[self.joint] += self.offset
        return out


def test_slew_limit_first_policy_step_after_stance_is_exact():
    arm = J("left_shoulder_roll_joint")
    ctrl = _ctrl(stage="hang", policy=_SpikePolicy(arm, 1.5))                 # 1.5 rad single-tick glitch at 50 Hz
    plant = Plant()
    t = 0.0
    while ctrl.phase != "STANCE":                 # command ticks only: the RAMP end sets target = stance at time t
        t += DT
        plant.apply(ctrl.command_tick(plant.state(t), t))
        assert t < 20.0
    ctrl.policy_tick(plant.state(t + 0.02), None, t + 0.02)
    c = ctrl.command_tick(plant.state(t + 0.022), t + 0.022)
    assert ctrl.slew_clipped_steps == 1
    assert c.q[arm] - STANCE[arm] == pytest.approx(CFG["safety"]["max_target_rate_rad_s"] * 0.02, abs=1e-9)
    assert ctrl.damping_reason is None


def test_policy_target_moves_at_the_slew_rate_and_is_clipped_to_the_joint_limits():
    wrist = J("left_wrist_pitch_joint")
    ctrl = _ctrl(stage="hang", policy=_SpikePolicy(wrist, 10.0))
    plant = Plant()
    cmds = []
    t = _to_stance(ctrl, plant)
    _advance(ctrl, t, 0.6, plant, cmds=cmds)
    q = np.array([c.q[wrist] for _, c in cmds])
    assert np.max(np.diff(q)) <= CFG["safety"]["max_target_rate_rad_s"] * 0.02 + 1e-9
    assert q.max() == pytest.approx(SPEC.upper[wrist]) and q[-1] == pytest.approx(SPEC.upper[wrist])
    assert ctrl.damping_reason is None and ctrl.slew_clipped_steps >= 5


# ---- threads and reporting -------------------------------------------------------------------------------------------
def test_command_and_policy_ticks_from_two_threads():
    """Real threads on the host clock (timing is not asserted: CPU is shared); invariants only."""
    cfg = copy.deepcopy(CFG)
    cfg["startup"].update(ramp_to_stance_s=0.2, gain_ramp_s=0.1, arm_adducted_threshold_rad=0.1)
    cfg["pose_alignment"]["hold_s"] = 0.1
    cfg["engage"]["clutch_s"] = 0.2
    ctrl = G1Controller(EchoPolicy(), stage="ground", cfg=cfg, collision_checker=NoCollision(), t_start_s=host_now_s())
    plant = Plant()
    lock = threading.Lock()
    latest = {"state": None}
    errors: list[BaseException] = []
    cmds: list[MotorCommand] = []
    stop = threading.Event()

    def command_loop():
        try:
            while not stop.is_set():
                t = host_now_s()
                st = plant.state(t)
                with lock:
                    latest["state"] = st
                cmd = ctrl.command_tick(st, t)
                if cmd is not None:
                    cmd.validate()
                    plant.apply(cmd)
                    cmds.append(cmd)
                time.sleep(0.002)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    def policy_loop():
        try:
            while not stop.is_set():
                t = host_now_s()
                with lock:
                    st = latest["state"]
                ctrl.policy_tick(st, _ref(t, age_s=0.0), t)
                time.sleep(0.02)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=command_loop), threading.Thread(target=policy_loop)]
    for th in threads:
        th.start()
    time.sleep(0.6)
    ctrl.request_engage()
    time.sleep(0.4)
    ctrl.request_disengage()
    time.sleep(0.3)
    stop.set()
    for th in threads:
        th.join(timeout=5.0)
    assert not errors and cmds
    assert all(c.phase in PHASES for c in cmds) and ctrl.phase in PHASES
    trans = [e for e in ctrl.events if "to" in e]
    assert trans and trans[0]["from"] == "WAIT_STATE"
    assert all(a["to"] == b["from"] for a, b in zip(trans, trans[1:]))
    s = ctrl.stats()
    assert s["n_command_ticks"] > 0 and s["n_policy_ticks"] > 0


def test_stats_and_events_are_json_serialisable():
    plant = Plant()
    ctrl = _ctrl()
    t = _engaged(ctrl, plant, _to_stance(ctrl, plant))
    _advance(ctrl, t, 0.5, plant, lambda tt: None)
    json.dumps(ctrl.events)
    s = ctrl.stats()
    json.dumps(s)
    assert s["phase"] == "CLUTCH" and s["policy"] == "echo" and s["reference_conditioning"]["mode"] == "rate_match"
    assert s["ref_invalid_ticks"]["no_reference"] > 0 and s["alignment"]["hold_s"] == 1.0


def test_policy_reference_velocities_come_from_the_conditioned_pose():
    """reference_conditioning.velocity.source 'reference' (default): bus velocities pass through directly without
    Process 2 finite differentiation; 'conditioned' (opt-in): derived from the low-passed pose."""
    assert CFG["reference_conditioning"]["velocity"]["source"] == "reference"

    def run(source, ref_fn, seconds=3.0):
        cfg = copy.deepcopy(CFG)
        cfg["reference_conditioning"]["velocity"]["source"] = source
        pol = EchoPolicy()
        plant = Plant()
        ctrl = _ctrl(policy=pol, cfg=cfg)
        t = _to_stance(ctrl, plant)
        t = _engaged(ctrl, plant, t, ref_fn=ref_fn)
        _advance(ctrl, t, seconds, plant, ref_fn)
        assert ctrl.phase == "TRACK"
        return np.array([r.root_lin_vel_m_s for r in pol.calls[-10:]])

    bogus = lambda tt: _ref(tt, lin_vel=(5.0, 0.0, 0.0))                                   # noqa: E731
    assert np.max(np.abs(run("conditioned", bogus))) < 1e-9
    assert np.allclose(run("reference", bogus)[-3:, 0], 5.0)       # (earlier calls: end of the clutch blend)
    walking = lambda tt: _ref(tt, xy=(0.3 * tt, 0.0), lin_vel=(0.0, 0.0, 0.0))             # noqa: E731
    v = run("conditioned", walking)
    assert np.allclose(v[:, 0], 0.3, atol=0.02) and np.max(np.abs(v[:, 1:])) < 1e-6
    with pytest.raises(ValueError):
        cfg = copy.deepcopy(CFG)
        cfg["reference_conditioning"]["velocity"]["source"] = "bogus"
        _ctrl(cfg=cfg)


def test_overtorque_and_tracking_error_events_log_offending_joints():
    plant = Plant()
    ctrl = _ctrl(stage="ground")
    t = _to_stance(ctrl, plant)
    tau = np.zeros(29)
    w_idx = J("right_wrist_pitch_joint")
    tau[w_idx] = -6.5                                            # limit = 5.0 * 1.15 = 5.75 N m
    ctrl.command_tick(_state(t + DT, tau_est=tau), t + DT)
    assert ctrl.phase == "DAMPING" and ctrl.damping_reason == "motor_overtorque"
    ev = ctrl.events[-1]
    json.dumps(ev)
    fd = ev["fault_detail"]
    assert fd["worst_joint"] == "right_wrist_pitch_joint"
    assert fd["worst_abs_tau_nm"] == pytest.approx(6.5)
    assert fd["limit_nm"] == pytest.approx(5.75)
    assert "right_wrist_pitch_joint" in fd["violations_nm"]

    plant2 = Plant()
    ctrl2 = _ctrl(stage="ground")
    t2 = _to_stance(ctrl2, plant2)
    q_err = STANCE.copy()
    q_err[J("left_hip_pitch_joint")] += 1.5                     # within [-2.53, 2.88], > 1.2 rad max_tracking_error_rad
    ctrl2.command_tick(_state(t2 + DT, q=q_err), t2 + DT)
    assert ctrl2.phase == "DAMPING" and ctrl2.damping_reason == "tracking_error_exceeded"
    ev2 = ctrl2.events[-1]
    json.dumps(ev2)
    assert ev2["worst_joint"] == "left_hip_pitch_joint"
    assert ev2["worst_err_rad"] == pytest.approx(1.5, abs=1e-4)
