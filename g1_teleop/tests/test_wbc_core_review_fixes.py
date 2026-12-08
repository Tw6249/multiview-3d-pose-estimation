"""wbc_core: regressions for the review findings fixed on 2026-11-12 (NEW, no g1_imitation source).
WAIT_STATE fault precedence with a mode_machine mismatch, malformed state fields, reference metadata that breaks the
RobotReference contract, stance / height validation, unknown (NaN) telemetry, a future-stamped LowState, nothing sent
before the robot is heard, finite damping command, NaN-safe startup gate, conditioner defaults, a reference published
in the future never reaching the policy.
Simulated clock, synthetic RobotState / RobotReference and stub collision checker only: no physics, no hardware."""
from __future__ import annotations

import copy
import dataclasses
import json
import math

import numpy as np
import pytest

from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.wbc_deploy.lowcmd import hg_lowcmd_fields, hg_lowcmd_words
from g1_teleop.wbc_deploy.reference_guard import ReferenceConditioner
from g1_teleop.wbc_deploy.safety import STATE_FAULTS, SafetyLimits, diagnose_startup_readiness, state_fault

from .test_wbc_core_controller import (CFG, DT, STANCE, EchoPolicy, NoCollision, Plant, _advance, _ctrl, _engaged,
                                       _ref, _state, _to_stance, _with)

SPEC = load_robot_spec()


@pytest.mark.parametrize("stage", ["ground", "hang"])
@pytest.mark.parametrize("q,expected", [(STANCE[:28], "state_malformed"),
                                        (np.r_[np.nan, STANCE[1:]], "state_nonfinite")])
def test_state_fault_wins_over_mode_machine_mismatch_in_wait_state(stage, q, expected):
    checker = NoCollision()
    ctrl = _ctrl(stage=stage, checker=checker, mode_machine_expected=5)
    c = ctrl.command_tick(_state(0.002, q=q, mode_machine=6), 0.002)        # (28,) used to raise ValueError here
    assert ctrl.phase == "DAMPING" and ctrl.damping_reason == expected and c.phase == "DAMPING"
    c.validate()
    assert checker.calls == 0 and ctrl.startup_detail is None                 # no startup diagnosis on a bad pose
    ev = next(e for e in ctrl.events if e.get("to") == "DAMPING")
    assert ev["mode_machine_expected"] == 5 and ev["mode_machine_reported"] == 6
    json.dumps(ctrl.events, allow_nan=False)


@pytest.mark.parametrize("field,value", [("q", np.array(["a"] * 29)), ("mode_machine", 5.5), ("mode_machine", None),
                                         ("buttons", None), ("motor_temp_c", np.zeros(28))])
def test_malformed_state_fields_latch_damping_and_never_raise(field, value):
    ctrl = _ctrl(stage="ground")
    c = ctrl.command_tick(dataclasses.replace(_state(0.002), **{field: value}), 0.002)
    assert ctrl.damping_reason == "state_malformed" and c.phase == "DAMPING"
    c.validate()


@pytest.mark.parametrize("field,value,why", [("t_capture_s", math.nan, "malformed"), ("seq", math.nan, "malformed"),
                                             ("seq", 1.5, "malformed"), ("source", "gmr_v2", "source_unknown"),
                                             ("status", 3, "malformed")])
def test_reference_metadata_breaking_the_contract_goes_through_the_fallback(field, value, why):
    pol = EchoPolicy()                                                        # validate()s every reference it gets
    plant = Plant()
    ctrl = _ctrl(policy=pol)
    t = _engaged(ctrl, plant, _to_stance(ctrl, plant))
    t = _advance(ctrl, t, 2.2, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "TRACK"

    def bad(tt):
        r = _ref(tt)
        setattr(r, field, value)
        return r
    t += 0.02
    d = ctrl.policy_tick(plant.state(t), bad(t), t)                          # seq = NaN used to raise here
    assert d["ref_valid"] is False and d["ref_invalid"] == why and d["fallback"] == "hold"
    _advance(ctrl, t, 3.0, plant, bad)
    assert ctrl.phase == "TRACK" and ctrl.damping_reason is None              # loss fallback, not damping
    assert pol.calls[-1].status == "stance" and pol.calls[-1].source == "synthetic"


@pytest.mark.parametrize("kw", [{"stance_q": np.r_[np.nan, STANCE[1:]]}, {"stance_q": np.r_[STANCE[:28], np.inf]},
                                {"stance_height_m": math.nan}, {"stance_height_m": -0.1}, {"stance_height_m": 0.0}])
def test_non_finite_stance_or_height_is_rejected_at_construction(kw):
    with pytest.raises(ValueError):
        _ctrl(**kw)


def test_unknown_telemetry_is_a_fault_not_a_pass():
    lim = SafetyLimits.from_config(CFG, SPEC, "ground")
    assert "telemetry_nonfinite" in STATE_FAULTS
    for kw in ({"motor_temp_c": np.full(29, np.nan)}, {"tau_est": np.r_[np.nan, np.zeros(28)]},
               {"tau_est": np.full(29, np.inf)}):
        assert state_fault(_state(0.0, **kw), lim) == "telemetry_nonfinite", kw
    assert state_fault(_state(0.0, motor_error=np.full(29, np.nan)), lim) == "motor_driver_fault"
    assert state_fault(_state(0.0, motor_temp_c=np.full(29, 74.9), tau_est=np.zeros(29)), lim) is None
    cfg = copy.deepcopy(CFG)
    cfg["safety"]["max_motor_temp_c"] = None                                  # monitor disabled: not checked
    off = SafetyLimits.from_config(cfg, SPEC, "ground")
    assert state_fault(_state(0.0, motor_temp_c=np.full(29, np.nan)), off) is None
    plant = Plant()
    ctrl = _ctrl()
    t = _to_stance(ctrl, plant)
    ctrl.command_tick(_state(t + DT, tau_est=np.full(29, np.nan)), t + DT)
    assert ctrl.phase == "DAMPING" and ctrl.damping_reason == "telemetry_nonfinite"


def test_future_stamped_lowstate_is_not_fresh():
    ctrl = _ctrl()
    frozen = _state(0.0, t_rx=1.7e9)                                          # stamped by another clock
    for k in range(50):
        assert ctrl.command_tick(frozen, (k + 1) * DT) is None
    assert ctrl.phase == "WAIT_STATE"
    assert [e["lowstate_clock_invalid"] for e in ctrl.events if "lowstate_clock_invalid" in e] == ["future"]
    plant = Plant()
    t = _to_stance(ctrl, plant, t0=0.2)
    ahead = 1e-3 * CFG["watchdog"]["lowstate_max_future_ms"]
    assert ctrl.command_tick(_state(t + DT, t_rx=t + DT + 0.5 * ahead), t + DT).phase == "STANCE"   # small skew ok
    c = ctrl.command_tick(_state(t + 2 * DT, t_rx=1.7e9), t + 2 * DT)
    assert ctrl.damping_reason == "lowstate_clock_invalid" and c.phase == "DAMPING"
    c.validate()
    assert ctrl.stats()["lowstate_clock_invalid_ticks"] == 51


def test_nothing_is_sent_before_the_robot_is_heard():
    ctrl = _ctrl()
    d = ctrl.policy_tick(_state(0.02, quat=np.zeros(4)), None, 0.02)         # bad IMU before the robot is heard
    assert d["error"] == "state_quaternion_invalid" and ctrl.phase == "WAIT_STATE"
    assert ctrl.command_tick(None, 0.022) is None
    ctrl.request_damping("operator", 0.03)
    assert ctrl.phase == "DAMPING" and ctrl.is_safe_stop_done(0.03)
    assert ctrl.command_tick(None, 0.032) is None                             # never heard: still nothing sent
    c = ctrl.command_tick(_state(0.034), 0.034)
    assert c.phase == "DAMPING" and np.all(c.kp == 0.0) and ctrl.stats()["lowstate_heard"] is True
    plant = Plant()
    after = _ctrl()
    t = _to_stance(after, plant)
    after.policy_tick(_state(t + 0.02, quat=np.zeros(4)), None, t + 0.02)    # after WAIT_STATE it still latches
    assert after.damping_reason == "state_quaternion_invalid"


def test_damping_command_q_is_finite_and_packs_as_float32():
    q = STANCE.copy()
    q[3], q[4] = np.inf, np.nan
    c = _ctrl().command_tick_damping(_state(0.0, q=q))
    c.validate()
    assert c.q[3] == 0.0 and c.q[4] == 0.0 and c.q[0] == STANCE[0] and np.all(c.kp == 0.0)
    hg_lowcmd_words(**hg_lowcmd_fields(c, mode_pr=0, mode_machine=5))       # np.nan_to_num(inf) did not pack


def test_startup_gate_fails_on_non_finite_input_without_collision_check():
    checker = NoCollision()
    q = STANCE.copy()
    q[2] = np.nan
    args = (STANCE, SPEC.lower, SPEC.upper, CFG["startup"])
    fault, _, detail = diagnose_startup_readiness(q, np.zeros(29), *args, joint_names=SPEC.joint_names,
                                                  collision_checker=checker)
    assert fault == "startup_pose_unsafe" and checker.calls == 0
    assert detail["joints_exceeding_deviation_gate"][0]["joint"] == SPEC.joint_names[2]
    json.dumps(detail, allow_nan=False)
    fault, _, detail = diagnose_startup_readiness(STANCE, np.r_[np.nan, np.zeros(28)], *args,
                                                  joint_names=SPEC.joint_names, collision_checker=checker)
    assert fault == "startup_motion_unsafe" and checker.calls == 0 and detail["max_initial_speed_rad_s"] is None


def test_conditioner_defaults_are_the_g1_imitation_defaults():
    ema = ReferenceConditioner.from_config({"q_ema_tau_s": 0.2}, "policy")
    assert ema.mode == "ema" and ema.reset_gap_s == 0.15 and ema.q_ema_tau_s == 0.2
    assert ReferenceConditioner.from_config({"q_ema_tau_s": 0.2}, "pd_reference").mode == "off"
    fl = ReferenceConditioner.from_config({"mode": "fixed_lag", "delay_s": 0.15}, "policy")
    assert fl.mode == "fixed_lag" and fl.reset_gap_s == 0.25


def test_reference_published_in_the_future_never_reaches_the_policy():
    """Controller-level causality: a bus reference stamped more than reference_max_future_ms after the policy tick
    (another clock) is invalid, so its joints never reach the policy (loss-fallback hold of the last conditioned
    reference); within the tolerance it is tracked."""
    pol = EchoPolicy()
    plant = Plant()
    ctrl = _ctrl(policy=pol)
    t = _engaged(ctrl, plant, _to_stance(ctrl, plant))
    t = _advance(ctrl, t, 2.2, plant, lambda tt: _ref(tt))
    assert ctrl.phase == "TRACK"
    elbow = SPEC.index("left_elbow_joint")
    moved = _with(left_elbow_joint=0.3)
    future_s = 1e-3 * CFG["watchdog"]["reference_max_future_ms"] + 0.015
    n0 = len(pol.calls)
    t = _advance(ctrl, t, 0.3, plant, lambda tt: _ref(tt, joints=moved, age_s=-future_s))
    during = pol.calls[n0:]
    # loss fallback, never tracking ("hold", then the natural mode's "returning_to_stance" after ~0.27 s)
    assert len(during) >= 10 and all(r.status in ("hold", "returning_to_stance") for r in during)
    assert all(abs(r.joint_pos_rad[elbow] - STANCE[elbow]) < 1e-9 for r in during)
    n1 = len(pol.calls)
    _advance(ctrl, t, 1.0, plant, lambda tt: _ref(tt, joints=moved, age_s=-0.003))     # within the tolerance
    after = pol.calls[n1:]
    assert after[0].status == "recovering" and after[-1].status == "tracking"
    assert abs(after[-1].joint_pos_rad[elbow] - moved[elbow]) < 1e-6 and ctrl.damping_reason is None


def test_non_finite_tick_time_is_a_caller_error_and_changes_nothing():
    """A non-finite host time is a caller bug: ValueError before any state changes (contents of a RobotState never
    make a tick raise; they latch DAMPING or are reported)."""
    ctrl = _ctrl()
    with pytest.raises(ValueError):
        ctrl.command_tick(_state(0.002), math.nan)
    with pytest.raises(ValueError):
        ctrl.policy_tick(_state(0.002), None, math.inf)
    s = ctrl.stats()
    assert ctrl.phase == "WAIT_STATE" and not ctrl.events and s["n_command_ticks"] == 0 and s["n_policy_ticks"] == 0
    ctrl.policy_tick(_state(0.004), None, 0.004)                              # the failed call set no clock
    assert ctrl.command_tick(_state(0.004), 0.004).phase == "RAMP"
