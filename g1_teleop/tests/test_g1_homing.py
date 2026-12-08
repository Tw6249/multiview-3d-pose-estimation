"""Tests for Unitree G1 EDU automated multi-stage gantry homing (`wbc_deploy/homing.py` + `tools/g1_home.py`).

Covers:
  - Multi-stage C1 cosine plan endpoints, speed bounds, and MuJoCo G1SelfCollisionChecker verification across
    all 8 real recorded G1 refused hanging poses (2026-11-16/17/18) + adversarial synthetic poses.
  - Fail-closed refusal on non-finite poses and deep initial collisions (> 25 mm).
  - G1HomingController 500 Hz state machine: WAIT_STATE -> HOMING -> HOLD_STANCE -> rehome -> SOFT_STOP -> DAMPING,
    passive ankle_roll droop allowance during homing vs strict limit in HOLD_STANCE, waist kp floor, and safety faults.
  - `g1_home.run_stance_homing` and `g1_home.run_ai_recovery` with mocked transport & LocoClient.
"""
from __future__ import annotations

import queue
import time
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.config import load_config
from g1_teleop.contracts.messages import RobotState
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.tools import g1_home
from g1_teleop.wbc_deploy.homing import (
    G1HomingController,
    build_homing_plan,
    load_homing_config,
    resolve_homing_gains,
)

from .conftest import require_asset

SPEC = load_robot_spec()
CFG = load_homing_config()
WBC_CFG = load_config("wbc_controller")
REAL_CFG = load_config("real_robot")
STANCE = SPEC.default_stance.copy()
J = SPEC.index

# Real measured G1 refused hanging poses captured on hardware (2026-11-16 / 17 / 18):
REAL_REFUSED_POSES: dict[str, np.ndarray] = {
    "20261118_054511_crossed_ankles_waist_yaw": np.array([
        0.4374, 0.0629, 1.6393, 0.2859, -0.8581, -0.0137,
        0.2637, -0.5152, -1.3868, 0.6896, -0.8881, -0.0555,
        -1.7097, -0.0609, -0.1372,
        0.0655, -0.0293, -0.7437, 1.3084, -0.0056, 0.6985, 0.7623,
        0.1105, -0.1191, -0.0973, 0.8048, -0.4945, 1.2191, 1.5434,
    ]),
    "20261118_035727_ankle_droop": np.array([
        0.0034, 0.0006, 0.0451, 0.0826, 0.3947, 0.045,
        -0.0154, -0.0104, 0.0971, 0.0292, 0.1451, -0.3752,
        -0.1196, 0.0383, -0.0405,
        0.1404, -0.0121, 1.0623, 1.3609, -0.2455, 0.0925, 0.0257,
        0.0113, -0.0929, 0.3341, 1.5022, 0.2521, 0.0498, -0.1636,
    ]),
    "20261118_045226_overhead_folded_arms": np.array([
        0.0044, 0.0007, 0.0715, -0.0033, -0.55, 0.0368,
        0.0877, -0.0832, -0.646, 0.0137, -0.3845, 0.1135,
        -0.5848, 0.0017, -0.0311,
        -3.0617, 2.2485, 1.6326, 0.0685, 0.3517, 0.0926, -0.2841,
        -3.084, -2.2586, -1.6465, 0.0384, -0.1224, 0.0277, 0.3661,
    ]),
    "20261118_002659_wrist_hip_twist": np.array([
        -0.066, -0.0326, 0.2072, -0.0109, 0.0786, 0.127,
        -0.0357, -0.0445, 0.1205, -0.0904, 0.0453, -0.0071,
        0.2932, 0.054, -0.0192,
        0.0844, -0.05, -1.4222, 1.4808, -1.1289, 0.231, 0.1738,
        0.0322, -0.1658, 1.4162, 1.5016, 1.822, 0.0024, -0.2217,
    ]),
    "20261117_035523_bent_knee": np.array([
        -0.203, 0.8517, 1.2491, 2.7115, -0.7712, 0.1984,
        -0.1536, 0.3354, 1.1088, 0.6929, -0.7476, 0.1138,
        0.3206, 0.0292, -0.2437,
        0.1783, 0.0485, 0.1202, 1.361, 0.0493, -0.2794, -0.009,
        0.096, -0.0444, -0.0577, 1.3047, -0.1229, -0.0177, -0.026,
    ]),
    "20261117_043607_hyperext_elbow_scissored": np.array([
        -0.3964, -0.2332, -0.0117, 0.9925, -0.3336, -0.032,
        -0.0225, 0.3069, 0.0715, 0.8529, -0.3191, -0.217,
        -0.1457, -0.2693, -0.0184,
        0.5074, -0.03, -0.0382, -0.5322, 0.0243, 0.1463, -0.0264,
        0.1288, 0.0157, 0.603, 0.3225, -0.2289, -0.1168, 0.1304,
    ]),
    "20261117_043800_twisted_shoulders": np.array([
        -0.2392, -0.0484, 0.2876, 0.4097, -0.2243, -0.237,
        -0.0306, 0.2344, 1.358, 0.5502, 0.4523, -0.0601,
        0.7848, -0.1918, -0.0457,
        -0.0723, 0.1844, -1.9233, 1.3077, -0.0094, -0.3755, -0.2901,
        -0.1821, -0.0077, 2.2997, 1.1089, -0.5529, -0.9751, 1.4446,
    ]),
    "20261116_052358_twisted_hip_yaw": np.array([
        -0.1346, 0.2809, 0.4746, 0.5268, -0.2749, 0.2567,
        0.1763, -0.5321, -1.5095, 0.6916, -0.8732, -0.089,
        0.2109, -0.0162, -0.0841,
        0.0309, 0.1169, -0.0351, 1.3563, 0.1913, 0.1037, -0.1924,
        0.0685, -0.0046, 0.3263, 1.0907, -0.0713, 0.1573, 0.1918,
    ]),
}


def _checker():
    pytest.importorskip("mujoco")
    require_asset(CFG["planner"]["self_collision_mjcf_asset"])
    from g1_teleop.wbc_deploy.self_collision import G1SelfCollisionChecker
    return G1SelfCollisionChecker.shared(CFG["planner"]["self_collision_mjcf_asset"])


def _state(
    q: np.ndarray,
    *,
    t_rx_s: float,
    dq: np.ndarray | None = None,
    tilt_x_deg: float = 0.0,
    buttons: frozenset[str] = frozenset(),
    motor_error: np.ndarray | None = None,
    mode_machine: int = 5,
) -> RobotState:
    quat = Rotation.from_euler("x", tilt_x_deg, degrees=True).as_quat()[[3, 0, 1, 2]]
    return RobotState(
        t_rx_s=t_rx_s,
        q=np.asarray(q, dtype=np.float64).copy(),
        dq=np.zeros(29) if dq is None else np.asarray(dq, dtype=np.float64).copy(),
        quat_wxyz=quat,
        gyro_body=np.zeros(3),
        mode_machine=mode_machine,
        tick=int(t_rx_s * 1000),
        buttons=buttons,
        tau_est=np.zeros(29),
        motor_temp_c=np.full(29, 35.0),
        motor_error=np.zeros(29) if motor_error is None else motor_error,
    )


def test_homing_gains_keep_waist_above_gravity_stiffness_and_soft_wrists():
    kp, kd = resolve_homing_gains(CFG, SPEC)
    assert kp.shape == (29,) and kd.shape == (29,)
    for jname in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"):
        assert kp[J(jname)] >= 80.0 and kd[J(jname)] >= 4.0
    assert kp[J("left_wrist_pitch_joint")] <= 15.0
    assert kp[J("right_wrist_yaw_joint")] <= 15.0


@pytest.mark.parametrize("pose_name", sorted(REAL_REFUSED_POSES))
def test_homing_plan_clears_all_real_refused_g1_poses_in_mujoco(pose_name):
    checker = _checker()
    q0 = REAL_REFUSED_POSES[pose_name]
    plan, detail = build_homing_plan(q0, STANCE, SPEC.lower, SPEC.upper, CFG, collision_checker=checker)
    assert plan is not None, f"{pose_name} failed: {detail}"
    assert detail["fault"] is None
    col = detail["ramp_collision"]
    assert col["violations"] == [] and col["worst_new_penetration_m"] <= 0.003 and col["worst_worsening_m"] <= 0.001
    assert plan.peak_speed_rad_s() <= CFG["planner"]["max_homing_joint_speed_rad_s"] + 1e-6
    q_s, done_s = plan.evaluate(0.0)
    q_e, done_e = plan.evaluate(plan.total_s)
    assert not done_s and done_e
    assert np.allclose(q_e, STANCE)
    # Ankle droop pose starts cleanly at measured -0.3752 without a torque step at t=0
    if pose_name == "20261118_035727_ankle_droop":
        assert q_s[J("right_ankle_roll_joint")] == pytest.approx(-0.3752)


def test_homing_plan_fails_closed_on_nonfinite_or_deep_initial_collision():
    checker = _checker()
    bad = STANCE.copy()
    bad[J("left_elbow_joint")] = np.nan
    plan, det = build_homing_plan(bad, STANCE, SPEC.lower, SPEC.upper, CFG, collision_checker=checker)
    assert plan is None and det["fault"] == "nonfinite_pose"

    # Deliberately drive both arms deep into torso (> 25 mm initial penetration)
    deep = STANCE.copy()
    deep[J("left_shoulder_roll_joint")] = -1.2
    deep[J("left_elbow_joint")] = 1.8
    deep[J("left_shoulder_yaw_joint")] = -1.5
    plan_d, det_d = build_homing_plan(deep, STANCE, SPEC.lower, SPEC.upper, CFG, collision_checker=checker)
    assert plan_d is None and det_d["fault"] == "homing_self_collision_risk"


def test_homing_controller_full_lifecycle_ankle_droop_rehome_and_faults():
    checker = _checker()
    ctrl = G1HomingController(cfg=CFG, spec=SPEC, t_start_s=0.0, mode_machine_expected=5, collision_checker=checker)
    q_cur = REAL_REFUSED_POSES["20261118_035727_ankle_droop"].copy()
    assert q_cur[J("right_ankle_roll_joint")] < SPEC.lower[J("right_ankle_roll_joint")] - 0.10

    # Before fresh state: sends nothing
    assert ctrl.command_tick(None, 0.01) is None and ctrl.phase == "WAIT_STATE"

    # First fresh state with drooped ankle_roll transitions cleanly into HOMING (not joint_outside_limits!)
    cmd0 = ctrl.command_tick(_state(q_cur, t_rx_s=0.02), 0.02)
    assert cmd0 is not None and ctrl.phase == "HOMING"
    assert float(np.max(cmd0.kp)) == pytest.approx(0.0, abs=1e-6)  # cosine gain soft-start at t=0
    assert ctrl.plan is not None

    # Step through HOMING with ideal plant following cmd.q -> reaches HOLD_STANCE
    t = 0.02
    total_s = ctrl.plan.total_s
    while t < 0.02 + total_s + 0.05:
        t += 0.02
        cmd = ctrl.command_tick(_state(q_cur, t_rx_s=t), t)
        assert cmd is not None
        q_cur = cmd.q.copy()
    assert ctrl.phase == "HOLD_STANCE"
    assert np.allclose(q_cur, STANCE, atol=1e-4)

    # Rehome request in HOLD_STANCE re-enters HOMING and returns to HOLD_STANCE
    ctrl.request_rehome()
    t += 0.02
    cmd_r = ctrl.command_tick(_state(q_cur, t_rx_s=t), t)
    assert cmd_r is not None and ctrl.phase == "HOMING"
    for _ in range(100):
        t += 0.02
        cmd_r = ctrl.command_tick(_state(q_cur, t_rx_s=t), t)
        q_cur = cmd_r.q.copy()
        if ctrl.phase == "HOLD_STANCE":
            break
    assert ctrl.phase == "HOLD_STANCE"

    # In HOLD_STANCE, strict joint limit margin applies (ankle_roll = -0.3752 now triggers joint_outside_limits!)
    ctrl_strict = G1HomingController(cfg=CFG, spec=SPEC, t_start_s=0.0, mode_machine_expected=5, collision_checker=checker)
    q_s = STANCE.copy()
    t2 = 0.02
    for _ in range(100):
        cmd = ctrl_strict.command_tick(_state(q_s, t_rx_s=t2), t2)
        q_s = cmd.q.copy()
        t2 += 0.02
        if ctrl_strict.phase == "HOLD_STANCE":
            break
    assert ctrl_strict.phase == "HOLD_STANCE"
    q_droop = q_s.copy()
    q_droop[J("right_ankle_roll_joint")] = -0.3752
    ctrl_strict.command_tick(_state(q_droop, t_rx_s=t2), t2)
    assert ctrl_strict.phase == "DAMPING" and ctrl_strict.damping_reason == "joint_outside_limits"

    # Graceful safe stop decays gains to 0 and finishes after final_damping_s
    ctrl.request_safe_stop(t)
    assert ctrl.phase == "SOFT_STOP"
    for _ in range(150):
        t += 0.02
        cmd = ctrl.command_tick(_state(q_cur, t_rx_s=t), t)
        if ctrl.is_safe_stop_done(t):
            break
    assert ctrl.phase == "DAMPING" and ctrl.damping_reason == "safe_stop"
    assert float(np.max(cmd.kp)) == 0.0 and float(np.mean(cmd.kd)) == pytest.approx(CFG["shutdown"]["damping_kd"])

    # Hardware fault (tilt > 25 deg or L2+B) immediately latches DAMPING
    ctrl_f = G1HomingController(cfg=CFG, spec=SPEC, t_start_s=0.0, mode_machine_expected=5, collision_checker=checker)
    ctrl_f.command_tick(_state(STANCE, t_rx_s=0.02, tilt_x_deg=30.0), 0.02)
    assert ctrl_f.phase == "DAMPING" and ctrl_f.damping_reason == "tilt_exceeded"

    ctrl_b = G1HomingController(cfg=CFG, spec=SPEC, t_start_s=0.0, mode_machine_expected=5, collision_checker=checker)
    ctrl_b.command_tick(_state(STANCE, t_rx_s=0.02, buttons=frozenset({"L2", "B"})), 0.02)
    assert ctrl_b.phase == "DAMPING" and ctrl_b.damping_reason == "remote_damping_combo"


class _FakeHomeTransport:
    def __init__(self, q0: np.ndarray, *, motion_mode: str = "ai") -> None:
        self.read_only = False
        self.q = np.asarray(q0, dtype=np.float64).copy()
        self.motion_mode = motion_mode
        self.released = 0
        self.selected: list[str] = []
        self.cmds = 0

    def latest_state(self) -> RobotState:
        return _state(self.q, t_rx_s=time.perf_counter())

    def write_command(self, cmd, *, mode_pr: int, mode_machine: int) -> bool:
        self.cmds += 1
        if cmd.phase in ("HOMING", "HOLD_STANCE"):
            self.q = cmd.q.copy()
        return True

    def check_motion_mode(self) -> tuple[int, str]:
        return 0, self.motion_mode

    def release_motion_mode(self) -> int:
        self.released += 1
        self.motion_mode = ""
        return 0

    def select_motion_mode(self, name: str) -> int:
        self.selected.append(name)
        self.motion_mode = name
        return 0

    def stats(self) -> dict[str, Any]:
        return {"target": "sim", "commands_sent": self.cmds, "lowstate_received": 100, "lowstate_crc_bad": 0}


class _FakeLocoClient:
    def __init__(self, fsm_id: int = 1) -> None:
        self.fsm_id = fsm_id
        self.calls: list[str] = []

    def GetFsmId(self):
        return 0, self.fsm_id

    def Damp(self):
        self.calls.append("Damp")
        self.fsm_id = 1
        return 0

    def Squat2StandUp(self):
        self.calls.append("Squat2StandUp")
        self.fsm_id = 706
        return 0

    def Start(self):
        self.calls.append("Start")
        self.fsm_id = 500
        return 0

    def StopMove(self):
        self.calls.append("StopMove")
        return 0


def test_g1_home_cli_runners_stance_and_ai_recovery(monkeypatch):
    # Fast config so the 500 Hz runner test completes in < 0.5 s
    fast_cfg = {
        **CFG,
        "rates": {"command_hz": 200, "status_print_hz": 0.0},
        "planner": {**CFG["planner"], "check_self_collision": False, "stage_min_s": 0.05, "base_stage_s": 0.05,
                    "gain_ramp_s": 0.05, "max_homing_joint_speed_rad_s": 20.0},
        "shutdown": {"gain_decay_s": 0.05, "final_damping_s": 0.05, "damping_kd": 3.0},
    }
    tr = _FakeHomeTransport(REAL_REFUSED_POSES["20261118_035727_ankle_droop"], motion_mode="ai")
    op_q: queue.Queue[str] = queue.Queue()
    op_q.put("yes")
    stats = g1_home.run_stance_homing(
        tr, homing_cfg=fast_cfg, ctrl_cfg=WBC_CFG, real_cfg=REAL_CFG,
        release_mode=True, auto_confirm=False, duration_s=1.25, op_queue=op_q,
    )
    assert stats["errors"] == []
    assert tr.released == 1 and tr.motion_mode == ""
    assert stats["final_phase"] == "DAMPING" and stats["damping_reason"] == "safe_stop"
    assert np.allclose(tr.q, STANCE, atol=1e-3)

    # AI recovery mode restores 'ai' and runs Damp -> Squat2StandUp -> Start -> StopMove
    monkeypatch.setattr(g1_home.time, "sleep", lambda _s: None)
    tr_ai = _FakeHomeTransport(STANCE, motion_mode="")
    loco = _FakeLocoClient(fsm_id=1)
    q_ai: queue.Queue[str] = queue.Queue()
    q_ai.put("yes")
    q_ai.put("yes")
    res_ai = g1_home.run_ai_recovery(
        tr_ai, homing_cfg=CFG, stand_up=True, stand_action="auto", auto_confirm=False, loco_client=loco, op_queue=q_ai,
    )
    assert res_ai["ok"] is True and res_ai["motion_mode"] == "ai" and res_ai["fsm_after"] == 500
    assert tr_ai.selected == ["ai"]
    assert loco.calls == ["Damp", "Squat2StandUp", "Start", "StopMove"]
