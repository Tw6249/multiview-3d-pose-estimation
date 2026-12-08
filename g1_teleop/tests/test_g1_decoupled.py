"""Tests for Unitree G1 EDU upper/lower decoupled mode (`wbc_deploy/decoupled.py` + `tools/run_g1_decoupled.py`).

Covers:
  - Body-frame velocity projection, scale/deadband/clamp, closed-loop IMU heading convergence, yaw_rate fallback,
    and fail-closed zeroing on dropout / stale / non-finite / backward timestamps.
  - G1DecoupledController state machine: WAIT_STATE -> STANDBY -> ENGAGING -> TRACK -> DISENGAGING -> STANDBY ->
    SAFE_STOP / DAMPING, zero velocity outside TRACK, smooth weight ramp & 3-frame zero burst, locked upright waist
    roll/pitch, optional waist_yaw tracking, arm joint margins & slew limit, and hardware fault latching.
  - `run_g1_decoupled.run_decoupled_loop` with mocked transport & LocoClient (ai-active guard + RPC commands).
  - Real CycloneDDS `unitree_hg.msg.dds_.LowCmd_` loopback test on `rt/arm_sdk` (Py3.10 runtime with unitree_sdk2py).
"""
from __future__ import annotations

import math
import queue
import time
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.contracts.messages import N_JOINTS, RobotReference, RobotState
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.tools import run_g1_decoupled
from g1_teleop.wbc_deploy.decoupled import (
    UPPER_BODY_INDICES,
    G1DecoupledController,
    G1DecoupledVelConfig,
    G1DecoupledVelocityTracker,
    load_decoupled_config,
)

SPEC = load_robot_spec()
CFG = load_decoupled_config()
STANCE = SPEC.default_stance.copy()
J = SPEC.index


def _quat_z(yaw_rad: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float64)


def _state(
    t_rx_s: float,
    *,
    q: np.ndarray | None = None,
    yaw_rad: float = 0.0,
    tilt_deg_x: float = 0.0,
    buttons: frozenset[str] = frozenset(),
    motor_error: np.ndarray | None = None,
    motor_temp_c: float = 35.0,
) -> RobotState:
    r = Rotation.from_euler("zx", [yaw_rad, math.radians(tilt_deg_x)])
    x, y, z, w = r.as_quat()
    return RobotState(
        t_rx_s=t_rx_s,
        q=STANCE.copy() if q is None else np.asarray(q, dtype=np.float64).copy(),
        dq=np.zeros(N_JOINTS),
        quat_wxyz=np.array([w, x, y, z], dtype=np.float64),
        gyro_body=np.zeros(3),
        mode_machine=5,
        tick=int(t_rx_s * 1000),
        buttons=buttons,
        tau_est=np.zeros(N_JOINTS),
        motor_temp_c=np.full(N_JOINTS, motor_temp_c),
        motor_error=np.zeros(N_JOINTS) if motor_error is None else motor_error,
    )


def _ref(
    t_s: float,
    *,
    pos_xy: tuple[float, float] = (0.0, 0.0),
    yaw_rad: float = 0.0,
    q: np.ndarray | None = None,
    status: str = "tracking",
    seq: int = 1,
    t_cap: float | None = None,
) -> RobotReference:
    return RobotReference(
        seq=seq,
        t_capture_s=t_s if t_cap is None else t_cap,
        t_host_publish_s=t_s,
        status=status,
        source="gmr",
        root_pos_m=np.array([pos_xy[0], pos_xy[1], 0.78], dtype=np.float64),
        root_quat_wxyz=_quat_z(yaw_rad),
        joint_pos_rad=STANCE.copy() if q is None else np.asarray(q, dtype=np.float64).copy(),
        root_lin_vel_m_s=np.zeros(3),
        root_ang_vel_rad_s=np.zeros(3),
        joint_vel_rad_s=np.zeros(N_JOINTS),
    )


def test_g1_decoupled_velocity_tracker_projection_heading_and_fail_closed():
    cfg = G1DecoupledVelConfig(
        heading_mode="auto",
        linear_scale=1.0,
        lateral_scale=1.0,
        yaw_kp=1.4,
        yaw_ff_gain=0.25,
        yaw_deadband_deg=8.0,
        vel_ema_tau_s=0.10,
        yaw_ema_tau_s=0.08,
        deadband_vx_m_s=0.08,
        deadband_vy_m_s=0.12,
        deadband_wz_rad_s=0.15,
        max_fwd_m_s=0.60,
        max_bwd_m_s=0.35,
        max_lat_m_s=0.35,
        max_yaw_rad_s=0.80,
    )
    trk = G1DecoupledVelocityTracker(cfg)

    # 1. Human facing +90 deg (+Y world) walking along +Y at 0.5 m/s -> pure forward +vx, ~0 vy
    dt = 0.02
    yaw_90 = math.pi / 2.0
    for k in range(35):
        t = 1.0 + k * dt
        cmd = trk.update(
            valid=True,
            root_pos_xy=(0.0, 0.50 * (k * dt)),
            root_quat_wxyz=_quat_z(yaw_90),
            t_capture_s=t,
            robot_quat_wxyz=_quat_z(0.0),
        )
    assert cmd.vx_m_s > 0.35 and abs(cmd.vy_m_s) < 1e-6 and abs(cmd.wz_rad_s) < 1e-6
    assert cmd.heading_source == "imu"

    # 2. Closed-loop IMU heading convergence on 60 deg human turn
    trk.reset()
    robot_yaw = 0.3
    human_yaw0 = -0.2
    human_yaw_target = human_yaw0 + math.radians(60.0)
    trk.update(valid=True, root_pos_xy=(0.0, 0.0), root_quat_wxyz=_quat_z(human_yaw0),
               t_capture_s=0.0, robot_quat_wxyz=_quat_z(robot_yaw))
    for k in range(1, 250):
        t = k * dt
        cmd = trk.update(
            valid=True,
            root_pos_xy=(0.0, 0.0),
            root_quat_wxyz=_quat_z(human_yaw_target),
            t_capture_s=t,
            robot_quat_wxyz=_quat_z(robot_yaw),
        )
        robot_yaw += cmd.wz_rad_s * dt
    assert abs(cmd.yaw_err_deg) <= cfg.yaw_deadband_deg + 0.5
    assert abs(cmd.wz_rad_s) < 0.01
    # Once inside the yaw deadband, angular velocity command is strictly zero
    robot_yaw = human_yaw_target + (0.3 - human_yaw0) - math.radians(3.0)
    cmd_in_db = trk.update(
        valid=True,
        root_pos_xy=(0.0, 0.0),
        root_quat_wxyz=_quat_z(human_yaw_target),
        t_capture_s=251 * dt,
        robot_quat_wxyz=_quat_z(robot_yaw),
    )
    assert cmd_in_db.wz_rad_s == 0.0

    # 3. Fail-closed on invalid ref & no spike on re-seed after dropout gap
    cmd_inv = trk.update(valid=False, root_pos_xy=(10.0, 0.0), root_quat_wxyz=_quat_z(0.0),
                         t_capture_s=10.0, robot_quat_wxyz=_quat_z(robot_yaw))
    assert (cmd_inv.vx_m_s, cmd_inv.vy_m_s, cmd_inv.wz_rad_s) == (0.0, 0.0, 0.0)
    cmd_reseed = trk.update(valid=True, root_pos_xy=(15.0, 0.0), root_quat_wxyz=_quat_z(0.0),
                            t_capture_s=10.02, robot_quat_wxyz=_quat_z(robot_yaw))
    assert (cmd_reseed.vx_m_s, cmd_reseed.vy_m_s, cmd_reseed.wz_rad_s) == (0.0, 0.0, 0.0) and cmd_reseed.reason == "seed"

    # 4. IMU missing: auto -> rate fallback; imu_closed_loop -> wz == 0
    trk_rate = G1DecoupledVelocityTracker(cfg)
    for k in range(30):
        cmd_r = trk_rate.update(
            valid=True, root_pos_xy=(0.0, 0.0), root_quat_wxyz=_quat_z(0.6 * k * dt),
            t_capture_s=k * dt, robot_quat_wxyz=None,
        )
    assert cmd_r.heading_source == "rate" and cmd_r.wz_rad_s > 0.3

    trk_strict = G1DecoupledVelocityTracker(G1DecoupledVelConfig(heading_mode="imu_closed_loop"))
    for k in range(15):
        cmd_s = trk_strict.update(
            valid=True, root_pos_xy=(0.0, 0.0), root_quat_wxyz=_quat_z(0.6 * k * dt),
            t_capture_s=k * dt, robot_quat_wxyz=None,
        )
    assert cmd_s.heading_source == "imu_missing" and cmd_s.wz_rad_s == 0.0

    # 5. Fast >180 deg CW human spin never flips sign across +-180 deg (unwrapped heading tracking)
    trk_uw = G1DecoupledVelocityTracker(cfg)
    r_yaw = math.radians(-60.0)
    h0 = math.radians(105.0)
    wzs = []
    for k in range(700):
        t = k * dt
        h_cur = h0 - math.radians(260.0) * min(1.0, t / 1.5)
        cmd_u = trk_uw.update(
            valid=True, root_pos_xy=(0.0, 0.0), root_quat_wxyz=_quat_z(h_cur),
            t_capture_s=t, robot_quat_wxyz=_quat_z(r_yaw),
        )
        wzs.append(cmd_u.wz_rad_s)
        r_yaw += 0.55 * cmd_u.wz_rad_s * dt
    assert max(wzs) <= 0.0 + 1e-9
    assert abs(cmd_u.yaw_err_deg) <= cfg.yaw_deadband_deg + 1.5
    assert abs(wzs[-1]) < 0.02


def test_g1_decoupled_controller_lifecycle_waist_lock_slew_and_faults():
    fast_cfg = {
        **CFG,
        "arm_sdk": {
            **CFG["arm_sdk"],
            "engage_blend_s": 0.10,
            "weight_engage_s": 0.10,
            "weight_release_s": 0.10,
            "arm_ema_tau_s": 0.0,
            "max_arm_speed_rad_s": 2.0,
        },
    }
    ctrl = G1DecoupledController(cfg=fast_cfg, spec=SPEC, t_start_s=0.0, track_waist_yaw=False)
    t = 0.02
    out0 = ctrl.step(_state(t), None, t)
    assert out0.phase == "STANDBY" and out0.arm_cmd is None
    assert (out0.vel_cmd.vx_m_s, out0.vel_cmd.vy_m_s, out0.vel_cmd.wz_rad_s) == (0.0, 0.0, 0.0)

    # Engage rejected without valid reference
    ctrl.request_engage()
    t += 0.02
    out_rej = ctrl.step(_state(t), None, t)
    assert out_rej.phase == "STANDBY" and ctrl.stats()["engage_rejected"].get("no_reference") == 1

    # Engage with valid tracking reference -> ENGAGING (velocity strictly zero while weight ramps 0 -> 1)
    q_ref = STANCE.copy()
    q_ref[J("waist_yaw_joint")] = 0.8
    q_ref[J("waist_roll_joint")] = 0.3
    q_ref[J("waist_pitch_joint")] = 0.3
    q_ref[J("left_shoulder_pitch_joint")] = -1.0
    q_ref[J("left_wrist_yaw_joint")] = 9.9  # beyond mechanical limit: must be clamped with margin
    ctrl.request_engage()
    for k in range(1, 15):
        t += 0.02
        out = ctrl.step(_state(t), _ref(t, pos_xy=(0.4 * k * 0.02, 0.0), q=q_ref, seq=k), t)
        if out.phase == "ENGAGING":
            assert (out.vel_cmd.vx_m_s, out.vel_cmd.vy_m_s, out.vel_cmd.wz_rad_s) == (0.0, 0.0, 0.0)
            assert out.arm_cmd is not None and 0.0 <= out.arm_cmd.weight <= 1.0
    assert ctrl.phase == "TRACK" and ctrl.weight == pytest.approx(1.0)

    # In TRACK: lower body produces forward velocity, waist locked to 0.0 with kp=80, wrist clamped inside margin
    for k in range(15, 50):
        t += 0.02
        out = ctrl.step(_state(t), _ref(t, pos_xy=(0.45 * k * 0.02, 0.0), q=q_ref, seq=k), t)
    assert out.phase == "TRACK" and out.vel_cmd.vx_m_s > 0.25
    assert out.arm_cmd is not None and out.arm_cmd.joint_indices == UPPER_BODY_INDICES
    assert np.allclose(out.arm_cmd.q[:3], [0.0, 0.0, 0.0])  # waist_yaw/roll/pitch upright
    assert np.all(out.arm_cmd.kp[:3] >= 80.0)
    wy_pos = UPPER_BODY_INDICES.index(J("left_wrist_yaw_joint"))
    assert out.arm_cmd.q[wy_pos] <= SPEC.upper[J("left_wrist_yaw_joint")] - fast_cfg["arm_sdk"]["arm_limit_margin_rad"] + 1e-9

    # Pause ('x') -> DISENGAGING -> STANDBY with zero velocity and 3-frame zero-weight release burst
    ctrl.request_disengage()
    zero_burst = 0
    for _ in range(20):
        t += 0.02
        out = ctrl.step(_state(t), _ref(t, pos_xy=(2.0, 0.0), q=q_ref), t)
        assert (out.vel_cmd.vx_m_s, out.vel_cmd.vy_m_s, out.vel_cmd.wz_rad_s) == (0.0, 0.0, 0.0)
        if out.arm_cmd is not None and out.arm_cmd.weight == 0.0:
            zero_burst += 1
    assert ctrl.phase == "STANDBY" and zero_burst == 3 and out.arm_cmd is None

    # Optional track_waist_yaw=True tracks waist_yaw clamped to waist_yaw_max_rad (0.45), roll/pitch still 0
    ctrl_wy = G1DecoupledController(cfg=fast_cfg, spec=SPEC, t_start_s=0.0, track_waist_yaw=True)
    t_w = 0.02
    ctrl_wy.step(_state(t_w), _ref(t_w, q=q_ref), t_w)
    ctrl_wy.request_engage()
    for k in range(40):
        t_w += 0.02
        out_w = ctrl_wy.step(_state(t_w), _ref(t_w, q=q_ref, seq=k + 1), t_w)
    assert out_w.arm_cmd is not None
    assert out_w.arm_cmd.q[0] == pytest.approx(fast_cfg["arm_sdk"]["waist_yaw_max_rad"], abs=1e-3)
    assert out_w.arm_cmd.q[1] == 0.0 and out_w.arm_cmd.q[2] == 0.0

    # Hardware fault (tilt > 35 deg or L2+B) -> DAMPING + want_damp=True + weight=0
    t += 0.02
    out_f = ctrl.step(_state(t, tilt_deg_x=40.0), _ref(t), t)
    assert out_f.phase == "DAMPING" and out_f.want_damp is True and out_f.fault_reason == "tilt_exceeded"
    assert out_f.arm_cmd is not None and out_f.arm_cmd.weight == 0.0


class _FakeDecoupledTransport:
    def __init__(self, *, ai_mode: str = "ai", fsm_id: int = 500) -> None:
        self.ai_mode = ai_mode
        self.fsm_id = fsm_id
        self.arm_cmds: list[Any] = []
        self.loco = _FakeLoco()

    def latest_state(self) -> RobotState:
        return _state(time.perf_counter())

    def write_arm_command(self, arm_cmd) -> bool:
        self.arm_cmds.append(arm_cmd)
        return True

    def check_motion_mode(self) -> tuple[int, str]:
        return 0, self.ai_mode

    def get_fsm_id(self) -> tuple[int, int]:
        return 0, self.fsm_id

    def stats(self) -> dict[str, Any]:
        return {"target": "sim", "lowstate_received": 50, "lowstate_crc_bad": 0, "arm_cmd_sent": len(self.arm_cmds)}


class _FakeLoco:
    def __init__(self) -> None:
        self.vel_calls: list[tuple[float, float, float, float]] = []
        self.stop_calls = 0
        self.damp_calls = 0

    def SetVelocity(self, vx: float, vy: float, wz: float, duration: float = 1.0):
        self.vel_calls.append((vx, vy, wz, duration))
        return 0

    def StopMove(self):
        self.stop_calls += 1
        return 0

    def Damp(self):
        self.damp_calls += 1
        return 0


class _FakeRefSub:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.seq = 0

    def latest(self) -> RobotReference:
        self.seq += 1
        now = time.perf_counter()
        return _ref(now, pos_xy=(0.45 * (now - self.t0), 0.0), seq=self.seq)


def test_run_decoupled_loop_ai_guard_and_interactive_stop():
    fast_cfg = {
        **CFG,
        "arm_sdk": {**CFG["arm_sdk"], "rate_hz": 50.0, "engage_blend_s": 0.06, "weight_engage_s": 0.06, "weight_release_s": 0.06},
        "velocity": {**CFG["velocity"], "loco_cmd_hz": 20.0},
    }
    # 1. Refuses start when high-level 'ai' mode is inactive
    ctrl_bad = G1DecoupledController(cfg=fast_cfg, spec=SPEC, t_start_s=time.perf_counter())
    tr_bad = _FakeDecoupledTransport(ai_mode="")
    res_bad = run_g1_decoupled.run_decoupled_loop(
        ctrl_bad, tr_bad, _FakeRefSub(), dec_cfg=fast_cfg, skip_ai_check=False, op_queue=queue.Queue(),
    )
    assert any("precheck_ai_inactive" in e for e in res_bad["errors"]) and tr_bad.arm_cmds == []

    # 2. Active 'ai': engage -> track -> safe stop ('q')
    ctrl = G1DecoupledController(cfg=fast_cfg, spec=SPEC, t_start_s=time.perf_counter())
    tr = _FakeDecoupledTransport(ai_mode="ai", fsm_id=500)
    op_q: queue.Queue[str] = queue.Queue()
    op_q.put("e")
    stats = run_g1_decoupled.run_decoupled_loop(
        ctrl, tr, _FakeRefSub(), dec_cfg=fast_cfg, skip_ai_check=False, duration_s=0.35, op_queue=op_q,
    )
    assert stats["errors"] == []
    assert stats["final_phase"] == "SAFE_STOP"
    assert len(tr.arm_cmds) >= 5 and tr.arm_cmds[-1].weight == 0.0
    assert tr.loco.damp_calls == 0  # safe stop stays upright in ai!


def test_real_cyclonedds_arm_sdk_crc_loopback():
    """Py3.10 runtime test: encode G1ArmSdkCommand into unitree_hg LowCmd_, verify CRC over real CycloneDDS loopback."""
    pytest.importorskip("unitree_sdk2py")
    from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
    from unitree_sdk2py.utils.crc import CRC
    from g1_teleop.wbc_deploy.unitree_transport import ensure_channel_factory

    ensure_channel_factory(1, "lo", "127.0.0.1")
    topic = f"rt/test_arm_sdk_{int(time.time() * 1000) % 100000}"
    received: list[Any] = []
    sub = ChannelSubscriber(topic, LowCmd_)
    sub.Init(lambda m: received.append(m), 4)
    pub = ChannelPublisher(topic, LowCmd_)
    pub.Init()
    try:
        ctrl = G1DecoupledController(cfg=CFG, spec=SPEC, t_start_s=0.0)
        q_arm = np.linspace(-0.2, 0.2, len(UPPER_BODY_INDICES))
        arm_cmd = ctrl._make_arm_cmd(q_arm, 0.75)
        crc = CRC()
        msg = unitree_hg_msg_dds__LowCmd_()
        run_g1_decoupled.encode_arm_sdk_lowcmd(msg, arm_cmd, crc)
        assert msg.crc == int(crc.Crc(msg))
        for _ in range(10):
            pub.Write(msg)
            time.sleep(0.03)
            if received:
                break
        assert received, "Expected at least one LowCmd_ over CycloneDDS loopback"
        rx = received[-1]
        assert int(rx.crc) == int(crc.Crc(rx))
        assert float(rx.motor_cmd[29].q) == pytest.approx(0.75, abs=1e-5)
        assert float(rx.motor_cmd[12].kp) == pytest.approx(80.0, abs=1e-4)
        for k, j_idx in enumerate(UPPER_BODY_INDICES):
            assert float(rx.motor_cmd[j_idx].q) == pytest.approx(float(arm_cmd.q[k]), abs=1e-4)
    finally:
        pub.Close()
        sub.Close()
