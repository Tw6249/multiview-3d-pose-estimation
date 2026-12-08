"""Tests for onboard DDS profile, Wi-Fi UDP runner integration, re-engage yaw-jump guard, and onboard_bench."""
from __future__ import annotations

import math
from pathlib import Path
import threading
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.bus.udp_bus import UdpReferencePublisher, UdpReferenceSubscriber
from g1_teleop.config import load_config
from g1_teleop.contracts import conventions as cv
from g1_teleop.contracts.messages import MotorCommand, N_JOINTS, RobotReference, RobotState
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.runtime.robot_process import RobotLoopRunner, require_hardware_env
from g1_teleop.tools.onboard_bench import run_onboard_benchmark
from g1_teleop.tools.run_robot import apply_startup_overrides, build_managed_replay_cmd, build_parser, resolve_target_cpu_affinity
from g1_teleop.tools.single_terminal import ConsoleConfig, build_step_command, config_from_args
from g1_teleop.tools.single_terminal import build_parser as build_st_parser
from g1_teleop.wbc_deploy.controller import G1Controller
from g1_teleop.wbc_deploy.unitree_transport import resolve_dds_endpoint


class _DummyPolicy:
    name = "dummy_onboard_policy"
    control_dt_s = 0.02

    def __init__(self, spec) -> None:
        self.kp = np.full(N_JOINTS, 60.0)
        self.kd = np.full(N_JOINTS, 2.0)
        self.default_q = spec.default_stance.copy()

    def reset(self) -> None:
        pass

    def step(self, _state: RobotState, reference: RobotReference) -> np.ndarray:
        return reference.joint_pos_rad.copy()


class _FakeTransport:
    def __init__(self, spec) -> None:
        self._spec = spec
        self._rx = 0
        self.commands: list[MotorCommand] = []
        self._lock = threading.Lock()

    @property
    def read_only(self) -> bool:
        return False

    def latest_state(self) -> RobotState:
        with self._lock:
            self._rx += 1
        return RobotState(
            t_rx_s=time.perf_counter(),
            q=self._spec.default_stance.copy(),
            dq=np.zeros(N_JOINTS),
            quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            gyro_body=np.zeros(3),
            mode_machine=5,
            tick=self._rx,
            tau_est=np.zeros(N_JOINTS),
            motor_temp_c=np.full(N_JOINTS, 34.0),
            motor_error=np.zeros(N_JOINTS),
        )

    def latest_meta(self) -> dict:
        return {"version": [1, 0], "mode_pr": 0, "mode_machine": 5}

    def write_command(self, cmd: MotorCommand, *, mode_pr: int, mode_machine: int) -> bool:
        with self._lock:
            self.commands.append(cmd)
        return True

    def check_motion_mode(self) -> tuple[int, str]:
        return 0, ""

    def release_motion_mode(self) -> int:
        return 0

    def stats(self) -> dict:
        with self._lock:
            return {
                "target": "onboard",
                "domain_id": 0,
                "interface": "eth0",
                "address": None,
                "read_only": False,
                "lowstate_received": self._rx,
                "lowstate_crc_bad": 0,
                "commands_sent": len(self.commands),
                "write_errors": 0,
            }

    def close(self) -> None:
        pass


def test_onboard_target_profile_hardware_gate_and_affinity(monkeypatch):
    real_cfg = load_config("real_robot")
    ctrl_cfg = load_config("wbc_controller")

    ep = resolve_dds_endpoint(real_cfg, "onboard")
    assert ep.domain_id == 0 and ep.interface == "eth0" and ep.address is None and ep.verify_network is True

    monkeypatch.delenv("G1T_HARDWARE", raising=False)
    with pytest.raises(PermissionError, match="G1T_HARDWARE=1"):
        require_hardware_env("onboard")
    monkeypatch.setenv("G1T_HARDWARE", "1")
    require_hardware_env("onboard")

    # Workstation 'robot' inherits Lion Cove cpu_affinity; 'onboard' defaults to None unless --cpu-affinity is passed
    assert resolve_target_cpu_affinity(target="robot", ctrl_cfg=ctrl_cfg, real_cfg=real_cfg) == [2, 4, 6, 7]
    assert resolve_target_cpu_affinity(target="onboard", ctrl_cfg=ctrl_cfg, real_cfg=real_cfg) is None
    assert resolve_target_cpu_affinity(
        target="onboard", ctrl_cfg=ctrl_cfg, real_cfg=real_cfg, cli_cpu_affinity="2,3,4,5"
    ) == [2, 3, 4, 5]


def test_reengage_yaw_jump_guard_blocks_seg6_style_flip_and_handles_pi_wrap():
    """Verify opt-in max_reengage_yaw_jump_rad catches ~170 deg yaw flips (like 2026-11-17 042955 Seg 6) cleanly."""
    spec = load_robot_spec()
    base_cfg = apply_startup_overrides(load_config("wbc_controller"), max_reengage_yaw_jump_deg=60.0)
    base_cfg["startup"]["check_ramp_self_collision"] = False
    base_cfg["startup"]["ramp_stage1_min_s"] = 0.01
    base_cfg["startup"]["ramp_to_stance_s"] = 0.02
    base_cfg["startup"]["gain_ramp_s"] = 0.02
    base_cfg["engage"]["clutch_s"] = 0.04
    base_cfg["pose_alignment"]["enabled"] = False

    ctrl = G1Controller(_DummyPolicy(spec), stage="ground", control="policy", cfg=base_cfg, spec=spec, t_start_s=0.0, mode_machine_expected=5)

    def _st(t_s: float, robot_yaw: float = 0.0) -> RobotState:
        q_imu = cv.quat_wxyz_from_rotation(Rotation.from_euler("z", robot_yaw))
        return RobotState(t_rx_s=t_s, q=spec.default_stance.copy(), dq=np.zeros(N_JOINTS),
                          quat_wxyz=q_imu, gyro_body=np.zeros(3), mode_machine=5)

    def _ref(t_s: float, ref_yaw: float) -> RobotReference:
        q_r = cv.quat_wxyz_from_rotation(Rotation.from_euler("z", ref_yaw))
        return RobotReference(
            seq=int(t_s * 50), t_capture_s=t_s, t_host_publish_s=t_s,
            root_pos_m=np.array([0.0, 0.0, 0.78]), root_quat_wxyz=q_r,
            joint_pos_rad=spec.default_stance.copy(),
            root_lin_vel_m_s=np.zeros(3), root_ang_vel_rad_s=np.zeros(3), joint_vel_rad_s=np.zeros(N_JOINTS),
            status="tracking", source="gmr",
        )

    # Bring controller to STANCE
    t = 0.0
    for _ in range(50):
        t += 0.05
        ctrl.command_tick(_st(t), t)
        if ctrl.phase == "STANCE":
            break
    assert ctrl.phase == "STANCE"

    # 1st engage with yaw_offset = 0 - (-1.80) = +1.80 rad (~+103 deg) -> settle reference in STANCE then engage
    for _ in range(8):
        t += 0.02
        ctrl.policy_tick(_st(t, 0.0), _ref(t, -1.80), t)
    t += 0.02
    ctrl.request_engage()
    d1 = ctrl.policy_tick(_st(t, 0.0), _ref(t, -1.80), t)
    assert ctrl.phase == "CLUTCH" and "engage_rejected" not in d1

    # Complete CLUTCH -> TRACK -> UNCLUTCH -> STANCE
    for _ in range(4):
        t += 0.02
        ctrl.policy_tick(_st(t, 0.0), _ref(t, -1.80), t)
    assert ctrl.phase == "TRACK"
    ctrl.request_disengage()
    for _ in range(4):
        t += 0.02
        ctrl.policy_tick(_st(t, 0.0), _ref(t, -1.80), t)
    assert ctrl.phase == "STANCE"

    # 2nd engage with ~170 deg flipped reference (caught immediately even on the first flipped tick!)
    t += 0.02
    ctrl.request_engage()
    d2 = ctrl.policy_tick(_st(t, 0.0), _ref(t, +1.12), t)
    assert ctrl.phase == "STANCE"
    assert d2.get("engage_rejected") == "reengage_yaw_jump"
    assert ctrl.events[-1]["engage_rejected"] == "reengage_yaw_jump"

    # Settle small 20 deg change (-1.45 rad vs -1.80 rad) -> ALLOWED; also test +-pi wraparound (robot yaw +3.10, ref +1.35 -> offset +1.75 ~ +1.80)
    for _ in range(10):
        t += 0.02
        ctrl.policy_tick(_st(t, +3.10), _ref(t, -1.85 + math.pi), t)  # robot=+3.10, ref=+1.29 -> offset=+1.81 (across pi boundary)
    t += 0.02
    ctrl.request_engage()
    d3 = ctrl.policy_tick(_st(t, +3.10), _ref(t, -1.85 + math.pi), t)
    assert ctrl.phase == "CLUTCH" and "engage_rejected" not in d3


def test_runner_with_live_udp_bus_and_onboard_bench(tmp_path: Path):
    spec = load_robot_spec()
    real_cfg = load_config("real_robot")
    ctrl_cfg = load_config("wbc_controller")
    ctrl_cfg = dict(ctrl_cfg)
    ctrl_cfg["startup"] = {**ctrl_cfg["startup"], "check_ramp_self_collision": False, "ramp_to_stance_s": 0.04, "gain_ramp_s": 0.04}

    with UdpReferenceSubscriber("runner_udp_test", bind_host="127.0.0.1", port=0) as sub:
        with UdpReferencePublisher("runner_udp_test", host="127.0.0.1", port=sub.port) as pub:
            stop_pub = threading.Event()

            def _feed():
                seq = 0
                while not stop_pub.is_set():
                    pub.publish(RobotReference(
                        seq=seq, t_capture_s=seq * 0.02, t_host_publish_s=math.nan,
                        root_pos_m=np.array([0.0, 0.0, 0.78]),
                        root_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
                        joint_pos_rad=spec.default_stance.copy(),
                        root_lin_vel_m_s=np.zeros(3), root_ang_vel_rad_s=np.zeros(3), joint_vel_rad_s=np.zeros(N_JOINTS),
                        status="tracking", source="gmr",
                    ))
                    seq += 1
                    time.sleep(0.02)

            th = threading.Thread(target=_feed, daemon=True)
            th.start()
            try:
                ctrl = G1Controller(_DummyPolicy(spec), stage="zero_gain", control="policy", cfg=ctrl_cfg, spec=spec, mode_machine_expected=5)
                tr = _FakeTransport(spec)
                runner = RobotLoopRunner(ctrl, tr, ref_subscriber=sub, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg, auto_confirm=True, duration_s=0.14)
                stats = runner.run()
            finally:
                stop_pub.set()
                th.join(timeout=0.5)

    assert stats["errors"] == []
    assert "bus_stats" in stats and stats["bus_stats"]["transport"] == "udp"
    assert stats["bus_stats"]["packets_accepted"] >= 3

    # Also verify onboard_bench loopback UDP mode and CLI builders
    bench = run_onboard_benchmark(_DummyPolicy(spec), spec=spec, duration_s=0.25, loopback_udp=True)
    assert bench["verdict"] == "PASS", bench
    assert bench["udp_stats"]["packets_accepted"] >= 5

    # Verify CLI builders for onboard + UDP URI
    r_args = build_parser().parse_args(["--stage", "ground", "--bus", "udp://:28765/wifi_bus", "--replay-segment", "run12_seg2_09"])
    rcmd = build_managed_replay_cmd(r_args, bus_name=r_args.bus)
    assert rcmd is not None and "udp://127.0.0.1:28765/wifi_bus" in rcmd

    st_cfg = config_from_args(build_st_parser().parse_args([
        "--target", "onboard", "--policy", "twist2", "--policy-backend", "tensorrt",
        "--external-bus", "--bus", "udp://0.0.0.0:28765", "--max-reengage-yaw-jump-deg", "60",
    ]))
    assert isinstance(st_cfg, ConsoleConfig)
    cmd_g, _, _ = build_step_command("ground", st_cfg, ts="t1", out_dir=tmp_path)
    assert "--target" in cmd_g and cmd_g[cmd_g.index("--target") + 1] == "onboard"
    assert "--bus" in cmd_g and cmd_g[cmd_g.index("--bus") + 1] == "udp://0.0.0.0:28765"
    assert "--max-reengage-yaw-jump-deg" in cmd_g and "60" in cmd_g
