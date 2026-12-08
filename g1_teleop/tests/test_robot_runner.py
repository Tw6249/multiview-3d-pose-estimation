"""Tests for g1_teleop.runtime.robot_process + tools.robot_probe + tools.run_robot (cross-runtime Py3.10 & Py3.11)."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
import uuid

import numpy as np
import pytest

from g1_teleop.bus.shm_seqlock import ShmReferencePublisher, ShmReferenceSubscriber
from g1_teleop.config import REPO_ROOT, load_config
from g1_teleop.contracts.messages import MotorCommand, N_JOINTS, RobotReference, RobotState
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.runtime.robot_process import RobotLoopRunner, require_hardware_env, run_probe, write_robot_binding
from g1_teleop.wbc_deploy.controller import G1Controller
from g1_teleop.wbc_deploy.policies import load_policy


class _FakeTransport:
    def __init__(self, state_fn, *, read_only: bool = False, mode_name: str = "ai") -> None:
        self._state_fn = state_fn
        self._read_only = read_only
        self._mode_name = mode_name
        self._release_calls = 0
        self._rx = 0
        self._crc_bad = 0
        self.commands: list[tuple[MotorCommand, int, int]] = []
        self._lock = threading.Lock()

    @property
    def read_only(self) -> bool:
        return self._read_only

    def latest_state(self) -> RobotState | None:
        st = self._state_fn()
        if st is not None:
            with self._lock:
                self._rx += 1
        return st

    def latest_meta(self) -> dict:
        st = self._state_fn()
        return {"version": [1, 0], "mode_pr": 0, "mode_machine": 5 if st is None else st.mode_machine}

    def write_command(self, cmd: MotorCommand, *, mode_pr: int, mode_machine: int) -> bool:
        if self._read_only:
            raise RuntimeError("read-only transport")
        with self._lock:
            self.commands.append((cmd, mode_pr, mode_machine))
        return True

    def check_motion_mode(self) -> tuple[int, str]:
        return 0, self._mode_name

    def release_motion_mode(self) -> int:
        self._release_calls += 1
        self._mode_name = ""
        return 0

    def stats(self) -> dict:
        with self._lock:
            return {
                "target": "sim",
                "domain_id": 1,
                "interface": "lo",
                "address": "127.0.0.1",
                "read_only": self._read_only,
                "lowstate_received": self._rx,
                "lowstate_crc_bad": self._crc_bad,
                "commands_sent": len(self.commands),
                "write_errors": 0,
            }

    def close(self) -> None:
        pass


class _DummyPolicy:
    name = "dummy_test_policy"
    control_dt_s = 0.02

    def __init__(self, spec) -> None:
        self.kp = np.full(N_JOINTS, 60.0)
        self.kd = np.full(N_JOINTS, 2.0)
        self.default_q = spec.default_stance.copy()

    def reset(self) -> None:
        pass

    def step(self, state: RobotState, reference: RobotReference) -> np.ndarray:
        return reference.joint_pos_rad.copy()


def _make_state(spec, *, now_fn=time.perf_counter, q=None, dq=None, tilt_x_rad: float = 0.0):
    half = 0.5 * tilt_x_rad
    quat = np.array([np.cos(half), np.sin(half), 0.0, 0.0], dtype=np.float64)
    return RobotState(
        t_rx_s=float(now_fn()),
        q=spec.default_stance.copy() if q is None else np.asarray(q, dtype=np.float64),
        dq=np.zeros(N_JOINTS) if dq is None else np.asarray(dq, dtype=np.float64),
        quat_wxyz=quat,
        gyro_body=np.zeros(3),
        mode_machine=5,
        tick=1,
        tau_est=np.zeros(N_JOINTS),
        motor_temp_c=np.full(N_JOINTS, 35.0),
        motor_error=np.zeros(N_JOINTS),
    )


def test_require_hardware_env(monkeypatch):
    monkeypatch.delenv("G1T_HARDWARE", raising=False)
    require_hardware_env("sim")
    with pytest.raises(PermissionError, match="G1T_HARDWARE=1"):
        require_hardware_env("robot")
    monkeypatch.setenv("G1T_HARDWARE", "1")
    require_hardware_env("robot")


def test_probe_and_write_binding(tmp_path: Path):
    real_cfg = load_config("real_robot")
    ctrl_cfg = load_config("wbc_controller")
    spec = load_robot_spec()

    st = _make_state(spec)
    tr = _FakeTransport(lambda: st, read_only=True, mode_name="ai")
    report = run_probe(tr, spec=spec, ctrl_cfg=ctrl_cfg, duration_s=0.1, check_collision=False)
    assert report["lowstate_received"] >= 10
    assert report["lowstate_crc_bad"] == 0
    assert report["motion_switcher"] == {"code": 0, "name": "ai"}
    assert report["startup_readiness"]["ready_for_powered_ramp"] is True

    cfg_copy = tmp_path / "real_robot.json"
    cfg_copy.write_text(json.dumps(real_cfg), encoding="utf-8")
    bound = write_robot_binding(cfg_copy, report, serial_number="G1EDU-TEST-001", min_frames=5)
    assert bound["serial_number"] == "G1EDU-TEST-001"
    assert bound["mode_machine_expected"] == 5

    # Refuses binding if CRC errors exist
    bad_report = dict(report, lowstate_crc_bad=1)
    with pytest.raises(RuntimeError, match="bad-CRC"):
        write_robot_binding(cfg_copy, bad_report, min_frames=5)


def test_runner_dry_run_never_writes_lowcmd():
    real_cfg = load_config("real_robot")
    ctrl_cfg = json.loads(json.dumps(load_config("wbc_controller")))
    ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.05
    ctrl_cfg["startup"]["gain_ramp_s"] = 0.05
    spec = load_robot_spec()

    ctrl = G1Controller(_DummyPolicy(spec), stage="dry_run", control="policy", cfg=ctrl_cfg, spec=spec,
                        mode_machine_expected=5)
    tr = _FakeTransport(lambda: _make_state(spec), read_only=True)
    runner = RobotLoopRunner(ctrl, tr, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg, auto_confirm=True, duration_s=0.12)
    stats = runner.run()
    assert stats["errors"] == []
    assert stats["commands_sent"] == 0
    assert stats["final_phase"] == "DAMPING"
    assert stats["damping_reason"] == "safe_stop"


# Real measured pose from 2026-11-18 00:26:59 (real_ground_sonic_p025_stats_20261118_002659.json): previously refused at
# u=0.05 (left_hip_pitch_link vs left_wrist_yaw_link -4.53 mm) because stage 1 swung shoulder_pitch forward before
# shoulder_roll abducted; with abduction-first ramp sequencing it now passes precheck cleanly.
_REFUSED_POSE_20261118 = [-0.066, -0.0326, 0.2072, -0.0109, 0.0786, 0.127, -0.0357, -0.0445, 0.1205, -0.0904, 0.0453,
                          -0.0071, 0.2932, 0.054, -0.0192, 0.0844, -0.05, -1.4222, 1.4808, -1.1289, 0.231, 0.1738,
                          0.0322, -0.1658, 1.4162, 1.5016, 1.822, 0.0024, -0.2217]

# Real 2026-11-11 hanging pose with left wrist twisted deep into the hip (> 20 mm initial penetration): cannot be fixed
# in software before power-on, so both dry_run and ground must still refuse it and guide the operator.
_DEEP_COLLIDING_POSE = [
    0.2652, -0.2780, -1.20, 0.1355, 0.5054, -0.0199,
    0.1049, 0.1472, 1.0047, 0.2729, -0.5092, 0.0958,
    -0.4757, 0.0869, -0.0414,
    0.0232, -0.1539, 1.45, 1.4263, 1.6724, 0.2492, -0.3273,
    0.0796, -0.0542, -0.2810, 1.4428, 1.20, 0.0232, -0.3505,
]


def test_dry_run_and_ground_clear_20261118_002659_pose_without_collision():
    real_cfg = load_config("real_robot")
    ctrl_cfg = json.loads(json.dumps(load_config("wbc_controller")))
    spec = load_robot_spec()
    ctrl = G1Controller(_DummyPolicy(spec), stage="dry_run", control="policy", cfg=ctrl_cfg, spec=spec,
                        mode_machine_expected=5)
    tr = _FakeTransport(lambda: _make_state(spec, q=_REFUSED_POSE_20261118), read_only=True)
    runner = RobotLoopRunner(ctrl, tr, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg, auto_confirm=True, duration_s=0.12)
    stats = runner.run()
    assert stats["precheck"]["fault"] is None
    assert stats["precheck"]["detail"]["ramp_collision"]["violations"] == []
    assert stats["precheck"]["detail"]["ramp_collision"]["worst_new_penetration_m"] == 0.0
    assert stats["commands_sent"] == 0 and stats["errors"] == []


def test_dry_run_reports_the_ground_self_collision_verdict_without_powering(capsys):
    """2026-11-18: dry_run runs the same ramp self-collision check as ground; an initially deep-colliding pose is
    reported (WOULD_FAIL) with an operator abduction hint while still sending nothing."""
    real_cfg = load_config("real_robot")
    ctrl_cfg = json.loads(json.dumps(load_config("wbc_controller")))
    spec = load_robot_spec()
    ctrl = G1Controller(_DummyPolicy(spec), stage="dry_run", control="policy", cfg=ctrl_cfg, spec=spec,
                        mode_machine_expected=5)
    tr = _FakeTransport(lambda: _make_state(spec, q=_DEEP_COLLIDING_POSE), read_only=True)
    runner = RobotLoopRunner(ctrl, tr, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg, auto_confirm=True, duration_s=0.12)
    stats = runner.run()
    out = capsys.readouterr().out
    assert stats["precheck"]["fault"] == "startup_self_collision_risk"
    assert stats["precheck"]["detail"]["ramp_collision"]["violations"]
    assert "status=WOULD_FAIL (startup_self_collision_risk)" in out and "status=ADVISORY" in out
    assert "外展" in out
    assert stats["commands_sent"] == 0 and stats["errors"] == []


def test_twisted_shoulder_yaw_is_homed_by_the_ramp_instead_of_refused():
    """2026-11-18 operator decision: shoulder yaw may start anywhere within its mechanical range (like the wrists).
    Real pose refused at 04:18 (right shoulder yaw 1.69 rad > the old 1.5 rad gate, no ramp collision violation) now
    passes with the full ramp self-collision check; a reading beyond the mechanical range is still refused."""
    import numpy as np
    from g1_teleop.wbc_deploy.safety import diagnose_startup_readiness

    spec = load_robot_spec()
    cfg = load_config("wbc_controller")["startup"]
    q = np.array([0.0372, -0.0174, -0.202, 0.3453, -0.3742, 0.0379, 0.1211, 0.0409, -0.0942, 0.1697, -0.3631, -0.1267,
                  -0.1198, 0.0117, -0.0299, 0.0938, 0.0881, -1.3227, 1.5041, -1.319, -0.0063, 0.2614, 0.0521, -0.0524,
                  1.6919, 1.6395, 1.6058, -0.0172, -0.1134])
    fault, plan, det = diagnose_startup_readiness(q, np.zeros(29), spec.default_stance, spec.lower, spec.upper, cfg,
                                                  joint_names=spec.joint_names, check_collision=True)
    assert fault is None and det["ramp_collision"]["violations"] == []
    q_bad = q.copy()
    q_bad[spec.joint_names.index("right_shoulder_yaw_joint")] = 2.75                  # beyond +-2.618 + 0.08
    fault, _, det = diagnose_startup_readiness(q_bad, np.zeros(29), spec.default_stance, spec.lower, spec.upper, cfg,
                                               joint_names=spec.joint_names, check_collision=False)
    assert fault == "startup_pose_unsafe"
    assert det["joints_exceeding_deviation_gate"][0]["joint"] == "right_shoulder_yaw_joint"


def test_runner_hang_pd_reference_release_mode_and_safe_stop(capsys):
    real_cfg = load_config("real_robot")
    ctrl_cfg = json.loads(json.dumps(load_config("wbc_controller")))
    ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.06
    ctrl_cfg["startup"]["ramp_stage1_min_s"] = 0.0
    ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["hip_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["arm_yaw_twisted_threshold_rad"] = 10.0
    ctrl_cfg["startup"]["gain_ramp_s"] = 0.04
    ctrl_cfg["shutdown"]["stance_hold_s"] = 0.05
    ctrl_cfg["shutdown"]["gain_decay_s"] = 0.06
    ctrl_cfg["shutdown"]["final_damping_s"] = 0.05
    spec = load_robot_spec()

    ctrl = G1Controller(_DummyPolicy(spec), stage="hang", control="pd_reference", cfg=ctrl_cfg, spec=spec,
                        mode_machine_expected=5)
    tr = _FakeTransport(lambda: _make_state(spec), read_only=False, mode_name="ai")
    runner = RobotLoopRunner(ctrl, tr, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg,
                             release_mode=True, auto_confirm=True, duration_s=0.35)
    stats = runner.run()
    out = capsys.readouterr().out
    assert "timer started: safe stop at wall" in out and "--duration-s 0.35 reached -> safe stop" in out
    assert stats["errors"] == []
    assert tr._release_calls == 1
    assert tr._mode_name == ""
    assert stats["commands_sent"] > 20
    assert stats["final_phase"] == "DAMPING"
    assert stats["damping_reason"] == "safe_stop"
    phases = {ev.get("to") for ev in stats["events"] if "to" in ev}
    assert {"RAMP", "STANCE", "SOFT_STOP", "DAMPING"} <= phases


def test_runner_refuses_power_while_high_level_service_active():
    """2026-11-15 gantry: 'ai' still running without --release-mode -> two LowCmd writers, audible motor chatter.
    The pre-power check must refuse before any powered command."""
    real_cfg = load_config("real_robot")
    ctrl_cfg = json.loads(json.dumps(load_config("wbc_controller")))
    ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["hip_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["arm_yaw_twisted_threshold_rad"] = 10.0
    spec = load_robot_spec()
    ctrl = G1Controller(_DummyPolicy(spec), stage="hang", control="pd_reference", cfg=ctrl_cfg, spec=spec,
                        mode_machine_expected=5)
    tr = _FakeTransport(lambda: _make_state(spec), read_only=False, mode_name="ai")
    runner = RobotLoopRunner(ctrl, tr, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg,
                             release_mode=False, auto_confirm=True, duration_s=0.2)
    stats = runner.run()
    assert any(e.startswith("precheck_motion_mode_active:ai") for e in stats["errors"])
    assert tr._release_calls == 0
    phases = {ev.get("to") for ev in stats["events"] if "to" in ev}
    assert "RAMP" not in phases and "STANCE" not in phases


def test_runner_zero_gain_limp_releases_service_and_sends_zero_gains():
    """Console 卸力 button: zero_gain + pd_reference + --release-mode, no bus. Every command until the operator stop
    has kp = kd = 0 and tau = 0; the stop latches DAMPING."""
    real_cfg = load_config("real_robot")
    ctrl_cfg = json.loads(json.dumps(load_config("wbc_controller")))
    spec = load_robot_spec()
    ctrl = G1Controller(_DummyPolicy(spec), stage="zero_gain", control="pd_reference", cfg=ctrl_cfg, spec=spec,
                        mode_machine_expected=5)
    tr = _FakeTransport(lambda: _make_state(spec), read_only=False, mode_name="ai")
    runner = RobotLoopRunner(ctrl, tr, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg,
                             release_mode=True, auto_confirm=True, duration_s=0.3)
    stats = runner.run()
    assert stats["errors"] == [] and tr._release_calls == 1 and tr._mode_name == ""
    limp = [c for c, _, _ in tr.commands if not np.any(np.asarray(c.kd))]
    assert len(limp) > 20
    for c in limp:
        assert not np.any(np.asarray(c.kp)) and not np.any(np.asarray(c.tau))
    assert stats["final_phase"] == "DAMPING"


def test_runner_ground_twist2_with_live_shm_bus_alignment_clutch_track():
    """End-to-end Process 2 integration with real Twist2Policy ONNX + real ShmReferencePublisher/Subscriber."""
    real_cfg = load_config("real_robot")
    ctrl_cfg = json.loads(json.dumps(load_config("wbc_controller")))
    ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.06
    ctrl_cfg["startup"]["ramp_stage1_min_s"] = 0.0
    ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["hip_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["arm_yaw_twisted_threshold_rad"] = 10.0
    ctrl_cfg["startup"]["gain_ramp_s"] = 0.04
    ctrl_cfg["pose_alignment"]["hold_s"] = 0.12
    ctrl_cfg["engage"]["clutch_s"] = 0.12
    ctrl_cfg["shutdown"]["stance_hold_s"] = 0.05
    ctrl_cfg["shutdown"]["gain_decay_s"] = 0.06
    ctrl_cfg["shutdown"]["final_damping_s"] = 0.05
    spec = load_robot_spec()

    policy, _, default_ref = load_policy("twist2", sim=True)
    ctrl = G1Controller(policy, stage="ground", control="policy", cfg=ctrl_cfg, spec=spec,
                        mode_machine_expected=5)

    bus_name = f"g1t_test_robot_{uuid.uuid4().hex[:8]}"
    pub = ShmReferencePublisher(bus_name)
    sub = ShmReferenceSubscriber(bus_name, validate=True)
    tr = _FakeTransport(lambda: _make_state(spec), read_only=False, mode_name="")

    stop_pub = threading.Event()

    def _pub_worker():
        seq = 0
        ref0 = default_ref()
        q36 = ref0.to_q36()
        dq35 = np.zeros(6 + N_JOINTS)
        while not stop_pub.is_set():
            seq += 1
            ref = RobotReference.from_q36_dq35(q36, dq35, seq=seq, t_capture_s=0.02 * seq,
                                               status="tracking", source="gmr")
            pub.publish(ref)
            time.sleep(0.015)

    t_pub = threading.Thread(target=_pub_worker, daemon=True)
    t_pub.start()

    try:
        runner = RobotLoopRunner(ctrl, tr, ref_subscriber=sub, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg,
                                 auto_confirm=False, duration_s=2.0)

        def _operator():
            time.sleep(0.06)
            runner.submit_command("yes")
            # Wait for STANCE + 0.12s alignment hold, then engage -> track -> disengage -> stop
            deadline = time.monotonic() + 2.0
            while ctrl.phase != "STANCE" and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.22)
            runner.submit_command("e")
            deadline = time.monotonic() + 2.0
            while ctrl.phase != "TRACK" and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.10)
            runner.submit_command("x")
            deadline = time.monotonic() + 2.0
            while ctrl.phase != "STANCE" and time.monotonic() < deadline:
                time.sleep(0.01)
            runner.submit_command("q")

        t_op = threading.Thread(target=_operator, daemon=True)
        t_op.start()
        stats = runner.run()
        t_op.join(timeout=1.0)
    finally:
        stop_pub.set()
        t_pub.join(timeout=1.0)
        sub.close()
        pub.close()

    assert stats["errors"] == []
    assert stats["policy"] == policy.name
    assert stats["damping_reason"] == "safe_stop"
    phases = [ev["to"] for ev in stats["events"] if "to" in ev]
    assert phases == ["RAMP", "STANCE", "CLUTCH", "TRACK", "UNCLUTCH", "STANCE", "SOFT_STOP", "DAMPING"]
    assert max(stats["policy_ms_p50_p99_max"]) > 0.0


def test_runner_rejects_moving_release_mode_before_power():
    real_cfg = load_config("real_robot")
    ctrl_cfg = load_config("wbc_controller")
    spec = load_robot_spec()

    ctrl = G1Controller(_DummyPolicy(spec), stage="hang", control="pd_reference", cfg=ctrl_cfg, spec=spec)
    moving = _make_state(spec, dq=np.full(N_JOINTS, 2.5))
    tr = _FakeTransport(lambda: moving, read_only=False, mode_name="ai")
    runner = RobotLoopRunner(ctrl, tr, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg,
                             release_mode=True, auto_confirm=True, duration_s=0.1)
    stats = runner.run()
    assert tr._release_calls == 0
    assert stats["commands_sent"] == 0
    assert stats["errors"]


def test_runner_prints_stance_wait_and_engage_rejected_when_no_reference(capsys):
    real_cfg = load_config("real_robot")
    ctrl_cfg = json.loads(json.dumps(load_config("wbc_controller")))
    ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.05
    ctrl_cfg["startup"]["ramp_stage1_min_s"] = 0.0
    ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["hip_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["arm_yaw_twisted_threshold_rad"] = 10.0
    ctrl_cfg["startup"]["gain_ramp_s"] = 0.04
    ctrl_cfg["shutdown"]["stance_hold_s"] = 0.04
    ctrl_cfg["shutdown"]["gain_decay_s"] = 0.05
    ctrl_cfg["shutdown"]["final_damping_s"] = 0.04
    spec = load_robot_spec()

    ctrl = G1Controller(_DummyPolicy(spec), stage="ground", control="policy", cfg=ctrl_cfg, spec=spec)
    tr = _FakeTransport(lambda: _make_state(spec), read_only=False, mode_name="")
    runner = RobotLoopRunner(ctrl, tr, ref_subscriber=None, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg,
                             auto_confirm=True, duration_s=1.0)

    def _op():
        deadline = time.monotonic() + 1.5
        while ctrl.phase != "STANCE" and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.06)
        runner.submit_command("e")
        time.sleep(0.08)
        runner.submit_command("q")

    t_op = threading.Thread(target=_op, daemon=True)
    t_op.start()
    stats = runner.run()
    t_op.join(timeout=1.0)

    out = capsys.readouterr().out
    assert "STANCE wait: ref_invalid=no_reference" in out
    assert "operator 'e' -> requesting ENGAGE" in out
    assert "engage REJECTED:" in out
    assert stats["final_phase"] == "DAMPING"
    assert stats["damping_reason"] == "safe_stop"


def test_ignore_arm_alignment_override_preserves_legs_and_waist():
    from g1_teleop.tools.run_robot import apply_alignment_overrides, build_parser
    from g1_teleop.wbc_deploy.alignment import AlignmentConfig, PoseAlignmentGate

    args = build_parser().parse_args(["--stage", "ground", "--ignore-arm-alignment"])
    assert args.ignore_arm_alignment is True
    base = load_config("wbc_controller")
    mod = apply_alignment_overrides(base, ignore_arm_alignment=True)
    assert set(mod["pose_alignment"]["exclude_groups"]) == {"left_wrist", "right_wrist", "left_arm", "right_arm"}
    assert mod["pose_alignment"]["exclude_groups"] != base["pose_alignment"]["exclude_groups"]

    spec = load_robot_spec()
    gate = PoseAlignmentGate(AlignmentConfig.from_dict(mod["pose_alignment"], spec))
    q_ref = np.zeros(N_JOINTS)
    q_meas = np.zeros(N_JOINTS)
    q_meas[spec.indices(["right_elbow_joint"])[0]] = 1.65
    q_meas[spec.indices(["right_shoulder_yaw_joint"])[0]] = 1.0
    res = gate.update(1.0, q_ref, q_meas, True)
    assert res.reason == "holding"

    q_meas[spec.indices(["left_knee_joint"])[0]] = 0.6
    res_leg = gate.update(1.05, q_ref, q_meas, True)
    assert res_leg.reason == "deviation"
    assert res_leg.worst_joint == "left_knee_joint"


def test_no_alignment_override_engages_without_hold_when_trackable():
    from g1_teleop.tools.run_robot import apply_alignment_overrides, build_parser
    from g1_teleop.wbc_deploy.alignment import AlignmentConfig, PoseAlignmentGate

    args = build_parser().parse_args(["--stage", "ground", "--no-alignment"])
    assert args.no_alignment is True
    mod = apply_alignment_overrides(load_config("wbc_controller"), no_alignment=True)
    assert mod["pose_alignment"]["enabled"] is False

    spec = load_robot_spec()
    gate = PoseAlignmentGate(AlignmentConfig.from_dict(mod["pose_alignment"], spec))
    q_ref = np.zeros(N_JOINTS)
    q_meas = np.full(N_JOINTS, 1.5)
    assert gate.update(1.0, q_ref, q_meas, False).passed is False
    res = gate.update(1.02, q_ref, q_meas, True)
    assert res.passed is True and res.reason == "disabled"


def test_runner_log_has_joint_data(tmp_path):
    """2026-11-16: the JSONL log must allow judging tracking (q measured, q_cmd sent, q_ref human reference)."""
    real_cfg = load_config("real_robot")
    ctrl_cfg = json.loads(json.dumps(load_config("wbc_controller")))
    spec = load_robot_spec()
    ctrl = G1Controller(_DummyPolicy(spec), stage="zero_gain", control="pd_reference", cfg=ctrl_cfg, spec=spec,
                        mode_machine_expected=5)
    tr = _FakeTransport(lambda: _make_state(spec), read_only=False, mode_name="ai")
    log = tmp_path / "log.jsonl"
    runner = RobotLoopRunner(ctrl, tr, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg, release_mode=True, auto_confirm=True,
                             duration_s=0.3, log_path=log)
    runner.run()
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    with_q = [r for r in rows if "q" in r and "q_cmd" in r]
    assert with_q and all(len(r["q"]) == 29 and len(r["q_cmd"]) == 29 for r in with_q)
    assert all("t_host_s" in r for r in rows)


def test_runner_log_has_timing_and_reference_identity(tmp_path):
    """2026-11-17: each JSONL row says which bus reference the policy used (seq, capture / publish time), how late
    and how long the policy ticks were, the worst command-cycle lateness and LowState age, and the garbage collections
    since the previous row; slow events land in stats['timing_spikes']."""
    import gc as _gc

    real_cfg = load_config("real_robot")
    ctrl_cfg = json.loads(json.dumps(load_config("wbc_controller")))
    ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.05
    ctrl_cfg["startup"]["ramp_stage1_min_s"] = 0.0
    ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["hip_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["arm_yaw_twisted_threshold_rad"] = 10.0
    ctrl_cfg["startup"]["gain_ramp_s"] = 0.04
    ctrl_cfg["shutdown"]["stance_hold_s"] = 0.04
    ctrl_cfg["shutdown"]["gain_decay_s"] = 0.05
    ctrl_cfg["shutdown"]["final_damping_s"] = 0.04
    spec = load_robot_spec()

    class _SlowOncePolicy(_DummyPolicy):
        def __init__(self, spec) -> None:
            super().__init__(spec)
            self.calls = 0

        def step(self, state, reference):
            self.calls += 1
            if self.calls == 8:
                _gc.collect()
                time.sleep(0.015)                       # one 15 ms inference: above spike_policy_ms (10 ms)
            return super().step(state, reference)

    policy = _SlowOncePolicy(spec)
    ctrl = G1Controller(policy, stage="ground", control="policy", cfg=ctrl_cfg, spec=spec, mode_machine_expected=5)
    bus_name = f"g1t_test_timing_{uuid.uuid4().hex[:8]}"
    pub = ShmReferencePublisher(bus_name)
    sub = ShmReferenceSubscriber(bus_name, validate=True)
    tr = _FakeTransport(lambda: _make_state(spec), read_only=False, mode_name="")
    stop_pub = threading.Event()

    def _pub_worker():
        q36 = np.r_[0.0, 0.0, 0.78, 1.0, 0.0, 0.0, 0.0, spec.default_stance]
        seq = 0
        while not stop_pub.is_set():
            seq += 1
            pub.publish(RobotReference.from_q36_dq35(q36, np.zeros(6 + N_JOINTS), seq=seq,
                                                     t_capture_s=1000.0 + 0.02 * seq, status="tracking",
                                                     source="gmr"))
            time.sleep(0.02)

    t_pub = threading.Thread(target=_pub_worker, daemon=True)
    t_pub.start()
    log = tmp_path / "log.jsonl"
    try:
        runner = RobotLoopRunner(ctrl, tr, ref_subscriber=sub, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg,
                                 auto_confirm=True, duration_s=0.6, log_path=log)
        stats = runner.run()
    finally:
        stop_pub.set()
        t_pub.join(timeout=1.0)
        sub.close()
        pub.close()

    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert rows and all({"pol_n", "cyc_dev_ms_max", "state_age_ms_max", "late_resync", "gc_n"} <= set(r) for r in rows)
    with_ref = [r for r in rows if r.get("ref_seq") is not None]
    assert with_ref, "policy ticks must report the bus reference they read"
    seqs = [r["ref_seq"] for r in with_ref]
    assert seqs == sorted(seqs) and seqs[-1] > seqs[0]
    r = with_ref[-1]
    assert r["ref_status"] == "tracking" and r["ref_t_capture_s"] > 1000.0
    assert r["ref_t_pub_s"] is not None and abs(r["pol_t_host_s"] - r["ref_t_pub_s"]) < 0.5      # same host clock
    assert sum(x["pol_n"] for x in rows) >= 0.5 * len(rows)
    assert any(x.get("pol_ms_max", 0.0) >= 15.0 for x in rows)
    assert any(x["gc_n"] > 0 for x in rows) and stats["gc_count"] >= 1
    kinds = {e["kind"] for e in stats["timing_spikes"]}
    assert "policy_inference" in kinds
    assert stats["timing_spikes_dropped"] == 0
    assert stats["gc_frozen_objects"] > 1000                          # gc.freeze() ran before the loops
    assert stats["timing_log"]["spike_policy_ms"] == 10.0
    assert len(stats["policy_tick_late_ms_p50_p99_max"]) == 3


def test_run_robot_main_line_defaults_are_sonic_p025_tensorrt():
    """2026-11-17: SONIC is the main line; without --policy run_robot uses SONIC, preview 0.25 s, TensorRT."""
    from g1_teleop.tools.run_robot import resolve_policy_defaults

    runner = load_config("real_robot")["runner"]
    assert resolve_policy_defaults(None, None, None, runner) == ("sonic", 0.25, "tensorrt")
    assert resolve_policy_defaults(None, 0.5, "cpu", runner) == ("sonic", 0.5, "cpu")          # explicit flags win
    assert resolve_policy_defaults("twist2", None, None, runner) == ("twist2", None, None)    # offline baseline
    assert resolve_policy_defaults("sonic", None, None, runner) == ("sonic", None, None)      # explicit: as passed
    # limp / gantry (pd_reference) run under the CPU robot runtime: no TensorRT default (2026-11-18 limp failure)
    assert resolve_policy_defaults(None, None, None, runner, "pd_reference") == ("sonic", None, None)


def test_run_robot_preview_s_flag_is_sonic_only_and_reaches_policy():
    from g1_teleop.tools.run_robot import _load_policy, build_parser
    from g1_teleop.wbc_deploy.policies.sonic import SonicPolicy

    args = build_parser().parse_args(["--stage", "ground", "--policy", "sonic", "--preview-s", "0.25"])
    assert args.preview_s == 0.25
    assert build_parser().parse_args(["--stage", "ground"]).preview_s is None
    with pytest.raises(ValueError, match="only applies to policy 'sonic'"):
        _load_policy("twist2", target="sim", gains_variant=None, threads=1, preview_s=0.25)

    stub = lambda _e, _h: np.zeros((1, N_JOINTS), dtype=np.float32)  # noqa: E731
    p025 = SonicPolicy(infer=stub, preview_s=0.25)
    assert p025.preview_s == 0.25 and abs(p025.effective_preview_s - 0.24) < 1e-12
    assert abs(SonicPolicy(infer=stub, preview_s=0.5).effective_preview_s - 0.5) < 1e-12
    assert SonicPolicy(infer=stub, preview_s=0.0).describe()["effective_preview_s"] == 0.0


def test_run_robot_loads_sonic_with_requested_preview():
    pytest.importorskip("onnxruntime")
    from g1_teleop.tools.run_robot import _load_policy
    from .conftest import require_asset

    require_asset("sonic_v11_encoder")
    require_asset("sonic_v11_decoder")
    pol = _load_policy("sonic", target="sim", gains_variant=None, threads=1, preview_s=0.25)
    assert pol.name == "sonic_v11" and pol.preview_s == 0.25
    assert pol.describe()["encoder_sha256"].startswith("fb97de22")


@pytest.mark.parametrize("signames", [("SIGTERM",), ("SIGHUP",), ("SIGHUP", "SIGTERM")])
def test_runner_termination_signal_latches_damping_and_sends_final_damping_frame(signames):
    """2026-11-16: the controller runs in a tmux window; closing it (SIGHUP) or `kill` (SIGTERM) used to end the
    process without the final damping frame. Both must now behave like Ctrl+C, also when a second one follows."""
    import os
    import signal

    signame = signames[0]
    real_cfg = load_config("real_robot")
    ctrl_cfg = json.loads(json.dumps(load_config("wbc_controller")))
    ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.06
    ctrl_cfg["startup"]["ramp_stage1_min_s"] = 0.0
    ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["hip_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["arm_yaw_twisted_threshold_rad"] = 10.0
    ctrl_cfg["startup"]["gain_ramp_s"] = 0.04
    spec = load_robot_spec()
    ctrl = G1Controller(_DummyPolicy(spec), stage="hang", control="pd_reference", cfg=ctrl_cfg, spec=spec,
                        mode_machine_expected=5)
    tr = _FakeTransport(lambda: _make_state(spec), read_only=False, mode_name="")
    runner = RobotLoopRunner(ctrl, tr, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg, auto_confirm=True, duration_s=10.0)
    before = {n: signal.getsignal(getattr(signal, n)) for n in ("SIGHUP", "SIGTERM")}

    def fire():
        for n in signames:
            os.kill(os.getpid(), getattr(signal, n))

    timer = threading.Timer(0.4, fire)
    timer.start()
    t0 = time.time()
    try:
        stats = runner.run()
    finally:
        timer.cancel()
    assert time.time() - t0 < 5.0                                  # stopped by the signal, not by --duration-s
    assert stats["final_phase"] == "DAMPING" and stats["damping_reason"] == f"signal_{signame}"
    last, _, _ = tr.commands[-1]
    assert not np.any(np.asarray(last.kp)) and np.all(np.asarray(last.kd) > 0)   # the final frame is damping
    assert {n: signal.getsignal(getattr(signal, n)) for n in before} == before      # previous handlers restored


def test_run_robot_stance_arm_handoff_flag_and_validation():
    from g1_teleop.tools.run_robot import apply_startup_overrides, build_parser

    assert build_parser().parse_args(["--stage", "ground"]).stance_arm_handoff_s is None
    args = build_parser().parse_args(["--stage", "ground", "--stance-arm-handoff-s", "0.8"])
    assert args.stance_arm_handoff_s == 0.8

    base_cfg = load_config("wbc_controller")
    out = apply_startup_overrides(base_cfg, stance_arm_handoff_s=0.8)
    assert out["startup"]["stance_arm_handoff_s"] == 0.8
    assert base_cfg["startup"].get("stance_arm_handoff_s", 0.0) == 0.0

    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="--stance-arm-handoff-s"):
            apply_startup_overrides(base_cfg, stance_arm_handoff_s=bad)


def test_controller_stance_arm_handoff_blends_arms_only_after_ramp():
    class _OffsetPolicy(_DummyPolicy):
        def __init__(self, spec) -> None:
            super().__init__(spec)
            self.desired = spec.clip(spec.default_stance + 0.15, margin_rad=0.05)

        def step(self, state: RobotState, reference: RobotReference) -> np.ndarray:
            return self.desired.copy()

    spec = load_robot_spec()
    ctrl_cfg = json.loads(json.dumps(load_config("wbc_controller")))
    ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.04
    ctrl_cfg["startup"]["ramp_stage1_min_s"] = 0.0
    ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["hip_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["arm_yaw_twisted_threshold_rad"] = 10.0
    ctrl_cfg["startup"]["gain_ramp_s"] = 0.02
    ctrl_cfg["startup"]["stance_arm_handoff_s"] = 0.4

    policy = _OffsetPolicy(spec)
    ctrl = G1Controller(policy, stage="ground", control="policy", cfg=ctrl_cfg, spec=spec, mode_machine_expected=5)

    t = 100.0
    t_stance = None
    for _ in range(200):
        st = _make_state(spec, now_fn=lambda t=t: t)
        ctrl.command_tick(st, t_s=t)
        if ctrl.phase == "STANCE":
            t_stance = t
            break
        t += 0.002
    assert t_stance is not None

    legs_waist = np.concatenate([spec.group_indices(g) for g in ("left_leg", "right_leg", "waist")])
    arms_wrists = np.concatenate([spec.group_indices(g) for g in ("left_arm", "left_wrist", "right_arm", "right_wrist")])

    t1 = t_stance + 0.02
    ctrl.policy_tick(_make_state(spec, now_fn=lambda: t1), None, t_s=t1)
    cmd1 = ctrl.command_tick(_make_state(spec, now_fn=lambda: t1), t_s=t1)
    assert np.allclose(cmd1.q[legs_waist], policy.desired[legs_waist], atol=1e-6)
    s1 = 0.5 * (1.0 - np.cos(np.pi * (0.02 / 0.4)))
    exp1 = (1.0 - s1) * spec.default_stance[arms_wrists] + s1 * policy.desired[arms_wrists]
    assert np.allclose(cmd1.q[arms_wrists], exp1, atol=1e-6)

    t2 = t_stance + 0.20
    ctrl.policy_tick(_make_state(spec, now_fn=lambda: t2), None, t_s=t2)
    cmd2 = ctrl.command_tick(_make_state(spec, now_fn=lambda: t2), t_s=t2)
    exp2 = 0.5 * (spec.default_stance[arms_wrists] + policy.desired[arms_wrists])
    assert np.allclose(cmd2.q[arms_wrists], exp2, atol=1e-6)

    t3 = t_stance + 0.42
    ctrl.policy_tick(_make_state(spec, now_fn=lambda: t3), None, t_s=t3)
    cmd3 = ctrl.command_tick(_make_state(spec, now_fn=lambda: t3), t_s=t3)
    assert np.allclose(cmd3.q[arms_wrists], policy.desired[arms_wrists], atol=1e-6)


def test_unpowered_ankle_droop_allowed_in_dry_run_and_refused_in_ground(capsys):
    from g1_teleop.wbc_deploy.safety import SafetyLimits, state_fault, state_fault_detail

    real_cfg = load_config("real_robot")
    ctrl_cfg = json.loads(json.dumps(load_config("wbc_controller")))
    ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.05
    ctrl_cfg["startup"]["gain_ramp_s"] = 0.05
    spec = load_robot_spec()
    idx_r_roll = spec.joint_names.index("right_ankle_roll_joint")

    q_droop = spec.default_stance.copy()
    q_droop[idx_r_roll] = -0.3752
    st_droop = _make_state(spec, q=q_droop)

    # Validation rejects unknown joints or margin < base
    bad_unknown = json.loads(json.dumps(ctrl_cfg))
    bad_unknown["safety"]["unpowered_joint_limit_margin_rad_per_joint"] = {"no_such_joint": 0.2}
    with pytest.raises(ValueError, match="unknown joint"):
        SafetyLimits.from_config(bad_unknown, spec, "dry_run")
    bad_small = json.loads(json.dumps(ctrl_cfg))
    bad_small["safety"]["unpowered_joint_limit_margin_rad_per_joint"] = {"right_ankle_roll_joint": 0.05}
    with pytest.raises(ValueError, match="must be >="):
        SafetyLimits.from_config(bad_small, spec, "dry_run")

    # Powered stages keep the strict 0.1 rad margin; unpowered stages allow passive ankle droop
    assert state_fault(st_droop, SafetyLimits.from_config(ctrl_cfg, spec, "ground")) == "joint_outside_limits"
    assert state_fault(st_droop, SafetyLimits.from_config(ctrl_cfg, spec, "hang")) == "joint_outside_limits"
    assert state_fault(st_droop, SafetyLimits.from_config(ctrl_cfg, spec, "dry_run")) is None
    assert state_fault(st_droop, SafetyLimits.from_config(ctrl_cfg, spec, "zero_gain")) is None
    assert state_fault_detail(st_droop, SafetyLimits.from_config(ctrl_cfg, spec, "ground"), spec.joint_names)["worst_joint"] == "right_ankle_roll_joint"

    # dry_run runs cleanly with advisory warning and sends 0 commands
    ctrl_dry = G1Controller(_DummyPolicy(spec), stage="dry_run", control="policy", cfg=ctrl_cfg, spec=spec,
                            mode_machine_expected=5)
    runner_dry = RobotLoopRunner(
        ctrl_dry, _FakeTransport(lambda: _make_state(spec, q=q_droop), read_only=True),
        ctrl_cfg=ctrl_cfg, real_cfg=real_cfg, auto_confirm=True, duration_s=0.12,
    )
    stats_dry = runner_dry.run()
    out_dry = capsys.readouterr().out
    assert stats_dry["errors"] == [] and stats_dry["commands_sent"] == 0
    assert stats_dry["damping_reason"] == "safe_stop"
    assert stats_dry["precheck"]["powered_limit_advisory"]["worst_joint"] == "right_ankle_roll_joint"
    assert "unpowered_joint_droop" in out_dry

    # ground refuses the drooping ankle cleanly with exact joint diagnostic
    ctrl_ground = G1Controller(_DummyPolicy(spec), stage="ground", control="policy", cfg=ctrl_cfg, spec=spec,
                               mode_machine_expected=5)
    runner_ground = RobotLoopRunner(
        ctrl_ground, _FakeTransport(lambda: _make_state(spec, q=q_droop), read_only=False),
        ctrl_cfg=ctrl_cfg, real_cfg=real_cfg, auto_confirm=True, duration_s=0.12,
    )
    stats_ground = runner_ground.run()
    out_ground = capsys.readouterr().out
    assert stats_ground["commands_sent"] == 0
    assert "precheck_state_fault:joint_outside_limits" in stats_ground["errors"]
    assert "right_ankle_roll_joint" in out_ground
