"""Tests for g1_teleop.tools.replay_bus and g1_teleop.tools.run_robot reference overrides."""
from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import time
import uuid

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.bus.shm_seqlock import ShmReferencePublisher, ShmReferenceSubscriber, lock_path
from g1_teleop.config import load_config
from g1_teleop.contracts.conventions import host_now_s
from g1_teleop.contracts.messages import N_JOINTS, RobotReference, pack_reference
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.runtime.robot_process import RobotLoopRunner
from g1_teleop.tests.test_robot_runner import _DummyPolicy, _FakeTransport, _make_state
from g1_teleop.tools.replay_bus import build_replay_sequence, resolve_slice, run_bus_replay
from g1_teleop.tools.run_robot import (
    apply_reference_overrides,
    build_managed_replay_cmd,
    build_parser,
    start_managed_replay,
    stop_managed_replay,
)
from g1_teleop.wbc_deploy.controller import G1Controller


def _make_synthetic_log(n_frames: int = 31, fps: float = 30.0, *, non_tracking_idx: int | None = None) -> dict:
    t = 100.0 + np.arange(n_frames, dtype=np.float64) / fps
    packed = np.empty((n_frames, 77), dtype=np.float64)
    for k in range(n_frames):
        yaw = 0.4 * (k / max(1, n_frames - 1))
        xyzw = Rotation.from_euler("z", yaw).as_quat()
        quat_wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
        q = np.zeros(N_JOINTS, dtype=np.float64)
        q[0] = 0.2 * math.sin(2.0 * math.pi * k / max(1, n_frames - 1))
        q[15] = 0.3 * (k / max(1, n_frames - 1))
        dq_j = np.zeros(N_JOINTS, dtype=np.float64)
        dq_j[15] = 0.3
        st = "calibrating" if (non_tracking_idx is not None and k == non_tracking_idx) else "tracking"
        ref = RobotReference(
            seq=100 + k,
            t_capture_s=float(t[k]),
            t_host_publish_s=500.0 + k / fps,
            root_pos_m=np.array([0.5 * (k / max(1, n_frames - 1)), 0.0, 0.78]),
            root_quat_wxyz=quat_wxyz,
            joint_pos_rad=q,
            root_lin_vel_m_s=np.array([0.5, 0.0, 0.0]),
            root_ang_vel_rad_s=np.array([0.0, 0.0, 0.4]),
            joint_vel_rad_s=dq_j,
            status=st,
            source="gmr",
        )
        packed[k] = pack_reference(ref)
    return {"packed_pub": packed}


def test_build_replay_sequence_raw30_and_slerp50():
    log = _make_synthetic_log(31, fps=30.0)
    refs30, hz30, meta30 = build_replay_sequence(log, 0, 31, mode="raw30")
    assert hz30 == 30.0 and len(refs30) == 31 and meta30["duration_s"] == 1.0
    assert all(math.isnan(r.t_host_publish_s) for r in refs30)

    for vel_src in ("interp", "box5"):
        refs50, hz50, meta50 = build_replay_sequence(log, 0, 31, mode="slerp50", vel_source=vel_src)
        assert hz50 == 50.0 and len(refs50) == 51 and abs(meta50["duration_s"] - 1.0) < 1e-6
        # Check midpoint (t=0.5s, index 25) SLERP yaw = 0.2 rad and joint[15] = 0.15 rad
        mid = refs50[25]
        assert abs(mid.joint_pos_rad[15] - 0.15) < 1e-6
        assert abs(mid.root_pos_m[0] - 0.25) < 1e-6
        mid_yaw = Rotation.from_quat(mid.root_quat_wxyz[[1, 2, 3, 0]]).as_euler("xyz")[2]
        assert abs(mid_yaw - 0.2) < 1e-5
        for r in refs50:
            r.validate()

    bad_log = _make_synthetic_log(15, fps=30.0, non_tracking_idx=5)
    with pytest.raises(ValueError, match="slerp50 requires all frames"):
        build_replay_sequence(bad_log, 0, 15, mode="slerp50")


def test_resolve_slice_manifest_and_explicit(tmp_path: Path):
    m = tmp_path / "m.json"
    m.write_text(
        json.dumps(
            {
                "valid_segments": [
                    {"segment_id": "segA", "vision_dir": "/tmp/v", "vision_frame_start": 10, "vision_frame_end": 20}
                ]
            }
        ),
        encoding="utf-8",
    )
    vdir, f0, f1, tag = resolve_slice(manifest=m, segment_id="segA", vision_dir=None, start=None, stop=None)
    assert vdir == Path("/tmp/v") and (f0, f1) == (10, 21) and tag == "segA"
    with pytest.raises(ValueError, match="either --segment OR"):
        resolve_slice(manifest=m, segment_id="segA", vision_dir=Path("/tmp/x"), start=None, stop=None)


def test_run_bus_replay_prehold_play_posthold_over_shm():
    log = _make_synthetic_log(16, fps=30.0)
    refs, hz, _ = build_replay_sequence(log, 0, 16, mode="slerp50")
    bus_name = f"g1t_test_replay_{uuid.uuid4().hex[:8]}"
    res_box: dict = {}

    def _pub():
        res_box["stats"] = run_bus_replay(
            refs, bus_name, rate_hz=hz, trigger="timer", hold_s=0.30, post_hold_s=0.25, ramp_vel_s=0.2, quiet=True
        )

    th = threading.Thread(target=_pub, daemon=True)
    th.start()
    seen: list[RobotReference] = []
    try:
        with ShmReferenceSubscriber(bus_name, validate=True) as sub:
            deadline = time.monotonic() + 5.0
            last_t = None
            while th.is_alive() and time.monotonic() < deadline:
                ref = sub.latest()
                if ref is not None and ref.t_host_publish_s != last_t:
                    last_t = ref.t_host_publish_s
                    assert host_now_s() - ref.t_host_publish_s < 0.1
                    seen.append(ref)
                time.sleep(0.01)
    finally:
        th.join(timeout=5.0)
        lock_path(bus_name).unlink(missing_ok=True)

    stats = res_box["stats"]
    assert stats["pre_ticks"] >= 10
    assert stats["play_ticks"] == len(refs)
    assert stats["post_ticks"] >= 8
    # First received samples during pre-hold must have zero velocity and match frame 0 pose
    assert np.allclose(seen[0].joint_vel_rad_s, 0.0)
    assert np.allclose(seen[0].root_pos_m, refs[0].root_pos_m)
    # Final samples during post-hold must have zero velocity and match final frame pose
    assert np.allclose(seen[-1].joint_vel_rad_s, 0.0)
    assert np.allclose(seen[-1].root_pos_m, refs[-1].root_pos_m)


def test_run_robot_reference_overrides():
    args = build_parser().parse_args(["--stage", "ground", "--ref-mode", "off"])
    assert args.ref_mode == "off" and args.ref_ema_tau_s is None

    base = load_config("wbc_controller")
    same = apply_reference_overrides(base)
    assert same == base

    off_cfg = apply_reference_overrides(base, ref_mode="off")
    pc = off_cfg["reference_conditioning"]["per_control"]["policy"]
    assert pc["mode"] == "off" and pc["delay_s"] == 0.0 and pc["q_ema_tau_s"] == 0.0

    ema_cfg = apply_reference_overrides(base, ref_mode="ema", ref_ema_tau_s=0.02)
    pc2 = ema_cfg["reference_conditioning"]["per_control"]["policy"]
    assert pc2["mode"] == "ema" and pc2["q_ema_tau_s"] == 0.02

    with pytest.raises(ValueError, match=">= 0"):
        apply_reference_overrides(base, ref_ema_tau_s=-0.01)


def test_run_robot_reference_preset_steady():
    """--ref-preset steady: merged into the policy reference path only, default config untouched, SMPL refused."""
    from g1_teleop.tools.run_robot import apply_reference_preset
    from g1_teleop.wbc_deploy.reference_guard import PolicyReferencePath
    args = build_parser().parse_args(["--stage", "ground", "--ref-preset", "steady"])
    assert args.ref_preset == "steady"
    base = load_config("wbc_controller")
    assert base["reference_conditioning"]["per_control"]["policy"]["mode"] == "rate_match"   # default unchanged
    assert apply_reference_preset(base, None) == base
    cfg = apply_reference_preset(base, "steady")
    pc = cfg["reference_conditioning"]["per_control"]["policy"]
    assert pc["mode"] == "smooth_lag" and pc["delay_s"] == 0.5 and pc["deadband"]["body"] == 0.035
    assert cfg["reference_conditioning"]["per_control"]["pd_reference"] == {"mode": "off"}
    assert cfg["loss_fallback"]["natural"]["recover_blend_s"] == 1.5
    assert base["loss_fallback"]["natural"]["recover_blend_s"] == 0.5                         # input not modified
    d = PolicyReferencePath(cfg, "policy", np.zeros(29), 0.78).describe()
    assert d["mode"] == "smooth_lag" and d["deadband"]["root_pos_m"] == 0.02
    assert d["loss_fallback"]["recover_min_s"] == 1.5
    later = apply_reference_overrides(cfg, ref_delay_s=0.8)                                   # --ref-* still override
    assert later["reference_conditioning"]["per_control"]["policy"]["delay_s"] == 0.8
    with pytest.raises(ValueError, match="not in reference_conditioning.presets"):
        apply_reference_preset(base, "nope")
    with pytest.raises(ValueError, match="robot .g1. reference only"):
        apply_reference_preset(base, "steady", reference_kind="smpl")


def test_replay_bus_end_to_end_with_controller_runner():
    log = _make_synthetic_log(25, fps=30.0)
    refs, hz, _ = build_replay_sequence(log, 0, 25, mode="slerp50")
    bus_name = f"g1t_test_e2e_{uuid.uuid4().hex[:8]}"

    real_cfg = load_config("real_robot")
    ctrl_cfg = apply_reference_overrides(json.loads(json.dumps(load_config("wbc_controller"))), ref_mode="off")
    ctrl_cfg["pose_alignment"]["enabled"] = False
    ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.06
    ctrl_cfg["startup"]["ramp_stage1_min_s"] = 0.0
    ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["hip_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["arm_yaw_twisted_threshold_rad"] = 10.0
    ctrl_cfg["startup"]["gain_ramp_s"] = 0.04
    ctrl_cfg["engage"]["clutch_s"] = 0.08
    ctrl_cfg["shutdown"]["stance_hold_s"] = 0.04
    ctrl_cfg["shutdown"]["gain_decay_s"] = 0.06
    ctrl_cfg["shutdown"]["final_damping_s"] = 0.04
    spec = load_robot_spec()
    ctrl = G1Controller(_DummyPolicy(spec), stage="ground", control="policy", cfg=ctrl_cfg, spec=spec, mode_machine_expected=5)
    tr = _FakeTransport(lambda: _make_state(spec), read_only=False, mode_name="")

    pub_thread = threading.Thread(
        target=lambda: run_bus_replay(
            refs, bus_name, rate_hz=hz, trigger="timer", hold_s=0.4, post_hold_s=2.0, quiet=True
        ),
        daemon=True,
    )
    pub_thread.start()
    try:
        with ShmReferenceSubscriber(bus_name, validate=True) as sub:
            deadline = time.monotonic() + 2.0
            while sub.latest() is None and time.monotonic() < deadline:
                time.sleep(0.005)
            runner = RobotLoopRunner(
                ctrl, tr, ref_subscriber=sub, ctrl_cfg=ctrl_cfg, real_cfg=real_cfg, auto_confirm=True, duration_s=1.2
            )
            # Trigger engage once controller is in STANCE
            def _engage():
                eng_deadline = time.monotonic() + 1.0
                while time.monotonic() < eng_deadline and ctrl.phase != "STANCE":
                    time.sleep(0.02)
                ctrl.request_engage()

            eng_th = threading.Thread(target=_engage, daemon=True)
            eng_th.start()
            stats = runner.run()
            eng_th.join(timeout=2.0)
    finally:
        pub_thread.join(timeout=5.0)
        lock_path(bus_name).unlink(missing_ok=True)

    assert stats["controller_stats"]["ref_invalid_ticks"] == {}
    assert any(ev.get("to") == "TRACK" for ev in stats["events"])


def test_managed_replay_cmd_builder_and_validation(tmp_path: Path):
    base_args = build_parser().parse_args(["--stage", "ground"])
    assert build_managed_replay_cmd(base_args, bus_name="g1_teleop_reference") is None

    bad_sub = build_parser().parse_args(["--stage", "ground", "--replay-auto-play"])
    with pytest.raises(ValueError, match="require --replay-segment or --replay-dir"):
        build_managed_replay_cmd(bad_sub, bus_name="g1_teleop_reference")

    bad_both = build_parser().parse_args([
        "--stage", "ground", "--replay-segment", "run12_seg2_09", "--replay-dir", str(tmp_path),
    ])
    with pytest.raises(ValueError, match="either --replay-segment OR"):
        build_managed_replay_cmd(bad_both, bus_name="g1_teleop_reference")

    ok_args = build_parser().parse_args([
        "--stage", "ground", "--replay-segment", "run12_seg2_09", "--replay-mode", "slerp50", "--replay-auto-play",
    ])
    with pytest.raises(ValueError, match="--bus none"):
        build_managed_replay_cmd(ok_args, bus_name="none")

    cmd = build_managed_replay_cmd(ok_args, bus_name="g1_test_bus")
    assert cmd is not None and "--managed" in cmd and "slerp50" in cmd and "run12_seg2_09" in cmd


def test_single_terminal_managed_replay_subprocess_p_and_clean_stop(tmp_path: Path):
    log = _make_synthetic_log(20, fps=30.0)
    run_dir = tmp_path / "vision_run"
    run_dir.mkdir()
    np.savez(run_dir / "log.npz", packed_pub=log["packed_pub"])
    replay_stats_path = tmp_path / "replay_stats.json"

    bus_name = f"g1t_test_single_{uuid.uuid4().hex[:8]}"
    args = build_parser().parse_args([
        "--stage", "ground",
        "--replay-dir", str(run_dir),
        "--replay-mode", "raw30",
        "--replay-ramp-vel-s", "0.0",
        "--no-affinity",
    ])
    cmd = build_managed_replay_cmd(args, bus_name=bus_name, stats_out=replay_stats_path)
    assert cmd is not None

    real_cfg = load_config("real_robot")
    ctrl_cfg = apply_reference_overrides(json.loads(json.dumps(load_config("wbc_controller"))), ref_mode="off")
    ctrl_cfg["pose_alignment"]["enabled"] = False
    ctrl_cfg["startup"]["ramp_to_stance_s"] = 0.06
    ctrl_cfg["startup"]["ramp_stage1_min_s"] = 0.0
    ctrl_cfg["startup"]["arm_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["hip_adducted_threshold_rad"] = -10.0
    ctrl_cfg["startup"]["arm_yaw_twisted_threshold_rad"] = 10.0
    ctrl_cfg["startup"]["gain_ramp_s"] = 0.04
    ctrl_cfg["engage"]["clutch_s"] = 0.08
    ctrl_cfg["shutdown"]["stance_hold_s"] = 0.04
    ctrl_cfg["shutdown"]["gain_decay_s"] = 0.04
    ctrl_cfg["shutdown"]["final_damping_s"] = 0.04
    spec = load_robot_spec()
    ctrl = G1Controller(_DummyPolicy(spec), stage="ground", control="policy", cfg=ctrl_cfg, spec=spec, mode_machine_expected=5)
    tr = _FakeTransport(lambda: _make_state(spec), read_only=False, mode_name="")

    proc = None
    try:
        with ShmReferenceSubscriber(bus_name, validate=True) as sub:
            proc, trigger_fn = start_managed_replay(cmd, sub, startup_timeout_s=8.0)
            runner = RobotLoopRunner(
                ctrl,
                tr,
                ref_subscriber=sub,
                ctrl_cfg=ctrl_cfg,
                real_cfg=real_cfg,
                auto_confirm=True,
                duration_s=2.0,
                replay_trigger_fn=trigger_fn,
                replay_auto_play=False,
            )

            def _drive():
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline and ctrl.phase != "STANCE":
                    time.sleep(0.01)
                # 'p' before TRACK must not mark replay as started
                runner.submit_command("p")
                runner.submit_command("e")
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline and ctrl.phase != "TRACK":
                    time.sleep(0.01)
                runner.submit_command("p")
                # Duplicate 'p' must be ignored once playing
                runner.submit_command("p")
                time.sleep(0.5)
                runner.submit_command("q")

            th = threading.Thread(target=_drive, daemon=True)
            th.start()
            stats = runner.run()
            th.join(timeout=2.0)
    finally:
        stop_managed_replay(proc)
        lock_path(bus_name).unlink(missing_ok=True)

    assert proc is not None and proc.poll() == 0
    assert stats["final_phase"] == "DAMPING"
    assert replay_stats_path.exists()
    rstats = json.loads(replay_stats_path.read_text(encoding="utf-8"))
    assert rstats["pre_ticks"] > 0 and rstats["play_ticks"] > 0


def test_start_managed_replay_rejects_existing_live_publisher(tmp_path: Path):
    bus_name = f"g1t_test_held_{uuid.uuid4().hex[:8]}"
    args = build_parser().parse_args(["--stage", "ground", "--replay-segment", "run12_seg2_09"])
    cmd = build_managed_replay_cmd(args, bus_name=bus_name, stats_out=tmp_path / "unused.json")
    assert cmd is not None
    try:
        with ShmReferencePublisher(bus_name), ShmReferenceSubscriber(bus_name, validate=True) as sub:
            with pytest.raises(RuntimeError, match="already held by live publisher PID"):
                start_managed_replay(cmd, sub, startup_timeout_s=2.0)
    finally:
        lock_path(bus_name).unlink(missing_ok=True)
