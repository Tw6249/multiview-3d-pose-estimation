"""Robot-side whole-body controller runner CLI (Process 2, Python 3.10+ compatible).

Runs G1Controller (500 Hz LowCmd + 50 Hz WholeBodyPolicy, default TWIST2) over UnitreeSdk2Transport and
ShmReferenceSubscriber. Hardware target ('--target robot') refuses to start unless G1T_HARDWARE=1 is set.

Usage:
  # 1) Read-only dry_run (never publishes LowCmd):
  G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.run_robot \
      --target robot --stage dry_run --duration-s 30

  # 2) Zero-gain timing / bus coexistence (kp = kd = 0):
  G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.run_robot \
      --target robot --stage zero_gain --duration-s 200 --stats-out outputs/g1_robot/real_zero_gain_stats.json

  # 3) Gantry pd_reference check + release high-level 'ai' mode:
  G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.run_robot \
      --target robot --stage hang --control pd_reference --release-mode

  # 4) Ground TWIST2 tracking (protector gantry taut/slack, human stationary >= 2s for PoseAlignmentGate):
  G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.run_robot \
      --target robot --stage ground --control policy --policy twist2

  # 5) Ground SONIC (feet must bear weight -- never engage SONIC with the feet hanging free); preview_s is an
  #    added causal delay (0.25 s -> 12 ticks = 0.24 s @ 50 Hz):
  G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.run_robot \
      --target robot --stage ground --control policy --policy sonic --preview-s 0.25
  #    SONIC on the GPU (TensorRT fp32; fails closed without CUDA / TensorRT, no CPU fallback):
  G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime_gpu/bin/python -m g1_teleop.tools.run_robot \
      --target robot --stage ground --control policy --policy sonic --preview-s 0.25 --policy-backend tensorrt

  # 6) SONIC 'smpl' encoder mode (NEW 2026-11-20, simulation-validated only): the reference is the SmplReference
  #    stream of run_vision --retargeter smpl_ik on configs/bus.json smpl_bus_name; control 'policy' only:
  G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.run_robot \
      --target robot --stage ground --control policy --policy sonic --encoder-mode smpl

  # Sim target (DDS domain 1 on lo, e.g. unitree_mujoco):
  OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.run_robot \
      --target sim --stage ground --control policy --policy twist2 --yes
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
from collections.abc import Callable
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from ..bus.endpoint import is_udp_bus_spec, open_reference_subscriber
from ..bus.interfaces import ReferenceSubscriber
from ..bus.shm_seqlock import ShmReferenceSubscriber, inspect_segment
from ..config import REPO_ROOT, load_config
from ..contracts.conventions import host_now_s
from ..contracts.robot_spec import load_robot_spec
from ..runtime.robot_process import RobotLoopRunner, apply_cpu_affinity, require_hardware_env
from ..wbc_deploy.controller import G1Controller
from ..wbc_deploy.policies import POLICY_NAMES, SonicPolicy, Twist2Policy, TwistPolicy, YahmpPolicy
from ..wbc_deploy.policy_binding import bind_policy_controller_config
from ..wbc_deploy.safety import CONTROLS, STAGES, check_stage_control
from ..wbc_deploy.unitree_transport import UnitreeSdk2Transport, resolve_dds_endpoint


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m g1_teleop.tools.run_robot",
                                 description="g1_teleop Process 2: G1Controller (500 Hz SDK2) + WholeBodyPolicy (50 Hz)")
    ap.add_argument("--target", choices=("robot", "onboard", "sim"), default="robot")
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--control", choices=CONTROLS, default=None, help="default: 'policy' (or 'pd_reference' for hang)")
    ap.add_argument("--policy", choices=POLICY_NAMES, default=None, help="default: configs/real_robot.json runner.default_policy (sonic)")
    ap.add_argument("--gains-variant", default=None,
                    help="policy gains variant (TWIST2: 'real_robot_yaml'|'sim_mujoco'; YAHMP: 'real_robot'|'mjlab_default'; "
                         "SONIC: 'sonic_default'|'sonic_ankle_pitch_x1p5' = upstream v1.1 hardware ankle tuning, opt-in)")
    ap.add_argument("--preview-s", type=float, default=None,
                    help="SONIC only: causal preview buffer = added human-to-robot delay (s); "
                         "default configs/wbc_sonic.json policy.preview_s")
    ap.add_argument("--encoder-mode", choices=("g1", "smpl"), default="g1",
                    help="SONIC only: 'g1' (default: RobotReference joints from GMR / keypoint_ik on the default bus) "
                         "or 'smpl' (SmplReference from run_vision --retargeter smpl_ik on configs/bus.json "
                         "smpl_bus_name; control 'policy' only; preview default = the SMPL encoder layout's 0.18 s)")
    ap.add_argument("--policy-backend", choices=("cpu", "cuda", "tensorrt"), default=None,
                    help="ONNX Runtime backend for SONIC / TWIST2 (default: cpu); "
                         "cuda / tensorrt need outputs/g1_robot/runtime_gpu and fail closed (no CPU fallback)")
    ap.add_argument("--policy-threads", type=int, default=None,
                    help="ONNXRuntime intra_op_num_threads (default: configs/wbc_controller.json rates)")
    ap.add_argument("--bus", default=None,
                    help="bus name, 'none', or UDP URI 'udp://[<bind_ip>]:<port>[/<name>]' (default: configs/bus.json)")
    ap.add_argument("--domain-id", type=int, default=None)
    ap.add_argument("--iface", default=None)
    ap.add_argument("--dds-address", default=None)
    ap.add_argument("--no-verify-net", action="store_true")
    ap.add_argument("--release-mode", action="store_true",
                    help="call MotionSwitcherClient.ReleaseMode() after precheck (never allowed in 'ground')")
    ap.add_argument("--duration-s", type=float, default=0.0, help="0 = run until operator 'q' / 'd' / Ctrl+C")
    ap.add_argument("--wait-timeout-s", type=float, default=None)
    ap.add_argument("--yes", action="store_true", help="skip interactive 'yes' confirmation before powered RAMP")
    ap.add_argument("--ignore-arm-alignment", action="store_true",
                    help="exclude left_arm/right_arm from PoseAlignmentGate (legs and waist remain strictly checked)")
    ap.add_argument("--no-alignment", action="store_true",
                    help="disable PoseAlignmentGate angle/hold check; engage relies on 2s cosine CLUTCH once tracking")
    ap.add_argument("--ref-preset", default=None,
                    help="apply a named preset of configs/wbc_controller.json :: reference_conditioning.presets to the "
                         "policy reference path before the --ref-* overrides (e.g. 'steady': +0.5 s delay, deadband, "
                         "smoothing, gap bridging, slow recovery; simulation-tested only)")
    ap.add_argument("--ref-mode", choices=("off", "ema", "ema2", "fixed_lag", "rate_match", "smooth_lag"), default=None,
                    help="override reference_conditioning.per_control.policy.mode (default: configs/wbc_controller.json); "
                         "smooth_lag = delayed zero-phase smoothing with short-gap bridging (trades delay for a "
                         "band-limited reference; --ref-delay-s / --ref-sigma-s / --ref-bridge-s)")
    ap.add_argument("--ref-delay-s", type=float, default=None,
                    help="override ...policy.delay_s (s): added human-to-robot delay of fixed_lag / rate_match / smooth_lag")
    ap.add_argument("--ref-sigma-s", type=float, default=None,
                    help="smooth_lag: Gaussian sigma (s) of the smoothing window (-3 dB at 0.133 / sigma Hz), <= delay")
    ap.add_argument("--ref-bridge-s", type=float, default=None,
                    help="smooth_lag: longest reference gap (s) bridged by interpolation instead of the loss fallback, <= delay")
    ap.add_argument("--ref-ema-tau-s", type=float, default=None,
                    help="override reference_conditioning.per_control.policy.q_ema_tau_s (s)")
    ap.add_argument("--stance-arm-handoff-s", type=float, default=None,
                    help="cosine-blend arms+wrists from stance_q to policy output over S seconds after RAMP->STANCE (legs+waist remain immediate)")
    ap.add_argument("--max-reengage-yaw-jump-deg", type=float, default=None,
                    help="opt-in guard: reject re-engage when |delta yaw_offset| exceeds DEG degrees vs previous engage")
    ap.add_argument("--cpu-affinity", default=None,
                    help="explicit comma-separated CPU core IDs (e.g. '2,3,4,5'); overrides target/controller default")
    ap.add_argument("--no-affinity", action="store_true", help="skip pinning to rates.cpu_affinity")
    ap.add_argument("--replay-segment", default=None,
                    help="single-terminal mode: start managed replay_bus for curated segment ID (e.g. run12_seg2_09)")
    ap.add_argument("--replay-dir", type=Path, default=None,
                    help="single-terminal mode: vision run directory containing log.npz")
    ap.add_argument("--replay-start", type=int, default=None, help="with --replay-dir: first frame index")
    ap.add_argument("--replay-stop", type=int, default=None, help="with --replay-dir: exclusive stop frame index")
    ap.add_argument("--replay-manifest", type=Path, default=None, help="override manifest JSON for --replay-segment")
    ap.add_argument("--replay-mode", choices=("raw30", "slerp50"), default="raw30")
    ap.add_argument("--replay-rate-hz", type=float, default=None, help="override managed replay publish rate (Hz)")
    ap.add_argument("--replay-vel-source", choices=("interp", "box5"), default="interp")
    ap.add_argument("--replay-play-seconds", type=float, default=None, help="optional cap on replay duration (s)")
    ap.add_argument("--replay-ramp-vel-s", type=float, default=0.5, help="replay start velocity ramp-in (s)")
    ap.add_argument("--replay-auto-play", action="store_true",
                    help="single-terminal mode: auto-trigger replay playback once controller enters TRACK (else type 'p')")
    ap.add_argument("--stats-out", default=None, help="write JSON run summary to PATH")
    ap.add_argument("--log", default=None, help="write JSONL trace to PATH")
    return ap


def apply_alignment_overrides(
    ctrl_cfg: dict,
    *,
    ignore_arm_alignment: bool = False,
    no_alignment: bool = False,
) -> dict:
    """Return a deep copy of ctrl_cfg with optional explicit pose_alignment overrides applied."""
    out = json.loads(json.dumps(ctrl_cfg))
    pa = out.setdefault("pose_alignment", {})
    ps = out.get("pose_alignment_smpl")                   # SMPL reference kind (encoder_mode 'smpl'), same switches
    if no_alignment:
        pa["enabled"] = False
        if ps is not None:
            ps["enabled"] = False
    if ignore_arm_alignment:
        excl = list(pa.get("exclude_groups", []))
        for grp in ("left_arm", "right_arm"):
            if grp not in excl:
                excl.append(grp)
        pa["exclude_groups"] = excl
        if ps is not None:
            excl = list(ps.get("exclude_groups", []))
            for grp in ("collars", "arms", "hands"):
                if grp not in excl:
                    excl.append(grp)
            ps["exclude_groups"] = excl
    return out


def apply_reference_overrides(
    ctrl_cfg: dict,
    *,
    ref_mode: str | None = None,
    ref_ema_tau_s: float | None = None,
    ref_delay_s: float | None = None,
    ref_sigma_s: float | None = None,
    ref_bridge_s: float | None = None,
) -> dict:
    """Return a deep copy of ctrl_cfg with optional explicit policy reference_conditioning overrides."""
    out = json.loads(json.dumps(ctrl_cfg))
    if all(v is None for v in (ref_mode, ref_ema_tau_s, ref_delay_s, ref_sigma_s, ref_bridge_s)):
        return out
    rc = out.setdefault("reference_conditioning", {})
    pc = rc.setdefault("per_control", {}).setdefault("policy", {})
    if ref_mode is not None:
        pc["mode"] = str(ref_mode)
        if ref_mode == "off":
            pc["delay_s"] = 0.0
            pc["q_ema_tau_s"] = 0.0
    if ref_ema_tau_s is not None:
        tau = float(ref_ema_tau_s)
        if tau < 0.0:
            raise ValueError(f"--ref-ema-tau-s must be >= 0, got {tau}")
        pc["q_ema_tau_s"] = tau
    for key, val, name in (("delay_s", ref_delay_s, "--ref-delay-s"), ("smooth_sigma_s", ref_sigma_s, "--ref-sigma-s"),
                           ("bridge_max_gap_s", ref_bridge_s, "--ref-bridge-s")):
        if val is not None:
            v = float(val)
            if not (math.isfinite(v) and v >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0, got {val}")
            pc[key] = v
    return out


def apply_reference_preset(ctrl_cfg: dict, name: str | None, *, reference_kind: str = "robot") -> dict:
    """Deep copy of ctrl_cfg with reference_conditioning.presets[name] applied: its "policy" block is merged into
    per_control.policy and its "loss_fallback_natural" block into loss_fallback.natural. None: unchanged copy.
    Presets carry joint-angle thresholds, so they are refused for the SMPL reference kind."""
    out = json.loads(json.dumps(ctrl_cfg))
    if name is None:
        return out
    presets = (out.get("reference_conditioning", {}) or {}).get("presets", {}) or {}
    if name not in presets:
        raise ValueError(f"--ref-preset {name!r} is not in reference_conditioning.presets {sorted(presets)}")
    if reference_kind != "robot":
        raise ValueError(f"--ref-preset {name!r} is defined for the robot (g1) reference only, not {reference_kind!r}")
    pre = presets[name]
    out["reference_conditioning"].setdefault("per_control", {}).setdefault("policy", {}).update(
        json.loads(json.dumps(pre.get("policy", {}))))
    out.setdefault("loss_fallback", {}).setdefault("natural", {}).update(pre.get("loss_fallback_natural", {}))
    return out


def apply_startup_overrides(
    ctrl_cfg: dict,
    *,
    stance_arm_handoff_s: float | None = None,
    max_reengage_yaw_jump_deg: float | None = None,
) -> dict:
    """Return a deep copy of ctrl_cfg with optional explicit startup / engage overrides."""
    out = json.loads(json.dumps(ctrl_cfg))
    if stance_arm_handoff_s is not None:
        val = float(stance_arm_handoff_s)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"--stance-arm-handoff-s must be finite and >= 0, got {stance_arm_handoff_s}")
        out.setdefault("startup", {})["stance_arm_handoff_s"] = val
    if max_reengage_yaw_jump_deg is not None:
        deg = float(max_reengage_yaw_jump_deg)
        if not (math.isfinite(deg) and 0.0 < deg <= 180.0):
            raise ValueError(f"--max-reengage-yaw-jump-deg must be in (0, 180], got {max_reengage_yaw_jump_deg}")
        out.setdefault("engage", {})["max_reengage_yaw_jump_rad"] = math.radians(deg)
    return out


def parse_cpu_affinity_arg(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError("--cpu-affinity must list at least one non-negative integer core ID")
    cpus: list[int] = []
    for p in parts:
        if not p.isdigit():
            raise ValueError(f"Invalid CPU ID {p!r} in --cpu-affinity {raw!r}")
        cpus.append(int(p))
    return cpus


def resolve_target_cpu_affinity(
    *,
    target: str,
    ctrl_cfg: dict,
    real_cfg: dict,
    cli_cpu_affinity: str | None = None,
    no_affinity: bool = False,
) -> list[int] | None:
    """Resolve desired CPU core list (`--cpu-affinity` > per-target `cpu_affinity` key > `wbc_controller.rates`)."""
    if no_affinity:
        return None
    if cli_cpu_affinity is not None:
        return parse_cpu_affinity_arg(cli_cpu_affinity)
    prof = (real_cfg.get("dds", {}).get("targets", {}) or {}).get(target, {})
    if "cpu_affinity" in prof:
        t_aff = prof["cpu_affinity"]
        return None if not t_aff else [int(c) for c in t_aff]
    base = ctrl_cfg.get("rates", {}).get("cpu_affinity")
    return None if not base else [int(c) for c in base]


def build_managed_replay_cmd(
    args: argparse.Namespace,
    *,
    bus_name: str,
    python_exe: str | None = None,
    stats_out: Path | None = None,
) -> list[str] | None:
    """Return subprocess argv for `replay_bus --managed`, or None if single-terminal replay was not requested."""
    has_seg = getattr(args, "replay_segment", None) is not None
    has_dir = getattr(args, "replay_dir", None) is not None
    has_sub = (
        getattr(args, "replay_start", None) is not None
        or getattr(args, "replay_stop", None) is not None
        or getattr(args, "replay_manifest", None) is not None
        or getattr(args, "replay_rate_hz", None) is not None
        or getattr(args, "replay_play_seconds", None) is not None
        or bool(getattr(args, "replay_auto_play", False))
    )
    if not (has_seg or has_dir):
        if has_sub:
            raise ValueError("Replay options (--replay-start/--replay-stop/--replay-auto-play/...) require "
                             "--replay-segment or --replay-dir")
        return None
    if has_seg and (has_dir or getattr(args, "replay_start", None) is not None or getattr(args, "replay_stop", None) is not None):
        raise ValueError("Pass either --replay-segment OR (--replay-dir/--replay-start/--replay-stop), not both")
    if str(bus_name).lower() == "none":
        raise ValueError("Single-terminal replay cannot be used with --bus none")

    pub_bus = str(bus_name)
    if is_udp_bus_spec(pub_bus):
        from ..bus.endpoint import parse_bus_spec
        ep = parse_bus_spec(pub_bus, role="subscriber")
        target_host = "127.0.0.1" if ep.host in (None, "", "0.0.0.0") else ep.host
        pub_bus = f"udp://{target_host}:{ep.port}/{ep.name}"

    cmd = [
        python_exe or sys.executable,
        "-m",
        "g1_teleop.tools.replay_bus",
        "--managed",
        "--trigger",
        "enter",
        "--bus",
        pub_bus,
        "--mode",
        str(args.replay_mode),
        "--vel-source",
        str(args.replay_vel_source),
        "--ramp-vel-s",
        str(float(args.replay_ramp_vel_s)),
    ]
    if has_seg:
        cmd.extend(["--segment", str(args.replay_segment)])
        if getattr(args, "replay_manifest", None) is not None:
            cmd.extend(["--manifest", str(args.replay_manifest)])
    else:
        cmd.extend(["--vision-dir", str(args.replay_dir)])
        if getattr(args, "replay_start", None) is not None:
            cmd.extend(["--start", str(int(args.replay_start))])
        if getattr(args, "replay_stop", None) is not None:
            cmd.extend(["--stop", str(int(args.replay_stop))])
    if getattr(args, "replay_rate_hz", None) is not None:
        cmd.extend(["--rate-hz", str(float(args.replay_rate_hz))])
    if getattr(args, "replay_play_seconds", None) is not None:
        cmd.extend(["--play-seconds", str(float(args.replay_play_seconds))])
    if stats_out is not None:
        cmd.extend(["--stats-out", str(stats_out)])
    if bool(getattr(args, "no_affinity", False)):
        cmd.append("--no-cpu-isolation")
    return cmd


def start_managed_replay(
    cmd: list[str],
    ref_sub: ReferenceSubscriber,
    *,
    startup_timeout_s: float = 10.0,
) -> tuple[subprocess.Popen, Callable[[], bool]]:
    """Launch managed `replay_bus` child before CPU affinity pinning and wait for its own first bus frame."""
    is_shm = isinstance(ref_sub, ShmReferenceSubscriber)
    if is_shm:
        existing = inspect_segment(ref_sub.name, shm_dir=ref_sub.shm_dir)
        if existing.get("lock_file_pid_alive") or existing.get("publisher_pid_alive"):
            holder = existing.get("lock_file_pid") or existing.get("publisher_pid")
            raise RuntimeError(
                f"Bus '{ref_sub.name}' is already held by live publisher PID {holder} "
                f"(e.g. an older replay_bus or run_vision). Stop it first (`kill -INT {holder}`) and retry."
            )

    env = dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    t_spawn = host_now_s()
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.PIPE,
        start_new_session=True,
    )
    deadline = t_spawn + float(startup_timeout_s)
    sub_label = getattr(ref_sub, "name", "bus")
    try:
        while host_now_s() < deadline:
            rc = proc.poll()
            if rc is not None:
                raise RuntimeError(f"managed replay_bus exited early with code {rc}")
            s = ref_sub.latest()
            ready = s is not None
            if is_shm:
                info = inspect_segment(ref_sub.name, shm_dir=ref_sub.shm_dir)
                ready = (
                    info.get("publisher_pid") == proc.pid
                    and int(info.get("pub_count") or 0) >= 1
                    and s is not None
                )
            if ready:
                def _trigger_play() -> bool:
                    if proc.poll() is not None or proc.stdin is None or proc.stdin.closed:
                        return False
                    proc.stdin.write(b"\n")
                    proc.stdin.flush()
                    return True

                return proc, _trigger_play
            time.sleep(0.02)
        raise TimeoutError(f"managed replay_bus did not publish on bus '{sub_label}' within {startup_timeout_s:.1f}s")
    except Exception:
        stop_managed_replay(proc)
        raise


def stop_managed_replay(proc: subprocess.Popen | None, *, timeout_s: float = 2.0) -> None:
    """Gracefully close stdin so managed `replay_bus` exits and writes stats; fall back to SIGTERM/SIGKILL."""
    if proc is None or proc.poll() is not None:
        return
    if proc.stdin is not None and not proc.stdin.closed:
        try:
            proc.stdin.close()
        except OSError:
            pass
    try:
        proc.wait(timeout=timeout_s)
        return
    except subprocess.TimeoutExpired:
        pass
    proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def resolve_policy_defaults(policy: str | None, preview_s: float | None, backend: str | None,
                            runner_cfg: dict, control: str = "policy") -> tuple[str, float | None, str | None]:
    """(policy, preview_s, backend) after the configs/real_robot.json runner defaults: without --policy the default
    policy (main line: SONIC) also takes default_preview_s / default_policy_backend unless those were given; an
    explicit --policy keeps exactly what was passed. Only for control 'policy': a pd_reference run (limp, gantry)
    never runs the policy and may use the CPU robot runtime, so it keeps the policy config's own (CPU) backend
    (2026-11-18: limp under outputs/g1_robot/runtime failed with 'TensorrtExecutionProvider not in providers')."""
    name = policy or str(runner_cfg.get("default_policy", "sonic"))
    if policy is None and control == "policy" and name in ("sonic", "sonic_lowlat"):
        if preview_s is None and runner_cfg.get("default_preview_s") is not None:
            preview_s = float(runner_cfg["default_preview_s"])
        if backend is None and runner_cfg.get("default_policy_backend") is not None:
            backend = str(runner_cfg["default_policy_backend"])
    return name, preview_s, backend


def _load_policy(name: str, *, target: str, gains_variant: str | None, threads: int,
                 preview_s: float | None = None, backend: str | None = None, encoder_mode: str = "g1"):
    if encoder_mode != "g1" and name not in ("sonic", "sonic_lowlat"):
        raise ValueError(f"--encoder-mode {encoder_mode!r} only applies to policy 'sonic' / 'sonic_lowlat', got {name!r}")
    if preview_s is not None and name not in ("sonic", "sonic_lowlat"):
        raise ValueError(f"--preview-s only applies to policy 'sonic' / 'sonic_lowlat', got {name!r}")
    if backend is not None and name not in ("sonic", "sonic_lowlat", "twist2"):
        raise ValueError(f"--policy-backend only applies to policy 'sonic' / 'sonic_lowlat' / 'twist2', got {name!r}")
    if name == "twist2":
        cfg = load_config("wbc_twist2")
        cfg = json.loads(json.dumps(cfg))
        cfg.setdefault("onnx_runtime", {})["intra_op_num_threads"] = int(threads)
        if backend is not None:
            cfg["onnx_runtime"]["backend"] = str(backend)
        gv = gains_variant or ("sim_mujoco" if target == "sim" else "real_robot_yaml")
        return Twist2Policy(cfg=cfg, gains_variant=gv)
    if name == "yahmp":
        cfg = load_config("wbc_yahmp")
        cfg = json.loads(json.dumps(cfg))
        cfg.setdefault("onnx_runtime", {})["intra_op_num_threads"] = int(threads)
        gv = gains_variant or ("mjlab_default" if target == "sim" else "real_robot")
        return YahmpPolicy(cfg=cfg, gains_variant=gv)
    if name in ("sonic", "sonic_lowlat"):
        cfg = load_config("wbc_sonic" if name == "sonic" else "wbc_sonic_lowlat")
        cfg = json.loads(json.dumps(cfg))
        cfg.setdefault("onnx_runtime", {})["intra_op_num_threads"] = int(threads)
        if backend is not None:
            cfg["onnx_runtime"]["backend"] = str(backend)
        gv = gains_variant or "sonic_default"
        return SonicPolicy(cfg=cfg, gains_variant=gv, preview_s=preview_s, encoder_mode=encoder_mode)
    if name == "twist":
        cfg = load_config("wbc_twist")
        cfg = json.loads(json.dumps(cfg))
        cfg.setdefault("onnx_runtime", {})["intra_op_num_threads"] = int(threads)
        return TwistPolicy(cfg=cfg)
    raise ValueError(f"Unknown policy {name!r}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        require_hardware_env(args.target)
    except PermissionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    real_cfg = load_config("real_robot")
    base_ctrl_cfg = load_config("wbc_controller")
    bus_cfg = load_config("bus")
    spec = load_robot_spec(base_ctrl_cfg.get("robot_spec", "robot_g1_29dof"))

    control = args.control or str(real_cfg.get("runner", {}).get("default_control", "policy"))
    check_stage_control(args.stage, control, base_ctrl_cfg["safety"])
    if args.release_mode and args.stage not in tuple(base_ctrl_cfg["safety"]["release_mode_allowed_stages"]):
        print(f"ERROR: --release-mode is forbidden in stage {args.stage!r}.", file=sys.stderr)
        return 2

    smpl = args.encoder_mode == "smpl"
    if smpl:
        if control != "policy":
            print(f"ERROR: --encoder-mode smpl needs --control policy (an SMPL reference has no joint angles for "
                  f"{control!r}).", file=sys.stderr)
            return 2
        if args.replay_segment is not None or args.replay_dir is not None:
            print("ERROR: managed replay publishes RobotReference; it cannot feed --encoder-mode smpl.", file=sys.stderr)
            return 2
    if args.bus is not None:
        bus_name = args.bus
    elif smpl:
        bus_name = bus_cfg["smpl_bus_name"]
    else:
        bus_name = real_cfg.get("runner", {}).get("default_bus") or bus_cfg["default_bus_name"]
    try:
        replay_cmd = build_managed_replay_cmd(args, bus_name=str(bus_name))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        ref_sub = open_reference_subscriber(str(bus_name), validate=True, bus_cfg=bus_cfg,
                                            payload="smpl" if smpl else "robot")
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    replay_proc: subprocess.Popen | None = None
    replay_trigger_fn: Callable[[], bool] | None = None
    try:
        # Spawn replay_bus BEFORE apply_cpu_affinity so its avoid_robot_cpus() still sees non-robot CPUs.
        if replay_cmd is not None:
            assert ref_sub is not None
            try:
                replay_proc, replay_trigger_fn = start_managed_replay(replay_cmd, ref_sub)
            except (RuntimeError, TimeoutError, OSError) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 2

        try:
            want_cpus = resolve_target_cpu_affinity(
                target=args.target,
                ctrl_cfg=base_ctrl_cfg,
                real_cfg=real_cfg,
                cli_cpu_affinity=args.cpu_affinity,
                no_affinity=bool(args.no_affinity),
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        applied_affinity = apply_cpu_affinity(want_cpus)

        policy_name, preview_s, backend = resolve_policy_defaults(
            args.policy, args.preview_s, args.policy_backend, real_cfg.get("runner", {}), control)
        if smpl and args.preview_s is None:
            preview_s = None            # the runner default (0.25 s) belongs to the 'g1' encoder; 'smpl': layout default
        policy_threads = int(args.policy_threads or base_ctrl_cfg["rates"].get("policy_intra_op_threads", 2))
        try:
            policy = _load_policy(policy_name, target=args.target, gains_variant=args.gains_variant,
                                  threads=policy_threads, preview_s=preview_s, backend=backend,
                                  encoder_mode=args.encoder_mode)
        except (ValueError, RuntimeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if hasattr(policy, "effective_preview_s"):
            smpl_off = (
                f", smpl_pelvis_pitch_offset_deg={getattr(policy, 'smpl_pelvis_pitch_offset_deg', 0.0):+.1f}"
                if getattr(policy, "encoder_mode", "g1") == "smpl"
                else ""
            )
            print(f"[run_robot] policy {policy.name} encoder_mode={getattr(policy, 'encoder_mode', 'g1')} "
                  f"bus={bus_name}: preview_s={policy.preview_s:.3f} s "
                  f"(effective delay {policy.effective_preview_s:.3f} s){smpl_off}, inference backend "
                  f"{getattr(policy, 'inference_backend', '?')} {getattr(policy, 'inference_runtime', {})}", flush=True)
        try:
            ctrl_cfg = apply_startup_overrides(
                apply_reference_overrides(
                    apply_reference_preset(
                        apply_alignment_overrides(
                            bind_policy_controller_config(base_ctrl_cfg, policy, spec=spec),
                            ignore_arm_alignment=bool(args.ignore_arm_alignment),
                            no_alignment=bool(args.no_alignment),
                        ),
                        args.ref_preset,
                        reference_kind="smpl" if getattr(policy, "encoder_mode", "g1") == "smpl" else "robot",
                    ),
                    ref_mode=args.ref_mode,
                    ref_ema_tau_s=args.ref_ema_tau_s,
                    ref_delay_s=args.ref_delay_s,
                    ref_sigma_s=args.ref_sigma_s,
                    ref_bridge_s=args.ref_bridge_s,
                ),
                stance_arm_handoff_s=args.stance_arm_handoff_s,
                max_reengage_yaw_jump_deg=args.max_reengage_yaw_jump_deg,
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if args.stance_arm_handoff_s is not None:
            print(f"[run_robot] startup override: stance_arm_handoff_s={ctrl_cfg['startup']['stance_arm_handoff_s']:.3f} s",
                  flush=True)
        if any(v is not None for v in (args.ref_preset, args.ref_mode, args.ref_ema_tau_s, args.ref_delay_s,
                                       args.ref_sigma_s, args.ref_bridge_s)):
            pc = ctrl_cfg["reference_conditioning"]["per_control"]["policy"]
            print(f"[run_robot] reference_conditioning override: preset={args.ref_preset}, mode={pc.get('mode')}, "
                  f"delay_s={pc.get('delay_s')}, q_ema_tau_s={pc.get('q_ema_tau_s')}, "
                  f"smooth_sigma_s={pc.get('smooth_sigma_s')}, bridge_max_gap_s={pc.get('bridge_max_gap_s')}, "
                  f"deadband={pc.get('deadband')}, "
                  f"recover_blend_s={ctrl_cfg['loss_fallback']['natural'].get('recover_blend_s')}", flush=True)
        if args.no_alignment:
            print("[run_robot] pose_alignment: DISABLED (2s cosine CLUTCH blends from STANCE on 'e' whenever tracking)",
                  flush=True)
        elif args.ignore_arm_alignment:
            print("[run_robot] pose_alignment: excluding left_arm/right_arm (legs + waist remain strictly checked)",
                  flush=True)

        binding = real_cfg.get("robot_binding", {})
        mm_exp = binding.get("mode_machine_expected")
        mode_pr = int(binding.get("mode_pr", 0))

        ctrl = G1Controller(
            policy,
            stage=args.stage,
            control=control,
            cfg=ctrl_cfg,
            spec=spec,
            t_start_s=time.perf_counter(),
            mode_machine_expected=None if mm_exp is None else int(mm_exp),
        )

        endpoint = resolve_dds_endpoint(
            real_cfg,
            args.target,
            domain_id=args.domain_id,
            interface=args.iface,
            address=args.dds_address,
            verify_network=False if args.no_verify_net else None,
        )
        transport = UnitreeSdk2Transport(
            endpoint,
            button_bits=ctrl_cfg["remote"]["button_bits"],
            read_only=(args.stage == "dry_run"),
        )

        try:
            runner = RobotLoopRunner(
                ctrl,
                transport,
                ref_subscriber=ref_sub,
                ctrl_cfg=ctrl_cfg,
                real_cfg=real_cfg,
                policy_threads=policy_threads,
                mode_pr=mode_pr,
                release_mode=bool(args.release_mode),
                auto_confirm=bool(args.yes),
                duration_s=None if float(args.duration_s) <= 0.0 else float(args.duration_s),
                wait_state_timeout_s=args.wait_timeout_s,
                log_path=args.log,
                cpu_affinity=applied_affinity,
                replay_trigger_fn=replay_trigger_fn,
                replay_auto_play=bool(args.replay_auto_play),
            )
            stats = runner.run()
        finally:
            transport.close()
    finally:
        stop_managed_replay(replay_proc)
        if ref_sub is not None:
            ref_sub.close()

    describe = getattr(policy, "describe", None)
    if callable(describe):
        stats["policy_describe"] = describe()
    if args.stats_out:
        out_path = Path(args.stats_out)
        if not out_path.is_absolute():
            out_path = REPO_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "phase": stats["final_phase"],
        "damping_reason": stats["damping_reason"],
        "wall_s": stats["wall_s"],
        "commands_sent": stats["commands_sent"],
        "lowstate_received": stats["lowstate_received"],
        "lowstate_crc_bad": stats["lowstate_crc_bad"],
        "errors": stats["errors"],
    }, ensure_ascii=False))
    return 1 if stats["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
