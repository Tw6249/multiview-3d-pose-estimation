"""Pre-flight onboard policy inference & Wi-Fi UDP reference-link benchmark CLI (never touches DDS / motors).

Run this tool on the Unitree G1 onboard computer (or workstation) BEFORE any powered onboard + Wi-Fi experiment to
verify that:
  1) The selected whole-body policy (`twist2` or `sonic` on `cpu` / `cuda` / `tensorrt`) + `G1Controller` + `gc.freeze()`
     sustains 50 Hz (`20.0 ms` period) with comfortable real-time margin (`p99 <= 10 ms`, `max <= 16 ms`).
  2) The live Wi-Fi UDP reference stream (`--udp-sub udp://0.0.0.0:28765` fed by workstation `run_vision` or `replay_bus`)
     maintains low packet loss, bounded excess jitter, and zero unexpected `stale` (> 100 ms) dropouts.

Contract
--------
Inputs:
  - `--policy` (`twist2` | `sonic` | `sonic_lowlat` | `yahmp` | `twist`), `--policy-backend` (`cpu` | `cuda` | `tensorrt`),
    `--policy-threads`, optional `--cpu-affinity`.
  - Optional `--loopback-udp` (self-contained local socket test) or `--udp-sub udp://[<bind_ip>]:<port>[/<bus_name>]`
    (live Wi-Fi link measurement over `--duration-s`).
Outputs:
  - JSON benchmark report (stdout + optional `--out PATH`) with inference latency percentiles (`p50 / p99 / p99.9 / max`
    ms), GC pauses under `gc.freeze()`, UDP packet/loss/jitter/clock-skew stats, `G1Controller` `ref_age_ms` / `stale`
    counts, and explicit boolean `verdict == "PASS" | "FAIL"` with failure reasons.
Units & Time Base:
  - Milliseconds for latency/jitter, ppm for clock skew, rad / m / s for synthetic state/reference; `CLOCK_MONOTONIC`
    (`host_now_s()`) for all host timing.
Failure Behaviour:
  - Never imports or opens `UnitreeSdk2Transport` (cannot send `LowCmd`).
  - Missing GPU/TensorRT providers fail closed (`GpuRuntimeUnavailable`, exit code 2).
  - Exceeding latency, GC, loss, conflict, or staleness gates returns exit code 1 with `reasons` populated.
Verification:
  - `g1_teleop/tests/test_onboard_bench.py` (in-process synthetic policy + loopback UDP socket verification).

Usage:
  # 1) Measure onboard 50 Hz policy inference + gc.freeze() (10 s = 500 ticks):
  OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.onboard_bench \
      --policy twist2 --duration-s 10 --loopback-udp

  # 2) Measure SONIC TensorRT on onboard GPU:
  OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime_gpu/bin/python -m g1_teleop.tools.onboard_bench \
      --policy sonic --policy-backend tensorrt --preview-s 0.25 --duration-s 10 --loopback-udp

  # 3) Measure live Wi-Fi UDP stream from workstation (workstation runs replay_bus --bus udp://<onboard_ip>:28765):
  OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.onboard_bench \
      --policy twist2 --udp-sub udp://0.0.0.0:28765 --duration-s 30 --out outputs/g1_robot/onboard_wifi_bench.json
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np

from ..bus.endpoint import open_reference_subscriber, parse_bus_spec
from ..bus.udp_bus import UdpReferencePublisher, UdpReferenceSubscriber
from ..config import REPO_ROOT, load_config
from ..contracts.conventions import host_now_s
from ..contracts.messages import N_JOINTS, RobotReference, RobotState
from ..contracts.robot_spec import load_robot_spec
from ..runtime.robot_process import apply_cpu_affinity
from ..wbc_deploy.controller import G1Controller
from ..wbc_deploy.policies import POLICY_NAMES
from ..wbc_deploy.policy_binding import bind_policy_controller_config
from .run_robot import _load_policy, parse_cpu_affinity_arg


def _synthetic_state(spec, t_rx_s: float) -> RobotState:
    return RobotState(
        t_rx_s=float(t_rx_s),
        q=spec.default_stance.copy(),
        dq=np.zeros(N_JOINTS, dtype=np.float64),
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        gyro_body=np.zeros(3, dtype=np.float64),
        mode_machine=5,
        tick=1,
        tau_est=np.zeros(N_JOINTS, dtype=np.float64),
        motor_temp_c=np.full(N_JOINTS, 35.0, dtype=np.float64),
        motor_error=np.zeros(N_JOINTS, dtype=np.float64),
    )


def _synthetic_reference(spec, seq: int, t_cap_s: float) -> RobotReference:
    q = spec.default_stance.copy()
    # Gentle smooth elbow/hip sinusoid to exercise conditioning + policy observation non-trivially
    phase = 2.0 * math.pi * 0.5 * t_cap_s
    q[18] += 0.15 * math.sin(phase)
    q[25] += 0.15 * math.sin(phase)
    dq = np.zeros(N_JOINTS, dtype=np.float64)
    dq[18] = dq[25] = 0.15 * math.pi * math.cos(phase)
    return RobotReference(
        seq=int(seq),
        t_capture_s=float(t_cap_s),
        t_host_publish_s=math.nan,
        root_pos_m=np.array([0.0, 0.0, 0.78], dtype=np.float64),
        root_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        joint_pos_rad=q,
        root_lin_vel_m_s=np.zeros(3, dtype=np.float64),
        root_ang_vel_rad_s=np.zeros(3, dtype=np.float64),
        joint_vel_rad_s=dq,
        status="tracking",
        source="synthetic",
    )


def _pct_list(vals: list[float], probs: tuple[float, ...]) -> list[float]:
    if not vals:
        return [0.0 for _ in probs]
    arr = np.asarray(vals, dtype=np.float64)
    return [round(float(np.percentile(arr, p)), 3) for p in probs]


def run_onboard_benchmark(
    policy,
    *,
    spec=None,
    ctrl_cfg: dict | None = None,
    duration_s: float = 5.0,
    pub_hz: float = 50.0,
    udp_sub_spec: str | None = None,
    loopback_udp: bool = False,
    cpu_affinity: list[int] | None = None,
    max_policy_p99_ms: float = 10.0,
    max_policy_max_ms: float = 16.0,
    max_gc_ms: float = 5.0,
    max_loss_pct: float = 2.0,
) -> dict[str, Any]:
    """Execute in-process 50 Hz controller + policy benchmark (and optional UDP link soak) without touching hardware."""
    spec = load_robot_spec() if spec is None else spec
    base_ctrl = load_config("wbc_controller") if ctrl_cfg is None else ctrl_cfg
    bound_cfg = json.loads(json.dumps(bind_policy_controller_config(base_ctrl, policy, spec=spec)))
    bound_cfg["startup"]["check_ramp_self_collision"] = False
    bound_cfg["startup"]["ramp_stage1_min_s"] = 0.01
    bound_cfg["startup"]["ramp_to_stance_s"] = 0.02
    bound_cfg["startup"]["gain_ramp_s"] = 0.02
    bound_cfg["pose_alignment"]["enabled"] = False

    applied_cpus = apply_cpu_affinity(cpu_affinity)
    t_origin = host_now_s() - 3.0
    ctrl = G1Controller(
        policy,
        stage="dry_run",
        control="policy",
        cfg=bound_cfg,
        spec=spec,
        t_start_s=t_origin,
        mode_machine_expected=5,
    )

    sub: UdpReferenceSubscriber | None = None
    loop_pub: UdpReferencePublisher | None = None
    pub_stop = threading.Event()
    pub_thread: threading.Thread | None = None

    if udp_sub_spec and loopback_udp:
        raise ValueError("Pass at most one of udp_sub_spec and loopback_udp")

    if loopback_udp:
        sub = UdpReferenceSubscriber("onboard_bench", bind_host="127.0.0.1", port=0, background_rx=True)
        loop_pub = UdpReferencePublisher("onboard_bench", host="127.0.0.1", port=sub.port)

        def _pub_worker() -> None:
            dt = 1.0 / max(1.0, float(pub_hz))
            t_next = host_now_s()
            seq = 0
            t0 = t_next
            while not pub_stop.is_set():
                now = host_now_s()
                if now < t_next:
                    time.sleep(max(0.0, t_next - now))
                    continue
                t_cap = host_now_s() - t0
                try:
                    loop_pub.publish(_synthetic_reference(spec, seq, t_cap))
                except Exception:
                    break
                seq += 1
                t_next += dt
                if t_next < host_now_s() - dt:
                    t_next = host_now_s() + dt

        pub_thread = threading.Thread(target=_pub_worker, name="bench_udp_pub", daemon=True)
        pub_thread.start()
        # Wait briefly for first loopback packet
        deadline = host_now_s() + 1.0
        while sub.latest() is None and host_now_s() < deadline:
            time.sleep(0.005)
    elif udp_sub_spec:
        ep = parse_bus_spec(udp_sub_spec, role="subscriber")
        if ep.kind != "udp":
            raise ValueError(f"--udp-sub expects a 'udp://...' URI, got {udp_sub_spec!r}")
        opened = open_reference_subscriber(udp_sub_spec, validate=True)
        assert isinstance(opened, UdpReferenceSubscriber)
        sub = opened

    gc_ms: list[float] = []
    gc_t0: list[float] = []

    def _gc_cb(phase: str, _info: dict) -> None:
        if phase == "start":
            gc_t0.append(time.perf_counter())
        elif gc_t0:
            gc_ms.append(1e3 * (time.perf_counter() - gc_t0.pop()))

    policy_ms: list[float] = []
    tick_late_ms: list[float] = []
    cmd_us: list[float] = []
    ref_age_ms: list[float] = []

    gc.collect()
    gc.freeze()
    frozen_objs = gc.get_freeze_count()
    gc.callbacks.append(_gc_cb)

    t_start = host_now_s()
    try:
        # Advance WAIT_STATE -> RAMP -> STANCE in the past [t_origin .. t_start) so real-time ticks stay monotonic
        ts = t_origin
        for _ in range(50):
            ts += 0.05
            ctrl.command_tick(_synthetic_state(spec, ts), ts)
            if ctrl.phase == "STANCE":
                break
        ts0 = host_now_s()
        init_ref = sub.latest() if sub is not None else _synthetic_reference(spec, 0, 0.0)
        if init_ref is not None and math.isnan(init_ref.t_host_publish_s):
            init_ref.t_host_publish_s = ts0
        ctrl.policy_tick(_synthetic_state(spec, ts0), init_ref, ts0)
        ctrl.request_engage()

        dt_pol = float(getattr(policy, "control_dt_s", 0.02))
        n_ticks = max(5, int(round(float(duration_s) / dt_pol)))
        t_next = host_now_s() + dt_pol
        seq_syn = 1

        for _ in range(n_ticks):
            while True:
                now = host_now_s()
                rem = t_next - now
                if rem <= 0.0:
                    break
                if rem > 0.0005:
                    time.sleep(rem - 0.0003)
            t_tick = host_now_s()
            tick_late_ms.append(1e3 * (t_tick - t_next))
            st = _synthetic_state(spec, t_tick)

            if sub is not None:
                ref = sub.latest()
            else:
                ref = _synthetic_reference(spec, seq_syn, t_tick - t_start)
                ref.t_host_publish_s = t_tick - 0.002
                seq_syn += 1

            t0 = time.perf_counter()
            diag = ctrl.policy_tick(st, ref, t_tick)
            t1 = time.perf_counter()
            policy_ms.append(1e3 * (t1 - t0))
            if "ref_age_ms" in diag and math.isfinite(diag["ref_age_ms"]):
                ref_age_ms.append(float(diag["ref_age_ms"]))

            tc0 = time.perf_counter()
            ctrl.command_tick(st, t_tick + 1e-5)
            tc1 = time.perf_counter()
            cmd_us.append(1e6 * (tc1 - tc0))

            t_next += dt_pol
            if t_next < host_now_s() - dt_pol:
                t_next = host_now_s() + dt_pol
    finally:
        pub_stop.set()
        if pub_thread is not None:
            pub_thread.join(timeout=0.5)
        if loop_pub is not None:
            loop_pub.close()
        try:
            gc.callbacks.remove(_gc_cb)
        except ValueError:
            pass
        gc.unfreeze()
        udp_stats = sub.stats() if sub is not None else None
        if sub is not None:
            sub.close()

    pol_pct = _pct_list(policy_ms, (50.0, 99.0, 99.9, 100.0))
    late_pct = _pct_list(tick_late_ms, (50.0, 99.0, 100.0))
    gc_max = max(gc_ms) if gc_ms else 0.0
    c_stats = ctrl.stats()

    reasons: list[str] = []
    if pol_pct[1] > max_policy_p99_ms:
        reasons.append(f"policy_p99_ms {pol_pct[1]:.2f} > {max_policy_p99_ms:.2f}")
    if pol_pct[3] > max_policy_max_ms:
        reasons.append(f"policy_max_ms {pol_pct[3]:.2f} > {max_policy_max_ms:.2f}")
    if gc_max > max_gc_ms:
        reasons.append(f"gc_max_ms {gc_max:.2f} > {max_gc_ms:.2f}")

    loss_pct = 0.0
    if udp_stats is not None:
        acc = int(udp_stats["packets_accepted"])
        miss = int(udp_stats["missing_packets"])
        total_est = acc + miss
        loss_pct = (100.0 * miss / total_est) if total_est > 0 else 100.0
        if acc == 0:
            reasons.append("udp_no_packets_received")
        elif loss_pct > max_loss_pct:
            reasons.append(f"udp_loss_pct {loss_pct:.2f}% > {max_loss_pct:.2f}%")
        if udp_stats["in_conflict"] or int(udp_stats["competing_packets"]) > 0:
            reasons.append("udp_competing_publishers_detected")
        stale_ticks = int(c_stats["ref_invalid_ticks"].get("stale", 0))
        if stale_ticks > 0:
            reasons.append(f"reference_stale_ticks={stale_ticks}")

    return {
        "verdict": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
        "policy": getattr(policy, "name", type(policy).__name__),
        "inference_backend": getattr(policy, "inference_backend", "cpu"),
        "cpu_affinity": applied_cpus,
        "ticks": len(policy_ms),
        "duration_s": round(float(duration_s), 2),
        "policy_ms_p50_p99_p999_max": pol_pct,
        "tick_late_ms_p50_p99_max": late_pct,
        "command_tick_us_p50_p99_max": _pct_list(cmd_us, (50.0, 99.0, 100.0)),
        "gc_frozen_objects": frozen_objs,
        "gc_count": len(gc_ms),
        "gc_max_ms": round(gc_max, 3),
        "reference_age_ms_p50_p99_max": _pct_list(ref_age_ms, (50.0, 99.0, 100.0)),
        "ref_valid_ticks": c_stats["ref_valid_ticks"],
        "ref_invalid_ticks": c_stats["ref_invalid_ticks"],
        "udp_loss_pct": round(loss_pct, 3) if udp_stats is not None else None,
        "udp_stats": udp_stats,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m g1_teleop.tools.onboard_bench",
                                 description="Pre-flight G1 onboard policy + Wi-Fi UDP reference benchmark (no hardware touch)")
    ap.add_argument("--policy", choices=POLICY_NAMES, default="twist2")
    ap.add_argument("--policy-backend", choices=("cpu", "cuda", "tensorrt"), default=None)
    ap.add_argument("--policy-threads", type=int, default=2)
    ap.add_argument("--preview-s", type=float, default=None)
    ap.add_argument("--gains-variant", default=None)
    ap.add_argument("--duration-s", type=float, default=5.0)
    ap.add_argument("--pub-hz", type=float, default=50.0, help="synthetic publisher rate for --loopback-udp (Hz)")
    ap.add_argument("--loopback-udp", action="store_true", help="exercise full UDP bus framing + clock mapper on 127.0.0.1")
    ap.add_argument("--udp-sub", default=None, help="listen to live Wi-Fi UDP stream, e.g. udp://0.0.0.0:28765")
    ap.add_argument("--cpu-affinity", default=None, help="optional comma-separated CPU core IDs (e.g. 2,3,4,5)")
    ap.add_argument("--max-policy-p99-ms", type=float, default=10.0)
    ap.add_argument("--max-policy-max-ms", type=float, default=16.0)
    ap.add_argument("--max-gc-ms", type=float, default=5.0)
    ap.add_argument("--max-loss-pct", type=float, default=2.0)
    ap.add_argument("--out", default=None, help="optional JSON output file path")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cpus = parse_cpu_affinity_arg(args.cpu_affinity)
        policy = _load_policy(
            args.policy,
            target="onboard",
            gains_variant=args.gains_variant,
            threads=int(args.policy_threads),
            preview_s=args.preview_s,
            backend=args.policy_backend,
        )
        report = run_onboard_benchmark(
            policy,
            duration_s=float(args.duration_s),
            pub_hz=float(args.pub_hz),
            udp_sub_spec=args.udp_sub,
            loopback_udp=bool(args.loopback_udp),
            cpu_affinity=cpus,
            max_policy_p99_ms=float(args.max_policy_p99_ms),
            max_policy_max_ms=float(args.max_policy_max_ms),
            max_gc_ms=float(args.max_gc_ms),
            max_loss_pct=float(args.max_loss_pct),
        )
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = REPO_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
