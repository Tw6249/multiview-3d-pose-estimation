"""Replay a recorded vision segment (`log.npz`) directly onto the shared-memory reference bus (`g1_teleop_reference`)
for real-robot or DDS-sim experiments without running live cameras, 2D perception, or GMR retargeting.

Usage:
  # 1) Exact 30 Hz recorded reference (eliminates GPU/CPU contention & vision compute latency):
  OPENBLAS_NUM_THREADS=1 outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.replay_bus \
      --segment run12_seg2_09 --mode raw30

  # 2) Offline LERP + SLERP pre-resampled 50 Hz stream (pair with `run_robot --ref-mode off` to test zero conditioning lag):
  OPENBLAS_NUM_THREADS=1 outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.replay_bus \
      --segment run12_seg2_09 --mode slerp50

Inputs:
  - Curated segment manifest JSON (`outputs/g1_robot/sonic_valid_segments_20261116.json`, `--segment ID`) or explicit
    `--vision-dir DIR --start F0 --stop F1` (inclusive start, exclusive stop).
  - `log.npz` arrays: `packed_pub (N, 77)` or `q36_pub / dq35_pub / pub_status / t_capture_s / seq`.
Outputs:
  - Publishes `RobotReference` onto `/dev/shm/<bus>` (default `g1_teleop_reference`) with fresh `t_host_publish_s = host_now_s()`.
  - Writes replay timing stats JSON (`--stats-out` or `outputs/g1_robot/replay_bus_<tag>_<ts>.json`).
Units / Frames / Time Base:
  - World W (+X fwd, +Y left, +Z up), metres, radians, seconds; `t_host_publish_s` = host CLOCK_MONOTONIC seconds.
Safety & Failure Behavior:
  - Holds frame 0 with `dq35 = 0` continuously until triggered (default: press Enter after robot is in STANCE/TRACK),
    smoothly ramps velocity over `--ramp-vel-s`, plays the trajectory once, then holds the final frame with `dq35 = 0`
    until Ctrl+C / Enter / `--post-hold-s` so the operator can safely UNCLUTCH (`x`) and SOFT_STOP (`q`).
  - Single-writer bus lock (`PublisherExistsError` if `run_vision` is still running). Never runs on robot P-cores
    `[2, 4, 6, 7]` unless `--no-cpu-isolation` is passed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                                       # noqa: E402

from ..bus.endpoint import open_reference_publisher                                      # noqa: E402
from ..bus.interfaces import ReferencePublisher                                          # noqa: E402
from ..bus.shm_seqlock import load_bus_config                                            # noqa: E402
from ..config import load_config                                                         # noqa: E402
from ..contracts.conventions import host_now_s                                           # noqa: E402
from ..contracts.messages import (                                                       # noqa: E402
    VALID_TRACKING_STATUS,
    RobotReference,
    pack_reference,
    unpack_reference,
)
from ..runtime.vision_process import load_log                                            # noqa: E402
from ..wbc_deploy.reference_guard import blend_q36                                       # noqa: E402
from .run_vision import avoid_robot_cpus                                                 # noqa: E402
from .twist_sim_check import causal_velocities                                           # noqa: E402


DEFAULT_MANIFEST = Path("outputs/g1_robot/sonic_valid_segments_20261116.json")


def resolve_slice(
    *,
    manifest: Path | None,
    segment_id: str | None,
    vision_dir: Path | None,
    start: int | None,
    stop: int | None,
) -> tuple[Path, int, int, str]:
    """Resolve `(vision_dir, f0, f1_exclusive, tag)` from either `--segment` or `--vision-dir/--start/--stop`."""
    if segment_id is not None:
        if vision_dir is not None or start is not None or stop is not None:
            raise ValueError("Pass either --segment OR (--vision-dir, --start, --stop), not both")
        mpath = DEFAULT_MANIFEST if manifest is None else manifest
        payload = json.loads(mpath.read_text(encoding="utf-8"))
        seg = next((s for s in payload["valid_segments"] if s["segment_id"] == segment_id), None)
        if seg is None:
            known = [s["segment_id"] for s in payload["valid_segments"]]
            raise ValueError(f"Unknown segment {segment_id!r}; known: {known}")
        return Path(seg["vision_dir"]), int(seg["vision_frame_start"]), int(seg["vision_frame_end"]) + 1, segment_id

    if vision_dir is None:
        raise ValueError("Either --segment or --vision-dir is required")
    f0 = 0 if start is None else int(start)
    if f0 < 0:
        raise ValueError(f"--start must be >= 0, got {f0}")
    if stop is not None and int(stop) <= f0:
        raise ValueError(f"--stop ({stop}) must be > --start ({f0})")
    f1 = -1 if stop is None else int(stop)
    return Path(vision_dir), f0, f1, Path(vision_dir).name


def _zero_vel_reference(ref: RobotReference) -> RobotReference:
    return RobotReference(
        seq=int(ref.seq),
        t_capture_s=float(ref.t_capture_s),
        t_host_publish_s=math.nan,
        root_pos_m=ref.root_pos_m.copy(),
        root_quat_wxyz=ref.root_quat_wxyz.copy(),
        joint_pos_rad=ref.joint_pos_rad.copy(),
        root_lin_vel_m_s=np.zeros(3, dtype=np.float64),
        root_ang_vel_rad_s=np.zeros(3, dtype=np.float64),
        joint_vel_rad_s=np.zeros_like(ref.joint_vel_rad_s, dtype=np.float64),
        status=str(ref.status),
        source=str(ref.source),
    )


def build_replay_sequence(
    log: dict,
    f0: int,
    f1: int,
    *,
    mode: str = "raw30",
    rate_hz: float | None = None,
    vel_source: str = "interp",
    play_seconds: float | None = None,
) -> tuple[list[RobotReference], float, dict]:
    """Build validated `RobotReference` list `(refs, publish_rate_hz, meta)` for `raw30` or `slerp50`."""
    if mode not in ("raw30", "slerp50"):
        raise ValueError(f"mode must be 'raw30' or 'slerp50', got {mode!r}")
    if vel_source not in ("interp", "box5"):
        raise ValueError(f"vel_source must be 'interp' or 'box5', got {vel_source!r}")

    packed_all = np.asarray(log["packed_pub"], dtype=np.float64)
    n_total = packed_all.shape[0]
    if f1 < 0:
        f1 = n_total
    if not (0 <= f0 < f1 <= n_total):
        raise ValueError(f"Slice [{f0}:{f1}] out of range for log with {n_total} frames")

    raw_refs = [unpack_reference(row) for row in packed_all[f0:f1]]
    if len(raw_refs) < 2:
        raise ValueError(f"Need at least 2 frames to replay, got {len(raw_refs)}")

    t_cap = np.array([r.t_capture_s for r in raw_refs], dtype=np.float64)
    if not np.all(np.diff(t_cap) > 0.0):
        raise ValueError("t_capture_s in slice must be strictly increasing")

    if mode == "raw30":
        hz = 30.0 if rate_hz is None else float(rate_hz)
        if hz <= 0.0 or not math.isfinite(hz):
            raise ValueError(f"rate_hz must be > 0, got {hz}")
        refs = raw_refs
        if play_seconds is not None:
            t_end = t_cap[0] + float(play_seconds)
            keep = int(np.searchsorted(t_cap, t_end + 1e-9, side="right"))
            refs = refs[: max(2, keep)]
        for r in refs:
            r.t_host_publish_s = math.nan
            r.validate()
        meta = {
            "mode": mode,
            "rate_hz": hz,
            "source_frames": [f0, f0 + len(refs)],
            "n_frames": len(refs),
            "duration_s": round(float(refs[-1].t_capture_s - refs[0].t_capture_s), 3),
        }
        return refs, hz, meta

    # slerp50: uniform 50 Hz grid using LERP on xyz/joints and geodesic SLERP on root_quat_wxyz
    hz = 50.0 if rate_hz is None else float(rate_hz)
    if hz <= 0.0 or not math.isfinite(hz):
        raise ValueError(f"rate_hz must be > 0, got {hz}")
    bad_idx = [i for i, r in enumerate(raw_refs) if r.status not in VALID_TRACKING_STATUS]
    if bad_idx:
        raise ValueError(
            f"slerp50 requires all frames in slice to have tracking status; non-tracking at relative indices {bad_idx[:5]}"
        )

    q36 = np.asarray([r.to_q36() for r in raw_refs], dtype=np.float64)
    dq35 = np.asarray([r.to_dq35() for r in raw_refs], dtype=np.float64)
    t_end = t_cap[-1] if play_seconds is None else min(t_cap[-1], t_cap[0] + float(play_seconds))
    dt = 1.0 / hz
    n_out = max(2, int(math.floor((t_end - t_cap[0]) / dt + 1e-9)) + 1)
    t_grid = t_cap[0] + dt * np.arange(n_out, dtype=np.float64)
    t_grid[-1] = min(t_grid[-1], t_cap[-1])

    q_out = np.empty((n_out, q36.shape[1]), dtype=np.float64)
    dq_out = np.empty((n_out, dq35.shape[1]), dtype=np.float64)
    for j, tj in enumerate(t_grid):
        k = int(np.searchsorted(t_cap, tj, side="right")) - 1
        k = min(max(k, 0), len(t_cap) - 2)
        u = float(np.clip((tj - t_cap[k]) / max(t_cap[k + 1] - t_cap[k], 1e-9), 0.0, 1.0))
        q_out[j] = blend_q36(q36[k], q36[k + 1], u)
        dq_out[j] = (1.0 - u) * dq35[k] + u * dq35[k + 1]

    if vel_source == "box5":
        v, w, dq_j = causal_velocities(t_grid, q_out, "box5")
        dq_out = np.concatenate([v, w, dq_j], axis=1)

    seq0 = int(raw_refs[0].seq)
    src0 = str(raw_refs[0].source)
    refs = []
    for j in range(n_out):
        r = RobotReference.from_q36_dq35(
            q_out[j],
            dq_out[j],
            seq=seq0 + j,
            t_capture_s=float(t_grid[j]),
            status="tracking",
            source=src0,
            t_host_publish_s=math.nan,
        )
        r.validate()
        refs.append(r)

    meta = {
        "mode": mode,
        "vel_source": vel_source,
        "rate_hz": hz,
        "source_frames": [f0, f1],
        "n_frames": len(refs),
        "duration_s": round(float(t_grid[-1] - t_grid[0]), 3),
    }
    return refs, hz, meta


def _apply_vel_ramp(ref: RobotReference, scale: float) -> RobotReference:
    if scale >= 1.0 - 1e-9:
        return ref
    s = float(np.clip(scale, 0.0, 1.0))
    return RobotReference(
        seq=int(ref.seq),
        t_capture_s=float(ref.t_capture_s),
        t_host_publish_s=math.nan,
        root_pos_m=ref.root_pos_m.copy(),
        root_quat_wxyz=ref.root_quat_wxyz.copy(),
        joint_pos_rad=ref.joint_pos_rad.copy(),
        root_lin_vel_m_s=s * ref.root_lin_vel_m_s,
        root_ang_vel_rad_s=s * ref.root_ang_vel_rad_s,
        joint_vel_rad_s=s * ref.joint_vel_rad_s,
        status=str(ref.status),
        source=str(ref.source),
    )


def _start_trigger_listener(
    events: list[threading.Event],
    stop_ev: threading.Event,
    *,
    stop_on_eof: bool = False,
) -> threading.Thread | None:
    if sys.stdin is None or sys.stdin.closed:
        return None

    def _run() -> None:
        idx = 0
        while not stop_ev.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                return
            if line == "":
                if stop_on_eof:
                    stop_ev.set()
                return
            if idx < len(events):
                events[idx].set()
                idx += 1

    th = threading.Thread(target=_run, name="replay_bus_stdin", daemon=True)
    th.start()
    return th


def _sleep_until(target_s: float) -> bool:
    """Sleep until `host_now_s() >= target_s`; returns True if woken late (> 2 ms past target)."""
    rem = target_s - host_now_s()
    if rem > 0.0005:
        time.sleep(rem - 0.0003)
    while host_now_s() < target_s:
        pass
    return (host_now_s() - target_s) > 0.002


def run_bus_replay(
    refs: list[RobotReference],
    bus_name: str,
    *,
    rate_hz: float,
    trigger: str = "enter",
    hold_s: float | None = None,
    post_hold_s: float | None = None,
    ramp_vel_s: float = 0.5,
    quiet: bool = False,
    managed: bool = False,
) -> dict:
    """Publish `refs` on `bus_name` with pre-hold (frame 0, dq=0), triggered playback, and post-hold (last frame, dq=0)."""
    period = 1.0 / float(rate_hz)
    pre_ref = _zero_vel_reference(refs[0])
    post_ref = _zero_vel_reference(refs[-1])
    pre_ref.validate()
    post_ref.validate()

    stop_ev = threading.Event()
    start_play_ev = threading.Event()
    stop_post_ev = threading.Event()

    is_main = threading.current_thread() is threading.main_thread()
    old_sigint = signal.getsignal(signal.SIGINT) if is_main else None
    old_sigterm = signal.getsignal(signal.SIGTERM) if is_main else None

    def _on_signal(_signum, _frame):
        stop_ev.set()

    if is_main:
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)

    if trigger == "timer":
        wait_s = 1.0 if hold_s is None else float(hold_s)
        if wait_s <= 0.0:
            start_play_ev.set()
    else:
        _start_trigger_listener([start_play_ev, stop_post_ev], stop_ev, stop_on_eof=managed)

    pub_times: list[float] = []
    late_ticks = 0
    pre_ticks = 0
    play_ticks = 0
    post_ticks = 0
    t_pre_start = host_now_s()
    t_play_start = None
    t_play_end = None
    seq_counter = 0

    def _next_pub(pub: ReferencePublisher, base_ref: RobotReference, t_next: float) -> float:
        nonlocal seq_counter, late_ticks
        if _sleep_until(t_next):
            late_ticks += 1
        msg = RobotReference(
            seq=seq_counter,
            t_capture_s=float(base_ref.t_capture_s),
            t_host_publish_s=math.nan,
            root_pos_m=base_ref.root_pos_m,
            root_quat_wxyz=base_ref.root_quat_wxyz,
            joint_pos_rad=base_ref.joint_pos_rad,
            root_lin_vel_m_s=base_ref.root_lin_vel_m_s,
            root_ang_vel_rad_s=base_ref.root_ang_vel_rad_s,
            joint_vel_rad_s=base_ref.joint_vel_rad_s,
            status=base_ref.status,
            source=base_ref.source,
        )
        stamped = pub.publish(msg)
        pub_times.append(float(stamped.t_host_publish_s))
        seq_counter += 1
        t_next += period
        now = host_now_s()
        if t_next < now - period:
            t_next = now + period
        return t_next

    pub_stats: dict | None = None
    try:
        pub_ctx = open_reference_publisher(bus_name)
        if pub_ctx is None:
            raise ValueError("replay_bus cannot publish to --bus none")
        with pub_ctx as pub:
            t_next = host_now_s()

            # 1) Pre-hold phase: stationary start frame (dq=0)
            if not quiet:
                print(
                    f"[replay_bus] PRE-HOLD on '{bus_name}' @ {rate_hz:.1f} Hz "
                    f"(holding frame 0, src_seq={refs[0].seq}, dq=0).",
                    flush=True,
                )
                if trigger == "enter":
                    if managed:
                        print(
                            "[replay_bus] Managed single-terminal mode: holding frame 0 until 'p' (or auto-play) in TRACK.",
                            flush=True,
                        )
                    else:
                        print(
                            "[replay_bus] 1) Start run_robot -> confirm 'yes' -> STANCE -> press 'e' (CLUTCH -> TRACK)\n"
                            "[replay_bus] 2) Press ENTER here to start playing the trajectory...",
                            flush=True,
                        )
                else:
                    print(f"[replay_bus] Waiting {0.0 if hold_s is None else hold_s:.1f} s before playback...", flush=True)

            while not stop_ev.is_set() and not start_play_ev.is_set():
                t_next = _next_pub(pub, pre_ref, t_next)
                pre_ticks += 1
                if trigger == "timer":
                    wait_s = 1.0 if hold_s is None else float(hold_s)
                    if host_now_s() - t_pre_start >= wait_s:
                        start_play_ev.set()

            if not stop_ev.is_set():
                # 2) Playback phase
                t_play_start = host_now_s()
                if not quiet:
                    dur_s = float(refs[-1].t_capture_s - refs[0].t_capture_s)
                    print(
                        f"[replay_bus] PLAYING {len(refs)} frames ({dur_s:.2f} s) @ {rate_hz:.1f} Hz "
                        f"(t_host={t_play_start:.3f})...",
                        flush=True,
                    )
                for idx, base_ref in enumerate(refs):
                    if stop_ev.is_set():
                        break
                    if ramp_vel_s > 0.0:
                        scale = min(1.0, (idx * period) / float(ramp_vel_s))
                        ref_send = _apply_vel_ramp(base_ref, scale)
                    else:
                        ref_send = base_ref
                    t_next = _next_pub(pub, ref_send, t_next)
                    play_ticks += 1
                t_play_end = host_now_s()

            # 3) Post-hold phase: stationary end frame (dq=0)
            if not stop_ev.is_set():
                if not quiet:
                    if managed:
                        print(
                            "[replay_bus] POST-HOLD at final frame (dq=0) — ready for 'x' -> 'q' in run_robot.",
                            flush=True,
                        )
                    else:
                        print(
                            f"[replay_bus] POST-HOLD at final frame (dq=0). Press 'x' -> 'q' in run_robot, "
                            f"then Ctrl+C (or ENTER) here to close bus.",
                            flush=True,
                        )
                t_post_start = host_now_s()
                while not stop_ev.is_set() and not stop_post_ev.is_set():
                    if post_hold_s is not None and (host_now_s() - t_post_start) >= float(post_hold_s):
                        break
                    t_next = _next_pub(pub, post_ref, t_next)
                    post_ticks += 1
            if callable(getattr(pub, "stats", None)):
                pub_stats = pub.stats()
    finally:
        if is_main:
            signal.signal(signal.SIGINT, old_sigint)
            signal.signal(signal.SIGTERM, old_sigterm)

    dt_ms = np.diff(np.asarray(pub_times, dtype=np.float64)) * 1e3 if len(pub_times) > 1 else np.zeros(0)
    return {
        "bus": bus_name,
        "rate_hz": float(rate_hz),
        "pre_ticks": pre_ticks,
        "play_ticks": play_ticks,
        "post_ticks": post_ticks,
        "late_ticks": late_ticks,
        "t_play_start_host_s": t_play_start,
        "t_play_end_host_s": t_play_end,
        "dt_publish_ms_p50_p99_max": (
            [round(float(np.median(dt_ms)), 3), round(float(np.percentile(dt_ms, 99)), 3), round(float(dt_ms.max()), 3)]
            if dt_ms.size
            else None
        ),
        **({"publisher_stats": pub_stats} if pub_stats is not None else {}),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--segment", default=None, help="curated segment_id from manifest (e.g. run12_seg2_09)")
    ap.add_argument("--vision-dir", type=Path, default=None, help="explicit vision run directory containing log.npz")
    ap.add_argument("--start", type=int, default=None, help="first frame index (with --vision-dir)")
    ap.add_argument("--stop", type=int, default=None, help="exclusive stop frame index (with --vision-dir)")
    ap.add_argument("--mode", choices=("raw30", "slerp50"), default="raw30")
    ap.add_argument("--rate-hz", type=float, default=None, help="override publish rate (default 30 for raw30, 50 for slerp50)")
    ap.add_argument("--vel-source", choices=("interp", "box5"), default="interp", help="slerp50 velocity computation")
    ap.add_argument("--play-seconds", type=float, default=None, help="optional cap on playback duration (s)")
    ap.add_argument("--bus", default=None, help="shared-memory bus name (default: configs/bus.json)")
    ap.add_argument("--trigger", choices=("enter", "timer"), default="enter")
    ap.add_argument("--hold-s", type=float, default=None, help="with --trigger timer: seconds to hold frame 0 (default 1.0)")
    ap.add_argument("--post-hold-s", type=float, default=None, help="seconds to hold final frame before closing (default: until Ctrl+C/Enter)")
    ap.add_argument("--ramp-vel-s", type=float, default=0.5, help="velocity ramp-in at playback start (s, 0 = off)")
    ap.add_argument("--no-cpu-isolation", action="store_true", help="skip moving off robot cores [2,4,6,7]")
    ap.add_argument("--managed", action="store_true", help="internal: managed single-terminal child mode (exit cleanly on stdin EOF)")
    ap.add_argument("--stats-out", type=Path, default=None, help="output replay stats JSON path")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    vdir, f0, f1, tag = resolve_slice(
        manifest=args.manifest,
        segment_id=args.segment,
        vision_dir=args.vision_dir,
        start=args.start,
        stop=args.stop,
    )

    bus_cfg = load_bus_config()
    bus_name = str(args.bus or bus_cfg["default_bus_name"])

    if not args.no_cpu_isolation:
        robot_cpus = load_config("wbc_controller")["rates"].get("cpu_affinity")
        applied = avoid_robot_cpus(robot_cpus)
        if applied is not None:
            print(f"[replay_bus] CPU isolation: avoiding robot cores {list(robot_cpus)}; allowed {applied}", flush=True)

    log = load_log(vdir / "log.npz")
    refs, hz, seq_meta = build_replay_sequence(
        log,
        f0,
        f1,
        mode=args.mode,
        rate_hz=args.rate_hz,
        vel_source=args.vel_source,
        play_seconds=args.play_seconds,
    )
    print(f"[replay_bus] Loaded {tag} from {vdir}: {seq_meta}", flush=True)

    stats = run_bus_replay(
        refs,
        bus_name,
        rate_hz=hz,
        trigger=args.trigger,
        hold_s=args.hold_s,
        post_hold_s=args.post_hold_s,
        ramp_vel_s=float(args.ramp_vel_s),
        managed=bool(args.managed),
    )
    out = {"tag": tag, "vision_dir": str(vdir), **seq_meta, **stats}
    ts = time.strftime("%Y%m%d_%H%M%S")
    stats_out = args.stats_out or Path(f"outputs/g1_robot/replay_bus_{tag}_{args.mode}_{ts}.json")
    stats_out.parent.mkdir(parents=True, exist_ok=True)
    stats_out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[replay_bus] Done. Stats written to {stats_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
