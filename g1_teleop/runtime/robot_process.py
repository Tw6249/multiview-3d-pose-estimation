"""Robot-side process runner and read-only probe for g1_teleop (Process 2, Python 3.10+ compatible).

Drives G1Controller (500 Hz command_tick + 50 Hz policy_tick) over a RobotTransport (UnitreeSdk2Transport on hardware
or simulator; mockable in tests) and ShmReferenceSubscriber (reference bus). No cv2 / torch / mink imports so it runs
cleanly inside outputs/g1_robot/runtime/bin/python.

Input   RobotTransport, optional ShmReferenceSubscriber, WholeBodyPolicy (default TWIST2 50 Hz), stage
        ('dry_run' | 'zero_gain' | 'hang' | 'ground'), control ('policy' | 'pd_reference'), configs real_robot +
        wbc_controller + robot_g1_29dof.
Output  Probe report JSON (robot_probe) and controller run summary JSON + optional JSONL step log (RobotLoopRunner).
        JSONL step log: one row every 10 command cycles (50 Hz, written by the 500 Hz command loop): t_s, t_host_s,
        phase, tilt_deg, q, tau, q_cmd, kp_mean, q_ref (smpl_ref with an SMPL reference), and (2026-11-17) timing: pol_n = policy ticks since the
        previous row; of the newest one pol_t_host_s (tick start), ref_seq / ref_t_capture_s (camera PTP clock) /
        ref_t_pub_s (host) / ref_status of the newest bus reference it read, ref_age_ms, ref_valid, fallback; over
        those ticks pol_ms_max (inference) and pol_late_ms_max (tick start after schedule); since the previous row
        cyc_dev_ms_max (command cycle lateness), state_age_ms_max (LowState age), gc_n / gc_ms_max / gc_gen_max
        (Python garbage collections, any thread); late_resync (cumulative). ref_seq joins the vision log.npz seq;
        both processes use host CLOCK_MONOTONIC. The summary adds policy_tick_late_ms_p50_p99_max, gc_count,
        gc_ms_p50_p99_max and timing_spikes (events above configs/real_robot.json runner.timing_log thresholds).
Units / Frame / Time base:
        rad, rad/s, N m, deg C, s; SDK 29-DoF joint order; host CLOCK_MONOTONIC seconds (time.perf_counter) shared with
        vision_process and shm_seqlock.
Failure behaviour:
        Hardware target ('robot') requires G1T_HARDWARE=1 unless explicitly bypassed by test injection. Invalid stage /
        control pairs, rate mismatches (policy_hz != 1 / policy.control_dt_s), or unsafe --release-mode calls fail before
        sending powered commands. Any runtime fault latches G1Controller DAMPING and writes final damping frames on exit.
        Ctrl+C (SIGINT), a hung-up terminal (SIGHUP: tmux window / server killed, SSH session lost without tmux) and
        SIGTERM all latch DAMPING ("keyboard_interrupt" / "signal_SIGHUP" / "signal_SIGTERM") and send the final damping
        frame before the process exits; a repeated SIGHUP / SIGTERM during that exit path is ignored. SIGKILL cannot be
        handled: LowCmd then simply stops (what the motors do then is not verified on hardware).
Verification:
        g1_teleop/tests/test_robot_runner.py (runs in both local_cpu Py3.11 and g1_robot Py3.10 runtimes).
"""
from __future__ import annotations

from dataclasses import replace
from collections import deque
import gc
import json
import math
import os
from pathlib import Path
import queue
import select
import signal
import sys
import threading
import time
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from ..config import REPO_ROOT, load_config
from ..contracts.messages import MotorCommand, RobotReference, RobotState
from ..wbc_deploy.safety import (
    POWERED_STAGES,
    check_stage_control,
    diagnose_startup_readiness,
    state_fault,
    state_fault_detail,
    tilt_deg,
    validate_release_mode_safety,
)

HARDWARE_ENV_VAR = "G1T_HARDWARE"
TERMINATION_SIGNALS = (signal.SIGHUP, signal.SIGTERM)


class TerminationSignal(KeyboardInterrupt):
    """SIGHUP / SIGTERM delivered to the runner's main thread; handled exactly like Ctrl+C (latched DAMPING + final
    damping frame). Before 2026-11-16 these signals used Python's default action: the process died without the final
    damping frame (e.g. when the terminal hosting the controller was closed)."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.reason = f"signal_{signal.Signals(signum).name}"


def _install_termination_handlers() -> dict[int, Any] | None:
    """Route SIGHUP / SIGTERM to TerminationSignal; returns the previous handlers (None off the main thread, where
    Python cannot install signal handlers)."""
    if threading.current_thread() is not threading.main_thread():
        return None

    fired: list[int] = []

    def _raise(signum, _frame):
        if fired:                  # only the first one: a second hang-up must not abort the damping exit path
            return
        fired.append(signum)
        raise TerminationSignal(signum)

    return {s: signal.signal(s, _raise) for s in TERMINATION_SIGNALS}


@runtime_checkable
class RobotTransport(Protocol):
    @property
    def read_only(self) -> bool: ...

    def latest_state(self) -> RobotState | None: ...

    def latest_meta(self) -> dict[str, Any]: ...

    def write_command(self, cmd: MotorCommand, *, mode_pr: int, mode_machine: int) -> bool: ...

    def check_motion_mode(self) -> tuple[int, str]: ...

    def release_motion_mode(self) -> int: ...

    def stats(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


@runtime_checkable
class ReferenceBusReader(Protocol):
    def latest(self) -> RobotReference | None: ...

    def close(self) -> None: ...


HARDWARE_TARGETS = ("robot", "onboard")


def require_hardware_env(target: str, env_var: str = HARDWARE_ENV_VAR) -> None:
    """Refuse to open real robot DDS channels unless the operator explicitly set G1T_HARDWARE=1."""
    if target in HARDWARE_TARGETS and os.environ.get(env_var) != "1":
        raise PermissionError(
            f"--target {target} touches live Unitree DDS hardware and is refused unless {env_var}=1 is set."
        )


def apply_cpu_affinity(cpus: list[int] | tuple[int, ...] | None) -> list[int] | None:
    """Pin current process to selected CPU cores (P-cores [2,4,6,7] on workstation); returns applied list or None."""
    if not cpus:
        return None
    req = [int(c) for c in cpus]
    if not hasattr(os, "sched_setaffinity"):
        return None
    try:
        os.sched_setaffinity(0, set(req))
        return sorted(os.sched_getaffinity(0))
    except OSError:
        return None


def _percentiles_ms(values: list[float], probs: tuple[float, ...]) -> list[float]:
    if not values:
        return [0.0 for _ in probs]
    arr = np.asarray(values, dtype=np.float64)
    return [round(float(np.percentile(arr, p)), 3) for p in probs]


def _summary_mean_p99_p999_max(values: list[float]) -> list[float]:
    if not values:
        return [0.0, 0.0, 0.0, 0.0]
    arr = np.asarray(values, dtype=np.float64)
    return [
        round(float(np.mean(arr)), 4),
        round(float(np.percentile(arr, 99.0)), 3),
        round(float(np.percentile(arr, 99.9)), 3),
        round(float(np.max(arr)), 3),
    ]


def _summary_p50_p99_max(values: list[float]) -> list[float]:
    if not values:
        return [0.0, 0.0, 0.0]
    arr = np.asarray(values, dtype=np.float64)
    return [
        round(float(np.percentile(arr, 50.0)), 3),
        round(float(np.percentile(arr, 99.0)), 3),
        round(float(np.max(arr)), 3),
    ]


def _int_or_none(v: Any) -> int | None:
    try:
        return None if v is None else int(v)
    except (TypeError, ValueError):
        return None


def _float_or_none(v: Any, ndigits: int) -> float | None:
    """Finite float rounded for the JSONL log; None for missing / non-finite (json.dumps would write NaN)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, ndigits) if math.isfinite(f) else None


def run_probe(
    transport: RobotTransport,
    *,
    spec,
    ctrl_cfg: dict,
    duration_s: float = 2.0,
    check_collision: bool = True,
    now_fn: Callable[[], float] = time.perf_counter,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Collect read-only telemetry over `duration_s` and compute startup readiness diagnostics."""
    t0 = float(now_fn())
    t_end = t0 + max(0.05, float(duration_s))
    buttons_seen: set[str] = set()
    last_tick = -1
    max_dq_seen = 0.0
    max_tau_seen = 0.0
    max_temp_seen = -math.inf
    latest: RobotState | None = None
    latest_meta: dict[str, Any] = {}

    while True:
        now = float(now_fn())
        st = transport.latest_state()
        if st is not None:
            latest = st
            latest_meta = transport.latest_meta()
            buttons_seen.update(st.buttons)
            if st.tick != last_tick:
                last_tick = st.tick
                max_dq_seen = max(max_dq_seen, float(np.max(np.abs(st.dq))))
                if st.tau_est is not None and np.all(np.isfinite(st.tau_est)):
                    max_tau_seen = max(max_tau_seen, float(np.max(np.abs(st.tau_est))))
                if st.motor_temp_c is not None and np.all(np.isfinite(st.motor_temp_c)):
                    max_temp_seen = max(max_temp_seen, float(np.max(st.motor_temp_c)))
        if now >= t_end:
            break
        sleep_fn(min(0.002, max(0.0, t_end - now)))

    elapsed = max(1e-6, float(now_fn()) - t0)
    t_stats = transport.stats()
    n_rx = int(t_stats.get("lowstate_received", 0))
    ms_code, ms_name = transport.check_motion_mode()

    report: dict[str, Any] = {
        "target": t_stats.get("target"),
        "domain_id": t_stats.get("domain_id"),
        "dds_interface": t_stats.get("interface"),
        "dds_address": t_stats.get("address"),
        "duration_s": round(float(duration_s), 3),
        "lowstate_received": n_rx,
        "lowstate_hz": round(n_rx / elapsed, 2),
        "lowstate_crc_bad": int(t_stats.get("lowstate_crc_bad", 0)),
        "motion_switcher": {"code": int(ms_code), "name": ms_name},
        "buttons_observed": sorted(buttons_seen),
        "latest_state": None,
        "startup_readiness": {"ready_for_powered_ramp": False, "fault": "no_lowstate"},
    }

    if latest is not None:
        margin_lo = float(np.min(latest.q - spec.lower))
        margin_hi = float(np.min(spec.upper - latest.q))
        err_joints = []
        if latest.motor_error is not None:
            for i, name in enumerate(spec.joint_names):
                val = float(latest.motor_error[i])
                if not math.isfinite(val) or val != 0.0:
                    err_joints.append({"index": i, "joint": name, "motorstate": val})

        cur_dq = float(np.max(np.abs(latest.dq)))
        cur_tau = 0.0 if latest.tau_est is None else float(np.max(np.abs(latest.tau_est)))
        cur_temp = None if latest.motor_temp_c is None else float(np.max(latest.motor_temp_c))
        report["latest_state"] = {
            "mode_machine": int(latest.mode_machine),
            "mode_pr": int(latest_meta.get("mode_pr", 0)),
            "version": latest_meta.get("version", [0, 0]),
            "tick": int(latest.tick),
            "quat_wxyz": [round(float(x), 5) for x in latest.quat_wxyz],
            "tilt_deg": round(tilt_deg(latest.quat_wxyz), 2),
            "q_rad": [round(float(x), 4) for x in latest.q],
            "max_abs_dq_rad_s": round(max(cur_dq, max_dq_seen), 4),
            "max_abs_tau_est_nm": round(max(cur_tau, max_tau_seen), 4),
            "max_motor_temp_c": round(max_temp_seen if math.isfinite(max_temp_seen) else (cur_temp or 0.0), 1),
            "motor_error_joints": err_joints,
            "min_joint_limit_margin_rad": round(min(margin_lo, margin_hi), 4),
        }

        startup_fault, plan, detail = diagnose_startup_readiness(
            latest.q, latest.dq, spec.default_stance, spec.lower, spec.upper,
            ctrl_cfg["startup"], joint_names=spec.joint_names, check_collision=check_collision,
        )
        # Also run runtime state checks using hang tilt/speed bounds as advisory
        state_err = None
        if err_joints:
            state_err = "motor_driver_fault"
        elif not math.isfinite(tilt_deg(latest.quat_wxyz)) or tilt_deg(latest.quat_wxyz) > float(
            ctrl_cfg["safety"]["max_tilt_deg"].get("hang", 25.0)
        ):
            state_err = "tilt_exceeded"
        fault = state_err or startup_fault
        report["startup_readiness"] = {
            "ready_for_powered_ramp": fault is None,
            "fault": fault,
            **detail,
        }
    return report


def write_robot_binding(
    config_path: Path,
    probe_report: dict[str, Any],
    *,
    serial_number: str | None = None,
    independent_stop: str | None = None,
    min_frames: int = 100,
) -> dict[str, Any]:
    """Validate probe report and update g1_teleop/configs/real_robot.json::robot_binding atomically."""
    rx = int(probe_report.get("lowstate_received", 0))
    crc_bad = int(probe_report.get("lowstate_crc_bad", -1))
    latest = probe_report.get("latest_state")
    if rx < min_frames:
        raise RuntimeError(f"Probe only received {rx} LowState frames (require >= {min_frames}) before binding.")
    if crc_bad != 0:
        raise RuntimeError(f"Probe observed {crc_bad} bad-CRC LowState frames; refusing to write binding.")
    if not isinstance(latest, dict):
        raise RuntimeError("Probe report has no latest_state.")

    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    binding = data.setdefault("robot_binding", {})
    binding["mode_machine_expected"] = int(latest["mode_machine"])
    binding["mode_pr"] = int(latest.get("mode_pr", 0))
    binding["firmware_version"] = [int(v) for v in latest.get("version", [0, 0])]
    if serial_number is not None:
        binding["serial_number"] = str(serial_number)
    if independent_stop is not None:
        binding["independent_stop"] = str(independent_stop)

    tmp = Path(config_path).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, config_path)
    return dict(binding)


def _start_stdin_listener(cmd_queue: "queue.Queue[str]", stop_event: threading.Event) -> threading.Thread | None:
    """Read operator lines ('yes', 'e', 'x', 'q', 'd') without blocking; active on TTYs (a terminal or the task's tmux window)."""
    try:
        fd = sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):
        return None
    if not os.isatty(fd):
        return None

    def _worker() -> None:
        buf = ""
        while not stop_event.is_set():
            try:
                r, _, _ = select.select([fd], [], [], 0.1)
            except (OSError, ValueError):
                break
            if not r:
                continue
            try:
                chunk = os.read(fd, 256)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk.decode("utf-8", errors="replace")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                cmd = line.strip().lower()
                if cmd:
                    cmd_queue.put(cmd)

    t = threading.Thread(target=_worker, name="g1_operator_stdin", daemon=True)
    t.start()
    return t


def _format_startup_collision_hint(detail: dict | None) -> str:
    """Short Chinese operator hint when startup self-collision check flags contacts or path clipping."""
    col = (detail or {}).get("ramp_collision") or {}
    pairs = [tuple(x.get("pair", ())) for x in (col.get("initial_contacts") or []) + (col.get("violations") or [])]
    pair_txt = "、".join(f"{a}↔{b}" for a, b in pairs[:3] if len(a) and len(b))
    where = f"（涉及 {pair_txt}）" if pair_txt else ""
    return (f"[run_robot] 提示：上电前自碰撞预检未通过{where}；请不上力并在上电前保持双臂/手腕略微外展离开躯干与髋部"
            "（肘部尽量微伸直）后再重试。")


class RobotLoopRunner:
    """Real-time dual-rate runner binding G1Controller, ShmReferenceSubscriber, and RobotTransport."""

    def __init__(
        self,
        controller,
        transport: RobotTransport,
        *,
        ref_subscriber: ReferenceBusReader | None = None,
        ctrl_cfg: dict,
        real_cfg: dict,
        policy_threads: int = 2,
        mode_pr: int = 0,
        release_mode: bool = False,
        auto_confirm: bool = False,
        duration_s: float | None = None,
        wait_state_timeout_s: float | None = None,
        log_path: str | Path | None = None,
        operator_queue: "queue.Queue[str] | None" = None,
        now_fn: Callable[[], float] = time.perf_counter,
        sleep_fn: Callable[[float], None] = time.sleep,
        cpu_affinity: list[int] | None = None,
        replay_trigger_fn: Callable[[], bool] | None = None,
        replay_auto_play: bool = False,
    ) -> None:
        self.ctrl = controller
        self.transport = transport
        self.ref_sub = ref_subscriber
        self.ctrl_cfg = ctrl_cfg
        self.real_cfg = real_cfg
        self.stage = str(controller.stage)
        self.control = str(controller.control)
        self.policy_threads = int(policy_threads)
        self.mode_pr = int(mode_pr)
        self.release_mode = bool(release_mode)
        self.auto_confirm = bool(auto_confirm)
        self.duration_s = None if duration_s is None or float(duration_s) <= 0.0 else float(duration_s)
        self.wait_state_timeout_s = float(
            real_cfg.get("runner", {}).get("wait_state_timeout_s", 10.0)
            if wait_state_timeout_s is None else wait_state_timeout_s
        )
        self.log_path = None if log_path is None else Path(log_path)
        self._op_queue: queue.Queue[str] = operator_queue if operator_queue is not None else queue.Queue()
        self._now = now_fn
        self._sleep = sleep_fn
        self._cpu_affinity = cpu_affinity
        self._replay_trigger_fn = replay_trigger_fn
        self._replay_auto_play = bool(replay_auto_play)
        self._replay_triggered = False

        check_stage_control(self.stage, self.control, ctrl_cfg["safety"])
        self.command_hz = float(ctrl_cfg["rates"]["command_hz"])
        self.policy_hz = float(ctrl_cfg["rates"]["policy_hz"])
        policy_dt = float(getattr(controller.policy, "control_dt_s", 1.0 / self.policy_hz))
        if self.control == "policy" and abs((1.0 / self.policy_hz) - policy_dt) > 1e-4:
            raise ValueError(
                f"Controller policy_hz={self.policy_hz} (dt={1.0 / self.policy_hz:.4f}s) != "
                f"policy.control_dt_s={policy_dt:.4f}s (TWIST2 fails if run at another rate)."
            )

        self._stop_event = threading.Event()
        self._policy_err: str | None = None
        self._policy_ms: list[float] = []
        self._precheck: dict | None = None
        self._ref_age_ms: list[float] = []
        self._cycle_dev_ms: list[float] = []
        self._state_age_ms: list[float] = []
        self._tilt_deg: list[float] = []
        self._late_resync = 0
        self._max_temp_c = 0.0
        self._max_tau_nm = 0.0
        self._q_presses = 0
        self._errors: list[str] = []
        # 2026-11-17 per-tick timing log (module docstring "JSONL step log"); logging only, never changes control.
        tl = dict(real_cfg.get("runner", {}).get("timing_log", {}) or {})
        self._spike_thr = {k: float(tl.get(k, d)) for k, d in (
            ("spike_policy_ms", 10.0), ("spike_policy_late_ms", 5.0), ("spike_cycle_dev_ms", 5.0),
            ("spike_state_age_ms", 10.0), ("spike_gc_ms", 5.0))}
        self._max_spikes = int(tl.get("max_spike_events", 1000))
        self._spikes: list[dict[str, Any]] = []
        self._spikes_dropped = 0
        self._policy_late_ms: list[float] = []
        self._pol_recs: deque = deque(maxlen=64)       # policy thread -> command loop (deque append/popleft are atomic)
        self._gc_events: deque = deque(maxlen=256)     # gc callback -> command loop: (host t, ms, generation, thread)
        self._gc_start: float | None = None
        self._gc_ms: list[float] = []
        self._gc_frozen: int | None = None

    def submit_command(self, cmd: str) -> None:
        """Queue an operator command ('yes', 'e', 'x', 'q', 'd') programmatically or from tests."""
        c = str(cmd).strip().lower()
        if c:
            self._op_queue.put(c)

    def _trigger_replay_once(self, source: str) -> None:
        if self._replay_trigger_fn is None:
            print("[run_robot] ignored 'p' (no single-terminal replay active)", flush=True)
            return
        if self._replay_triggered:
            print("[run_robot] replay playback already started", flush=True)
            return
        if self.ctrl.phase != "TRACK":
            print(f"[run_robot] replay 'p' requires TRACK phase (current: {self.ctrl.phase}); type 'e' first",
                  flush=True)
            return
        try:
            ok = bool(self._replay_trigger_fn())
        except Exception as exc:  # noqa: BLE001
            print(f"[run_robot] replay trigger failed: {exc}", flush=True)
            return
        if ok:
            self._replay_triggered = True
            print(f"[run_robot] {source} -> replay playback triggered", flush=True)
        else:
            print(f"[run_robot] {source} -> replay trigger refused (publisher exited?)", flush=True)

    def _drain_operator_commands(self, t_s: float, *, allow_yes_only: bool = False) -> bool:
        """Process queued commands; returns True if 'yes' was seen when allow_yes_only=True."""
        got_yes = False
        while True:
            try:
                c = self._op_queue.get_nowait()
            except queue.Empty:
                break
            if c in ("d", "damp", "damping"):
                print(f"[run_robot] operator '{c}' -> DAMPING", flush=True)
                self.ctrl.request_damping("operator_damping", t_s)
                if allow_yes_only:
                    self._stop_event.set()
            elif c in ("q", "quit", "stop"):
                self._q_presses += 1
                if self._q_presses >= 2:
                    print(f"[run_robot] operator '{c}' (2nd) -> immediate DAMPING", flush=True)
                    self.ctrl.request_damping("operator_double_quit", t_s)
                    if allow_yes_only:
                        self._stop_event.set()
                else:
                    print(f"[run_robot] operator '{c}' -> SOFT_STOP (press 'q' again for immediate damping)", flush=True)
                    self.ctrl.request_safe_stop(t_s)
                    if allow_yes_only:
                        self._stop_event.set()
            elif allow_yes_only:
                if c in ("yes", "y"):
                    got_yes = True
            else:
                if c in ("e", "engage"):
                    print("[run_robot] operator 'e' -> requesting ENGAGE", flush=True)
                    self.ctrl.request_engage()
                elif c in ("x", "disengage"):
                    print("[run_robot] operator 'x' -> requesting DISENGAGE", flush=True)
                    self.ctrl.request_disengage()
                elif c in ("p", "play"):
                    self._trigger_replay_once("operator 'p'")
                else:
                    print(f"[run_robot] ignored unknown command '{c}' (valid: e, p, x, q, d)", flush=True)
        return got_yes

    def _wait_for_state_and_confirm(self) -> RobotState | None:
        t0 = float(self._now())
        first_state: RobotState | None = None
        while not self._stop_event.is_set():
            now = float(self._now())
            st = self.transport.latest_state()
            if st is not None:
                first_state = st
                break
            self._drain_operator_commands(now, allow_yes_only=True)
            if (now - t0) >= self.wait_state_timeout_s:
                self._errors.append("wait_state_timeout")
                return None
            self._sleep(0.01)

        if first_state is None or self._stop_event.is_set():
            return None

        # Validate telemetry & startup readiness before any powered confirmation or ReleaseMode
        f = state_fault(first_state, self.ctrl.limits)
        if f is not None:
            fdetail = state_fault_detail(first_state, self.ctrl.limits, self.ctrl.spec.joint_names)
            self._errors.append(f"precheck_state_fault:{f}")
            detail_msg = f": {json.dumps(fdetail, ensure_ascii=False)}" if fdetail else ""
            print(f"[run_robot] PRECHECK FAILED: {f}{detail_msg}", flush=True)
            return None

        mm_exp = getattr(self.ctrl, "mode_machine_expected", None)
        if mm_exp is not None and int(first_state.mode_machine) != int(mm_exp):
            self._errors.append(f"mode_machine_mismatch:{first_state.mode_machine}!={mm_exp}")
            print(f"[run_robot] PRECHECK FAILED: mode_machine={first_state.mode_machine} != {mm_exp}", flush=True)
            return None

        powered = self.stage in POWERED_STAGES
        spec = self.ctrl.spec
        powered_limit_advisory: dict | None = None
        if not powered and self.ctrl.limits.joint_limit_margin_per_joint is not None:
            strict_lim = replace(self.ctrl.limits, joint_limit_margin_per_joint=None)
            if state_fault(first_state, strict_lim) == "joint_outside_limits":
                powered_limit_advisory = state_fault_detail(first_state, strict_lim, spec.joint_names)
                if powered_limit_advisory is not None:
                    print(
                        f"[run_robot] PRE-POWER CHECK: status=ADVISORY (unpowered_joint_droop) stage={self.stage}: "
                        f"powered 'hang'/'ground' joint_limit_margin_rad={self.ctrl.limits.joint_limit_margin_rad} "
                        f"would refuse: {json.dumps(powered_limit_advisory, ensure_ascii=False)}",
                        flush=True,
                    )
        # 2026-11-18: dry_run runs the same ramp self-collision check as a powered start, so a pose the ground run
        # would refuse is reported before the robot is lowered (dry_run still powers nothing).
        check_collision = (powered or self.stage == "dry_run") and bool(
            self.ctrl_cfg["startup"].get("check_ramp_self_collision", True))
        st_fault, plan, detail = diagnose_startup_readiness(
            first_state.q, first_state.dq, self.ctrl.stance_q, self.ctrl.lower, self.ctrl.upper,
            self.ctrl_cfg["startup"], joint_names=spec.joint_names,
            check_collision=check_collision,
            collision_checker=getattr(self.ctrl, "_collision_checker", None),
        )
        # 2026-11-16: keep the pre-power check and the full measured pose in the stats (only the failing joints were
        # printed before, so a refused start could not be reproduced offline).
        self._precheck = {"fault": st_fault, "detail": detail,
                          "q_rad": np.round(np.asarray(first_state.q, dtype=float), 4).tolist(),
                          "dq_rad_s": np.round(np.asarray(first_state.dq, dtype=float), 4).tolist()}
        if powered_limit_advisory is not None:
            self._precheck["powered_limit_advisory"] = powered_limit_advisory
        if powered and st_fault is not None:
            self._errors.append(f"precheck_startup:{st_fault}")
            print(f"[run_robot] PRE-POWER CHECK: status=FAILED ({st_fault}): "
                  f"{json.dumps(detail, ensure_ascii=False)}", flush=True)
            if st_fault == "startup_self_collision_risk":
                print(_format_startup_collision_hint(detail), flush=True)
            return None

        ms_code, ms_name = self.transport.check_motion_mode()
        if powered and ms_name and not self.release_mode:
            # The high-level service keeps writing LowCmd: two writers fight over every motor (audible chatter,
            # 2026-11-15 gantry runs at 20:02 / 20:30 with motion_mode 'ai' and no --release-mode).
            self._errors.append(f"precheck_motion_mode_active:{ms_name}")
            how = ("rerun with --release-mode (console: 释放自带站立服务 ai)" if self.stage != "ground" else
                   "release it on the gantry first (hang stage with --release-mode), then lower the robot")
            print(f"[run_robot] PRE-POWER CHECK: status=FAILED (high_level_motion_service_active): motion_mode="
                  f"{ms_name!r}(code={ms_code}) is still running and would fight this controller; {how}. "
                  f"[提示] 自带运动服务 {ms_name} 仍在运行，与本控制器同时发指令会导致电机咔咔响/抖动，已拒绝上力。"
                  + ("请勾选「释放自带站立服务 ai」后重试。" if self.stage != "ground" else
                     "请先在吊架阶段勾选释放后再落地。"), flush=True)
            return None
        if st_fault is not None:                      # dry_run / zero_gain: nothing is powered, report only
            print(f"[run_robot] PRE-POWER CHECK: status=WOULD_FAIL ({st_fault}) stage={self.stage}: a powered start "
                  f"from this pose would be refused (nothing is powered now): "
                  f"{json.dumps(detail, ensure_ascii=False)}", flush=True)
            if st_fault == "startup_self_collision_risk":
                print(_format_startup_collision_hint(detail), flush=True)
        print(
            f"[run_robot] PRE-POWER CHECK: status={'READY' if st_fault is None else 'ADVISORY'} "
            f"stage={self.stage} control={self.control} "
            f"mode_machine={first_state.mode_machine} tilt={tilt_deg(first_state.quat_wxyz):.2f} deg "
            f"max_dev={detail['max_stance_deviation_rad']} rad motion_mode={ms_name!r}(code={ms_code}) "
            f"ramp_s={plan.total_s:.2f}",
            flush=True,
        )

        if powered and not self.auto_confirm:
            print("[run_robot] Powered stage ready. Please type 'yes' + Enter to release/ramp (or 'q'/'d' to abort):",
                  flush=True)
            confirmed = False
            while not self._stop_event.is_set() and not confirmed:
                now = float(self._now())
                confirmed = self._drain_operator_commands(now, allow_yes_only=True)
                if self._stop_event.is_set():
                    return None
                if not confirmed:
                    self._sleep(0.02)
            # Re-read newest state after operator confirmation before releasing mode or starting ramp
            latest = self.transport.latest_state()
            if latest is not None:
                first_state = latest

        if self.release_mode:
            validate_release_mode_safety(self.stage, first_state, self.ctrl_cfg["safety"])
            code = self.transport.release_motion_mode()
            if code != 0:
                raise RuntimeError(f"MotionSwitcherClient.ReleaseMode() failed with code {code}")
            print("[run_robot] Released high-level motion service cleanly.", flush=True)

        return first_state

    @staticmethod
    def _format_stance_detail(diag: dict[str, Any]) -> str:
        """Format reference-bus and alignment diagnostics into a concise single-line string."""
        parts: list[str] = []
        ref_inv = diag.get("ref_invalid")
        if ref_inv:
            parts.append(f"ref_invalid={ref_inv}")
        al = diag.get("alignment")
        if isinstance(al, dict):
            passed = bool(al.get("passed", False))
            reason = al.get("reason")
            held_s = al.get("held_s")
            worst_joint = al.get("worst_joint")
            worst_dev = al.get("worst_dev_rad")
            if passed:
                if reason == "disabled":
                    parts.append("alignment=PASSED(disabled)")
                else:
                    held_txt = f"held={float(held_s):.2f}s" if held_s is not None else "held=?"
                    parts.append(f"alignment=PASSED({held_txt})")
            else:
                detail = f"alignment=BLOCKED(reason={reason}"
                if worst_joint:
                    dev_txt = f"{float(worst_dev):.3f}rad" if worst_dev is not None else "?"
                    detail += f", worst={worst_joint}:{dev_txt}"
                if held_s is not None:
                    detail += f", held={float(held_s):.2f}s"
                detail += ")"
                parts.append(detail)
        return " ".join(parts) if parts else f"phase={diag.get('phase')}"

    def _log_policy_diag(
        self,
        diag: dict[str, Any],
        t_tick: float,
        last_stance_key: tuple[Any, ...] | None,
        last_stance_print_t: float,
    ) -> tuple[tuple[Any, ...] | None, float]:
        """Print engage rejection reasons and rate-limited STANCE readiness transitions."""
        rej = diag.get("engage_rejected")
        if rej is not None:
            detail = self._format_stance_detail(diag)
            print(f"[run_robot] engage REJECTED: reason={rej} ({detail})", flush=True)

        phase = diag.get("phase")
        if self.control != "policy" or phase != "STANCE":
            return None, last_stance_print_t

        al = diag.get("alignment") if isinstance(diag.get("alignment"), dict) else {}
        ref_inv = diag.get("ref_invalid")
        passed = bool(al.get("passed", False))
        al_reason = al.get("reason")
        key = (ref_inv, passed, al_reason)
        periodic_due = (not passed) and ((t_tick - last_stance_print_t) >= 5.0)
        if key != last_stance_key or periodic_due:
            detail = self._format_stance_detail(diag)
            hint = " — ready for 'e' to engage" if passed else ""
            print(f"[run_robot] STANCE wait: {detail}{hint}", flush=True)
            return key, t_tick
        return last_stance_key, last_stance_print_t

    def _add_spike(self, kind: str, t_host_s: float, value_ms: float, **extra: Any) -> None:
        if len(self._spikes) >= self._max_spikes:
            self._spikes_dropped += 1
            return
        ev = {"kind": kind, "t_host_s": round(float(t_host_s), 4), "ms": round(float(value_ms), 3),
              "phase": self.ctrl.phase}
        ev.update(extra)
        self._spikes.append(ev)

    def _gc_callback(self, phase: str, info: dict) -> None:
        """gc.callbacks hook: duration of every collection (runs in the collecting thread, under the GIL)."""
        if phase == "start":
            self._gc_start = time.perf_counter()
        elif self._gc_start is not None:
            ms = 1e3 * (time.perf_counter() - self._gc_start)
            self._gc_start = None
            self._gc_events.append((float(self._now()), ms, int(info.get("generation", -1)),
                                    threading.current_thread().name))

    def _policy_loop(self) -> None:
        dt_pol = 1.0 / self.policy_hz
        t_next = float(self._now())
        last_stance_key: tuple[Any, ...] | None = None
        last_stance_print_t = -1e9
        while not self._stop_event.is_set():
            now = float(self._now())
            rem = t_next - now
            if rem > 0.0:
                self._sleep(rem)
                continue
            st = self.transport.latest_state()
            ref = self.ref_sub.latest() if self.ref_sub is not None else None
            t_tick = float(self._now())
            late_ms = 1e3 * (t_tick - t_next)
            t_inf0 = time.perf_counter()
            try:
                diag = self.ctrl.policy_tick(st, ref, t_tick)
            except Exception as exc:  # noqa: BLE001
                self._policy_err = repr(exc)
                self._errors.append(f"policy_loop:{type(exc).__name__}:{exc}")
                self.ctrl.request_damping("policy_thread_exception", t_tick)
                break
            t_inf1 = time.perf_counter()
            last_stance_key, last_stance_print_t = self._log_policy_diag(
                diag, t_tick, last_stance_key, last_stance_print_t
            )
            inf_ms = 1e3 * (t_inf1 - t_inf0)
            if diag.get("phase") in ("CLUTCH", "TRACK", "STANCE", "UNCLUTCH"):
                self._policy_ms.append(inf_ms)
                self._policy_late_ms.append(late_ms)
            if "ref_age_ms" in diag and math.isfinite(diag["ref_age_ms"]):
                self._ref_age_ms.append(float(diag["ref_age_ms"]))
            self._pol_recs.append({
                "t": t_tick, "late_ms": late_ms, "ms": inf_ms,
                "ref_seq": _int_or_none(getattr(ref, "seq", None)),
                "ref_t_capture_s": _float_or_none(getattr(ref, "t_capture_s", None), 6),
                "ref_t_pub_s": _float_or_none(getattr(ref, "t_host_publish_s", None), 6),
                "ref_status": None if ref is None else str(getattr(ref, "status", None)),
                "ref_age_ms": _float_or_none(diag.get("ref_age_ms"), 3),
                "ref_valid": diag.get("ref_valid"), "fallback": diag.get("fallback"),
            })
            if inf_ms > self._spike_thr["spike_policy_ms"]:
                self._add_spike("policy_inference", t_tick, inf_ms)
            if late_ms > self._spike_thr["spike_policy_late_ms"]:
                self._add_spike("policy_tick_late", t_tick, late_ms)
            t_next += dt_pol
            if t_next < t_tick - dt_pol:
                t_next = t_tick + dt_pol

    def run(self) -> dict[str, Any]:
        prev_handlers = _install_termination_handlers()
        stdin_thread = _start_stdin_listener(self._op_queue, self._stop_event)
        log_fp = None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fp = self.log_path.open("w", encoding="utf-8")

        t_run_start = float(self._now())
        pol_thread: threading.Thread | None = None
        prev_phase = self.ctrl.phase
        deadline_stop_sent = False
        gc.callbacks.append(self._gc_callback)
        row_dev_ms = row_age_ms = 0.0                       # worst values since the last JSONL row
        row_gc: list[tuple[float, float, int, str]] = []

        try:
            ready_state = self._wait_for_state_and_confirm()
            if ready_state is None:
                self._stop_event.set()
                return self._build_stats(t_run_start)

            # 2026-11-17: everything loaded so far (policy runtime, collision model, configs: ~52k objects) lives until
            # exit; freezing it removes it from every later garbage collection. Measured in the robot GPU runtime
            # with SONIC TensorRT + controller: a full collection 2.8-4.8 ms before, ~0 ms after; on the real robot an
            # unfrozen one took 20.8 ms and stalled every thread (outputs/g1_robot/single_ground_20261117_034507).
            gc.collect()
            gc.freeze()
            self._gc_frozen = gc.get_freeze_count()
            pol_thread = threading.Thread(target=self._policy_loop, name="g1_policy_50hz", daemon=True)
            pol_thread.start()

            dt_cmd = 1.0 / self.command_hz
            t_start = float(self._now())
            t_next = t_start
            t_end = None if self.duration_s is None else (t_start + self.duration_s)
            if t_end is not None:                         # the console counts down from this line
                print(f"[run_robot] timer started: safe stop at wall {time.time() + self.duration_s:.1f} "
                      f"(--duration-s {self.duration_s:g}, counted from the start of RAMP)", flush=True)

            while not self._stop_event.is_set():
                now = float(self._now())
                rem = t_next - now
                if rem > 0.0:
                    if rem > 0.0003:
                        self._sleep(rem - 0.0002)
                    else:
                        self._sleep(0.0)
                    continue

                t_tick = float(self._now())
                dev_ms = 1e3 * (t_tick - t_next)
                self._cycle_dev_ms.append(dev_ms)
                row_dev_ms = max(row_dev_ms, dev_ms)
                if dev_ms > self._spike_thr["spike_cycle_dev_ms"]:
                    self._add_spike("command_cycle_late", t_tick, dev_ms)
                while self._gc_events:
                    ev_gc = self._gc_events.popleft()
                    self._gc_ms.append(ev_gc[1])
                    if log_fp is not None:
                        row_gc.append(ev_gc)
                    if ev_gc[1] > self._spike_thr["spike_gc_ms"]:
                        self._add_spike("gc", ev_gc[0], ev_gc[1], generation=ev_gc[2], thread=ev_gc[3])
                self._drain_operator_commands(t_tick, allow_yes_only=False)

                if t_end is not None and not deadline_stop_sent and t_tick >= t_end:
                    self.ctrl.request_safe_stop(t_tick)
                    deadline_stop_sent = True
                    # 2026-11-16: the stop at the deadline was silent and looked like a fault to the operator
                    print(f"[run_robot] --duration-s {self.duration_s:g} reached -> safe stop "
                          f"[提示] 定时停止到时间（{self.duration_s:g} s，从启动算起），正常停机，不是故障", flush=True)

                st = self.transport.latest_state()
                if st is not None:
                    age_ms = max(0.0, 1e3 * (t_tick - st.t_rx_s))
                    self._state_age_ms.append(age_ms)
                    row_age_ms = max(row_age_ms, age_ms)
                    if age_ms > self._spike_thr["spike_state_age_ms"]:
                        self._add_spike("lowstate_old", t_tick, age_ms)
                    self._tilt_deg.append(tilt_deg(st.quat_wxyz))
                    if st.motor_temp_c is not None and np.all(np.isfinite(st.motor_temp_c)):
                        self._max_temp_c = max(self._max_temp_c, float(np.max(st.motor_temp_c)))
                    if st.tau_est is not None and np.all(np.isfinite(st.tau_est)):
                        self._max_tau_nm = max(self._max_tau_nm, float(np.max(np.abs(st.tau_est))))

                cmd = self.ctrl.command_tick(st, t_tick)
                ph = self.ctrl.phase
                if ph != prev_phase:
                    print(f"[run_robot] phase {ph} (from {prev_phase}, reason={self.ctrl.damping_reason})", flush=True)
                    prev_phase = ph
                    if ph == "TRACK" and self._replay_trigger_fn is not None and not self._replay_triggered:
                        if self._replay_auto_play:
                            self._trigger_replay_once("TRACK auto-play")
                        else:
                            print("[run_robot] TRACK active — type 'p' + Enter to start replay playback (or 'x' -> 'q' to stop)",
                                  flush=True)

                if cmd is not None and self.stage != "dry_run":
                    mm = self.ctrl.mode_machine if self.ctrl.mode_machine is not None else (
                        0 if st is None else st.mode_machine
                    )
                    self.transport.write_command(cmd, mode_pr=self.mode_pr, mode_machine=int(mm))

                if log_fp is not None and (len(self._cycle_dev_ms) % 10 == 0):
                    # 2026-11-16: joint data added (rad, N m, SDK order) so tracking can be judged from the log:
                    # q = measured, q_cmd = PD target sent, q_ref = human reference after clutch / alignment (policy
                    # input), tau = estimated motor torque. Before, only phase and tilt were logged.
                    ref = getattr(self.ctrl, "_last_ref", None)
                    rec = {
                        "t_s": round(t_tick - t_start, 4),
                        "t_host_s": round(t_tick, 4),
                        "phase": ph,
                        "tilt_deg": None if st is None else round(tilt_deg(st.quat_wxyz), 2),
                        "cmd_phase": None if cmd is None else cmd.phase,
                    }
                    if st is not None:
                        rec["q"] = np.round(np.asarray(st.q, dtype=float), 4).tolist()
                        if st.tau_est is not None:
                            rec["tau"] = np.round(np.asarray(st.tau_est, dtype=float), 2).tolist()
                    if cmd is not None:
                        rec["q_cmd"] = np.round(np.asarray(cmd.q, dtype=float), 4).tolist()
                        rec["kp_mean"] = round(float(np.mean(cmd.kp)), 2)
                    if ref is not None:
                        # SMPL reference kind (2026-11-20): the body is 23 root-local SMPL joint positions (m) + 6
                        # wrist angles (contracts.smpl controller vector), logged as smpl_ref, never as q_ref
                        key = "smpl_ref" if getattr(self.ctrl, "reference_kind", "robot") == "smpl" else "q_ref"
                        rec[key] = np.round(np.asarray(ref, dtype=float)[7:], 4).tolist()
                    # 2026-11-17 timing: policy ticks since the previous row (newest one's reference identity, so
                    # this log joins the vision log.npz on seq; both use host CLOCK_MONOTONIC), worst command-cycle
                    # lateness and LowState age since the previous row, garbage collections since the previous row.
                    pols = []
                    while self._pol_recs:
                        pols.append(self._pol_recs.popleft())
                    rec["pol_n"] = len(pols)
                    if pols:
                        p = pols[-1]
                        rec["pol_t_host_s"] = round(p["t"], 4)
                        rec["pol_ms_max"] = round(max(x["ms"] for x in pols), 3)
                        rec["pol_late_ms_max"] = round(max(x["late_ms"] for x in pols), 3)
                        for k in ("ref_seq", "ref_t_capture_s", "ref_t_pub_s", "ref_status", "ref_age_ms",
                                  "ref_valid", "fallback"):
                            rec[k] = p[k]
                    rec["cyc_dev_ms_max"] = round(row_dev_ms, 3)
                    rec["state_age_ms_max"] = round(row_age_ms, 3)
                    rec["late_resync"] = int(self._late_resync)
                    rec["gc_n"] = len(row_gc)
                    if row_gc:
                        rec["gc_ms_max"] = round(max(g[1] for g in row_gc), 3)
                        rec["gc_gen_max"] = max(g[2] for g in row_gc)
                    row_dev_ms = row_age_ms = 0.0
                    row_gc = []
                    log_fp.write(json.dumps(rec) + "\n")

                if self.ctrl.is_safe_stop_done(t_tick):
                    break
                if ph == "DAMPING" and self.ctrl.damping_reason not in (None, "safe_stop"):
                    # Hold final damping frames for final_damping_s before closing cleanly
                    last_ev = self.ctrl.events[-1] if self.ctrl.events else {}
                    t_damp = float(last_ev.get("t_s", t_tick))
                    if (t_tick - t_damp) >= self.ctrl.stop_final_damping_s:
                        break

                t_next += dt_cmd
                if t_tick - t_next > 5.0 * dt_cmd:
                    self._late_resync += 1
                    self._add_spike("command_resync", t_tick, 1e3 * (t_tick - t_next))
                    t_next = t_tick + dt_cmd

        except KeyboardInterrupt as exc:                     # includes TerminationSignal (SIGHUP / SIGTERM)
            now = float(self._now())
            self.ctrl.request_damping(getattr(exc, "reason", "keyboard_interrupt"), now)
        finally:
            self._stop_event.set()
            if pol_thread is not None:
                pol_thread.join(timeout=1.0)
            try:
                gc.callbacks.remove(self._gc_callback)
            except ValueError:
                pass
            if self._gc_frozen is not None:
                gc.unfreeze()                            # back to normal for whatever runs next in this process
            if self.stage != "dry_run":
                st = self.transport.latest_state()
                if st is not None:
                    mm = self.ctrl.mode_machine if self.ctrl.mode_machine is not None else st.mode_machine
                    try:
                        self.transport.write_command(
                            self.ctrl.command_tick_damping(st),
                            mode_pr=self.mode_pr,
                            mode_machine=int(mm),
                        )
                    except Exception:
                        pass
            if log_fp is not None:
                log_fp.close()
            if prev_handlers is not None:
                for sig, h in prev_handlers.items():
                    signal.signal(sig, h)
        return self._build_stats(t_run_start)

    def _build_stats(self, t_run_start: float) -> dict[str, Any]:
        c_stats = self.ctrl.stats()
        t_stats = self.transport.stats()
        meta = self.transport.latest_meta()
        pol = self.ctrl.policy
        rc = self.ctrl_cfg.get("reference_conditioning", {})
        per_ctrl = rc.get("per_control", {}).get(self.control, {})
        bus_stats_fn = getattr(self.ref_sub, "stats", None) if self.ref_sub is not None else None
        out = {
            "backend": "sdk2",
            "target": t_stats.get("target"),
            "stage": self.stage,
            "control": self.control,
            "policy": c_stats["policy"],
            "policy_threads": self.policy_threads,
            "reference_conditioning": {
                "mode": per_ctrl.get("mode", rc.get("mode", "off")),
                "delay_s": float(per_ctrl.get("delay_s", rc.get("delay_s", 0.0))),
                "q_ema_tau_s": float(per_ctrl.get("q_ema_tau_s", rc.get("q_ema_tau_s", 0.0))),
            },
            "cpu_affinity": self._cpu_affinity,
            "dds_interface": t_stats.get("interface"),
            "dds_address": t_stats.get("address"),
            "wall_s": round(max(0.0, float(self._now()) - t_run_start), 2),
            "final_phase": c_stats["phase"],
            "damping_reason": c_stats["damping_reason"],
            "events": self.ctrl.events,
            "commands_sent": int(t_stats.get("commands_sent", 0)),
            "slew_clipped_steps": int(c_stats["slew_clipped_steps"]),
            "startup_detail": self.ctrl.startup_detail,
            "precheck": self._precheck,
            "cycle_deviation_ms_mean_p99_p999_max": _summary_mean_p99_p999_max(self._cycle_dev_ms),
            "late_resync": int(self._late_resync),
            "policy_ms_p50_p99_max": _summary_p50_p99_max(self._policy_ms),
            "policy_tick_late_ms_p50_p99_max": _summary_p50_p99_max(self._policy_late_ms),
            "gc_count": len(self._gc_ms),
            "gc_frozen_objects": self._gc_frozen,
            "gc_ms_p50_p99_max": _summary_p50_p99_max(self._gc_ms),
            "timing_log": {**self._spike_thr, "max_spike_events": self._max_spikes},
            "timing_spikes": list(self._spikes),
            "timing_spikes_dropped": int(self._spikes_dropped),
            "state_age_ms_p50_p99_max": _summary_p50_p99_max(self._state_age_ms),
            "reference_age_ms_p50_p99_max": _summary_p50_p99_max(self._ref_age_ms),
            "tilt_deg_p50_p99_max": _summary_p50_p99_max(self._tilt_deg),
            "max_motor_temp_c": round(float(self._max_temp_c), 1),
            "max_abs_tau_est_nm": round(float(self._max_tau_nm), 3),
            "errors": list(self._errors),
            "lowstate_received": int(t_stats.get("lowstate_received", 0)),
            "lowstate_crc_bad": int(t_stats.get("lowstate_crc_bad", 0)),
            "write_errors": int(t_stats.get("write_errors", 0)),
            "controller_stats": c_stats,
            "robot_info": {
                "mode_machine": meta.get("mode_machine", c_stats.get("mode_machine")),
                "mode_pr": meta.get("mode_pr", self.mode_pr),
                "version": meta.get("version", [0, 0]),
            },
            "policy_control_dt_s": float(getattr(pol, "control_dt_s", 0.02)),
        }
        if callable(bus_stats_fn):
            out["bus_stats"] = bus_stats_fn()
        return out
