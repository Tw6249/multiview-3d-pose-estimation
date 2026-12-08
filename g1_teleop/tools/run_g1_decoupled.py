"""Unitree G1 EDU upper/lower body decoupled runner CLI (LocoClient + rt/arm_sdk, Python 3.10+ compatible).

Runs G1DecoupledController at 50 Hz over Unitree SDK2:
  - Lower body: background 10 Hz `LocoClient.SetVelocity(vx, vy, wz, duration=0.45)` worker (isolated from the
    50 Hz arm loop so RPC latency never stalls arm tracking, with automatic finite-duration stop watchdog).
  - Upper body: 50 Hz `ChannelPublisher("rt/arm_sdk", LowCmd_)` with CRC32-MPEG2 and smooth cosine blend weight
    (`motor_cmd[29].q` in [0, 1]).
  - Requires Unitree's high-level `ai` motion service ACTIVE (never calls `ReleaseMode()`).

Usage:
  # Real G1 (wired, SHM bus from `teleopctl stream`):
  G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.run_g1_decoupled \
      --target robot --bus g1_teleop_reference

  # Real G1 (Wi-Fi onboard, UDP bus):
  G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m g1_teleop.tools.run_g1_decoupled \
      --target onboard --iface enP8p1s0 --bus udp://0.0.0.0:28765
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
from pathlib import Path
import queue
import signal
import sys
import threading
import time
from typing import Any

import numpy as np

from ..bus.endpoint import open_reference_subscriber
from ..config import REPO_ROOT, load_config
from ..contracts.robot_spec import load_robot_spec
from ..runtime.robot_process import (
    _install_termination_handlers,
    _start_stdin_listener,
    require_hardware_env,
)
from ..wbc_deploy.decoupled import (
    G1ArmSdkCommand,
    G1DecoupledController,
    load_decoupled_config,
)
from ..wbc_deploy.safety import tilt_deg
from ..wbc_deploy.unitree_transport import (
    DdsEndpoint,
    _DdscRawLowStateReader,
    check_network_interface,
    decode_hg_lowstate,
    decode_hg_lowstate_cdr,
    ensure_channel_factory,
    resolve_dds_endpoint,
    verify_hg_lowstate_cdr_crc,
    verify_hg_lowstate_crc,
)


def encode_arm_sdk_lowcmd(msg: Any, arm_cmd: G1ArmSdkCommand, crc_obj: Any | None = None) -> Any:
    """Populate a `unitree_hg.msg.dds_.LowCmd_` for `rt/arm_sdk` (joints 12..28 + blend weight at index 29)."""
    msg.motor_cmd[int(arm_cmd.weight_index)].q = float(arm_cmd.weight)
    for k, j_idx in enumerate(arm_cmd.joint_indices):
        mc = msg.motor_cmd[int(j_idx)]
        mc.q = float(arm_cmd.q[k])
        mc.dq = 0.0
        mc.tau = 0.0
        mc.kp = float(arm_cmd.kp[k])
        mc.kd = float(arm_cmd.kd[k])
    if crc_obj is not None:
        msg.crc = int(crc_obj.Crc(msg))
    return msg


class _AsyncLocoWorker:
    """Non-blocking background thread for `LocoClient.SetVelocity` / `StopMove` / `Damp` RPCs."""

    def __init__(self, loco_client: Any, *, rate_hz: float = 10.0, duration_s: float = 0.45) -> None:
        self._loco = loco_client
        self._period_s = 1.0 / max(1.0, float(rate_hz))
        self._duration_s = max(0.15, float(duration_s))
        self._lock = threading.Lock()
        self._desired: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._active = False
        self._stop_req = False
        self._damp_req = False
        self._stop_ev = threading.Event()
        self._wakeup = threading.Event()
        self.vel_sent = 0
        self.stop_sent = 0
        self.damp_sent = 0
        self.rpc_errors = 0
        self._thread = threading.Thread(target=self._run, name="g1_loco_rpc", daemon=True)
        self._thread.start()

    def set_velocity(self, vx: float, vy: float, wz: float, *, active: bool) -> None:
        with self._lock:
            was_active = self._active
            self._desired = (float(vx), float(vy), float(wz))
            self._active = bool(active)
            if was_active and not self._active:
                self._stop_req = True
                self._wakeup.set()

    def request_stop(self) -> None:
        with self._lock:
            self._desired = (0.0, 0.0, 0.0)
            self._active = False
            self._stop_req = True
        self._wakeup.set()

    def request_damp(self) -> None:
        with self._lock:
            self._desired = (0.0, 0.0, 0.0)
            self._active = False
            self._stop_req = True
            self._damp_req = True
        self._wakeup.set()

    def _run(self) -> None:
        last_sent_nonzero = False
        while not self._stop_ev.is_set():
            self._wakeup.wait(timeout=self._period_s)
            self._wakeup.clear()
            with self._lock:
                vx, vy, wz = self._desired
                active = self._active
                do_stop = self._stop_req
                do_damp = self._damp_req
                self._stop_req = False
                self._damp_req = False
            if self._loco is None:
                continue
            try:
                if do_damp:
                    self._loco.StopMove()
                    self.stop_sent += 1
                    self._loco.Damp()
                    self.damp_sent += 1
                    last_sent_nonzero = False
                    continue
                if do_stop:
                    self._loco.SetVelocity(0.0, 0.0, 0.0, self._duration_s)
                    self.stop_sent += 1
                    last_sent_nonzero = False
                    continue
                if active:
                    nz = abs(vx) > 1e-4 or abs(vy) > 1e-4 or abs(wz) > 1e-4
                    if nz or last_sent_nonzero:
                        self._loco.SetVelocity(vx, vy, wz, self._duration_s)
                        self.vel_sent += 1
                        last_sent_nonzero = nz
            except Exception:
                self.rpc_errors += 1

    def close(self) -> None:
        self.request_stop()
        self._stop_ev.set()
        self._wakeup.set()
        self._thread.join(timeout=1.0)
        if self._loco is not None:
            try:
                self._loco.SetVelocity(0.0, 0.0, 0.0, 0.2)
            except Exception:
                pass


class G1HighLevelTransport:
    """Unitree SDK2 transport for G1 high-level decoupled mode (`rt/lowstate` + `rt/arm_sdk` + `LocoClient`)."""

    def __init__(
        self,
        endpoint: DdsEndpoint,
        *,
        button_bits: tuple[str, ...] | list[str],
        arm_sdk_topic: str = "rt/arm_sdk",
        loco_timeout_s: float = 0.5,
        enable_loco: bool = True,
    ) -> None:
        self.endpoint = endpoint
        self.button_bits = tuple(button_bits)
        self.arm_sdk_topic = str(arm_sdk_topic)
        if endpoint.verify_network:
            check_network_interface(endpoint.interface, endpoint.address)
        ensure_channel_factory(endpoint.domain_id, endpoint.interface, endpoint.address)

        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from unitree_sdk2py.core.channel import ChannelFactory, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self._rx_lock = threading.Lock()
        self._decode_lock = threading.Lock()
        self._closed = False
        self._pending_msg: Any = None
        self._pending_t_rx = 0.0
        self._latest_state = None
        self._lowstate_received = 0
        self._lowstate_crc_bad = 0
        self._arm_cmd_sent = 0
        self._arm_write_errors = 0

        self._crc = CRC()
        self._arm_msg = unitree_hg_msg_dds__LowCmd_()
        self._arm_msg.reserve = [0, 0, 0, 0]
        self._arm_pub = ChannelPublisher(self.arm_sdk_topic, LowCmd_)
        self._arm_pub.Init()

        self._cdr_reader: _DdscRawLowStateReader | None = None
        self._sub = None
        try:
            participant = getattr(ChannelFactory(), "_ChannelFactory__participant", None)
            self._cdr_reader = _DdscRawLowStateReader(participant, endpoint.lowstate_topic, LowState_, depth=32)
        except Exception:
            self._sub = ChannelSubscriber(endpoint.lowstate_topic, LowState_)
            self._sub.Init(self._on_lowstate, 0)

        self._ms = MotionSwitcherClient()
        self._ms.SetTimeout(float(endpoint.motion_switcher_timeout_s))
        self._ms.Init()

        self.loco = None
        if enable_loco:
            self.loco = LocoClient()
            self.loco.SetTimeout(float(loco_timeout_s))
            self.loco.Init()

    def _on_lowstate(self, msg: Any) -> None:
        t_rx = time.perf_counter()
        with self._rx_lock:
            if self._closed:
                return
        if not verify_hg_lowstate_crc(msg):
            with self._rx_lock:
                self._lowstate_crc_bad += 1
            return
        with self._rx_lock:
            if self._closed:
                return
            self._pending_msg = msg
            self._pending_t_rx = t_rx
            self._lowstate_received += 1

    def latest_state(self):
        with self._decode_lock:
            if self._cdr_reader is not None:
                with self._rx_lock:
                    if self._closed:
                        return self._latest_state
                cdr, n_good, n_bad = self._cdr_reader.drain()
                t_rx = time.perf_counter()
                if n_good or n_bad:
                    with self._rx_lock:
                        self._lowstate_received += n_good
                        self._lowstate_crc_bad += n_bad
                if cdr is not None:
                    self._latest_state = decode_hg_lowstate_cdr(cdr, t_rx_s=t_rx, button_bits=self.button_bits)
                return self._latest_state
            with self._rx_lock:
                msg = self._pending_msg
                t_rx = self._pending_t_rx
                self._pending_msg = None
            if msg is not None:
                self._latest_state = decode_hg_lowstate(msg, t_rx_s=t_rx, button_bits=self.button_bits)
            return self._latest_state

    def write_arm_command(self, arm_cmd: G1ArmSdkCommand) -> bool:
        with self._rx_lock:
            if self._closed:
                return False
        encode_arm_sdk_lowcmd(self._arm_msg, arm_cmd, self._crc)
        ok = bool(self._arm_pub.Write(self._arm_msg))
        with self._rx_lock:
            if ok:
                self._arm_cmd_sent += 1
            else:
                self._arm_write_errors += 1
        return ok

    def check_motion_mode(self) -> tuple[int, str]:
        code, data = self._ms.CheckMode()
        name = str(data.get("name", "") or "") if isinstance(data, dict) else ""
        return int(code), name

    def get_fsm_id(self) -> tuple[int, int | None]:
        if self.loco is None:
            return -1, None
        code, fsm = self.loco.GetFsmId()
        return int(code), (None if fsm is None else int(fsm))

    def stats(self) -> dict[str, Any]:
        with self._rx_lock:
            return {
                "target": self.endpoint.target,
                "domain_id": self.endpoint.domain_id,
                "interface": self.endpoint.interface,
                "address": self.endpoint.address,
                "arm_sdk_topic": self.arm_sdk_topic,
                "lowstate_received": int(self._lowstate_received),
                "lowstate_crc_bad": int(self._lowstate_crc_bad),
                "arm_cmd_sent": int(self._arm_cmd_sent),
                "arm_write_errors": int(self._arm_write_errors),
            }

    def close(self) -> None:
        with self._rx_lock:
            if self._closed:
                return
            self._closed = True
        if self._cdr_reader is not None:
            try:
                self._cdr_reader.close()
            except Exception:
                pass
        if self._sub is not None:
            try:
                self._sub.Close()
            except Exception:
                pass
        try:
            self._arm_pub.Close()
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m g1_teleop.tools.run_g1_decoupled",
        description="Unitree G1 EDU upper/lower decoupled teleop (LocoClient velocity/heading + rt/arm_sdk upper body)",
    )
    ap.add_argument("--target", choices=("robot", "onboard", "sim"), default="robot")
    ap.add_argument("--bus", default=None, help="bus name or UDP URI (default: configs/bus.json default_bus_name)")
    ap.add_argument("--domain-id", type=int, default=None)
    ap.add_argument("--iface", default=None)
    ap.add_argument("--dds-address", default=None)
    ap.add_argument("--no-verify-net", action="store_true")
    ap.add_argument("--heading-mode", choices=("auto", "imu_closed_loop", "yaw_rate"), default=None)
    ap.add_argument("--linear-scale", type=float, default=None)
    ap.add_argument("--lateral-scale", type=float, default=None)
    ap.add_argument("--max-fwd", type=float, default=None)
    ap.add_argument("--max-yaw", type=float, default=None)
    ap.add_argument("--track-waist-yaw", action="store_true",
                    help="同时跟踪腰部偏航 waist_yaw（默认锁定直立 0.0，只跟踪 14 自由度双臂）")
    ap.add_argument("--skip-ai-check", action="store_true",
                    help="跳过 MotionSwitcherClient='ai' 检查（仅仿真/环回测试使用）")
    ap.add_argument("--wait-timeout-s", type=float, default=10.0)
    ap.add_argument("--duration-s", type=float, default=0.0)
    ap.add_argument("--stats-out", default=None)
    ap.add_argument("--log", default=None)
    return ap


def run_decoupled_loop(
    ctrl: G1DecoupledController,
    transport: Any,
    ref_sub: Any,
    *,
    dec_cfg: dict,
    skip_ai_check: bool = False,
    wait_timeout_s: float = 10.0,
    duration_s: float = 0.0,
    log_path: str | Path | None = None,
    op_queue: "queue.Queue[str] | None" = None,
) -> dict[str, Any]:
    """Run 50 Hz decoupled control loop with isolated background LocoClient RPC worker."""
    rate_hz = float(dec_cfg["arm_sdk"].get("rate_hz", 50.0))
    vcfg = dec_cfg["velocity"]
    scfg = dec_cfg["safety"]
    ai_name = str(scfg.get("high_level_mode_name", "ai"))
    ready_fsms = {int(x) for x in (scfg.get("ready_fsm_ids") or (500, 200))}

    q_in = op_queue if op_queue is not None else queue.Queue()
    stop_ev = None
    stdin_t = None
    if op_queue is None:
        stop_ev = threading.Event()
        stdin_t = _start_stdin_listener(q_in, stop_ev)
    prev_handlers = _install_termination_handlers()

    t_run0 = time.perf_counter()
    errors: list[str] = []
    loco_worker: _AsyncLocoWorker | None = None
    log_fp = None
    if log_path is not None:
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        log_fp = p.open("w", encoding="utf-8")

    try:
        # 1. Wait for first LowState
        t_w0 = time.perf_counter()
        st = None
        while time.perf_counter() - t_w0 < float(wait_timeout_s):
            st = transport.latest_state()
            if st is not None:
                break
            time.sleep(0.01)
        if st is None:
            errors.append("wait_state_timeout")
            print("[g1_decoupled] PRECHECK FAILED: wait_state_timeout（未收到 rt/lowstate）", flush=True)
            return _build_dec_stats(ctrl, transport, loco_worker, t_run0, errors)

        # 2. Verify high-level 'ai' mode is active (opposite of SONIC low-level RL!)
        ms_code, ms_name = (0, ai_name) if skip_ai_check else transport.check_motion_mode()
        fsm_code, fsm_id = (0, 500) if skip_ai_check else transport.get_fsm_id()
        if not skip_ai_check and bool(scfg.get("require_ai_mode", True)) and ms_name != ai_name:
            errors.append(f"precheck_ai_inactive:{ms_name}")
            print(
                f"[g1_decoupled] PRE-POWER CHECK: status=FAILED (ai_mode_inactive): motion_mode={ms_name!r}(code={ms_code}). "
                f"G1 上下身解耦模式需要自带运动服务 '{ai_name}' 处于运行状态；请先执行 `teleopctl home --mode ai` 恢复站立。",
                flush=True,
            )
            return _build_dec_stats(ctrl, transport, loco_worker, t_run0, errors)

        if not skip_ai_check and fsm_id is not None and fsm_id not in ready_fsms:
            print(
                f"[g1_decoupled] WARNING: 当前 G1 FSM={fsm_id}（期望站立行走就绪 500）。"
                "请先用 `teleopctl home --mode ai` 或遥控器让机器人进入平衡站立，再按 e 开始跟随。",
                flush=True,
            )

        print(
            f"[g1_decoupled] PRE-POWER CHECK: status=READY mode=decoupled motion_mode={ms_name!r}(code={ms_code}) "
            f"fsm={fsm_id}(code={fsm_code}) tilt={tilt_deg(st.quat_wxyz):.2f} deg "
            f"heading={ctrl.vel_cfg.heading_mode} waist_yaw={ctrl.track_waist_yaw}",
            flush=True,
        )
        print(
            "[g1_decoupled] 已进入安全待机（STANDBY，不接管双臂也不移动底盘）。\n"
            "[g1_decoupled] 按键：e 开始解耦跟随 · x 暂停退回待机 · s 查看状态 · q 柔和退回并退出 · d 立即停走放手 · damp 阻尼",
            flush=True,
        )

        loco_worker = _AsyncLocoWorker(
            getattr(transport, "loco", None),
            rate_hz=float(vcfg.get("loco_cmd_hz", 10.0)),
            duration_s=float(vcfg.get("loco_cmd_duration_s", 0.45)),
        )

        dt = 1.0 / max(1.0, rate_hz)
        t_start = time.perf_counter()
        t_next = t_start
        t_end = None if float(duration_s) <= 0.0 else (t_start + float(duration_s))
        prev_phase = ctrl.phase
        last_print_t = t_start

        while True:
            now = time.perf_counter()
            rem = t_next - now
            if rem > 0.0:
                time.sleep(rem)
                continue
            t_tick = time.perf_counter()

            # Operator keys
            while True:
                try:
                    c = q_in.get_nowait().strip().lower()
                except queue.Empty:
                    break
                if c in ("e", "engage"):
                    print("[g1_decoupled] operator 'e' -> requesting ENGAGE（柔顺切入双臂 + 解耦速度跟随）", flush=True)
                    ctrl.request_engage()
                elif c in ("x", "disengage", "pause"):
                    print("[g1_decoupled] operator 'x' -> pausing to STANDBY（立即停走 + 双臂柔和还给 ai）", flush=True)
                    ctrl.request_disengage()
                elif c in ("q", "quit", "stop"):
                    print("[g1_decoupled] operator 'q' -> SAFE_STOP（立即停走 + 1.5 s 双臂柔和还给 ai 后退出）", flush=True)
                    ctrl.request_safe_stop(t_tick)
                elif c in ("d",):
                    print("[g1_decoupled] operator 'd' -> immediate STOP + arm_sdk release", flush=True)
                    ctrl.request_emergency_stop("operator_stop", t_tick, damp=False)
                elif c in ("dd", "damp", "damping"):
                    print("[g1_decoupled] operator 'damp' -> DAMPING（LocoClient.Damp）", flush=True)
                    ctrl.request_emergency_stop("operator_damp", t_tick, damp=True)
                elif c in ("s", "status"):
                    sc_cur, sm_cur = (0, ai_name) if skip_ai_check else transport.check_motion_mode()
                    fc_cur, fi_cur = (0, 500) if skip_ai_check else transport.get_fsm_id()
                    print(
                        f"[g1_decoupled] STATUS phase={ctrl.phase} weight={ctrl.weight:.2f} "
                        f"motion_mode={sm_cur!r}(code={sc_cur}) fsm={fi_cur}(code={fc_cur})",
                        flush=True,
                    )
                elif c:
                    print(f"[g1_decoupled] ignored unknown command '{c}' (valid: e, x, s, q, d, damp)", flush=True)

            if t_end is not None and t_tick >= t_end and ctrl.phase not in ("DISENGAGING", "SAFE_STOP", "DAMPING"):
                print(f"[g1_decoupled] --duration-s {duration_s:g} reached -> SAFE_STOP", flush=True)
                ctrl.request_safe_stop(t_tick)

            st_now = transport.latest_state()
            ref_now = ref_sub.latest() if ref_sub is not None else None
            out = ctrl.step(st_now, ref_now, t_tick)

            if out.phase != prev_phase:
                print(f"[g1_decoupled] phase {out.phase} (from {prev_phase}, reason={out.fault_reason})", flush=True)
                prev_phase = out.phase

            if out.arm_cmd is not None:
                transport.write_arm_command(out.arm_cmd)

            if out.want_damp:
                loco_worker.request_damp()
            elif out.phase == "TRACK":
                loco_worker.set_velocity(out.vel_cmd.vx_m_s, out.vel_cmd.vy_m_s, out.vel_cmd.wz_rad_s, active=True)
            else:
                loco_worker.set_velocity(0.0, 0.0, 0.0, active=False)

            if (t_tick - last_print_t) >= 1.0:
                last_print_t = t_tick
                v = out.vel_cmd
                tilt_txt = f"{tilt_deg(st_now.quat_wxyz):.1f}" if st_now is not None else "?"
                print(
                    f"[g1_decoupled] phase={out.phase} w={ctrl.weight:.2f} ref={'OK' if out.ref_valid else out.ref_reason} "
                    f"vel=({v.vx_m_s:+.2f},{v.vy_m_s:+.2f},{v.wz_rad_s:+.2f}) src={v.heading_source} "
                    f"yaw_err={v.yaw_err_deg:.1f}deg tilt={tilt_txt}deg",
                    flush=True,
                )

            if log_fp is not None:
                v = out.vel_cmd
                rec = {
                    "t_s": round(t_tick - t_start, 4),
                    "phase": out.phase,
                    "weight": round(float(ctrl.weight), 4),
                    "ref_valid": bool(out.ref_valid),
                    "ref_reason": out.ref_reason,
                    "vx_m_s": round(v.vx_m_s, 4),
                    "vy_m_s": round(v.vy_m_s, 4),
                    "wz_rad_s": round(v.wz_rad_s, 4),
                    "heading_source": v.heading_source,
                    "yaw_err_deg": None if not math.isfinite(v.yaw_err_deg) else round(v.yaw_err_deg, 2),
                }
                if out.arm_cmd is not None:
                    rec["arm_q_cmd"] = np.round(out.arm_cmd.q, 4).tolist()
                log_fp.write(json.dumps(rec) + "\n")

            if out.phase in ("SAFE_STOP", "DAMPING"):
                # Send a short 3-frame zero-weight release burst before closing cleanly
                if out.arm_cmd is not None:
                    for _ in range(3):
                        transport.write_arm_command(out.arm_cmd)
                        time.sleep(0.02)
                break

            t_next += dt
            if t_tick - t_next > 5.0 * dt:
                t_next = t_tick + dt

    except KeyboardInterrupt as exc:
        ctrl.request_emergency_stop(getattr(exc, "reason", "keyboard_interrupt"), time.perf_counter(), damp=False)
        if loco_worker is not None:
            loco_worker.request_stop()
    finally:
        if stop_ev is not None:
            stop_ev.set()
        if stdin_t is not None:
            stdin_t.join(timeout=0.3)
        if loco_worker is not None:
            loco_worker.close()
        if log_fp is not None:
            log_fp.close()
        if prev_handlers is not None:
            for sig, h in prev_handlers.items():
                signal.signal(sig, h)

    return _build_dec_stats(ctrl, transport, loco_worker, t_run0, errors)


def _build_dec_stats(
    ctrl: G1DecoupledController,
    transport: Any,
    loco_worker: _AsyncLocoWorker | None,
    t_run0: float,
    errors: list[str],
) -> dict[str, Any]:
    cs = ctrl.stats()
    ts = transport.stats()
    return {
        "backend": "sdk2_g1_decoupled",
        "target": ts.get("target"),
        "wall_s": round(max(0.0, time.perf_counter() - t_run0), 2),
        "final_phase": cs["phase"],
        "damping_reason": cs["fault_reason"],
        "want_damp": cs["want_damp"],
        "arm_cmd_sent": int(ts.get("arm_cmd_sent", 0)),
        "lowstate_received": int(ts.get("lowstate_received", 0)),
        "lowstate_crc_bad": int(ts.get("lowstate_crc_bad", 0)),
        "loco_vel_sent": 0 if loco_worker is None else int(loco_worker.vel_sent),
        "loco_stop_sent": 0 if loco_worker is None else int(loco_worker.stop_sent),
        "loco_damp_sent": 0 if loco_worker is None else int(loco_worker.damp_sent),
        "loco_rpc_errors": 0 if loco_worker is None else int(loco_worker.rpc_errors),
        "errors": list(errors),
        "controller_stats": cs,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        require_hardware_env(args.target)
    except PermissionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    real_cfg = load_config("real_robot")
    ctrl_cfg = load_config("wbc_controller")
    bus_cfg = load_config("bus")
    dec_cfg = load_decoupled_config()
    spec = load_robot_spec(dec_cfg.get("robot_spec", "robot_g1_29dof"))

    bus_name = args.bus or real_cfg.get("runner", {}).get("default_bus") or bus_cfg["default_bus_name"]
    try:
        ref_sub = open_reference_subscriber(str(bus_name), validate=True, bus_cfg=bus_cfg, payload="robot")
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    vel_overrides = {
        "heading_mode": args.heading_mode,
        "linear_scale": args.linear_scale,
        "lateral_scale": args.lateral_scale,
        "max_fwd_m_s": args.max_fwd,
        "max_yaw_rad_s": args.max_yaw,
    }
    ctrl = G1DecoupledController(
        cfg=dec_cfg,
        spec=spec,
        t_start_s=time.perf_counter(),
        track_waist_yaw=True if args.track_waist_yaw else None,
        vel_overrides=vel_overrides,
    )

    endpoint = resolve_dds_endpoint(
        real_cfg,
        args.target,
        domain_id=args.domain_id,
        interface=args.iface,
        address=args.dds_address,
        verify_network=False if args.no_verify_net else None,
    )
    transport = G1HighLevelTransport(
        endpoint,
        button_bits=ctrl_cfg["remote"]["button_bits"],
        arm_sdk_topic=str(dec_cfg["arm_sdk"].get("topic", "rt/arm_sdk")),
        loco_timeout_s=float(dec_cfg["velocity"].get("loco_rpc_timeout_s", 0.5)),
        enable_loco=(args.target != "sim" and not bool(args.skip_ai_check)),
    )
    try:
        stats = run_decoupled_loop(
            ctrl,
            transport,
            ref_sub,
            dec_cfg=dec_cfg,
            skip_ai_check=(bool(args.skip_ai_check) or args.target == "sim"),
            wait_timeout_s=float(args.wait_timeout_s),
            duration_s=float(args.duration_s),
            log_path=args.log,
        )
    finally:
        transport.close()
        if ref_sub is not None:
            ref_sub.close()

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
        "arm_cmd_sent": stats["arm_cmd_sent"],
        "loco_vel_sent": stats["loco_vel_sent"],
        "errors": stats["errors"],
    }, ensure_ascii=False))
    return 1 if stats["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
