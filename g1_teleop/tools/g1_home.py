"""Unitree G1 EDU automated joint homing & posture recovery CLI (Python 3.10+ compatible).

Imitates Roban 2.2's no-manual-straightening ready-pose workflow for Unitree G1 EDU:
  1) `--mode stance` (default, gantry low-level auto-homing for whole-body RL teleop):
       - Reads `rt/lowstate`, verifies hardware health and MuJoCo self-collision clearance from ANY curled /
         twisted hanging pose (including overhead arms, bent knees, scissored legs, and passive ankle droop).
       - After explicit operator confirmation (`yes`), releases Unitree's high-level `ai` mode if active
         (gantry-only!), immediately plans from the fresh post-release pose, softly ramps PD gains up, homes
         all 29 joints collision-free to `default_stance` (`HOMING`), and holds `HOLD_STANCE` so the operator
         can lower both feet smoothly onto the ground before pressing `q` (soft stop) to enter ground control.
  2) `--mode ai` (high-level Unitree `ai` recovery / stand-up for G1 decoupled mode or restoring stock firmware):
       - Checks `MotionSwitcherClient.CheckMode()` and `LocoClient.GetFsmId()`.
       - Guides operator through re-selecting `ai` mode if released, and optionally standing up (`Squat2StandUp`
         / `Start` FSM 500) so G1 stands cleanly under its built-in controller without manual limb straightening.

Usage:
  # Gantry auto-homing to standard standing stance (replaces manual limp hand-straightening):
  G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.g1_home \
      --target robot --mode stance

  # Restore Unitree built-in 'ai' mode & stand up (for G1 decoupled mode):
  G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.g1_home \
      --target robot --mode ai

  # Simulation loopback (unitree_mujoco on domain 1 / lo):
  OPENBLAS_NUM_THREADS=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.g1_home \
      --target sim --mode stance --yes
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import math
from pathlib import Path
import queue
import signal
import sys
import time
from typing import Any

import numpy as np

from ..config import REPO_ROOT, load_config
from ..contracts.robot_spec import load_robot_spec
from ..runtime.robot_process import (
    TerminationSignal,
    _install_termination_handlers,
    _start_stdin_listener,
    require_hardware_env,
)
from ..wbc_deploy.homing import G1HomingController, build_homing_plan, load_homing_config
from ..wbc_deploy.safety import state_fault, state_fault_detail, tilt_deg, validate_release_mode_safety
from ..wbc_deploy.unitree_transport import UnitreeSdk2Transport, resolve_dds_endpoint

G1_FSM_NAMES = {
    0: "ZeroTorque（零力矩）",
    1: "Damp（阻尼）",
    3: "Sit（坐姿）",
    200: "Ready/Stand（就绪站立）",
    500: "Start/WalkRun（平衡行走就绪）",
    702: "Lie2StandUp（躺姿起身）",
    706: "Squat2StandUp（蹲姿起立）",
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m g1_teleop.tools.g1_home",
        description="Unitree G1 EDU automated joint homing (gantry 29-DoF stance hold or built-in 'ai' stand recovery)",
    )
    ap.add_argument("--target", choices=("robot", "onboard", "sim"), default="robot")
    ap.add_argument("--mode", choices=("stance", "ai"), default="stance",
                    help="stance = 吊架 29-DoF 自动归位并保持标准站姿（替代手动卸力手掰）；ai = 恢复自带 ai 服务并起立站稳")
    ap.add_argument("--domain-id", type=int, default=None)
    ap.add_argument("--iface", default=None)
    ap.add_argument("--dds-address", default=None)
    ap.add_argument("--no-verify-net", action="store_true")
    ap.add_argument("--no-release-mode", action="store_true",
                    help="stance 模式：若 ai 仍在运行则拒绝而不是自动释放（默认吊架自动释放 ai）")
    ap.add_argument("--no-stand-up", action="store_true",
                    help="ai 模式：只检查/恢复 ai 服务并查询 FSM，不自动发送 Squat2StandUp / Start")
    ap.add_argument("--stand-action", choices=("auto", "squat", "start"), default="auto",
                    help="ai 模式起立动作：auto（根据当前 FSM 选择）、squat（Damp→Squat2StandUp→Start）或 start（仅 FSM 500）")
    ap.add_argument("--wait-timeout-s", type=float, default=10.0)
    ap.add_argument("--duration-s", type=float, default=0.0,
                    help="可选自动安全停机超时（秒，0 = 保持 HOLD_STANCE 直到输入 q/d）")
    ap.add_argument("--yes", action="store_true", help="跳过交互式 'yes' 确认（仅仿真/测试使用）")
    ap.add_argument("--stats-out", default=None, help="写入 JSON 统计结果路径")
    ap.add_argument("--log", default=None, help="保留日志参数兼容 Wi-Fi 文件回传（JSONL）")
    return ap


def _wait_cmd_confirm(op_queue: "queue.Queue[str]", prompt: str, *, auto_confirm: bool) -> bool:
    print(prompt, flush=True)
    if auto_confirm:
        return True
    while True:
        try:
            cmd = op_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        c = cmd.strip().lower()
        if c in ("yes", "y"):
            return True
        if c in ("q", "quit", "d", "damp", "no", "n"):
            return False


def _format_collision_hint(detail: dict | None) -> str:
    col = (detail or {}).get("ramp_collision") or {}
    pairs = [tuple(x.get("pair", ())) for x in (col.get("initial_contacts") or []) + (col.get("violations") or [])]
    txt = "、".join(f"{a}↔{b}" for a, b in pairs[:3] if len(a) and len(b))
    where = f"（涉及 {txt}）" if txt else ""
    return (
        f"[g1_home] 所有自动避碰归位方案均未通过自碰撞预检{where}；"
        "请确认肢体没有物理缠绕，轻微拨开贴紧的关节后重试。"
    )


def run_stance_homing(
    transport: UnitreeSdk2Transport,
    *,
    homing_cfg: dict,
    ctrl_cfg: dict,
    real_cfg: dict,
    release_mode: bool = True,
    auto_confirm: bool = False,
    wait_timeout_s: float = 10.0,
    duration_s: float = 0.0,
    log_path: str | Path | None = None,
    op_queue: "queue.Queue[str] | None" = None,
) -> dict[str, Any]:
    """Run 500 Hz gantry auto-homing from arbitrary hanging pose to HOLD_STANCE until operator 'q'/'d'."""
    spec = load_robot_spec(homing_cfg.get("robot_spec", "robot_g1_29dof"))
    binding = real_cfg.get("robot_binding", {})
    mm_exp = binding.get("mode_machine_expected")
    mode_pr = int(binding.get("mode_pr", 0))
    cmd_hz = float(homing_cfg.get("rates", {}).get("command_hz", 500.0))
    status_hz = float(homing_cfg.get("rates", {}).get("status_print_hz", 1.0))

    ctrl = G1HomingController(
        cfg=homing_cfg,
        spec=spec,
        t_start_s=time.perf_counter(),
        mode_machine_expected=None if mm_exp is None else int(mm_exp),
    )

    q_in = op_queue if op_queue is not None else queue.Queue()
    stop_ev = None
    stdin_t = None
    if op_queue is None:
        import threading
        stop_ev = threading.Event()
        stdin_t = _start_stdin_listener(q_in, stop_ev)
    prev_handlers = _install_termination_handlers()

    t_run0 = time.perf_counter()
    errors: list[str] = []
    precheck: dict[str, Any] | None = None
    log_fp = None
    if log_path is not None:
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        log_fp = p.open("w", encoding="utf-8")

    try:
        # 1. Wait for first valid LowState
        t0 = time.perf_counter()
        st = None
        while time.perf_counter() - t0 < float(wait_timeout_s):
            st = transport.latest_state()
            if st is not None:
                break
            time.sleep(0.01)
        if st is None:
            errors.append("wait_state_timeout")
            print("[g1_home] PRECHECK FAILED: wait_state_timeout（未收到 rt/lowstate）", flush=True)
            return _build_homing_stats(ctrl, transport, t_run0, errors, precheck, mode="stance")

        # 2. Precheck telemetry + MuJoCo homing plan BEFORE touching any motor
        f = state_fault(st, ctrl.homing_limits)
        if f is not None:
            fd = state_fault_detail(st, ctrl.homing_limits, spec.joint_names)
            errors.append(f"precheck_state_fault:{f}")
            print(f"[g1_home] PRECHECK FAILED: {f} {json.dumps(fd, ensure_ascii=False)}", flush=True)
            return _build_homing_stats(ctrl, transport, t_run0, errors, precheck, mode="stance")

        if mm_exp is not None and int(st.mode_machine) != int(mm_exp):
            errors.append(f"mode_machine_mismatch:{st.mode_machine}!={mm_exp}")
            print(f"[g1_home] PRECHECK FAILED: mode_machine={st.mode_machine} != {mm_exp}", flush=True)
            return _build_homing_stats(ctrl, transport, t_run0, errors, precheck, mode="stance")

        plan, detail = build_homing_plan(
            st.q,
            ctrl.stance_q,
            ctrl.lower,
            ctrl.upper,
            homing_cfg,
            joint_names=spec.joint_names,
            collision_checker=ctrl._collision_checker,
        )
        precheck = {
            "fault": detail.get("fault"),
            "detail": detail,
            "q_rad": np.round(np.asarray(st.q, dtype=float), 4).tolist(),
            "dq_rad_s": np.round(np.asarray(st.dq, dtype=float), 4).tolist(),
        }
        if plan is None:
            errors.append(f"precheck_homing:{detail.get('fault')}")
            print(f"[g1_home] PRE-POWER CHECK: status=FAILED ({detail.get('fault')})", flush=True)
            print(_format_collision_hint(detail), flush=True)
            return _build_homing_stats(ctrl, transport, t_run0, errors, precheck, mode="stance")

        ms_code, ms_name = transport.check_motion_mode()
        if ms_name and not release_mode:
            errors.append(f"precheck_motion_mode_active:{ms_name}")
            print(
                f"[g1_home] PRE-POWER CHECK: status=FAILED (high_level_motion_service_active): "
                f"motion_mode={ms_name!r}(code={ms_code}); rerun without --no-release-mode on the gantry.",
                flush=True,
            )
            return _build_homing_stats(ctrl, transport, t_run0, errors, precheck, mode="stance")

        max_dev = float(np.max(np.abs(np.asarray(st.q, dtype=np.float64) - ctrl.stance_q)))
        print(
            f"[g1_home] PRE-POWER CHECK: status=READY mode=stance mode_machine={st.mode_machine} "
            f"tilt={tilt_deg(st.quat_wxyz):.2f} deg max_dev={max_dev:.3f} rad "
            f"motion_mode={ms_name!r}(code={ms_code}) candidate={plan.candidate_name} "
            f"stages={'->'.join(plan.labels)} total_s={plan.total_s:.2f}",
            flush=True,
        )

        # 3. Operator confirmation before releasing ai / powering motors
        ai_note = f"（将自动释放自带服务 {ms_name!r} 并立刻接管归位）" if ms_name else "（自带服务已释放）"
        prompt = (
            f"[g1_home] 吊架自动归位就绪{ai_note}：双脚必须完全悬空、吊绳拉紧、周围无人。"
            " Please type 'yes' + Enter to start auto-homing (or 'q'/'d' to abort):"
        )
        if not _wait_cmd_confirm(q_in, prompt, auto_confirm=auto_confirm):
            print("[g1_home] operator aborted before power-up.", flush=True)
            return _build_homing_stats(ctrl, transport, t_run0, errors, precheck, mode="stance")

        # Re-read newest state immediately before release & homing
        latest = transport.latest_state()
        if latest is not None:
            st = latest
        if ms_name and release_mode:
            validate_release_mode_safety("hang", st, ctrl_cfg["safety"])
            code = transport.release_motion_mode()
            if code != 0:
                raise RuntimeError(f"MotionSwitcherClient.ReleaseMode() failed with code {code}")
            print(f"[g1_home] Released high-level motion service {ms_name!r} cleanly; starting 500 Hz homing.", flush=True)

        # 4. 500 Hz homing & stance hold loop
        dt_cmd = 1.0 / cmd_hz
        t_start = time.perf_counter()
        t_next = t_start
        t_end = None if float(duration_s) <= 0.0 else (t_start + float(duration_s))
        prev_phase = ctrl.phase
        last_print_t = t_start
        q_presses = 0
        tick_idx = 0

        while True:
            now = time.perf_counter()
            rem = t_next - now
            if rem > 0.0:
                if rem > 0.0003:
                    time.sleep(rem - 0.0002)
                else:
                    time.sleep(0.0)
                continue

            t_tick = time.perf_counter()
            tick_idx += 1

            # Process operator commands
            while True:
                try:
                    c = q_in.get_nowait().strip().lower()
                except queue.Empty:
                    break
                if c in ("d", "damp", "damping"):
                    print(f"[g1_home] operator '{c}' -> DAMPING", flush=True)
                    ctrl.request_damping("operator_damping", t_tick)
                elif c in ("q", "quit", "stop"):
                    q_presses += 1
                    if q_presses >= 2:
                        print(f"[g1_home] operator '{c}' (2nd) -> immediate DAMPING", flush=True)
                        ctrl.request_damping("operator_double_quit", t_tick)
                    else:
                        print("[g1_home] operator 'q' -> SOFT_STOP（1.5 s 柔和卸力至阻尼，再按一次 q 立即阻尼）", flush=True)
                        ctrl.request_safe_stop(t_tick)
                elif c in ("r", "rehome"):
                    if ctrl.phase == "HOLD_STANCE":
                        print("[g1_home] operator 'r' -> 重新执行自动归位", flush=True)
                        ctrl.request_rehome()
                    else:
                        print(f"[g1_home] ignored 'r' in phase {ctrl.phase}", flush=True)
                elif c:
                    print(f"[g1_home] ignored unknown command '{c}' (valid: r, q, d)", flush=True)

            if t_end is not None and t_tick >= t_end and ctrl.phase not in ("SOFT_STOP", "DAMPING"):
                print(f"[g1_home] --duration-s {duration_s:g} reached -> SOFT_STOP", flush=True)
                ctrl.request_safe_stop(t_tick)

            st_now = transport.latest_state()
            cmd = ctrl.command_tick(st_now, t_tick)
            ph = ctrl.phase
            if ph != prev_phase:
                print(f"[g1_home] phase {ph} (from {prev_phase}, reason={ctrl.damping_reason})", flush=True)
                if ph == "HOLD_STANCE":
                    print(
                        "[g1_home] ✓ 29 个关节已自动归位并保持标准站姿（HOLD_STANCE）！\n"
                        "[g1_home]   现在可以缓慢放低吊架让双脚平稳着地（双腿和双臂会保持站姿不再软塌）。\n"
                        "[g1_home]   双脚平稳着地后输入 q 回车柔和卸力，即可直接进入落地控制（r 重新归位 · d 立即阻尼）。",
                        flush=True,
                    )
                prev_phase = ph

            if cmd is not None:
                mm = ctrl.mode_machine if ctrl.mode_machine is not None else (0 if st_now is None else st_now.mode_machine)
                transport.write_command(cmd, mode_pr=mode_pr, mode_machine=int(mm))

            if status_hz > 0.0 and (t_tick - last_print_t) >= (1.0 / status_hz) and st_now is not None and cmd is not None:
                last_print_t = t_tick
                max_err = float(np.max(np.abs(cmd.q - st_now.q)))
                max_dev_st = float(np.max(np.abs(ctrl.stance_q - st_now.q)))
                print(
                    f"[g1_home] phase={ph} tilt={tilt_deg(st_now.quat_wxyz):.1f}deg "
                    f"track_err={max_err:.3f}rad dev_to_stance={max_dev_st:.3f}rad kp_mean={float(np.mean(cmd.kp)):.1f}",
                    flush=True,
                )

            if log_fp is not None and (tick_idx % 10 == 0) and st_now is not None and cmd is not None:
                rec = {
                    "t_s": round(t_tick - t_start, 4),
                    "phase": ph,
                    "tilt_deg": round(tilt_deg(st_now.quat_wxyz), 2),
                    "q": np.round(np.asarray(st_now.q, dtype=float), 4).tolist(),
                    "q_cmd": np.round(np.asarray(cmd.q, dtype=float), 4).tolist(),
                    "kp_mean": round(float(np.mean(cmd.kp)), 2),
                }
                log_fp.write(json.dumps(rec) + "\n")

            if ctrl.is_safe_stop_done(t_tick):
                break
            if ph == "DAMPING" and ctrl.damping_reason not in (None, "safe_stop"):
                last_ev = ctrl.events[-1] if ctrl.events else {}
                t_damp = float(last_ev.get("t_s", t_tick))
                if (t_tick - t_damp) >= ctrl.stop_final_damping_s:
                    break

            t_next += dt_cmd
            if t_tick - t_next > 5.0 * dt_cmd:
                t_next = t_tick + dt_cmd

    except KeyboardInterrupt as exc:
        ctrl.request_damping(getattr(exc, "reason", "keyboard_interrupt"), time.perf_counter())
    finally:
        if stop_ev is not None:
            stop_ev.set()
        if stdin_t is not None:
            stdin_t.join(timeout=0.3)
        st_end = transport.latest_state()
        if st_end is not None and not transport.read_only:
            mm = ctrl.mode_machine if ctrl.mode_machine is not None else st_end.mode_machine
            try:
                transport.write_command(ctrl.command_tick_damping(st_end), mode_pr=mode_pr, mode_machine=int(mm))
            except Exception:
                pass
        if log_fp is not None:
            log_fp.close()
        if prev_handlers is not None:
            for sig, h in prev_handlers.items():
                signal.signal(sig, h)

    return _build_homing_stats(ctrl, transport, t_run0, errors, precheck, mode="stance")


def _build_homing_stats(
    ctrl: G1HomingController,
    transport: UnitreeSdk2Transport,
    t_run0: float,
    errors: list[str],
    precheck: dict[str, Any] | None,
    *,
    mode: str,
) -> dict[str, Any]:
    cs = ctrl.stats()
    ts = transport.stats()
    return {
        "backend": "sdk2_g1_home",
        "mode": mode,
        "target": ts.get("target"),
        "wall_s": round(max(0.0, time.perf_counter() - t_run0), 2),
        "final_phase": cs["phase"],
        "damping_reason": cs["damping_reason"],
        "plan": cs["plan"],
        "precheck": precheck,
        "commands_sent": int(ts.get("commands_sent", 0)),
        "lowstate_received": int(ts.get("lowstate_received", 0)),
        "lowstate_crc_bad": int(ts.get("lowstate_crc_bad", 0)),
        "errors": list(errors),
        "events": cs["events"],
    }


def run_ai_recovery(
    transport: UnitreeSdk2Transport,
    *,
    homing_cfg: dict,
    stand_up: bool = True,
    stand_action: str = "auto",
    auto_confirm: bool = False,
    wait_timeout_s: float = 10.0,
    loco_client=None,
    op_queue: "queue.Queue[str] | None" = None,
) -> dict[str, Any]:
    """Check / restore Unitree built-in 'ai' mode and optionally guide Squat2StandUp -> Start (FSM 500)."""
    ai_cfg = homing_cfg.get("ai_recovery") or {}
    ai_name = str(ai_cfg.get("high_level_mode_name", "ai"))
    stand_fsms = {int(x) for x in (ai_cfg.get("stand_fsm_ids") or (500, 200))}
    stand_timeout_s = float(ai_cfg.get("stand_timeout_s", 15.0))
    poll_s = float(ai_cfg.get("poll_interval_s", 0.5))

    q_in = op_queue if op_queue is not None else queue.Queue()
    stop_ev = None
    stdin_t = None
    if op_queue is None:
        import threading
        stop_ev = threading.Event()
        stdin_t = _start_stdin_listener(q_in, stop_ev)

    t0 = time.perf_counter()
    errors: list[str] = []
    fsm_before = None
    fsm_after = None
    ms_before = ""
    ms_after = ""
    try:
        t_w = time.perf_counter()
        st = None
        while time.perf_counter() - t_w < float(wait_timeout_s):
            st = transport.latest_state()
            if st is not None:
                break
            time.sleep(0.01)
        if st is None:
            errors.append("wait_state_timeout")
            print("[g1_home] 未收到 rt/lowstate，请检查 G1 电源与网线。", flush=True)
            return {"mode": "ai", "ok": False, "errors": errors, "wall_s": round(time.perf_counter() - t0, 2)}

        ms_code, ms_before = transport.check_motion_mode()
        ms_after = ms_before
        print(
            f"[g1_home] 当前状态：tilt={tilt_deg(st.quat_wxyz):.1f} deg, motion_mode={ms_before!r} (code={ms_code})",
            flush=True,
        )

        if ms_before != ai_name:
            prompt = (
                f"[g1_home] 自带运动服务 '{ai_name}' 当前未启用（当前：{ms_before or '已释放'}）。"
                "请确认机器人挂在吊架上或安全放置，输入 'yes' 恢复自带运动服务 'ai'（q 退出）："
            )
            if not _wait_cmd_confirm(q_in, prompt, auto_confirm=auto_confirm):
                return {"mode": "ai", "ok": False, "aborted": True, "motion_mode": ms_before, "errors": errors}
            code = transport.select_motion_mode(ai_name)
            if code != 0:
                errors.append(f"select_mode_failed:{code}")
                print(f"[g1_home] MotionSwitcherClient.SelectMode({ai_name!r}) failed with code {code}", flush=True)
                return {"mode": "ai", "ok": False, "motion_mode": ms_before, "errors": errors}
            time.sleep(1.0)
            _, ms_after = transport.check_motion_mode()
            print(f"[g1_home] 已恢复自带运动服务：motion_mode={ms_after!r}", flush=True)

        if loco_client is None:
            from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
            loco_client = LocoClient()
            loco_client.SetTimeout(5.0)
            loco_client.Init()

        f_code, fsm_before = loco_client.GetFsmId()
        fsm_after = fsm_before
        fsm_label = G1_FSM_NAMES.get(int(fsm_before), str(fsm_before)) if fsm_before is not None else "未知"
        print(f"[g1_home] LocoClient FSM={fsm_before} ({fsm_label}, code={f_code})", flush=True)

        if stand_up and (fsm_before not in stand_fsms):
            prompt = (
                f"[g1_home] 当前 FSM={fsm_before}（{fsm_label}），尚未进入平衡站立（500）。\n"
                "[g1_home] 请确认机器人双脚平稳着地、吊绳微松保留保护余量、周围无人，输入 'yes' 自动起立至站姿（q 跳过）："
            )
            if not _wait_cmd_confirm(q_in, prompt, auto_confirm=auto_confirm):
                return {
                    "mode": "ai",
                    "ok": False,
                    "aborted": True,
                    "motion_mode": ms_after,
                    "fsm_before": fsm_before,
                    "fsm_after": fsm_after,
                    "errors": errors,
                }
            if stand_action == "start":
                loco_client.Start()
            else:
                # Official Unitree sequence: Damp -> Squat2StandUp -> Start (500)
                if stand_action == "squat" or fsm_before in (0, 1, 3, None):
                    loco_client.Damp()
                    time.sleep(0.5)
                    loco_client.Squat2StandUp()
                    time.sleep(2.0)
                loco_client.Start()
            loco_client.StopMove()

            t_s0 = time.perf_counter()
            while time.perf_counter() - t_s0 < stand_timeout_s:
                rc, cur_fsm = loco_client.GetFsmId()
                if rc == 0 and cur_fsm is not None:
                    fsm_after = int(cur_fsm)
                    if fsm_after in stand_fsms:
                        break
                time.sleep(poll_s)
            print(
                f"[g1_home] 起立结果：FSM={fsm_after} ({G1_FSM_NAMES.get(fsm_after, str(fsm_after))})",
                flush=True,
            )

        ok = (ms_after == ai_name) and (not stand_up or fsm_after in stand_fsms)
        if not ok and not errors:
            errors.append(f"ai_not_standing:mode={ms_after},fsm={fsm_after}")
        return {
            "mode": "ai",
            "ok": ok,
            "motion_mode_before": ms_before,
            "motion_mode": ms_after,
            "fsm_before": fsm_before,
            "fsm_after": fsm_after,
            "wall_s": round(time.perf_counter() - t0, 2),
            "errors": errors,
        }
    finally:
        if stop_ev is not None:
            stop_ev.set()
        if stdin_t is not None:
            stdin_t.join(timeout=0.3)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        require_hardware_env(args.target)
    except PermissionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    real_cfg = load_config("real_robot")
    ctrl_cfg = load_config("wbc_controller")
    homing_cfg = load_homing_config()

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
        read_only=(args.mode == "ai"),
    )
    try:
        if args.mode == "ai":
            stats = run_ai_recovery(
                transport,
                homing_cfg=homing_cfg,
                stand_up=not bool(args.no_stand_up),
                stand_action=str(args.stand_action),
                auto_confirm=bool(args.yes),
                wait_timeout_s=float(args.wait_timeout_s),
            )
        else:
            stats = run_stance_homing(
                transport,
                homing_cfg=homing_cfg,
                ctrl_cfg=ctrl_cfg,
                real_cfg=real_cfg,
                release_mode=not bool(args.no_release_mode),
                auto_confirm=bool(args.yes),
                wait_timeout_s=float(args.wait_timeout_s),
                duration_s=float(args.duration_s),
                log_path=args.log,
            )
    finally:
        transport.close()

    if args.stats_out:
        out_path = Path(args.stats_out)
        if not out_path.is_absolute():
            out_path = REPO_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({k: stats.get(k) for k in ("mode", "final_phase", "damping_reason", "ok", "fsm_after", "wall_s", "errors") if k in stats}, ensure_ascii=False))
    return 1 if stats.get("errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
