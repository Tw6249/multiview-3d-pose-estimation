"""Single-terminal operator console for the full Unitree G1 teleoperation workflow.

Runs every real-robot or DDS-sim stage sequentially inside ONE terminal (no switching across windows or tmux tabs),
automatically selecting the matching Python runtime and managing `replay_bus` inline when a replay segment is active:
  1) probe   : read-only 2s DDS check (`robot_probe`, never sends LowCmd)
  2) dry_run : read-only debug mode (loads policy + optional replay bus, prints PRE-POWER CHECK, never sends LowCmd)
  3) limp    : gantry zero-gain + `--release-mode` (zero torque `kp=kd=0`, releases built-in `ai` mode)
  4) hang    : gantry `pd_reference` mode (feet off ground, optional `--release-mode` & replay bus)
  5) ground  : grounded `policy` mode (default SONIC TensorRT + `--stance-arm-handoff-s 0.8` + managed replay bus)

Usage:
  # Interactive single-terminal console (default: robot, SONIC TensorRT + run12_seg2_09 raw30):
  G1T_HARDWARE=1 python3 -m g1_teleop.tools.single_terminal

  # Launch directly into one step (or `--print-cmd` to inspect the resolved command):
  G1T_HARDWARE=1 python3 -m g1_teleop.tools.single_terminal --mode ground --replay-segment run12_seg2_09

Inputs / Config:
  - Optional curated segment manifest `outputs/g1_robot/sonic_valid_segments_20261116.json`.
  - Hardware target (`--target robot`) requires `G1T_HARDWARE=1` in the environment (never bypassed).
Outputs:
  - Writes per-run probe JSON / stats JSON / JSONL trace to `outputs/g1_robot/single_<mode>_<ts>_*`.
Safety & Signals:
  - While a child controller is running, SIGINT (Ctrl+C) lets the child latch DAMPING and close its replay bus before
    returning cleanly to the console menu instead of aborting mid-damping.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

from ..config import REPO_ROOT

ROBOT_PY = REPO_ROOT / "outputs" / "g1_robot" / "runtime" / "bin" / "python"
ROBOT_GPU_PY = REPO_ROOT / "outputs" / "g1_robot" / "runtime_gpu" / "bin" / "python"
DEFAULT_MANIFEST = REPO_ROOT / "outputs" / "g1_robot" / "sonic_valid_segments_20261116.json"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "g1_robot"

VALID_MODES = ("menu", "probe", "dry_run", "limp", "hang", "ground")
VALID_REF_SOURCES = ("replay", "none", "external")


@dataclass
class ConsoleConfig:
    target: str = "robot"
    policy: str = "sonic"
    preview_s: float | None = 0.25
    policy_backend: str | None = "tensorrt"
    stance_arm_handoff_s: float = 0.8
    alignment_mode: str = "none"                  # "none" | "ignore_arms" | "strict"
    ref_source: str = "replay"                    # "replay" | "none" | "external"
    bus_spec: str | None = None                   # optional explicit --bus (e.g. udp://0.0.0.0:28765)
    max_reengage_yaw_jump_deg: float | None = None
    replay_segment: str | None = "run12_seg2_09"
    replay_dir: Path | None = None
    replay_start: int | None = None
    replay_stop: int | None = None
    replay_mode: str = "raw30"                    # "raw30" | "slerp50"
    replay_auto_play: bool = False
    ref_mode: str | None = None
    ref_ema_tau_s: float | None = None
    hang_release_mode: bool = False
    dry_run_s: float = 5.0
    duration_s: float = 0.0
    no_verify_net: bool = False
    no_affinity: bool = False


def list_manifest_segments(manifest_path: Path = DEFAULT_MANIFEST) -> list[str]:
    """Return available curated segment IDs from the manifest JSON (empty list if missing/invalid)."""
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        return [str(s["segment_id"]) for s in payload.get("valid_segments", []) if "segment_id" in s]
    except (OSError, ValueError, TypeError):
        return []


def select_python_for_step(step: str, cfg: ConsoleConfig) -> Path:
    """Choose CPU or GPU robot runtime for `step`; never falls back silently from GPU."""
    eff_backend = cfg.policy_backend if cfg.policy_backend is not None else (
        "tensorrt" if cfg.policy in ("sonic", "sonic_lowlat") else "cpu"
    )
    needs_gpu = (
        step in ("dry_run", "ground")
        and cfg.policy in ("sonic", "sonic_lowlat")
        and eff_backend in ("cuda", "tensorrt")
    )
    return ROBOT_GPU_PY if needs_gpu else ROBOT_PY


def _replay_flags(cfg: ConsoleConfig) -> list[str]:
    if cfg.ref_source == "none":
        return ["--bus", "none"]
    if cfg.ref_source == "external":
        return ["--bus", str(cfg.bus_spec)] if cfg.bus_spec else []
    flags: list[str] = ["--bus", str(cfg.bus_spec)] if cfg.bus_spec else []
    if cfg.replay_dir is not None:
        flags.extend(["--replay-dir", str(cfg.replay_dir)])
        if cfg.replay_start is not None:
            flags.extend(["--replay-start", str(int(cfg.replay_start))])
        if cfg.replay_stop is not None:
            flags.extend(["--replay-stop", str(int(cfg.replay_stop))])
    elif cfg.replay_segment:
        flags.extend(["--replay-segment", str(cfg.replay_segment)])
    else:
        return ["--bus", "none"]
    flags.extend(["--replay-mode", str(cfg.replay_mode)])
    if cfg.replay_auto_play:
        flags.append("--replay-auto-play")
    return flags


def build_step_command(
    step: str,
    cfg: ConsoleConfig,
    *,
    ts: str | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    python_exe: Path | None = None,
) -> tuple[list[str], Path | None, Path | None]:
    """Build `(argv, stats_or_probe_path, log_path)` for `probe|dry_run|limp|hang|ground`."""
    if step not in ("probe", "dry_run", "limp", "hang", "ground"):
        raise ValueError(f"Unknown step {step!r}")
    stamp = ts or time.strftime("%Y%m%d_%H%M%S")
    py = str(python_exe or select_python_for_step(step, cfg))
    common_net = ["--no-verify-net"] if cfg.no_verify_net else []

    if step == "probe":
        out_path = out_dir / f"single_probe_{stamp}.json"
        cmd = [
            py, "-m", "g1_teleop.tools.robot_probe",
            "--target", cfg.target,
            "--duration-s", "2.0",
            "--out", str(out_path),
            *common_net,
        ]
        return cmd, out_path, None

    stats_path = out_dir / f"single_{step}_{stamp}_stats.json"
    log_path = out_dir / f"single_{step}_{stamp}_log.jsonl"
    common_tail = [
        *common_net,
        *(["--no-affinity"] if cfg.no_affinity else []),
        "--stats-out", str(stats_path),
        "--log", str(log_path),
    ]

    if step == "limp":
        cmd = [
            py, "-m", "g1_teleop.tools.run_robot",
            "--target", cfg.target,
            "--stage", "zero_gain",
            "--control", "pd_reference",
            "--bus", "none",
            "--release-mode",
            *(["--duration-s", f"{cfg.duration_s:g}"] if cfg.duration_s > 0 else []),
            *common_tail,
        ]
        return cmd, stats_path, log_path

    if step == "hang":
        cmd = [
            py, "-m", "g1_teleop.tools.run_robot",
            "--target", cfg.target,
            "--stage", "hang",
            "--control", "pd_reference",
            *(["--release-mode"] if cfg.hang_release_mode else []),
            *(["--duration-s", f"{cfg.duration_s:g}"] if cfg.duration_s > 0 else []),
            *_replay_flags(cfg),
            *common_tail,
        ]
        return cmd, stats_path, log_path

    # dry_run / ground (policy stages)
    dur = cfg.dry_run_s if step == "dry_run" else cfg.duration_s
    align_flags = {
        "none": ["--no-alignment"],
        "ignore_arms": ["--ignore-arm-alignment"],
        "strict": [],
    }[cfg.alignment_mode]
    policy_flags = ["--policy", cfg.policy]
    if cfg.policy in ("sonic", "sonic_lowlat") and cfg.preview_s is not None:
        policy_flags.extend(["--preview-s", f"{cfg.preview_s:g}"])
    if cfg.policy in ("sonic", "sonic_lowlat", "twist2") and cfg.policy_backend is not None:
        policy_flags.extend(["--policy-backend", str(cfg.policy_backend)])

    ref_flags: list[str] = []
    if cfg.ref_mode is not None:
        ref_flags.extend(["--ref-mode", str(cfg.ref_mode)])
    if cfg.ref_ema_tau_s is not None:
        ref_flags.extend(["--ref-ema-tau-s", f"{cfg.ref_ema_tau_s:g}"])
    if cfg.max_reengage_yaw_jump_deg is not None:
        ref_flags.extend(["--max-reengage-yaw-jump-deg", f"{cfg.max_reengage_yaw_jump_deg:g}"])

    cmd = [
        py, "-m", "g1_teleop.tools.run_robot",
        "--target", cfg.target,
        "--stage", step,
        "--control", "policy",
        *policy_flags,
        *align_flags,
        *ref_flags,
        *(["--stance-arm-handoff-s", f"{cfg.stance_arm_handoff_s:g}"]
          if cfg.stance_arm_handoff_s > 0.0 else []),
        *(["--duration-s", f"{dur:g}"] if dur > 0.0 else []),
        *_replay_flags(cfg),
        *common_tail,
    ]
    return cmd, stats_path, log_path


def _check_hardware_gate(cfg: ConsoleConfig) -> str | None:
    if cfg.target in ("robot", "onboard") and os.environ.get("G1T_HARDWARE") != "1":
        return f"当前 target={cfg.target} 但未设置 G1T_HARDWARE=1。请用 `G1T_HARDWARE=1 ...` 启动，或在菜单 [6] 切到 target=sim。"
    return None


def _run_foreground_child(cmd: list[str]) -> int:
    """Run a child command in the current terminal while keeping parent safe against Ctrl+C during DAMPING."""
    env = dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env)
    old_sigint = signal.getsignal(signal.SIGINT)
    sigint_count = 0

    def _hold_on_sigint(_signum, _frame):
        nonlocal sigint_count
        sigint_count += 1
        if sigint_count == 1:
            print("\n[console] 已收到 Ctrl+C，等待子进程安全落入 DAMPING 并关闭总线…", flush=True)
        else:
            try:
                proc.send_signal(signal.SIGINT)
            except OSError:
                pass

    signal.signal(signal.SIGINT, _hold_on_sigint)
    try:
        return int(proc.wait())
    finally:
        signal.signal(signal.SIGINT, old_sigint)


def _print_step_banner(step: str, cfg: ConsoleConfig) -> None:
    notes = {
        "probe": "只读探测 2 s：检查 LowState、tilt、电机温度与 motion_mode（不会上力）。",
        "dry_run": "只读调试模式：加载策略与参考源、打印 PRE-POWER CHECK，不发送力矩指令。",
        "limp": "吊架卸力模式：zero_gain (kp=kd=0) + --release-mode 释放自带 ai 服务；扶正后输入 q 退出。",
        "hang": "吊机模式：stage=hang (pd_reference)，必须双脚完全离地由吊架承重；遥控器 L2+B 随时急停。",
        "ground": "落地策略模式：双脚承重着地！前检 tilt 尽量 <= 4.5 deg 再输入 yes；遥控器 L2+B 随时急停。",
    }
    print(f"\n--- 进入 [{step}] ---\n说明: {notes[step]}", flush=True)
    if step in ("limp", "hang", "ground"):
        if cfg.ref_source == "replay" and step in ("hang", "ground"):
            play_hint = "到 TRACK 后自动播放" if cfg.replay_auto_play else "到 TRACK 后输入 p 回车播放"
            print(f"操作顺序: 前检通过输入 yes -> STANCE 后输入 e -> {play_hint} -> 结束输入 x 再输入 q（紧急 d / Ctrl+C）。",
                  flush=True)
        elif step == "limp":
            print("操作顺序: 确认吊绳拉紧后输入 yes -> 零力矩手动扶正手臂/腿 -> 完成后输入 q（或 d）退出。", flush=True)
        else:
            print("操作顺序: 输入 yes -> STANCE 观察/输入 e -> 结束输入 x 再输入 q（紧急 d / Ctrl+C）。", flush=True)


def _summarize_step_output(step: str, rc: int, out_path: Path | None) -> None:
    if out_path is None or not out_path.exists():
        print(f"[console] [{step}] 结束（退出码 {rc}）。", flush=True)
        return
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print(f"[console] [{step}] 结束（退出码 {rc}），输出：{out_path}", flush=True)
        return
    if step == "probe":
        ls = data.get("latest_state", {}) or {}
        ms = data.get("motion_switcher", {}) or {}
        sr = data.get("startup_readiness", {}) or {}
        print(
            f"[console] probe 结果 (rc={rc}): motion_mode={ms.get('name')!r}, "
            f"tilt={ls.get('tilt_deg')} deg, max_temp={ls.get('max_motor_temp_c')} C, "
            f"ready={sr.get('ready_for_powered_ramp')}, fault={sr.get('fault')}",
            flush=True,
        )
    else:
        print(
            f"[console] {step} 结果 (rc={rc}): phase={data.get('final_phase')}, "
            f"reason={data.get('damping_reason')}, wall={data.get('wall_s')} s, "
            f"errors={data.get('errors')}",
            flush=True,
        )
    print(f"          报告文件: {out_path}", flush=True)


def execute_step(step: str, cfg: ConsoleConfig, *, print_only: bool = False, interactive_confirm: bool = True) -> int:
    """Validate runtime/environment, optionally confirm safety preconditions, and execute `step` in this terminal."""
    cmd, out_path, _ = build_step_command(step, cfg)
    if print_only:
        prefix = "G1T_HARDWARE=1 " if cfg.target == "robot" else ""
        print(f"cd {shlex.quote(str(REPO_ROOT))} && {prefix}OPENBLAS_NUM_THREADS=1 {shlex.join(cmd)}")
        return 0

    err = _check_hardware_gate(cfg)
    if err is not None:
        print(f"拒绝：{err}", file=sys.stderr)
        return 2
    py_path = Path(cmd[0])
    if not py_path.exists():
        print(f"拒绝：缺少运行环境 {py_path}", file=sys.stderr)
        return 2

    _print_step_banner(step, cfg)
    if interactive_confirm and step == "limp":
        ans = input("确认机器人已挂在吊架且吊绳拉紧（输入 y 回车继续，其他取消）: ").strip().lower()
        if ans not in ("y", "yes"):
            print("[console] 已取消 limp。", flush=True)
            return 0
    elif interactive_confirm and step == "hang" and not cfg.hang_release_mode:
        ans = input("吊机模式是否需要顺带释放自带 ai 服务 (--release-mode)? [y/N]: ").strip().lower()
        if ans in ("y", "yes"):
            cfg = replace(cfg, hang_release_mode=True)
            cmd, out_path, _ = build_step_command(step, cfg)

    rc = _run_foreground_child(cmd)
    _summarize_step_output(step, rc, out_path)
    return rc


def _configure_menu(cfg: ConsoleConfig) -> ConsoleConfig:
    segs = list_manifest_segments()
    while True:
        ref_desc = (
            f"replay({cfg.replay_segment or cfg.replay_dir}, {cfg.replay_mode}, "
            f"{'auto-play' if cfg.replay_auto_play else '手动p'})"
            if cfg.ref_source == "replay"
            else cfg.ref_source
        )
        print("\n=== 当前配置 ===")
        print(f"  [a] target            = {cfg.target}")
        print(f"  [b] policy            = {cfg.policy} (backend={cfg.policy_backend}, preview={cfg.preview_s})")
        print(f"  [c] reference         = {ref_desc}")
        print(f"  [d] stance_arm_handoff= {cfg.stance_arm_handoff_s} s")
        print(f"  [e] alignment         = {cfg.alignment_mode}")
        print(f"  [f] dry_run_s         = {cfg.dry_run_s:g} s (0=手动q退出)")
        print(f"  [g] hang_release_mode = {cfg.hang_release_mode}")
        print(f"  [h] ref_mode          = {cfg.ref_mode or 'default'}")
        print("  [0] 返回主菜单")
        ch = input("选择要修改的项: ").strip().lower()
        if ch in ("0", ""):
            return cfg
        if ch == "a":
            cfg = replace(cfg, target="sim" if cfg.target == "robot" else "robot")
        elif ch == "b":
            val = input("选择策略 [sonic / sonic_lowlat / twist2 / yahmp]: ").strip()
            if val == "sonic":
                cur_prev = cfg.preview_s if cfg.preview_s in (0.25, 0.5, 1.0) else 0.25
                raw_p = input(f"SONIC 预瞄时长 preview_s [0.25 / 0.5 / 1.0, 当前 {cur_prev:g}]: ").strip()
                prev = cur_prev
                if raw_p:
                    try:
                        cand_p = float(raw_p)
                        if cand_p in (0.25, 0.5, 1.0):
                            prev = cand_p
                        else:
                            print("仅支持 0.25 / 0.5 / 1.0，保持当前设置。")
                    except ValueError:
                        print("输入无效，保持当前设置。")
                cfg = replace(cfg, policy="sonic", preview_s=prev, policy_backend="tensorrt")
            elif val == "sonic_lowlat":
                cfg = replace(cfg, policy="sonic_lowlat", preview_s=0.0, policy_backend="tensorrt")
            elif val == "twist2":
                cfg = replace(cfg, policy="twist2", preview_s=None, policy_backend="cpu")
            elif val == "yahmp":
                cfg = replace(cfg, policy=val, preview_s=None, policy_backend=None)
        elif ch == "c":
            mode_in = input("参考源 [1=replay / 2=none(无总线) / 3=external(外部视觉总线)]: ").strip()
            if mode_in == "2":
                cfg = replace(cfg, ref_source="none")
            elif mode_in == "3":
                cfg = replace(cfg, ref_source="external")
            elif mode_in == "1":
                if segs:
                    print("可选 curated 段:", ", ".join(segs[:12]))
                seg = input(f"segment ID [当前 {cfg.replay_segment}]: ").strip() or cfg.replay_segment
                rmode = input(f"回放模式 [raw30 / slerp50, 当前 {cfg.replay_mode}]: ").strip() or cfg.replay_mode
                if rmode not in ("raw30", "slerp50"):
                    rmode = cfg.replay_mode
                ap = input(f"进入 TRACK 后是否自动播放? [y/N, 当前 {'y' if cfg.replay_auto_play else 'n'}]: ").strip().lower()
                auto_play = cfg.replay_auto_play if ap == "" else (ap in ("y", "yes"))
                cfg = replace(cfg, ref_source="replay", replay_segment=seg, replay_dir=None,
                              replay_mode=rmode, replay_auto_play=auto_play)
        elif ch == "d":
            raw = input("stance_arm_handoff_s (秒, 0=关闭, 推荐 0.8): ").strip()
            try:
                val_f = float(raw)
                if val_f >= 0.0:
                    cfg = replace(cfg, stance_arm_handoff_s=val_f)
            except ValueError:
                pass
        elif ch == "e":
            al = input("alignment [none / ignore_arms / strict]: ").strip()
            if al in ("none", "ignore_arms", "strict"):
                cfg = replace(cfg, alignment_mode=al)
        elif ch == "f":
            raw = input("dry_run 自动定时退出秒数 (0=等q): ").strip()
            try:
                val_f = float(raw)
                if val_f >= 0.0:
                    cfg = replace(cfg, dry_run_s=val_f)
            except ValueError:
                pass
        elif ch == "g":
            cfg = replace(cfg, hang_release_mode=not cfg.hang_release_mode)
        elif ch == "h":
            rm = input("ref_mode [default / off / ema / rate_match]: ").strip().lower()
            if rm in ("default", ""):
                cfg = replace(cfg, ref_mode=None)
            elif rm in ("off", "ema", "ema2", "fixed_lag", "rate_match"):
                cfg = replace(cfg, ref_mode=rm)


def interactive_loop(cfg: ConsoleConfig) -> int:
    while True:
        ref_txt = (
            f"replay:{cfg.replay_segment or cfg.replay_dir} ({cfg.replay_mode}, {'自动播放' if cfg.replay_auto_play else '手动p'})"
            if cfg.ref_source == "replay"
            else cfg.ref_source
        )
        prev_txt = f", preview={cfg.preview_s:g}s" if cfg.preview_s is not None else ""
        print("\n==================== G1 单终端操作台 ====================")
        print(f"目标={cfg.target} | 策略={cfg.policy}({cfg.policy_backend or 'cpu'}{prev_txt}) | 参考={ref_txt} | 手臂过渡={cfg.stance_arm_handoff_s}s")
        print("  [1] probe    — 只读探测 2s（不发指令，查 motion_mode / tilt / readiness）")
        print("  [2] dry_run  — 调试模式（加载策略 + 托管回放，不发力矩）")
        print("  [3] limp     — 吊架卸力 + 释放自带 ai 服务（zero_gain, kp=kd=0）")
        print("  [4] hang     — 吊机模式（pd_reference，双脚悬空）")
        print("  [5] ground   — 落地模式（策略闭环 + 单终端回放）")
        print("  [6] config   — 修改回放段 / 模式 / 策略 / 参数")
        print("  [0] quit     — 退出")
        try:
            choice = input("请选择 [0-6]: ").strip().lower()
        except EOFError:
            return 0
        except KeyboardInterrupt:
            print()
            return 0

        if choice in ("0", "q", "quit", "exit"):
            return 0
        step_map = {"1": "probe", "probe": "probe",
                    "2": "dry_run", "dry_run": "dry_run",
                    "3": "limp", "limp": "limp",
                    "4": "hang", "hang": "hang",
                    "5": "ground", "ground": "ground"}
        if choice in step_map:
            execute_step(step_map[choice], cfg, interactive_confirm=True)
        elif choice in ("6", "config", "cfg"):
            cfg = _configure_menu(cfg)
        else:
            print("无效选项，请输入 0-6。")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python3 -m g1_teleop.tools.single_terminal",
                                 description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=VALID_MODES, default="menu", help="menu (default) or jump straight to one stage")
    ap.add_argument("--target", choices=("robot", "onboard", "sim"), default="robot")
    ap.add_argument("--policy", choices=("sonic", "sonic_lowlat", "twist2", "yahmp"), default="sonic")
    ap.add_argument("--preview-s", type=float, default=0.25,
                    help="SONIC causal preview buffer (s), e.g. 0.25 / 0.5 / 1.0")
    ap.add_argument("--policy-backend", choices=("cpu", "cuda", "tensorrt"), default=None,
                    help="default: tensorrt for sonic/sonic_lowlat, cpu for other policies")
    ap.add_argument("--stance-arm-handoff-s", type=float, default=0.8)
    ap.add_argument("--alignment", choices=("none", "ignore_arms", "strict"), default="none")
    ap.add_argument("--max-reengage-yaw-jump-deg", type=float, default=None)
    ap.add_argument("--bus", default=None, help="optional explicit bus name or UDP URI (e.g. udp://0.0.0.0:28765)")
    ap.add_argument("--replay-segment", default="run12_seg2_09")
    ap.add_argument("--replay-dir", type=Path, default=None)
    ap.add_argument("--replay-start", type=int, default=None)
    ap.add_argument("--replay-stop", type=int, default=None)
    ap.add_argument("--replay-mode", choices=("raw30", "slerp50"), default="raw30")
    ap.add_argument("--replay-auto-play", action="store_true")
    ap.add_argument("--no-replay", action="store_true", help="disable replay bus (--bus none)")
    ap.add_argument("--external-bus", action="store_true", help="connect to existing g1_teleop_reference bus")
    ap.add_argument("--ref-mode", choices=("off", "ema", "ema2", "fixed_lag", "rate_match"), default=None)
    ap.add_argument("--ref-ema-tau-s", type=float, default=None)
    ap.add_argument("--release-mode", action="store_true", help="pass --release-mode in hang mode (limp always enables it)")
    ap.add_argument("--dry-run-s", type=float, default=5.0)
    ap.add_argument("--duration-s", type=float, default=0.0)
    ap.add_argument("--no-verify-net", action="store_true")
    ap.add_argument("--no-affinity", action="store_true")
    ap.add_argument("--print-cmd", action="store_true", help="print exact command for --mode without executing")
    return ap


def config_from_args(args: argparse.Namespace) -> ConsoleConfig:
    if args.no_replay and args.external_bus:
        raise ValueError("Pass at most one of --no-replay and --external-bus")
    ref_source = "none" if args.no_replay else ("external" if args.external_bus else "replay")
    seg = None if args.replay_dir is not None else args.replay_segment
    is_sonic = args.policy in ("sonic", "sonic_lowlat")
    supports_backend = args.policy in ("sonic", "sonic_lowlat", "twist2")
    if args.policy_backend is not None:
        pol_backend = args.policy_backend if supports_backend else None
    else:
        pol_backend = "tensorrt" if is_sonic else None
    return ConsoleConfig(
        target=args.target,
        policy=args.policy,
        preview_s=args.preview_s if is_sonic else None,
        policy_backend=pol_backend,
        stance_arm_handoff_s=float(args.stance_arm_handoff_s),
        alignment_mode=args.alignment,
        ref_source=ref_source,
        bus_spec=args.bus,
        max_reengage_yaw_jump_deg=args.max_reengage_yaw_jump_deg,
        replay_segment=seg,
        replay_dir=args.replay_dir,
        replay_start=args.replay_start,
        replay_stop=args.replay_stop,
        replay_mode=args.replay_mode,
        replay_auto_play=bool(args.replay_auto_play),
        ref_mode=args.ref_mode,
        ref_ema_tau_s=args.ref_ema_tau_s,
        hang_release_mode=bool(args.release_mode),
        dry_run_s=float(args.dry_run_s),
        duration_s=float(args.duration_s),
        no_verify_net=bool(args.no_verify_net),
        no_affinity=bool(args.no_affinity),
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = config_from_args(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.mode == "menu":
        if args.print_cmd:
            print("ERROR: --print-cmd requires a concrete --mode (probe|dry_run|limp|hang|ground)", file=sys.stderr)
            return 2
        return interactive_loop(cfg)
    return execute_step(args.mode, cfg, print_only=bool(args.print_cmd), interactive_confirm=False)


if __name__ == "__main__":
    raise SystemExit(main())
