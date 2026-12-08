#!/usr/bin/env python3
"""多机器人遥操作任务后端：命令构造、安全护栏、tmux 任务托管与状态解析，供 `scripts/teleopctl.py`（兼容 `g1ctl`）和只读 Web 监控共用。

操作与停止不经过浏览器（2026-11-16 起）：
- 每个任务（视觉推流、控制器、标定……）运行在独立 tmux 服务（socket `TMUX_SOCKET`）会话 `TMUX_SESSION` 的同名窗口里。
  窗口就是 run_robot / roban_wifi_relay 读按键（yes / e / x / q / d）所需的 TTY；SSH / VS Code 断开不影响任务，`teleopctl attach` 重新接上。
- 任务输出由 tmux 追加到 `outputs/launcher/<name>.log`；命令退出后窗口保留（remain-on-exit），退出码可查。
- 首要停止手段是硬件手柄（G1: L2+B；Roban: X / 急停）；软件停止为 `teleopctl d`（不经 HTTP）。
- Web 页面（`--web` / `teleopctl web`）只读：状态、日志、实时画面、视频，没有任何会改变任务的接口。
Failure: tmux 缺失、窗口仍在运行或 tmux 报错时 `start` 抛 RuntimeError，不会启动任何东西；
        `send` / `interrupt` 在任务未运行时返回 False。
Verified: tests/test_g1_launcher.py, tests/test_tmux_tasks.py（真实 tmux：TTY、按键、Ctrl+C、退出码、日志、环境）。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUN = ROOT / "outputs" / "launcher"
VIS_PY = ROOT / "outputs" / "local_cpu" / "runtime" / "bin" / "python"
ROBOT_PY = ROOT / "outputs" / "g1_robot" / "runtime" / "bin" / "python"
ROBOT_GPU_PY = ROOT / "outputs" / "g1_robot" / "runtime_gpu" / "bin" / "python"   # scripts/setup_g1_robot_gpu_env.sh
CFG_DIR = ROOT / "g1_teleop" / "configs"
VISION_OUT_DIR = ROOT / "outputs" / "g1_teleop" / "vision"
CLOSED_LOOP_DIR = ROOT / "outputs" / "g1_teleop" / "closed_loop"
BENCH_OUT_DIR = ROOT / "outputs" / "g1_teleop" / "walking_benchmark"
LIVE_JPG = RUN / "vision_live.jpg"          # run_vision --live-preview output (display only; removed when the run ends)
LIVE_STALE_S = 1.5

# 2026-11-17: SONIC is the main line; TWIST2 / TWIST stay in g1_teleop as offline comparison baselines only
# (run_robot / vision_to_physics / walking_benchmark --policy twist2|twist) and are no longer console choices.
POLICY_CHOICES = ("sonic_p025", "sonic_p05", "sonic_p10", "sonic_lowlat_p00", "sonic_lowlat_p018", "yahmp")
DEFAULT_POLICY_CHOICE = "sonic_p025"
# Console choice -> (run_robot / vision_to_physics / walking_benchmark `--policy`, SONIC `--preview-s` or None).
# SONIC "preview" is a causal delay buffer: the robot tracks the reference from preview_s ago and the encoder's
# future slots are filled with samples already received, so preview_s is added human-to-robot latency.
POLICY_VARIANTS = {
    "sonic_lowlat_p00": ("sonic_lowlat", 0.0),
    "sonic_lowlat_p018": ("sonic_lowlat", 0.18),
    "sonic_p025": ("sonic", 0.25),
    "sonic_p05": ("sonic", 0.5),
    "sonic_p10": ("sonic", 1.0),
    "yahmp": ("yahmp", None),
}
SONIC_PREVIEW_TO_POLICY = {0.25: "sonic_p025", 0.5: "sonic_p05", 1.0: "sonic_p10"}
# Real-robot / rehearsal inference backend per choice (run_robot --policy-backend); None = the policy's CPU default.
# GPU choices run under ROBOT_GPU_PY and fail closed when the GPU runtime is unavailable (no CPU fallback).
POLICY_BACKENDS = {
    "sonic_lowlat_p00": "tensorrt",
    "sonic_lowlat_p018": "tensorrt",
    "sonic_p025": "tensorrt",
    "sonic_p05": "tensorrt",
    "sonic_p10": "tensorrt",
}
POLICY_LABELS = {
    "sonic_lowlat_p00": "SONIC Low-Latency · 预瞄 0 s（零额外延迟）· GPU",
    "sonic_lowlat_p018": "SONIC Low-Latency · 预瞄 0.18 s（完整 10 帧窗）· GPU",
    "sonic_p025": "SONIC · 预瞄 0.25 s（跟踪延迟 +0.24 s）· GPU",
    "sonic_p05": "SONIC · 预瞄 0.5 s（跟踪延迟 +0.5 s）· GPU",
    "sonic_p10": "SONIC · 预瞄 1.0 s（跟踪延迟 +1.0 s，完整 10 帧窗）· GPU",
}
POLICY_CONFIG_FILES = {
    "twist2": "wbc_twist2.json",
    "sonic": "wbc_sonic.json",
    "sonic_lowlat": "wbc_sonic_lowlat.json",
    "yahmp": "wbc_yahmp.json",
    "twist": "wbc_twist.json",
}
SIM_ONLY_POLICY_WARNINGS = {
    "yahmp": "YAHMP 只在 MuJoCo 闭环中验证过，未在实机上标定电机阻尼。连真机前请先用演练模式，或改用 SONIC。",
    "sonic": ("SONIC 已在真机落地运行（2026-11-16/17），走路踉跄、转身小碎步仍未解决。吊架悬空时不能对 SONIC 啮合"
              "（旧链路实测踝关节 3–4 Hz 振荡），吊架阶段只用 pd_reference；落地须双脚承重。"
              "其跟踪误差门限为 2.2 rad、目标变化率 36 rad/s（全局默认 1.2 rad / 12 rad/s），过矩/倾角/速度门限不变。"),
    "sonic_lowlat": ("SONIC Low-Latency 只在 MuJoCo 中验证过，尚未上过真机。吊架悬空时不能对 SONIC 啮合，"
                     "吊架阶段只用 pd_reference；落地须双脚承重。"
                     "其跟踪误差门限为 2.2 rad、目标变化率 36 rad/s（全局默认 1.2 rad / 12 rad/s），过矩/倾角/速度门限不变。"),
}


def resolve_policy_choice(choice: str) -> tuple[str, float | None]:
    """Map a console policy choice to (policy name, SONIC preview_s or None); ValueError if unknown."""
    if choice not in POLICY_VARIANTS:
        raise ValueError(f"未知策略：{choice}")
    return POLICY_VARIANTS[choice]


def policy_warning(choice: str) -> str:
    """Operator warning for policies that have not been validated on the real robot ('' if none)."""
    base = POLICY_VARIANTS.get(choice, (choice, None))[0]
    return SIM_ONLY_POLICY_WARNINGS.get(base, "")
ALIGNMENT_MODES = (
    ("strict", "标准全身对准（腿+腰+双臂）"),
    ("ignore_arms", "忽略双臂对准（--ignore-arm-alignment）"),
    ("none", "免角度等待，2s 柔顺切入（--no-alignment）"),
)
CALIB_PHASES = (                                      # in the order they must be captured
    ("intrinsics", "第 1 步 · 内参 (intrinsics)"),
    ("extrinsics", "第 2 步 · 外参 (extrinsics)"),
    ("floor", "第 3 步 · 地面 (floor)"),
    ("binning_pair", "可选 · Binning 配对检查 (binning_pair)"),
)
CALIB_GUIDE = {                                        # operator instructions shown under the phase selector
    "intrinsics": (
        "目的：求每台相机自己的焦距和畸变。",
        "一次只对着一台相机。棋盘离镜头 0.5–1.5 m，整块棋盘都要在画面里（拼图中该相机变绿框 = BOARD）。",
        "依次放到画面四角、四条边和中心，每个位置再左右、上下各倾斜 20–40°。手只拿白边；每到一个新位置停稳约半秒就会自动保存。",
        "下方进度显示每台相机已存张数；4 台都达到建议值后点「停止」，进入第 2 步。",
    ),
    "extrinsics": (
        "目的：求 4 台相机之间的相对位置。",
        "平面棋盘一次只有正面朝向的相机看得到：板子竖着举时，背面和侧面的相机一定看不到。",
        "站在场地中间，棋盘朝向两台相机的中间方向，并让板面朝斜上方倾斜 30–45°，这样能同时被 2–3 台相机看到。",
        "看下方「相机对同框」：目标是每台相机都和至少 2 台相机各有足够的同框（连成一个环，数量见下方进度）。提示会说还缺哪一对，转过去即可。",
        "某一对已经够了的两台同框画面不会再保存；三台同框的画面总会保存。显示「外参够了」后点「停止」，进入第 3 步。",
    ),
    "floor": (
        "目的：确定地面高度和世界原点。",
        "把棋盘平放在场地正中央（操作员站立区），人走出画面，保持不动直到日志出现 saved。偏向一侧时，对面的相机看不清、近处的相机装不下整块板。",
        "必须有场地两侧的相机一起看到（131 或 127，加上 143 或 150）：只被同一侧两台看到时，地面高度误差约 6–9 mm，过不了 3 mm 的门禁（calib_20261116 实测）。板子放好后保持静止 1 秒才会保存，搬动中的板子不会被存。",
        "第一张所在位置就是世界原点。再在中央附近挪到另外 2 个以上位置各保存一次（每次挪完都要静止）。",
        "完成后用尺子量格子边长和板厚，填到下面再点「求解标定」。",
    ),
    "binning_pair": (
        "可选：测量 2x2 binning 下主点换算方式（configs/calibration.json binning.verified 目前为 false）。",
        "棋盘静止放在地面，开始后相机会先后以 binning 1 和 2 各采 5 帧，期间任何东西都不能动。",
    ),
}
CALIB_DATA = ROOT / "data" / "calib_capture"
CALIB_OUT = ROOT / "outputs" / "g1_teleop" / "calibration"
CALIB_SESSION_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
BENCH_PRESETS = (
    ("seq2", "Seq2 双片段 (seq2_up + seq2_sp)", ("seq2_up", "seq2_sp")),
    ("walk", "步态基础 (walk_w0 + walk_w2)", ("walk_w0", "walk_w2")),
    ("all", "全套 10 段标准评测 (全部默认片段)", ()),
)

BENCH_MODES = ("path", "controller", "both")          # walking_benchmark --mode choices

CAMERA_USERS = ("calib", "preview", "stream")
# Programs that open the Hikrobot cameras (any of them holds all four until it exits; a second opener gets MVS
# 0x80000203). Matched on /proc/<pid>/cmdline, so tasks started from a plain shell are found too, not only our tmux
# windows. run_vision only counts with --source live (recordings / videos do not touch the cameras).
CAMERA_MODULES = ("g1_teleop.tools.run_vision", "g1_teleop.tools.calib_capture", "g1_teleop.tools.camera_sync_check",
                  "g1_teleop.tools.record_raw")
CAMERA_EXES = ("MVS",)                                 # the Hikrobot MVS client GUI (/opt/MVS/bin/MVS)


def _is_camera_cmd(argv: list[str]) -> bool:
    if not argv:
        return False
    exe = Path(argv[0]).name
    if exe in CAMERA_EXES:
        return True
    if not exe.startswith("python"):          # tmux server / sh / timeout wrappers carry the same words in their argv
        return False
    mod = None
    for k, a in enumerate(argv):
        if a == "-m" and k + 1 < len(argv):
            mod = argv[k + 1]
            break
        for m in CAMERA_MODULES:                          # `python g1_teleop/tools/run_vision.py ...`
            if a.endswith(m.replace(".", "/") + ".py"):
                mod = m
    if mod not in CAMERA_MODULES:
        return False
    if mod == "g1_teleop.tools.run_vision":
        return any(a == "live" and argv[k - 1] == "--source" for k, a in enumerate(argv) if k) \
            or "--source=live" in argv
    return True


def camera_holders(proc_root: str | Path = "/proc") -> list[dict]:
    """Processes that hold (or are about to open) the cameras: [{pid, uid, own, argv}], pid order. Read-only.
    A process that vanishes or cannot be read while scanning is skipped."""
    out, me = [], os.getuid()
    for d in Path(proc_root).iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = [a for a in (d / "cmdline").read_bytes().decode(errors="replace").split("\0") if a]
            uid = d.stat().st_uid
        except OSError:
            continue
        if _is_camera_cmd(argv):
            out.append({"pid": int(d.name), "uid": uid, "own": uid == me, "argv": argv})
    return sorted(out, key=lambda r: r["pid"])


NAMES = {
    "stream": "视觉推流",
    "ctrl": "机器人控制器",
    "probe": "只读探测",
    "preview": "采集与预览",
    "calib": "相机标定",
    "calib_solve": "标定求解",
    "sim_eval": "仿真评测",
}
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
PHASE_CN = {
    "WAIT_STATE": "等待机器人状态",
    "RAMP": "缓慢上力中",
    "STANCE": "站姿（可开始跟随）",
    "CLUTCH": "进入跟随（2 秒过渡）",
    "TRACK": "正在跟随",
    "UNCLUTCH": "退出跟随（2 秒过渡）",
    "SOFT_STOP": "柔和卸力中",
    "DAMPING": "阻尼（已卸力）",
    # G1 automated gantry homing (g1_teleop.tools.g1_home)
    "HOMING": "自动归位中（无须手掰）",
    "HOLD_STANCE": "已归位（保持标准站姿，可放低落地）",
    # Roban 2.2 interactive relay & G1 decoupled phases
    "STANDBY": "待机（安全站立，按 e 开始跟随）",
    "ENGAGING": "正在切入跟随",
    "DISENGAGING": "正在暂停退回安全站立",
    "SAFE_STOP": "已安全退回站立",
}


# ---- pure helper functions -----------------------------------------------------------------------------------------
def load_policy_adaptation_summary(policy: str) -> dict | None:
    """Read `controller_adaptation` metadata from configs/wbc_<policy>.json (policy = console choice)."""
    base, preview_s = POLICY_VARIANTS.get(policy, (policy, None))
    cfg_file = POLICY_CONFIG_FILES.get(base)
    if not cfg_file:
        return None
    p = CFG_DIR / cfg_file
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        ca = data.get("controller_adaptation") or {}
        safety = ca.get("safety") or {}
        rc = ca.get("reference_conditioning") or {}
        sim = ca.get("sim") or {}
        return {
            "name": data.get("name", policy),
            "max_tracking_error_rad": safety.get("max_tracking_error_rad"),
            "max_target_rate_rad_s": safety.get("max_target_rate_rad_s"),
            "joint_vel_scale": rc.get("joint_vel_scale", 1.0),
            "plant_variant": sim.get("plant_variant"),
            "policy": base,
            "label": POLICY_LABELS.get(policy, policy),
            "preview_s": preview_s,
            "backend": POLICY_BACKENDS.get(policy, "cpu"),
            "warning": policy_warning(policy),
        }
    except (OSError, ValueError):
        return None


# Ground / dry-run defaults of every console path (g1ctl ctrl --ground, g1ctl go): the settings of all real SONIC ground
# runs of 2026-11-16/17 (formerly the defaults of tools/single_terminal.py): no pose-alignment wait (2 s cosine clutch
# from the stance on 'e') and a 0.8 s arm hand-off from the ramp end pose to the stance.
GROUND_ALIGNMENT_DEFAULT = "none"
GROUND_STANCE_ARM_HANDOFF_S = 0.8
DRY_RUN_S = 5.0
CTRL_STAGES = ("hang", "ground", "dry_run")


ENCODER_MODES = (
    ("g1", "GMR 关节参考（默认主线，SONIC g1 模式）"),
    ("smpl", "SMPL 人体参考（SONIC smpl 模式，仅仿真验证；需视觉推流开启 SMPL 流）"),
)
STREAM_RETARGETERS = ("gmr", "gmr_mhe")
SMPL_STREAM_MODES: dict[str, tuple[str, str | None]] = {
    "v1": ("smpl_ik", None),                    # baseline SMPL-IK
    "v2_neutral": ("smpl_ik_v2", "neutral_beta"),  # Route 2: pair with sonic_lowlat (0.06 s)
    "v2_fitted": ("smpl_ik_v2", "fitted_beta"),    # Route 3: pair with sonic v1.1 (0.18 s)
}
SMPL_BUS_NAME = "g1_teleop_reference_smpl"      # = configs/bus.json smpl_bus_name

# Unified human-friendly route catalog (default mainline + 3 simulation-validated 2-view leg MHE routes).
# All routes use the exact same underlying retargeters, policies, bus types, and hardware safety guardrails.
TELEOP_ROUTE_ORDER = ("default", "r1", "r2", "r3")
TELEOP_ROUTES: dict[str, dict] = {
    "default": {
        "id": "default",
        "num": "0",
        "short": "默认主线",
        "badge": "真机主线",
        "label": "默认主线 · GMR + SONIC v1.1",
        "summary": "真机已验证主线；3 视角腿部，支持有线/WiFi 与 0.25/0.5/1.0 s 预瞄",
        "metrics": "滞后 255ms · 倾角 5.6° · 抖动 0.41°",
        "caution": "真机已落地主线；遮挡时易触发单腿保持",
        "bus_display": "/dev/shm/g1_teleop_reference",
        "sim_only": False,
        "retargeter": "gmr",
        "smpl_stream": False,
        "smpl_mode": None,
        "encoder_mode": "g1",
        "policy": DEFAULT_POLICY_CHOICE,
        "supports_wifi": True,
        "supports_preview_choice": True,
        "benchmark_variant": "gmr_sonic_v11",
        "cmd_go": "teleopctl g1",
        "cmd_stream": "teleopctl stream",
        "cmd_ctrl": "teleopctl ctrl --ground",
    },
    "r1": {
        "id": "r1",
        "num": "1",
        "short": "路线 1 · 主线增强",
        "badge": "仿真 · 首推试跑",
        "label": "路线 1 · 主线增强（GMR-MHE + SONIC v1.1）",
        "summary": "最高路径比(0.672)、零右腿冻结、复用已验证策略，兼容有线与 WiFi（仅仿真验证）",
        "metrics": "滞后 245ms · 倾角 6.3° · 抖动 0.40°",
        "caution": "仅仿真验证；速率限幅与默认相当，建议最先真机试跑",
        "bus_display": "/dev/shm/g1_teleop_reference",
        "sim_only": True,
        "retargeter": "gmr_mhe",
        "smpl_stream": False,
        "smpl_mode": None,
        "encoder_mode": "g1",
        "policy": DEFAULT_POLICY_CHOICE,
        "supports_wifi": True,
        "supports_preview_choice": True,
        "benchmark_variant": "gmr_mhe_sonic_v11",
        "cmd_go": "teleopctl g1 r1",
        "cmd_stream": "teleopctl stream r1",
        "cmd_ctrl": "teleopctl ctrl --ground --route r1",
    },
    "r2": {
        "id": "r2",
        "num": "2",
        "short": "路线 2 · 低延迟",
        "badge": "仿真 · 极速响应",
        "label": "路线 2 · 低延迟强遮挡（SMPL v2 + SONIC lowlat）",
        "summary": "最低延迟(110ms)、转身倾角最低(5.6°)、2v右膝最准(1.0–1.5°)（仅仿真验证，仅本机有线）",
        "metrics": "滞后 110ms · 倾角 6.2° · 抖动 0.38°",
        "caution": "仅仿真验证；关节速度限幅触发次数约为主线 4 倍，仅限本机有线",
        "bus_display": "/dev/shm/g1_teleop_reference_smpl",
        "sim_only": True,
        "retargeter": "gmr",
        "smpl_stream": True,
        "smpl_mode": "v2_neutral",
        "encoder_mode": "smpl",
        "policy": "sonic_lowlat_p00",
        "supports_wifi": False,
        "supports_preview_choice": False,
        "benchmark_variant": "smpl_v2_sonic_lowlat_neutral",
        "cmd_go": "teleopctl g1 r2",
        "cmd_stream": "teleopctl stream r2",
        "cmd_ctrl": "teleopctl ctrl --ground --route r2",
    },
    "r3": {
        "id": "r3",
        "num": "3",
        "short": "路线 3 · 极致丝滑",
        "badge": "仿真 · 稳态演示",
        "label": "路线 3 · 极致丝滑演示（SMPL v2 + SONIC v1.1）",
        "summary": "最低抖动(0.32°)、最少碎步、肘误差最低(7.7°)，适合稳态行走演示（仅仿真验证，仅本机有线）",
        "metrics": "滞后 205ms · 倾角 8.6° · 抖动 0.32°",
        "caution": "仅仿真验证；转身较保守且倾角略高，仅本机有线",
        "bus_display": "/dev/shm/g1_teleop_reference_smpl",
        "sim_only": True,
        "retargeter": "gmr",
        "smpl_stream": True,
        "smpl_mode": "v2_fitted",
        "encoder_mode": "smpl",
        "policy": "sonic_p025",
        "supports_wifi": False,
        "supports_preview_choice": False,
        "benchmark_variant": "smpl_v2_sonic_v11",
        "cmd_go": "teleopctl g1 r3",
        "cmd_stream": "teleopctl stream r3",
        "cmd_ctrl": "teleopctl ctrl --ground --route r3",
    },
}
G1_DECOUPLED_ROUTE: dict = {
    "id": "decoupled",
    "num": "4",
    "short": "上下身解耦（辅助）",
    "badge": "辅助 · 未上真机",
    "label": "上下身解耦 · LocoClient 速度/方向 + rt/arm_sdk 上半身",
    "summary": "下半身由自带 ai 服务跟踪人的比例速度与 IMU 方向，上半身跟踪 14 自由度双臂（可选腰部偏航）；支持有线/WiFi",
    "metrics": "ai 自平衡 · 10 Hz 速度 · 50 Hz 双臂",
    "caution": "辅助模式（非全身步态模仿主线），未上真机；须保持 ai 运行并有吊架保护",
    "bus_display": "/dev/shm/g1_teleop_reference",
    "sim_only": True,
    "retargeter": "gmr",
    "smpl_stream": False,
    "smpl_mode": None,
    "encoder_mode": "g1",
    "policy": DEFAULT_POLICY_CHOICE,
    "supports_wifi": True,
    "supports_preview_choice": False,
    "is_decoupled": True,
    "cmd_go": "teleopctl g1 decoupled",
    "cmd_stream": "teleopctl stream",
    "cmd_ctrl": "teleopctl ctrl --decoupled",
}
G1_ALL_ROUTE_ORDER = (*TELEOP_ROUTE_ORDER, "decoupled")
G1_ALL_ROUTES: dict[str, dict] = {**TELEOP_ROUTES, "decoupled": G1_DECOUPLED_ROUTE}
G1_DECOUPLED_ALIASES: dict[str, str] = {
    "4": "decoupled", "decoupled": "decoupled", "vel-arm": "decoupled", "vel_arm": "decoupled",
    "walk-arm": "decoupled", "walk_arm": "decoupled", "loco-arm": "decoupled", "loco_arm": "decoupled",
}
TELEOP_ROUTE_ALIASES: dict[str, str] = {
    "0": "default", "default": "default", "gmr": "default", "main": "default",
    "1": "r1", "r1": "r1", "route1": "r1", "gmr_mhe": "r1",
    "2": "r2", "r2": "r2", "route2": "r2", "lowlat": "r2", "smpl_lowlat": "r2", "v2_neutral": "r2",
    "3": "r3", "r3": "r3", "route3": "r3", "smooth": "r3", "steady": "r3", "smpl_v11": "r3", "v2_fitted": "r3",
}


def resolve_teleop_route(name: str, *, allow_decoupled: bool = False) -> dict:
    """Resolve a canonical route ID or friendly alias ('0'..'3', 'default', 'r1'..'r3', 'lowlat', 'smooth', and
    when allow_decoupled=True also '4'/'decoupled'/'vel-arm'/'walk-arm') into its specification dict."""
    key = str(name or "").strip().lower()
    if allow_decoupled and key in G1_DECOUPLED_ALIASES:
        return dict(G1_DECOUPLED_ROUTE)
    canon = TELEOP_ROUTE_ALIASES.get(key)
    if canon is None:
        order = G1_ALL_ROUTE_ORDER if allow_decoupled else TELEOP_ROUTE_ORDER
        table = G1_ALL_ROUTES if allow_decoupled else TELEOP_ROUTES
        choices = " / ".join(f"{r}({table[r]['num']})" for r in order)
        extra = " / decoupled" if allow_decoupled else ""
        raise ValueError(f"未知路线：{name!r}（可选：{choices}，或别名 gmr_mhe / lowlat / smooth{extra}）")
    return dict(TELEOP_ROUTES[canon])


def infer_route_from_stream_info(info: dict | None) -> str | None:
    """Infer canonical route ID ('default'/'r1'/'r2'/'r3', 'smpl_v1', or 'roban') from stream_paths.json dict."""
    if not isinstance(info, dict) or not info:
        return None
    raw_route = info.get("route")
    if raw_route == "roban" or info.get("robot_kind") == "roban":
        return "roban"
    if raw_route in TELEOP_ROUTES:
        return str(raw_route)
    if info.get("smpl_stream"):
        sm = info.get("smpl_mode")
        if sm == "v2_neutral":
            return "r2"
        if sm == "v2_fitted":
            return "r3"
        return "smpl_v1"
    if info.get("retargeter") == "gmr_mhe":
        return "r1"
    return "default"


def current_stream_info() -> dict:
    """Read outputs/launcher/stream_paths.json safely (returns {} if absent or unreadable)."""
    try:
        data = json.loads((RUN / "stream_paths.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def current_stream_route() -> str | None:
    """Active route ID of the currently running vision stream, or None when stream is not running."""
    if not running("stream"):
        return None
    return infer_route_from_stream_info(current_stream_info()) or "default"


def route_label(route_id: str | None) -> str:
    if route_id in TELEOP_ROUTES:
        return f"{TELEOP_ROUTES[route_id]['label']} [{route_id}]"
    if route_id == "roban":
        sp = current_stream_info()
        tgt = sp.get("target") or "roban2"
        rm = sp.get("roban_mode")
        suffix = f" · {tgt}/{rm}" if rm else f" · {tgt}"
        return f"Roban 2.2 · Keypoint-IK 21-DoF (Wi-Fi UDP{suffix}) [roban]"
    if route_id == "smpl_v1":
        return "SMPL 基线（smpl_ik v1）[smpl_v1]"
    return str(route_id or "未知")


def _disp_width(text: str) -> int:
    """Terminal column width accounting for wide CJK characters."""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad_cn(text: str, width: int) -> str:
    return text + " " * max(0, width - _disp_width(text))


def build_robot_controller_cmd(
    *,
    policy: str,
    hang: bool,
    sim: bool,
    release_mode: bool,
    duration_s: float,
    alignment_mode: str,
    bus_active: bool,
    stats_out: Path,
    log_out: Path,
    stage: str | None = None,
    stance_arm_handoff_s: float = 0.0,
    encoder_mode: str = "g1",
    ref_preset: str | None = None,
) -> list[str]:
    """Build command arguments for `g1_teleop.tools.run_robot` (policy = console choice, see POLICY_VARIANTS).
    stage None = "hang" if hang else "ground"; "dry_run" = the ground policy command that never sends LowCmd.
    encoder_mode "smpl" (2026-11-20): SONIC Mode 2 on the SMPL bus; ground / dry_run with a SONIC policy only, and
    its preview is the SMPL encoder's own default (the policy choice's preview_s is not passed).
    ref_preset (2026-11-20): run_robot --ref-preset, e.g. "steady" (delay 0.5 s + deadband + smoothing; policy stages
    with the g1 reference only; simulation-tested only)."""
    stage = stage or ("hang" if hang else "ground")
    if stage not in CTRL_STAGES:
        raise ValueError(f"未知阶段：{stage}")
    hang = stage == "hang"
    base, preview_s = resolve_policy_choice(policy)
    if encoder_mode not in dict(ENCODER_MODES):
        raise ValueError(f"未知参考类型：{encoder_mode}")
    smpl = encoder_mode == "smpl"
    if smpl and hang:
        raise ValueError("SMPL 参考没有关节角，吊架 pd_reference 阶段不能用；请用落地或 dry_run。")
    if smpl and base not in ("sonic", "sonic_lowlat"):
        raise ValueError(f"SMPL 参考只适用于 SONIC 策略，当前是 {policy}。")
    if smpl:
        preview_s = None
    backend = POLICY_BACKENDS.get(policy)
    target_args = ["--target", "sim"] if sim else ["--target", "robot"]
    cmd = [
        str(ROBOT_GPU_PY if backend in ("cuda", "tensorrt") else ROBOT_PY), "-m", "g1_teleop.tools.run_robot",
        *target_args,
        "--stage", stage,
        "--control", "pd_reference" if hang else "policy",
        "--policy", base,
        *(["--preview-s", str(float(preview_s))] if preview_s is not None else []),
        *(["--policy-backend", backend] if backend is not None else []),
        "--bus", (SMPL_BUS_NAME if smpl else "g1_teleop_reference") if bus_active else "none",
        "--stats-out", str(stats_out),
        "--log", str(log_out),
    ]
    if smpl:
        cmd += ["--encoder-mode", "smpl"]
    if ref_preset:
        if hang:
            raise ValueError("稳定预设只作用于策略参考路径，吊架 pd_reference 阶段不能用。")
        if smpl:
            raise ValueError("稳定预设的死区阈值按关节角定义，SMPL 参考不能用。")
        cmd += ["--ref-preset", str(ref_preset)]
    if hang and release_mode and not sim:
        cmd.append("--release-mode")
    if duration_s > 0:
        cmd += ["--duration-s", f"{duration_s:.0f}"]
    if alignment_mode == "ignore_arms":
        cmd.append("--ignore-arm-alignment")
    elif alignment_mode == "none":
        cmd.append("--no-alignment")
    if not hang and stance_arm_handoff_s > 0.0:
        cmd += ["--stance-arm-handoff-s", f"{stance_arm_handoff_s:g}"]
    return cmd


# ---- session pre-checks (g1ctl go) -------------------------------------------------------------------------------------
def ntp_active() -> bool | None:
    """True if automatic time sync (systemd-timesyncd / NTP) is on, False if off, None if it cannot be read.
    2026-11-17: timesyncd slewed CLOCK_MONOTONIC by +1000..+1400 ppm and the camera action triggers drifted off."""
    exe = shutil.which("timedatectl")
    if exe is None:
        return None
    try:
        r = subprocess.run([exe, "show", "-p", "NTP", "--value"], capture_output=True, text=True, timeout=5.0)
    except (OSError, subprocess.SubprocessError):
        return None
    v = r.stdout.strip().lower()
    return True if v == "yes" else (False if v == "no" else None)


def gpu_other_users(min_mib: float = 1024.0) -> list[dict] | None:
    """GPU compute processes that are not ours (vision / robot runtimes) and hold >= min_mib: [{pid, name, mib}];
    None if nvidia-smi is unavailable. The SONIC policy shares the only GPU (2026-11-17: a training job at 87 %
    pushed policy inference p99 from 5.9 to 9.3 ms with spikes to 21 ms)."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        r = subprocess.run([exe, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10.0)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    ours = (str(VIS_PY), str(ROBOT_PY), str(ROBOT_GPU_PY))
    out = []
    for line in r.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid, mib = int(parts[0]), float(parts[2])
        except ValueError:
            continue
        name = parts[1]
        if any(name.startswith(o) for o in ours) or mib < min_mib:
            continue
        out.append({"pid": pid, "name": name, "mib": mib})
    return out


LIMP_REMINDER = ("机器人所有关节会立刻完全没力（kp = kd = 0，力矩 0），手脚会垂下。\n"
                 "• 必须挂在吊架上、吊绳拉紧，绝不能在地面使用。\n"
                 "• 同时会释放自带运动服务 ai（--release-mode）。\n"
                 "• 卸力期间可以用手把手臂扶到身体两侧、腿自然垂直；摆好后点「安全停机」或「立即阻尼」结束。\n"
                 "• 结束时控制器会进入阻尼（kd = 3）再退出。")


def build_limp_cmd(*, stats_out: Path, log_out: Path) -> list[str]:
    """run_robot zero_gain stage on the real robot: every motor gets kp = kd = 0, tau = 0 until 'q' / 'd'.
    Releases the high-level motion service (allowed in zero_gain; the robot must hang on the gantry)."""
    return [str(ROBOT_PY), "-m", "g1_teleop.tools.run_robot", "--target", "robot", "--stage", "zero_gain",
            "--control", "pd_reference", "--bus", "none", "--release-mode",
            "--stats-out", str(stats_out), "--log", str(log_out)]


G1_HOME_REMINDER = (
    "宇树 G1 自动归位（模仿 Roban 就绪站姿，无须手掰）：\n"
    "• stance 模式（默认）：挂在吊架上（双脚悬空、吊绳拉紧），自动释放自带 ai 并分阶段避碰归位 29 关节至标准站姿，\n"
    "  进入 HOLD_STANCE 保持站姿；缓慢放低双脚平稳着地后输入 q 柔和卸力即可直接进入落地控制。\n"
    "• ai 模式（--mode ai）：检查/恢复自带运动服务 ai 并引导起立至平衡站立（FSM 500），供上下身解耦模式使用。"
)


def build_g1_home_cmd(
    *,
    mode: str = "stance",
    sim: bool = False,
    release_mode: bool = True,
    no_stand_up: bool = False,
    stand_action: str = "auto",
    duration_s: float = 0.0,
    yes: bool = False,
    stats_out: Path | None = None,
    log_out: Path | None = None,
) -> list[str]:
    """Build command arguments for `g1_teleop.tools.g1_home`."""
    if mode not in ("stance", "ai"):
        raise ValueError(f"未知 G1 归位模式：{mode!r}（可选 stance / ai）")
    if stand_action not in ("auto", "squat", "start"):
        raise ValueError(f"未知起立动作：{stand_action!r}（可选 auto / squat / start）")
    cmd = [
        str(ROBOT_PY), "-m", "g1_teleop.tools.g1_home",
        "--target", "sim" if sim else "robot",
        "--mode", mode,
    ]
    if mode == "stance" and not release_mode:
        cmd.append("--no-release-mode")
    if mode == "ai":
        if no_stand_up:
            cmd.append("--no-stand-up")
        if stand_action != "auto":
            cmd += ["--stand-action", stand_action]
    if duration_s > 0.0:
        cmd += ["--duration-s", f"{float(duration_s):g}"]
    if yes:
        cmd.append("--yes")
    if stats_out is not None:
        cmd += ["--stats-out", str(stats_out)]
    if log_out is not None:
        cmd += ["--log", str(log_out)]
    return cmd


def build_g1_decoupled_cmd(
    *,
    sim: bool = False,
    bus_active: bool = True,
    track_waist_yaw: bool = False,
    heading_mode: str | None = None,
    linear_scale: float | None = None,
    lateral_scale: float | None = None,
    max_fwd: float | None = None,
    max_yaw: float | None = None,
    duration_s: float = 0.0,
    stats_out: Path | None = None,
    log_out: Path | None = None,
) -> list[str]:
    """Build command arguments for `g1_teleop.tools.run_g1_decoupled` (LocoClient velocity/heading + rt/arm_sdk)."""
    cmd = [
        str(ROBOT_PY), "-m", "g1_teleop.tools.run_g1_decoupled",
        "--target", "sim" if sim else "robot",
        "--bus", "g1_teleop_reference" if bus_active else "none",
    ]
    if track_waist_yaw:
        cmd.append("--track-waist-yaw")
    if heading_mode is not None:
        cmd += ["--heading-mode", str(heading_mode)]
    if linear_scale is not None:
        cmd += ["--linear-scale", f"{float(linear_scale):g}"]
    if lateral_scale is not None:
        cmd += ["--lateral-scale", f"{float(lateral_scale):g}"]
    if max_fwd is not None:
        cmd += ["--max-fwd", f"{float(max_fwd):g}"]
    if max_yaw is not None:
        cmd += ["--max-yaw", f"{float(max_yaw):g}"]
    if duration_s > 0.0:
        cmd += ["--duration-s", f"{float(duration_s):g}"]
    if stats_out is not None:
        cmd += ["--stats-out", str(stats_out)]
    if log_out is not None:
        cmd += ["--log", str(log_out)]
    return cmd


def build_sim_eval_cmd(
    *,
    kind: str,
    policy: str,
    vision_run: str | None = None,
    with_video: bool = True,
    v2p_run_name: str | None = None,
    bench_preset: str = "seq2",
    bench_mode: str = "path",
    bench_out: Path | None = None,
) -> list[str]:
    """Build command arguments for offline closed-loop visualization or walking_benchmark."""
    base, preview_s = resolve_policy_choice(policy)
    preview_args = ["--preview-s", str(float(preview_s))] if preview_s is not None else []
    if kind == "v2p":
        if not vision_run:
            raise ValueError("vision_run is required for vision_to_physics")
        cmd = [
            str(VIS_PY), "-m", "g1_teleop.tools.vision_to_physics",
            "--run", vision_run,
            "--policy", base,
            *preview_args,
        ]
        if v2p_run_name:
            cmd += ["--run-name", v2p_run_name]
        if with_video:
            cmd.append("--video")
        return cmd
    if kind == "bench":
        cmd = [
            str(VIS_PY), "-m", "g1_teleop.tools.walking_benchmark",
            "--policy", base,
            *preview_args,
            "--mode", bench_mode,
        ]
        eps = next((ep for key, _, ep in BENCH_PRESETS if key == bench_preset), ())
        if eps:
            cmd += ["--episodes", *eps]
        if bench_out is not None:
            cmd += ["--out", str(bench_out)]
        return cmd
    raise ValueError(f"unknown sim_eval kind {kind!r}")


def build_route_compare_cmd(
    *,
    routes: tuple[str, ...] = TELEOP_ROUTE_ORDER,
    episodes: tuple[str, ...] = ("seq2_up", "seq2_sp"),
    out_path: Path | None = None,
) -> list[str]:
    """Build command for offline MuJoCo side-by-side comparison across named routes (`smpl_sonic_benchmark`)."""
    variants: list[str] = []
    for r in routes:
        spec = resolve_teleop_route(r)
        v = str(spec["benchmark_variant"])
        if v not in variants:
            variants.append(v)
    cmd = [str(VIS_PY), "-m", "g1_teleop.tools.smpl_sonic_benchmark", "--variants", *variants]
    if episodes:
        cmd += ["--episodes", *episodes]
    if out_path is not None:
        cmd += ["--out", str(out_path)]
    return cmd


def parse_stream_tracking_status(stream_text: str, window: int = 12) -> tuple[str, float] | None:
    """Parse recent tracking statuses from run_vision or roban stand-test stdout lines."""
    matches = re.findall(r"frame\s+\d+\s+seq\s+\d+:.*?->\s*([a-z_]+)", stream_text)
    if matches:
        recent = matches[-window:]
        return recent[-1], sum(s == "tracking" for s in recent) / len(recent)
    if "[udp-csv] frame=" in stream_text:
        return "tracking", 1.0
    return None


def list_vision_runs(vision_root: Path = VISION_OUT_DIR) -> list[str]:
    """List available vision runs containing `log.npz`, prioritizing Seq2 / Mamma then newest first."""
    if not vision_root.exists():
        return []
    runs = []
    for p in vision_root.iterdir():
        if p.is_dir() and not p.name.startswith("_") and (p / "log.npz").exists():
            runs.append((p.stat().st_mtime, p.name))
    runs.sort(reverse=True)
    names = [name for _, name in runs]
    preferred = [n for n in ("seq2_upright_v8", "seq2_sports_v8", "mamma_3a_gmr_v8") if n in names]
    others = [n for n in names if n not in preferred]
    return preferred + others


# ---- task hosting: one tmux window per task -------------------------------------------------------------------------
# Why tmux: run_robot reads operator keys only from a TTY. A tmux window is that TTY; it survives SSH / VS Code
# disconnects, `g1ctl attach` shows it, any terminal can type into it (`g1ctl key`), and the tmux server (not the task)
# appends the output to RUN/<name>.log, so a dying viewer can never block or kill the task.
TMUX_SOCKET = "g1"                # dedicated server (`tmux -L g1 ...`): never touches the user's own tmux sessions
TMUX_SESSION = "g1"
TMUX_INSTALL_HINT = "未找到 tmux：请先安装（sudo apt install tmux）。"
# Pane command: wait until pipe-pane is attached (no lost output), keep the shell alive across Ctrl+C (`trap :` is a
# handler, not SIG_IGN, so the task still gets the default SIGINT behaviour), then print the exit line.
_TASK_WRAPPER = ('t="$1"; ch="$2"; shift 2; "$t" wait-for "$ch"; trap : INT; "$@"; c=$?; '
                 'printf "\\n===== %s exit code %s\\n" "$(date "+%F %T")" "$c"; exit "$c"')


def tmux_bin() -> str | None:
    return shutil.which("tmux")


def _tmux(*args: str, timeout: float = 5.0) -> subprocess.CompletedProcess:
    exe = tmux_bin()
    if exe is None:
        raise FileNotFoundError(TMUX_INSTALL_HINT)
    return subprocess.run([exe, "-L", TMUX_SOCKET, *args], capture_output=True, text=True, timeout=timeout)


def task_target(name: str) -> str:
    return f"={TMUX_SESSION}:={name}"


def task_windows() -> dict[str, dict]:
    """{window name: {"dead", "exit_code", "pid"}} of the task session; {} without tmux / server / session."""
    if tmux_bin() is None:
        return {}
    try:
        r = _tmux("list-windows", "-t", f"={TMUX_SESSION}", "-F",
                  "#{window_name}\t#{pane_dead}\t#{pane_dead_status}\t#{pane_pid}")
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if r.returncode != 0:
        return {}
    out: dict[str, dict] = {}
    for ln in r.stdout.splitlines():
        f = ln.split("\t")
        if len(f) != 4:
            continue
        pid = int(f[3]) if f[3].isdigit() else None
        # tmux marks the pane dead when its terminal closes, which can come before the process ends; and tmux 3.2a
        # sometimes leaves the finished pane shell unreaped (zombie, no pane_dead_status; seen in tests/test_tmux_tasks
        # runs 2026-11-16). A pane counts as finished once its process is gone or a zombie; the exit code then comes
        # from tmux or, failing that, from the wrapper's "===== ... exit code N" line in the task log.
        dead = f[1] == "1" and not _process_alive(pid)
        code = None
        if dead:
            code = int(f[2]) if f[2].lstrip("-").isdigit() else _logged_exit_code(f[0])
        out[f[0]] = {"dead": dead, "exit_code": code, "pid": pid}
    return out


def _process_alive(pid: int | None) -> bool:
    """True while `pid` runs (a zombie counts as ended)."""
    if not pid:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return stat[stat.rfind(")") + 2:][:1] not in ("Z", "X", "")


_EXIT_LINE = re.compile(r"===== \S+ \S+ exit code (-?\d+)\s*$")


def _logged_exit_code(name: str) -> int | None:
    m = _EXIT_LINE.search(current_run_text(name, 4_000))
    return int(m.group(1)) if m else None


def status(name: str) -> dict:
    """Task meta written by `start` (cmd, hardware, started_unix) + live tmux state: running, exit_code, window."""
    try:
        st = json.loads((RUN / f"{name}.json").read_text(encoding="utf-8"))
        if not isinstance(st, dict):
            st = {}
    except (OSError, ValueError):
        st = {}
    w = task_windows().get(name)
    st["window"] = w is not None
    st["running"] = bool(w is not None and not w["dead"])
    st["exit_code"] = w["exit_code"] if w is not None and w["dead"] else None
    return st


def running(name: str) -> bool:
    w = task_windows().get(name)
    return bool(w is not None and not w["dead"])


def ensure_display_env(
    env: dict[str, str] | None = None,
    *,
    x11_dir: Path = Path("/tmp/.X11-unix"),
    xauth_paths: tuple[Path, ...] | None = None,
) -> dict[str, str]:
    """Populate missing X11 display env vars from active local desktop sockets (OpenCV windows of calib_capture)."""
    target = os.environ if env is None else env
    if not target.get("DISPLAY") and not target.get("WAYLAND_DISPLAY"):
        if x11_dir.is_dir():
            nums: list[int] = []
            for p in x11_dir.iterdir():
                if p.name.startswith("X") and p.name[1:].isdigit():
                    nums.append(int(p.name[1:]))
            if nums:
                chosen = 1 if 1 in nums else min(nums)
                target["DISPLAY"] = f":{chosen}"
    if not target.get("XAUTHORITY"):
        candidates = (
            xauth_paths
            if xauth_paths is not None
            else (
                Path(f"/run/user/{os.getuid()}/gdm/Xauthority"),
                Path.home() / ".Xauthority",
            )
        )
        for cand in candidates:
            if cand.is_file() and os.access(cand, os.R_OK):
                target["XAUTHORITY"] = str(cand)
                break
    return target


def task_env(*, hardware: bool) -> dict[str, str]:
    """Environment given to a task window. G1T_HARDWARE is always set explicitly ("0" for non-hardware tasks), so a
    value inherited by the tmux server can never arm a simulation / offline task for the real robot."""
    env = {"PYTHONUNBUFFERED": "1", "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "1"),
           "G1T_HARDWARE": "1" if hardware else "0"}
    disp = {k: os.environ[k] for k in ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY") if os.environ.get(k)}
    env.update(ensure_display_env(disp))
    return env


def start(name: str, cmd: list, *, hardware: bool = False) -> None:
    """Run `cmd` (cwd ROOT) in tmux window `name`; a finished window of the same name is replaced.
    Raises RuntimeError (nothing started) when tmux is missing, the task still runs, or tmux fails."""
    exe = tmux_bin()
    if exe is None:
        raise RuntimeError(TMUX_INSTALL_HINT)
    wins = task_windows()
    if name in wins:
        if not wins[name]["dead"]:
            raise RuntimeError(f"任务「{NAMES.get(name, name)}」仍在运行。")
        _tmux("kill-window", "-t", task_target(name))
    RUN.mkdir(parents=True, exist_ok=True)
    cmd = [str(c) for c in cmd]
    log_p = RUN / f"{name}.log"
    with open(log_p, "a", encoding="utf-8") as f:
        f.write(f"\n===== {time.strftime('%F %T')} start: {' '.join(cmd)}\n")
    env_args = [a for k, v in task_env(hardware=hardware).items() for a in ("-e", f"{k}={v}")]
    chan = f"g1-start-{name}-{os.getpid()}-{time.time_ns()}"
    pane_cmd = ["/bin/sh", "-c", _TASK_WRAPPER, "g1-task", exe, chan, *cmd]
    if _tmux("has-session", "-t", f"={TMUX_SESSION}").returncode == 0:
        r = _tmux("new-window", "-d", "-t", f"={TMUX_SESSION}:", "-n", name, "-c", str(ROOT), *env_args, *pane_cmd)
    else:
        r = _tmux("new-session", "-d", "-s", TMUX_SESSION, "-n", name, "-x", "220", "-y", "50", "-c", str(ROOT),
                  *env_args, *pane_cmd)
    if r.returncode != 0:
        raise RuntimeError(f"tmux 启动「{name}」失败：{r.stderr.strip()}")
    tgt = task_target(name)
    _tmux("set-option", "-w", "-t", tgt, "remain-on-exit", "on")
    _tmux("pipe-pane", "-t", tgt, f"exec cat >> {shlex.quote(str(log_p))}")
    _tmux("wait-for", "-S", chan)
    meta = {"name": name, "cmd": cmd, "hardware": bool(hardware), "started_unix": time.time()}
    tmp = RUN / f"{name}.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, RUN / f"{name}.json")


def _leave_copy_mode(tgt: str) -> None:
    """Keys sent while the pane is scrolled (tmux copy mode) would go to tmux, not to the task: leave it first."""
    r = _tmux("display-message", "-p", "-t", tgt, "#{pane_in_mode}")
    if r.returncode == 0 and r.stdout.strip() not in ("", "0"):
        _tmux("send-keys", "-t", tgt, "-X", "cancel")


def send(name: str, text: str) -> bool:
    """Type one line into the task (Ctrl+U first clears anything half-typed in the pane). False if not running."""
    if not running(name):
        return False
    tgt = task_target(name)
    _leave_copy_mode(tgt)
    ok = _tmux("send-keys", "-t", tgt, "C-u").returncode == 0
    ok = _tmux("send-keys", "-t", tgt, "-l", text).returncode == 0 and ok
    return _tmux("send-keys", "-t", tgt, "Enter").returncode == 0 and ok


def interrupt(name: str) -> bool:
    """Ctrl+C to the task's terminal (SIGINT to its foreground process group). False if not running."""
    if not running(name):
        return False
    tgt = task_target(name)
    _leave_copy_mode(tgt)
    return _tmux("send-keys", "-t", tgt, "C-c").returncode == 0


def attach_argv(name: str) -> list[str]:
    """argv that shows task window `name` in the current terminal (switch-client when already inside our server)."""
    exe = tmux_bin() or "tmux"
    inside = os.environ.get("TMUX", "").split(",")[0]
    if inside and Path(inside).name == TMUX_SOCKET:
        return [exe, "-L", TMUX_SOCKET, "switch-client", "-t", task_target(name)]
    return [exe, "-L", TMUX_SOCKET, "attach-session", "-t", task_target(name)]


def current_run_text(name: str, max_bytes: int = 400_000) -> str:
    p = RUN / f"{name}.log"
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    k2 = text.rfind(" start: ")
    k = text.rfind("===== ", 0, k2) if k2 >= 0 else -1
    return ANSI.sub("", text[k:] if k >= 0 else text).replace("\r\n", "\n").replace("\r", "\n")


def top_cpu(n: int = 4) -> list:
    try:
        out = subprocess.run(["top", "-b", "-n", "2", "-d", "0.5", "-o", "%CPU"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    block = out.split("PID USER")[-1].splitlines()[1:]
    rows = []
    for ln in block:
        f = ln.split()
        if len(f) >= 12:
            try:
                rows.append((float(f[8].replace(",", ".")), " ".join(f[11:])[:40], f[0]))
            except ValueError:
                pass
    return rows[:n]


def list_playable_videos(root: Path = ROOT, limit: int = 80) -> list[dict]:
    """List video artifacts inside `root` (newest first) for browser preview."""
    candidates: list[tuple[str, Path]] = []
    for ext in ("*.mp4", "*.webm"):
        for p in root.glob(ext):
            candidates.append(("根目录", p))
    sub_globs = (
        ("闭环仿真", root / "outputs" / "g1_teleop" / "closed_loop", "*.mp4"),
        ("闭环仿真", root / "outputs" / "g1_teleop" / "closed_loop", "*.webm"),
        ("闭环仿真", root / "outputs" / "g1_teleop" / "closed_loop", "*/*.mp4"),
        ("闭环仿真", root / "outputs" / "g1_teleop" / "closed_loop", "*/*.webm"),
        ("步态基准", root / "outputs" / "g1_teleop" / "walking_benchmark", "*.mp4"),
        ("步态基准", root / "outputs" / "g1_teleop" / "walking_benchmark", "*.webm"),
        ("视觉预览", root / "outputs" / "g1_teleop" / "vision", "*/video.mp4"),
        ("视觉预览", root / "outputs" / "g1_teleop" / "vision", "*/robot_preview.mp4"),
        ("重定向预览", root / "outputs" / "g1_teleop" / "retarget", "*/preview.mp4"),
    )
    for cat, base, pattern in sub_globs:
        if base.is_dir():
            for p in base.glob(pattern):
                candidates.append((cat, p))

    seen: set[Path] = set()
    rows: list[tuple[float, dict]] = []
    for cat, p in candidates:
        try:
            rp = p.resolve()
            if rp in seen or not rp.is_file():
                continue
            seen.add(rp)
            st_res = rp.stat()
            rel = rp.relative_to(root.resolve()).as_posix()
            label = p.name if cat == "根目录" else f"{p.parent.name}/{p.name}"
            rows.append((st_res.st_mtime, {
                "rel_path": rel,
                "name": label,
                "category": cat,
                "size_bytes": st_res.st_size,
                "mtime": st_res.st_mtime,
                "ext": p.suffix.lower(),
                "browser_native": p.suffix.lower() == ".webm",
            }))
        except (OSError, ValueError):
            continue
    rows.sort(key=lambda item: item[0], reverse=True)
    return [item for _, item in rows[:limit]]


def resolve_safe_video_path(rel_path: str, root: Path = ROOT) -> Path | None:
    """Resolve a user-supplied video path strictly inside `root`."""
    if not rel_path or rel_path.startswith("/"):
        return None
    try:
        root_res = root.resolve()
        cand = (root_res / rel_path).resolve()
        cand.relative_to(root_res)
    except (OSError, ValueError):
        return None
    if not cand.is_file() or cand.suffix.lower() not in {".mp4", ".webm"}:
        return None
    return cand


def live_view_info(path: Path | None = None, now: float | None = None) -> dict:
    """State of the vision live-preview JPEG: exists, age (s since last write) and stale flag (age > LIVE_STALE_S)."""
    p = LIVE_JPG if path is None else path
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return {"exists": False, "age_s": None, "stale": True, "mtime": None}
    age = max(0.0, (time.time() if now is None else now) - mtime)
    return {"exists": True, "age_s": round(age, 2), "stale": age > LIVE_STALE_S, "mtime": mtime}


def calib_pair_target() -> int:
    """configs/calibration.json capture.pair_target.extrinsics (0 = no pair quota)."""
    try:
        cfg = json.loads((ROOT / "g1_teleop" / "configs" / "calibration.json").read_text(encoding="utf-8"))
        return int(cfg["capture"].get("pair_target", {}).get("extrinsics", 0))
    except (OSError, ValueError, KeyError):
        return 0


def calib_ring_pairs() -> list[tuple[str, str]]:
    """configs/calibration.json capture.ring_pairs (adjacent reachable camera pairs)."""
    try:
        cfg = json.loads((ROOT / "g1_teleop" / "configs" / "calibration.json").read_text(encoding="utf-8"))
        return [tuple(str(x) for x in p) for p in cfg["capture"].get("ring_pairs", []) if len(p) == 2]
    except (OSError, ValueError, KeyError):
        return []


def calib_pair_status(serials, pair_counts: dict, target: int) -> dict:
    """Same rule as g1_teleop.tools.calib_capture.pair_status (that module needs cv2; the console runs on the system
    Python): ready = every camera has >= 2 partners with >= target shared bundles; todo prefers reachable adjacent
    ring pairs over diagonal pairs. tests/test_g1_launcher.py checks both give the same answer."""
    serials = sorted(serials)
    key = lambda a, b: "-".join(sorted((a, b)))  # noqa: E731
    s_set = set(serials)
    matched = [key(a, b) for a, b in calib_ring_pairs() if a in s_set and b in s_set and a != b]
    if matched and len(matched) >= len(serials):
        rkeys = list(dict.fromkeys(matched))
    elif len(serials) >= 4:
        rkeys = [key(serials[i], serials[(i + 1) % len(serials)]) for i in range(len(serials))]
    else:
        rkeys = [key(a, b) for i, a in enumerate(serials) for b in serials[i + 1:]]
    rset = set(rkeys)
    strong = {s: [t for t in serials if t != s and pair_counts.get(key(s, t), 0) >= target] for s in serials}
    todo = []
    for s in serials:
        if len(strong[s]) >= 2:
            continue
        cand = sorted(
            (t for t in serials if t != s and t not in strong[s]),
            key=lambda t: (0 if key(s, t) in rset else 1, -pair_counts.get(key(s, t), 0), t),
        )
        for t in cand[: 2 - len(strong[s])]:
            k = key(s, t)
            if k not in [x[0] for x in todo]:
                todo.append((k, pair_counts.get(k, 0)))
    return {"ready": bool(serials) and all(len(v) >= 2 for v in strong.values()), "strong": strong, "todo": todo,
            "target": target, "ring_pairs": rkeys}


def calib_suggested() -> dict:
    """Advisory capture counts from configs/calibration.json capture.suggested (not gates)."""
    try:
        cfg = json.loads((ROOT / "g1_teleop" / "configs" / "calibration.json").read_text(encoding="utf-8"))
        return {k: int(v) for k, v in cfg["capture"]["suggested"].items()}
    except (OSError, ValueError, KeyError):
        return {"intrinsics": 20, "extrinsics": 40, "floor": 3}


def calib_session_progress(session: str, root: Path | None = None) -> dict | None:
    """Saved bundles of a capture session: {phase: {"bundles": n, "per_camera": {serial: views with the board}}},
    plus "suggested" and "ready_to_solve" (every camera >= suggested intrinsics views, extrinsics and floor >= the
    suggested counts). None for an invalid session name. Reads only meta.json files."""
    if not CALIB_SESSION_RE.match(session or ""):
        return None
    base = (CALIB_DATA if root is None else root) / session
    out: dict = {"session": session, "exists": base.is_dir(), "suggested": calib_suggested(), "phases": {}}
    for phase, _ in CALIB_PHASES:
        n, per_cam, pairs = 0, {}, {}
        for mf in sorted((base / phase).glob("*/meta.json")):
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            n += 1
            seen = sorted(s for s, d in zip(m.get("serials", []), m.get("detected", [])) if d)
            for s, d in zip(m.get("serials", []), m.get("detected", [])):
                per_cam[s] = per_cam.get(s, 0) + int(bool(d))
            for i, a in enumerate(seen):
                for b in seen[i + 1:]:
                    pairs[f"{a}-{b}"] = pairs.get(f"{a}-{b}", 0) + 1
        out["phases"][phase] = {"bundles": n, "per_camera": per_cam, "pairs": pairs}
    sug, ph = out["suggested"], out["phases"]
    intr = ph["intrinsics"]["per_camera"]
    target = calib_pair_target()
    ext = ph["extrinsics"]
    ps = calib_pair_status(list(ext["per_camera"]), ext["pairs"], target) if target else None
    out["extrinsics_pairs"] = ps
    ext_ok = (ps["ready"] if ps is not None else ext["bundles"] >= sug.get("extrinsics", 0))
    out["ready_to_solve"] = bool(intr and min(intr.values()) >= sug.get("intrinsics", 0) and ext_ok
                                 and ph["floor"]["bundles"] >= sug.get("floor", 1))
    out["can_solve"] = bool(intr and ph["extrinsics"]["bundles"] > 0 and ph["floor"]["bundles"] > 0)
    return out


def parse_calib_report(session: str, root: Path | None = None, min_mtime: float = 0.0) -> dict | None:
    """Summary of outputs/g1_teleop/calibration/<session>/calibration_report.json (calibrate_rig output)."""
    if not CALIB_SESSION_RE.match(session or ""):
        return None
    d = (CALIB_OUT if root is None else root) / session
    p = d / "calibration_report.json"
    try:
        if p.stat().st_mtime < min_mtime:
            return None
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    gates = (r.get("gates") or {}).get("results") or []
    cov = r.get("coverage") or {}
    return {
        "dir": str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d),
        "mtime": p.stat().st_mtime,
        "passed": bool(gates) and all(g.get("passed") for g in gates),
        "gates": [{"gate": g.get("gate"), "camera": g.get("camera"), "value": g.get("value"),
                   "limit": g.get("limit"), "passed": bool(g.get("passed"))} for g in gates],
        "failures": r.get("failures") or [],
        "worst_views": ((r.get("recapture") or {}).get("worst_views") or [])[:5],
        "rig_written": (d / "physical_cameras.json").exists(),
        "full_body_cameras_at_target": cov.get("full_body_cameras_at_target"),
    }


def parse_probe_json(probe_path: Path | None = None, min_mtime: float = 0.0) -> dict | None:
    """Parse robot_probe summary JSON if available and fresh."""
    p = probe_path or (ROOT / "outputs" / "g1_robot" / "real_robot_probe.json")
    try:
        if min_mtime and p.stat().st_mtime < min_mtime:
            return None
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    ls, sr = r.get("latest_state", {}) or {}, r.get("startup_readiness", {}) or {}
    return {
        "lowstate_hz": r.get("lowstate_hz", 0),
        "lowstate_crc_bad": r.get("lowstate_crc_bad", -1),
        "motor_error_joints": ls.get("motor_error_joints") or [],
        "max_motor_temp_c": ls.get("max_motor_temp_c"),
        "tilt_deg": ls.get("tilt_deg"),
        "ready": bool(sr.get("ready_for_powered_ramp")),
        "fault": sr.get("fault"),
        "ai_active": (r.get("motion_switcher") or {}).get("name") == "ai",
    }


def parse_ctrl_stats_json(stats_path: Path | None = None) -> dict | None:
    """Parse controller statistics JSON written by run_robot."""
    if stats_path is None:
        try:
            stats_path = Path(json.loads((RUN / "ctrl_paths.json").read_text(encoding="utf-8"))["stats"])
        except (OSError, ValueError, KeyError):
            return None
    try:
        s = json.loads(stats_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    s["_file_name"] = stats_path.name
    return s


def parse_sim_eval_json(meta: dict | None = None) -> dict | None:
    """Parse latest vision_to_physics or walking_benchmark summary JSON."""
    if meta is None:
        try:
            meta = json.loads((RUN / "sim_eval_paths.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    sum_p = Path(meta.get("summary", ""))
    vid_p = Path(meta.get("video", "")) if meta.get("video") else None
    vid_rel = None
    if vid_p and vid_p.exists():
        try:
            vid_rel = vid_p.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            vid_rel = None
    out = {
        "kind": meta.get("kind"),
        "dir": meta.get("dir"),
        "video_rel": vid_rel,
        "data": None,
    }
    if sum_p.exists():
        try:
            out["data"] = json.loads(sum_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return out


STOP_HINT = "急停：遥控器 L2+B（首选）· 任意终端 teleopctl d · 控制器窗口输入 d 回车"
ROBAN_STOP_HINT = "Roban 急停：手柄 X 切回 amp / LB+B 冻结双臂 / 机身急停（首选）· 任意终端 teleopctl d · 窗口输入 d 或 q 回车"


def current_ctrl_info() -> dict:
    """Read outputs/launcher/ctrl_paths.json safely (returns {} if absent or unreadable)."""
    try:
        data = json.loads((RUN / "ctrl_paths.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def current_ctrl_robot_kind() -> str:
    """Return 'roban' when the active/latest controller task is Roban 2.2, else 'g1'."""
    info = current_ctrl_info()
    if info.get("robot_kind") == "roban":
        return "roban"
    try:
        meta = json.loads((RUN / "ctrl.json").read_text(encoding="utf-8"))
        cmd = meta.get("cmd") if isinstance(meta, dict) else []
        if any("roban_wifi_relay.py" in str(tok) for tok in (cmd or [])):
            return "roban"
    except (OSError, ValueError):
        pass
    return "g1"


def current_ctrl_g1_mode() -> str:
    """Return 'decoupled', 'home', or 'wbc' for the active/latest G1 controller task."""
    info = current_ctrl_info()
    gm = str(info.get("g1_mode") or "").strip().lower()
    if gm in ("decoupled", "home", "wbc"):
        return gm
    try:
        meta = json.loads((RUN / "ctrl.json").read_text(encoding="utf-8"))
        cmd = " ".join(str(tok) for tok in (meta.get("cmd") or []))
        if "run_g1_decoupled" in cmd:
            return "decoupled"
        if "g1_home" in cmd:
            return "home"
    except (OSError, ValueError):
        pass
    return "wbc"


def _task_meta(name: str, win: dict | None) -> dict:
    try:
        meta = json.loads((RUN / f"{name}.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            meta = {}
    except (OSError, ValueError):
        meta = {}
    cmd = meta.get("cmd") if isinstance(meta.get("cmd"), list) else []
    return {
        "running": bool(win is not None and not win["dead"]),
        "exit_code": win["exit_code"] if win is not None and win["dead"] else None,
        "started_unix": meta.get("started_unix"),
        "hardware": meta.get("hardware"),
        "cmd": " ".join(str(c) for c in cmd),
        "args": [str(c) for c in cmd],
    }


def _arg_after(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def ctrl_waiting_yes(ctrl_txt: str | None = None) -> bool:
    """The current controller run printed its "type 'yes'" power-up prompt and has not entered any phase yet."""
    txt = current_run_text("ctrl", 300_000) if ctrl_txt is None else ctrl_txt
    return "type 'yes'" in txt and re.search(r"phase [A-Z_]+", txt) is None


def get_console_state(log_name: str = "ctrl", probe_started: float = 0.0, calib_session: str = "") -> dict:
    """Read-only state snapshot for the web monitor (never starts, stops or types into anything)."""
    wins = task_windows()
    tasks = {n: _task_meta(n, wins.get(n)) for n in NAMES}
    st = {n: tasks[n]["running"] for n in NAMES}
    stream_txt = current_run_text("stream", 200_000) if st["stream"] else ""
    vs = parse_stream_tracking_status(stream_txt) if st["stream"] else None
    stream_ready = bool(
        st["stream"] and (
            "seq " in stream_txt or "run " in stream_txt
            or "[udp-csv] frame=" in stream_txt
            or "[roban_heft_bridge]" in stream_txt
            or Path("/dev/shm/g1_teleop_reference").exists()
            or Path("/dev/shm/g1_teleop_reference_smpl").exists()
        )
    )

    ctrl_txt = current_run_text("ctrl", 300_000) if (st["ctrl"] or log_name == "ctrl") else ""
    phases = re.findall(r"phase ([A-Z_]+)", ctrl_txt)
    phase = phases[-1] if phases else None
    waiting_yes = bool(st["ctrl"] and ctrl_waiting_yes(ctrl_txt))
    pre = re.findall(r"PRE-POWER CHECK: status=(\S+)", ctrl_txt)

    cal_txt = current_run_text("calib", 100_000) if (st["calib"] or log_name == "calib") else ""
    cal_tips = re.findall(r"\[提示\] (.+)", cal_txt)
    calib_session = calib_session or _arg_after(tasks["calib"]["args"], "--session") or ""
    calib_phase = _arg_after(tasks["calib"]["args"], "--phase")

    safe_log_name = log_name if log_name in NAMES else "ctrl"
    log_text = current_run_text(safe_log_name, 120_000)
    if len(log_text) > 36_000:
        log_text = log_text[-36_000:]

    sp_info = current_stream_info() if st["stream"] else {}
    st_route = infer_route_from_stream_info(sp_info) if st["stream"] else None
    if st_route == "roban":
        st_bus = str(sp_info.get("bus") or _stream_bus() or "udp://<roban>:28766")
    elif st_route in TELEOP_ROUTES:
        st_bus = TELEOP_ROUTES[st_route]["bus_display"]
    elif st_route == "smpl_v1":
        st_bus = "/dev/shm/g1_teleop_reference_smpl"
    else:
        st_bus = "/dev/shm/g1_teleop_reference"

    ctrl_info = current_ctrl_info()
    ctrl_kind = current_ctrl_robot_kind() if (st["ctrl"] or ctrl_info.get("robot_kind") == "roban") else "g1"
    is_roban_active = (st["ctrl"] and ctrl_kind == "roban") or (not st["ctrl"] and st["stream"] and st_route == "roban")
    return {
        "tmux": {"available": tmux_bin() is not None, "socket": TMUX_SOCKET, "session": TMUX_SESSION,
                 "hint": None if tmux_bin() is not None else TMUX_INSTALL_HINT},
        "stop_hint": ROBAN_STOP_HINT if is_roban_active else STOP_HINT,
        "running": st,
        "tasks": {n: {k: v for k, v in t.items() if k != "args"} for n, t in tasks.items()},
        "names": NAMES,
        "routes": [
            {k: TELEOP_ROUTES[rid][k] for k in ("id", "num", "short", "badge", "label", "metrics", "caution",
                                                 "sim_only", "bus_display", "cmd_go", "cmd_stream", "cmd_ctrl")}
            for rid in TELEOP_ROUTE_ORDER
        ],
        "live_view": live_view_info(),
        "vision": {
            "running": st["stream"],
            "ready": stream_ready,
            "status": vs[0] if vs else ("initializing" if st["stream"] else "stopped"),
            "tracking_frac": vs[1] if vs else None,
            "route": st_route,
            "route_label": route_label(st_route) if st_route else None,
            "bus_display": st_bus,
        },
        "ctrl": {
            "running": st["ctrl"],
            "robot_kind": ctrl_kind,
            "g1_mode": None if ctrl_kind == "roban" else current_ctrl_g1_mode(),
            "roban": ({k: ctrl_info.get(k) for k in ("target", "target_label", "mode", "relay_mode", "onboard_ip", "udp_port")}
                      if ctrl_kind == "roban" else None),
            "phase": phase,
            "phase_cn": PHASE_CN.get(phase, phase) if phase else ("等待确认上力（在控制器窗口输入 yes）" if waiting_yes
                                                                 else ("启动中" if st["ctrl"] else "未运行")),
            "waiting_yes": waiting_yes,
            "precheck": pre[-1] if pre else None,
            "deadline_left_s": ctrl_deadline_left_s(ctrl_txt) if st["ctrl"] else None,
            "parsed_result": None if (st["ctrl"] or ctrl_kind == "roban") else parse_ctrl_stats_json(),
        },
        "probe": {
            "running": st["probe"],
            "parsed": None if st["probe"] else parse_probe_json(min_mtime=probe_started),
        },
        "sim_eval": {
            "running": st["sim_eval"],
            "parsed": None if st["sim_eval"] else parse_sim_eval_json(),
        },
        "calib": {
            "running": st["calib"],
            "phase": calib_phase,
            "tip": cal_tips[-1] if cal_tips else None,
            "solve_running": st["calib_solve"],
            "session": calib_session_progress(calib_session) if calib_session else None,
            "report": None if st["calib_solve"] or not calib_session else parse_calib_report(calib_session),
        },
        "preview": {
            "running": st["preview"],
        },
        "calib_guide": CALIB_GUIDE,
        "videos": list_playable_videos(),
        "log": {"name": safe_log_name, "text": log_text},
    }


def calib_board() -> dict:
    """Board of configs/calibration.json (default values for the solve form; the operator must measure them)."""
    try:
        b = json.loads((ROOT / "g1_teleop" / "configs" / "calibration.json").read_text(encoding="utf-8"))["board"]
        return {"pattern": list(b["pattern"]), "square_mm": float(b["square_mm"]), "thickness_mm": float(b["thickness_mm"])}
    except (OSError, ValueError, KeyError):
        return {"pattern": [11, 8], "square_mm": 45.0, "thickness_mm": 3.0}


def build_calib_capture_cmd(phase: str, session: str, *, no_window: bool = True,
                            exposure_us: float | None = None, still_s: float | None = None,
                            reuse_intrinsics: str | None = None) -> list:
    cmd = [str(VIS_PY), "-m", "g1_teleop.tools.calib_capture", "--phase", phase, "--session", session,
           "--live-jpg", str(LIVE_JPG)]
    if exposure_us is not None:
        cmd += ["--exposure-us", f"{float(exposure_us):g}"]
    if still_s is not None:
        cmd += ["--still-s", f"{float(still_s):g}"]
    if reuse_intrinsics:
        cmd += ["--reuse-intrinsics", str(reuse_intrinsics)]
    if no_window:
        cmd.append("--no-window")
    return cmd


def build_calib_solve_cmd(session: str, square_mm: float, thickness_mm: float) -> list:
    return [str(VIS_PY), "-m", "g1_teleop.tools.calibrate_rig", "--session", str(CALIB_DATA / session),
            "--square-mm", f"{square_mm:g}", "--board-thickness-mm", f"{thickness_mm:g}"]


def ctrl_deadline_left_s(ctrl_txt: str, now: float | None = None) -> float | None:
    """Seconds until the controller's --duration-s safe stop, from its "timer started: safe stop at wall T" line;
    None when the run has no timer (or the line has not been printed yet)."""
    m = re.findall(r"timer started: safe stop at wall ([0-9.]+)", ctrl_txt or "")
    if not m:
        return None
    return float(m[-1]) - (time.time() if now is None else now)


def _camera_busy_for(me: str) -> str | None:
    busy = [NAMES[n] for n in CAMERA_USERS if n != me and running(n)]
    return f"相机正被「{'、'.join(busy)}」占用，请先停止它。" if busy else None


# ---- Wi-Fi session: controller on the onboard computer, reference over UDP (configs/real_robot.json wifi_session) ----
LINKS = ("wired", "wifi")


def wifi_cfg() -> dict:
    cfg = json.loads((ROOT / "g1_teleop" / "configs" / "real_robot.json").read_text(encoding="utf-8"))
    w = dict(cfg["runner"]["wifi_session"])
    for k in ("ssh_host", "onboard_ip", "remote_dir", "remote_python", "iface", "udp_port"):
        if w.get(k) in (None, ""):
            raise ValueError(f"configs/real_robot.json runner.wifi_session.{k} is missing")
    return w


def wifi_publish_bus(w: dict | None = None) -> str:
    w = w or wifi_cfg()
    return f"udp://{w['onboard_ip']}:{int(w['udp_port'])}"


def wifi_subscribe_bus(w: dict | None = None) -> str:
    w = w or wifi_cfg()
    return f"udp://0.0.0.0:{int(w['udp_port'])}"


def _remote_dir_shell(remote_dir: str) -> str:
    """'~/x' -> '"$HOME"/x' so the remote shell expands it while the rest stays quoted."""
    if remote_dir == "~":
        return '"$HOME"'
    if remote_dir.startswith("~/"):
        return '"$HOME"/' + shlex.quote(remote_dir[2:])
    return shlex.quote(remote_dir)


def _ssh_base(w: dict, *, tty: bool) -> list[str]:
    return ["ssh", *(["-tt"] if tty else []), "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
            "-o", f"ServerAliveInterval={int(w.get('ssh_alive_interval_s', 2))}",
            "-o", f"ServerAliveCountMax={int(w.get('ssh_alive_count', 5))}", str(w["ssh_host"])]


def wifi_remote_cmd(local_cmd: list, w: dict | None = None) -> tuple[list[str], list[tuple[str, Path]]]:
    """Turn a local robot command (`<python> -m g1_teleop.tools.run_robot|robot_probe ...`) into the ssh command that
    runs it on the onboard computer: remote python, --target onboard, --iface, the UDP subscriber bus (a 'none' bus
    stays none), output files under remote_dir/outputs/g1_robot/. Returns (ssh argv, [(remote path relative to
    remote_dir, local path)]) for the files to copy back after the run (fetch_remote_files)."""
    w = w or wifi_cfg()
    args = [str(c) for c in local_cmd[1:]]
    fetch: list[tuple[str, Path]] = []

    def set_opt(flag: str, value: str) -> None:
        if flag in args:
            args[args.index(flag) + 1] = value
        else:
            args.extend([flag, value])
    set_opt("--target", "onboard")
    set_opt("--iface", str(w["iface"]))
    if "--bus" in args and args[args.index("--bus") + 1] != "none":
        set_opt("--bus", wifi_subscribe_bus(w))
    for flag in ("--stats-out", "--log", "--out"):
        if flag in args:
            local = Path(args[args.index(flag) + 1])
            rel = f"outputs/g1_robot/{local.name}"
            args[args.index(flag) + 1] = rel
            fetch.append((rel, local if local.is_absolute() else ROOT / local))
    remote = (f"cd {_remote_dir_shell(str(w['remote_dir']))} && mkdir -p outputs/g1_robot && "
              f"exec env G1T_HARDWARE=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 "
              f"{shlex.quote(str(w['remote_python']))} {shlex.join(args)}")
    return [*_ssh_base(w, tty=True), remote], fetch


def ssh_check(w: dict | None = None) -> tuple[bool, str]:
    """Key-based (BatchMode) ssh to the onboard computer; (ok, message)."""
    w = w or wifi_cfg()
    try:
        r = subprocess.run([*_ssh_base(w, tty=False), "true"], capture_output=True, text=True, timeout=15.0)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    return r.returncode == 0, (r.stderr.strip() or f"ssh exit {r.returncode}")


def sync_onboard_code(w: dict | None = None) -> tuple[bool, str]:
    """Copy g1_teleop/ (code + configs, no caches) to remote_dir/g1_teleop/ so the onboard controller runs the same
    code as this workstation. Never deletes remote files (no --delete)."""
    w = w or wifi_cfg()
    ssh = " ".join(shlex.quote(a) for a in _ssh_base(w, tty=False)[:-1])
    dst = f"{w['ssh_host']}:{str(w['remote_dir']).rstrip('/')}/g1_teleop/"
    cmd = ["rsync", "-a", "--exclude", "__pycache__", "--exclude", "*.pyc", "-e", ssh, f"{ROOT / 'g1_teleop'}/", dst]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120.0)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    return r.returncode == 0, (r.stderr.strip() or "ok")


def fetch_remote_files(pairs: list, w: dict | None = None) -> list[str]:
    """Copy (remote path relative to remote_dir, local path) pairs back with scp; returns error messages."""
    w = w or wifi_cfg()
    errs = []
    base = _ssh_base(w, tty=False)
    opts = [a for a in base[1:-1]]
    rdir = str(w["remote_dir"]).rstrip("/")
    for rel, local in pairs:
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        try:
            r = subprocess.run(["scp", "-q", *opts, f"{w['ssh_host']}:{rdir}/{rel}", str(local)],
                               capture_output=True, text=True, timeout=300.0)
        except (OSError, subprocess.SubprocessError) as exc:
            errs.append(f"{rel}: {exc}")
            continue
        if r.returncode != 0:
            errs.append(f"{rel}: {r.stderr.strip() or r.returncode}")
    return errs


def _stream_bus() -> str | None:
    """--bus of the vision stream task as last started (None if unknown)."""
    try:
        cmd = json.loads((RUN / "stream.json").read_text(encoding="utf-8")).get("cmd") or []
    except (OSError, ValueError):
        return None
    if "--bus" in cmd and cmd.index("--bus") + 1 < len(cmd):
        return cmd[cmd.index("--bus") + 1]
    if "--udp-to" in cmd and cmd.index("--udp-to") + 1 < len(cmd):
        val = str(cmd[cmd.index("--udp-to") + 1])
        return val if val.startswith("udp://") else f"udp://{val}"
    return None


# ---- Roban 2.2 (roban_s17) Wi-Fi UDP + onboard relay helpers (configs/real_robot_roban.json) --------------------
ROBAN_MODE_ORDER = ("stand_test", "arm", "heft", "decoupled")
ROBAN_MODE_ALIASES = {
    "1": "stand_test", "stand_test": "stand_test", "stand-test": "stand_test", "stand": "stand_test",
    "2": "arm", "arm": "arm", "arms": "arm",
    "3": "heft", "heft": "heft", "heft_pico": "heft", "whole_body": "heft", "body": "heft",
    "4": "decoupled", "decoupled": "decoupled", "amp_walk": "decoupled", "amp-walk": "decoupled",
    "walk_arm": "decoupled", "walk-arm": "decoupled", "vel_arm": "decoupled", "vel-arm": "decoupled",
}


def roban_cfg() -> dict:
    """Load g1_teleop/configs/real_robot_roban.json (isolated from G1 real_robot.json)."""
    return json.loads((CFG_DIR / "real_robot_roban.json").read_text(encoding="utf-8"))


def roban_target_cfg(target: str | None = None) -> dict:
    """Resolve Roban target deployment config ('roban2' default, or 'roban')."""
    cfg = roban_cfg()
    targets = cfg.get("targets") or {}
    key = str(target or cfg.get("default_target") or "roban2").strip().lower()
    if key not in targets:
        choices = " / ".join(sorted(targets))
        raise ValueError(f"未知 Roban 目标机：{target!r}（可选：{choices}）")
    t = dict(targets[key])
    for req in ("ssh_host", "onboard_ip", "udp_port", "remote_relay_path", "remote_python"):
        if t.get(req) in (None, ""):
            raise ValueError(f"configs/real_robot_roban.json targets.{key}.{req} is missing")
    t["target"] = key
    t.setdefault("label", f"{key} ({t['onboard_ip']})")
    return t


def roban_mode_cfg(mode: str) -> dict:
    """Resolve Roban mode ('stand-test' / 'arm' / 'heft' / 'decoupled') into its config dict."""
    key = ROBAN_MODE_ALIASES.get(str(mode or "").strip().lower())
    cfg = roban_cfg()
    modes = cfg.get("modes") or {}
    if key is None or key not in modes:
        raise ValueError(f"未知 Roban 模式：{mode!r}（可选：stand-test / arm / heft / decoupled）")
    m = dict(modes[key])
    m["mode"] = key
    return m


def roban_udp_bus(target: str | None = None) -> str:
    t = roban_target_cfg(target)
    return f"udp://{t['onboard_ip']}:{int(t['udp_port'])}"


def roban_ssh_check(target: str | None = None) -> tuple[bool, str]:
    """Key-based (BatchMode) SSH check to the selected Roban target."""
    t = roban_target_cfg(target)
    return ssh_check(t)


def roban_sync_relay(target: str | None = None) -> tuple[bool, str]:
    """Copy local scripts/roban_wifi_relay.py to the target Roban's remote_relay_path via scp (BatchMode)."""
    cfg = roban_cfg()
    t = roban_target_cfg(target)
    local_rel = str((cfg.get("relay") or {}).get("local_script") or "scripts/roban_wifi_relay.py")
    local_p = ROOT / local_rel
    if not local_p.is_file():
        return False, f"本地中继脚本不存在：{local_p}"
    base = _ssh_base(t, tty=False)
    opts = [a for a in base[1:-1]]
    dst = f"{t['ssh_host']}:{t['remote_relay_path']}"
    try:
        r = subprocess.run(["scp", "-q", *opts, str(local_p), dst], capture_output=True, text=True, timeout=30.0)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    return r.returncode == 0, (r.stderr.strip() or "ok")


def roban_remote_ctl(ctl_cmd: str, target: str | None = None, *, timeout_s: float = 15.0) -> tuple[bool, str]:
    """Run one-shot `roban_wifi_relay.py --ctl <cmd>` on the selected Roban over SSH (BatchMode)."""
    t = roban_target_cfg(target)
    remote_script = _remote_dir_shell(str(t["remote_relay_path"]))
    remote = f"{shlex.quote(str(t['remote_python']))} {remote_script} --ctl {shlex.quote(str(ctl_cmd))}"
    try:
        r = subprocess.run([*_ssh_base(t, tty=False), remote], capture_output=True, text=True, timeout=float(timeout_s))
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    out = ((r.stdout or "") + ("\n" + r.stderr if r.stderr else "")).strip()
    return r.returncode == 0, out


def roban_runtime_cfg(target: str | None = None) -> dict:
    """Resolve Roban onboard runtime launch & RPC parameters from configs/real_robot_roban.json."""
    cfg = roban_cfg()
    t = roban_target_cfg(target)
    rt = dict(cfg.get("onboard_runtime") or {})
    if isinstance(t.get("onboard_runtime"), dict):
        rt.update(t["onboard_runtime"])
    rt.setdefault("lejulab_root", "~/Lejulab_ARM")
    rt.setdefault("robot_version_num", 17)
    rt.setdefault("tmux_session", "lejulab_runtime")
    rt.setdefault("launch_script", "src/leju_launch/scripts/launch_real.sh")
    rt.setdefault("controller_manager_config", "/root/.config/lejulab/auto_start_config/current/controller_manager.yaml")
    rt.setdefault(
        "fallback_controller_manager_config",
        f"{rt['lejulab_root']}/src/leju-controllers/leju-rl-controller/config/{int(rt['robot_version_num'])}/controller_manager.yaml",
    )
    rt.setdefault("stand_controller", "amp")
    rt.setdefault("ready_timeout_s", 45.0)
    rt.setdefault("stand_timeout_s", 25.0)
    rt.setdefault("poll_interval_s", 1.0)
    rt.setdefault("rpc_timeout_s", 2.0)
    rt.setdefault("rpc_settle_s", 0.4)
    return rt


def _parse_last_json_obj(text: str) -> dict | None:
    for line in reversed((text or "").splitlines()):
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def roban_runtime_state(target: str | None = None, *, timeout_s: float = 12.0) -> dict:
    """Query Roban onboard `GetRuntimeState` (+ `GetControllerState`) via `roban_wifi_relay.py --runtime-state`."""
    t = roban_target_cfg(target)
    rt = roban_runtime_cfg(t["target"])
    remote_script = _remote_dir_shell(str(t["remote_relay_path"]))
    rpc_to = float(rt.get("rpc_timeout_s", 2.0))
    rpc_settle = float(rt.get("rpc_settle_s", 0.4))
    remote = (
        f"{shlex.quote(str(t['remote_python']))} {remote_script} "
        f"--runtime-state --rpc-timeout-s {rpc_to:g} --rpc-settle-s {rpc_settle:g} "
        f"--lejulab-root {_remote_dir_shell(str(rt['lejulab_root']))}"
    )
    base_fail = {
        "ok": False,
        "reachable": False,
        "data_ready": False,
        "hardware_state": None,
        "hardware_name": "Unreachable",
        "lifecycle_state": None,
        "lifecycle_name": "",
        "current_controller": "",
        "arm_mode": None,
        "arm_mode_name": "",
        "waist_mode": None,
        "waist_mode_name": "",
        "controller_transitioning": False,
        "available_controllers": [],
        "error": "",
    }
    try:
        r = subprocess.run([*_ssh_base(t, tty=False), remote], capture_output=True, text=True, timeout=float(timeout_s))
    except (OSError, subprocess.SubprocessError) as exc:
        base_fail["error"] = f"SSH 查询板载状态失败：{exc}"
        return base_fail
    parsed = _parse_last_json_obj(r.stdout or "")
    if parsed is None:
        raw = ((r.stdout or "") + ("\n" + r.stderr if r.stderr else "")).strip()
        base_fail["error"] = f"无法解析板载状态 JSON（exit={r.returncode}）：{raw[:300]}"
        return base_fail
    out = dict(base_fail)
    out.update(parsed)
    out["ok"] = r.returncode == 0
    return out


def roban_runtime_process_status(target: str | None = None, *, timeout_s: float = 10.0) -> dict:
    """Inspect onboard sudo/RouDi/tmux/hardware processes and recent runtime log/error excerpt (read-only)."""
    t = roban_target_cfg(target)
    rt = roban_runtime_cfg(t["target"])
    sess = shlex.quote(str(rt["tmux_session"]))
    remote_sh = (
        f"SESS={sess}; "
        'SUDO_OK=0; sudo -n true 2>/dev/null && SUDO_OK=1; '
        'ROUDI=0; pgrep -x iox-roudi >/dev/null 2>&1 && ROUDI=1; '
        'HW=0; pgrep -x leju-hardware >/dev/null 2>&1 && HW=1; '
        'RL=0; pgrep -f "[r]un_rl_controller" >/dev/null 2>&1 && RL=1; '
        'TMUX_EX=0; if [ "$SUDO_OK" = "1" ]; then sudo -n tmux has-session -t "$SESS" 2>/dev/null && TMUX_EX=1; fi; '
        'BOOT_LOG=/tmp/lejulab_runtime_boot.log; '
        'LAST_LOG=""; '
        'if [ "$SUDO_OK" = "1" ]; then '
        '  LAST_LOG="$(sudo -n sh -c \'ls -1dt /root/.ros/lejulab/stdout/*/stdout.log 2>/dev/null | head -n 1\')"; '
        'fi; '
        'SRC=""; '
        'if [ -s "$BOOT_LOG" ] && [ -n "$LAST_LOG" ]; then '
        '  MT_B="$(stat -c %Y "$BOOT_LOG" 2>/dev/null || echo 0)"; '
        '  MT_L="$(sudo -n stat -c %Y "$LAST_LOG" 2>/dev/null || echo 0)"; '
        '  if [ "$((MT_B + 5))" -ge "$MT_L" ]; then SRC="$BOOT_LOG"; else SRC="$LAST_LOG"; fi; '
        'elif [ -s "$BOOT_LOG" ]; then SRC="$BOOT_LOG"; '
        'elif [ -n "$LAST_LOG" ]; then SRC="$LAST_LOG"; fi; '
        'printf "SUDO_OK=%s ROUDI=%s TMUX_EX=%s HW=%s RL=%s LOG_PATH=%s\\n" "$SUDO_OK" "$ROUDI" "$TMUX_EX" "$HW" "$RL" "$SRC"; '
        'NOISE="mic wake-up|mic device:|negotiated: rate=16000|1024 bytes/frame|Hand state unavailable|Revo2HandController|Arm-Twist requires Pinocchio|Failed to initialize controller .arm_twist.|MISMATCH\\(warn\\)|固件版本不匹配\\(仅警告\\)|CAN FD broadcast clear error sent"; '
        'ERRPAT="\\[ERROR\\]|\\[FATAL\\]|MotorUnavailable|保护模式|电机不可用|Disable failed|Enable failed|Fault 0x|过流|过压|欠压|过温|堵转|Segmentation fault|core dumped|Aborted|Required node|exited \\([1-9]|Failed to |CAN fault|Bus off|emergency|e-?stop|Traceback|RuntimeError|Permission denied|No such file"; '
        'DUMP_LOG() { '
        '  if [ -n "$SRC" ]; then '
        '    if [ "$SRC" = "$BOOT_LOG" ] && [ -r "$SRC" ]; then tail -n 2000 "$SRC" 2>/dev/null; '
        '    elif [ "$SUDO_OK" = "1" ]; then sudo -n tail -n 2000 "$SRC" 2>/dev/null; fi; '
        '  elif [ "$SUDO_OK" = "1" ] && [ "$TMUX_EX" = "1" ]; then '
        '    sudo -n tmux capture-pane -pt "$SESS" -S -1500 2>/dev/null; '
        '  fi; '
        '}; '
        'echo "===TAIL==="; '
        'DUMP_LOG | grep -a -vE "$NOISE" | tail -n 30 || true; '
        'echo "===ERRORS==="; '
        'DUMP_LOG | grep -a -vE "$NOISE" | grep -a -iE "$ERRPAT" | tail -n 60 || true'
    )
    res = {
        "ok": False,
        "sudo_ok": False,
        "roudi_running": False,
        "tmux_exists": False,
        "hw_running": False,
        "rl_running": False,
        "log_path": "",
        "log_tail": "",
        "log_errors": "",
        "error": "",
    }
    try:
        r = subprocess.run([*_ssh_base(t, tty=False), remote_sh], capture_output=True, text=True, timeout=float(timeout_s))
    except (OSError, subprocess.SubprocessError) as exc:
        res["error"] = str(exc)
        return res
    stdout = r.stdout or ""
    head, _, rest = stdout.partition("===TAIL===")
    tail_part, _, err_part = rest.partition("===ERRORS===")
    kv = {}
    for tok in head.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
    res["ok"] = r.returncode == 0 and bool(kv)
    res["sudo_ok"] = kv.get("SUDO_OK") == "1"
    res["roudi_running"] = kv.get("ROUDI") == "1"
    res["tmux_exists"] = kv.get("TMUX_EX") == "1"
    res["hw_running"] = kv.get("HW") == "1"
    res["rl_running"] = kv.get("RL") == "1"
    res["log_path"] = kv.get("LOG_PATH", "")
    res["log_tail"] = tail_part.strip()
    res["log_errors"] = err_part.strip()
    if not res["ok"]:
        res["error"] = (r.stderr or stdout).strip()[:300]
    return res


def roban_launch_runtime(target: str | None = None, *, timeout_s: float = 15.0) -> tuple[bool, str]:
    """Start Roban onboard `launch_real.sh --auto-start` in root tmux session `lejulab_runtime` (SSH BatchMode)."""
    t = roban_target_cfg(target)
    rt = roban_runtime_cfg(t["target"])
    root = _remote_dir_shell(str(rt["lejulab_root"]))
    rver = shlex.quote(str(int(rt["robot_version_num"])))
    sess = shlex.quote(str(rt["tmux_session"]))
    launch_rel = shlex.quote(str(rt["launch_script"]))
    cfg_main = _remote_dir_shell(str(rt["controller_manager_config"]))
    cfg_fb = _remote_dir_shell(str(rt["fallback_controller_manager_config"]))

    remote_sh = (
        "set -u; "
        f"ROOT={root}; RVER={rver}; SESS={sess}; LAUNCH=\"$ROOT/\"{launch_rel}; "
        f"CFG_MAIN={cfg_main}; CFG_FB={cfg_fb}; "
        'if ! sudo -n true 2>/dev/null; then echo "ERR:目标机未配置免密 sudo（无法远程拉起 launch_real.sh）"; exit 1; fi; '
        'if ! pgrep -x iox-roudi >/dev/null 2>&1; then echo "ERR:板载 iox-roudi 共享内存服务未运行（请先检查 systemctl status leju-roudi）"; exit 1; fi; '
        'if ! command -v tmux >/dev/null 2>&1; then echo "ERR:目标机缺少 tmux"; exit 1; fi; '
        'if sudo -n tmux has-session -t "$SESS" 2>/dev/null || pgrep -x leju-hardware >/dev/null 2>&1 || pgrep -f "[r]un_rl_controller" >/dev/null 2>&1; then '
        '  echo "OK:already_running"; exit 0; '
        'fi; '
        'if [ ! -f "$LAUNCH" ]; then echo "ERR:未找到板载启动脚本 $LAUNCH"; exit 1; fi; '
        'CFG=""; '
        'if sudo -n test -f "$CFG_MAIN"; then CFG="$CFG_MAIN"; '
        'elif sudo -n test -f "$CFG_FB"; then CFG="$CFG_FB"; '
        'else echo "ERR:未找到 controller_manager.yaml（$CFG_MAIN / $CFG_FB）"; exit 1; fi; '
        'sudo -n rm -f /tmp/lejulab_runtime_boot.log 2>/dev/null || true; '
        'INNER="export HOME=/root ROBOT_VERSION=$RVER LEJULAB_WS_ROOT=$ROOT; cd \\"$ROOT\\" && exec bash \\"$LAUNCH\\" --robot-version \\"$RVER\\" --auto-start --config \\"$CFG\\""; '
        'if ! sudo -n -H tmux new-session -d -s "$SESS" /bin/bash -lc "$INNER"; then '
        '  echo "ERR:tmux new-session 启动失败"; exit 1; '
        'fi; '
        'sudo -n -H tmux pipe-pane -o -t "$SESS" "cat > /tmp/lejulab_runtime_boot.log" 2>/dev/null || true; '
        'sleep 0.4; '
        'if ! sudo -n tmux has-session -t "$SESS" 2>/dev/null; then '
        '  echo "ERR:板载 launch_real.sh 启动后立即退出"; '
        '  tail -n 20 /tmp/lejulab_runtime_boot.log 2>/dev/null || true; '
        '  exit 1; '
        'fi; '
        'echo "OK:launched"'
    )
    try:
        r = subprocess.run([*_ssh_base(t, tty=False), remote_sh], capture_output=True, text=True, timeout=float(timeout_s))
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"SSH 启动板载底层失败：{exc}"
    out = ((r.stdout or "") + ("\n" + r.stderr if r.stderr else "")).strip()
    if r.returncode == 0:
        for ln in reversed(out.splitlines()):
            s = ln.strip()
            if s.startswith("OK:"):
                return True, s[3:]
        return True, out or "launched"
    cleaned = [ln.strip()[4:] if ln.strip().startswith("ERR:") else ln.strip() for ln in out.splitlines() if ln.strip()]
    return False, "\n".join(cleaned) or f"exit {r.returncode}"


def roban_start_runtime(target: str | None = None, *, timeout_s: float = 12.0) -> tuple[bool, dict]:
    """Trigger onboard `ControllerService/StartRuntime` (WaitingForStart -> Running/amp) via SSH."""
    t = roban_target_cfg(target)
    rt = roban_runtime_cfg(t["target"])
    remote_script = _remote_dir_shell(str(t["remote_relay_path"]))
    rpc_to = max(float(rt.get("rpc_timeout_s", 2.0)), 3.0)
    rpc_settle = float(rt.get("rpc_settle_s", 0.4))
    remote = (
        f"{shlex.quote(str(t['remote_python']))} {remote_script} "
        f"--start-runtime --rpc-timeout-s {rpc_to:g} --rpc-settle-s {rpc_settle:g} "
        f"--lejulab-root {_remote_dir_shell(str(rt['lejulab_root']))}"
    )
    try:
        r = subprocess.run([*_ssh_base(t, tty=False), remote], capture_output=True, text=True, timeout=float(timeout_s))
    except (OSError, subprocess.SubprocessError) as exc:
        return False, {"ok": False, "message": f"SSH 发送起立指令失败：{exc}"}
    parsed = _parse_last_json_obj(r.stdout or "")
    if parsed is None:
        raw = ((r.stdout or "") + ("\n" + r.stderr if r.stderr else "")).strip()
        return False, {"ok": False, "message": f"起立 RPC 返回异常（exit={r.returncode}）：{raw[:300]}"}
    return bool(parsed.get("ok")) and r.returncode == 0, parsed


def build_roban_stream_cmd(
    *,
    target: str | None = None,
    mode: str = "heft",
    run_name: str | None = None,
    live_jpg: Path = LIVE_JPG,
) -> list[str]:
    """Build workstation UDP sender command for Roban 2.2 (live 4-cam vision or pinned stand-test CSV)."""
    t = roban_target_cfg(target)
    m = roban_mode_cfg(mode)
    if bool(m.get("stand_test")):
        return [
            str(VIS_PY), "-m", "g1_teleop.tools.run_roban_heft_bridge",
            "--stand-test", "--loop",
            "--udp-to", f"{t['onboard_ip']}:{int(t['udp_port'])}",
        ]
    rname = run_name or f"live_roban_{time.strftime('%Y%m%d_%H%M%S')}"
    return [
        str(VIS_PY), "-m", "g1_teleop.tools.run_vision",
        "--source", "live",
        "--route", "roban",
        "--backend", "3A",
        "--fps", "50",
        "--bus", f"udp://{t['onboard_ip']}:{int(t['udp_port'])}",
        "--run-name", rname,
        "--live-preview", str(live_jpg),
    ]


def build_roban_relay_cmd(
    *,
    target: str | None = None,
    mode: str = "heft",
    interactive: bool = True,
    auto_activate: bool = False,
) -> list[str]:
    """Build SSH command to launch onboard `roban_wifi_relay.py` in a tmux TTY window."""
    if interactive and auto_activate:
        raise ValueError("interactive 与 auto_activate 不能同时开启")
    cfg = roban_cfg()
    t = roban_target_cfg(target)
    m = roban_mode_cfg(mode)
    rcfg = cfg.get("relay") or {}
    remote_script = _remote_dir_shell(str(t["remote_relay_path"]))
    relay_args = [
        "--mode", str(m["relay_mode"]),
        "--port", str(int(t["udp_port"])),
        "--rate-hz", f"{float(rcfg.get('rate_hz', 50.0)):g}",
        "--max-age-ms", f"{float(rcfg.get('max_age_ms', 100.0)):g}",
        "--time-mode", str(rcfg.get("time_mode", "clock_mapper")),
        "--arm-limit-margin-rad", f"{float(rcfg.get('arm_limit_margin_rad', 0.05)):g}",
        "--print-hz", f"{float(rcfg.get('print_hz', 1.0)):g}",
    ]
    if str(m["relay_mode"]) == "decoupled":
        dcfg = cfg.get("decoupled") or {}
        relay_args.extend([
            "--vel-topic", str(dcfg.get("vel_topic", "/rt/cmd_vel")),
            "--imu-topic", str(dcfg.get("imu_topic", "/rt/imu_state")),
            "--heading-mode", str(dcfg.get("heading_mode", "auto")),
            "--vel-linear-scale", f"{float(dcfg.get('linear_scale', 1.0)):g}",
            "--vel-lateral-scale", f"{float(dcfg.get('lateral_scale', 1.0)):g}",
            "--vel-yaw-scale", f"{float(dcfg.get('yaw_rate_scale', 1.0)):g}",
            "--vel-yaw-kp", f"{float(dcfg.get('yaw_kp', 1.4)):g}",
            "--vel-yaw-ff", f"{float(dcfg.get('yaw_ff_gain', 0.25)):g}",
            "--vel-yaw-deadband-deg", f"{float(dcfg.get('yaw_deadband_deg', 8.0)):g}",
            "--vel-ema-tau-s", f"{float(dcfg.get('vel_ema_tau_s', 0.18)):g}",
            "--vel-yaw-ema-tau-s", f"{float(dcfg.get('yaw_ema_tau_s', 0.12)):g}",
            "--vel-deadband-vx", f"{float(dcfg.get('deadband_vx_m_s', 0.08)):g}",
            "--vel-deadband-vy", f"{float(dcfg.get('deadband_vy_m_s', 0.14)):g}",
            "--vel-deadband-wz", f"{float(dcfg.get('deadband_wz_rad_s', 0.18)):g}",
            "--vel-max-fwd", f"{float(dcfg.get('max_fwd_m_s', 0.55)):g}",
            "--vel-max-bwd", f"{float(dcfg.get('max_bwd_m_s', 0.35)):g}",
            "--vel-max-lat", f"{float(dcfg.get('max_lat_m_s', 0.30)):g}",
            "--vel-max-yaw", f"{float(dcfg.get('max_yaw_rad_s', 0.80)):g}",
            "--vel-max-raw-lin", f"{float(dcfg.get('max_raw_lin_speed_m_s', 2.0)):g}",
            "--vel-max-raw-yaw", f"{float(dcfg.get('max_raw_yaw_rate_rad_s', 4.0)):g}",
            "--vel-max-step-dt-s", f"{float(dcfg.get('max_step_dt_s', 0.15)):g}",
            "--imu-stale-s", f"{float(dcfg.get('imu_stale_s', 0.5)):g}",
            "--vel-lateral-suppress-vx", f"{float(dcfg.get('lateral_suppress_vx_m_s', 0.15)):g}",
            "--vel-lateral-suppress-wz", f"{float(dcfg.get('lateral_suppress_wz_rad_s', 0.25)):g}",
            "--amp-linear-x-scale", f"{float(dcfg.get('amp_linear_x_scale', 0.75)):g}",
            "--amp-linear-y-scale", f"{float(dcfg.get('amp_linear_y_scale', 0.4)):g}",
            "--amp-angular-z-scale", f"{float(dcfg.get('amp_angular_z_scale', 1.2)):g}",
        ])
        if not bool(dcfg.get("amp_linear_x_direct", True)):
            relay_args.append("--amp-linear-x-normalized")
    if interactive:
        relay_args.append("--interactive")
    elif auto_activate:
        relay_args.append("--auto-activate")
    remote = f"exec env PYTHONUNBUFFERED=1 {shlex.quote(str(t['remote_python']))} {remote_script} {shlex.join(relay_args)}"
    return [*_ssh_base(t, tty=True), remote]


def dispatch_action(action: str, params: dict | None = None, *, start_fn=None) -> tuple[bool, dict]:
    """Run one operator action (scripts/g1ctl.py) with its guards. start_fn(name, cmd, hardware=) replaces
    `start` (g1ctl --print). Returns (ok, info); `start` may raise RuntimeError (tmux missing / failed)."""
    p = params or {}
    launch = start_fn or start
    RUN.mkdir(parents=True, exist_ok=True)

    wifi = str(p.get("link") or "wired") == "wifi"
    if action == "probe":
        if running("ctrl"):
            return False, {"error": "控制器正在运行，探测需要在控制器退出后进行。"}
        cmd = [str(ROBOT_PY), "-m", "g1_teleop.tools.robot_probe", "--target", "robot",
               "--duration-s", "2.0", "--out", "outputs/g1_robot/real_robot_probe.json"]
        fetch: list = []
        if wifi:
            cmd, fetch = wifi_remote_cmd(cmd)
        launch("probe", cmd, hardware=True)
        return True, {"log_name": "probe", "started": time.time(), "fetch": fetch}

    if action == "stream_start":
        raw_route_in = str(p.get("route") or "").strip().lower()
        is_roban_stream = raw_route_in == "roban" or str(p.get("robot") or "").strip().lower() == "roban"
        if is_roban_stream:
            try:
                t = roban_target_cfg(p.get("target"))
                m = roban_mode_cfg(str(p.get("roban_mode") or "heft"))
            except ValueError as exc:
                return False, {"error": str(exc)}
            if m.get("needs_vision", True):
                err = _camera_busy_for("stream")
                if err:
                    return False, {"error": err}
            if running("stream"):
                return True, {"log_name": "stream", "route": "roban", "target": t["target"], "roban_mode": m["mode"]}
            run_name = f"live_roban_{time.strftime('%Y%m%d_%H%M%S')}"
            bus = f"udp://{t['onboard_ip']}:{int(t['udp_port'])}"
            (RUN / "stream_paths.json").write_text(
                json.dumps({
                    "run_name": run_name,
                    "route": "roban",
                    "robot_kind": "roban",
                    "target": t["target"],
                    "target_label": t["label"],
                    "roban_mode": m["mode"],
                    "bus": bus,
                    "retargeter": "keypoint_ik_roban_s17",
                    "smpl_stream": False,
                    "smpl_mode": None,
                }),
                encoding="utf-8",
            )
            cmd = build_roban_stream_cmd(target=t["target"], mode=m["mode"], run_name=run_name)
            launch("stream", cmd, hardware=True)
            return True, {"log_name": "stream", "route": "roban", "target": t["target"], "roban_mode": m["mode"], "bus": bus}

        err = _camera_busy_for("stream")
        if err:
            return False, {"error": err}
        if running("stream"):
            return True, {"log_name": "stream"}
        run_name = f"live_{time.strftime('%Y%m%d_%H%M%S')}"
        route_spec = None
        if p.get("route") is not None:
            try:
                route_spec = resolve_teleop_route(str(p["route"]))
            except ValueError as exc:
                return False, {"error": str(exc)}
        if route_spec is not None:
            retargeter = str(p.get("retargeter") or route_spec["retargeter"])
            if p.get("retargeter") is not None and retargeter != route_spec["retargeter"]:
                return False, {"error": f"--route {route_spec['id']} 与 --retargeter {retargeter} 冲突。"}
            smpl_mode = p.get("smpl_mode") if p.get("smpl_mode") is not None else route_spec["smpl_mode"]
            if p.get("smpl_mode") is not None and str(p["smpl_mode"]) != str(route_spec["smpl_mode"]):
                return False, {"error": f"--route {route_spec['id']} 与 --smpl-mode {p['smpl_mode']} 冲突。"}
            smpl_stream = bool(route_spec["smpl_stream"]) or bool(p.get("smpl_stream", False))
        else:
            retargeter = str(p.get("retargeter") or "gmr")
            smpl_mode = p.get("smpl_mode")
            smpl_stream = bool(p.get("smpl_stream", False)) or (smpl_mode is not None)
        if retargeter not in STREAM_RETARGETERS:
            return False, {"error": f"未知视觉重定向器：{retargeter}（可选 {', '.join(STREAM_RETARGETERS)}）"}
        if smpl_mode is not None and str(smpl_mode) not in SMPL_STREAM_MODES:
            return False, {"error": f"未知 SMPL 模式：{smpl_mode}（可选 {', '.join(SMPL_STREAM_MODES)}）"}
        smpl_mode_eff = str(smpl_mode or "v1") if smpl_stream else None
        if smpl_stream and wifi:
            return False, {"error": "SMPL 流只走本机共享内存，Wi-Fi（UDP）链路不支持。"}
        inferred_route = (
            route_spec["id"]
            if route_spec is not None
            else infer_route_from_stream_info(
                {"retargeter": retargeter, "smpl_stream": smpl_stream, "smpl_mode": smpl_mode_eff}
            )
        )
        (RUN / "stream_paths.json").write_text(
            json.dumps({"run_name": run_name, "route": inferred_route, "retargeter": retargeter,
                        "smpl_stream": smpl_stream, "smpl_mode": smpl_mode_eff}),
            encoding="utf-8",
        )
        bus = wifi_publish_bus() if wifi else "g1_teleop_reference"
        cmd = [str(VIS_PY), "-m", "g1_teleop.tools.run_vision", "--source", "live", "--backend", "3A",
               "--fps", "50", "--retargeter", retargeter, "--bus", bus, "--run-name", run_name,
               "--live-preview", str(LIVE_JPG)]
        if smpl_stream:
            cmd.append("--smpl-stream")
            if smpl_mode_eff and smpl_mode_eff != "v1":
                s_rt, s_shape = SMPL_STREAM_MODES[smpl_mode_eff]
                cmd += ["--smpl-retargeter", s_rt]
                if s_shape is not None:
                    cmd += ["--smpl-shape", s_shape]
                if not bool(p.get("dual_stream", False)):
                    cmd.append("--smpl-only")
        launch("stream", cmd, hardware=True)
        return True, {"log_name": "stream", "route": inferred_route}

    if action == "stream_stop":
        if running("ctrl"):
            return False, {"error": "控制器运行期间不能停止视觉推流，请先停控制器。"}
        if running("stream"):
            interrupt("stream")
        return True, {"log_name": "stream"}

    if action == "roban_ctrl_start":
        if running("ctrl"):
            return False, {"error": "控制器已经在运行中。"}
        try:
            t = roban_target_cfg(p.get("target"))
            m = roban_mode_cfg(str(p.get("mode") or "heft"))
        except ValueError as exc:
            return False, {"error": str(exc)}
        if not running("stream"):
            return False, {"error": "启动 Roban 控制前需要先启动对应的视觉/参考推流（teleopctl stream roban 或使用 teleopctl roban 向导）。"}
        sp = current_stream_info()
        if sp and infer_route_from_stream_info(sp) != "roban":
            return False, {"error": f"当前推流路线为 {route_label(infer_route_from_stream_info(sp))}，与 Roban 2.2 不匹配；请先停止推流再启动 Roban。"}
        want_bus = f"udp://{t['onboard_ip']}:{int(t['udp_port'])}"
        have_bus = sp.get("bus") or _stream_bus()
        if have_bus and have_bus != want_bus:
            return False, {"error": f"当前推流目标总线为 {have_bus}，与目标机 {t['label']}（{want_bus}）不一致；请先重启推流。"}
        interactive = bool(p.get("interactive", True))
        auto_activate = bool(p.get("auto_activate", False))
        if auto_activate:
            interactive = False
        try:
            cmd = build_roban_relay_cmd(target=t["target"], mode=m["mode"], interactive=interactive, auto_activate=auto_activate)
        except ValueError as exc:
            return False, {"error": str(exc)}
        ctrl_meta = {
            "robot_kind": "roban",
            "target": t["target"],
            "target_label": t["label"],
            "ssh_host": t["ssh_host"],
            "onboard_ip": t["onboard_ip"],
            "udp_port": int(t["udp_port"]),
            "mode": m["mode"],
            "mode_label": m["label"],
            "relay_mode": m["relay_mode"],
            "activate_cmd": m["activate_cmd"],
            "restore_cmd": m["restore_cmd"],
            "interactive": interactive,
            "auto_activate": auto_activate,
        }
        (RUN / "ctrl_paths.json").write_text(json.dumps(ctrl_meta, ensure_ascii=False), encoding="utf-8")
        launch("ctrl", cmd, hardware=True)
        return True, {"log_name": "ctrl", "robot_kind": "roban", "target": t["target"], "mode": m["mode"]}

    if action == "g1_decoupled_start":
        if running("ctrl"):
            return False, {"error": "控制器已经在运行中。"}
        sim = bool(p.get("sim", False))
        if not sim and not running("stream"):
            return False, {"error": "G1 上下身解耦模式连真机前需要先启动「视觉推流」（teleopctl stream）。"}
        if not sim and running("stream") and current_stream_route() == "roban":
            return False, {"error": "当前视觉推流为 Roban 2.2 路线，不能接入 G1 解耦控制器；请先切换视觉推流。"}
        if running("stream") and current_stream_info().get("smpl_stream") and current_stream_route() in ("r2", "r3"):
            return False, {"error": "当前视觉推流只发 SMPL 流（r2/r3），G1 解耦模式需要 GMR 关节参考流（teleopctl stream）。"}
        ts = time.strftime("%Y%m%d_%H%M%S")
        tag = ("rehearsal_" if sim else "real_") + "g1_decoupled"
        stats_out = ROOT / "outputs" / "g1_robot" / f"{tag}_stats_{ts}.json"
        log_out = ROOT / "outputs" / "g1_robot" / f"{tag}_log_{ts}.jsonl"
        cmd = build_g1_decoupled_cmd(
            sim=sim,
            bus_active=running("stream"),
            track_waist_yaw=bool(p.get("track_waist_yaw", False)),
            heading_mode=p.get("heading_mode"),
            linear_scale=p.get("linear_scale"),
            lateral_scale=p.get("lateral_scale"),
            max_fwd=p.get("max_fwd"),
            max_yaw=p.get("max_yaw"),
            duration_s=float(p.get("duration_s", 0.0) or 0.0),
            stats_out=stats_out,
            log_out=log_out,
        )
        fetch = []
        if wifi and not sim:
            cmd, fetch = wifi_remote_cmd(cmd)
        (RUN / "ctrl_paths.json").write_text(
            json.dumps({"stats": str(stats_out), "g1_mode": "decoupled"}, ensure_ascii=False),
            encoding="utf-8",
        )
        launch("ctrl", cmd, hardware=not sim)
        return True, {"log_name": "ctrl", "g1_mode": "decoupled", "fetch": fetch}

    if action == "ctrl_home":
        if running("ctrl"):
            return False, {"error": "控制器正在运行：先停止当前控制器后再执行自动归位。"}
        sim = bool(p.get("sim", False))
        mode = str(p.get("mode") or "stance").strip().lower()
        ts = time.strftime("%Y%m%d_%H%M%S")
        tag = ("rehearsal_" if sim else "real_") + f"g1_home_{mode}"
        stats_out = ROOT / "outputs" / "g1_robot" / f"{tag}_stats_{ts}.json"
        log_out = ROOT / "outputs" / "g1_robot" / f"{tag}_log_{ts}.jsonl"
        try:
            cmd = build_g1_home_cmd(
                mode=mode,
                sim=sim,
                release_mode=bool(p.get("release_mode", True)),
                no_stand_up=bool(p.get("no_stand_up", False)),
                stand_action=str(p.get("stand_action") or "auto"),
                duration_s=float(p.get("duration_s", 0.0) or 0.0),
                yes=bool(p.get("yes", False)),
                stats_out=stats_out,
                log_out=log_out,
            )
        except ValueError as exc:
            return False, {"error": str(exc)}
        fetch = []
        if wifi and not sim:
            cmd, fetch = wifi_remote_cmd(cmd)
        (RUN / "ctrl_paths.json").write_text(
            json.dumps({"stats": str(stats_out), "g1_mode": "home", "home_mode": mode}, ensure_ascii=False),
            encoding="utf-8",
        )
        launch("ctrl", cmd, hardware=not sim)
        return True, {"log_name": "ctrl", "g1_mode": "home", "home_mode": mode, "fetch": fetch}

    if action == "ctrl_start":
        if bool(p.get("decoupled")) or str(p.get("route") or "").strip().lower() in G1_DECOUPLED_ALIASES:
            return dispatch_action("g1_decoupled_start", p, start_fn=start_fn)
        if running("ctrl"):
            return False, {"error": "控制器已经在运行中。"}
        sim = bool(p.get("sim", False))
        stage = str(p.get("stage") or ("hang" if bool(p.get("hang", True)) else "ground"))
        if stage not in CTRL_STAGES:
            return False, {"error": f"未知阶段：{stage}"}
        if not sim and not running("stream") and stage != "dry_run":      # dry_run never sends LowCmd
            return False, {"error": "连真机模式需要先启动「视觉推流」。"}
        if not sim and running("stream") and current_stream_route() == "roban":
            return False, {"error": "当前视觉推流为 Roban 2.2 路线，不能接入 G1 控制器；请使用 `teleopctl roban` 或先切换视觉推流。"}
        hang = stage == "hang"
        raw_route = p.get("route")
        route_spec = None
        if raw_route is not None:
            rkey = str(raw_route).strip().lower()
            if rkey == "auto":
                cur_r = current_stream_route()
                if cur_r == "roban":
                    return False, {"error": "当前视觉推流为 Roban 2.2 路线，不能自动匹配 G1 控制器；请改用 `teleopctl roban`。"}
                if cur_r in TELEOP_ROUTES:
                    route_spec = dict(TELEOP_ROUTES[cur_r])
                elif cur_r == "smpl_v1":
                    route_spec = {"id": "smpl_v1", "policy": "sonic_p025", "encoder_mode": "smpl",
                                  "smpl_mode": "v1", "supports_preview_choice": False, "supports_wifi": False}
                else:
                    route_spec = dict(TELEOP_ROUTES["default"])
            else:
                try:
                    route_spec = resolve_teleop_route(rkey)
                except ValueError as exc:
                    return False, {"error": str(exc)}
        if route_spec is not None:
            exp_enc = str(route_spec["encoder_mode"])
            if p.get("encoder_mode") is not None and str(p["encoder_mode"]) != exp_enc:
                return False, {"error": f"--route {route_spec['id']} 使用 encoder_mode={exp_enc}，与 --encoder-mode {p['encoder_mode']} 冲突。"}
            encoder_mode = exp_enc
            if p.get("policy") is not None:
                policy = str(p["policy"])
                if not route_spec.get("supports_preview_choice", True) and policy != route_spec["policy"]:
                    return False, {"error": f"--route {route_spec['id']} 固定匹配策略 {route_spec['policy']}，不能与 --policy {policy} 混用。"}
            else:
                policy = str(route_spec["policy"])
        else:
            policy = str(p.get("policy") or DEFAULT_POLICY_CHOICE)
            encoder_mode = str(p.get("encoder_mode") or "g1")
        if policy not in POLICY_CHOICES:
            return False, {"error": f"未知策略：{policy}"}
        if not wifi and POLICY_BACKENDS.get(policy) in ("cuda", "tensorrt") and not ROBOT_GPU_PY.exists():
            return False, {"error": f"{policy} 需要 GPU 机器人环境 {ROBOT_GPU_PY}，请先运行 scripts/setup_g1_robot_gpu_env.sh。"}
        align_mode = str(p.get("alignment_mode") or ("strict" if hang else GROUND_ALIGNMENT_DEFAULT))
        if encoder_mode == "smpl":
            if wifi:
                return False, {"error": "SMPL 参考只走本机共享内存，Wi-Fi（UDP）链路不支持。"}
            sp_info = current_stream_info()
            if running("stream") and not sp_info.get("smpl_stream"):
                fix = f"teleopctl stream {route_spec['id']}" if route_spec and route_spec["id"] in ("r2", "r3") else "teleopctl stream r2（或 r3）"
                return False, {"error": f"视觉推流没有开启 SMPL 流：请先停止推流，再运行 `{fix}`（或直接用 `teleopctl g1` 自动切换）。"}
            if (
                running("stream")
                and route_spec is not None
                and route_spec.get("smpl_mode") is not None
                and sp_info.get("smpl_mode") not in (None, route_spec["smpl_mode"])
            ):
                return False, {
                    "error": f"当前视觉推流的 SMPL 档位为 {sp_info.get('smpl_mode')}，与路线 {route_spec['id']} 所需的 "
                             f"{route_spec['smpl_mode']} 不一致；请先停推流后运行 `teleopctl stream {route_spec['id']}`。"
                }
        duration_s = float(p.get("duration_s", 0.0) or 0.0)          # 0 = no timer (default)
        if stage == "dry_run" and duration_s <= 0.0:
            duration_s = DRY_RUN_S
        release_mode = bool(p.get("release_mode", False))
        ts = time.strftime("%Y%m%d_%H%M%S")
        tag = ("rehearsal_" if sim else "real_") + ("hang_pdref" if hang else f"{stage}_{policy}")
        stats_out = ROOT / "outputs" / "g1_robot" / f"{tag}_stats_{ts}.json"
        log_out = ROOT / "outputs" / "g1_robot" / f"{tag}_log_{ts}.jsonl"
        try:
            cmd = build_robot_controller_cmd(
                policy=policy, hang=hang, sim=sim, release_mode=release_mode,
                duration_s=duration_s, alignment_mode=align_mode,
                bus_active=running("stream"), stats_out=stats_out, log_out=log_out, stage=stage,
                stance_arm_handoff_s=0.0 if hang else float(p.get("stance_arm_handoff_s", GROUND_STANCE_ARM_HANDOFF_S)),
                encoder_mode=encoder_mode,
                ref_preset=(str(p["ref_preset"]) if p.get("ref_preset") else None),
            )
        except ValueError as exc:
            return False, {"error": str(exc)}
        fetch = []
        if wifi and not sim:
            cmd, fetch = wifi_remote_cmd(cmd)
        (RUN / "ctrl_paths.json").write_text(json.dumps({"stats": str(stats_out)}), encoding="utf-8")
        launch("ctrl", cmd, hardware=not sim)
        return True, {"log_name": "ctrl", "fetch": fetch}

    if action == "ctrl_limp":
        if running("ctrl"):
            return False, {"error": "控制器正在运行：先点「立即阻尼」或「安全停机」，等它退出后再卸力。"}
        ts = time.strftime("%Y%m%d_%H%M%S")
        stats_out = ROOT / "outputs" / "g1_robot" / f"real_limp_stats_{ts}.json"
        log_out = ROOT / "outputs" / "g1_robot" / f"real_limp_log_{ts}.jsonl"
        (RUN / "ctrl_paths.json").write_text(json.dumps({"stats": str(stats_out)}), encoding="utf-8")
        cmd, fetch = build_limp_cmd(stats_out=stats_out, log_out=log_out), []
        if wifi:
            cmd, fetch = wifi_remote_cmd(cmd)
        launch("ctrl", cmd, hardware=True)
        return True, {"log_name": "ctrl", "fetch": fetch}

    if action == "ctrl_key":
        key_val = str(p.get("key") or "")
        if key_val not in {"yes", "e", "x", "q", "d", "s", "r", "damp"}:
            return False, {"error": f"不支持的控制指令：{key_val}"}
        if not send("ctrl", key_val):
            return False, {"error": "控制器没有在运行。"}
        return True, {"sent": key_val}

    if action == "sim_v2p_start":
        if running("sim_eval"):
            return False, {"error": "已有仿真评测正在运行。"}
        vis_run = str(p.get("vision_run") or "").strip()
        if not vis_run:
            return False, {"error": "请先选择一条包含 log.npz 的视觉运行数据。"}
        policy = str(p.get("policy") or "yahmp")
        if policy not in POLICY_CHOICES:
            return False, {"error": f"未知策略：{policy}"}
        with_video = bool(p.get("with_video", True))
        run_name = f"ui_{vis_run}_{policy}_{time.strftime('%H%M%S')}"
        cmd = build_sim_eval_cmd(
            kind="v2p", policy=policy, vision_run=vis_run, with_video=with_video, v2p_run_name=run_name,
        )
        out_dir = CLOSED_LOOP_DIR / run_name
        meta = {"kind": "v2p", "dir": str(out_dir), "summary": str(out_dir / "summary.json"),
                "video": str(out_dir / "physics.mp4") if with_video else ""}
        (RUN / "sim_eval_paths.json").write_text(json.dumps(meta), encoding="utf-8")
        launch("sim_eval", cmd, hardware=False)
        return True, {"log_name": "sim_eval", "meta": meta}

    if action == "sim_bench_start":
        if running("sim_eval"):
            return False, {"error": "已有仿真评测正在运行。"}
        preset = str(p.get("preset") or "seq2")
        mode = str(p.get("mode") or "both")
        if mode not in BENCH_MODES:
            return False, {"error": f"未知评测模式：{mode}（可选 {', '.join(BENCH_MODES)}）"}
        policy = str(p.get("policy") or "yahmp")
        if policy not in POLICY_CHOICES:
            return False, {"error": f"未知策略：{policy}"}
        out_json = BENCH_OUT_DIR / f"ui_{preset}_{policy}_{mode}.json"
        cmd = build_sim_eval_cmd(
            kind="bench", policy=policy, bench_preset=preset, bench_mode=mode, bench_out=out_json,
        )
        meta = {"kind": "bench", "dir": str(BENCH_OUT_DIR), "summary": str(out_json), "video": ""}
        (RUN / "sim_eval_paths.json").write_text(json.dumps(meta), encoding="utf-8")
        launch("sim_eval", cmd, hardware=False)
        return True, {"log_name": "sim_eval", "meta": meta}

    if action == "preview_start":
        err = _camera_busy_for("preview")
        if err:
            return False, {"error": err}
        if running("preview"):
            return True, {"log_name": "preview"}
        record_raw = bool(p.get("record_raw", False))
        ts = time.strftime("%Y%m%d_%H%M%S")
        if record_raw:
            out_dir = ROOT / "outputs" / "g1_teleop" / "recordings" / ts
            cmd = [str(VIS_PY), "-m", "g1_teleop.tools.record_raw", "--duration-s", "60", "--out", str(out_dir)]
        else:
            run_name = f"preview_{ts}"
            out_dir = VISION_OUT_DIR / run_name
            cmd = [str(VIS_PY), "-m", "g1_teleop.tools.run_vision", "--source", "live", "--backend", "3A",
                   "--fps", "50", "--retargeter", "gmr", "--bus", "none", "--run-name", run_name,
                   "--frames", "1800", "--video", "--live-preview", str(LIVE_JPG)]
        (RUN / "preview_paths.json").write_text(json.dumps({"dir": str(out_dir)}), encoding="utf-8")
        launch("preview", cmd, hardware=True)
        return True, {"log_name": "preview"}

    if action == "calib_start":
        err = _camera_busy_for("calib")
        if err:
            return False, {"error": err}
        if running("calib"):
            return True, {"log_name": "calib"}
        session = str(p.get("session") or "").strip() or time.strftime("calib_%Y%m%d")
        if not CALIB_SESSION_RE.match(session):
            return False, {"error": "会话名只能用字母、数字、_ . -（不超过 64 个字符）。"}
        phase = str(p.get("phase") or "intrinsics")
        if phase not in dict(CALIB_PHASES):
            return False, {"error": f"未知标定阶段：{phase}"}
        reuse_intr = str(p.get("reuse_intrinsics") or "").strip() or None
        if reuse_intr and not CALIB_SESSION_RE.match(reuse_intr):
            return False, {"error": "复用内参会话名只能用字母、数字、_ . -（不超过 64 个字符）。"}
        exp_us = p.get("exposure_us")
        still_s = p.get("still_s")
        launch("calib", build_calib_capture_cmd(
            phase, session, no_window=bool(p.get("no_window", True)),
            exposure_us=float(exp_us) if exp_us is not None else None,
            still_s=float(still_s) if still_s is not None else None,
            reuse_intrinsics=reuse_intr,
        ), hardware=True)
        return True, {"log_name": "calib"}

    if action == "calib_solve":
        if running("calib_solve"):
            return True, {"log_name": "calib_solve"}
        if running("calib"):
            return False, {"error": "采集还在运行，先点「停止」再求解。"}
        session = str(p.get("session") or "").strip()
        prog = calib_session_progress(session)
        if prog is None:
            return False, {"error": "会话名只能用字母、数字、_ . -（不超过 64 个字符）。"}
        if not prog["can_solve"]:
            missing = [lbl for k, lbl in (("intrinsics", "内参"), ("extrinsics", "外参"), ("floor", "地面"))
                       if not prog["phases"][k]["bundles"]]
            return False, {"error": f"会话 {session} 还缺少：{'、'.join(missing)}。三个阶段都采集后才能求解。"}
        try:
            square = float(p.get("square_mm"))
            thick = float(p.get("thickness_mm"))
        except (TypeError, ValueError):
            return False, {"error": "请填写实测的格子边长和板厚（mm）。"}
        if not (5.0 <= square <= 300.0) or not (0.0 <= thick <= 50.0):
            return False, {"error": "格子边长应在 5–300 mm，板厚应在 0–50 mm。"}
        launch("calib_solve", build_calib_solve_cmd(session, square, thick))
        return True, {"log_name": "calib_solve", "started": time.time()}

    if action == "interrupt":
        target = str(p.get("name") or "")
        if target not in NAMES:
            return False, {"error": f"未知任务：{target}"}
        if running(target):
            interrupt(target)
        return True, {"interrupted": target}

    if action == "stop_all":
        stopped = []
        for n in NAMES:
            if running(n):
                interrupt(n)
                stopped.append(n)
        return True, {"stopped": stopped}

    return False, {"error": f"未知动作：{action}"}


def main(argv: list[str] | None = None) -> int:
    """Compatibility entry: `--web` starts the read-only monitor; everything else moved to scripts/teleopctl.py."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--web"]:
        from scripts.teleopctl import main as teleopctl_main
        return teleopctl_main(["web", *argv[1:]])
    print("GTK 控制台已移除（2026-11-16）：操作改用终端命令 teleopctl --help（兼容 g1ctl）；"
          "只读监控 teleopctl web。", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
