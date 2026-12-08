#!/usr/bin/env python3
"""teleopctl：多机器人遥操作统一终端入口（宇树 G1 EDU + 乐聚 Roban 2.2，system python3）。

直接运行 `teleopctl` 打开中文主菜单；`teleopctl help` 分组列出全部命令；兼容旧命令别名 `g1ctl`。

  teleopctl                         # 中文主菜单（看状态、选 G1 / Roban、一键启动或急停）
  teleopctl help                    # 分组列出全部命令（`teleopctl -h` 相同；`teleopctl <命令> -h` 看参数）
  teleopctl g1 [r1|r2|r3]           # 宇树 G1 EDU 完整实验向导（等价 `teleopctl go [r1|r2|r3]`）
  teleopctl roban [--mode arm|heft|decoupled] # 乐聚 Roban 2.2 完整实验向导（免密 SSH + 视觉/站立 + e/x/q/d）
  teleopctl routes                  # G1 四条控制路线对比与真机试跑建议
  teleopctl status [--detail]       # 运行状态与下一步建议；--detail 附完整命令与数据通道
  teleopctl stream [r1|r2|r3|roban] # 启动视觉推流（G1 默认主线 gmr；roban 走 552 B Wi-Fi UDP）
  teleopctl ctrl --ground --route r2# 启动 G1 控制器（--route r1|r2|r3|auto 自动配对策略和总线；加 --sim 仿真）
  teleopctl d                       # 立即急停（G1 阻尼 / Roban 安全退回 amp），任意终端可用，无确认
  teleopctl free-cams [--others]    # 释放相机（停推流 / 预览 / 标定采集，等它们保存日志退出）
  teleopctl attach [task]           # 进入任务窗口；Ctrl-b d 离开（任务继续运行）
  teleopctl web                     # 只读监控页（状态 / 日志 / 实时画面 / 视频）

Why: 停止与操作不能依赖浏览器、端口转发或 HTTP 服务。任务跑在 tmux 窗口里（scripts/g1_launcher.py），
     本命令通过 tmux 直接把按键送进控制器/中继的 TTY。首要停止手段仍是硬件手柄（G1: L2+B；Roban: X / 急停）。
Input:  子命令与参数（见 `teleopctl help`）；任务命令、护栏与提示由 g1_launcher.dispatch_action 统一校验。
Output: 启动 / 发键 / 状态文本（中文；仅在终端里着色，NO_COLOR 关闭颜色）；`--print` 只打印将执行的命令，不启动。
Failure: 护栏拒绝、tmux 缺失、任务未运行 -> 打印原因，退出码 1；参数错误 -> 中文说明，退出码 2；不会部分启动。
Verified: tests/test_g1ctl.py, tests/test_g1_session.py, tests/test_tmux_tasks.py。
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import g1_launcher as gl  # noqa: E402
from scripts.console_style import (  # noqa: E402
    BOX_W, VISION_STATUS_CN, bold as _bold, box as _box, cyan as _cyan, dim as _dim, disp_width as _disp_width,
    green as _green, key as _key, pad as _pad, red as _red, roban_mode_name, route_badge as _route_badge,
    spread as _spread, title as _title, use_color as _use_color, width as _width, yellow as _yellow,
)

LEAVE_WINDOW_HINT = "先按 Ctrl+B，再按 D，就能离开窗口（任务会继续运行）。"
ATTACH_HELP = ("即将进入控制窗口。输入按键后回车：\n"
               "  G1：yes 确认上力 · e 开始跟随 · x 暂停 · q 柔和停下 · d 立即急停\n"
               "  Roban：e 开始跟随 · x 暂停 · s 查看状态 · q 或 d 安全退出\n"
               f"  {LEAVE_WINDOW_HINT}")
KEY_HELP = {"yes": "确认上力（G1）", "e": "开始跟随", "x": "暂停跟随", "s": "查看状态（Roban / G1 解耦）",
            "r": "重新归位（G1 自动归位）", "q": "柔和停下并退出", "d": "立即急停", "damp": "阻尼（G1 解耦）"}

ROUTE_HELP = ("控制路线：0 或 default = 默认主线；1 或 r1 = 主线增强；2 或 r2 = 低延迟；3 或 r3 = 极致丝滑"
              "（1/2/3 仅仿真验证）；4 或 decoupled = 上下身解耦（辅助，未上真机）")


def _clear_screen() -> None:
    if _use_color():
        print("\033[H\033[2J", end="")


def _fail(msg: str) -> int:
    print(f"✗ {msg}", file=sys.stderr)
    return 1


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _ask(prompt: str) -> str | None:
    """input() that returns None on Ctrl+C / Ctrl+D."""
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print("")
        return None


def _confirm(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        print("当前不是交互终端：请加 --yes 明确确认。", file=sys.stderr)
        return False
    try:
        return input(f"{prompt}（输入 yes 继续）：").strip().lower() == "yes"
    except EOFError:
        return False


def _printer(name: str, cmd: list, *, hardware: bool = False) -> None:
    env = gl.task_env(hardware=hardware)
    env_txt = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items() if k in ("G1T_HARDWARE", "PYTHONUNBUFFERED",
                                                                                 "OPENBLAS_NUM_THREADS"))
    print(f"# {gl.NAMES.get(name, name)}")
    print(f"cd {shlex.quote(str(gl.ROOT))} && {env_txt} {shlex.join([str(c) for c in cmd])}")


def _attach(name: str) -> int:
    argv = gl.attach_argv(name)
    env = dict(os.environ)
    if argv[2] == "attach-session":
        env.pop("TMUX", None)              # inside another tmux server: open ours nested instead of refusing
    os.execvpe(argv[0], argv, env)
    return 0                               # not reached


def _run_action(action: str, params: dict, args, *, log_name: str) -> int:
    start_fn = _printer if getattr(args, "print", False) else None
    if start_fn is None and gl.tmux_bin() is None:
        return _fail(gl.TMUX_INSTALL_HINT)
    try:
        ok, info = gl.dispatch_action(action, params, start_fn=start_fn)
    except RuntimeError as exc:
        return _fail(str(exc))
    if not ok:
        return _fail(info.get("error", "操作失败"))
    if start_fn is not None:
        return 0
    print(f"{_green('✓')} 已启动「{gl.NAMES.get(log_name, log_name)}」，在后台运行。")
    print(_dim(f"  看日志：teleopctl log {log_name} -f    回到窗口：teleopctl attach {log_name}"))
    return 0


# ---- 状态文字 -------------------------------------------------------------------------------------------------------
def _route_name(route_id: str | None) -> str:
    if route_id in gl.G1_ALL_ROUTES:
        return gl.G1_ALL_ROUTES[route_id]["short"]
    if route_id == "roban":
        return "乐聚 Roban · 无线"
    if route_id == "smpl_v1":
        return "SMPL 基线"
    return "默认主线"


def _vision_line(v: dict) -> str:
    if not v["running"]:
        return _dim("○ 未运行")
    status = v.get("status") or "initializing"
    dot = _green("●") if status == "tracking" else _yellow("●")
    txt = f"{dot} {VISION_STATUS_CN.get(status, status)} · {_route_name(v.get('route'))}"
    if v.get("tracking_frac") is not None:
        txt += _dim(f" · 近期跟踪 {v['tracking_frac'] * 100:.0f}%")
    return txt


def _ctrl_is_sim(st: dict) -> bool:
    return "--target sim" in (st["tasks"]["ctrl"].get("cmd") or "")


def _ctrl_line(st: dict) -> str:
    c = st["ctrl"]
    if not c["running"]:
        return _dim("○ 未运行")
    ph = c.get("phase")
    dot = _green("●") if ph == "TRACK" else (_red("●") if ph in ("DAMPING", "SAFE_STOP") else _yellow("●"))
    if c.get("robot_kind") == "roban":
        mode = roban_mode_name((c.get("roban") or {}).get("mode"))
        who = f"乐聚 Roban {mode}" if mode else "乐聚 Roban"
    else:
        gm = c.get("g1_mode")
        base_who = "宇树 G1 仿真" if _ctrl_is_sim(st) else "宇树 G1 真机"
        who = f"{base_who} · 解耦" if gm == "decoupled" else (f"{base_who} · 自动归位" if gm == "home" else base_who)
    txt = f"{dot} {_bold(who)} · {c['phase_cn']}"
    left = c.get("deadline_left_s")
    if left is not None:
        txt += _dim(f" · {max(0, round(left))} 秒后自动停")
    return txt


def _next_tip(st: dict, *, in_menu: bool) -> str:
    """One contextual next step; menu keys inside the menu, commands on the command line."""
    c, v = st["ctrl"], st["vision"]
    if c["running"]:
        back = "按 a 回到控制窗口" if in_menu else "teleopctl attach 回到控制窗口"
        stop = "按 d 急停" if in_menu else "teleopctl d 急停"
        if c.get("robot_kind") == "roban":
            return f"Roban 正在运行：{back}（e 开始 · x 暂停 · q 退出），{stop}"
        if c.get("waiting_yes"):
            return f"控制器在等你确认上力：{back}，输入 yes"
        return f"控制器正在运行：{back}，{stop}"
    if v["running"]:
        if v.get("route") == "roban":
            return "视觉推流已开（Roban）：" + ("按 r 进入 Roban 向导" if in_menu else "teleopctl roban 进入 Roban 向导")
        return "视觉推流已开：" + ("按 3 启动 G1 控制（自动匹配当前路线）" if in_menu
                                  else "teleopctl ctrl --ground --route auto 启动 G1 控制（加 --sim 先在电脑上演练）")
    if in_menu:
        return "还没有任务在运行：做 G1 实验选 1，做 Roban 实验选 r"
    return "还没有任务在运行：teleopctl 打开主菜单 · teleopctl g1 开始 G1 实验 · teleopctl roban 开始 Roban 实验"


def _header(st: dict) -> list[str]:
    inner = BOX_W - 2
    rows: list[str | None] = [
        _spread(_title("遥操作控制台"), _dim("宇树 G1 EDU · 乐聚 Roban 2.2"), inner),
        None,
        f"{_pad('视觉推流', 10)}{_vision_line(st['vision'])}",
        f"{_pad('机器人', 10)}{_ctrl_line(st)}",
    ]
    return _box(rows)


def _started_text(ts: float | None) -> str:
    if not ts:
        return ""
    lt = time.localtime(ts)
    same_day = time.strftime("%Y%m%d", lt) == time.strftime("%Y%m%d")
    return time.strftime("%H:%M:%S" if same_day else "%m-%d %H:%M", lt) + " 启动"


def _task_state(t: dict) -> str:
    if t["running"]:
        return _green("● 运行中")
    code = t["exit_code"]
    if code is None:
        return _dim("· 未启动")
    if code == 0:
        return _dim("✓ 已结束")
    if code in (130, -2):
        return _dim("■ 已手动停止")
    return _red(f"✗ 异常退出（代码 {code}）")


def cmd_status(args) -> int:
    detail = bool(getattr(args, "detail", False))
    if gl.tmux_bin() is None:
        print(gl.TMUX_INSTALL_HINT)
    st = gl.get_console_state(log_name="ctrl")
    v = st["vision"]
    print("")
    print(f"  {_spread(_title('运行状态'), _dim(time.strftime('%H:%M:%S')), BOX_W - 2)}")
    print(_dim("  " + "─" * (BOX_W - 2)))
    print(f"  {_pad('视觉推流', 10)}{_vision_line(v)}")
    if detail and v["running"]:
        print(_dim(f"  {'':10}数据通道 {v.get('bus_display') or '/dev/shm/g1_teleop_reference'}"))
    print(f"  {_pad('机器人', 10)}{_ctrl_line(st)}")

    print("")
    print(f"  {_bold('后台任务')}")
    for name, label in gl.NAMES.items():
        t = st["tasks"][name]
        known = t["running"] or t["exit_code"] is not None
        started = _started_text(t["started_unix"]) if known else ""
        print(f"    {_pad(label, 14)}{_dim(_pad(name, 13))}{_pad(_task_state(t), 18)}{_dim(started)}")
        if detail and known and t["cmd"]:
            print(_dim(f"      命令：{t['cmd']}"))

    print("")
    print(f"  {_cyan('▸')} {_next_tip(st, in_menu=False)}")
    print(f"  {_red(st.get('stop_hint') or gl.STOP_HINT)}")
    if not detail:
        print(_dim("  加 --detail 可查看每个任务的完整命令和数据通道。"))
    return 0


# ---- 路线 -----------------------------------------------------------------------------------------------------------
def routes_text() -> str:
    """Card list of the four G1 routes (metrics: full G1Controller closed loop in MuJoCo on REAL-4, see
    g1_teleop/reports/2026-11-22-two-view-leg-mhe-routes.md)."""
    rule = _dim("  " + "─" * (BOX_W - 2))
    lines = [
        "",
        f"  {_title('G1 控制路线一览')}",
        rule,
        "  默认主线已在真机上使用；路线 1/2/3 目前仅通过 MuJoCo 仿真验证，尚未上过真机。",
        "",
    ]
    for rid in gl.G1_ALL_ROUTE_ORDER:
        r = gl.G1_ALL_ROUTES[rid]
        head = f"  {_key(r['num'])}  {_bold(r['short'])}  {_dim(rid)}"
        lines.append(_spread(head, _route_badge(r), BOX_W))
        lines.append(f"     {r['metrics']}")
        lines.append(_dim(f"     {r['caution']}"))
        lines.append(f"     启动：{_cyan(r['cmd_go'])}")
        lines.append("")
    lines += [
        rule,
        _dim("  指标来源（0–3 全身路线）：在 MuJoCo 中回放 4 段 50 Hz 真实视觉录像，经完整控制器闭环测得；三项都是越小越好。"),
        "  真机试新路线的建议顺序：路线 1（策略与主线相同，最稳妥）→ 路线 3（最平滑）",
        "                          → 路线 2（延迟最低，先做小幅动作观察电机响应）",
        _dim("  辅助模式 4（decoupled）：不走低层 RL，由自带 ai 服务跟踪速度/方向 + rt/arm_sdk 跟踪上半身（先用 teleopctl home --mode ai 站稳）。"),
        _dim("  分步启动：teleopctl stream r2，再 teleopctl ctrl --ground --route auto（加 --sim 先在电脑上演练）"),
    ]
    return "\n".join(lines)


def cmd_routes(_args) -> int:
    print(routes_text())
    return 0


def _pick_route_interactive(default_id: str = "default") -> str | None:
    """Numbered Chinese route picker; returns the canonical route ID, or None on cancel."""
    def_num = gl.TELEOP_ROUTES.get(default_id, gl.TELEOP_ROUTES["default"])["num"]
    print(f"\n  {_bold('选择 G1 控制路线')}")
    for rid in gl.TELEOP_ROUTE_ORDER:
        r = gl.TELEOP_ROUTES[rid]
        cur = _cyan("  ← 当前推流") if rid == default_id and default_id != "default" else ""
        print(f"    {_key(r['num'])}  {_pad(r['short'], 20)}{_route_badge(r)}{cur}")
        print(_dim(f"       {r['metrics']} ｜ {r['caution']}"))
    raw = _ask(f"\n  输入 0–3（回车 = {def_num}，q 返回）› ")
    if raw is None or raw.lower() == "q":
        return None
    try:
        return gl.resolve_teleop_route(raw or def_num)["id"]
    except ValueError as exc:
        _fail(str(exc))
        return None


# ---- 主菜单 ---------------------------------------------------------------------------------------------------------
MENU_MAIN = (
    ("开始实验", (
        ("1", "宇树 G1 实验向导", "选路线 → 检查 → 推流 → 探测 → 卸力 → 落地"),
        ("r", "乐聚 Roban 实验向导", "自动站好，按 e 开始 · x 暂停 · q 退出"),
    )),
    ("分步操作", (
        ("2", "开启视觉推流", "先选一条控制路线"),
        ("3", "启动 G1 控制", "默认在电脑上仿真演练，也可选真机"),
        ("4", "对比 G1 控制路线", "延迟、倾斜、抖动和试跑建议"),
    )),
)
MENU_GRID = (("5", "运行状态"), ("6", "释放相机"), ("7", "网页监控"),
             ("8", "停止任务"), ("9", "四路线仿真对比"), ("h", "G1 自动归位"),
             ("a", "回到任务窗口"), ("l", "实时日志"))


MENU_CELL_W = 21


def _menu_cell(k: str, label: str) -> str:
    return _pad(f"{_key(k)}  {label}", MENU_CELL_W)


def _menu_text(st: dict) -> list[str]:
    lines = _header(st)
    lines.append(f"  {_red(st.get('stop_hint') or gl.STOP_HINT)}")
    lines.append(f"  {_cyan('▸')} {_next_tip(st, in_menu=True)}")
    for group, items in MENU_MAIN:
        lines.append("")
        lines.append(f"  {_bold(group)}")
        for k, name, desc in items:
            lines.append(f"    {_key(k)}  {_pad(name, 22)}{_dim(desc)}")
    lines.append("")
    lines.append(f"  {_bold('查看与维护')}")
    ctrl_on = st["ctrl"]["running"]
    cells = []
    for k, name in MENU_GRID:
        label = _green(name) if (k == "a" and ctrl_on) else name
        cells.append(_menu_cell(k, label))
    for i in range(0, len(cells), 3):
        lines.append("    " + "".join(cells[i:i + 3]).rstrip())
    lines.append("")
    lines.append("    " + _red(_pad("d  立即急停", MENU_CELL_W)) + f"{_key('q')}  退出")
    return lines


def _pick_task(st: dict, title: str, *, only: str, default: str | None, allow_all: bool = False) -> str | None:
    """Numbered task picker. only: 'running' (stop) / 'window' (attach) / 'log' (log). Returns a task key, 'all'
    or None."""
    wins = gl.task_windows() if only == "window" else {}
    cands = []
    for n in gl.NAMES:
        if only == "running" and st["tasks"][n]["running"]:
            cands.append(n)
        elif only == "window" and n in wins:
            cands.append(n)
        elif only == "log" and (gl.RUN / f"{n}.log").exists():
            cands.append(n)
    if not cands:
        print({"running": "现在没有在运行的任务。", "window": "现在没有任务窗口（任务都还没启动过）。",
               "log": "还没有任何日志。"}[only])
        return None
    default = default if default in cands else cands[0]
    print(f"\n  {_bold(title)}")
    for i, n in enumerate(cands, 1):
        state = _green("● 运行中") if st["tasks"][n]["running"] else _dim("○ 已结束")
        print(f"    {_key(str(i))}  {_pad(gl.NAMES[n], 14)}{_dim(_pad(n, 13))}{state}")
    if allow_all and len(cands) > 1:
        print(f"    {_key('all')}  全部停止")
    raw = _ask(f"\n  输入编号（回车 = {cands.index(default) + 1} {gl.NAMES[default]}，q 返回）› ")
    if raw is None or raw.lower() == "q":
        return None
    raw = raw.lower()
    if not raw:
        return default
    if raw.isdigit() and 1 <= int(raw) <= len(cands):
        return cands[int(raw) - 1]
    if raw in cands or (allow_all and raw == "all"):
        return raw
    _fail(f"没有这个选项：{raw}")
    return None


def cmd_menu(_args) -> int:
    """Zero-memorization Chinese interactive terminal menu (bare `teleopctl` or `teleopctl menu`).
    Same keys as before (r / 1-9 / a / l / d / q); TTY-only colours; loops until 'q' or an interactive hand-off."""
    if not _interactive():
        build_parser().print_help()
        return 0
    while True:
        st = gl.get_console_state(log_name="ctrl")
        c, v = st["ctrl"], st["vision"]
        _clear_screen()
        print("\n".join(_menu_text(st)))
        sel = _ask(f"\n  {_bold('请选择')}{_dim('（输入编号后回车，直接回车退出）')} › ")
        if sel is None:
            return 0
        sel = sel.lower()
        if not sel or sel == "q":
            return 0
        if sel == "r":
            from scripts.g1_session import run_roban_go
            return run_roban_go()
        if sel == "1":
            from scripts.g1_session import run_go
            return run_go(None, link=None, route=None)
        if sel == "2":
            rid = _pick_route_interactive("default")
            if rid is not None:
                main(["stream", rid])
        elif sel == "3":
            cur_r = gl.current_stream_route()
            if cur_r in gl.TELEOP_ROUTES:
                print(f"\n  检测到当前视觉推流路线：{_green(_route_name(cur_r))}")
                rid = cur_r
            else:
                rid = _pick_route_interactive("default")
                if rid is None:
                    continue
            print(f"\n  {_bold('在哪里运行？')}")
            print(f"    {_key('1')}  电脑上仿真演练{_dim('（不连真机，默认）')}")
            print(f"    {_key('2')}  真机 · 落地阶段")
            mode = _ask("\n  请选择（回车 = 1）› ")
            if mode is None:
                return 0
            mode = mode.lower() or "1"
            if mode in ("1", "sim"):
                return main(["ctrl", "--sim", "--ground", "--route", rid])
            if mode in ("2", "real", "ground"):
                return main(["ctrl", "--ground", "--route", rid])
            _fail(f"没有这个选项：{mode}")
        elif sel == "4":
            cmd_routes(None)
        elif sel == "5":
            cmd_status(None)
        elif sel == "6":
            main(["free-cams"])
        elif sel == "7":
            return main(["web"])
        elif sel == "8":
            tgt = _pick_task(st, "停止哪个任务？", only="running", default="ctrl" if c["running"] else None,
                             allow_all=True)
            if tgt is not None:
                main(["stop", tgt])
        elif sel == "9":
            main(["compare"])
        elif sel == "h":
            return main(["home"])
        elif sel == "a":
            default_t = "ctrl" if c["running"] else ("stream" if v["running"] else "ctrl")
            tgt = _pick_task(st, "进入哪个任务窗口？", only="window", default=default_t)
            if tgt is not None:
                return main(["attach", tgt])
        elif sel == "l":
            default_t = "ctrl" if c["running"] else ("stream" if v["running"] else "ctrl")
            tgt = _pick_task(st, "查看哪个任务的日志？", only="log", default=default_t)
            if tgt is not None:
                return main(["log", tgt, "-f"])
        elif sel == "d":
            return cmd_d(None)
        else:
            _fail(f"没有这个选项：{sel!r}")
        again = _ask(_dim("\n  按回车返回主菜单，输入 q 退出 › "))
        if again is None or again.lower() == "q":
            return 0


def cmd_compare(args) -> int:
    """Offline MuJoCo side-by-side benchmark across named routes (default / r1 / r2 / r3)."""
    routes = tuple(args.routes or gl.TELEOP_ROUTE_ORDER)
    episodes = tuple(args.episodes or ("seq2_up", "seq2_sp"))
    out_path = gl.ROOT / "outputs" / "g1_teleop" / "smpl_sonic_benchmark" / f"compare_{time.strftime('%Y%m%d_%H%M%S')}.json"
    try:
        cmd = gl.build_route_compare_cmd(routes=routes, episodes=episodes, out_path=out_path)
    except ValueError as exc:
        return _fail(str(exc))
    if args.print:
        _printer("sim_eval", cmd, hardware=False)
        return 0
    if gl.tmux_bin() is None:
        return _fail(gl.TMUX_INSTALL_HINT)
    if gl.running("sim_eval"):
        return _fail("已有仿真评测正在运行。")
    gl.start("sim_eval", cmd, hardware=False)
    print(f"{_green('✓')} 已开始「四路线仿真对比」，在后台运行（只在电脑上仿真，不连真机）。")
    print(_dim("  看进度：teleopctl log sim_eval -f"))
    return 0


BASH_COMPLETION = r"""# teleopctl (and g1ctl alias) bash Tab completion:
#   eval "$(teleopctl completion)"  or  source scripts/teleopctl_completion.bash
_teleopctl_complete() {
    local cur prev sub
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    sub="${COMP_WORDS[1]:-}"
    local cmds="menu help g1 roban go routes status attach log d key stop free-cams probe stream ctrl home limp preview calib calib-solve v2p bench compare web completion"
    local routes="default r1 r2 r3 gmr_mhe lowlat smooth"
    local g1_routes="${routes} decoupled"
    if [[ ${COMP_CWORD} -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "${cmds}" -- "${cur}") )
        return 0
    fi
    case "${prev}" in
        --route)
            if [[ "${sub}" == "ctrl" ]]; then
                COMPREPLY=( $(compgen -W "${g1_routes} auto" -- "${cur}") )
            elif [[ "${sub}" == "g1" ]]; then
                COMPREPLY=( $(compgen -W "${g1_routes}" -- "${cur}") )
            else
                COMPREPLY=( $(compgen -W "${routes} roban" -- "${cur}") )
            fi
            return 0
            ;;
        --target) COMPREPLY=( $(compgen -W "roban2 roban" -- "${cur}") ); return 0 ;;
        --mode)
            if [[ "${sub}" == "home" ]]; then
                COMPREPLY=( $(compgen -W "stance ai" -- "${cur}") )
            else
                COMPREPLY=( $(compgen -W "stand-test arm heft decoupled" -- "${cur}") )
            fi
            return 0
            ;;
        --roban-mode) COMPREPLY=( $(compgen -W "stand-test arm heft decoupled" -- "${cur}") ); return 0 ;;
        --heading-mode) COMPREPLY=( $(compgen -W "auto imu_closed_loop yaw_rate" -- "${cur}") ); return 0 ;;
        --link) COMPREPLY=( $(compgen -W "wired wifi" -- "${cur}") ); return 0 ;;
        --preview-s) COMPREPLY=( $(compgen -W "0.25 0.5 1.0" -- "${cur}") ); return 0 ;;
        --smpl-mode) COMPREPLY=( $(compgen -W "v1 v2_neutral v2_fitted" -- "${cur}") ); return 0 ;;
        --retargeter) COMPREPLY=( $(compgen -W "gmr gmr_mhe" -- "${cur}") ); return 0 ;;
    esac
    case "${sub}" in
        g1) COMPREPLY=( $(compgen -W "${g1_routes} --route --link --preview-s --policy" -- "${cur}") ) ;;
        go) COMPREPLY=( $(compgen -W "${g1_routes} roban --route --link --preview-s --policy" -- "${cur}") ) ;;
        status) COMPREPLY=( $(compgen -W "--detail" -- "${cur}") ) ;;
        stream) COMPREPLY=( $(compgen -W "${routes} roban --route --target --roban-mode --print" -- "${cur}") ) ;;
        roban) COMPREPLY=( $(compgen -W "--mode --target --ctl --auto-activate --detach --print" -- "${cur}") ) ;;
        ctrl) COMPREPLY=( $(compgen -W "--ground --sim --decoupled --track-waist-yaw --heading-mode --route --policy --preview-s --steady --print --detach" -- "${cur}") ) ;;
        home) COMPREPLY=( $(compgen -W "--mode --link --sim --no-release-mode --no-stand-up --stand-action --yes --detach --print" -- "${cur}") ) ;;
        compare) COMPREPLY=( $(compgen -W "--routes --episodes --print" -- "${cur}") ) ;;
        key) COMPREPLY=( $(compgen -W "yes e x s r q d damp" -- "${cur}") ) ;;
        stop) COMPREPLY=( $(compgen -W "stream ctrl probe preview calib calib_solve sim_eval all" -- "${cur}") ) ;;
        attach|log) COMPREPLY=( $(compgen -W "stream ctrl probe preview calib calib_solve sim_eval" -- "${cur}") ) ;;
    esac
}
complete -F _teleopctl_complete teleopctl g1ctl
"""


def cmd_completion(_args) -> int:
    print(BASH_COMPLETION.strip())
    return 0


def cmd_help(_args) -> int:
    print(overview_text())
    return 0


def cmd_attach(args) -> int:
    if gl.tmux_bin() is None:
        return _fail(gl.TMUX_INSTALL_HINT)
    if args.task not in gl.task_windows():
        return _fail(f"没有「{gl.NAMES.get(args.task, args.task)}」的窗口（这个任务还没启动过）。")
    print(ATTACH_HELP if args.task == "ctrl" else LEAVE_WINDOW_HINT)
    return _attach(args.task)


def cmd_log(args) -> int:
    p = gl.RUN / f"{args.task}.log"
    if not p.exists():
        return _fail(f"「{gl.NAMES.get(args.task, args.task)}」还没有日志（{p}）。")
    tail = ["tail", "-n", str(args.lines)] + (["-F"] if args.follow else []) + [str(p)]
    os.execvp(tail[0], tail)
    return 0


def _send_key(key: str) -> int:
    if gl.tmux_bin() is None:
        return _fail(gl.TMUX_INSTALL_HINT)
    if key == "yes" and gl.running("ctrl") and not gl.ctrl_waiting_yes():
        # run_robot keeps lines typed before its prompt and would take an early "yes" as the power-up confirmation
        return _fail("控制器还没有提示输入 yes（上电前检查未完成或已上力），没有发送。")
    if not gl.send("ctrl", key):
        return _fail("控制器没有在运行。")
    print(f"{_green('✓')} 已发送 {key}（{KEY_HELP[key]}）。")
    return 0


def cmd_d(_args) -> int:
    """Emergency stop: G1 WBC/home -> 'd' (DAMPING); G1 decoupled -> 'd' (SAFE_STOP/DAMPING); Roban -> 'd' (SAFE_STOP)."""
    is_roban = gl.current_ctrl_robot_kind() == "roban"
    is_g1_dec = (not is_roban) and (gl.current_ctrl_g1_mode() == "decoupled")
    rc = _send_key("d")
    if rc != 0:
        return rc
    if is_roban:
        t_end = time.time() + 3.0
        while time.time() < t_end:
            txt = gl.current_run_text("ctrl", 50_000)
            if "phase SAFE_STOP" in txt or "SAFE-RESTORE" in txt or not gl.running("ctrl"):
                print(f"{_green('✓')} Roban 中继已安全退回（amp / arm auto）或已退出。")
                return 0
            time.sleep(0.05)
        gl.interrupt("ctrl")
        print(f"3 秒内没有确认 Roban 安全退出，已补发 Ctrl+C。请立刻用硬件停止：{gl.ROBAN_STOP_HINT}", file=sys.stderr)
        return 1
    t_end = time.time() + 1.5
    while time.time() < t_end:
        txt = gl.current_run_text("ctrl", 50_000)
        if "phase DAMPING" in txt or (is_g1_dec and "phase SAFE_STOP" in txt) or not gl.running("ctrl"):
            if is_g1_dec and "phase SAFE_STOP" in txt:
                print(f"{_green('✓')} G1 解耦控制器已停走并释放双臂（退回 ai 安全站立）或已退出。")
            else:
                print(f"{_green('✓')} 控制器已进入阻尼（机器人已卸力）或已退出。")
            return 0
        time.sleep(0.05)
    print("1.5 秒内没有在日志里看到阻尼（DAMPING）：立刻用遥控器 L2+B 或物理停止措施！", file=sys.stderr)
    return 1


def cmd_key(args) -> int:
    return _send_key(args.key)


def cmd_stop(args) -> int:
    if gl.tmux_bin() is None:
        return _fail(gl.TMUX_INSTALL_HINT)
    names = list(gl.NAMES) if args.task == "all" else [args.task]
    sent = [n for n in names if gl.interrupt(n)]
    if not sent:
        return _fail("没有正在运行的任务。" if args.task == "all" else f"「{gl.NAMES.get(args.task, args.task)}」没有在运行。")
    print(f"{_green('✓')} 已通知停止：" + "、".join(gl.NAMES[n] for n in sent) + _dim("（等同在窗口里按 Ctrl+C）"))
    if "ctrl" in sent:
        if gl.current_ctrl_robot_kind() == "roban":
            print("  Roban 中继会自动退回安全站立（amp / arm auto）后退出。")
        else:
            print("  G1 控制器收到后会立即阻尼；想柔和停下请改用 teleopctl key q。")
    return 0


def _holders_text(rows: list[dict]) -> str:
    return "\n".join(f"  PID {r['pid']}{'' if r['own'] else '（其他用户）'}：{shlex.join(r['argv'])[:160]}" for r in rows)


def _wait(cond, deadline: float) -> bool:
    while not cond():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)
    return True


def cmd_free_cams(args) -> int:
    """Release the cameras: Ctrl+C to our camera tasks (same guard as stream_stop: never while the controller runs),
    wait for them to save their logs and exit; then camera programs started outside the launcher are reported, or with
    --others (own user only) sent one SIGINT after ours are gone (a second Ctrl+C could abort a run_vision log save).
    SIGINT only: nothing is killed harder."""
    have_tmux = gl.tmux_bin() is not None
    ours = [n for n in gl.CAMERA_USERS if have_tmux and gl.running(n)]
    if "stream" in ours and gl.running("ctrl"):
        return _fail("控制器运行期间不能停止视觉推流，请先停控制器（teleopctl key q 或 teleopctl d）。")
    deadline = time.monotonic() + args.wait_s
    for n in ours:
        gl.interrupt(n)
    if ours:
        print("已通知停止：" + "、".join(gl.NAMES[n] for n in ours) + "，正在等它们保存日志并退出…", flush=True)
        if not _wait(lambda: not any(gl.running(n) for n in ours), deadline):
            still = [gl.NAMES[n] for n in ours if gl.running(n)]
            return _fail(f"等了 {args.wait_s:g} 秒，「{'、'.join(still)}」还没退出（可能还在保存日志）；"
                         "可以用 teleopctl attach 看看，稍后再运行本命令。")
    sent = []
    if args.others:
        sent = [r for r in gl.camera_holders() if r["own"]]
        for r in sent:
            try:
                os.kill(r["pid"], 2)
            except ProcessLookupError:
                pass
        if sent:
            print("已发送 Ctrl+C（SIGINT）：\n" + _holders_text(sent), flush=True)
            _wait(lambda: not gl.camera_holders(), deadline)
    left = gl.camera_holders()
    if left:
        hint = "" if args.others else "\n这些不是控制台启动的程序；确认可以停止后，加 --others 再运行一次。"
        return _fail(f"相机仍被占用：\n{_holders_text(left)}{hint}")
    print(f"{_green('✓')} " + ("相机已空闲。" if ours or sent else "相机本来就空闲（没有发现占用相机的程序）。"))
    return 0


def _resolve_cli_policy(args, default_policy: str) -> str | None:
    """Resolve (--policy, --preview-s) into a console policy choice; prints error and returns None on conflict."""
    pol = getattr(args, "policy", None)
    prev = getattr(args, "preview_s", None)
    if prev is None:
        return pol or default_policy
    mapped = gl.SONIC_PREVIEW_TO_POLICY.get(float(prev))
    if mapped is None:
        _fail(f"不支持 --preview-s={prev}（可选 0.25 / 0.5 / 1.0）。")
        return None
    if pol is not None and pol != mapped:
        _fail(f"--policy {pol} 与 --preview-s {prev:g} 冲突（请只写其中一个，或改用 --policy {mapped}）。")
        return None
    return mapped


def _resolve_route_arg(pos_val: str | None, opt_val: str | None, *, allow_auto: bool = False,
                       allow_decoupled: bool = False) -> tuple[bool, str | None]:
    """Merge optional positional `route` and `--route` into canonical route ID."""
    if pos_val is not None and opt_val is not None and pos_val.strip().lower() != opt_val.strip().lower():
        _fail(f"路线写了两次且不一致（{pos_val!r} 与 --route {opt_val!r}）：两者冲突，请只写一个。")
        return False, None
    raw = opt_val if opt_val is not None else pos_val
    if raw is None:
        return True, None
    key = str(raw).strip().lower()
    if allow_auto and key == "auto":
        return True, "auto"
    try:
        return True, gl.resolve_teleop_route(key, allow_decoupled=allow_decoupled)["id"]
    except ValueError as exc:
        _fail(str(exc))
        return False, None


def cmd_go(args) -> int:
    raw_pos = (getattr(args, "route_pos", None) or "").strip().lower()
    raw_opt = (getattr(args, "route", None) or "").strip().lower()
    cmd_name = getattr(args, "command", None) or "g1"
    if cmd_name == "go" and (raw_pos == "roban" or raw_opt == "roban"):
        if not _interactive():
            return _fail("teleopctl go roban 需要在交互终端里运行（要输入 e / x / q / d）。")
        from scripts.g1_session import run_roban_go
        return run_roban_go()
    if not _interactive():
        return _fail(f"teleopctl {cmd_name} 需要在交互终端里运行（要输入 yes / e / x / q）。")
    ok_r, route = _resolve_route_arg(getattr(args, "route_pos", None), getattr(args, "route", None), allow_decoupled=True)
    if not ok_r:
        return 1
    asked_policy = getattr(args, "policy", None) is None and getattr(args, "preview_s", None) is None
    policy = None if asked_policy else _resolve_cli_policy(args, gl.DEFAULT_POLICY_CHOICE)   # None: chosen in the wizard
    if policy is None and not asked_policy:
        return 1
    if route is None and not asked_policy:
        route = "default"
    from scripts.g1_session import run_go
    return run_go(policy, link=getattr(args, "link", None), route=route)


def cmd_roban(args) -> int:
    """Roban 2.2 unified command: one-shot --ctl, --print preview, --detach relay start, or interactive wizard."""
    if getattr(args, "ctl", None) is not None:
        try:
            t = gl.roban_target_cfg(args.target)
        except ValueError as exc:
            return _fail(str(exc))
        if args.print:
            remote_script = gl._remote_dir_shell(str(t["remote_relay_path"]))
            cmd = [*gl._ssh_base(t, tty=False), f"{shlex.quote(str(t['remote_python']))} {remote_script} --ctl {shlex.quote(args.ctl)}"]
            print(f"# Roban RPC ({t['label']})")
            print(shlex.join(cmd))
            return 0
        ok, out = gl.roban_remote_ctl(args.ctl, t["target"])
        if out:
            print(out)
        if not ok:
            return _fail(f"Roban 板载命令（{args.ctl!r}）执行失败。")
        return 0

    if args.print:
        try:
            t = gl.roban_target_cfg(args.target)
            m = gl.roban_mode_cfg(args.mode or "heft")
            stream_cmd = gl.build_roban_stream_cmd(target=t["target"], mode=m["mode"])
            relay_cmd = gl.build_roban_relay_cmd(
                target=t["target"],
                mode=m["mode"],
                interactive=not bool(args.auto_activate),
                auto_activate=bool(args.auto_activate),
            )
        except ValueError as exc:
            return _fail(str(exc))
        _printer("stream", stream_cmd, hardware=True)
        print("")
        _printer("ctrl", relay_cmd, hardware=True)
        return 0

    if args.detach:
        if args.mode is None:
            return _fail("--detach 需要写明模式：--mode stand-test|arm|heft|decoupled。")
        params = {
            "target": args.target,
            "mode": args.mode,
            "interactive": not bool(args.auto_activate),
            "auto_activate": bool(args.auto_activate),
        }
        rc = _run_action("roban_ctrl_start", params, args, log_name="ctrl")
        if rc == 0:
            print(gl.ROBAN_STOP_HINT)
            print("进入 Roban 控制窗口：teleopctl attach（e 开始 · x 暂停 · q 或 d 退出）")
        return rc

    if not _interactive():
        return _fail("teleopctl roban 向导需要在交互终端里运行（或加 --print / --detach / --ctl）。")
    from scripts.g1_session import run_roban_go
    return run_roban_go(target=args.target, mode=args.mode, auto_activate=bool(args.auto_activate))


def cmd_probe(args) -> int:
    return _run_action("probe", {}, args, log_name="probe")


def cmd_stream(args) -> int:
    raw_pos = (getattr(args, "route_pos", None) or "").strip().lower()
    raw_opt = (getattr(args, "route", None) or "").strip().lower()
    if raw_pos == "roban" or raw_opt == "roban":
        if raw_pos and raw_opt and raw_pos != raw_opt:
            return _fail(f"路线写了两次且不一致（{args.route_pos!r} 与 --route {args.route!r}）：两者冲突，请只写一个。")
        params: dict = {
            "route": "roban",
            "target": getattr(args, "target", None),
            "roban_mode": getattr(args, "roban_mode", None) or "heft",
        }
        return _run_action("stream_start", params, args, log_name="stream")
    ok_r, route = _resolve_route_arg(getattr(args, "route_pos", None), getattr(args, "route", None))
    if not ok_r:
        return 1
    params = {}
    if route is not None:
        params["route"] = route
    if getattr(args, "retargeter", None) is not None:
        params["retargeter"] = args.retargeter
    elif route is None:
        params["retargeter"] = "gmr"
    if bool(getattr(args, "smpl", False)):
        params["smpl_stream"] = True
    if getattr(args, "smpl_mode", None) is not None:
        params["smpl_mode"] = args.smpl_mode
    if bool(getattr(args, "dual_stream", False)):
        params["dual_stream"] = True
    return _run_action("stream_start", params, args, log_name="stream")


def _ctrl_reminder(args, policy: str, route_id: str | None = None) -> list[str]:
    hang = not args.ground
    rem = ["机器人在吊架保护下，电源开关旁有人值守；遥控器拿在手里（L2+B = 阻尼，未在实机核对前不要依赖）。",
           "吊架阶段：双脚完全离地。" if hang else "落地阶段：本次开机已在吊架上释放过 ai；上力后吊带随时准备接住体重。"]
    if route_id in gl.TELEOP_ROUTES and gl.TELEOP_ROUTES[route_id]["sim_only"]:
        rem.append(f"{gl.TELEOP_ROUTES[route_id]['label']} 目前仅通过 MuJoCo 仿真验证，尚未在真机落地测试。")
    warn = gl.policy_warning(policy)
    if warn:
        rem.append(warn)
    base, _ = gl.resolve_policy_choice(policy)
    if base in ("sonic", "sonic_lowlat") and not hang:
        rem.append("SONIC 落地：双脚必须承重（不能悬空啮合），保护绳微松；先只站立观察，再啮合。")
    return rem


def cmd_ctrl(args) -> int:
    ok_r, route = _resolve_route_arg(None, getattr(args, "route", None), allow_auto=True, allow_decoupled=True)
    if not ok_r:
        return 1
    if bool(getattr(args, "decoupled", False)) or route == "decoupled":
        if not args.sim and not args.print:
            print(f"\n  {_bold('启动 G1 上下身解耦控制')} · LocoClient 速度/方向 + rt/arm_sdk 上半身")
            print(f"  {_yellow('请先确认：')}")
            print("    • G1 自带运动服务 ai 正在运行且处于平衡站立（可用 `teleopctl home --mode ai` 确认/起立）。")
            print("    • 周围场地空旷、在龙门架吊绳保护下、遥控器 L2+B 在手边。")
            print("    • 启动后停在 STANDBY 安全站立，按 e 开始解耦跟随 · x 暂停 · q 柔和退出 · d 立即停走放手。")
        params_dec: dict = {
            "sim": args.sim,
            "link": getattr(args, "link", None) or "wired",
            "track_waist_yaw": bool(getattr(args, "track_waist_yaw", False)),
            "heading_mode": getattr(args, "heading_mode", None),
            "linear_scale": getattr(args, "linear_scale", None),
            "max_fwd": getattr(args, "max_fwd", None),
            "max_yaw": getattr(args, "max_yaw", None),
            "duration_s": args.duration_s,
        }
        rc = _run_action("g1_decoupled_start", params_dec, args, log_name="ctrl")
        if rc != 0 or args.print:
            return rc
        print(_red(gl.STOP_HINT))
        if args.detach or not _interactive():
            print("进入控制窗口：teleopctl attach")
            return 0
        print(ATTACH_HELP)
        time.sleep(0.3)
        return _attach("ctrl")

    pol_explicit = getattr(args, "policy", None) is not None or getattr(args, "preview_s", None) is not None
    policy_cli = _resolve_cli_policy(args, gl.DEFAULT_POLICY_CHOICE) if pol_explicit else None
    if pol_explicit and policy_cli is None:
        return 1

    eff_route = None
    if route == "auto":
        cur_r = gl.current_stream_route()
        eff_route = cur_r if cur_r in gl.TELEOP_ROUTES else ("default" if cur_r != "smpl_v1" else None)
        eff_policy = policy_cli or (gl.TELEOP_ROUTES[eff_route]["policy"] if eff_route else gl.DEFAULT_POLICY_CHOICE)
    elif route is not None:
        eff_route = route
        eff_policy = policy_cli or gl.TELEOP_ROUTES[route]["policy"]
    else:
        eff_policy = policy_cli or gl.DEFAULT_POLICY_CHOICE

    if not args.sim and not args.print:
        r_tag = f" · {_route_name(eff_route)}" if eff_route in gl.TELEOP_ROUTES else ""
        stage = ("吊架阶段（关节位置跟随 pd_reference）" if not args.ground
                 else f"落地阶段（{gl.POLICY_LABELS.get(eff_policy, eff_policy)}）")
        print(f"\n  {_bold('启动 G1 真机控制')} · {stage}{r_tag}")
        print(f"  {_yellow('请先确认：')}")
        for line in _ctrl_reminder(args, eff_policy, eff_route):
            print(f"    • {line}")
        print("    • 控制窗口里会要求输入 yes 才上力。")

    params: dict = {
        "sim": args.sim,
        "hang": not args.ground,
        "alignment_mode": args.align,
        "duration_s": args.duration_s,
        "release_mode": args.release_mode,
        "ref_preset": "steady" if getattr(args, "steady", False) else None,
    }
    if route is not None:
        params["route"] = route
        if policy_cli is not None:
            params["policy"] = policy_cli
        if getattr(args, "encoder_mode", None) is not None:
            params["encoder_mode"] = args.encoder_mode
    else:
        params["policy"] = eff_policy
        params["encoder_mode"] = getattr(args, "encoder_mode", None) or "g1"
    rc = _run_action("ctrl_start", params, args, log_name="ctrl")
    if rc != 0 or args.print:
        return rc
    print(_red(gl.STOP_HINT))
    if args.detach or not _interactive():
        print("进入控制窗口：teleopctl attach")
        return 0
    print(ATTACH_HELP)
    time.sleep(0.3)
    return _attach("ctrl")


def cmd_home(args) -> int:
    mode = str(getattr(args, "mode", "stance") or "stance")
    if not args.print and not args.sim:
        print(gl.G1_HOME_REMINDER)
        prompt = ("确认机器人挂在吊架上、双脚悬空且吊绳拉紧" if mode == "stance"
                  else "确认机器人安全放置且周围无人（即将检查/恢复自带 ai 并起立）")
        if not _confirm(prompt, args.yes):
            return _fail("没有确认。")
    params = {
        "mode": mode,
        "sim": bool(args.sim),
        "link": getattr(args, "link", None) or "wired",
        "release_mode": not bool(getattr(args, "no_release_mode", False)),
        "no_stand_up": bool(getattr(args, "no_stand_up", False)),
        "stand_action": str(getattr(args, "stand_action", "auto") or "auto"),
        "duration_s": float(getattr(args, "duration_s", 0.0) or 0.0),
        "yes": bool(args.yes),
    }
    rc = _run_action("ctrl_home", params, args, log_name="ctrl")
    if rc != 0 or args.print:
        return rc
    print(_red(gl.STOP_HINT))
    if args.detach or not _interactive():
        print("进入归位控制窗口：teleopctl attach")
        return 0
    print(ATTACH_HELP)
    time.sleep(0.3)
    return _attach("ctrl")


def cmd_limp(args) -> int:
    if not args.print:
        print("G1 卸力：所有关节将立刻完全没力（零力矩）\n" + gl.LIMP_REMINDER)
        if not _confirm("确认机器人挂在吊架上、吊绳拉紧", args.yes):
            return _fail("没有确认。")
    rc = _run_action("ctrl_limp", {}, args, log_name="ctrl")
    if rc != 0 or args.print:
        return rc
    print(_red(gl.STOP_HINT))
    if args.detach or not _interactive():
        print("进入控制窗口：teleopctl attach")
        return 0
    print(ATTACH_HELP)
    time.sleep(0.3)
    return _attach("ctrl")


def cmd_preview(args) -> int:
    return _run_action("preview_start", {"record_raw": args.record_raw}, args, log_name="preview")


def cmd_calib(args) -> int:
    for line in gl.CALIB_GUIDE.get(args.phase, ()):
        print(f"  • {line}")
    params = {
        "phase": args.phase,
        "session": args.session,
        "no_window": bool(args.no_window),
        "exposure_us": args.exposure_us,
        "still_s": args.still_s,
        "reuse_intrinsics": args.reuse_intrinsics,
    }
    return _run_action("calib_start", params, args, log_name="calib")


def cmd_calib_solve(args) -> int:
    params = {"session": args.session, "square_mm": args.square_mm, "thickness_mm": args.thickness_mm}
    return _run_action("calib_solve", params, args, log_name="calib_solve")


def cmd_v2p(args) -> int:
    policy = _resolve_cli_policy(args, "yahmp")
    if policy is None:
        return 1
    params = {"vision_run": args.run, "policy": policy, "with_video": not args.no_video}
    return _run_action("sim_v2p_start", params, args, log_name="sim_eval")


def cmd_bench(args) -> int:
    policy = _resolve_cli_policy(args, "yahmp")
    if policy is None:
        return 1
    params = {"preset": args.preset, "mode": args.mode, "policy": policy}
    return _run_action("sim_bench_start", params, args, log_name="sim_eval")


def cmd_web(args) -> int:
    from scripts.g1_web_console import run_web
    return run_web(host=args.host, port=args.port)


# ---- 命令行帮助（中文）-------------------------------------------------------------------------------------------------
OVERVIEW = (
    ("开始实验", (
        ("teleopctl", "打开主菜单，跟着提示一步步来（推荐）"),
        ("teleopctl g1 [路线]", "宇树 G1 实验向导；路线写 r1 / r2 / r3，不写则启动后再选"),
        ("teleopctl roban", "乐聚 Roban 实验向导；站好后按 e 开始跟随"),
    )),
    ("查看", (
        ("teleopctl status", "现在什么在运行、机器人在哪个阶段、下一步做什么"),
        ("teleopctl routes", "对比 G1 的四条控制路线"),
        ("teleopctl log [任务] -f", "持续查看某个任务的日志"),
        ("teleopctl attach [任务]", "回到任务窗口（先按 Ctrl+B 再按 D 离开，任务不会停）"),
        ("teleopctl web", "在浏览器里看画面和日志（只能看，不能控制）"),
    )),
    ("分步操作", (
        ("teleopctl stream [路线]", "只开启视觉推流（Roban 写 roban）"),
        ("teleopctl home [--mode stance|ai]", "G1 自动归位（模仿 Roban：吊架避碰归位站姿，无须手掰；或恢复 ai 站立）"),
        ("teleopctl ctrl --ground --route auto", "只启动 G1 控制，自动匹配当前路线（加 --decoupled 解耦；--sim 演练）"),
        ("teleopctl key <按键>", "给控制窗口发按键：yes 确认上力 · e 开始 · x 暂停 · r 重新归位 · q 停机"),
        ("teleopctl stop <任务|all>", "停止后台任务"),
        ("teleopctl free-cams", "释放被占用的相机"),
        ("teleopctl probe", "只读检查 G1 连接（2 秒，不发送任何动作）"),
        ("teleopctl limp", "G1 传统卸力（零力矩手动扶正，仅吊架；推荐优先用 teleopctl home）"),
    )),
    ("标定与仿真", (
        ("teleopctl preview", "只看相机画面，不连机器人"),
        ("teleopctl calib --phase <阶段>", "相机标定采集：intrinsics 内参 → extrinsics 外参 → floor 地面"),
        ("teleopctl calib-solve …", "三步采集完后计算标定结果"),
        ("teleopctl compare", "在电脑上用仿真对比四条路线（不连真机）"),
        ("teleopctl v2p / bench", "其他离线仿真评测"),
    )),
    ("紧急停止", (
        ("teleopctl d", "立即急停，不用确认（G1 进入阻尼 / Roban 退回安全站立）"),
    )),
)


def overview_text() -> str:
    col = 33
    lines = [
        "",
        f"  {_title('teleopctl · 遥操作控制台')}  {_dim('宇树 G1 EDU · 乐聚 Roban 2.2')}",
        "",
        "  直接输入 teleopctl 打开主菜单，跟着提示一步步来就行。",
    ]
    for group, items in OVERVIEW:
        lines.append("")
        lines.append(f"  {_bold(group)}")
        for cmd, desc in items:
            if _width(cmd) > col - 2:
                lines.append(f"    {_cyan(cmd)}")
                lines.append(f"    {' ' * col}{desc}")
            else:
                lines.append(f"    {_cyan(_pad(cmd, col))}{desc}")
    lines += [
        "",
        f"  {_red(gl.STOP_HINT)}",
        f"  {_red(gl.ROBAN_STOP_HINT)}",
        "",
        _dim("  查看某个命令的全部参数：teleopctl <命令> -h    开启 Tab 补全：eval \"$(teleopctl completion)\""),
        "",
    ]
    return "\n".join(lines)


_WRAP_TOKEN = re.compile(r"[\x21-\x7e]+|\s+|.")       # ASCII words stay whole; CJK may break anywhere
_NO_LINE_START = set("，。；：、）》」』！？,.;:)")


def _wrap_cn(text: str, width: int) -> list[str]:
    """Greedy wrap by terminal columns (CJK = 2); keeps ASCII words whole, no line starts with closing punctuation."""
    lines, cur, used = [], "", 0
    for tok in _WRAP_TOKEN.findall(text):
        if tok.isspace():
            if cur:
                cur, used = cur + " ", used + 1
            continue
        tw = _disp_width(tok)
        if used + tw > width and cur.strip() and tok[0] not in _NO_LINE_START:
            lines.append(cur.rstrip())
            cur, used = "", 0
        cur, used = cur + tok, used + tw
    if cur.strip():
        lines.append(cur.rstrip())
    return lines or [""]


class _CnHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Chinese usage prefix; option column and wrapping measured in terminal columns, not characters."""

    def add_usage(self, usage, actions, groups, prefix=None):
        super().add_usage(usage, actions, groups, prefix="用法：" if prefix is None else prefix)

    def add_argument(self, action):
        super().add_argument(action)
        if action.help is not argparse.SUPPRESS:            # argparse measured the invocation with len()
            inv = self._format_action_invocation(action)
            extra = _disp_width(inv) - len(inv)
            if extra > 0:
                self._action_max_length = max(self._action_max_length, len(inv) + extra + self._current_indent)

    def _format_action(self, action):
        text = super()._format_action(action)
        inv = self._format_action_invocation(action)
        extra = _disp_width(inv) - len(inv)
        first, nl, rest = text.partition("\n")
        i = first.find(inv)
        if extra > 0 and i >= 0:
            tail = first[i + len(inv):]
            pad = len(tail) - len(tail.lstrip(" "))
            if tail.strip() and pad - extra >= 2:
                first = first[:i + len(inv)] + tail[extra:]
        return first + nl + rest

    def _split_lines(self, text, width):
        return _wrap_cn(self._whitespace_matcher.sub(" ", text).strip(), width)

    def _fill_text(self, text, width, indent):
        out = []
        for line in text.splitlines():
            lead = line[:len(line) - len(line.lstrip(" "))]
            if _disp_width(line) <= width:
                out.append(indent + line)
                continue
            for part in _wrap_cn(line.strip(), width - len(lead)):
                out.append(indent + lead + part)
        return "\n".join(out)


def _choices_text(raw: str) -> str:
    return " / ".join(x.strip().strip("'") for x in raw.split(","))


_ERR_RULES = (
    (re.compile(r"^argument 命令: invalid choice: '?([^' ]*)'?.*$"),
     lambda m: f"没有「{m.group(1)}」这个命令"),
    (re.compile(r"^argument (\S+): invalid choice: '?(.*?)'? \(choose from (.*)\)$"),
     lambda m: f"{m.group(1)}：不认识「{m.group(2)}」，可选 {_choices_text(m.group(3))}"),
    (re.compile(r"^the following arguments are required: (.*)$"),
     lambda m: f"缺少必填参数：{m.group(1)}"),
    (re.compile(r"^unrecognized arguments: (.*)$"),
     lambda m: f"不认识的参数：{m.group(1)}"),
    (re.compile(r"^argument (\S+): expected one argument$"),
     lambda m: f"{m.group(1)} 后面需要跟一个值"),
    (re.compile(r"^argument (\S+): expected at least one argument$"),
     lambda m: f"{m.group(1)} 后面至少需要一个值"),
    (re.compile(r"^argument (\S+): invalid \w+ value: '?(.*?)'?$"),
     lambda m: f"{m.group(1)}：「{m.group(2)}」格式不对"),
    (re.compile(r"^ambiguous option: (\S+) could match (.*)$"),
     lambda m: f"选项 {m.group(1)} 有歧义，可能是：{m.group(2)}"),
)


def _cn_error(message: str) -> str:
    for pat, repl in _ERR_RULES:
        m = pat.match(message)
        if m:
            return repl(m)
    return message


class _CnParser(argparse.ArgumentParser):
    """ArgumentParser with Chinese headings, -h text and error messages."""

    def __init__(self, *args, **kwargs):
        kwargs["formatter_class"] = _CnHelpFormatter
        kwargs["add_help"] = False
        super().__init__(*args, **kwargs)
        self._positionals.title = "参数"
        self._optionals.title = "选项"
        self.add_argument("-h", "--help", action="help", default=argparse.SUPPRESS, help="显示这份说明后退出")

    def format_help(self) -> str:
        return super().format_help().replace("\n参数:\n", "\n参数：\n").replace("\n选项:\n", "\n选项：\n")

    def error(self, message):
        self.print_usage(sys.stderr)
        top = self.prog == "teleopctl"
        hint = "输入 teleopctl help 查看全部命令。" if top else f"输入 {self.prog} -h 查看说明。"
        self.exit(2, f"✗ {_cn_error(message)}\n  {hint}\n")


class _TopParser(_CnParser):
    def format_help(self) -> str:
        return overview_text() + "\n"


def build_parser() -> argparse.ArgumentParser:
    ap = _TopParser(prog="teleopctl", usage="teleopctl [命令] [参数]")
    sub = ap.add_subparsers(dest="command", required=False, metavar="命令", parser_class=_CnParser)
    tasks = list(gl.NAMES)
    task_help = "任务：" + " / ".join(f"{k}={v}" for k, v in gl.NAMES.items())
    pol_help = "；".join(f"{p}{'=' + gl.POLICY_LABELS[p] if p in gl.POLICY_LABELS else ''}" for p in gl.POLICY_CHOICES)

    def cmd(name, desc, fn):
        sp = sub.add_parser(name, prog=f"teleopctl {name}", description=desc)
        sp.set_defaults(func=fn)
        return sp

    def starter(name, desc, fn, *, attachable=False):
        sp = cmd(name, desc, fn)
        sp.add_argument("--print", action="store_true", help="只显示将要执行的命令，不真正启动")
        if attachable:
            sp.add_argument("--detach", action="store_true", help="启动后留在当前终端，不自动进入控制窗口")
        return sp

    prev_choices = tuple(sorted(gl.SONIC_PREVIEW_TO_POLICY))
    prev_help = "SONIC 预瞄时长（秒，与 --policy 二选一）：0.25 / 0.5 / 1.0"

    def add_policy_flags(sp, default_pol: str) -> None:
        sp.add_argument("--policy", default=None, choices=gl.POLICY_CHOICES, metavar="策略",
                        help=f"控制策略：{pol_help}（默认 {default_pol}）")
        sp.add_argument("--preview-s", type=float, default=None, choices=prev_choices, metavar="秒", help=prev_help)

    def add_g1_wizard_flags(sp, *, allow_roban: bool = False) -> None:
        extra = "；也可写 roban" if allow_roban else ""
        sp.add_argument("route_pos", nargs="?", default=None, metavar="路线",
                        help=ROUTE_HELP + extra + "。不写则启动后再选")
        sp.add_argument("--route", default=None, metavar="路线", help="同上，写成选项的形式")
        add_policy_flags(sp, gl.DEFAULT_POLICY_CHOICE)
        sp.add_argument("--link", default=None, choices=gl.LINKS,
                        help="连接方式：wired = 控制器跑在本机（有线）；wifi = 控制器跑在机器人板载电脑。不写则启动后询问")
        sp.set_defaults(func=cmd_go)

    cmd("menu", "打开中文主菜单（直接输入 teleopctl 也一样）。", cmd_menu)
    cmd("help", "分组列出全部命令。", cmd_help)

    sp = sub.add_parser("g1", prog="teleopctl g1", description=(
        "宇树 G1 EDU 实验向导，依次进行：\n"
        "  选路线 → 上力前检查 → 视觉推流 → 只读探测\n"
        "  → 空跑检查（不发力矩）→ 吊架卸力（需要时）→ 落地跟随\n"
        "急停：遥控器 L2+B；向导里按 Ctrl+C 或输入 d；或任意终端 teleopctl d。\n\n"
        "例：\n  teleopctl g1\n  teleopctl g1 r1\n  teleopctl g1 --preview-s 0.5 --link wired"))
    add_g1_wizard_flags(sp, allow_roban=False)

    sp = starter("roban", (
        "乐聚 Roban 2.2 实验向导，依次进行：\n"
        "  连接检查 → 自动站好（AMP 安全站立）→ 开启视觉推流 → 按 e 开始跟随\n"
        "控制窗口里的按键：e 开始 · x 暂停 · s 查看状态 · q 或 d 安全退出。\n\n"
        "例：\n  teleopctl roban\n  teleopctl roban --mode arm\n  teleopctl roban --mode decoupled\n  teleopctl roban --ctl list"), cmd_roban, attachable=True)
    sp.add_argument("--mode", default=None, choices=("stand-test", "stand_test", "arm", "heft", "decoupled"),
                    help="模式：stand-test = 站立演练；arm = 仅上肢（8 自由度）；heft = 全身（21 自由度）；decoupled = 上下身解耦（AMP 速度/方向 + 双臂 8 自由度）。不写则启动后选择")
    sp.add_argument("--target", default=None, metavar="目标机",
                    help="哪台 Roban（见 configs/real_robot_roban.json，默认 roban2，也可选 roban）")
    sp.add_argument("--auto-activate", action="store_true",
                    help="站好后自动开始跟随（默认关闭：停在 AMP 安全站立，等你按 e）")
    sp.add_argument("--ctl", default=None, metavar="命令",
                    help="只在 Roban 上执行一条查询/切换命令后退出，例如 list、'switch amp'、'mode arm auto'")

    sp = sub.add_parser("go", prog="teleopctl go", description="旧命令别名：等同 teleopctl g1；写 roban 则等同 teleopctl roban。")
    add_g1_wizard_flags(sp, allow_roban=True)

    cmd("routes", "对比 G1 的四条控制路线：延迟、倾斜、抖动，以及真机试跑建议。", cmd_routes)
    sp = cmd("status", "查看现在什么在运行、机器人在哪个阶段，以及下一步建议。", cmd_status)
    sp.add_argument("--detail", "-v", action="store_true", help="同时显示每个任务的完整命令和数据通道")
    sp = cmd("attach", f"回到某个任务的窗口。{LEAVE_WINDOW_HINT}", cmd_attach)
    sp.add_argument("task", nargs="?", default="ctrl", choices=tasks, metavar="任务", help=task_help + "（默认 ctrl）")
    sp = cmd("log", "查看任务日志。", cmd_log)
    sp.add_argument("task", nargs="?", default="ctrl", choices=tasks, metavar="任务", help=task_help + "（默认 ctrl）")
    sp.add_argument("-n", "--lines", type=int, default=60, metavar="行数", help="先显示最后多少行（默认 60）")
    sp.add_argument("-f", "--follow", action="store_true", help="持续滚动显示新日志（Ctrl+C 退出查看，不影响任务）")
    cmd("d", ("立即急停，不用确认：G1 进入阻尼，Roban 退回安全站立后退出。任何终端都能用。\n"
              "首选仍是硬件：G1 遥控器 L2+B；Roban 手柄 X 或机身急停。"), cmd_d)
    sp = cmd("key", ("给控制窗口发送一个按键：\n"
                     "  yes  确认上力（仅 G1，且只在控制器提示时才会发送）\n"
                     "  e    开始跟随          x  暂停跟随\n"
                     "  s    查看板载状态（Roban）\n"
                     "  q    柔和停下并退出    d  立即急停"), cmd_key)
    sp.add_argument("key", choices=list(KEY_HELP), metavar="按键", help="yes / e / x / s / q / d")
    sp = cmd("stop", "停止后台任务（等同在窗口里按 Ctrl+C）。G1 控制器会立即阻尼，Roban 会自动退回安全站立。", cmd_stop)
    sp.add_argument("task", choices=[*tasks, "all"], metavar="任务", help=task_help + "；all = 全部")

    sp = cmd("free-cams", "释放相机：停止视觉推流、预览和标定采集，等它们保存好日志再退出。控制器运行时不会停推流。",
             cmd_free_cams)
    sp.add_argument("--others", action="store_true", help="也通知本用户在终端里直接启动的相机程序退出")
    sp.add_argument("--wait-s", type=float, default=60.0, metavar="秒",
                    help="最多等多少秒（默认 60；长时间推流保存日志会慢一些）")

    starter("probe", "只读检查 G1：连接 2 秒读取状态，不发送任何动作指令。", cmd_probe)
    sp = starter("stream", (
        "只开启视觉推流（相机 → 人体姿态 → 机器人动作参考）。\n"
        "路线：不写 = 默认主线；r1 / r2 / r3 = 仅仿真验证的三条新路线；roban = 乐聚 Roban。\n\n"
        "例：\n  teleopctl stream\n  teleopctl stream r2\n  teleopctl stream roban --roban-mode arm"), cmd_stream)
    sp.add_argument("route_pos", nargs="?", default=None, metavar="路线", help=ROUTE_HELP + "；或 roban（默认 default）")
    sp.add_argument("--route", default=None, metavar="路线", help="同上，写成选项的形式")
    sp.add_argument("--target", default=None, metavar="目标机", help="哪台 Roban（仅路线为 roban 时有效，默认 roban2）")
    sp.add_argument("--roban-mode", default=None, choices=("stand-test", "stand_test", "arm", "heft", "decoupled"),
                    help="Roban 推流模式（仅路线为 roban 时有效）：heft / arm / decoupled = 实时视觉；stand-test = 固定站立动作")
    sp.add_argument("--retargeter", default=None, choices=gl.STREAM_RETARGETERS,
                    help="高级 · 主参考重定向器（默认 gmr；一般直接写 teleopctl stream r1）")
    sp.add_argument("--smpl", action="store_true",
                    help="高级 · 同时发布 SMPL 参考（一般直接写 teleopctl stream r2 或 r3）")
    sp.add_argument("--smpl-mode", default=None, choices=tuple(gl.SMPL_STREAM_MODES),
                    help="高级 · SMPL 档位 v1 / v2_neutral / v2_fitted（一般直接写 teleopctl stream r2 或 r3）")
    sp.add_argument("--dual-stream", action="store_true",
                    help="高级 · r2/r3 默认只发 SMPL 流（每帧省 4–6 ms）；加此项同时保留 GMR 主流")

    sp = starter("ctrl", (
        "只启动 G1 控制器。默认是吊架阶段；加 --ground 为落地阶段；加 --decoupled 为上下身解耦模式；加 --sim 仿真演练。\n"
        "--route auto 会自动匹配当前正在运行的视觉推流路线。\n\n"
        "例：\n  teleopctl ctrl --sim --ground --route auto\n  teleopctl ctrl --decoupled\n  teleopctl ctrl --release-mode"), cmd_ctrl, attachable=True)
    sp.add_argument("--route", default=None, metavar="路线", help=ROUTE_HELP + "；auto = 自动匹配当前推流路线")
    sp.add_argument("--sim", action="store_true", help="演练模式：在本机 MuJoCo 仿真里运行，不连真机")
    sp.add_argument("--ground", action="store_true", help="落地阶段（策略控制）；不加则为吊架阶段（关节位置跟随）")
    sp.add_argument("--decoupled", action="store_true",
                    help="上下身解耦模式（辅助）：下半身由自带 ai 跟踪人的比例速度与方向，上半身 rt/arm_sdk 跟踪双臂")
    sp.add_argument("--track-waist-yaw", action="store_true", help="仅 --decoupled：同时跟踪腰部偏航 waist_yaw")
    sp.add_argument("--heading-mode", default=None, choices=("auto", "imu_closed_loop", "yaw_rate"),
                    help="仅 --decoupled：方向跟踪模式（默认 auto = IMU 闭环，缺失时退回角速度）")
    sp.add_argument("--linear-scale", type=float, default=None, metavar="倍率", help="仅 --decoupled：线速度额外倍率（默认 1.0）")
    sp.add_argument("--max-fwd", type=float, default=None, metavar="m/s", help="仅 --decoupled：最大前进速度（默认 0.6 m/s）")
    sp.add_argument("--max-yaw", type=float, default=None, metavar="rad/s", help="仅 --decoupled：最大转向角速度（默认 0.8 rad/s）")
    sp.add_argument("--link", default=None, choices=gl.LINKS, help="连接方式（仅 --decoupled：wired / wifi）")
    add_policy_flags(sp, gl.DEFAULT_POLICY_CHOICE)
    sp.add_argument("--align", default=None, choices=[k for k, _ in gl.ALIGNMENT_MODES],
                    help="开始跟随前的姿态对准：" + "；".join(f"{k} = {lbl}" for k, lbl in gl.ALIGNMENT_MODES)
                    + f"（默认：吊架 strict，落地 {gl.GROUND_ALIGNMENT_DEFAULT}）")
    sp.add_argument("--duration-s", type=float, default=0.0, metavar="秒",
                    help="到时间自动安全停机（从上力开始算；0 = 不限时）")
    sp.add_argument("--release-mode", action="store_true", help="吊架阶段：同时释放机器人自带运动服务 ai")
    sp.add_argument("--encoder-mode", default=None, choices=[k for k, _ in gl.ENCODER_MODES],
                    help="参考类型：" + "；".join(f"{k} = {lbl}" for k, lbl in gl.ENCODER_MODES) + "（写了 --route 会自动匹配）")
    sp.add_argument("--steady", action="store_true",
                    help="稳定预设：参考延迟 0.5 s + 死区 + 平滑 + 短暂丢失插值 + 慢恢复（仅落地 / 演练、g1 参考；仅仿真验证）")

    sp = starter("home", (
        "宇树 G1 自动归位（模仿 Roban 就绪站姿，替代手动手掰）：\n"
        "  --mode stance（默认）：挂在吊架上，自动释放自带 ai 并避碰归位 29 关节至标准站姿并保持（HOLD_STANCE），\n"
        "                         缓慢放低让双脚平稳着地后输入 q 柔和卸力即可直接落地控制。\n"
        "  --mode ai：检查/恢复自带运动服务 ai 并引导起立至平衡站立（FSM 500），供解耦模式使用。\n\n"
        "例：\n  teleopctl home\n  teleopctl home --mode ai\n  teleopctl home --link wifi --print"),
        cmd_home, attachable=True)
    sp.add_argument("--mode", default="stance", choices=("stance", "ai"),
                    help="stance = 吊架 29 关节自动归位并保持站姿（默认）；ai = 恢复自带 ai 并起立")
    sp.add_argument("--link", default="wired", choices=gl.LINKS, help="连接方式：wired（默认）/ wifi")
    sp.add_argument("--sim", action="store_true", help="演练模式：连本地 DDS 仿真（domain 1 / lo）")
    sp.add_argument("--no-release-mode", action="store_true", help="stance 模式：若 ai 仍在运行则拒绝而不是自动释放")
    sp.add_argument("--no-stand-up", action="store_true", help="ai 模式：只检查/恢复 ai，不自动发送起立")
    sp.add_argument("--stand-action", default="auto", choices=("auto", "squat", "start"),
                    help="ai 模式起立动作：auto（默认）/ squat / start")
    sp.add_argument("--duration-s", type=float, default=0.0, metavar="秒", help="可选自动柔和退出时长（0 = 手动 q 退出）")
    sp.add_argument("--yes", action="store_true", help="跳过终端确认（非交互终端或仿真演练使用）")

    sp = starter("limp", "G1 传统卸力：所有关节立即完全无力（同时释放自带运动服务 ai）。仅吊架使用；推荐改用 teleopctl home 自动归位。",
                 cmd_limp, attachable=True)
    sp.add_argument("--yes", action="store_true", help="跳过终端确认（非交互终端时必须加）")
    sp = starter("preview", "只打开相机采集和画面预览，不连机器人。", cmd_preview)
    sp.add_argument("--record-raw", action="store_true", help="只录 60 秒四个视角的原始视频")
    sp = starter("calib", ("相机标定采集，按顺序做三步（三步用同一个会话名）：\n"
                           "  intrinsics 内参 → extrinsics 外参 → floor 地面"), cmd_calib)
    sp.add_argument("--phase", required=True, choices=[k for k, _ in gl.CALIB_PHASES],
                    help="；".join(f"{k} = {lbl}" for k, lbl in gl.CALIB_PHASES))
    sp.add_argument("--session", default="", metavar="会话名", help="默认 calib_年月日；三个阶段用同一个")
    sp.add_argument("--exposure-us", type=float, default=None, metavar="微秒",
                    help="初始曝光时间（窗口里按 1/2/3/4 可切到 5/7/12/20 毫秒）")
    sp.add_argument("--still-s", type=float, default=None, metavar="秒", help="标定板停稳多久后自动保存（覆盖配置默认值）")
    sp.add_argument("--reuse-intrinsics", default="", metavar="会话名",
                    help="复用某个已有会话的内参（镜头没动过时可以免去重采内参）")
    sp.add_argument("--window", action="store_true", help="弹出采集窗口（现在默认就会弹出，保留只为兼容）")
    sp.add_argument("--no-window", action="store_true", help="不弹窗口（只在网页监控里看实时画面）")
    sp = starter("calib-solve", "三步都采集完后，计算标定结果。需要填写实测的格子边长和板厚。", cmd_calib_solve)
    sp.add_argument("--session", required=True, metavar="会话名", help="采集时用的会话名")
    sp.add_argument("--square-mm", required=True, metavar="毫米", help="实测格子边长")
    sp.add_argument("--thickness-mm", required=True, metavar="毫米", help="实测板厚")
    sp = starter("v2p", "离线闭环仿真：把一段视觉录像送进仿真里的机器人（仅仿真）。", cmd_v2p)
    sp.add_argument("--run", required=True, metavar="录像名", help="视觉运行名（目录里要有 log.npz）")
    add_policy_flags(sp, "yahmp")
    sp.add_argument("--no-video", action="store_true", help="不渲染视频")
    sp = starter("bench", "离线步态基准测试（仅仿真）。", cmd_bench)
    sp.add_argument("--preset", default="seq2", choices=[k for k, _, _ in gl.BENCH_PRESETS], help="测试片段组（默认 seq2）")
    sp.add_argument("--mode", default="both", choices=gl.BENCH_MODES, help="测试方式（默认 both）")
    add_policy_flags(sp, "yahmp")
    sp = starter("compare", "在电脑上用 MuJoCo 仿真对比 G1 四条路线（default / r1 / r2 / r3），不连真机。", cmd_compare)
    sp.add_argument("--routes", nargs="+", default=None, metavar="路线", help="要对比的路线（默认全部：default r1 r2 r3）")
    sp.add_argument("--episodes", nargs="+", default=None, metavar="片段", help="测试片段（默认 seq2_up seq2_sp）")
    sp = cmd("web", "打开只读监控网页：状态、日志、实时画面和视频。网页不能控制机器人。", cmd_web)
    sp.add_argument("--host", default="127.0.0.1", metavar="地址", help="监听地址（默认 127.0.0.1，只允许本机访问）")
    sp.add_argument("--port", type=int, default=8765, metavar="端口", help="端口（默认 8765）")
    cmd("completion", "输出 bash Tab 补全脚本。开启方法：eval \"$(teleopctl completion)\"", cmd_completion)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.command is None:
        if _interactive():
            return int(cmd_menu(args) or 0)
        ap.print_help()
        return 0
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
