"""Shared terminal style for teleopctl and its wizards (scripts/teleopctl.py, scripts/g1_session.py).

Why:    the menu, status page and the G1 / Roban wizards should look and read the same (Chinese, plain words,
        one set of symbols ✓ ✗ ! ?), without each file carrying its own colour and width code.
Input:  plain strings.
Output: strings with ANSI colour codes only while stdout is a terminal and NO_COLOR is unset (tests, pipes and logs
        get plain text).
Widths: terminal columns: CJK = 2; ambiguous-width symbols (· ● ○ → ─ ✓) = 1, as in VS Code and GNOME Terminal.
Failure: none (pure formatting; a line wider than a frame is cut with …).
Verified: tests/test_g1ctl.py, tests/test_g1_session.py.
"""
from __future__ import annotations

import os
import re
import sys
import unicodedata

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
BOX_W = 72                                     # inner width of frames and rules (terminal columns)

VISION_STATUS_CN = {
    "tracking": "正在跟踪",
    "recovering": "恢复跟踪中",
    "hold": "保持中（暂时没看清人）",
    "calibrating": "校准中",
    "no_valid_reference": "还没识别到有效动作",
    "returning_to_stance": "回到站姿",
    "stance": "站姿",
    "initializing": "启动中",
    "stopped": "未运行",
}

# Roban 2.2 modes (configs/real_robot_roban.json "modes"): operator-facing name and one-line description.
ROBAN_MODE_TEXT = {
    "stand_test": ("站立演练", "只发固定站立动作、四肢不动，用来检查全身控制器的切换和退回；不用相机"),
    "arm": ("仅上肢跟随", "保持 AMP 站立平衡，只跟随双臂（8 个关节）"),
    "heft": ("全身跟随", "全身 21 个关节实时跟随；0.5 秒收不到动作会自动退回 AMP；必须有吊架保护"),
    "decoupled": ("上下身解耦", "下半身由 AMP 跟踪人的比例速度与方向，上半身跟踪双臂（8 个关节）；手柄随时接管，须吊架保护"),
}


def roban_mode_name(mode: str | None) -> str | None:
    return (ROBAN_MODE_TEXT.get(str(mode or "").replace("-", "_")) or (None,))[0]


def use_color() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def style(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if use_color() else text


def bold(t: str) -> str: return style(t, "1")
def dim(t: str) -> str: return style(t, "2")
def green(t: str) -> str: return style(t, "32")
def yellow(t: str) -> str: return style(t, "33")
def red(t: str) -> str: return style(t, "1;31")
def cyan(t: str) -> str: return style(t, "36")
def title(t: str) -> str: return style(t, "1;36")
def key(t: str) -> str: return style(t, "1;33")


def disp_width(text: str) -> int:
    """Terminal columns of plain text (wide / full-width characters count 2)."""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def width(text: str) -> int:
    """Terminal columns of `text`, ignoring colour codes."""
    return disp_width(ANSI_RE.sub("", text))


def pad(text: str, cols: int) -> str:
    return text + " " * max(0, cols - width(text))


def fit(text: str, cols: int) -> str:
    """Cut `text` to `cols` columns (ending in …), keeping colour codes intact."""
    if width(text) <= cols:
        return text
    out, used, i = [], 0, 0
    while i < len(text):
        m = ANSI_RE.match(text, i)
        if m:
            out.append(m.group())
            i = m.end()
            continue
        cw = disp_width(text[i])
        if used + cw > cols - 1:
            break
        out.append(text[i])
        used += cw
        i += 1
    return "".join(out) + "…" + ("\033[0m" if use_color() else "")


def spread(left: str, right: str, cols: int) -> str:
    return left + " " * max(1, cols - width(left) - width(right)) + right


def box(rows: list[str | None], cols: int = BOX_W) -> list[str]:
    """Rounded frame; a None row draws a divider."""
    inner = cols - 2
    out = [dim("╭" + "─" * cols + "╮")]
    for r in rows:
        if r is None:
            out.append(dim("├" + "─" * cols + "┤"))
        else:
            out.append(dim("│") + " " + pad(fit(r, inner), inner) + " " + dim("│"))
    out.append(dim("╰" + "─" * cols + "╯"))
    return out


def rule(cols: int = BOX_W - 2) -> str:
    return dim("  " + "─" * cols)


def section(name: str) -> str:
    """Blank line + '  名称 ─────' heading for a group of checks."""
    return "\n  " + title(name) + " " + dim("─" * max(4, BOX_W - 3 - width(name)))


def step_banner(n: int, total: int, name: str, lines: tuple[str, ...] | list[str] = ()) -> list[str]:
    """Heavy-ruled header for one numbered wizard step; the step's raw program output follows it."""
    bar = cyan("  " + "━" * (BOX_W - 2))
    out = ["", bar, f"  {dim(f'第 {n} 步 / 共 {total} 步')}  {title(name)}"]
    out += [f"  {ln}" for ln in lines]
    out.append(bar)
    return out


def ok(msg: str) -> str: return f"  {green('✓')} {msg}"
def bad(msg: str) -> str: return f"  {red('✗')} {msg}"
def warn(msg: str) -> str: return f"  {yellow('!')} {msg}"
def unsure(msg: str) -> str: return f"  {yellow('?')} {msg}"
def note(msg: str) -> str: return f"    {dim(msg)}"
def cmd(text: str) -> str: return f"      {cyan(text)}"


def ask(question: str, hint: str = "") -> str:
    """Prompt text: '  › 问题（提示） › '."""
    return f"  {cyan('›')} {question}" + (dim(f"（{hint}）") if hint else "") + " › "


def vision_text(status: str, frac: float | None) -> str:
    txt = VISION_STATUS_CN.get(status, status)
    return txt + (f"（近期跟踪 {frac * 100:.0f}%）" if frac is not None else "")


def route_badge(r: dict) -> str:
    return yellow("○ " + r["badge"]) if r["sim_only"] else green("● " + r["badge"])
