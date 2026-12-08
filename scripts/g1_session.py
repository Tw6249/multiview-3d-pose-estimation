"""teleopctl g1 / roban: guided real-robot sessions in one terminal (system python3; no numpy).

Why:    the session used to need two terminals and two entry points (stream + single_terminal.py). The
        controller started by single_terminal was invisible to teleopctl, so `teleopctl d`, `teleopctl status` and the
        free-cams / stream_stop guards did not apply to it, and the ground command was assembled in two places.
        Here every step runs as a teleopctl task (tmux window "probe" / "ctrl", scripts/g1_launcher.py); this wizard
        only starts them in order, shows the controller output and types the operator's keys into it.
Flow:   pre-checks (tmux, no controller running, automatic time sync off, cameras free, GPU runtime, other GPU jobs)
        -> vision stream (started if not running) -> probe (read-only, retried once) -> dry_run (policy loaded, no
        LowCmd) -> limp on the gantry if the built-in 'ai' service is still active (or on request) -> operator lowers
        the robot -> wait for vision tracking -> ground -> summary -> optionally stop the vision stream.
Input:  operator lines: yes / e / x / q / d during controller steps (yes only while the controller asks for it);
        prompt answers between steps. Ctrl+C during a controller step = Ctrl+C to the controller (it latches DAMPING;
        this wizard keeps showing its output until it exits); Ctrl+C between steps ends the wizard.
Output: console text in plain Chinese (scripts/console_style.py: TTY-only colours, numbered step banners); the raw
        controller output is shown unchanged between them, with a Chinese line for each new controller phase and for
        the power-up prompt. The tasks write their own logs (outputs/launcher/<task>.log) and stats / JSONL logs
        (outputs/g1_robot/real_<stage>_<policy>_stats_<time>.json, ..._log_<time>.jsonl).
Failure: a failed pre-check, a failed dry_run pre-power check or an operator 'q' at a prompt stops the wizard before
        anything is powered; nothing is ever powered without the operator typing yes in the controller step.
        If this terminal is lost, the tasks keep running in tmux: `teleopctl d` / `teleopctl attach` reach the controller.
Verified: tests/test_g1_session.py (fake launcher; no tmux, robot or cameras).
"""
from __future__ import annotations

import codecs
import math
import re
import select
import signal
import sys
import time
from pathlib import Path

from scripts import console_style as cs
from scripts import g1_launcher as gl

CTRL_KEYS = {
    "yes": "确认上力", "e": "开始跟随", "x": "停止跟随", "r": "重新归位",
    "s": "查看状态", "q": "安全停机", "d": "立即阻尼", "damp": "阻尼",
}
# keys each step accepts: following (e / x) only exists in ground / decoupled; dry_run never asks for yes
STEP_KEYS = {
    "dry_run": ("q", "d"),
    "limp": ("yes", "q", "d"),
    "home": ("yes", "r", "q", "d"),
    "home_ai": ("yes", "q", "d"),
    "ground": ("yes", "e", "x", "q", "d"),
    "decoupled": ("e", "x", "s", "q", "d", "damp"),
}
STEP_WRONG_KEY = {
    "dry_run": "空跑检查不上力、也不跟随：等它自己结束（约 5 秒），或输入 q / d 提前结束。",
    "limp": "卸力阶段是零力矩、不接视觉，不能跟随；扶正手脚后输入 q 结束，落地后才能 e。",
    "home": "自动归位阶段只负责把 29 关节归位到标准站姿：出现 HOLD_STANCE 后缓慢放低双脚着地，再输入 q 结束（r 可重新归位）。",
    "home_ai": "ai 恢复阶段只负责恢复自带站立服务与起立：按提示输入 yes 确认，或 q 结束。",
}
STREAM_READY_TIMEOUT_S = 120.0          # PTP lock may take up to 60 s (configs/camera_rig.json ptp.lock_timeout_s)
G1_STEPS = 4
WIZARD = "【向导】"                      # marks wizard lines inside the raw controller / relay output
_PHASE_RE = re.compile(r"\[(?:run_robot|g1_home|g1_decoupled)\] phase ([A-Z_]+)")
DAMPING_REASON_CN = {
    "safe_stop": "正常安全停机", "safe_stop_from_ramp": "上力途中安全停机", "safe_stop_stance": "站姿中安全停机",
    "operator": "操作员要求阻尼", "operator_key": "操作员要求阻尼", "operator_damping": "操作员按了 d（立即阻尼）",
    "operator_double_quit": "操作员连按两次 q", "lowstate_stale": "机器人状态数据中断",
    "lowstate_clock_invalid": "机器人状态时间戳异常", "policy_target_stale": "策略输出超时",
    "policy_nonfinite": "策略输出异常（非有限值）", "policy_thread_exception": "策略线程出错",
}
_LINK_CN = (("shoulder", "肩"), ("elbow", "肘"), ("wrist", "手腕"), ("hand", "手"), ("hip", "髋/大腿"),
            ("knee", "膝"), ("ankle", "脚踝"), ("torso", "躯干"), ("pelvis", "骨盆"), ("waist", "腰"))


def _link_cn(link: str) -> str:
    side = "左" if link.startswith("left") else ("右" if link.startswith("right") else "")
    part = next((cn for key, cn in _LINK_CN if key in link), None)
    return f"{side}{part}" if part else link


_JOINT_FIX = (("shoulder_yaw", "把{s}上臂绕自身转回来（肘弯朝前）"), ("shoulder_roll", "把{s}臂从身体侧面放回体侧"),
              ("shoulder_pitch", "把{s}臂放回自然下垂"), ("elbow", "把{s}肘伸回接近伸直"), ("hip", "把{s}腿扶回竖直"),
              ("knee", "把{s}膝扶回接近伸直"), ("ankle", "把{s}脚踝扶正"), ("waist", "把腰扶正"), ("wrist", "把{s}手腕扶正"))


def _deg(rad) -> str:
    try:
        return f"{math.degrees(float(rad)):.0f}°"
    except (TypeError, ValueError):
        return f"{rad} rad"


def pose_hint(detail: dict | None, fault: str | None = None) -> list[str]:
    """Readable lines for a refused start pose (diagnose_startup_readiness detail and fault): the joints that are too
    far from the stance and how to move them back; body contacts only when they are the reason (self-collision
    fault or a contact that would appear / deepen on the way): contacts within the tolerance never refuse a start."""
    if not detail:
        return []
    out = []
    for j in detail.get("joints_exceeding_deviation_gate") or []:
        name = str(j.get("joint"))
        side = "左" if name.startswith("left") else ("右" if name.startswith("right") else "")
        fix = next((f for k, f in _JOINT_FIX if k in name), "把这个关节扶回接近站姿").format(s=side)
        out.append(f"    {_link_cn(name)}偏离站姿约 {_deg(j.get('deviation_rad'))}"
                   f"（自动复位最多允许 {_deg(j.get('limit_rad'))}）：{fix}  " + cs.dim(name))
    col = detail.get("ramp_collision") or {}
    if fault == "startup_self_collision_risk":
        for c in col.get("initial_contacts") or []:
            a, b = c.get("pair", ["?", "?"])
            out.append(f"    现在已贴在一起：{_link_cn(a)} ↔ {_link_cn(b)}")
    for v in col.get("violations") or []:
        a, b = v.get("pair", ["?", "?"])
        out.append(f"    移到站姿的路上会碰到：{_link_cn(a)} ↔ {_link_cn(b)}")
    if fault == "startup_self_collision_risk" or col.get("violations"):
        out.append("    处理：不上力时把两条手臂往外扶开，手离开躯干、大腿和髋部，肘部伸直。")
    return out


class StdIO:
    """Terminal I/O; tests replace it with a scripted object of the same methods."""

    def out(self, text: str = "") -> None:
        print(text, flush=True)

    def write(self, text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    def ask(self, prompt: str) -> str | None:
        try:
            return input(prompt).strip()
        except EOFError:
            return None

    def poll_line(self, timeout_s: float) -> str | None:
        """A line typed within timeout_s, else None (never blocks longer)."""
        r, _, _ = select.select([sys.stdin], [], [], max(0.0, timeout_s))
        if not r:
            return None
        line = sys.stdin.readline()
        return line.strip() if line else None

    def sleep(self, s: float) -> None:
        time.sleep(s)


PREVIEW_MENU = (("1", 0.25), ("2", 0.5), ("3", 1.0))
WIFI_KEY_SETUP = ("ssh-keygen -t ed25519", "ssh-copy-id {host}")


def _out_lines(io, lines) -> None:
    for ln in lines:
        io.out(ln)


def _keys_line(keys: dict, allowed) -> str:
    return "可输入：" + " · ".join(f"{cs.key(k)} {keys[k]}" for k in allowed)


class _PhaseNotes:
    """Chinese notes for the raw run_robot output: the yes prompt once, and (powered steps only) each new controller
    phase. zero_gain / dry_run also pass RAMP / STANCE with zero or unsent gains, where PHASE_CN ("缓慢上力中")
    would be wrong, so their phases are not echoed."""

    def __init__(self, yes_note: str, *, phases: bool) -> None:
        self.pending = ""
        self.yes_note = yes_note
        self.yes_noted = False
        self.phases = phases

    def feed(self, txt: str) -> list[str]:
        self.pending += txt
        cut = self.pending.rfind("\n") + 1
        if cut == 0:
            return []
        done, self.pending = self.pending[:cut], self.pending[cut:]
        notes = []
        if not self.yes_noted and "type 'yes'" in done:
            self.yes_noted = True
            notes.append(self.yes_note)
        if self.phases:
            notes += [f"阶段 → {gl.PHASE_CN.get(p, p)}" for p in _PHASE_RE.findall(done)]
        return notes


class Session:
    def __init__(self, policy: str | None = gl.DEFAULT_POLICY_CHOICE, io: StdIO | None = None,
                 link: str | None = "wired", route: str | None = "default") -> None:
        """route / policy / link None = ask the operator at the start of run()."""
        if route is not None:
            route = gl.resolve_teleop_route(route, allow_decoupled=True)["id"]
        if policy is not None and policy not in gl.POLICY_CHOICES:
            raise ValueError(f"未知策略：{policy}")
        if link is not None and link not in gl.LINKS:
            raise ValueError(f"未知连接方式：{link}")
        self.route, self.policy, self.link = route, policy, link
        self.io = io or StdIO()
        self._in_ctrl_step = False
        self._sigint = False

    # ---- small helpers --------------------------------------------------------------------------------------------
    def _ask(self, prompt: str) -> str:
        a = self.io.ask(prompt)
        if a is None:
            raise KeyboardInterrupt
        return a.strip().lower()

    def _confirm(self, prompt: str, word: str = "yes") -> bool:
        """True when the operator types `word`; 'q' or anything else = no."""
        return self._ask(cs.ask(prompt, f"输入 {word} 继续，q 退出")) == word

    def _vision(self) -> tuple[str, float | None]:
        if not gl.running("stream"):
            return "stopped", None
        vs = gl.parse_stream_tracking_status(gl.current_run_text("stream", 200_000))
        return (vs[0], vs[1]) if vs else ("initializing", None)

    def _on_sigint(self, _signum, _frame) -> None:
        if self._in_ctrl_step:
            self._sigint = True
        else:
            raise KeyboardInterrupt

    @property
    def wifi(self) -> bool:
        return self.link == "wifi"

    def _p(self, **params) -> dict:
        return {**params, "link": self.link}

    @property
    def route_spec(self) -> dict:
        return gl.resolve_teleop_route(self.route or "default", allow_decoupled=True)

    def choose(self) -> None:
        """Ask for the route, SONIC preview, and link when they were not given on the command line."""
        io = self.io
        if self.route is None:
            io.out(cs.section("选择 G1 控制路线"))
            for rid in gl.G1_ALL_ROUTE_ORDER:
                r = gl.G1_ALL_ROUTES[rid]
                io.out(f"    {cs.key(r['num'])}  {cs.pad(r['short'], 20)}{cs.route_badge(r)}")
                io.out(cs.note(f"   {r['metrics']} ｜ {r['caution']}"))
            a = self._ask(cs.ask("输入 0–4", "回车 = 0 默认主线，4 = 上下身解耦")) or "0"
            self.route = gl.resolve_teleop_route(a, allow_decoupled=True)["id"]
        rt = self.route_spec
        if rt["id"] == "decoupled":
            return

        if not rt["supports_preview_choice"]:
            if self.policy is None:
                self.policy = rt["policy"]
            elif self.policy != rt["policy"]:
                raise ValueError(f"{rt['short']} 固定使用策略 {rt['policy']}，不能和 {self.policy} 混用。")
        elif self.policy is None:
            io.out(cs.section("SONIC 预瞄时长"))
            io.out(cs.note("预瞄越长，机器人跟随动作的延迟越大（大约多出预瞄的时长）。"))
            for k, v in PREVIEW_MENU:
                io.out(f"    {cs.key(k)}  {v:g} 秒" + (cs.dim("（默认）") if k == "1" else ""))
            a = self._ask(cs.ask("请选择", "回车 = 1")) or "1"
            prev = dict(PREVIEW_MENU).get(a)
            if prev is None:
                try:
                    prev = float(a)
                except ValueError:
                    prev = -1.0
            if prev not in gl.SONIC_PREVIEW_TO_POLICY:
                raise ValueError(f"不支持的预瞄：{a}（可选 0.25 / 0.5 / 1.0）")
            self.policy = gl.SONIC_PREVIEW_TO_POLICY[prev]

        if not rt["supports_wifi"]:
            if self.link == "wifi":
                raise ValueError(f"{rt['short']} 只能在本机运行（共享内存），不支持 WiFi 模式。")
            if self.link is None:
                self.link = "wired"
                io.out(cs.note("这条路线只能在本机运行，已自动选择有线模式。"))
        elif self.link is None:
            io.out(cs.section("连接方式"))
            io.out(f"    {cs.key('1')}  有线：控制器跑在本机" + cs.dim("（默认）"))
            io.out(f"    {cs.key('2')}  WiFi：控制器跑在机器人板载电脑")
            a = self._ask(cs.ask("请选择", "回车 = 1")) or "1"
            self.link = {"1": "wired", "2": "wifi", "wired": "wired", "wifi": "wifi"}.get(a)
            if self.link is None:
                raise ValueError(f"未知连接方式：{a}")

        io.out(cs.section("本次实验"))
        io.out(f"    {cs.pad('路线', 10)}{rt['short']}")
        io.out(f"    {cs.pad('控制策略', 10)}{gl.POLICY_LABELS.get(self.policy, self.policy)}")
        io.out(f"    {cs.pad('连接方式', 10)}"
               + ("WiFi（控制器跑在机器人板载电脑，动作参考走无线）" if self.wifi else "有线（控制器跑在本机）"))
        if rt["sim_only"]:
            io.out(cs.warn(f"注意：{rt['short']}目前仅通过 MuJoCo 仿真验证，尚未在真机测试；请保持吊架保护，先小幅试探。"))

    # ---- steps ----------------------------------------------------------------------------------------------------
    def preflight(self) -> bool:
        io = self.io
        io.out(cs.section("上力前检查"))
        if gl.tmux_bin() is None:
            io.out(cs.bad(gl.TMUX_INSTALL_HINT))
            return False
        if gl.running("ctrl"):
            io.out(cs.bad("已有控制器在运行。先回到它的窗口结束（teleopctl attach），或用 teleopctl d 停下。"))
            return False
        ntp = gl.ntp_active()
        if ntp:
            io.out(cs.bad("自动校时开着：它会反复调整系统时钟，相机的拍照时间会对不准（2026-11-17 视觉因此停止）。先执行："))
            io.out(cs.cmd("sudo timedatectl set-ntp false"))
            return False
        io.out(cs.ok("自动校时已关闭") if ntp is False else cs.unsure("读不到自动校时状态（timedatectl），请自己确认已关闭"))
        if not gl.running("stream"):
            holders = gl.camera_holders()
            if holders:
                io.out(cs.bad("相机被别的程序占用：" + "、".join(f"PID {h['pid']}" for h in holders)))
                io.out(cs.note("先执行 teleopctl free-cams（终端里直接启动的程序加 --others）"))
                return False
        io.out(cs.ok("相机可用"))
        if self.wifi:
            w = gl.wifi_cfg()
            ok, msg = gl.ssh_check(w)
            if not ok:
                io.out(cs.bad(f"无法免密登录机器人板载电脑 {w['ssh_host']}：{msg}"))
                io.out(cs.note("第一次用 WiFi 模式前，在本机执行一次（第二条会要求输入板载电脑的密码）："))
                for c in WIFI_KEY_SETUP:
                    io.out(cs.cmd(c.format(host=w["ssh_host"])))
                return False
            io.out(cs.ok(f"可以免密登录 {w['ssh_host']}"))
            ok, msg = gl.sync_onboard_code(w)
            if not ok:
                io.out(cs.bad(f"同步代码到板载电脑失败：{msg}"))
                return False
            io.out(cs.ok(f"已把本机代码同步到板载电脑（{w['ssh_host']}:{w['remote_dir']}）"))
        elif gl.POLICY_BACKENDS.get(self.policy) in ("cuda", "tensorrt") and not gl.ROBOT_GPU_PY.exists():
            io.out(cs.bad(f"这个策略（{self.policy}）需要 GPU 机器人环境，但没找到：{gl.ROBOT_GPU_PY}"))
            return False
        others = gl.gpu_other_users()
        if others:
            io.out(cs.warn("GPU 上还有别的任务：" + "、".join(f"PID {o['pid']} {Path(o['name']).name} {o['mib']:.0f} MiB"
                                                      for o in others)))
            io.out(cs.note("策略推理要和它们抢 GPU，会变慢（2026-11-17 训练任务曾让最坏一次推理拖到 21 ms）。"))
            if not self._confirm("仍要继续吗"):
                return False
        elif others is None:
            io.out(cs.unsure("读不到 GPU 占用（nvidia-smi）"))
        else:
            io.out(cs.ok("GPU 上没有别的大任务"))
        return True

    def ensure_stream(self) -> bool:
        io = self.io
        rt = self.route_spec
        want_bus = gl.wifi_publish_bus() if self.wifi else "g1_teleop_reference"
        have_bus = gl._stream_bus() if gl.running("stream") else None
        sp_info = gl.current_stream_info() if gl.running("stream") else {}
        have_route = gl.infer_route_from_stream_info(sp_info) if sp_info else None
        bus_mismatch = have_bus is not None and have_bus != want_bus
        route_mismatch = (
            gl.running("stream")
            and (
                (have_route is not None and have_route != rt["id"])
                or (have_route is None and rt["id"] != "default")
            )
        )
        io.out(cs.section("视觉推流"))
        if bus_mismatch or route_mismatch:
            reasons = []
            if bus_mismatch:
                reasons.append(f"数据通道是 {have_bus}（这次需要 {want_bus}）")
            if route_mismatch:
                reasons.append(f"路线是 {_route_short(have_route or 'default')}（这次需要 {rt['short']}）")
            io.out(cs.warn("视觉推流配置不匹配：" + "；".join(reasons) + "。"))
            if not self._confirm("重启视觉推流吗"):
                return False
            gl.dispatch_action("stream_stop", {})
            t0 = time.monotonic()
            while gl.running("stream") and time.monotonic() - t0 < 60.0:
                io.sleep(0.5)
            if gl.running("stream"):
                io.out(cs.bad("视觉推流 60 秒内没有退出，查看：teleopctl log stream"))
                return False
        if not gl.running("stream"):
            io.out(f"    正在启动（{rt['short']}）…")
            ok, info = gl.dispatch_action("stream_start", self._p(route=rt["id"]))
            if not ok:
                io.out(cs.bad(info.get("error", "视觉推流启动失败")))
                return False
        t0 = time.monotonic()
        while self._vision()[0] in ("initializing",):
            if not gl.running("stream"):
                break
            if time.monotonic() - t0 > STREAM_READY_TIMEOUT_S:
                io.out(cs.bad(f"视觉 {STREAM_READY_TIMEOUT_S:.0f} 秒内没有出帧，查看：teleopctl log stream"))
                return False
            io.sleep(1.0)
        if not gl.running("stream"):
            io.out(cs.bad("视觉推流已退出，查看：teleopctl log stream"))
            return False
        io.out(cs.ok(f"视觉推流在运行（{cs.vision_text(self._vision()[0], None)}）"))
        return True

    def probe(self) -> dict | None:
        io = self.io
        for attempt in (1, 2):
            t0 = time.time()
            ok, info = gl.dispatch_action("probe", self._p())
            if not ok:
                io.out(cs.bad(info.get("error", "只读探测启动失败")))
                return None
            while gl.running("probe"):
                io.sleep(0.3)
            for err in gl.fetch_remote_files(info.get("fetch") or []) if info.get("fetch") else []:
                io.out(cs.warn(f"取回探测结果失败：{err}"))
            r = gl.parse_probe_json(min_mtime=t0 - 1.0)
            if r and r.get("lowstate_hz", 0) > 0:
                io.out(cs.ok(f"收到机器人状态：{r['lowstate_hz']:.0f} Hz，身体倾斜 {r.get('tilt_deg')}°，"
                             f"自带运动服务 ai {'还在运行' if r.get('ai_active') else '已释放'}"
                             + ("" if r.get("ready") else f"；上力检查暂未通过（{r.get('fault')}）")))
                return r
            if attempt == 1:
                io.out(cs.warn("没收到机器人状态（刚开机时常见），3 秒后重试一次"))
                io.sleep(3.0)
        io.out(cs.warn("仍未收到机器人状态；下一步空跑检查会自己等待并再检查一次"))
        return r

    def ctrl_step(self, params: dict, *, n: int, name: str, lines: tuple[str, ...] = (), action: str = "ctrl_start",
                  step: str = "ground") -> tuple[dict | None, str]:
        """Start one controller task, stream its output, forward the operator's keys allowed in `step`
        (STEP_KEYS) until it exits. Returns (stats JSON or None, this step's controller output)."""
        allowed = STEP_KEYS[step]
        io = self.io
        log_p = gl.RUN / "ctrl.log"
        off = log_p.stat().st_size if log_p.exists() else 0
        ok, info = gl.dispatch_action(action, self._p(**params))
        if not ok:
            io.out(cs.bad(f"{name}没能启动：{info.get('error', '启动失败')}"))
            return None, ""
        labels = (
            {**CTRL_KEYS, "yes": "确认卸力"} if step == "limp"
            else ({**CTRL_KEYS, "yes": "确认开始自动归位"} if step == "home"
                  else ({**CTRL_KEYS, "yes": "确认恢复 ai / 起立"} if step == "home_ai"
                        else ({**CTRL_KEYS, "d": "立即停走放手"} if step == "decoupled" else CTRL_KEYS)))
        )
        _out_lines(io, cs.step_banner(n, G1_STEPS, name, [
            *lines,
            _keys_line(labels, allowed) + " · " + cs.key("Ctrl+C") + (" 安全停止" if step == "decoupled" else " 立即阻尼"),
            cs.dim("下面是控制器的原始输出；向导的提示以「【向导】」开头。"),
        ]))
        self._in_ctrl_step, self._sigint = True, False
        seen = ""
        stream_warned = False
        yes_note = (
            "控制器在等你确认卸力：确认吊绳拉紧后输入 yes 回车（q 放弃）" if step == "limp"
            else ("控制器在等你确认自动归位：确认双脚悬空、吊绳拉紧后输入 yes 回车（q 放弃）" if step == "home"
                  else ("控制器在等你确认恢复自带服务 ai / 起立：确认安全后输入 yes 回车（q 放弃）" if step == "home_ai"
                        else "控制器在等你确认上力：确认安全后输入 yes 回车（q / d 放弃）"))
        )
        notes = _PhaseNotes(yes_note, phases=step in ("ground", "home", "decoupled"))
        dec = codecs.getincrementaldecoder("utf-8")("replace")     # a read may end inside a multi-byte character
        try:
            while True:
                raw = _read_from(log_p, off)
                if raw:
                    off += len(raw)
                    txt = gl.ANSI.sub("", dec.decode(raw)).replace("\r\n", "\n").replace("\r", "\n")
                    seen += txt
                    io.write(txt)
                    for msg in notes.feed(txt):
                        io.out(cs.cyan(WIZARD + msg))
                if self._sigint:
                    self._sigint = False
                    gl.interrupt("ctrl")
                    io.out("\n" + cs.yellow(WIZARD + "已向控制器发送 Ctrl+C（立即阻尼），等它退出…"))
                if not gl.running("ctrl"):
                    io.sleep(0.3)
                    txt = gl.ANSI.sub("", dec.decode(_read_from(log_p, off), final=True))
                    if txt:
                        seen += txt
                        io.write(txt)
                    break
                if not stream_warned and params.get("stage") == "ground" and not gl.running("stream"):
                    stream_warned = True
                    io.out("\n" + cs.yellow(WIZARD + "! 视觉推流已退出：机器人会保持站立、不再跟随。查看：teleopctl log stream"))
                line = io.poll_line(0.2)
                if line is None:
                    continue
                key = line.strip().lower()
                if not key:
                    continue
                if key not in CTRL_KEYS:
                    io.out(WIZARD + f"没有「{key}」这个按键；这一步可以输入：{' / '.join(allowed)}")
                    continue
                if key not in allowed:
                    io.out(WIZARD + f"这一步不接受 {key}：{STEP_WRONG_KEY.get(step, '')}")
                    continue
                if key == "yes" and not gl.ctrl_waiting_yes():
                    io.out(WIZARD + "控制器还没有提示输入 yes，没有发送。")
                    continue
                if not gl.send("ctrl", key):
                    io.out(WIZARD + "控制器已不在运行。")
        finally:
            self._in_ctrl_step = False
        if info.get("fetch"):
            io.out(WIZARD + "从板载电脑取回这一步的统计和日志…")
            for err in gl.fetch_remote_files(info["fetch"]):
                io.out(cs.yellow(WIZARD + f"! 取回失败：{err}"))
        return gl.parse_ctrl_stats_json(), seen

    def wait_tracking(self) -> bool:
        io = self.io
        io.out(cs.section("等待视觉跟踪"))
        io.out(cs.note("请做动作的人全身进入画面，静止站 10–15 秒（输入 skip 不等，q 退出）"))
        last = None
        while True:
            st, frac = self._vision()
            if st == "tracking":
                io.out(cs.ok("视觉已在跟踪"))
                return True
            if st == "stopped":
                io.out(cs.bad("视觉推流已退出，查看：teleopctl log stream"))
                return False
            if st != last:
                io.out(f"    视觉状态：{cs.vision_text(st, frac)}")
                last = st
            line = io.poll_line(1.0)
            if line is not None and line.strip().lower() == "skip":
                io.out(cs.note("不等了：机器人可以站立，但视觉开始跟踪前按 e 会被拒绝。"))
                return True
            if line is not None and line.strip().lower() == "q":
                return False

    # ---- whole session --------------------------------------------------------------------------------------------
    def run(self) -> int:
        io = self.io
        io.out("")
        _out_lines(io, cs.box([
            cs.spread(cs.title("宇树 G1 实验向导"), cs.dim("teleopctl g1"), cs.BOX_W - 2),
            None,
            f"{cs.pad('准备', 6)}选路线 → 上力前检查 → 视觉推流",
            f"{cs.pad('实验', 6)}只读探测 → 空跑检查 → 吊架卸力（需要时）→ 落地跟随",
        ]))
        io.out("  " + cs.red("急停：遥控器 L2+B（首选）· 控制步骤里按 Ctrl+C 或输入 d · 任意终端 teleopctl d"))
        try:
            self.choose()
        except ValueError as exc:
            io.out(cs.bad(str(exc)))
            return 1
        if self.route == "decoupled":
            return G1DecoupledSession(link=self.link, io=self.io).run(show_banner=False)
        if self.wifi:
            io.out(cs.warn("WiFi 模式还没有在真机上上过力。控制器跑在机器人上，本机通过 SSH 操作它："))
            io.out(cs.note("• 本机和机器人的连接中断约 10 秒，SSH 断开，控制器进入阻尼（机器人会软下去，吊绳要接住）；"))
            io.out(cs.note("• WiFi 断开时 teleopctl d 和这里的按键都到不了机器人，只能用遥控器 L2+B（尚未在实机核对）；"))
            io.out(cs.note("• 动作参考走无线，丢包或中断时机器人会停下回到站姿，恢复后自动继续跟随。"))
        if not self.preflight() or not self.ensure_stream():
            return 1
        rt = self.route_spec
        ctrl_common = {"policy": self.policy, "encoder_mode": rt["encoder_mode"], "route": rt["id"]}
        _out_lines(io, cs.step_banner(1, G1_STEPS, "只读探测", ["读取机器人状态，不上力、不发任何动作"]))
        pr = self.probe()
        dry, dry_txt = self.ctrl_step({"stage": "dry_run", **ctrl_common}, step="dry_run", n=2, name="空跑检查",
                                      lines=("加载控制策略并做上力前检查，不发力矩，约 5 秒后自己结束",))
        if dry is None or dry.get("errors"):
            io.out(cs.bad(f"空跑检查没有通过：{(dry or {}).get('errors') or '没有结果（原因见上面的输出）'}"))
            return 1
        io.out(cs.ok("空跑检查完成，没有错误（策略已加载）"))
        pre = dry.get("precheck") or {}
        if pre.get("fault"):
            io.out(cs.warn(f"按现在的姿势，落地上力会被拒绝（{pre['fault']}）："))
            _out_lines(io, pose_hint(pre.get("detail"), pre.get("fault")))
            io.out(cs.note("下一步卸力时把姿势调整好；落地前还会再检查一次。"))
        mm = re.findall(r"motion_mode='([^']*)'", dry_txt)
        ai_active = (mm[-1] == "ai") if mm else bool(pr and pr.get("ai_active"))
        limp_kw = dict(action="ctrl_limp", step="limp", n=3, name="吊架卸力",
                       lines=("全身零力矩，机器人吊在吊架上", "输入 yes 卸力 → 把手臂和腿扶正 → 输入 q 结束"))
        home_kw = dict(action="ctrl_home", step="home", n=3, name="吊架自动归位（无须手掰）",
                       lines=("自动避碰把 29 个关节归位到标准站姿并保持（HOLD_STANCE）",
                              "输入 yes 自动归位 → 出现 HOLD_STANCE 后缓慢放低让双脚着地 → 输入 q 柔和卸力"))
        if ai_active:
            io.out(cs.warn("自带运动服务 ai 还在运行：落地前必须先在吊架上释放它。"))
            ans_gantry = self._ask(cs.ask(
                "机器人吊在吊架上、吊绳拉紧了吗",
                "输入 home 自动释放 ai 并归位站姿（不用手掰）· yes 传统卸力手掰 · q 退出",
            ))
            if ans_gantry == "home":
                hom, _ = self.ctrl_step({"mode": "stance", "release_mode": True}, **home_kw)
                if hom is None or hom.get("errors"):
                    io.out(cs.bad("自动归位没有正常完成（原因见上面的输出）。" if hom is None
                                  else f"自动归位没有正常完成：{hom.get('errors')}"))
                    return 1
            elif ans_gantry == "yes":
                limp, _ = self.ctrl_step({}, **limp_kw)
                if limp is None or limp.get("errors"):
                    io.out(cs.bad("卸力程序没有正常运行（原因见上面的输出），机器人没有上力。" if limp is None
                                  else f"卸力没有正常完成：{limp.get('errors')}"))
                    return 1
            else:
                return 1
        else:
            ans_prep = self._ask(cs.ask(
                "自带运动服务 ai 已释放。需要吊架自动归位或卸力吗",
                "输入 home 自动归位（不用手掰）· limp 手动卸力 · 回车跳过",
            ))
            if ans_prep == "home":
                if not self._confirm("机器人吊在吊架上、双脚悬空且吊绳拉紧了吗"):
                    return 1
                hom, _ = self.ctrl_step({"mode": "stance", "release_mode": False}, **home_kw)
                if hom is None or hom.get("errors"):
                    io.out(cs.bad("自动归位没有正常完成（原因见上面的输出）。" if hom is None
                                  else f"自动归位没有正常完成：{hom.get('errors')}"))
                    return 1
            elif ans_prep == "limp":
                if not self._confirm("机器人吊在吊架上、吊绳拉紧了吗"):
                    return 1
                self.ctrl_step({}, **limp_kw)
            else:
                io.out(cs.note("跳过第 3 步（归位/卸力）。"))
        io.out(cs.section("放到地面"))
        io.out(cs.note("把机器人放到地面：双脚承重、身体大致直立，吊绳略松但随时能接住。"))
        if not self._confirm("准备好落地了吗", word="ground"):
            return 1
        while True:
            if not self.wait_tracking():
                return 1
            st, _ = self.ctrl_step({"stage": "ground", **ctrl_common}, step="ground", n=4, name="落地跟随",
                                   lines=("会上力：控制器提示后输入 yes → 站稳后 e 开始跟随 → x 停止跟随 → q 停机",))
            refused = [e for e in (st or {}).get("errors") or [] if str(e).startswith("precheck_startup")]
            if not refused:
                break
            io.out(cs.bad("落地上力前检查没通过，机器人没有上力："))
            pre_g = (st or {}).get("precheck") or {}
            _out_lines(io, pose_hint(pre_g.get("detail"), pre_g.get("fault")))
            retry = self._ask(cs.ask("调整好后输入 ground 重试（或输入 home 吊架自动归位）", "回车或 q 结束"))
            if retry == "home":
                if not self._confirm("已重新吊离地面、吊绳拉紧了吗"):
                    return 1
                self.ctrl_step({"mode": "stance", "release_mode": False}, **home_kw)
                io.out(cs.note("归位完成后请确认双脚平稳着地。"))
                if not self._confirm("准备好再次落地了吗", word="ground"):
                    return 1
                continue
            if retry != "ground":
                return 1
        self.summary(st)
        if self._ask(cs.ask("停止视觉推流吗", "回车 = 停止，输入 n 保留")) != "n":
            gl.dispatch_action("stream_stop", {})
            io.out(cs.ok("已通知视觉推流停止；它保存好日志后会自己退出（teleopctl status 查看）。"))
        io.out(cs.note("实验结束后记得恢复自动校时：sudo timedatectl set-ntp true"))
        return 0

    def summary(self, st: dict | None) -> None:
        io = self.io
        io.out(cs.section("落地运行结果"))
        if not st:
            io.out(cs.warn("没有读到落地运行的统计文件。"))
            return
        stalls = [e for e in st.get("events", []) if "stall" in e]
        pol = st.get("policy_ms_p50_p99_max") or [None, None, None]
        phase = st.get("final_phase")
        reason = st.get("damping_reason")
        rows = (
            ("结束阶段", f"{gl.PHASE_CN.get(phase, phase)}  " + cs.dim(str(phase)) if phase else "—"),
            ("结束原因", f"{DAMPING_REASON_CN.get(reason, reason)}  " + cs.dim(str(reason)) if reason else "—"),
            ("运行时长", f"{st.get('wall_s')} 秒"),
            ("错误", str(st.get("errors") or "无")),
            ("策略推理", f"p99 {pol[1]} ms · 最大 {pol[2]} ms"),
            ("运行平稳度", f"慢拍事件 {len(st.get('timing_spikes', []))} 个 · 卡顿保持 {len(stalls)} 次"),
            ("统计文件", str(st.get("_file_name"))),
        )
        for k, v in rows:
            io.out(f"    {cs.pad(k, 14)}{v}")
        io.out(f"    {cs.pad('内存冻结对象', 14)}" + cs.dim(str(st.get("gc_frozen_objects"))))


def _route_short(route_id: str | None) -> str:
    if route_id in gl.TELEOP_ROUTES:
        return gl.TELEOP_ROUTES[route_id]["short"]
    if route_id == "roban":
        return "乐聚 Roban"
    if route_id == "smpl_v1":
        return "SMPL 基线"
    return str(route_id or "未知")


def _read_from(path: Path, offset: int) -> bytes:
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            return f.read()
    except OSError:
        return b""


ROBAN_KEYS = {"e": "开始跟随", "x": "暂停（退回 AMP）", "s": "查看板载状态", "q": "安全退出", "d": "立即退回 AMP 并退出"}
LIFECYCLE_CN = {"WaitingForReady": "初始化中", "WaitingForStart": "膝盖微曲待命", "Running": "运行中",
                "Exiting": "正在退出", "Unknown": "未知"}
HARDWARE_CN = {"ReadyOk": "正常", "Initializing": "初始化中", "Error": "故障", "Stopped": "已停止", "Unknown": "未知"}


def _cn_with(raw: str | None, table: dict) -> str:
    raw = raw or "Unknown"
    return f"{table[raw]}（{raw}）" if raw in table else raw


_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
_ONBOARD_NOISE_RE = re.compile(
    r"mic wake-up|mic device:|negotiated: rate=16000|1024 bytes/frame|"
    r"Hand state unavailable|Revo2HandController|"
    r"Arm-Twist requires Pinocchio|Failed to initialize controller 'arm_twist'|"
    r"MISMATCH\(warn\)|固件版本不匹配\(仅警告\)|CAN FD broadcast clear error sent",
    re.IGNORECASE,
)
_ONBOARD_PRIMARY_ERR_RE = re.compile(
    r"MotorUnavailable|电机不可用|保护模式|"
    r"Fault 0x|过流|过压|欠压|过温|堵转|"
    r"Segmentation fault|core dumped|Aborted|Required node.*exited|exited \([1-9]|"
    r"\[FATAL\]|CAN fault|Bus off|emergency|e-?stop|Failed to wait for data ready",
    re.IGNORECASE,
)
_ONBOARD_SECONDARY_ERR_RE = re.compile(
    r"\[ERROR\]|Disable failed|Enable failed|Failed to |Traceback|RuntimeError|"
    r"Permission denied|No such file|Cannot |Unable to |Disable: \[Timeout\]|Enable: \[Timeout\]",
    re.IGNORECASE,
)


def _clean_onboard_lines(raw_text: str | None) -> list[str]:
    out: list[str] = []
    for raw in str(raw_text or "").splitlines():
        ln = _ANSI_ESCAPE_RE.sub("", raw).replace("\r", "").strip()
        if ln and not _ONBOARD_NOISE_RE.search(ln):
            out.append(ln)
    return out


def extract_onboard_log_excerpt(
    ps: dict | None,
    *,
    max_errors: int = 12,
    max_tail: int = 12,
) -> dict:
    """Extract clean, high-signal error lines (falling back to log tail) from `roban_runtime_process_status`."""
    ps = ps or {}
    log_path = str(ps.get("log_path") or "").strip()
    raw_err_lines = _clean_onboard_lines(ps.get("log_errors"))
    tail_lines = _clean_onboard_lines(ps.get("log_tail"))

    ordered: list[str] = []
    counts: dict[str, int] = {}

    def _add(ln: str, *, count_repeat: bool = True) -> None:
        if ln in counts:
            if count_repeat:
                counts[ln] += 1
        else:
            counts[ln] = 1
            ordered.append(ln)

    for ln in raw_err_lines:
        _add(ln, count_repeat=True)

    # Also scan log_tail so mocks/callers that only populate log_tail still surface real errors;
    # when log_errors was already populated from the same file, avoid double-counting identical lines.
    from_tail_only = not raw_err_lines
    for ln in tail_lines:
        if _ONBOARD_PRIMARY_ERR_RE.search(ln) or _ONBOARD_SECONDARY_ERR_RE.search(ln):
            _add(ln, count_repeat=from_tail_only)

    # Drop bare `[MotorUnavailable] ...` lines that are strict substrings of an already-kept prefixed line.
    deduped = [
        ln for ln in ordered
        if not (ln.startswith("[MotorUnavailable]") and any(other != ln and ln in other for other in ordered))
    ]

    if deduped:
        max_e = max(3, int(max_errors))
        selected = deduped
        if len(deduped) > max_e:
            primary_idx = [i for i, ln in enumerate(deduped) if _ONBOARD_PRIMARY_ERR_RE.search(ln)]
            if primary_idx:
                if len(primary_idx) <= max_e:
                    chosen = set(primary_idx)
                    for i in range(len(deduped) - 1, -1, -1):
                        if len(chosen) >= max_e:
                            break
                        chosen.add(i)
                    selected = [deduped[i] for i in sorted(chosen)]
                else:
                    prim_lines = [deduped[i] for i in primary_idx]
                    head_n = max(1, max_e // 2)
                    tail_n = max(1, max_e - head_n - 1)
                    middle = prim_lines[head_n:-tail_n]
                    keep_mid = [
                        ln for ln in middle
                        if "保护模式" in ln or "电机不可用" in ln
                    ][:1]
                    if keep_mid and head_n > 1:
                        head_n -= 1
                        middle = prim_lines[head_n:-tail_n]
                        omitted = max(0, len(middle) - len(keep_mid))
                    else:
                        keep_mid = []
                        omitted = len(middle)
                    selected = (
                        prim_lines[:head_n]
                        + ([f"...（省略 {omitted} 条同类报错）"] if omitted > 0 else [])
                        + keep_mid
                        + prim_lines[-tail_n:]
                    )
            else:
                head_n = max(1, max_e // 2)
                tail_n = max(1, max_e - head_n - 1)
                omitted = len(deduped) - head_n - tail_n
                selected = deduped[:head_n] + [f"...（省略 {omitted} 条同类报错）"] + deduped[-tail_n:]

        formatted = [
            f"{ln}  (×{counts[ln]})" if counts.get(ln, 1) > 1 else ln
            for ln in selected
        ]
        return {"kind": "errors", "lines": formatted, "log_path": log_path}

    if tail_lines:
        return {"kind": "tail", "lines": tail_lines[-max(1, int(max_tail)):], "log_path": log_path}
    return {"kind": "empty", "lines": [], "log_path": log_path}


class RobanSession:
    """Guided real-robot session for Leju Roban 2.2 over Wi-Fi UDP + onboard `roban_wifi_relay.py`.

    Flow: choose target/mode -> preflight (tmux, ctrl idle, NTP/cameras when vision needed, BatchMode SSH,
    sync roban_wifi_relay.py, read-only onboard status) -> ensure Roban UDP stream (and wait tracking for
    vision modes) -> launch onboard relay in tmux `ctrl` window (starts safely in STANDBY / amp; operator
    types `e` to engage, `x` to pause back to amp, `s` for onboard status, `q`/`d`/Ctrl-C to restore & exit).
    """

    def __init__(
        self,
        *,
        target: str | None = None,
        mode: str | None = None,
        auto_activate: bool = False,
        io: StdIO | None = None,
    ) -> None:
        self.target = gl.roban_target_cfg(target)["target"] if target is not None else None
        self.mode = gl.roban_mode_cfg(mode)["mode"] if mode is not None else None
        self.auto_activate = bool(auto_activate)
        self.io = io or StdIO()
        self._in_ctrl_step = False
        self._sigint = False

    def _ask(self, prompt: str) -> str:
        a = self.io.ask(prompt)
        if a is None:
            raise KeyboardInterrupt
        return a.strip().lower()

    def _confirm(self, prompt: str, word: str = "yes") -> bool:
        return self._ask(cs.ask(prompt, f"输入 {word} 继续，q 退出")) == word

    def _on_sigint(self, _signum, _frame) -> None:
        if self._in_ctrl_step:
            self._sigint = True
        else:
            raise KeyboardInterrupt

    def _vision(self) -> tuple[str, float | None]:
        if not gl.running("stream"):
            return "stopped", None
        vs = gl.parse_stream_tracking_status(gl.current_run_text("stream", 200_000))
        return (vs[0], vs[1]) if vs else ("initializing", None)

    @property
    def target_spec(self) -> dict:
        return gl.roban_target_cfg(self.target)

    @property
    def mode_spec(self) -> dict:
        return gl.roban_mode_cfg(self.mode or "arm")

    @property
    def mode_name(self) -> str:
        m = self.mode_spec
        return cs.roban_mode_name(m["mode"]) or m["label"]

    def choose(self) -> None:
        io = self.io
        cfg = gl.roban_cfg()
        targets = cfg.get("targets") or {}
        def_tgt = str(cfg.get("default_target") or "roban2")
        ordered_tgts = [def_tgt] + [k for k in targets if k != def_tgt]

        if self.target is None:
            io.out(cs.section("选择哪台 Roban"))
            for idx, key in enumerate(ordered_tgts, 1):
                mark = cs.dim("（默认）") if key == def_tgt else ""
                io.out(f"    {cs.key(str(idx))}  {cs.pad(targets[key].get('label', key), 28)}{cs.dim(key)}{mark}")
            raw = self._ask(cs.ask("输入编号或名称", f"回车 = {def_tgt}")) or def_tgt
            if raw.isdigit() and 1 <= int(raw) <= len(ordered_tgts):
                raw = ordered_tgts[int(raw) - 1]
            self.target = gl.roban_target_cfg(raw)["target"]

        if self.mode is None:
            io.out(cs.section("选择控制模式"))
            for idx, mkey in enumerate(gl.ROBAN_MODE_ORDER, 1):
                name, desc = cs.ROBAN_MODE_TEXT.get(mkey, (gl.roban_mode_cfg(mkey)["label"], ""))
                io.out(f"    {cs.key(str(idx))}  {cs.pad(name, 14)}{cs.dim(mkey.replace('_', '-'))}")
                if desc:
                    io.out(cs.note(f"   {desc}"))
            raw_m = self._ask(cs.ask("请选择", "回车 = 2 仅上肢跟随")) or "2"
            self.mode = gl.roban_mode_cfg(raw_m)["mode"]

        t = self.target_spec
        ctrl_mode = ("自动开始跟随（--auto-activate）" if self.auto_activate
                     else "手动按键：先停在 AMP 安全站立，按 e 开始 · x 暂停 · q 或 d 退出")
        io.out(cs.section("本次实验"))
        io.out(f"    {cs.pad('机器人', 10)}{t['label']}" + cs.dim(f" · UDP 端口 {t['udp_port']}"))
        io.out(f"    {cs.pad('模式', 10)}{self.mode_name}")
        io.out(f"    {cs.pad('控制方式', 10)}{ctrl_mode}")

    def preflight(self) -> bool:
        io = self.io
        t, m = self.target_spec, self.mode_spec
        io.out(cs.section("启动前检查"))
        if gl.tmux_bin() is None:
            io.out(cs.bad(gl.TMUX_INSTALL_HINT))
            return False
        if gl.running("ctrl"):
            io.out(cs.bad("已有控制器或中继在运行。先回到它的窗口结束（teleopctl attach），或用 teleopctl d 停下。"))
            return False

        if m.get("needs_vision", True):
            ntp = gl.ntp_active()
            if ntp:
                io.out(cs.bad("自动校时开着：会打乱相机的同步触发。先执行："))
                io.out(cs.cmd("sudo timedatectl set-ntp false"))
                return False
            io.out(cs.ok("自动校时已关闭") if ntp is False else cs.unsure("读不到自动校时状态（timedatectl），请自己确认已关闭"))
            if not gl.running("stream"):
                holders = gl.camera_holders()
                if holders:
                    io.out(cs.bad("相机被别的程序占用：" + "、".join(f"PID {h['pid']}" for h in holders)))
                    io.out(cs.note("先执行 teleopctl free-cams（终端里直接启动的程序加 --others）"))
                    return False
            io.out(cs.ok("相机可用"))
        else:
            io.out(cs.ok("站立演练模式不用相机"))

        ok, msg = gl.roban_ssh_check(t["target"])
        if not ok:
            io.out(cs.bad(f"无法免密登录 {t['ssh_host']}：{msg}"))
            io.out(cs.note("请先在本机执行一次："))
            for c in WIFI_KEY_SETUP:
                io.out(cs.cmd(c.format(host=t["ssh_host"])))
            return False
        io.out(cs.ok(f"可以免密登录 {t['ssh_host']}"))

        ok, msg = gl.roban_sync_relay(t["target"])
        if not ok:
            io.out(cs.bad(f"把中继程序同步到 {t['ssh_host']}:{t['remote_relay_path']} 失败：{msg}"))
            return False
        io.out(cs.ok(f"已把中继程序同步到机器人（{t['ssh_host']}:{t['remote_relay_path']}）"))
        return True

    def _print_onboard_log_tail(self, target: str, ps: dict | None = None) -> None:
        io = self.io
        if ps is None:
            ps = gl.roban_runtime_process_status(target)
        ex = extract_onboard_log_excerpt(ps)
        if not ex["lines"]:
            return
        path_hint = f"（{ex['log_path']}）" if ex["log_path"] else ""
        header = f"板载关键报错{path_hint}：" if ex["kind"] == "errors" else f"板载最近日志{path_hint}："
        io.out(cs.note(header))
        for ln in ex["lines"]:
            io.out(f"      {ln}")

    def _wait_onboard_lifecycle(
        self,
        target: str,
        *,
        want_states: tuple[str, ...],
        timeout_s: float,
        poll_s: float,
        check_exit_after_s: float = 4.0,
    ) -> dict | None:
        io = self.io
        t0 = time.monotonic()
        last_tag = None
        polls = 0
        max_polls = max(1, int(timeout_s / max(poll_s, 0.1)) + 2)
        while True:
            st = gl.roban_runtime_state(target)
            lc = str(st.get("lifecycle_name") or "")
            hw = str(st.get("hardware_name") or "")
            cur = str(st.get("current_controller") or "")
            tag = (bool(st.get("reachable")), lc, hw, bool(st.get("data_ready")), cur)
            if tag != last_tag:
                if st.get("reachable"):
                    ctrl_txt = f" · 控制器 {cur}" if cur else ""
                    io.out(
                        f"    板载状态：{_cn_with(lc, LIFECYCLE_CN)} · 硬件 {_cn_with(hw, HARDWARE_CN)}"
                        f" · 数据{'已就绪' if st.get('data_ready') else '未就绪'}{ctrl_txt}"
                    )
                last_tag = tag

            if st.get("reachable"):
                if hw in ("Error", "Stopped"):
                    io.out(cs.bad(f"板载硬件状态异常（{hw}）：请检查机身急停开关和电机 CAN 通信。"))
                    self._print_onboard_log_tail(target)
                    return None
                if lc == "Exiting":
                    io.out(cs.bad("板载底层正在退出（Exiting），等它完全退出后再试。"))
                    self._print_onboard_log_tail(target)
                    return None
                if lc in want_states:
                    return st

            polls += 1
            elapsed = max(time.monotonic() - t0, polls * poll_s)
            if not st.get("reachable") and check_exit_after_s > 0.0 and elapsed >= check_exit_after_s and (polls % 3 == 0):
                ps = gl.roban_runtime_process_status(target)
                if ps.get("ok") and not ps.get("tmux_exists") and not ps.get("rl_running"):
                    io.out(cs.bad("板载底层进程已退出，没有进入目标状态。"))
                    self._print_onboard_log_tail(target, ps=ps)
                    return None

            if elapsed >= timeout_s or polls >= max_polls:
                want_txt = " / ".join(_cn_with(s, LIFECYCLE_CN) for s in want_states)
                io.out(cs.bad(f"等板载底层进入「{want_txt}」超时（{timeout_s:.0f} 秒）。"))
                self._print_onboard_log_tail(target)
                return None
            io.sleep(poll_s)

    def ensure_onboard_standing(self) -> bool:
        """Verify Roban onboard runtime is in Running (amp), or guide operator through launch -> stand-up."""
        io = self.io
        t, m = self.target_spec, self.mode_spec
        target = t["target"]
        rt = gl.roban_runtime_cfg(target)
        stand_ctrl = str(rt.get("stand_controller") or "amp")
        ready_timeout_s = float(rt.get("ready_timeout_s", 45.0))
        stand_timeout_s = float(rt.get("stand_timeout_s", 25.0))
        poll_s = float(rt.get("poll_interval_s", 1.0))

        io.out(cs.section("板载控制与站姿"))
        st = gl.roban_runtime_state(target)
        if not st.get("reachable"):
            err_hint = str(st.get("error") or "launch_real.sh 未运行或 DDS 未就绪")
            io.out(cs.warn(f"板载底层还没启动（{err_hint}）。"))
            while True:
                ans = self._ask(cs.ask(f"要由向导启动板载底层，并让机器人站到标准站姿（{stand_ctrl}）吗",
                                       "yes 自动启动 · skip 跳过、只开中继 · q 退出"))
                ans_l = ans.lower()
                if ans_l == "skip":
                    io.out(cs.warn("已跳过板载启动和起立（如果底层没起来，中继发出的指令不会驱动电机）。"))
                    return True
                if ans_l == "yes":
                    break
                if ans_l in ("q", "quit", "no", "n", ""):
                    return False
                io.out(cs.note("请输入 yes、skip 或 q。"))

            _out_lines(io, cs.step_banner(1, 2, "启动板载底层", [
                "机器人会进入膝盖微曲的待命姿态。开始前请确认：",
                f"  {cs.key('1')}  机身背后的急停开关已拉起，随时可以拍下",
                f"  {cs.key('2')}  龙门架或移位架已把机器人吊离地面（脚掌悬空），周围没有人和障碍物",
                f"  {cs.key('3')}  手柄就在手边（随时可按 X 切回 AMP，BACK+START 下蹲退出）",
            ]))
            if not self._confirm("已吊离地面、急停就绪，开始启动板载底层吗"):
                return False

            ok_l, msg_l = gl.roban_launch_runtime(target)
            if not ok_l:
                io.out(cs.bad(f"远程启动板载底层失败：{msg_l}"))
                return False
            io.out(cs.ok("板载底层已启动，正在等它进入膝盖微曲待命…") + cs.dim(f"（tmux 会话 {rt['tmux_session']}，{msg_l}）"))
            st = self._wait_onboard_lifecycle(
                target,
                want_states=("WaitingForStart", "Running"),
                timeout_s=ready_timeout_s,
                poll_s=poll_s,
            )
            if st is None:
                return False

        lc = str(st.get("lifecycle_name") or "")
        hw = str(st.get("hardware_name") or "")
        if hw in ("Error", "Stopped"):
            io.out(cs.bad(f"板载硬件状态异常（{hw}）：请检查急停开关或电机 CAN 通信。"))
            self._print_onboard_log_tail(target)
            return False
        if lc == "Exiting":
            io.out(cs.bad("板载底层正在退出（Exiting），等它完全退出后再试。"))
            return False

        if lc == "WaitingForReady":
            io.out("    板载底层正在初始化，等它进入膝盖微曲待命…")
            st = self._wait_onboard_lifecycle(
                target,
                want_states=("WaitingForStart", "Running"),
                timeout_s=ready_timeout_s,
                poll_s=poll_s,
            )
            if st is None:
                return False
            lc = str(st.get("lifecycle_name") or "")

        if lc == "WaitingForStart":
            io.out(cs.ok(f"板载底层就绪：膝盖微曲待命（硬件 {_cn_with(st.get('hardware_name') or 'ReadyOk', HARDWARE_CN)}）"))
            _out_lines(io, cs.step_banner(2, 2, f"进入标准站姿（{stand_ctrl}）", [
                "站立前请确认：",
                f"  {cs.key('1')}  缓慢放低移位架或龙门架，让双脚掌刚好平稳着地",
                f"  {cs.key('2')}  吊绳保留保护余量，机身直立，周围没有人",
            ]))
            if not self._confirm(f"双脚已平稳着地，发送站立指令、进入标准站姿（{stand_ctrl}）吗"):
                return False

            ok_s, res_s = gl.roban_start_runtime(target)
            if not ok_s:
                io.out(cs.bad(f"发送站立指令失败：{res_s.get('message') or res_s}"))
                return False
            io.out(cs.ok(f"已发送站立指令，等机器人进入标准站姿（{stand_ctrl}）…"))
            st = self._wait_onboard_lifecycle(
                target,
                want_states=("Running",),
                timeout_s=stand_timeout_s,
                poll_s=poll_s,
                check_exit_after_s=0.0,
            )
            if st is None:
                return False
            lc = str(st.get("lifecycle_name") or "")

        if lc != "Running":
            io.out(cs.bad(f"板载底层没有进入运行状态（当前：{_cn_with(lc, LIFECYCLE_CN)}）。"))
            return False

        cur_ctrl = str(st.get("current_controller") or "").strip()
        arm_mode = str(st.get("arm_mode_name") or "").strip()
        waist_mode = str(st.get("waist_mode_name") or "").strip()
        if cur_ctrl and cur_ctrl != stand_ctrl:
            io.out(cs.warn(f"板载控制器现在是 {cur_ctrl}，不是标准站姿 {stand_ctrl}。"))
            if not self._confirm(f"先切回标准站姿（{stand_ctrl}）再继续吗"):
                return False
            ok_sw, out_sw = gl.roban_remote_ctl(f"switch {stand_ctrl}", target)
            if not ok_sw:
                io.out(cs.bad(f"切回标准站姿（{stand_ctrl}）失败：{out_sw}"))
                return False
            cur_ctrl = stand_ctrl
            io.out(cs.ok(f"已切回标准站姿（{stand_ctrl}）"))

        if m["relay_mode"] in ("arm", "decoupled") and arm_mode == "External":
            ok_arm, out_arm = gl.roban_remote_ctl("mode arm auto", target)
            if ok_arm:
                arm_mode = "Auto"
                io.out(cs.ok("已先把双臂切回安全待机（mode arm auto）"))
            else:
                io.out(cs.warn(f"双臂切回安全待机（mode arm auto）失败，请确认手柄 LB+B / X 可用：{out_arm}"))

        details = [f"控制器 {cur_ctrl or stand_ctrl}"]
        if arm_mode:
            details.append(f"双臂 {arm_mode}")
        if waist_mode:
            details.append(f"腰部 {waist_mode}")
        io.out(cs.ok("板载控制器在线，已在标准站姿：" + " · ".join(details)))
        return True

    def ensure_stream(self) -> bool:
        io = self.io
        t, m = self.target_spec, self.mode_spec
        want_bus = f"udp://{t['onboard_ip']}:{int(t['udp_port'])}"
        want_needs_vision = bool(m.get("needs_vision", True))
        io.out(cs.section("开启推流"))

        if gl.running("stream"):
            sp = gl.current_stream_info()
            have_route = gl.infer_route_from_stream_info(sp)
            have_bus = sp.get("bus") or gl._stream_bus()
            have_mode = sp.get("roban_mode")
            have_is_stand = (have_mode == "stand_test")
            mismatch = []
            if have_route != "roban":
                mismatch.append(f"路线是 {_route_short(have_route)}（这次需要乐聚 Roban）")
            if have_bus != want_bus:
                mismatch.append(f"发往 {have_bus}（这次需要 {want_bus}）")
            if have_is_stand == want_needs_vision:
                mismatch.append(f"推流类型是{'站立演练' if have_is_stand else '实时视觉'}（和这次的模式不符）")
            if mismatch:
                io.out(cs.warn("正在运行的推流和这次的 Roban 模式不匹配：" + "；".join(mismatch) + "。"))
                if not self._confirm("重启推流吗"):
                    return False
                gl.dispatch_action("stream_stop", {})
                t0 = time.monotonic()
                while gl.running("stream") and time.monotonic() - t0 < 60.0:
                    io.sleep(0.5)
                if gl.running("stream"):
                    io.out(cs.bad("推流 60 秒内没有退出，查看：teleopctl log stream"))
                    return False

        if not gl.running("stream"):
            io.out(f"    正在启动（{t['label']} · {self.mode_name}）…")
            ok, info = gl.dispatch_action(
                "stream_start",
                {"route": "roban", "target": t["target"], "roban_mode": m["mode"]},
            )
            if not ok:
                io.out(cs.bad(info.get("error", "Roban 推流启动失败")))
                return False
            t0 = time.monotonic()
            while self._vision()[0] == "initializing":
                if not gl.running("stream"):
                    break
                if time.monotonic() - t0 > STREAM_READY_TIMEOUT_S:
                    io.out(cs.bad(f"推流 {STREAM_READY_TIMEOUT_S:.0f} 秒内没有出帧，查看：teleopctl log stream"))
                    return False
                io.sleep(0.5)
            if not gl.running("stream"):
                io.out(cs.bad("Roban 推流已退出，查看：teleopctl log stream"))
                return False
            io.out(cs.ok(f"Roban 推流在运行（{cs.vision_text(self._vision()[0], None)}，发往 {want_bus}）"))
        else:
            io.out(cs.ok(f"推流已在运行，发往 {want_bus}"))
        return True

    def wait_tracking(self) -> bool:
        io = self.io
        io.out(cs.section("等待视觉跟踪"))
        io.out(cs.note("请操作员站进画面，双臂自然下垂、稍微离开身体，保持约 0.5 秒完成标定（输入 skip 跳过，q 退出）"))
        last = None
        while True:
            st, frac = self._vision()
            if st == "tracking":
                io.out(cs.ok("视觉已在跟踪"))
                return True
            if st == "stopped":
                io.out(cs.bad("视觉推流已退出，查看：teleopctl log stream"))
                return False
            if st != last:
                io.out(f"    视觉状态：{cs.vision_text(st, frac)}")
                last = st
            line = io.poll_line(1.0)
            if line is not None and line.strip().lower() == "skip":
                io.out(cs.note("已跳过等待：中继会先停在安全待机（AMP），视觉开始跟踪后再按 e 开始跟随。"))
                return True
            if line is not None and line.strip().lower() == "q":
                return False

    def relay_step(self) -> int:
        io = self.io
        t, m = self.target_spec, self.mode_spec
        log_p = gl.RUN / "ctrl.log"
        off = log_p.stat().st_size if log_p.exists() else 0
        ok, info = gl.dispatch_action(
            "roban_ctrl_start",
            {
                "target": t["target"],
                "mode": m["mode"],
                "interactive": not self.auto_activate,
                "auto_activate": self.auto_activate,
            },
        )
        if not ok:
            io.out(cs.bad(f"启动 Roban 中继失败：{info.get('error', '未知错误')}"))
            return 1

        keys = ("自动开始跟随：" + cs.key("Ctrl+C") + " 或 q / d 立即退回 AMP 并退出" if self.auto_activate
                else _keys_line(ROBAN_KEYS, ROBAN_KEYS) + " · " + cs.key("Ctrl+C") + " 退回 AMP 并退出")
        io.out("")
        io.out(cs.cyan("  " + "━" * (cs.BOX_W - 2)))
        io.out(f"  {cs.title('Roban 遥操作')}  {cs.dim(t['label'] + ' · ' + self.mode_name)}")
        io.out(f"  {keys}")
        io.out("  " + cs.red(gl.ROBAN_STOP_HINT))
        io.out("  " + cs.dim("下面是板载中继的输出；向导的提示以「【向导】」开头。"))
        io.out(cs.cyan("  " + "━" * (cs.BOX_W - 2)))
        self._in_ctrl_step, self._sigint = True, False
        stream_warned = False
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            while True:
                raw = _read_from(log_p, off)
                if raw:
                    off += len(raw)
                    txt = gl.ANSI.sub("", dec.decode(raw)).replace("\r\n", "\n").replace("\r", "\n")
                    io.write(txt)
                if self._sigint:
                    self._sigint = False
                    gl.interrupt("ctrl")
                    io.out("\n" + cs.yellow(WIZARD + "已向板载中继发送 Ctrl+C（退回 amp / arm auto），等它安全退出…"))
                if not gl.running("ctrl"):
                    io.sleep(0.3)
                    txt = gl.ANSI.sub("", dec.decode(_read_from(log_p, off), final=True))
                    if txt:
                        io.write(txt)
                    break
                if not stream_warned and not gl.running("stream"):
                    stream_warned = True
                    io.out("\n" + cs.yellow(WIZARD + "! 工作站推流已退出：机器人会保持或退回 AMP 站立。查看：teleopctl log stream"))
                line = io.poll_line(0.2)
                if line is None:
                    continue
                key = line.strip().lower()
                if not key:
                    continue
                if self.auto_activate and key not in ("q", "d"):
                    io.out(WIZARD + "自动跟随模式下只能输入 q / d，或按 Ctrl+C 退出。")
                    continue
                if key not in ROBAN_KEYS:
                    io.out(WIZARD + f"没有「{key}」这个按键；可以输入：{' / '.join(ROBAN_KEYS)}")
                    continue
                if self.auto_activate and key in ("q", "d"):
                    gl.interrupt("ctrl")
                    io.out(WIZARD + "已发送停止信号，等它安全退回 AMP…")
                    continue
                if not gl.send("ctrl", key):
                    io.out(WIZARD + "中继已不在运行。")
        finally:
            self._in_ctrl_step = False
        return 0

    def run(self) -> int:
        io = self.io
        io.out("")
        _out_lines(io, cs.box([
            cs.spread(cs.title("乐聚 Roban 2.2 实验向导"), cs.dim("teleopctl roban"), cs.BOX_W - 2),
            None,
            "连接检查 → 自动站好（AMP 安全站立）→ 开启推流 → 按 e 开始跟随",
        ]))
        io.out("  " + cs.red(gl.ROBAN_STOP_HINT))
        try:
            self.choose()
        except ValueError as exc:
            io.out(cs.bad(str(exc)))
            return 1
        if not self.preflight():
            return 1
        if not self.ensure_onboard_standing():
            return 1
        m = self.mode_spec
        if m["mode"] == "heft":
            io.out(cs.warn("全身跟随模式（21 个关节）：请确认机器人在龙门架吊绳保护下、手柄在手边（随时可按 X 切回 AMP）。"))
            if not self._confirm("安全防护都就绪了吗"):
                return 1
        elif m["mode"] == "decoupled":
            io.out(cs.warn("上下身解耦模式（AMP 行走速度/方向 + 双臂 8 自由度）：机器人会随人的移动行走和转向；请确认周围场地空旷、在龙门架吊绳保护下、手柄在手边（手柄摇杆优先级最高，随时可接管或按 LB+B / X）。"))
            if not self._confirm("行走场地与安全防护都就绪了吗"):
                return 1
        if not self.ensure_stream():
            return 1
        if m.get("needs_vision", True):
            if not self.wait_tracking():
                return 1
        rc = self.relay_step()
        io.out(cs.section("收尾"))
        if gl.running("stream"):
            if self._ask(cs.ask("停止工作站推流吗", "回车 = 停止，输入 n 保留")) != "n":
                gl.dispatch_action("stream_stop", {})
                io.out(cs.ok("已通知推流停止；它保存好日志后会自己退出（teleopctl status 查看）。"))
        io.out(cs.note("机器人还保持在标准站姿（amp），可以直接再运行 teleopctl roban；彻底收工请按手柄 BACK+START 下蹲退出。"))
        if m.get("needs_vision", True):
            io.out(cs.note("实验结束后记得恢复自动校时：sudo timedatectl set-ntp true"))
        return rc


def run_roban_go(
    *,
    target: str | None = None,
    mode: str | None = None,
    auto_activate: bool = False,
    io: StdIO | None = None,
) -> int:
    s = RobanSession(target=target, mode=mode, auto_activate=auto_activate, io=io)
    prev = signal.signal(signal.SIGINT, s._on_sigint) if io is None else None
    try:
        return s.run()
    except KeyboardInterrupt:
        (io or s.io).out("\n已退出 Roban 向导。还在运行的任务：teleopctl status；急停：teleopctl d。\n"
                         + cs.red(gl.ROBAN_STOP_HINT))
        return 130
    finally:
        if prev is not None:
            signal.signal(signal.SIGINT, prev)


class G1DecoupledSession(Session):
    """Guided real-robot session for Unitree G1 EDU upper/lower decoupled mode (`LocoClient` + `rt/arm_sdk`).

    Mirrors RobanSession: keeps Unitree's high-level `ai` service ACTIVE (never releases `ai`), optionally runs
    `g1_home --mode ai` to recover `ai` and stand up cleanly, streams standard GMR vision references, and starts
    `run_g1_decoupled` in safe STANDBY (`e` engage / `x` pause / `s` status / `q` safe stop / `d` immediate stop).
    """

    def __init__(
        self,
        *,
        link: str | None = None,
        track_waist_yaw: bool | None = None,
        io: StdIO | None = None,
    ) -> None:
        super().__init__(policy=gl.DEFAULT_POLICY_CHOICE, io=io, link=link, route="default")
        self.track_waist_yaw = track_waist_yaw

    def choose_decoupled(self) -> None:
        io = self.io
        if self.link is None:
            io.out(cs.section("连接方式"))
            io.out(f"    {cs.key('1')}  有线：解耦控制器跑在本机" + cs.dim("（默认）"))
            io.out(f"    {cs.key('2')}  WiFi：解耦控制器跑在机器人板载电脑")
            a = self._ask(cs.ask("请选择", "回车 = 1")) or "1"
            self.link = {"1": "wired", "2": "wifi", "wired": "wired", "wifi": "wifi"}.get(a)
            if self.link is None:
                raise ValueError(f"未知连接方式：{a}")
        if self.track_waist_yaw is None:
            a_w = self._ask(cs.ask("上半身是否同时跟踪腰部偏航（waist_yaw）", "回车 = 否，只跟踪 14 自由度双臂；输入 y 开启"))
            self.track_waist_yaw = a_w in ("y", "yes", "1")
        io.out(cs.section("本次实验"))
        io.out(f"    {cs.pad('模式', 10)}宇树 G1 上下身解耦（辅助模式 · 未上真机）")
        io.out(f"    {cs.pad('下半身', 10)}自带 ai 服务（LocoClient 跟踪人的比例速度与 IMU 方向）")
        io.out(f"    {cs.pad('上半身', 10)}" + ("14 自由度双臂 + 腰部偏航（rt/arm_sdk）" if self.track_waist_yaw else "14 自由度双臂，腰部保持直立（rt/arm_sdk）"))
        io.out(f"    {cs.pad('连接方式', 10)}" + ("WiFi（板载运行）" if self.wifi else "有线（本机运行）"))

    def preflight_decoupled(self) -> bool:
        io = self.io
        io.out(cs.section("启动前检查"))
        if gl.tmux_bin() is None:
            io.out(cs.bad(gl.TMUX_INSTALL_HINT))
            return False
        if gl.running("ctrl"):
            io.out(cs.bad("已有控制器在运行。先回到它的窗口结束（teleopctl attach），或用 teleopctl d 停下。"))
            return False
        ntp = gl.ntp_active()
        if ntp:
            io.out(cs.bad("自动校时开着：会打乱相机同步触发。先执行："))
            io.out(cs.cmd("sudo timedatectl set-ntp false"))
            return False
        io.out(cs.ok("自动校时已关闭") if ntp is False else cs.unsure("读不到自动校时状态（timedatectl），请自己确认已关闭"))
        if not gl.running("stream"):
            holders = gl.camera_holders()
            if holders:
                io.out(cs.bad("相机被别的程序占用：" + "、".join(f"PID {h['pid']}" for h in holders)))
                io.out(cs.note("先执行 teleopctl free-cams（终端里直接启动的程序加 --others）"))
                return False
        io.out(cs.ok("相机可用"))
        if self.wifi:
            w = gl.wifi_cfg()
            ok, msg = gl.ssh_check(w)
            if not ok:
                io.out(cs.bad(f"无法免密登录机器人板载电脑 {w['ssh_host']}：{msg}"))
                for c in WIFI_KEY_SETUP:
                    io.out(cs.cmd(c.format(host=w["ssh_host"])))
                return False
            io.out(cs.ok(f"可以免密登录 {w['ssh_host']}"))
            ok, msg = gl.sync_onboard_code(w)
            if not ok:
                io.out(cs.bad(f"同步代码到板载电脑失败：{msg}"))
                return False
            io.out(cs.ok(f"已把本机代码同步到板载电脑（{w['ssh_host']}:{w['remote_dir']}）"))
        return True

    def run(self, *, show_banner: bool = True) -> int:
        io = self.io
        if show_banner:
            io.out("")
            _out_lines(io, cs.box([
                cs.spread(cs.title("宇树 G1 上下身解耦向导"), cs.dim("teleopctl g1 decoupled"), cs.BOX_W - 2),
                None,
                "检查连接 → 确认自带 ai 站立 → 开启视觉推流 → 按 e 开始解耦跟随",
            ]))
            io.out("  " + cs.red("急停：遥控器 L2+B（首选）· 窗口输入 d 立即停走放手 · 任意终端 teleopctl d"))
        try:
            self.choose_decoupled()
        except ValueError as exc:
            io.out(cs.bad(str(exc)))
            return 1
        io.out(cs.warn(
            "注意：上下身解耦模式（辅助模式，尚未在真机实测）会让 G1 随人的移动行走和转向；"
            "请确认周围场地空旷、处于龙门架吊绳保护下、遥控器 L2+B 就在手边。"
        ))
        if not self._confirm("行走场地与安全防护都就绪了吗"):
            return 1
        if not self.preflight_decoupled():
            return 1
        if not self.ensure_stream():
            return 1

        _out_lines(io, cs.step_banner(1, 3, "只读探测与 ai 服务检查", ["确认 G1 状态和自带运动服务 ai 是否在线"]))
        pr = self.probe()
        ai_active = bool(pr and pr.get("ai_active"))
        if not ai_active:
            io.out(cs.warn("自带运动服务 ai 当前未运行（已被释放或未检测到）：上下身解耦模式必须保持 ai 运行。"))
            if not self._confirm("现在自动恢复自带服务 ai 并引导起立站稳（g1_home --mode ai）吗"):
                return 1
            hom, _ = self.ctrl_step(
                {"mode": "ai"},
                action="ctrl_home",
                step="home_ai",
                n=2,
                name="恢复自带 ai 并站立",
                lines=("恢复自带运动服务 ai，并按提示引导 G1 自动起立至平衡站立（FSM 500）",),
            )
            if hom is not None and hom.get("errors"):
                io.out(cs.bad(f"恢复 ai 站立未成功：{hom.get('errors')}"))
                return 1
        elif self._ask(cs.ask("自带运动服务 ai 已在线。需要由向导检查/引导自动起立（FSM 500）吗",
                              "输入 stand 执行，回车跳过（如机器人已站稳）")) == "stand":
            self.ctrl_step(
                {"mode": "ai"},
                action="ctrl_home",
                step="home_ai",
                n=2,
                name="确认 ai 站立",
                lines=("查询 FSM 并在需要时自动起立至平衡站立（FSM 500）",),
            )

        if not self.wait_tracking():
            return 1

        st, _ = self.ctrl_step(
            {"track_waist_yaw": bool(self.track_waist_yaw)},
            action="g1_decoupled_start",
            step="decoupled",
            n=3,
            name="上下身解耦跟随",
            lines=(
                "启动后先停在 STANDBY 安全站立（不接管双臂也不移动底盘）",
                "按 e 开始解耦跟随 · x 暂停退回 ai 站立 · s 查看状态 · q 柔和退回并退出 · d 立即停走放手",
            ),
        )
        io.out(cs.section("收尾"))
        if st:
            io.out(f"    结束阶段：{gl.PHASE_CN.get(st.get('final_phase'), st.get('final_phase'))} · "
                   f"双臂指令 {st.get('arm_cmd_sent', 0)} 帧 · 速度指令 {st.get('loco_vel_sent', 0)} 次")
        if gl.running("stream"):
            if self._ask(cs.ask("停止视觉推流吗", "回车 = 停止，输入 n 保留")) != "n":
                gl.dispatch_action("stream_stop", {})
                io.out(cs.ok("已通知视觉推流停止；它保存好日志后会自己退出（teleopctl status 查看）。"))
        io.out(cs.note("实验结束后记得恢复自动校时：sudo timedatectl set-ntp true"))
        return 0


def run_go(policy: str | None = gl.DEFAULT_POLICY_CHOICE, io: StdIO | None = None,
           link: str | None = "wired", route: str | None = "default") -> int:
    if route is not None and str(route).strip().lower() in gl.G1_DECOUPLED_ALIASES:
        s: Session = G1DecoupledSession(link=link, io=io)
    else:
        s = Session(policy, io, link, route=route)
    prev = signal.signal(signal.SIGINT, s._on_sigint) if io is None else None
    try:
        return s.run()
    except KeyboardInterrupt:
        (io or s.io).out("\n已退出向导。还在运行的任务：teleopctl status；急停：teleopctl d。")
        return 130
    finally:
        if prev is not None:
            signal.signal(signal.SIGINT, prev)
