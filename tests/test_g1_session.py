"""scripts/g1_session.py (g1ctl go): the wizard drives the launcher in the right order, forwards only allowed keys and
stops before powering when a pre-check fails. Fake launcher: no tmux, robot, cameras or GPU."""
from __future__ import annotations

import pytest

from scripts import g1_launcher as gl
from scripts import g1_session as gs


class ScriptedIO:
    """answers: prompt replies in order; lines: what the operator types during waits (str, None = nothing yet, or a
    callable run at that poll, e.g. to simulate Ctrl+C)."""

    def __init__(self, answers=(), lines=()):
        self.answers, self.lines, self.text = list(answers), list(lines), []

    def out(self, text=""):
        self.text.append(str(text))

    def write(self, text):
        self.text.append(str(text))

    def ask(self, prompt):
        self.text.append(prompt)
        return self.answers.pop(0) if self.answers else None

    def poll_line(self, timeout_s):
        if not self.lines:
            return None
        item = self.lines.pop(0)
        return item() if callable(item) else item

    def sleep(self, s):
        pass

    def joined(self):
        return "\n".join(self.text)


COLLISION_DETAIL = {"joints_exceeding_deviation_gate": [], "ramp_collision": {
    "initial_contacts": [{"pair": ["left_shoulder_yaw_link", "torso_link"], "dist_m": -0.0078}],
    "violations": [{"kind": "new_collision", "pair": ["left_hip_pitch_link", "left_wrist_yaw_link"], "dist_m": -0.0045}]}}


class FakeLauncher:
    def __init__(self, monkeypatch, tmp_path, *, ntp=False, ai_active=True, dry_fault=None, dry_errors=(),
                 gpu_others=(), ground_refusals=0):
        self.actions, self.keys, self.interrupts = [], [], []
        self.run = {"stream": False, "ctrl": False, "probe": False}
        self.stage = None
        self.ai_active, self.dry_fault, self.dry_errors = ai_active, dry_fault, list(dry_errors)
        self.ground_refusals = ground_refusals
        gpu_py = tmp_path / "python_gpu"
        gpu_py.write_text("")
        for name, val in {
            "RUN": tmp_path, "ROBOT_GPU_PY": gpu_py,
            "tmux_bin": lambda: "/usr/bin/tmux", "ntp_active": lambda: ntp,
            "gpu_other_users": lambda min_mib=1024.0: list(gpu_others), "camera_holders": lambda proc_root="/proc": [],
            "running": lambda name: self.run.get(name, False), "dispatch_action": self.dispatch,
            "send": self.send, "interrupt": self.interrupt, "ctrl_waiting_yes": lambda ctrl_txt=None: self.waiting_yes,
            "current_run_text": lambda name, max_bytes=0: "frame 50 seq 49: OK -> tracking; total 8 ms\n",
            "parse_probe_json": lambda probe_path=None, min_mtime=0.0: {
                "lowstate_hz": 500.0, "tilt_deg": 2.0, "ai_active": self.ai_active, "ready": True, "fault": None},
            "parse_ctrl_stats_json": self.stats,
        }.items():
            monkeypatch.setattr(gl, name, val)
        self.log = tmp_path / "ctrl.log"
        self.waiting_yes = False

    def _log(self, text):
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(text)

    def dispatch(self, action, params=None, start_fn=None):
        p = dict(params or {})
        self.actions.append((action, p.get("stage")))
        if action == "stream_start":
            self.run["stream"] = True
        elif action == "stream_stop":
            self.run["stream"] = False
        elif action == "ctrl_start":
            self.stage = p["stage"]
            self.run["ctrl"] = True
            if self.stage == "dry_run":
                self._log("[run_robot] PRE-POWER CHECK: status=READY stage=dry_run motion_mode="
                          f"'{'ai' if self.ai_active else ''}'(code=0)\n")
                self.run["ctrl"] = False                          # 5 s timer: exits by itself
            elif self.ground_refusals > 0:                       # pre-power check refuses: exits, nothing sent
                self.ground_refusals -= 1
                self.refused_now = True
                self._log("[run_robot] PRE-POWER CHECK: status=FAILED (startup_self_collision_risk)\n")
                self.run["ctrl"] = False
            else:
                self.refused_now = False
                self._log("[run_robot] Powered stage ready. Please type 'yes' + Enter\n")
                self.waiting_yes = True
        elif action == "ctrl_limp":
            self.stage = "limp"
            self.run["ctrl"] = True
            self.waiting_yes = True
        return True, {}

    def send(self, name, key):
        if not self.run["ctrl"]:
            return False
        self.keys.append((self.stage, key))
        if key == "yes":
            self.waiting_yes = False
            self._log("[run_robot] phase RAMP\n")
        if key in ("q", "d"):
            self.run["ctrl"] = False
            if self.stage == "limp":
                self.ai_active = False
        return True

    def interrupt(self, name):
        self.interrupts.append(name)
        self.run[name] = False
        return True

    def stats(self, stats_path=None):
        if self.stage == "dry_run":
            return {"precheck": {"fault": self.dry_fault, "detail": COLLISION_DETAIL if self.dry_fault else None},
                    "errors": list(self.dry_errors)}
        if self.stage == "ground" and getattr(self, "refused_now", False):
            return {"precheck": {"fault": "startup_self_collision_risk", "detail": COLLISION_DETAIL},
                    "errors": ["precheck_startup:startup_self_collision_risk"], "events": [], "timing_spikes": []}
        return {"final_phase": "DAMPING", "damping_reason": "safe_stop", "wall_s": 30.0, "errors": [],
                "policy_ms_p50_p99_max": [2.0, 5.0, 7.0], "timing_spikes": [], "events": [{"stall": "lowstate_stale"}],
                "gc_frozen_objects": 52000, "_file_name": "real_ground_sonic_p025_stats_x.json"}


def test_full_session_with_ai_active_runs_every_step_in_order(monkeypatch, tmp_path):
    fake = FakeLauncher(monkeypatch, tmp_path, ai_active=True)
    io = ScriptedIO(answers=["yes", "ground", ""],
                    lines=["yes", None, "q",                     # limp: power up, straighten limbs, quit
                           "yes", "e", "x", "q"])               # ground
    assert gs.run_go(io=io) == 0
    assert fake.actions == [("stream_start", None), ("probe", None), ("ctrl_start", "dry_run"),
                            ("ctrl_limp", None), ("ctrl_start", "ground"), ("stream_stop", None)]
    assert fake.keys == [("limp", "yes"), ("limp", "q"),
                         ("ground", "yes"), ("ground", "e"), ("ground", "x"), ("ground", "q")]
    out = io.joined()
    assert "PRE-POWER CHECK: status=READY" in out                 # the controller output is shown
    assert "卡顿保持 1 次" in out and "52000" in out and "set-ntp true" in out


def test_released_ai_skips_limp_and_stream_can_be_kept(monkeypatch, tmp_path):
    fake = FakeLauncher(monkeypatch, tmp_path, ai_active=False)
    io = ScriptedIO(answers=["", "ground", "n"], lines=["yes", "q"])
    assert gs.run_go(io=io) == 0
    assert ("ctrl_limp", None) not in fake.actions and ("stream_stop", None) not in fake.actions
    assert fake.keys == [("ground", "yes"), ("ground", "q")]


def test_time_sync_on_stops_before_anything_starts(monkeypatch, tmp_path):
    fake = FakeLauncher(monkeypatch, tmp_path, ntp=True)
    io = ScriptedIO()
    assert gs.run_go(io=io) == 1
    assert fake.actions == [] and "sudo timedatectl set-ntp false" in io.joined()


def test_dry_run_pose_problem_is_reported_but_limp_can_fix_it(monkeypatch, tmp_path):
    """2026-11-18: dry_run checks the ramp self-collision too; a refused pose is explained (which parts touch) and the
    session goes on, because the limp step that follows is where the operator moves the arms."""
    fake = FakeLauncher(monkeypatch, tmp_path, dry_fault="startup_self_collision_risk")
    io = ScriptedIO(answers=["yes", "ground", ""], lines=["yes", "q", "yes", "q"])
    assert gs.run_go(io=io) == 0
    out = io.joined()
    assert "落地上力会被拒绝" in out and "左手腕" in out and "左髋/大腿" in out and "往外扶开" in out
    assert ("ctrl_limp", None) in fake.actions and ("ctrl_start", "ground") in fake.actions


def test_dry_run_errors_stop_before_limp_or_ground(monkeypatch, tmp_path):
    fake = FakeLauncher(monkeypatch, tmp_path, dry_errors=["precheck_state_fault:joint_limit"])
    io = ScriptedIO(answers=["yes", "ground"])
    assert gs.run_go(io=io) == 1
    assert [a for a, _ in fake.actions] == ["stream_start", "probe", "ctrl_start"]
    assert "joint_limit" in io.joined() and fake.keys == []


def test_refused_ground_start_can_be_retried_after_moving_the_arms(monkeypatch, tmp_path):
    fake = FakeLauncher(monkeypatch, tmp_path, ai_active=False, ground_refusals=1)
    io = ScriptedIO(answers=["", "ground", "ground", "n"], lines=["yes", "q"])
    assert gs.run_go(io=io) == 0
    assert [st for a, st in fake.actions if a == "ctrl_start"] == ["dry_run", "ground", "ground"]
    out = io.joined()
    assert "机器人没有上力" in out and "现在已贴在一起" in out and fake.keys == [("ground", "yes"), ("ground", "q")]


def test_limp_and_dry_run_refuse_following_keys(monkeypatch, tmp_path):
    fake = FakeLauncher(monkeypatch, tmp_path, ai_active=True)
    io = ScriptedIO(answers=["yes", "ground", "n"], lines=["e", "yes", "e", "q", "yes", "q"])
    assert gs.run_go(io=io) == 0
    assert ("limp", "e") not in fake.keys and fake.keys[:2] == [("limp", "yes"), ("limp", "q")]
    assert "卸力阶段是零力矩" in io.joined()


def test_other_gpu_jobs_need_an_explicit_yes(monkeypatch, tmp_path):
    fake = FakeLauncher(monkeypatch, tmp_path, gpu_others=[{"pid": 42, "name": "/usr/bin/trainer", "mib": 21822.0}])
    io = ScriptedIO(answers=["q"])
    assert gs.run_go(io=io) == 1
    assert fake.actions == [] and "PID 42" in io.joined()


def test_only_known_keys_are_forwarded_and_yes_only_when_asked(monkeypatch, tmp_path):
    fake = FakeLauncher(monkeypatch, tmp_path, ai_active=False)
    io = ScriptedIO(answers=["", "ground", "n"], lines=["hello", "yes", "yes", "d"])
    assert gs.run_go(io=io) == 0
    assert fake.keys == [("ground", "yes"), ("ground", "d")]     # second yes: the controller no longer asks for it
    out = io.joined()
    assert "没有「hello」这个按键" in out and "还没有提示输入 yes" in out


def test_ctrl_c_during_a_controller_step_interrupts_the_controller(monkeypatch, tmp_path):
    fake = FakeLauncher(monkeypatch, tmp_path, ai_active=False)
    holder = {}
    io = ScriptedIO(answers=["", "ground", "n"], lines=["yes", lambda: holder["s"].__setattr__("_sigint", True)])
    s = gs.Session(io=io)
    holder["s"] = s
    assert s.run() == 0
    assert fake.interrupts == ["ctrl"] and "立即阻尼" in io.joined()


def _wifi(monkeypatch, fake, *, ssh_ok=True, stream_bus=None):
    w = {"ssh_host": "unitree@10.0.0.9", "onboard_ip": "10.0.0.9", "remote_dir": "~/g1", "remote_python": "py",
         "iface": "eth9", "udp_port": 28765}
    calls = {"sync": 0, "fetch": []}
    monkeypatch.setattr(gl, "wifi_cfg", lambda: w)
    monkeypatch.setattr(gl, "ssh_check", lambda w=None: (ssh_ok, "ok" if ssh_ok else "Permission denied (publickey)"))
    monkeypatch.setattr(gl, "sync_onboard_code", lambda w=None: (calls.__setitem__("sync", calls["sync"] + 1), (True, "ok"))[1])
    monkeypatch.setattr(gl, "fetch_remote_files", lambda pairs, w=None: (calls["fetch"].append(list(pairs)), [])[1])
    monkeypatch.setattr(gl, "_stream_bus", lambda: stream_bus)
    orig = fake.dispatch

    def dispatch(action, params=None, start_fn=None):
        ok, info = orig(action, params, start_fn)
        fake.links = getattr(fake, "links", []) + [(params or {}).get("link")]
        if action in ("ctrl_start", "ctrl_limp", "probe"):
            info = {**info, "fetch": [("outputs/g1_robot/x.json", "/tmp/x.json")]}
        return ok, info
    monkeypatch.setattr(gl, "dispatch_action", dispatch)
    return calls


def test_preview_and_link_are_asked_when_not_given(monkeypatch, tmp_path):
    fake = FakeLauncher(monkeypatch, tmp_path, ai_active=False)
    calls = _wifi(monkeypatch, fake)
    io = ScriptedIO(answers=["3", "2", "", "ground", "n"], lines=["yes", "q"])
    assert gs.run_go(policy=None, io=io, link=None) == 0
    assert set(fake.links) == {"wifi"} and calls["sync"] == 1
    assert len(calls["fetch"]) >= 3                                   # probe, dry_run, ground results copied back
    out = io.joined()
    assert "预瞄 1.0 s" in out and "WiFi 模式还没有在真机上上过力" in out


def test_wifi_without_key_login_stops_and_explains_the_one_time_setup(monkeypatch, tmp_path):
    fake = FakeLauncher(monkeypatch, tmp_path)
    _wifi(monkeypatch, fake, ssh_ok=False)
    io = ScriptedIO()
    assert gs.run_go(policy="sonic_p025", io=io, link="wifi") == 1
    assert fake.actions == [] and "ssh-copy-id unitree@10.0.0.9" in io.joined()


def test_stream_on_the_wrong_bus_is_restarted_after_confirmation(monkeypatch, tmp_path):
    fake = FakeLauncher(monkeypatch, tmp_path, ai_active=False)
    fake.run["stream"] = True
    _wifi(monkeypatch, fake, stream_bus="g1_teleop_reference")
    io = ScriptedIO(answers=["yes", "", "ground", "n"], lines=["yes", "q"])
    assert gs.run_go(policy="sonic_p025", io=io, link="wifi") == 0
    assert [a for a, _ in fake.actions][:2] == ["stream_stop", "stream_start"]
    assert "udp://10.0.0.9:28765" in io.joined()


def test_pose_hint_names_the_real_reason_and_hides_tolerated_contacts():
    detail = {"joints_exceeding_deviation_gate": [{"joint": "right_shoulder_yaw_joint", "deviation_rad": 1.69,
                                                   "limit_rad": 1.5}],
              "ramp_collision": {"initial_contacts": [{"pair": ["left_hip_pitch_link", "left_wrist_yaw_link"]}],
                                 "violations": []}}
    lines = gs.pose_hint(detail, "startup_pose_unsafe")
    assert len(lines) == 1 and "把右上臂绕自身转回来" in lines[0]               # contacts within tolerance: not listed
    lines = gs.pose_hint(COLLISION_DETAIL, "startup_self_collision_risk")
    assert any("现在已贴在一起" in x for x in lines) and any("路上会碰到" in x for x in lines)


def test_a_starting_stream_is_waited_for_until_it_produces_frames(monkeypatch, tmp_path):
    """2026-11-18 regression: the wait loop for a freshly started stream used an undefined constant (NameError on the
    real robot); the fake stream here prints no frame line for the first polls."""
    fake = FakeLauncher(monkeypatch, tmp_path, ai_active=False)
    polls = {"n": 0}

    def stream_text(name, max_bytes=0):
        polls["n"] += 1
        return "" if polls["n"] < 4 else "frame 50 seq 49: OK -> tracking; total 8 ms\n"
    monkeypatch.setattr(gl, "current_run_text", stream_text)
    io = ScriptedIO(answers=["", "ground", "n"], lines=["yes", "q"])
    assert gs.run_go(io=io) == 0 and polls["n"] >= 4
    monkeypatch.setattr(gl, "current_run_text", lambda name, max_bytes=0: "")      # never a frame: give up
    monkeypatch.setattr(gs, "STREAM_READY_TIMEOUT_S", -1.0)
    fake.run["stream"] = False
    io = ScriptedIO()
    assert gs.run_go(io=io) == 1 and "没有出帧" in io.joined()


def test_unknown_policy_is_refused():
    with pytest.raises(ValueError):
        gs.Session(policy="twist2")


def test_interactive_route_picker_for_r2_auto_configures_stream_and_ctrl(monkeypatch, tmp_path):
    """Picking route 2 (lowlat SMPL v2) in `g1ctl go` skips preview/wifi prompts, forces wired, warns sim-only,
    and passes matching route + encoder_mode='smpl' + policy='sonic_lowlat_p00' to stream and controller."""
    fake = FakeLauncher(monkeypatch, tmp_path, ai_active=False)
    captured = []
    orig = fake.dispatch

    def capture_dispatch(action, params=None, start_fn=None):
        captured.append((action, dict(params or {})))
        return orig(action, params, start_fn)

    monkeypatch.setattr(gl, "dispatch_action", capture_dispatch)
    # Answers: '2' (pick route 2), '' (skip limp), 'ground', 'n' (keep stream)
    io = ScriptedIO(answers=["2", "", "ground", "n"], lines=["yes", "q"])
    assert gs.run_go(policy=None, io=io, link=None, route=None) == 0
    out = io.joined()
    assert "选择 G1 控制路线" in out and "仅通过 MuJoCo 仿真验证" in out and "自动选择有线模式" in out

    stream_call = next(p for a, p in captured if a == "stream_start")
    assert stream_call["route"] == "r2" and stream_call["link"] == "wired"
    ctrl_calls = [p for a, p in captured if a == "ctrl_start"]
    assert len(ctrl_calls) == 2
    for p in ctrl_calls:
        assert p["route"] == "r2" and p["encoder_mode"] == "smpl" and p["policy"] == "sonic_lowlat_p00"


def test_route_mismatch_on_running_stream_prompts_restart_and_wifi_refused_for_smpl(monkeypatch, tmp_path):
    fake = FakeLauncher(monkeypatch, tmp_path, ai_active=False)
    # WiFi + SMPL route r2 is refused upfront before launching anything
    io_bad = ScriptedIO()
    assert gs.run_go(policy=None, io=io_bad, link="wifi", route="r2") == 1
    assert fake.actions == [] and "不支持 WiFi" in io_bad.joined()

    # Running stream on 'default' while operator selects 'r3' -> prompts to restart stream automatically
    fake.run["stream"] = True
    (tmp_path / "stream_paths.json").write_text(
        '{"run_name": "old", "route": "default", "retargeter": "gmr", "smpl_stream": false, "smpl_mode": null}',
        encoding="utf-8",
    )
    io = ScriptedIO(answers=["yes", "", "ground", "n"], lines=["yes", "q"])
    assert gs.run_go(policy=None, io=io, link=None, route="r3") == 0
    assert [a for a, _ in fake.actions][:2] == ["stream_stop", "stream_start"]
    assert "视觉推流配置不匹配" in io.joined()


def test_roban_session_full_heft_stand_test_and_ssh_guard(monkeypatch, tmp_path):
    """RobanSession runs preflight (SSH + sync + status), starts Roban stream, forwards e/x/s/q, and fails closed
    when SSH key auth is missing."""
    actions, sent_keys = [], []
    running_map = {"stream": False, "ctrl": False}
    ctrl_log = tmp_path / "ctrl.log"

    def fake_dispatch(action, params=None, start_fn=None):
        p = dict(params or {})
        actions.append((action, p))
        if action == "stream_start":
            running_map["stream"] = True
            (tmp_path / "stream_paths.json").write_text(
                f'{{"route": "roban", "robot_kind": "roban", "target": "{p.get("target")}", '
                f'"roban_mode": "{p.get("roban_mode")}", "bus": "udp://192.168.50.27:28766"}}',
                encoding="utf-8",
            )
            return True, {"log_name": "stream", "route": "roban"}
        if action == "stream_stop":
            running_map["stream"] = False
            return True, {"log_name": "stream"}
        if action == "roban_ctrl_start":
            running_map["ctrl"] = True
            with open(ctrl_log, "a", encoding="utf-8") as f:
                f.write("[roban_wifi_relay] phase STANDBY | 模式=全身 21-DoF\n")
            return True, {"log_name": "ctrl", "robot_kind": "roban"}
        return False, {"error": f"unexpected {action}"}

    def fake_send(name, key):
        if not running_map.get(name):
            return False
        sent_keys.append(key)
        if key in ("q", "d"):
            running_map[name] = False
        return True

    monkeypatch.setattr(gl, "RUN", tmp_path)
    monkeypatch.setattr(gl, "tmux_bin", lambda: "/usr/bin/tmux")
    monkeypatch.setattr(gl, "ntp_active", lambda: False)
    monkeypatch.setattr(gl, "camera_holders", lambda proc_root="/proc": [])
    monkeypatch.setattr(gl, "running", lambda n: running_map.get(n, False))
    monkeypatch.setattr(gl, "dispatch_action", fake_dispatch)
    monkeypatch.setattr(gl, "send", fake_send)
    monkeypatch.setattr(gl, "interrupt", lambda n: running_map.__setitem__(n, False) or True)
    monkeypatch.setattr(gl, "current_run_text", lambda n, m=0: "frame 50 seq 49: OK -> tracking; total 6 ms\n")
    monkeypatch.setattr(gl, "roban_ssh_check", lambda t=None: (True, "ok"))
    monkeypatch.setattr(gl, "roban_sync_relay", lambda t=None: (True, "ok"))
    monkeypatch.setattr(
        gl,
        "roban_runtime_state",
        lambda t=None: {
            "ok": True,
            "reachable": True,
            "data_ready": True,
            "hardware_state": 2,
            "hardware_name": "ReadyOk",
            "lifecycle_state": 2,
            "lifecycle_name": "Running",
            "current_controller": "amp",
            "arm_mode": 1,
            "arm_mode_name": "Auto",
            "waist_mode": 1,
            "waist_mode_name": "Auto",
            "controller_transitioning": False,
            "available_controllers": ["amp", "heft_pico"],
            "error": "",
        },
    )
    monkeypatch.setattr(gl, "roban_remote_ctl", lambda c, t=None: (True, "Current Controller: amp\nArm Mode: Auto"))

    # 1. Full interactive heft run: choose default roban2 + mode 3 (heft), confirm 'yes', then e -> x -> s -> q, stop stream
    io = ScriptedIO(answers=["", "3", "yes", ""], lines=["e", "x", "s", "badkey", "q"])
    assert gs.run_roban_go(io=io) == 0
    assert [a for a, _ in actions] == ["stream_start", "roban_ctrl_start", "stream_stop"]
    assert sent_keys == ["e", "x", "s", "q"]
    out = io.joined()
    assert "板载控制器在线" in out and "没有「badkey」这个按键" in out and "set-ntp true" in out

    # 1b. Interactive decoupled run: choose default roban2 + mode 4 (decoupled), require safety confirm, reset external arm
    actions.clear()
    sent_keys.clear()
    running_map["stream"] = False
    ctl_calls = []
    monkeypatch.setattr(gl, "roban_remote_ctl", lambda c, t=None: (ctl_calls.append(c) or True, "OK"))
    monkeypatch.setattr(
        gl,
        "roban_runtime_state",
        lambda t=None: {
            "ok": True, "reachable": True, "data_ready": True, "hardware_state": 2, "hardware_name": "ReadyOk",
            "lifecycle_state": 2, "lifecycle_name": "Running", "current_controller": "amp",
            "arm_mode": 2, "arm_mode_name": "External", "waist_mode": 1, "waist_mode_name": "Auto",
            "controller_transitioning": False, "available_controllers": ["amp", "heft_pico"], "error": "",
        },
    )
    io_dec_abort = ScriptedIO(answers=["", "4", "no"])
    assert gs.run_roban_go(io=io_dec_abort) == 1
    assert actions == [] and ctl_calls == ["mode arm auto"] and "行走场地" in io_dec_abort.joined()

    ctl_calls.clear()
    io_dec = ScriptedIO(answers=["", "4", "yes", ""], lines=["e", "x", "q"])
    assert gs.run_roban_go(io=io_dec) == 0
    assert [a for a, _ in actions] == ["stream_start", "roban_ctrl_start", "stream_stop"]
    assert actions[0][1]["roban_mode"] == "decoupled"
    assert actions[1][1]["mode"] == "decoupled"
    assert sent_keys == ["e", "x", "q"] and ctl_calls == ["mode arm auto"]

    # 2. stand-test skips NTP and camera checks completely
    actions.clear()
    sent_keys.clear()
    monkeypatch.setattr(gl, "ntp_active", lambda: True)
    monkeypatch.setattr(gl, "camera_holders", lambda proc_root="/proc": [{"pid": 999}])
    monkeypatch.setattr(gl, "current_run_text", lambda n, m=0: "[udp-csv] frame=10/100 tx=10\n")
    io_st = ScriptedIO(answers=["n"], lines=["e", "d"])
    assert gs.run_roban_go(target="roban2", mode="stand-test", io=io_st) == 0
    assert [a for a, _ in actions] == ["stream_start", "roban_ctrl_start"]
    assert actions[0][1]["roban_mode"] == "stand_test"
    assert sent_keys == ["e", "d"]

    # 3. Missing SSH key stops in preflight before touching stream or relay
    actions.clear()
    running_map["stream"] = False
    monkeypatch.setattr(gl, "ntp_active", lambda: False)
    monkeypatch.setattr(gl, "camera_holders", lambda proc_root="/proc": [])
    monkeypatch.setattr(gl, "roban_ssh_check", lambda t=None: (False, "Permission denied"))
    io_bad = ScriptedIO()
    assert gs.run_roban_go(target="roban2", mode="arm", io=io_bad) == 1
    assert actions == [] and "ssh-copy-id lab@192.168.50.27" in io_bad.joined()


def test_roban_session_guided_launch_and_stand_up(monkeypatch, tmp_path):
    """RobanSession detects unlaunched/WaitingForStart/non-amp onboard runtime, guides lift -> launch ->
    touch-ground -> StartRuntime -> Running(amp), and fails closed on hardware error or operator abort."""
    actions, sent_keys, launched, started_rt, ctl_cmds = [], [], [], [], []
    running_map = {"stream": False, "ctrl": False}
    ctrl_log = tmp_path / "ctrl.log"

    def fake_dispatch(action, params=None, start_fn=None):
        p = dict(params or {})
        actions.append((action, p))
        if action == "stream_start":
            running_map["stream"] = True
            (tmp_path / "stream_paths.json").write_text(
                '{"route": "roban", "robot_kind": "roban", "target": "roban2", '
                '"roban_mode": "stand_test", "bus": "udp://192.168.50.27:28766"}',
                encoding="utf-8",
            )
            return True, {"log_name": "stream", "route": "roban"}
        if action == "stream_stop":
            running_map["stream"] = False
            return True, {"log_name": "stream"}
        if action == "roban_ctrl_start":
            running_map["ctrl"] = True
            with open(ctrl_log, "a", encoding="utf-8") as f:
                f.write("[roban_wifi_relay] phase STANDBY\n")
            return True, {"log_name": "ctrl", "robot_kind": "roban"}
        return False, {"error": f"unexpected {action}"}

    def fake_send(name, key):
        sent_keys.append(key)
        if key in ("q", "d"):
            running_map[name] = False
        return True

    def _rt(reachable, lc="", hw="Unknown", cur="", data_ready=False, arm="Auto"):
        return {
            "ok": True,
            "reachable": reachable,
            "data_ready": data_ready,
            "hardware_state": {"Unknown": 0, "Initializing": 1, "ReadyOk": 2, "Error": 3, "Stopped": 4}.get(hw),
            "hardware_name": hw,
            "lifecycle_state": {"WaitingForReady": 0, "WaitingForStart": 1, "Running": 2, "Exiting": 3}.get(lc),
            "lifecycle_name": lc,
            "current_controller": cur,
            "arm_mode_name": arm,
            "waist_mode_name": "Auto",
            "controller_transitioning": False,
            "available_controllers": ["amp", "heft_pico"],
            "error": "" if reachable else "RPC timeout",
        }

    monkeypatch.setattr(gl, "RUN", tmp_path)
    monkeypatch.setattr(gl, "tmux_bin", lambda: "/usr/bin/tmux")
    monkeypatch.setattr(gl, "running", lambda n: running_map.get(n, False))
    monkeypatch.setattr(gl, "dispatch_action", fake_dispatch)
    monkeypatch.setattr(gl, "send", fake_send)
    monkeypatch.setattr(gl, "interrupt", lambda n: running_map.__setitem__(n, False) or True)
    monkeypatch.setattr(gl, "current_run_text", lambda n, m=0: "[udp-csv] frame=5/100\n")
    monkeypatch.setattr(gl, "roban_ssh_check", lambda t=None: (True, "ok"))
    monkeypatch.setattr(gl, "roban_sync_relay", lambda t=None: (True, "ok"))
    monkeypatch.setattr(gl, "roban_remote_ctl", lambda c, t=None: (ctl_cmds.append(c) or True, "ok"))
    monkeypatch.setattr(gl, "roban_launch_runtime", lambda t=None: (launched.append(t) or True, "launched"))
    monkeypatch.setattr(gl, "roban_start_runtime", lambda t=None: (started_rt.append(t) or True, {"ok": True, "message": "ok"}))
    monkeypatch.setattr(
        gl,
        "roban_runtime_process_status",
        lambda t=None: {"ok": True, "sudo_ok": True, "roudi_running": True, "tmux_exists": True, "hw_running": True, "rl_running": True, "log_tail": "CAN fault on motor 3"},
    )

    # 1. Full unlaunched -> lift gate -> launch -> WaitingForReady -> WaitingForStart -> ground gate -> StartRuntime -> Running(amp)
    seq1 = iter([
        _rt(False),
        _rt(False),
        _rt(True, "WaitingForReady", "Initializing", ""),
        _rt(True, "WaitingForStart", "ReadyOk", "", data_ready=True),
        _rt(True, "WaitingForStart", "ReadyOk", "", data_ready=True),
        _rt(True, "Running", "ReadyOk", "amp", data_ready=True),
    ])
    monkeypatch.setattr(gl, "roban_runtime_state", lambda t=None: next(seq1))
    io1 = ScriptedIO(answers=["yes", "yes", "yes", "n"], lines=["e", "q"])
    assert gs.run_roban_go(target="roban2", mode="stand-test", io=io1) == 0
    assert launched == ["roban2"] and started_rt == ["roban2"]
    assert [a for a, _ in actions] == ["stream_start", "roban_ctrl_start"]
    out1 = io1.joined()
    assert "第 1 步 / 共 2 步" in out1 and "第 2 步 / 共 2 步" in out1 and "标准站姿" in out1 and "BACK+START" in out1

    # 2. Already WaitingForStart -> skips launch, goes straight to Step 2 ground gate -> StartRuntime
    actions.clear(); launched.clear(); started_rt.clear(); running_map["stream"] = False
    seq2 = iter([
        _rt(True, "WaitingForStart", "ReadyOk", "", data_ready=True),
        _rt(True, "Running", "ReadyOk", "amp", data_ready=True),
    ])
    monkeypatch.setattr(gl, "roban_runtime_state", lambda t=None: next(seq2))
    io2 = ScriptedIO(answers=["yes", "n"], lines=["q"])
    assert gs.run_roban_go(target="roban2", mode="stand-test", io=io2) == 0
    assert launched == [] and started_rt == ["roban2"]

    # 3. Running on non-amp controller ('dummy') -> asks to switch back to amp
    actions.clear(); ctl_cmds.clear(); running_map["stream"] = False
    monkeypatch.setattr(gl, "roban_runtime_state", lambda t=None: _rt(True, "Running", "ReadyOk", "dummy", data_ready=True))
    io3 = ScriptedIO(answers=["yes", "n"], lines=["q"])
    assert gs.run_roban_go(target="roban2", mode="stand-test", io=io3) == 0
    assert ctl_cmds == ["switch amp"]

    # 4. Hardware Error during boot aborts fail-closed and prints onboard log tail
    actions.clear(); launched.clear(); started_rt.clear(); running_map["stream"] = False
    seq4 = iter([
        _rt(False),
        _rt(True, "WaitingForReady", "Error", ""),
    ])
    monkeypatch.setattr(gl, "roban_runtime_state", lambda t=None: next(seq4))
    io4 = ScriptedIO(answers=["yes", "yes"])
    assert gs.run_roban_go(target="roban2", mode="stand-test", io=io4) == 1
    assert actions == [] and started_rt == [] and "CAN fault on motor 3" in io4.joined()

    # 5. Unreachable + operator types 'q' aborts cleanly without launching anything
    actions.clear(); launched.clear(); running_map["stream"] = False
    monkeypatch.setattr(gl, "roban_runtime_state", lambda t=None: _rt(False))
    io5 = ScriptedIO(answers=["q"])
    assert gs.run_roban_go(target="roban2", mode="stand-test", io=io5) == 1
    assert actions == [] and launched == []


def test_roban_onboard_error_excerpt_and_exit_reporting(monkeypatch):
    """Onboard boot failure should surface motor/hardware faults instead of trailing MCAP stats."""
    # 1. Real-world overcurrent + MCAP tail: strips ANSI, drops harmless boot errors & bare dupes, keeps faults
    ps_fault = {
        "ok": True,
        "tmux_exists": False,
        "rl_running": False,
        "log_path": "/tmp/lejulab_runtime_boot.log",
        "log_tail": (
            "[ info] Topic discovery stopped\n"
            "[ info] Closed MCAP file '/root/.ros/lejulab/mcap/rec.mcap' - 957 messages\n"
            "=== Recording Statistics ===\n"
            "[launcher] All nodes stopped.\n"
        ),
        "log_errors": (
            "[Revo2HandController] ERROR: 没有找到REVO2 DEXHAND设备\n"
            "RL [ERROR] Failed to initialize controller 'arm_twist' (config: x)\n"
            "RUIWO [INFO] CAN FD broadcast clear error sent\n"
            "RUIWO [ERROR] Motor 0x01 Disable failed: 直流母线电流过流\r\n"
            "\x1b[31mRUIWO [ERROR] MOTOR ID:1 Disable: [Fault 0x05: 直流母线电流过流]\x1b[0m\n"
            "RUIWO [WARN] [MotorUnavailable] bus=bcan1 id=0x01 joint=Rleg_joint_01 reason=reported_fault feedback_age=0ms status=0x0004 fault=0x05 stop_enabled=1\n"
            "\x1b[1;31m[HardwareNode] 电机不可用, 进入保护模式, 发布 /rt/hardware/stop 停止控制!\x1b[0m\n"
            "[MotorUnavailable] bus=bcan1 id=0x01 joint=Rleg_joint_01 reason=reported_fault feedback_age=0ms status=0x0004 fault=0x05\n"
            "RUIWO [ERROR] Motor 0x01 Disable failed: 直流母线电流过流\n"
            "[launcher] Required node (PID 41003) exited.\n"
        ),
    }
    ex = gs.extract_onboard_log_excerpt(ps_fault)
    assert ex["kind"] == "errors" and ex["log_path"] == "/tmp/lejulab_runtime_boot.log"
    joined = "\n".join(ex["lines"])
    assert "直流母线电流过流  (×2)" in joined
    assert "Rleg_joint_01" in joined and "进入保护模式" in joined and "Required node (PID 41003) exited." in joined
    assert "Revo2HandController" not in joined and "arm_twist" not in joined and "MCAP" not in joined
    assert "\x1b[" not in joined
    assert sum("Rleg_joint_01" in ln for ln in ex["lines"]) == 1  # bare [MotorUnavailable] deduped

    # 2. Large fault storm (> max_errors): preserves head, protection-mode line, omission marker, and tail
    storm_lines = [
        f"RUIWO [WARN] [MotorUnavailable] bus=bcan0 id=0x{i:02x} joint=J{i} reason=feedback_timeout stop_enabled=1"
        for i in range(1, 14)
    ] + [
        "[HardwareNode] 电机不可用, 进入保护模式, 发布 /rt/hardware/stop 停止控制!",
        "[launcher] Required node (PID 99) exited.",
    ]
    ex_storm = gs.extract_onboard_log_excerpt({"log_errors": "\n".join(storm_lines)}, max_errors=8)
    assert ex_storm["kind"] == "errors" and len(ex_storm["lines"]) <= 8
    storm_txt = "\n".join(ex_storm["lines"])
    assert "joint=J1 " in storm_txt and "进入保护模式" in storm_txt and "Required node (PID 99) exited." in storm_txt
    assert "省略" in storm_txt

    # 3. Clean timeout with no error lines falls back to cleaned log_tail
    ex_tail = gs.extract_onboard_log_excerpt({
        "log_path": "/root/.ros/lejulab/stdout/2026-12-04/stdout.log",
        "log_tail": "[INFO] mic wake-up retry 5/120\nRL [INFO] Waiting for sensor data... (3 s)\n",
        "log_errors": "",
    })
    assert ex_tail["kind"] == "tail"
    assert ex_tail["lines"] == ["RL [INFO] Waiting for sensor data... (3 s)"]

    # 4. _wait_onboard_lifecycle process-exit path reuses single process_status call and prints 板载关键报错
    ps_calls = []
    monkeypatch.setattr(gl, "roban_runtime_state", lambda t=None: {"ok": True, "reachable": False})
    monkeypatch.setattr(gl, "roban_runtime_process_status", lambda t=None: (ps_calls.append(t) or ps_fault))
    io = ScriptedIO()
    sess = gs.RobanSession(target="roban2", mode="heft", io=io)
    res = sess._wait_onboard_lifecycle("roban2", want_states=("WaitingForStart",), timeout_s=10.0, poll_s=1.5, check_exit_after_s=4.0)
    assert res is None and len(ps_calls) == 1
    out = io.joined()
    assert "板载关键报错（/tmp/lejulab_runtime_boot.log）：" in out
    assert "直流母线电流过流" in out and "Rleg_joint_01" in out and "Recording Statistics" not in out


def test_g1_session_auto_home_replaces_manual_limp(monkeypatch, tmp_path):
    """Typing 'home' in `teleopctl g1` step 3 runs `ctrl_home` (gantry auto-homing) instead of manual `ctrl_limp`."""
    fake = FakeLauncher(monkeypatch, tmp_path, ai_active=True)
    orig_dispatch = fake.dispatch

    def dispatch_with_home(action, params=None, start_fn=None):
        p = dict(params or {})
        if action == "ctrl_home":
            fake.actions.append(("ctrl_home", p.get("mode")))
            fake.stage = "home"
            fake.run["ctrl"] = True
            fake.waiting_yes = True
            fake._log("[g1_home] Please type 'yes' + Enter to start auto-homing\n")
            return True, {}
        return orig_dispatch(action, params, start_fn)

    monkeypatch.setattr(gl, "dispatch_action", dispatch_with_home)
    io = ScriptedIO(answers=["home", "ground", ""], lines=["yes", "r", "q", "yes", "e", "x", "q"])
    assert gs.run_go(io=io) == 0
    assert ("ctrl_home", "stance") in fake.actions and ("ctrl_limp", None) not in fake.actions
    assert ("home", "yes") in fake.keys and ("home", "r") in fake.keys and ("home", "q") in fake.keys


def test_g1_decoupled_session_recovers_ai_and_tracks(monkeypatch, tmp_path):
    """`teleopctl g1 decoupled` checks probe -> recovers released ai via `ctrl_home --mode ai` -> runs decoupled."""
    actions, sent_keys = [], []
    running_map = {"stream": False, "ctrl": False, "probe": False}
    ctrl_log = tmp_path / "ctrl.log"
    waiting_yes = {"v": False}

    def fake_dispatch(action, params=None, start_fn=None):
        p = dict(params or {})
        actions.append((action, p))
        if action == "stream_start":
            running_map["stream"] = True
            return True, {}
        if action == "stream_stop":
            running_map["stream"] = False
            return True, {}
        if action == "probe":
            return True, {}
        if action == "ctrl_home":
            running_map["ctrl"] = True
            waiting_yes["v"] = True
            with open(ctrl_log, "a", encoding="utf-8") as f:
                f.write("[g1_home] Please type 'yes'\n")
            return True, {}
        if action == "g1_decoupled_start":
            running_map["ctrl"] = True
            waiting_yes["v"] = False
            with open(ctrl_log, "a", encoding="utf-8") as f:
                f.write("[g1_decoupled] phase STANDBY\n")
            return True, {}
        return False, {"error": f"unexpected {action}"}

    def fake_send(name, key):
        if not running_map.get(name):
            return False
        sent_keys.append(key)
        if key == "yes":
            waiting_yes["v"] = False
            running_map[name] = False
        elif key in ("q", "d"):
            running_map[name] = False
        return True

    monkeypatch.setattr(gl, "RUN", tmp_path)
    monkeypatch.setattr(gl, "tmux_bin", lambda: "/usr/bin/tmux")
    monkeypatch.setattr(gl, "ntp_active", lambda: False)
    monkeypatch.setattr(gl, "camera_holders", lambda proc_root="/proc": [])
    monkeypatch.setattr(gl, "running", lambda n: running_map.get(n, False))
    monkeypatch.setattr(gl, "dispatch_action", fake_dispatch)
    monkeypatch.setattr(gl, "send", fake_send)
    monkeypatch.setattr(gl, "ctrl_waiting_yes", lambda ctrl_txt=None: waiting_yes["v"])
    monkeypatch.setattr(gl, "current_run_text", lambda n, m=0: "frame 50 seq 49: OK -> tracking; total 6 ms\n")
    monkeypatch.setattr(gl, "parse_probe_json", lambda probe_path=None, min_mtime=0.0: {
        "lowstate_hz": 1000.0, "tilt_deg": 1.2, "ai_active": False, "ready": True, "fault": None,
    })
    monkeypatch.setattr(gl, "parse_ctrl_stats_json", lambda stats_path=None: {
        "final_phase": "SAFE_STOP", "arm_cmd_sent": 42, "loco_vel_sent": 8, "errors": [],
    })

    # Choose route 4 via interactive picker: '4' -> wired '1' -> waist_yaw '' -> safety 'yes' -> recover ai 'yes' -> stop stream ''
    io = ScriptedIO(answers=["4", "1", "", "yes", "yes", ""], lines=["yes", "e", "x", "s", "q"])
    assert gs.run_go(policy=None, io=io, link=None, route=None) == 0
    assert [a for a, _ in actions] == ["stream_start", "probe", "ctrl_home", "g1_decoupled_start", "stream_stop"]
    assert actions[2][1]["mode"] == "ai"
    assert sent_keys == ["yes", "e", "x", "s", "q"]
    out = io.joined()
    assert "上下身解耦" in out and "恢复自带服务 ai" in out and "双臂指令 42 帧" in out

