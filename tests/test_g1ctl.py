"""scripts/teleopctl.py (and g1ctl alias): unified terminal operator entry (guards, confirmations, emergency feedback, --print)."""
from __future__ import annotations

import io

from scripts import g1_launcher as gl
from scripts import g1ctl
from scripts import teleopctl


def test_g1ctl_is_backward_compatible_alias_of_teleopctl():
    assert g1ctl is teleopctl
    assert teleopctl.build_parser().prog == "teleopctl"


def test_print_shows_command_and_starts_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gl, "RUN", tmp_path)
    monkeypatch.setattr(gl, "start", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not start")))
    monkeypatch.setattr(gl, "running", lambda name: False)
    assert g1ctl.main(["ctrl", "--sim", "--ground", "--print"]) == 0                 # default policy: SONIC p0.25
    out = capsys.readouterr().out
    assert "g1_teleop.tools.run_robot --target sim --stage ground --control policy --policy sonic" in out
    assert "--preview-s 0.25" in out and "--policy-backend tensorrt" in out
    assert "G1T_HARDWARE=0" in out
    # real robot without the vision stream: the same guard as before refuses, also in --print
    assert g1ctl.main(["ctrl", "--print"]) == 1
    assert "视觉推流" in capsys.readouterr().err


def test_emergency_d(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gl, "RUN", tmp_path)
    monkeypatch.setattr(gl, "tmux_bin", lambda: "/usr/bin/tmux")
    sent = []
    monkeypatch.setattr(gl, "send", lambda name, key: sent.append((name, key)) or False)
    assert g1ctl.main(["d"]) == 1 and "没有在运行" in capsys.readouterr().err

    monkeypatch.setattr(gl, "send", lambda name, key: sent.append((name, key)) or True)
    monkeypatch.setattr(gl, "running", lambda name: True)
    monkeypatch.setattr(gl, "current_run_text", lambda name, n=0: "[run_robot] phase DAMPING (from TRACK)")
    assert g1ctl.main(["d"]) == 0 and "已进入阻尼" in capsys.readouterr().out
    assert sent[-1] == ("ctrl", "d")

    monkeypatch.setattr(gl, "current_run_text", lambda name, n=0: "[run_robot] phase TRACK")
    monkeypatch.setattr(g1ctl.time, "sleep", lambda s: None)
    assert g1ctl.main(["d"]) == 1 and "L2+B" in capsys.readouterr().err     # no DAMPING seen: say so loudly


def test_limp_requires_confirmation(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gl, "RUN", tmp_path)
    monkeypatch.setattr(gl, "tmux_bin", lambda: "/usr/bin/tmux")
    monkeypatch.setattr(gl, "running", lambda name: False)
    started = []
    monkeypatch.setattr(gl, "start", lambda name, cmd, hardware=False: started.append((name, cmd, hardware)))
    monkeypatch.setattr("sys.stdin", io.StringIO(""))                       # not a TTY
    assert g1ctl.main(["limp"]) == 1 and not started
    assert g1ctl.main(["limp", "--yes", "--detach"]) == 0
    name, cmd, hw = started[0]
    assert name == "ctrl" and hw and cmd[cmd.index("--stage") + 1] == "zero_gain"
    assert "L2+B" in capsys.readouterr().out


def test_key_and_stop_choices(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gl, "RUN", tmp_path)
    monkeypatch.setattr(gl, "tmux_bin", lambda: "/usr/bin/tmux")
    try:
        g1ctl.main(["key", "z"])
        assert False, "argparse must reject unknown keys"
    except SystemExit as e:
        assert e.code == 2
    stopped = []
    monkeypatch.setattr(gl, "interrupt", lambda name: stopped.append(name) or name == "ctrl")
    assert g1ctl.main(["stop", "all"]) == 0 and stopped == list(gl.NAMES)
    assert "立即阻尼" in capsys.readouterr().out
    assert g1ctl.main(["stop", "stream"]) == 1


def test_launcher_entry_no_longer_starts_a_gui(capsys):
    err = ""
    rc = gl.main([])
    err = capsys.readouterr().err
    assert rc == 2 and "teleopctl" in err and "g1ctl" in err


def test_yes_only_while_the_controller_prompts(monkeypatch, capsys):
    """run_robot keeps lines typed before its prompt: an early 'yes' would confirm the power-up. Like the old web
    button, `key yes` is only sent while the prompt is showing."""
    monkeypatch.setattr(gl, "tmux_bin", lambda: "/usr/bin/tmux")
    monkeypatch.setattr(gl, "running", lambda name: True)
    sent = []
    monkeypatch.setattr(gl, "send", lambda name, key: sent.append(key) or True)
    log = {"t": "[run_robot] PRE-POWER CHECK: status=READY ...\n"}
    monkeypatch.setattr(gl, "current_run_text", lambda name, n=0: log["t"])
    assert g1ctl.main(["key", "yes"]) == 1 and sent == [] and "还没有提示" in capsys.readouterr().err
    log["t"] += "[run_robot] Powered stage ready. Please type 'yes' + Enter to release/ramp\n"
    assert g1ctl.main(["key", "yes"]) == 0 and sent == ["yes"]
    log["t"] += "yes\n[run_robot] phase RAMP (from WAIT_STATE, reason=None)\n"
    assert g1ctl.main(["key", "yes"]) == 1 and sent == ["yes"]
    assert g1ctl.main(["key", "e"]) == 0 and sent == ["yes", "e"]          # other keys are not gated


def _fake_proc(root, procs):
    for pid, argv in procs.items():
        d = root / str(pid)
        d.mkdir()
        (d / "cmdline").write_bytes(("\0".join(argv) + "\0").encode())
    (root / "self").mkdir()


def test_camera_holders_match_only_programs_that_open_the_cameras(tmp_path):
    py = "/x/runtime/bin/python"
    _fake_proc(tmp_path, {
        10: [py, "-m", "g1_teleop.tools.run_vision", "--source", "live", "--fps", "50"],
        11: [py, "-m", "g1_teleop.tools.run_vision", "--source", "mamma"],           # a video: no camera
        12: [py, "g1_teleop/tools/calib_capture.py", "--session", "s"],
        13: ["/opt/MVS/bin/MVS"],
        14: ["/usr/bin/tmux", "-L", "g1", "new-session", "python", "-m", "g1_teleop.tools.run_vision",
             "--source", "live"],                                                         # wrappers carry the words
        15: ["/bin/sh", "-c", "x", "g1-task", py, "-m", "g1_teleop.tools.record_raw"],
        16: ["/opt/MVS/logserver/MvLogServer"],
    })
    assert [r["pid"] for r in gl.camera_holders(tmp_path)] == [10, 12, 13]


def _free_cams_env(monkeypatch, *, tasks, holders):
    state = {"tasks": set(tasks), "holders": list(holders), "kills": [], "interrupts": []}
    monkeypatch.setattr(gl, "tmux_bin", lambda: "/usr/bin/tmux")
    monkeypatch.setattr(gl, "running", lambda n: n in state["tasks"])

    def interrupt(n):                                   # the task saves its log and exits; its process goes away
        state["interrupts"].append(n)
        state["tasks"].discard(n)
        state["holders"] = [r for r in state["holders"] if r.get("task") != n]
        return True
    monkeypatch.setattr(gl, "interrupt", interrupt)
    monkeypatch.setattr(gl, "camera_holders", lambda: list(state["holders"]))

    def kill(pid, sig):
        state["kills"].append((pid, sig))
        state["holders"] = [r for r in state["holders"] if r["pid"] != pid]
    monkeypatch.setattr(g1ctl.os, "kill", kill)
    monkeypatch.setattr(g1ctl.time, "sleep", lambda s: None)
    return state


def _holder(pid, task=None, own=True):
    return {"pid": pid, "uid": 1000, "own": own, "argv": ["python", "-m", "g1_teleop.tools.run_vision"], "task": task}


def test_free_cams_stops_our_task_and_refuses_while_the_controller_runs(monkeypatch, capsys):
    st = _free_cams_env(monkeypatch, tasks={"stream", "ctrl"}, holders=[_holder(1, "stream")])
    assert g1ctl.main(["free-cams"]) == 1 and "控制器运行期间" in capsys.readouterr().err
    assert st["interrupts"] == [] and st["kills"] == []

    st = _free_cams_env(monkeypatch, tasks={"stream"}, holders=[_holder(1, "stream")])
    assert g1ctl.main(["free-cams"]) == 0 and "相机已空闲" in capsys.readouterr().out
    assert st["interrupts"] == ["stream"] and st["kills"] == []


def test_free_cams_reports_outside_programs_and_signals_them_only_with_others(monkeypatch, capsys):
    st = _free_cams_env(monkeypatch, tasks={"preview"}, holders=[_holder(1, "preview"), _holder(7)])
    assert g1ctl.main(["free-cams", "--wait-s", "0"]) == 1
    err = capsys.readouterr().err
    assert "PID 7" in err and "--others" in err and st["kills"] == []          # reported, never signalled

    st = _free_cams_env(monkeypatch, tasks=set(), holders=[_holder(7), _holder(8, own=False)])
    assert g1ctl.main(["free-cams", "--others", "--wait-s", "0"]) == 1         # another user's process stays
    assert st["kills"] == [(7, 2)] and "PID 8" in capsys.readouterr().err

    st = _free_cams_env(monkeypatch, tasks=set(), holders=[])
    assert g1ctl.main(["free-cams"]) == 0 and "本来就空闲" in capsys.readouterr().out


def test_go_needs_an_interactive_terminal(monkeypatch, capsys):
    monkeypatch.setattr(teleopctl, "_interactive", lambda: False)
    assert teleopctl.main(["g1"]) == 1 and "交互终端" in capsys.readouterr().err
    assert g1ctl.main(["go"]) == 1 and "交互终端" in capsys.readouterr().err


def test_preview_s_and_policy_selection_across_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gl, "RUN", tmp_path)
    monkeypatch.setattr(gl, "start", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not start")))
    monkeypatch.setattr(gl, "running", lambda name: False)

    for prev in ("0.25", "0.5", "1.0"):
        assert g1ctl.main(["ctrl", "--sim", "--ground", "--preview-s", prev, "--print"]) == 0
        out = capsys.readouterr().out
        assert "--policy sonic" in out and f"--preview-s {prev}" in out

    assert g1ctl.main(["ctrl", "--sim", "--ground", "--policy", "sonic_p10", "--print"]) == 0
    assert "--preview-s 1.0" in capsys.readouterr().out

    assert g1ctl.main(["v2p", "--run", "mamma_3a_gmr", "--preview-s", "1.0", "--print"]) == 0
    assert "--preview-s 1.0" in capsys.readouterr().out

    assert g1ctl.main(["bench", "--preview-s", "0.5", "--print"]) == 0
    assert "--preview-s 0.5" in capsys.readouterr().out

    assert g1ctl.main(["ctrl", "--sim", "--ground", "--policy", "yahmp", "--preview-s", "0.5", "--print"]) == 1
    assert "冲突" in capsys.readouterr().err

    seen_go = []
    monkeypatch.setattr(g1ctl, "_interactive", lambda: True)
    import scripts.g1_session as gs
    monkeypatch.setattr(gs, "run_go", lambda pol, link=None, route=None: seen_go.append((pol, link, route)) or 0)
    assert teleopctl.main(["g1", "--preview-s", "1.0"]) == 0
    assert teleopctl.main(["g1"]) == 0                                   # symmetric `teleopctl g1` entry
    assert g1ctl.main(["go", "--link", "wifi", "--policy", "sonic_p05"]) == 0
    assert teleopctl.main(["g1", "r2"]) == 0                             # one-word route shortcut
    assert g1ctl.main(["go", "--route", "smooth"]) == 0                  # alias -> canonical r3
    assert seen_go == [
        ("sonic_p10", None, "default"),
        (None, None, None),
        ("sonic_p05", "wifi", "default"),
        (None, None, "r2"),
        (None, None, "r3"),
    ]


def test_routes_shortcuts_auto_match_and_interactive_menu(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gl, "RUN", tmp_path)
    monkeypatch.setattr(gl, "start", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not start")))
    monkeypatch.setattr(gl, "running", lambda name: False)

    # 1. `teleopctl routes` prints all 4 routes with concise commands
    assert teleopctl.main(["routes"]) == 0
    out_r = capsys.readouterr().out
    assert "default" in out_r and "r1" in out_r and "r2" in out_r and "r3" in out_r
    assert "teleopctl g1 r2" in out_r and "仅通过 MuJoCo 仿真验证" in out_r

    # 2. One-word stream shortcuts: r1 / r2 / r3 + alias support
    assert g1ctl.main(["stream", "r1", "--print"]) == 0
    out1 = capsys.readouterr().out
    assert "--retargeter gmr_mhe" in out1 and "--smpl-stream" not in out1

    assert g1ctl.main(["stream", "lowlat", "--print"]) == 0
    out2 = capsys.readouterr().out
    assert "--smpl-stream --smpl-retargeter smpl_ik_v2 --smpl-shape neutral_beta --smpl-only" in out2

    assert g1ctl.main(["stream", "lowlat", "--dual-stream", "--print"]) == 0
    out2_dual = capsys.readouterr().out
    assert "--smpl-shape neutral_beta" in out2_dual and "--smpl-only" not in out2_dual

    assert g1ctl.main(["stream", "3", "--print"]) == 0
    out3 = capsys.readouterr().out
    assert "--smpl-stream --smpl-retargeter smpl_ik_v2 --smpl-shape fitted_beta --smpl-only" in out3

    # Conflict between route and explicit flag is cleanly refused
    assert g1ctl.main(["stream", "r1", "--retargeter", "gmr", "--print"]) == 1
    assert "冲突" in capsys.readouterr().err

    # 3. `ctrl --route` automatically selects matching policy + encoder_mode
    assert g1ctl.main(["ctrl", "--sim", "--ground", "--route", "r2", "--print"]) == 0
    out_c2 = capsys.readouterr().out
    assert "--policy sonic_lowlat" in out_c2 and "--encoder-mode smpl" in out_c2 and "--preview-s" not in out_c2

    assert g1ctl.main(["ctrl", "--sim", "--ground", "--route", "r3", "--print"]) == 0
    out_c3 = capsys.readouterr().out
    assert "--policy sonic " in out_c3 and "--encoder-mode smpl" in out_c3

    # Incompatible override on fixed-policy SMPL route is rejected
    assert g1ctl.main(["ctrl", "--sim", "--ground", "--route", "r2", "--encoder-mode", "g1", "--print"]) == 1
    assert "冲突" in capsys.readouterr().err

    # 4. `--route auto` picks up the currently running vision stream route
    (tmp_path / "stream_paths.json").write_text(
        '{"run_name": "live_x", "route": "r2", "retargeter": "gmr", "smpl_stream": true, "smpl_mode": "v2_neutral"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(gl, "running", lambda name: name == "stream")
    assert g1ctl.main(["ctrl", "--sim", "--ground", "--route", "auto", "--print"]) == 0
    out_auto = capsys.readouterr().out
    assert "--policy sonic_lowlat" in out_auto and "--encoder-mode smpl" in out_auto
    assert "--bus g1_teleop_reference_smpl" in out_auto

    # 5. Bare `teleopctl` in interactive terminal opens looping menu; selecting '4' shows routes then 'q' exits cleanly
    monkeypatch.setattr(teleopctl, "_interactive", lambda: True)
    answers = iter(["4", "q"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(answers))
    assert teleopctl.main([]) == 0
    out_m = capsys.readouterr().out
    assert "遥操作控制台" in out_m and "路线 2" in out_m and "立即急停" in out_m

    monkeypatch.setattr("builtins.input", lambda _p="": "q")
    assert teleopctl.main([]) == 0

    # Non-interactive bare `teleopctl` prints help cleanly without error
    monkeypatch.setattr(teleopctl, "_interactive", lambda: False)
    assert teleopctl.main([]) == 0
    assert "teleopctl" in capsys.readouterr().out

    # 6. `teleopctl compare --print` and `teleopctl completion`
    assert teleopctl.main(["compare", "--routes", "r1", "r2", "r3", "--episodes", "seq2_up", "--print"]) == 0
    out_cmp = capsys.readouterr().out
    assert "smpl_sonic_benchmark" in out_cmp
    assert "gmr_mhe_sonic_v11" in out_cmp and "smpl_v2_sonic_lowlat_neutral" in out_cmp and "smpl_v2_sonic_v11" in out_cmp

    assert teleopctl.main(["completion"]) == 0
    out_comp = capsys.readouterr().out
    assert "complete -F _teleopctl_complete teleopctl g1ctl" in out_comp


def test_help_and_errors_are_chinese(capsys):
    """`teleopctl -h` / `help` show the grouped Chinese overview; argparse headings and errors are Chinese too."""
    for argv in (["-h"], ["help"]):
        try:
            rc = teleopctl.main(argv)
        except SystemExit as e:
            rc = e.code
        out = capsys.readouterr().out
        assert rc == 0 and "开始实验" in out and "teleopctl g1" in out and "L2+B" in out and "手柄 X" in out
        assert "usage" not in out and "positional arguments" not in out
    try:
        teleopctl.main(["key", "-h"])
    except SystemExit as e:
        assert e.code == 0
    out = capsys.readouterr().out
    assert "用法：teleopctl key" in out and "选项" in out and "show this help" not in out
    for argv, want in ((["nosuch"], "没有「nosuch」这个命令"), (["key", "z"], "不认识「z」"),
                       (["calib"], "缺少必填参数"), (["status", "--bogus"], "不认识的参数")):
        try:
            teleopctl.main(argv)
            assert False, argv
        except SystemExit as e:
            assert e.code == 2
        err = capsys.readouterr().err
        assert want in err and "用法：" in err and "error:" not in err


def test_roban_commands_isolation_and_emergency_d(tmp_path, monkeypatch, capsys):
    """Roban 2.2 integration: --print preview, stream roban, strict G1<->Roban isolation, and Roban-aware `g1ctl d`."""
    monkeypatch.setattr(gl, "RUN", tmp_path)
    monkeypatch.setattr(gl, "start", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not start")))
    monkeypatch.setattr(gl, "running", lambda name: False)

    # 1. `g1ctl roban --print` shows both workstation UDP stream & onboard SSH --interactive relay
    assert g1ctl.main(["roban", "--mode", "heft", "--print"]) == 0
    out_h = capsys.readouterr().out
    assert "--route roban" in out_h and "udp://192.168.50.27:28766" in out_h and "--live-preview" in out_h
    assert "lab@192.168.50.27" in out_h and "--mode heft" in out_h and "--interactive" in out_h

    assert g1ctl.main(["roban", "--mode", "arm", "--target", "roban", "--print"]) == 0
    out_a = capsys.readouterr().out
    assert "udp://192.168.50.211:28766" in out_a and "lab@192.168.50.211" in out_a and "--mode arm" in out_a

    assert g1ctl.main(["roban", "--mode", "decoupled", "--print"]) == 0
    out_d = capsys.readouterr().out
    assert "--route roban" in out_d and "udp://192.168.50.27:28766" in out_d
    assert "--mode decoupled" in out_d and "--vel-topic /rt/cmd_vel" in out_d and "--imu-topic /rt/imu_state" in out_d
    assert "--heading-mode auto" in out_d and "--interactive" in out_d
    assert gl.roban_mode_cfg("4")["mode"] == "decoupled"
    assert gl.roban_mode_cfg("amp-walk")["mode"] == "decoupled"

    assert g1ctl.main(["roban", "--mode", "stand-test", "--print"]) == 0
    out_s = capsys.readouterr().out
    assert "run_roban_heft_bridge --stand-test --loop --udp-to 192.168.50.27:28766" in out_s

    assert g1ctl.main(["roban", "--ctl", "list", "--print"]) == 0
    assert "--ctl list" in capsys.readouterr().out

    assert g1ctl.main(["stream", "roban", "--print"]) == 0
    assert "--route roban" in capsys.readouterr().out

    # 2. Isolation: G1 controller refuses running Roban stream; Roban relay refuses running G1 stream
    (tmp_path / "stream_paths.json").write_text(
        '{"run_name": "live_roban_x", "route": "roban", "robot_kind": "roban", "target": "roban2", '
        '"roban_mode": "heft", "bus": "udp://192.168.50.27:28766"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(gl, "running", lambda name: name == "stream")
    assert g1ctl.main(["ctrl", "--ground", "--route", "auto", "--print"]) == 1
    assert "Roban" in capsys.readouterr().err

    (tmp_path / "stream_paths.json").write_text(
        '{"run_name": "live_g1_x", "route": "default", "retargeter": "gmr", "smpl_stream": false}',
        encoding="utf-8",
    )
    ok_rb, info_rb = gl.dispatch_action("roban_ctrl_start", {"target": "roban2", "mode": "heft"})
    assert not ok_rb and "不匹配" in info_rb["error"]

    # 3. Roban-aware `g1ctl d` checks SAFE_STOP / SAFE-RESTORE and warns with Roban stop hint on timeout
    (tmp_path / "ctrl_paths.json").write_text(
        '{"robot_kind": "roban", "target": "roban2", "mode": "heft"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(gl, "tmux_bin", lambda: "/usr/bin/tmux")
    monkeypatch.setattr(gl, "running", lambda name: name == "ctrl")
    sent = []
    interrupted = []
    monkeypatch.setattr(gl, "send", lambda name, key: sent.append((name, key)) or True)
    monkeypatch.setattr(gl, "interrupt", lambda name: interrupted.append(name) or True)
    monkeypatch.setattr(gl, "current_run_text", lambda name, n=0: "[roban_wifi_relay] phase SAFE_STOP\n")
    assert g1ctl.main(["d"]) == 0 and "Roban 中继已安全退回" in capsys.readouterr().out
    assert sent[-1] == ("ctrl", "d")

    monkeypatch.setattr(gl, "current_run_text", lambda name, n=0: "[roban_wifi_relay] phase TRACK\n")
    monkeypatch.setattr(g1ctl.time, "sleep", lambda s: None)
    # Fast-forward time loop cleanly
    ticks = iter([0.0, 0.5, 4.0])
    monkeypatch.setattr(g1ctl.time, "time", lambda: next(ticks, 10.0))
    assert g1ctl.main(["d"]) == 1 and "手柄 X" in capsys.readouterr().err
    assert interrupted == ["ctrl"]


def test_g1_home_and_decoupled_cli_commands_and_completion_sync(tmp_path, monkeypatch, capsys):
    """G1 auto-homing (`teleopctl home`) and G1 decoupled (`teleopctl ctrl --decoupled` / `g1 decoupled`) CLI paths."""
    monkeypatch.setattr(gl, "RUN", tmp_path)
    monkeypatch.setattr(gl, "start", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not start")))
    monkeypatch.setattr(gl, "running", lambda name: False)

    # 1. `teleopctl home --print` (stance, ai, wifi)
    assert teleopctl.main(["home", "--print"]) == 0
    out_h = capsys.readouterr().out
    assert "g1_teleop.tools.g1_home" in out_h and "--mode stance" in out_h and "G1T_HARDWARE=1" in out_h

    assert teleopctl.main(["home", "--mode", "ai", "--no-stand-up", "--print"]) == 0
    out_ai = capsys.readouterr().out
    assert "--mode ai" in out_ai and "--no-stand-up" in out_ai

    assert teleopctl.main(["home", "--link", "wifi", "--print"]) == 0
    out_hw = capsys.readouterr().out
    assert "ssh -tt" in out_hw and "--target onboard" in out_hw

    # Non-TTY `teleopctl home` requires --yes confirmation
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert teleopctl.main(["home"]) == 1 and "没有确认" in capsys.readouterr().err

    # 2. `teleopctl ctrl --decoupled` requires vision stream unless --sim; prints run_g1_decoupled command
    assert teleopctl.main(["ctrl", "--decoupled", "--print"]) == 1
    assert "视觉推流" in capsys.readouterr().err

    assert teleopctl.main(["ctrl", "--decoupled", "--sim", "--track-waist-yaw", "--heading-mode", "yaw_rate", "--print"]) == 0
    out_d = capsys.readouterr().out
    assert "g1_teleop.tools.run_g1_decoupled" in out_d and "--track-waist-yaw" in out_d and "--heading-mode yaw_rate" in out_d

    monkeypatch.setattr(gl, "running", lambda name: name == "stream")
    assert teleopctl.main(["ctrl", "--route", "decoupled", "--print"]) == 0
    assert "g1_teleop.tools.run_g1_decoupled" in capsys.readouterr().out

    # 3. `teleopctl routes` lists decoupled auxiliary mode alongside 0..3
    assert teleopctl.main(["routes"]) == 0
    out_rt = capsys.readouterr().out
    assert "上下身解耦" in out_rt and "teleopctl g1 decoupled" in out_rt

    # 4. `teleopctl d` recognizes G1 decoupled `phase SAFE_STOP`
    (tmp_path / "ctrl_paths.json").write_text('{"g1_mode": "decoupled"}', encoding="utf-8")
    monkeypatch.setattr(gl, "tmux_bin", lambda: "/usr/bin/tmux")
    monkeypatch.setattr(gl, "running", lambda name: name == "ctrl")
    sent = []
    monkeypatch.setattr(gl, "send", lambda name, key: sent.append((name, key)) or True)
    monkeypatch.setattr(gl, "current_run_text", lambda name, n=0: "[g1_decoupled] phase SAFE_STOP (from TRACK)\n")
    assert teleopctl.main(["d"]) == 0 and "G1 解耦控制器已停走并释放双臂" in capsys.readouterr().out
    assert sent[-1] == ("ctrl", "d")

    # 5. Embedded BASH_COMPLETION stays strictly in sync with scripts/teleopctl_completion.bash
    disk = (gl.ROOT / "scripts" / "teleopctl_completion.bash").read_text(encoding="utf-8").strip()
    assert teleopctl.BASH_COMPLETION.strip() == disk

