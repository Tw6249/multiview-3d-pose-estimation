"""Unit tests for scripts/g1_launcher.py (command builders, guards, parsers) and the read-only web monitor."""
from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import urllib.error
import urllib.request

import pytest

from scripts import g1_launcher as gl
from scripts import g1_web_console as gw


def test_policy_adaptation_summary_reads_all_policies():
    t2 = gl.load_policy_adaptation_summary("twist2")
    yh = gl.load_policy_adaptation_summary("yahmp")
    t1 = gl.load_policy_adaptation_summary("twist")

    assert t2 is not None and t2["max_tracking_error_rad"] == 1.2 and t2["plant_variant"] == "twist"
    assert yh is not None and yh["max_tracking_error_rad"] == 2.2 and yh["joint_vel_scale"] == 0.3
    assert yh["max_target_rate_rad_s"] == 36.0 and yh["plant_variant"] == "wrist_implicit_damping"
    assert t1 is not None and t1["max_tracking_error_rad"] == 1.2 and t1["plant_variant"] == "wrist_implicit_damping"
    assert gl.load_policy_adaptation_summary("nonexistent") is None


def test_build_robot_controller_cmd_modes():
    stats = Path("/tmp/stats.json")
    log = Path("/tmp/log.jsonl")

    cmd_hang = gl.build_robot_controller_cmd(
        policy="yahmp", hang=True, sim=False, release_mode=True,
        duration_s=90.0, alignment_mode="ignore_arms", bus_active=True,
        stats_out=stats, log_out=log,
    )
    assert "--target" in cmd_hang and cmd_hang[cmd_hang.index("--target") + 1] == "robot"
    assert "--stage" in cmd_hang and cmd_hang[cmd_hang.index("--stage") + 1] == "hang"
    assert "--control" in cmd_hang and cmd_hang[cmd_hang.index("--control") + 1] == "pd_reference"
    assert "--release-mode" in cmd_hang
    assert "--ignore-arm-alignment" in cmd_hang
    assert "--duration-s" in cmd_hang and cmd_hang[cmd_hang.index("--duration-s") + 1] == "90"

    cmd_ground_sim = gl.build_robot_controller_cmd(
        policy="yahmp", hang=False, sim=True, release_mode=True,
        duration_s=0.0, alignment_mode="none", bus_active=False,
        stats_out=stats, log_out=log,
    )
    assert cmd_ground_sim[cmd_ground_sim.index("--target") + 1] == "sim"
    assert cmd_ground_sim[cmd_ground_sim.index("--stage") + 1] == "ground"
    assert cmd_ground_sim[cmd_ground_sim.index("--control") + 1] == "policy"
    assert cmd_ground_sim[cmd_ground_sim.index("--policy") + 1] == "yahmp"
    assert cmd_ground_sim[cmd_ground_sim.index("--bus") + 1] == "none"
    assert "--release-mode" not in cmd_ground_sim
    assert "--duration-s" not in cmd_ground_sim
    assert "--no-alignment" in cmd_ground_sim


def test_build_sim_eval_cmd_and_stream_parser(tmp_path):
    v2p = gl.build_sim_eval_cmd(
        kind="v2p", policy="yahmp", vision_run="seq2_upright_v8", with_video=True, v2p_run_name="ui_test"
    )
    assert str(gl.VIS_PY) == v2p[0]
    assert "g1_teleop.tools.vision_to_physics" in v2p
    assert "--run" in v2p and v2p[v2p.index("--run") + 1] == "seq2_upright_v8"
    assert "--policy" in v2p and v2p[v2p.index("--policy") + 1] == "yahmp"
    assert "--video" in v2p

    bench = gl.build_sim_eval_cmd(
        kind="bench", policy="yahmp", bench_preset="seq2", bench_mode="both", bench_out=tmp_path / "b.json"
    )
    assert "g1_teleop.tools.walking_benchmark" in bench
    assert "--episodes" in bench and "seq2_up" in bench and "seq2_sp" in bench

    log_txt = (
        "frame 30 seq 10: OK -> calibrating; perception 5.0 ms\n"
        "frame 60 seq 40: OK -> tracking; perception 5.1 ms\n"
        "frame 90 seq 70: OK -> no_valid_reference; perception 5.2 ms\n"
        "frame 120 seq 100: OK -> tracking; perception 5.0 ms\n"
    )
    status, frac = gl.parse_stream_tracking_status(log_txt)
    assert status == "tracking"
    assert frac == 0.5

    (tmp_path / "seq2_upright_v8").mkdir()
    (tmp_path / "seq2_upright_v8" / "log.npz").write_bytes(b"")
    (tmp_path / "other_run").mkdir()
    (tmp_path / "other_run" / "log.npz").write_bytes(b"")
    (tmp_path / "_tests").mkdir()
    (tmp_path / "_tests" / "log.npz").write_bytes(b"")
    runs = gl.list_vision_runs(tmp_path)
    assert runs[0] == "seq2_upright_v8"
    assert "other_run" in runs
    assert "_tests" not in runs


def test_ensure_display_env_probes_and_preserves(tmp_path):
    x11 = tmp_path / "x11"
    x11.mkdir()
    (x11 / "X2").write_text("")
    (x11 / "X1").write_text("")
    xauth = tmp_path / "Xauthority"
    xauth.write_text("cookie")

    env: dict[str, str] = {}
    gl.ensure_display_env(env, x11_dir=x11, xauth_paths=(tmp_path / "missing", xauth))
    assert env["DISPLAY"] == ":1"
    assert env["XAUTHORITY"] == str(xauth)

    explicit = {"DISPLAY": ":5", "XAUTHORITY": "/custom/auth"}
    gl.ensure_display_env(explicit, x11_dir=x11, xauth_paths=(xauth,))
    assert explicit == {"DISPLAY": ":5", "XAUTHORITY": "/custom/auth"}

    wayland = {"WAYLAND_DISPLAY": "wayland-0"}
    gl.ensure_display_env(wayland, x11_dir=x11, xauth_paths=(tmp_path / "missing",))
    assert wayland == {"WAYLAND_DISPLAY": "wayland-0"}

    empty_x11 = tmp_path / "empty_x11"
    empty_x11.mkdir()
    headless: dict[str, str] = {}
    gl.ensure_display_env(headless, x11_dir=empty_x11, xauth_paths=(tmp_path / "missing",))
    assert "DISPLAY" not in headless and "XAUTHORITY" not in headless


def test_video_listing_and_safe_path_resolution(tmp_path):
    (tmp_path / "demo.mp4").write_bytes(b"mp4")
    (tmp_path / "secret.txt").write_text("no")
    cl = tmp_path / "outputs" / "g1_teleop" / "closed_loop" / "run_a"
    cl.mkdir(parents=True)
    (cl / "physics.mp4").write_bytes(b"physics")

    outside = tmp_path.parent / "outside.mp4"
    outside.write_bytes(b"x")
    try:
        items = gl.list_playable_videos(root=tmp_path)
        rels = {item["rel_path"] for item in items}
        assert rels == {"demo.mp4", "outputs/g1_teleop/closed_loop/run_a/physics.mp4"}

        assert gl.resolve_safe_video_path("demo.mp4", root=tmp_path) == (tmp_path / "demo.mp4").resolve()
        assert gl.resolve_safe_video_path("secret.txt", root=tmp_path) is None
        assert gl.resolve_safe_video_path("../outside.mp4", root=tmp_path) is None
        assert gl.resolve_safe_video_path("/etc/passwd", root=tmp_path) is None
    finally:
        outside.unlink(missing_ok=True)


def test_dispatch_action_guards(monkeypatch):
    monkeypatch.setattr(gl, "running", lambda name: False)
    ok, res = gl.dispatch_action("ctrl_start", {"sim": False, "hang": True, "policy": "sonic_p025"})
    assert not ok and "视觉推流" in res["error"]

    ok_key, res_key = gl.dispatch_action("ctrl_key", {"key": "invalid"})
    assert not ok_key and "不支持" in res_key["error"]

    ok_unk, res_unk = gl.dispatch_action("no_such_action", {})
    assert not ok_unk and "未知动作" in res_unk["error"]


def test_web_console_http_and_video_range(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    assert gw.parse_byte_range("bytes=0-99", 500) == (0, 99)
    assert gw.parse_byte_range("bytes=100-", 500) == (100, 499)
    assert gw.parse_byte_range("bytes=-50", 500) == (450, 499)
    assert gw.parse_byte_range("bytes=600-700", 500) is None

    # Create a tiny real mp4v video inside tmp_path and verify WebM VP8 transcoding + HTTP Range serving
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    src_mp4 = fake_root / "tiny.mp4"
    writer = cv2.VideoWriter(str(src_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    assert writer.isOpened()
    for i in range(4):
        frame = np.full((48, 64, 3), i * 40, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    cache_dir = tmp_path / "cache"
    webm1 = gw.ensure_browser_video(src_mp4, cache_dir=cache_dir)
    assert webm1.is_file() and webm1.suffix == ".webm" and webm1.stat().st_size > 0
    # Second call hits cache without error
    assert gw.ensure_browser_video(src_mp4, cache_dir=cache_dir) == webm1

    orig_resolve = gl.resolve_safe_video_path
    monkeypatch.setattr(gl, "RUN", tmp_path / "run")
    monkeypatch.setattr(gl, "running", lambda name: False)
    monkeypatch.setattr(gl, "resolve_safe_video_path", lambda rel: orig_resolve(rel, root=fake_root))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), gw.make_handler(video_cache_dir=cache_dir))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            assert r.status == 200 and "G1 监控" in r.read().decode("utf-8")

        with urllib.request.urlopen(f"{base}/api/state?log=ctrl", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
            assert {"tasks", "stop_hint", "tmux", "ctrl", "videos", "routes"} <= set(st) and "L2+B" in st["stop_hint"]
            assert [x["id"] for x in st["routes"]] == ["default", "r1", "r2", "r3"]
            assert "bus_display" in st["vision"]
            assert set(st["tasks"]) == set(gl.NAMES)

        with urllib.request.urlopen(f"{base}/api/health", timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["read_only"] is True

        req = urllib.request.Request(f"{base}/api/video?path=tiny.mp4", headers={"Range": "bytes=0-63"})
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.status == 206
            assert r.headers.get("Content-Type") == "video/webm"
            assert len(r.read()) == 64

        try:
            urllib.request.urlopen(f"{base}/api/video?path=../etc/passwd", timeout=5)
            assert False, "expected HTTP 404"
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_web_monitor_is_read_only(tmp_path, monkeypatch):
    """2026-11-16: no request to the web page may start, stop or type into a task."""
    calls = []
    for fn in ("start", "send", "interrupt", "dispatch_action"):
        monkeypatch.setattr(gl, fn, lambda *a, _fn=fn, **k: calls.append(_fn))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), gw.make_handler(video_cache_dir=tmp_path / "cache"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        for method in ("POST", "PUT", "DELETE"):
            for path in ("/api/action", "/api/state", "/"):
                req = urllib.request.Request(f"{base}{path}", data=b'{"action": "ctrl_key", "key": "d"}',
                                             headers={"Content-Type": "application/json"}, method=method)
                try:
                    urllib.request.urlopen(req, timeout=5)
                    assert False, "expected HTTP 405"
                except urllib.error.HTTPError as e:
                    assert e.code == 405 and "teleopctl" in json.loads(e.read().decode("utf-8"))["error"]
        with urllib.request.urlopen(f"{base}/api/state?log=ctrl", timeout=5) as r:
            assert r.status == 200
    finally:
        srv.shutdown()
        srv.server_close()
    assert calls == []
    page = gw.HTML_PAGE
    assert "/api/action" not in page and "POST" not in page and "sendEmergencyD" not in page
    assert "L2+B" in page and "teleopctl d" in page


def test_bind_web_server_keeps_its_port(tmp_path):
    """No silent port change: a foreign holder is an error; an old instance of this monitor is replaced."""
    import socket
    import subprocess
    import sys

    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy = blocker.getsockname()[1]
    pid_file = tmp_path / "web.pid"
    try:
        try:
            gw.bind_web_server("127.0.0.1", busy, pid_file=pid_file, video_cache_dir=tmp_path / "c")
            assert False, "expected OSError"
        except OSError as e:
            assert str(busy) in e.strerror and "ss -ltnp" in e.strerror
        pid_file.write_text(f"{os.getpid() + 999999} {busy}\n")          # stale record of a dead pid: still refused
        try:
            gw.bind_web_server("127.0.0.1", busy, pid_file=pid_file, video_cache_dir=tmp_path / "c")
            assert False, "expected OSError"
        except OSError:
            pass
    finally:
        blocker.close()

    # an old monitor (command line contains g1_web_console) holding the port is stopped and replaced
    holder = ("import socket, sys, time; s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1);"
              " s.bind(('127.0.0.1', 0)); s.listen(1); print(s.getsockname()[1], flush=True); time.sleep(60)")
    old = subprocess.Popen([sys.executable, "-c", holder, "g1_web_console"], stdout=subprocess.PIPE, text=True)
    srv = None
    try:
        port = int(old.stdout.readline())
        pid_file.write_text(f"{old.pid} {port}\n")
        srv, stopped = gw.bind_web_server("127.0.0.1", port, pid_file=pid_file, video_cache_dir=tmp_path / "c")
        assert stopped == old.pid and srv.server_address[1] == port
        assert old.wait(timeout=5) != 0
    finally:
        if srv is not None:
            srv.server_close()
        if old.poll() is None:
            old.kill()


def test_live_view_endpoints_and_staleness(tmp_path, monkeypatch):
    jpg = tmp_path / "vision_live.jpg"
    monkeypatch.setattr(gl, "LIVE_JPG", jpg)
    assert gl.live_view_info()["exists"] is False
    jpg.write_bytes(b"\xff\xd8fakejpeg\xff\xd9")
    now = jpg.stat().st_mtime
    fresh = gl.live_view_info(now=now + 0.2)
    assert fresh["exists"] and not fresh["stale"] and abs(fresh["age_s"] - 0.2) < 1e-6
    assert gl.live_view_info(now=now + gl.LIVE_STALE_S + 1.0)["stale"] is True

    srv = ThreadingHTTPServer(("127.0.0.1", 0), gw.make_handler(video_cache_dir=tmp_path / "cache"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/api/live.jpg", timeout=5) as r:
            assert r.status == 200 and r.headers.get("Content-Type") == "image/jpeg"
            assert r.headers.get("Cache-Control") == "no-store" and r.read() == jpg.read_bytes()
        with urllib.request.urlopen(f"{base}/live", timeout=5) as r:
            assert r.status == 200 and "/api/live.jpg" in r.read().decode("utf-8")
        with urllib.request.urlopen(f"{base}/api/state?log=stream", timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["live_view"]["exists"] is True
        jpg.unlink()
        try:
            urllib.request.urlopen(f"{base}/api/live.jpg", timeout=5)
            assert False, "expected HTTP 404"
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_console_has_no_clash_action_and_validates_bench_mode():
    ok, res = gl.dispatch_action("quit_clash", {})
    assert not ok and "未知动作" in res["error"]
    assert "clash" not in gw.HTML_PAGE.lower()
    ok, res = gl.dispatch_action("sim_bench_start", {"mode": "vel"})
    assert not ok and "未知评测模式" in res["error"]


def test_stream_and_preview_commands_request_live_preview(tmp_path, monkeypatch):
    started = {}
    monkeypatch.setattr(gl, "RUN", tmp_path)                 # never touch the real outputs/launcher state files
    monkeypatch.setattr(gl, "VISION_OUT_DIR", tmp_path / "vision")
    monkeypatch.setattr(gl, "start", lambda name, cmd, hardware=False: started.__setitem__(name, cmd))
    monkeypatch.setattr(gl, "running", lambda name: False)
    assert gl.dispatch_action("stream_start", {})[0]
    assert gl.dispatch_action("preview_start", {"record_raw": False})[0]
    for name in ("stream", "preview"):
        cmd = [str(c) for c in started[name]]
        assert cmd[cmd.index("--live-preview") + 1] == str(gl.LIVE_JPG)
        assert cmd[cmd.index("--fps") + 1] == "50"
        assert cmd[cmd.index("--backend") + 1] == "3A"


def _fake_calib_session(root, counts, serials=("DB3104127", "DB3104131")):
    for phase, n in counts.items():
        for k in range(n):
            d = root / phase / f"{k:04d}"
            d.mkdir(parents=True)
            det = [True, k % 2 == 0] if phase == "intrinsics" else [True, True]
            (d / "meta.json").write_text(json.dumps({"serials": list(serials), "detected": det}), encoding="utf-8")


def test_calib_session_progress_and_solve_guards(tmp_path, monkeypatch):
    monkeypatch.setattr(gl, "CALIB_DATA", tmp_path)
    monkeypatch.setattr(gl, "RUN", tmp_path / "run")
    started = {}
    monkeypatch.setattr(gl, "start", lambda name, cmd, hardware=False: started.__setitem__(name, (cmd, hardware)))
    monkeypatch.setattr(gl, "running", lambda name: False)
    sug = gl.calib_suggested()

    assert gl.calib_session_progress("../etc") is None
    empty = gl.calib_session_progress("none_yet")
    assert empty["exists"] is False and not empty["can_solve"]

    _fake_calib_session(tmp_path / "s1", {"intrinsics": 4, "extrinsics": 2})
    prog = gl.calib_session_progress("s1")
    assert prog["phases"]["intrinsics"]["per_camera"] == {"DB3104127": 4, "DB3104131": 2}
    assert prog["phases"]["extrinsics"]["bundles"] == 2 and prog["phases"]["floor"]["bundles"] == 0
    assert not prog["can_solve"] and not prog["ready_to_solve"]
    ok, res = gl.dispatch_action("calib_solve", {"session": "s1", "square_mm": "45", "thickness_mm": "3"})
    assert not ok and "地面" in res["error"] and "calib_solve" not in started

    _fake_calib_session(tmp_path / "s1", {"floor": 1})
    assert gl.calib_session_progress("s1")["can_solve"]
    ok, res = gl.dispatch_action("calib_solve", {"session": "s1", "square_mm": "", "thickness_mm": "3"})
    assert not ok and "mm" in res["error"]
    ok, res = gl.dispatch_action("calib_solve", {"session": "s1", "square_mm": "4500", "thickness_mm": "3"})
    assert not ok
    ok, res = gl.dispatch_action("calib_solve", {"session": "s1", "square_mm": "44.8", "thickness_mm": "3"})
    assert ok and res["log_name"] == "calib_solve"
    cmd, hw = started["calib_solve"]
    assert not hw and "g1_teleop.tools.calibrate_rig" in cmd
    assert cmd[cmd.index("--session") + 1] == str(tmp_path / "s1") and cmd[cmd.index("--square-mm") + 1] == "44.8"

    big = {"intrinsics": 2 * sug["intrinsics"], "floor": sug["floor"]}
    _fake_calib_session(tmp_path / "s2", big)
    four = ["A", "B", "C", "D"]                       # extrinsics: a closed loop A-B-C-D-A at the pair target
    k = 0
    for a, b in (("A", "B"), ("B", "C"), ("C", "D"), ("A", "D")):
        for _ in range(gl.calib_pair_target()):
            d = tmp_path / "s2" / "extrinsics" / f"{k:04d}"
            d.mkdir(parents=True)
            (d / "meta.json").write_text(json.dumps({"serials": four, "detected": [x in (a, b) for x in four]}),
                                         encoding="utf-8")
            k += 1
    prog2 = gl.calib_session_progress("s2")
    assert prog2["extrinsics_pairs"]["ready"] and prog2["ready_to_solve"]


def test_calib_start_validates_and_requests_live_view(tmp_path, monkeypatch):
    monkeypatch.setattr(gl, "RUN", tmp_path)
    started = {}
    monkeypatch.setattr(gl, "start", lambda name, cmd, hardware=False: started.__setitem__(name, (cmd, hardware)))
    monkeypatch.setattr(gl, "running", lambda name: False)
    assert not gl.dispatch_action("calib_start", {"session": "a b", "phase": "intrinsics"})[0]
    assert not gl.dispatch_action("calib_start", {"session": "s", "phase": "nope"})[0]
    assert gl.dispatch_action("calib_start", {"session": "s", "phase": "intrinsics"})[0]
    cmd, hw = started["calib"]
    assert hw and cmd[cmd.index("--live-jpg") + 1] == str(gl.LIVE_JPG) and "--no-window" in cmd
    assert [k for k, _ in gl.CALIB_PHASES][:3] == ["intrinsics", "extrinsics", "floor"]
    assert set(gl.CALIB_GUIDE) == {k for k, _ in gl.CALIB_PHASES}


def test_parse_calib_report(tmp_path, monkeypatch):
    monkeypatch.setattr(gl, "CALIB_OUT", tmp_path)
    assert gl.parse_calib_report("missing") is None
    d = tmp_path / "s1"
    d.mkdir()
    rep = {"gates": {"results": [{"gate": "camera_bundle_rmse_px", "camera": "A", "value": 0.3, "limit": 0.8,
                                  "passed": True},
                                 {"gate": "floor_z_abs_err_mm_max", "value": 4.0, "limit": 3.0, "passed": False}]},
           "failures": ["floor_z_abs_err_mm_max"], "recapture": {"worst_views": [{"bundle": "floor/0000"}]},
           "coverage": {"full_body_cameras_at_target": 3}}
    (d / "calibration_report.json").write_text(json.dumps(rep), encoding="utf-8")
    r = gl.parse_calib_report("s1")
    assert r["passed"] is False and len(r["gates"]) == 2 and r["full_body_cameras_at_target"] == 3
    assert r["worst_views"][0]["bundle"] == "floor/0000" and r["rig_written"] is False
    st = gl.get_console_state(log_name="calib", calib_session="s1")
    assert "calib_guide" in st and st["calib"]["session"]["session"] == "s1"


def test_limp_action_runs_zero_gain_with_release(tmp_path, monkeypatch):
    monkeypatch.setattr(gl, "RUN", tmp_path)
    started = {}
    monkeypatch.setattr(gl, "start", lambda name, cmd, hardware=False: started.__setitem__(name, (cmd, hardware)))
    monkeypatch.setattr(gl, "running", lambda name: False)
    ok, res = gl.dispatch_action("ctrl_limp", {})
    assert ok and res["log_name"] == "ctrl"
    cmd, hw = started["ctrl"]
    assert hw and cmd[cmd.index("--target") + 1] == "robot" and cmd[cmd.index("--stage") + 1] == "zero_gain"
    assert "--release-mode" in cmd and cmd[cmd.index("--bus") + 1] == "none" and "--duration-s" not in cmd
    monkeypatch.setattr(gl, "running", lambda name: name == "ctrl")
    assert not gl.dispatch_action("ctrl_limp", {})[0]


def test_console_pair_status_matches_capture_tool(tmp_path, monkeypatch):
    cc = __import__("pytest").importorskip("g1_teleop.tools.calib_capture")
    serials = ["S127", "S131", "S143", "S150"]
    for counts in ({"S143-S150": 25, "S127-S131": 19, "S131-S143": 11, "S127-S150": 3},
                   {"S127-S131": 8, "S131-S143": 8, "S143-S150": 8, "S127-S150": 8}, {}):
        a, b = gl.calib_pair_status(serials, counts, 8), cc.pair_status(serials, counts, 8)
        assert a["ready"] == b["ready"] and a["todo"] == b["todo"]
    monkeypatch.setattr(gl, "CALIB_DATA", tmp_path)
    for k, det in enumerate([[True, True, False, False]] * 3 + [[False, True, True, False]]):
        d = tmp_path / "s" / "extrinsics" / f"{k:04d}"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"serials": serials, "detected": det}), encoding="utf-8")
    prog = gl.calib_session_progress("s")
    assert prog["phases"]["extrinsics"]["pairs"] == {"S127-S131": 3, "S131-S143": 1}
    assert prog["extrinsics_pairs"] is not None and not prog["extrinsics_pairs"]["ready"]


def test_ctrl_deadline_countdown_from_the_controller_log():
    txt = "[run_robot] phase RAMP\n[run_robot] timer started: safe stop at wall 1000.0 (--duration-s 90, counted ...)\n"
    assert gl.ctrl_deadline_left_s(txt, now=940.0) == 60.0
    assert gl.ctrl_deadline_left_s("[run_robot] phase RAMP\n", now=940.0) is None


def test_ctrl_start_has_no_timer_unless_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(gl, "RUN", tmp_path)
    started = {}
    monkeypatch.setattr(gl, "start", lambda name, cmd, hardware=False: started.__setitem__(name, [str(c) for c in cmd]))
    monkeypatch.setattr(gl, "running", lambda name: name == "stream")
    assert gl.dispatch_action("ctrl_start", {"sim": False, "hang": True, "policy": "sonic_p025"})[0]
    assert "--duration-s" not in started["ctrl"]
    monkeypatch.setattr(gl, "running", lambda name: name == "stream")
    assert gl.dispatch_action("ctrl_start", {"sim": False, "hang": True, "policy": "sonic_p025",
                                                     "duration_s": 300})[0]
    assert started["ctrl"][started["ctrl"].index("--duration-s") + 1] == "300"


def test_sonic_preview_choices_map_to_run_robot_and_sim_eval(tmp_path, monkeypatch):
    assert {"sonic_lowlat_p00", "sonic_lowlat_p018", "sonic_p025", "sonic_p05", "sonic_p10"} <= set(gl.POLICY_CHOICES)
    assert gl.resolve_policy_choice("sonic_lowlat_p00") == ("sonic_lowlat", 0.0)
    assert gl.resolve_policy_choice("sonic_lowlat_p018") == ("sonic_lowlat", 0.18)
    assert gl.resolve_policy_choice("sonic_p025") == ("sonic", 0.25)
    assert gl.resolve_policy_choice("sonic_p05") == ("sonic", 0.5)
    assert gl.resolve_policy_choice("sonic_p10") == ("sonic", 1.0)
    assert gl.DEFAULT_POLICY_CHOICE == "sonic_p025" and gl.POLICY_CHOICES[0] == "sonic_p025"
    assert not {"twist2", "twist"} & set(gl.POLICY_CHOICES)                # 2026-11-17: offline baselines only
    with pytest.raises(ValueError):
        gl.resolve_policy_choice("twist2")

    meta = gl.load_policy_adaptation_summary("sonic_p025")
    assert meta is not None and meta["name"] == "sonic_v11" and meta["policy"] == "sonic"
    assert meta["preview_s"] == 0.25 and meta["max_tracking_error_rad"] == 2.2 and "SONIC" in meta["warning"]
    assert gl.load_policy_adaptation_summary("twist2")["preview_s"] is None
    assert gl.load_policy_adaptation_summary("twist2")["warning"] == ""

    kw = dict(hang=False, sim=True, release_mode=False, duration_s=0.0, alignment_mode="strict",
              bus_active=False, stats_out=tmp_path / "s.json", log_out=tmp_path / "l.jsonl")
    for choice, prev in (("sonic_p025", "0.25"), ("sonic_p05", "0.5"), ("sonic_p10", "1.0")):
        cmd = gl.build_robot_controller_cmd(policy=choice, **kw)
        assert cmd[0] == str(gl.ROBOT_GPU_PY)
        assert cmd[cmd.index("--policy") + 1] == "sonic"
        assert cmd[cmd.index("--preview-s") + 1] == prev
        assert cmd[cmd.index("--policy-backend") + 1] == "tensorrt"
        v2p = gl.build_sim_eval_cmd(kind="v2p", policy=choice, vision_run="r", v2p_run_name="n")
        bench = gl.build_sim_eval_cmd(kind="bench", policy=choice, bench_out=tmp_path / "b.json")
        for c in (v2p, bench):
            assert c[c.index("--policy") + 1] == "sonic" and c[c.index("--preview-s") + 1] == prev
    cmd_yh = gl.build_robot_controller_cmd(policy="yahmp", **kw)
    assert "--preview-s" not in cmd_yh and "--policy-backend" not in cmd_yh and cmd_yh[0] == str(gl.ROBOT_PY)
    assert gl.load_policy_adaptation_summary("sonic_p05")["backend"] == "tensorrt"

    monkeypatch.setattr(gl, "RUN", tmp_path)
    started = {}
    monkeypatch.setattr(gl, "start", lambda name, cmd, hardware=False: started.__setitem__(name, [str(c) for c in cmd]))
    monkeypatch.setattr(gl, "running", lambda name: name == "stream")
    monkeypatch.setattr(gl, "ROBOT_GPU_PY", tmp_path / "missing_python")
    ok, res = gl.dispatch_action("ctrl_start", {"sim": False, "hang": False, "policy": "sonic_p05"})
    assert not ok and "GPU" in res["error"] and "ctrl" not in started          # fail closed, nothing started
    fake_py = tmp_path / "python"
    fake_py.write_text("")
    monkeypatch.setattr(gl, "ROBOT_GPU_PY", fake_py)
    assert gl.dispatch_action("ctrl_start", {"sim": False, "hang": False, "policy": "sonic_p05"})[0]
    assert started["ctrl"][0] == str(fake_py)
    assert started["ctrl"][started["ctrl"].index("--preview-s") + 1] == "0.5"
    monkeypatch.setattr(gl, "running", lambda name: False)
    ok, res = gl.dispatch_action("ctrl_start", {"sim": True, "hang": False, "policy": "sonic"})
    assert not ok and "未知策略" in res["error"]
    ok, res = gl.dispatch_action("sim_bench_start", {"policy": "nope", "mode": "path"})
    assert not ok and "未知策略" in res["error"]


def test_ground_and_dry_run_commands_share_one_set_of_defaults(tmp_path, monkeypatch):
    """2026-11-17: g1ctl ctrl --ground and g1ctl go build the same ground command (the former single_terminal one)."""
    monkeypatch.setattr(gl, "RUN", tmp_path)
    started = {}
    monkeypatch.setattr(gl, "start", lambda name, cmd, hardware=False: started.__setitem__(name, [str(c) for c in cmd]))
    monkeypatch.setattr(gl, "running", lambda name: name == "stream")
    assert gl.dispatch_action("ctrl_start", {"sim": False, "hang": False, "policy": "sonic_p025"})[0]
    c = started["ctrl"]
    assert c[c.index("--stage") + 1] == "ground" and "--no-alignment" in c
    assert c[c.index("--stance-arm-handoff-s") + 1] == "0.8" and c[c.index("--preview-s") + 1] == "0.25"
    assert c[c.index("--bus") + 1] == "g1_teleop_reference"
    monkeypatch.setattr(gl, "running", lambda name: False)               # dry_run needs no vision stream
    assert gl.dispatch_action("ctrl_start", {"stage": "dry_run", "policy": "sonic_p025"})[0]
    d = started["ctrl"]
    assert d[d.index("--stage") + 1] == "dry_run" and d[d.index("--duration-s") + 1] == "5"
    assert d[d.index("--bus") + 1] == "none" and "--stance-arm-handoff-s" in d
    assert not gl.dispatch_action("ctrl_start", {"stage": "ground", "policy": "sonic_p025"})[0]   # ground needs it
    monkeypatch.setattr(gl, "running", lambda name: name == "stream")
    assert gl.dispatch_action("ctrl_start", {"hang": True, "policy": "sonic_p025"})[0]
    h = started["ctrl"]
    assert h[h.index("--stage") + 1] == "hang" and "--no-alignment" not in h and "--stance-arm-handoff-s" not in h
    assert not gl.dispatch_action("ctrl_start", {"stage": "walk", "policy": "sonic_p025"})[0]


def test_session_prechecks_parse_timedatectl_and_nvidia_smi(monkeypatch):
    import subprocess as sp

    def fake_run(out):
        return lambda argv, **kw: sp.CompletedProcess(argv, 0, stdout=out, stderr="")
    monkeypatch.setattr(gl.shutil, "which", lambda exe: f"/usr/bin/{exe}")
    monkeypatch.setattr(gl.subprocess, "run", fake_run("yes\n"))
    assert gl.ntp_active() is True
    monkeypatch.setattr(gl.subprocess, "run", fake_run("no\n"))
    assert gl.ntp_active() is False
    smi = (f"2467019, {gl.VIS_PY}, 750\n"
           "2469970, lg5e5lk8-dgp_v4_take015_retry-2026-11-17-03-43, 21822\n"
           "77, /usr/lib/xorg/Xorg, 120\n")
    monkeypatch.setattr(gl.subprocess, "run", fake_run(smi))
    assert gl.gpu_other_users() == [{"pid": 2469970, "name": "lg5e5lk8-dgp_v4_take015_retry-2026-11-17-03-43",
                                     "mib": 21822.0}]
    monkeypatch.setattr(gl.shutil, "which", lambda exe: None)
    assert gl.ntp_active() is None and gl.gpu_other_users() is None


def test_wifi_session_runs_robot_steps_on_the_onboard_computer_over_ssh(tmp_path, monkeypatch):
    """2026-11-18 g1ctl go --link wifi: robot commands become `ssh -tt <host> 'cd <dir> && exec env ... <py> ...'`
    with --target onboard, the onboard iface and the UDP subscriber bus; outputs are written remotely and copied back."""
    w = gl.wifi_cfg()
    ground = [str(gl.ROBOT_GPU_PY), "-m", "g1_teleop.tools.run_robot", "--target", "robot", "--stage", "ground",
              "--bus", "g1_teleop_reference", "--stats-out", str(tmp_path / "s.json"), "--log", str(tmp_path / "l.jsonl")]
    argv, fetch = gl.wifi_remote_cmd(ground, w)
    assert argv[:2] == ["ssh", "-tt"] and "BatchMode=yes" in argv and argv[-2] == w["ssh_host"]
    remote = argv[-1]
    assert remote.startswith('cd "$HOME"/g1_teleop_onboard && ') and "G1T_HARDWARE=1" in remote
    assert f"--target onboard" in remote and f"--iface {w['iface']}" in remote
    assert f"--bus udp://0.0.0.0:{w['udp_port']}" in remote and str(gl.ROBOT_GPU_PY) not in remote
    assert fetch == [("outputs/g1_robot/s.json", tmp_path / "s.json"), ("outputs/g1_robot/l.jsonl", tmp_path / "l.jsonl")]
    limp_argv, _ = gl.wifi_remote_cmd(gl.build_limp_cmd(stats_out=tmp_path / "a.json", log_out=tmp_path / "b.jsonl"), w)
    assert "--bus none" in limp_argv[-1] and "--release-mode" in limp_argv[-1]          # limp stays off the bus

    monkeypatch.setattr(gl, "RUN", tmp_path)
    started = {}
    monkeypatch.setattr(gl, "start", lambda name, cmd, hardware=False: started.__setitem__(name, [str(c) for c in cmd]))
    monkeypatch.setattr(gl, "running", lambda name: False)
    monkeypatch.setattr(gl, "_camera_busy_for", lambda me: None)
    assert gl.dispatch_action("stream_start", {"link": "wifi"})[0]
    s = started["stream"]
    assert s[s.index("--bus") + 1] == f"udp://{w['onboard_ip']}:{w['udp_port']}"
    monkeypatch.setattr(gl, "running", lambda name: name == "stream")
    monkeypatch.setattr(gl, "ROBOT_GPU_PY", tmp_path / "missing")                 # the local GPU runtime is not needed
    ok, info = gl.dispatch_action("ctrl_start", {"stage": "ground", "policy": "sonic_p10", "link": "wifi"})
    assert ok and started["ctrl"][0] == "ssh" and "--preview-s 1.0" in started["ctrl"][-1]
    assert [rel for rel, _ in info["fetch"]][0].startswith("outputs/g1_robot/real_ground_sonic_p10_stats_")
    ok, info = gl.dispatch_action("probe", {"link": "wifi"})
    assert ok and started["probe"][0] == "ssh" and info["fetch"][0][0] == "outputs/g1_robot/real_robot_probe.json"


def test_build_robot_controller_cmd_steady_preset():
    """ref_preset 'steady' (2026-11-20): passed as --ref-preset on policy stages, refused on hang and with SMPL."""
    kw = dict(sim=True, release_mode=False, duration_s=0.0, alignment_mode="none", bus_active=True,
              stats_out=Path("/tmp/stats.json"), log_out=Path("/tmp/log.jsonl"))
    cmd = gl.build_robot_controller_cmd(policy=gl.DEFAULT_POLICY_CHOICE, hang=False, ref_preset="steady", **kw)
    assert cmd[cmd.index("--ref-preset") + 1] == "steady"
    assert "--ref-preset" not in gl.build_robot_controller_cmd(policy=gl.DEFAULT_POLICY_CHOICE, hang=False, **kw)
    with pytest.raises(ValueError):
        gl.build_robot_controller_cmd(policy=gl.DEFAULT_POLICY_CHOICE, hang=True, ref_preset="steady", **kw)
    with pytest.raises(ValueError):
        gl.build_robot_controller_cmd(policy=gl.DEFAULT_POLICY_CHOICE, hang=False, ref_preset="steady",
                                      encoder_mode="smpl", **kw)


def test_roban_onboard_runtime_helpers(monkeypatch):
    """roban_runtime_cfg / roban_runtime_state / roban_runtime_process_status / roban_launch_runtime /
    roban_start_runtime parse JSON cleanly and build safe SSH BatchMode commands."""
    from types import SimpleNamespace

    rt = gl.roban_runtime_cfg("roban2")
    assert rt["tmux_session"] == "lejulab_runtime" and int(rt["robot_version_num"]) == 17
    assert rt["stand_controller"] == "amp"

    seen_cmds: list[list[str]] = []

    def _mk_run(rc: int, stdout: str, stderr: str = ""):
        def _run(cmd, **kw):
            seen_cmds.append([str(x) for x in cmd])
            return SimpleNamespace(returncode=rc, stdout=stdout, stderr=stderr)
        return _run

    # 1. roban_runtime_state parses trailing JSON even with DDS banner lines before it
    monkeypatch.setattr(
        gl.subprocess,
        "run",
        _mk_run(0, 'DDS init info\n{"reachable": true, "lifecycle_name": "Running", "current_controller": "amp"}\n'),
    )
    st = gl.roban_runtime_state("roban2")
    assert st["ok"] is True and st["reachable"] is True and st["current_controller"] == "amp"
    assert "--runtime-state" in seen_cmds[-1][-1] and "BatchMode=yes" in seen_cmds[-1]
    assert '"$HOME"/Lejulab_ARM' in seen_cmds[-1][-1]

    # Non-JSON / SSH error fails closed
    monkeypatch.setattr(gl.subprocess, "run", _mk_run(255, "", "ssh: connect refused"))
    st_bad = gl.roban_runtime_state("roban2")
    assert st_bad["ok"] is False and st_bad["reachable"] is False and "connect refused" in st_bad["error"]

    # 2. roban_runtime_process_status parses flags + log_tail + optional log_path/log_errors
    monkeypatch.setattr(
        gl.subprocess,
        "run",
        _mk_run(0, "SUDO_OK=1 ROUDI=1 TMUX_EX=1 HW=1 RL=1\n===TAIL===\nline1\nline2\n"),
    )
    ps = gl.roban_runtime_process_status("roban2")
    assert ps["ok"] and ps["sudo_ok"] and ps["roudi_running"] and ps["tmux_exists"] and ps["hw_running"] and ps["rl_running"]
    assert "line2" in ps["log_tail"] and ps["log_errors"] == "" and ps["log_path"] == ""

    monkeypatch.setattr(
        gl.subprocess,
        "run",
        _mk_run(
            0,
            "SUDO_OK=1 ROUDI=1 TMUX_EX=0 HW=0 RL=0 LOG_PATH=/tmp/lejulab_runtime_boot.log\n"
            "===TAIL===\n[launcher] All nodes stopped.\n"
            "===ERRORS===\nRUIWO [ERROR] Motor 0x01 Disable failed: 直流母线电流过流\n"
            "[HardwareNode] 电机不可用, 进入保护模式\n",
        ),
    )
    ps2 = gl.roban_runtime_process_status("roban2")
    assert ps2["ok"] and not ps2["tmux_exists"] and ps2["log_path"] == "/tmp/lejulab_runtime_boot.log"
    assert "All nodes stopped" in ps2["log_tail"]
    assert "直流母线电流过流" in ps2["log_errors"] and "保护模式" in ps2["log_errors"]
    assert "===ERRORS===" in seen_cmds[-1][-1] and "grep -a" in seen_cmds[-1][-1]

    # 3. roban_launch_runtime returns launched / already_running / cleaned ERR
    monkeypatch.setattr(gl.subprocess, "run", _mk_run(0, "OK:launched\n"))
    ok_l, msg_l = gl.roban_launch_runtime("roban2")
    assert ok_l is True and msg_l == "launched"
    assert "launch_real.sh" in seen_cmds[-1][-1] and "--auto-start" in seen_cmds[-1][-1] and "lejulab_runtime" in seen_cmds[-1][-1]
    assert 'ROOT="$HOME"/Lejulab_ARM' in seen_cmds[-1][-1] and 'CFG_FB="$HOME"/Lejulab_ARM/' in seen_cmds[-1][-1]

    monkeypatch.setattr(gl.subprocess, "run", _mk_run(1, "ERR:板载 iox-roudi 共享内存服务未运行\n"))
    ok_f, msg_f = gl.roban_launch_runtime("roban2")
    assert ok_f is False and "iox-roudi" in msg_f

    # 4. roban_start_runtime parses ok/already_running JSON
    monkeypatch.setattr(gl.subprocess, "run", _mk_run(0, '{"ok": true, "already_running": false, "message": "started"}\n'))
    ok_s, res_s = gl.roban_start_runtime("roban2")
    assert ok_s is True and res_s["message"] == "started" and "--start-runtime" in seen_cmds[-1][-1]

    monkeypatch.setattr(gl.subprocess, "run", _mk_run(1, '{"ok": false, "message": "expected WaitingForStart"}\n'))
    ok_sf, res_sf = gl.roban_start_runtime("roban2")
    assert ok_sf is False and "WaitingForStart" in res_sf["message"]
