"""scripts/g1_launcher.py task hosting on a real tmux server (replaces proc_host, 2026-11-16).

Checks: the task sees a TTY, typed lines and Ctrl+C reach it (also while the pane is in copy mode or has half-typed
input), the exit status and the full output are recorded, G1T_HARDWARE is set explicitly per task, a finished window
is replaced on restart, a running one is refused, and closing the window delivers SIGHUP to the task (run_robot turns
that into DAMPING, see g1_teleop/tests/test_robot_runner.py). Skipped when tmux is not installed.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

import pytest

from scripts import g1_launcher as gl

pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux not installed")

CHILD = r"""
import os, signal, sys, threading, time
print("tty", sys.stdin.isatty(), "hw", repr(os.environ.get("G1T_HARDWARE")), flush=True)
print("got", input("type something: "), flush=True)
def on_int(*_):
    print("SIG" + "INT-OK", flush=True); sys.exit(7)
def on_hup(*_):
    open(sys.argv[1], "w").write("hup"); sys.exit(9)
signal.signal(signal.SIGINT, on_int)
signal.signal(signal.SIGHUP, on_hup)
print("handlers", "ready", flush=True)
def reader():                       # like run_robot: keys on a thread, the main thread keeps running
    for line in sys.stdin:
        print("line", line.strip(), flush=True)
threading.Thread(target=reader, daemon=True).start()
while True:
    time.sleep(0.01)
"""


@pytest.fixture()
def tasks(tmp_path, monkeypatch):
    sock = f"g1test-{uuid.uuid4().hex[:8]}"                     # never the operator's real "g1" server
    monkeypatch.setattr(gl, "TMUX_SOCKET", sock)
    monkeypatch.setattr(gl, "RUN", tmp_path / "run")
    monkeypatch.setenv("G1T_HARDWARE", "1")                      # must NOT leak into non-hardware tasks
    yield tmp_path
    subprocess.run(["tmux", "-L", sock, "kill-server"], capture_output=True)


def wait_for(pred, timeout=10.0):
    t = time.time() + timeout
    while time.time() < t:
        if pred():
            return True
        time.sleep(0.05)
    return False


def log_text(name="t"):
    try:
        return (gl.RUN / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def test_tty_keys_ctrl_c_exit_code_and_log(tasks):
    gl.start("t", [sys.executable, "-u", "-c", CHILD, str(tasks / "hup")], hardware=False)
    assert gl.running("t")
    assert wait_for(lambda: "tty True" in log_text())
    assert "tty True hw '0'" in log_text()                          # TTY, and the inherited G1T_HARDWARE=1 overridden
    assert gl.send("t", "yes")
    assert wait_for(lambda: "got yes" in log_text())
    subprocess.run(["tmux", "-L", gl.TMUX_SOCKET, "send-keys", "-t", gl.task_target("t"), "-l", "zz"], check=True)
    subprocess.run(["tmux", "-L", gl.TMUX_SOCKET, "copy-mode", "-t", gl.task_target("t")], check=True)
    assert gl.send("t", "d")                                        # half-typed "zz" cleared, copy mode left
    assert wait_for(lambda: "line d" in log_text())
    assert "line zzd" not in log_text()
    with pytest.raises(RuntimeError):
        gl.start("t", [sys.executable, "-c", "pass"])               # still running: refused, nothing replaced
    assert gl.interrupt("t")
    assert wait_for(lambda: not gl.running("t"))
    st = gl.status("t")
    assert st["running"] is False and st["exit_code"] == 7 and st["window"] is True
    assert st["cmd"][0] == sys.executable and st["hardware"] is False
    txt = gl.current_run_text("t")
    assert txt.startswith("===== ") and " start: " in txt and "SIGINT-OK" in txt and "exit code 7" in txt
    assert not gl.send("t", "e") and not gl.interrupt("t")          # not running -> False

    gl.start("t", [sys.executable, "-c", "import os; print('second', os.environ['G1T_HARDWARE'])"], hardware=True)
    assert wait_for(lambda: not gl.running("t") and "exit code 0" in gl.current_run_text("t"))
    assert "second 1" in gl.current_run_text("t") and "SIGINT-OK" not in gl.current_run_text("t")
    assert gl.status("t")["exit_code"] == 0 and gl.status("t")["hardware"] is True


def test_closing_the_window_hangs_up_the_task(tasks):
    marker = tasks / "hup"
    gl.start("t", [sys.executable, "-u", "-c", CHILD, str(marker)])
    assert wait_for(lambda: "tty True" in log_text())
    assert gl.send("t", "yes") and wait_for(lambda: "handlers ready" in log_text())
    subprocess.run(["tmux", "-L", gl.TMUX_SOCKET, "kill-window", "-t", gl.task_target("t")], check=True)
    assert wait_for(lambda: marker.exists() and marker.read_text() == "hup")
    assert not gl.running("t") and gl.status("t")["window"] is False


def test_without_tmux_nothing_starts(tasks, monkeypatch):
    monkeypatch.setattr(gl, "tmux_bin", lambda: None)
    with pytest.raises(RuntimeError, match="tmux"):
        gl.start("t", [sys.executable, "-c", "pass"])
    assert gl.task_windows() == {} and not gl.running("t") and not gl.send("t", "d")
    st = gl.get_console_state(log_name="t")
    assert st["tmux"]["available"] is False and "tmux" in st["tmux"]["hint"]


def test_attach_argv_uses_the_dedicated_socket(monkeypatch):
    monkeypatch.delenv("TMUX", raising=False)
    argv = gl.attach_argv("ctrl")
    assert argv[1:3] == ["-L", gl.TMUX_SOCKET] and argv[3] == "attach-session" and argv[-1] == gl.task_target("ctrl")
    monkeypatch.setenv("TMUX", f"/tmp/tmux-{os.getuid()}/{gl.TMUX_SOCKET},123,0")
    assert gl.attach_argv("ctrl")[3] == "switch-client"
    monkeypatch.setenv("TMUX", f"/tmp/tmux-{os.getuid()}/default,123,0")
    assert gl.attach_argv("ctrl")[3] == "attach-session"
