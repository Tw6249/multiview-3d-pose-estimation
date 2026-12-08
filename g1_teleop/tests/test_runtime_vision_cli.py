"""tools/run_vision.py: argument parsing (retargeter selection), an end-to-end CLI smoke run on the synthetic source
(simulated 2D, keypoint_ik so it does not depend on GMR), and the cross-runtime bus check: this process publishes,
a subscriber in the ROBOT runtime (outputs/g1_robot/runtime/bin/python, Py3.10) records, and every received sample must
be bit-identical to a published one with every missing seq explained by latest-state overwrite."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid

import numpy as np
import pytest

from g1_teleop.config import REPO_ROOT, load_config
from g1_teleop.contracts.messages import N_JOINTS, RobotReference, pack_reference
from g1_teleop.tools import run_vision as RV


def test_parser_selects_retargeters():
    a = RV.build_parser().parse_args(["--source", "synthetic", "--retargeter", "keypoint_ik",
                                      "--compare-retargeter", "gmr", "--bus", "none"])
    assert a.retargeter == "keypoint_ik" and a.compare_retargeter == ["gmr"] and a.bus == "none"
    assert RV.build_parser().parse_args(["--source", "mamma"]).retargeter is None    # config default (gmr)
    with pytest.raises(SystemExit):
        RV.build_parser().parse_args(["--retargeter", "s45c"])


def test_cli_smoke_run_on_the_synthetic_source(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("mink")
    env = dict(os.environ, G1_TELEOP_OUTPUT_ROOT=str(tmp_path), OPENBLAS_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-m", "g1_teleop.tools.run_vision", "--source", "synthetic", "--frames", "45",
                        "--bus", "none", "--retargeter", "keypoint_ik", "--run-name", "cli_smoke"],
                       cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    s = json.loads((tmp_path / "vision" / "cli_smoke" / "summary.json").read_text(encoding="utf-8"))
    assert s["n_frames"] == 45 and s["retargeter"] == "keypoint_ik"
    assert s["process"]["retargeter"] == "keypoint_ik" and s["published_source"].keys() == {"synthetic"}
    assert s["lost_published_tracking_frames"] == 0 and (tmp_path / "vision" / "cli_smoke" / "log.npz").exists()


def test_cross_runtime_bus_check_with_a_robot_runtime_subscriber():
    robot_py = REPO_ROOT / load_config("vision_process")["bus_check"]["subscriber_python"]
    if not robot_py.exists():
        pytest.skip(f"robot runtime not found at {robot_py}")
    from g1_teleop.bus.shm_seqlock import ShmReferencePublisher, lock_path
    from g1_teleop.contracts.conventions import host_now_s
    name = f"g1t_vision_xrt_{uuid.uuid4().hex[:10]}"
    npz = REPO_ROOT / "outputs" / "g1_teleop" / "vision" / "_tests" / f"{name}.npz"
    npz.parent.mkdir(parents=True, exist_ok=True)
    proc = None
    try:
        pub = ShmReferencePublisher(name)
        proc = RV.start_subscriber(name, npz, python=robot_py, poll_hz=200.0, timeout_s=60.0, start_timeout_s=60.0)
        packed, done = [], []
        for k in range(120):                                       # 120 Hz publisher vs 200 Hz poll
            q = np.r_[0.001 * k, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0, np.full(N_JOINTS, 0.01 * np.sin(0.1 * k))]
            ref = RobotReference.from_q36_dq35(q, None, seq=k, t_capture_s=10.0 + k / 120.0,
                                               status="tracking" if k % 7 else "no_valid_reference", source="gmr")
            out = pub.publish(ref)
            done.append(host_now_s())
            packed.append(pack_reference(out))
            time.sleep(1.0 / 120.0)
        pub.close()
        meta = RV.finish_subscriber(proc, timeout_s=60.0)
        proc = None
        from g1_teleop.runtime.vision_process import analyse_bus_recording
        res = analyse_bus_recording(np.array(packed), np.array(done), RV.load_recording(npz))
        assert meta["python"].startswith("3.10")                   # the subscriber really ran in the robot runtime
        assert res["verdict"] == "PASS", res
        assert res["bus_errors"] == 0 and res["payload_mismatches"] == 0 and res["n_missed_unexplained"] == 0
        assert res["received_in_publish_order"] and res["received_distinct_samples"] >= 1
    finally:
        if proc is not None:
            proc.kill()
        for p in (npz, lock_path(name)):
            try:
                os.unlink(p)
            except OSError:
                pass


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity") or len(os.sched_getaffinity(0)) < 2,
                    reason="needs Linux sched_setaffinity and >= 2 CPUs")
def test_avoid_robot_cpus_moves_existing_threads_off_reserved_cores():
    """Run in a child so the pytest process keeps its affinity: a thread started BEFORE the call must move too."""
    reserved = sorted(os.sched_getaffinity(0))[:1]
    code = (
        "import json, os, threading, time\n"
        "from g1_teleop.tools.run_vision import avoid_robot_cpus\n"
        "ev = threading.Event(); out = {}\n"
        "def w():\n"
        "    ev.wait(); out['thread'] = sorted(os.sched_getaffinity(0))\n"
        "t = threading.Thread(target=w); t.start(); time.sleep(0.05)\n"
        f"applied = avoid_robot_cpus({reserved!r})\n"
        "ev.set(); t.join()\n"
        "print(json.dumps({'applied': applied, 'main': sorted(os.sched_getaffinity(0)), 'thread': out['thread']}))\n"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    d = json.loads(res.stdout.strip().splitlines()[-1])
    for key in ("applied", "main", "thread"):
        assert reserved[0] not in d[key], (key, d)
    assert RV.avoid_robot_cpus([]) is None
    assert RV.avoid_robot_cpus(sorted(os.sched_getaffinity(0))) is None   # would leave no CPU: unchanged


def test_run_vision_parser_has_cpu_isolation_switch():
    assert RV.build_parser().parse_args(["--no-cpu-isolation"]).no_cpu_isolation is True
    assert RV.build_parser().parse_args([]).no_cpu_isolation is False


def test_run_vision_flushes_partial_log_on_runtime_error_and_roban_summary(tmp_path, monkeypatch):
    """Dec 4 post-mortem regression: camera RuntimeError mid-run must still flush partial log.npz & summary.json
    (with runtime_error recorded) before re-raising, and --route roban summaries include joint_jumps & held_shares."""
    pytest.importorskip("cv2")
    pytest.importorskip("mink")
    from g1_teleop.runtime.sources import SyntheticHumanSource

    orig_iter = SyntheticHumanSource.__iter__

    def _failing_iter(self):
        for i, bundle in enumerate(orig_iter(self)):
            if i >= 22:
                raise RuntimeError("no camera bundle for 5.0 s")
            yield bundle

    monkeypatch.setattr(SyntheticHumanSource, "__iter__", _failing_iter)
    monkeypatch.setenv("G1_TELEOP_OUTPUT_ROOT", str(tmp_path))
    args = RV.build_parser().parse_args([
        "--source", "synthetic", "--route", "roban", "--frames", "50",
        "--bus", "none", "--no-cpu-isolation", "--run-name", "crash_flush_roban",
    ])
    with pytest.raises(RuntimeError, match="no camera bundle for 5.0 s"):
        RV.mode_run(args)

    run_dir = tmp_path / "vision" / "crash_flush_roban"
    assert (run_dir / "log.npz").exists() and (run_dir / "summary.json").exists()
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert s["n_frames"] == 22
    assert s["runtime_error"] == {"type": "RuntimeError", "message": "no camera bundle for 5.0 s"}
    rs = s["roban_stream"]
    assert "joint_jumps_deg" in rs and "held_shares_on_tracking" in rs and "calibration" in rs
