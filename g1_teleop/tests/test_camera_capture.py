"""camera_rig.capture / hik_sdk / tools: import without the SDK, loader mechanics (fake wrapper), the SDK names used
versus the installed vendor wrapper (static ast check, nothing is loaded), configuration, Action lead and schedule
arithmetic, the threaded CaptureSession with the simulator, acceptance evaluation and tool helpers. The only test
that touches cameras is marked hardware (skipped unless G1T_HARDWARE=1); nothing here opens a camera or sends a
packet."""
from __future__ import annotations

import ast
from fractions import Fraction
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest

from g1_teleop.camera_rig import hik_sdk
from g1_teleop.camera_rig.capture import (ActionConfig, CameraSpec, CaptureConfig, CaptureSession, HikRig,
                                          LatestBundleQueue, action_fire_ticks, build_assembler, check_action_lead,
                                          load_capture_config)
from g1_teleop.camera_rig.clock import ClockMapper
from g1_teleop.camera_rig.sim_backend import SimRigConfig, SimulatedRig, decode_stamp
from g1_teleop.camera_rig.sync import BundleAssembler, BundleStats, FrameRecord
from g1_teleop.config import REPO_ROOT, load_config
from g1_teleop.tools import camera_sync_check, record_raw

SERIALS = ("SIM00", "SIM01", "SIM02", "SIM03")


def _python(code: str, env_extra: dict, drop=()) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(env_extra)
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=str(REPO_ROOT), env=env,
                          capture_output=True, text=True, timeout=120)


def _asm(**kw) -> BundleAssembler:
    kw.setdefault("max_skew_s", 1e-4)
    return BundleAssembler(SERIALS, 60.0, exposure_us=6000.0, **kw)


def _drain(q: LatestBundleQueue) -> list:
    out = []
    while (b := q.get(timeout=0)) is not None:
        out.append(b)
    return out


# ---- SDK isolation ---------------------------------------------------------------------------------------------------
def test_capture_and_tools_import_without_the_sdk(tmp_path):
    r = _python("""
        import sys
        import g1_teleop.camera_rig.capture, g1_teleop.tools.camera_sync_check, g1_teleop.tools.record_raw
        from g1_teleop.camera_rig import hik_sdk as hs
        assert not [m for m in hs.SDK_MODULES if m in sys.modules]
        try:
            hs.load_mvs_sdk({"default_root": "/nonexistent_mvs_default"})
        except hs.MvsSdkUnavailable as e:
            assert "no_sdk_here" in str(e), e
        else:
            raise SystemExit("an SDK was loaded")
        assert not hs.sdk_loaded()
        print("OK")
    """, {"G1T_MVS_SDK_ROOT": str(tmp_path / "no_sdk_here")})
    assert r.returncode == 0 and r.stdout.strip().endswith("OK"), r.stderr


def test_loader_mechanics_with_a_fake_vendor_wrapper(tmp_path):
    d = tmp_path / "Samples" / "64" / "Python" / "MvImport"
    d.mkdir(parents=True)
    files = {   # same top-level import structure as the vendor wrapper
        "MvErrorDefine_const.py": "MV_OK = 0\nMV_E_NODATA = 0x80000007\n",
        "PixelType_header.py": "from ctypes import *\nPixelType_Gvsp_BayerRG8 = 17301513\n"
                               "__all__ = ['PixelType_Gvsp_BayerRG8']\n",
        "CameraParams_const.py": "MV_GIGE_DEVICE = 1\nMV_ACCESS_Exclusive = 1\n",
        "CameraParams_header.py": "from CameraParams_const import *\nfrom PixelType_header import *\n"
                                  "class MV_FRAME_OUT: pass\n",
        "MvCameraControl_class.py": "import os\nfrom PixelType_header import *\nfrom CameraParams_const import *\n"
                                    "from CameraParams_header import *\nfrom MvErrorDefine_const import *\n"
                                    "RUNENV = os.getenv('MVCAM_COMMON_RUNENV')\nclass MvCamera: pass\n",
    }
    for name, text in files.items():
        (d / name).write_text(text)
    r = _python("""
        import os, sys
        before = list(sys.path)
        from g1_teleop.camera_rig import hik_sdk as hs
        sdk = hs.load_mvs_sdk()
        assert sdk.MvCamera.__name__ == "MvCamera" and sdk.MV_FRAME_OUT.__name__ == "MV_FRAME_OUT"
        assert sdk.PixelType_Gvsp_BayerRG8 == 17301513 and sdk.MV_E_NODATA == 0x80000007
        assert sdk.RUNENV == os.environ["EXPECT_RUNENV"], sdk.RUNENV
        assert list(sys.path) == before and hs.load_mvs_sdk() is sdk
        print("OK")
    """, {"G1T_MVS_SDK_ROOT": str(tmp_path), "EXPECT_RUNENV": str(tmp_path / "lib")}, drop=("MVCAM_COMMON_RUNENV",))
    assert r.returncode == 0 and r.stdout.strip().endswith("OK"), r.stderr


def test_sdk_root_resolution_order(tmp_path):
    cfg = {"override_env_var": "G1T_MVS_SDK_ROOT", "root_env_vars": ["MVCAM_SDK_PATH"],
           "runenv_env_var": "MVCAM_COMMON_RUNENV", "default_root": "/vendor/default"}
    env = {"MVCAM_SDK_PATH": "/a", "MVCAM_COMMON_RUNENV": "/b/lib"}
    assert hik_sdk.candidate_sdk_roots(cfg, env) == [Path("/a"), Path("/b"), Path("/vendor/default")]
    env["G1T_MVS_SDK_ROOT"] = str(tmp_path)
    assert hik_sdk.candidate_sdk_roots(cfg, env) == [tmp_path]               # explicit override only
    with pytest.raises(hik_sdk.MvsSdkUnavailable, match="tried"):
        hik_sdk.resolve_mvs_import_dir(cfg, env)


def _top_level_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        names.add(n.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def test_sdk_names_used_exist_in_the_installed_vendor_wrapper():
    """Static check (ast, nothing executed or loaded) of every vendor name, MvCamera method and struct field that
    hik_sdk / capture use, against the MVS wrapper installed on this host."""
    try:
        d, _ = hik_sdk.resolve_mvs_import_dir(load_config("camera_rig")["sdk"])
    except hik_sdk.MvsSdkUnavailable as e:
        pytest.skip(f"MVS SDK not installed: {e}")
    trees = {m: ast.parse((d / f"{m}.py").read_text(encoding="utf-8", errors="replace")) for m in hik_sdk.SDK_MODULES}
    for module, names in hik_sdk.REQUIRED_SDK_SYMBOLS.items():
        missing = set(names) - _top_level_names(trees[module])
        assert not missing, (module, missing)
    for sym in hik_sdk.PIXEL_TYPE_SYMBOL.values():
        assert sym in _top_level_names(trees["PixelType_header"])
    cls = next(n for n in trees["MvCameraControl_class"].body if isinstance(n, ast.ClassDef) and n.name == "MvCamera")
    methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    assert not set(hik_sdk.REQUIRED_CAMERA_METHODS) - methods
    fields: dict[str, set[str]] = {}
    for node in ast.walk(trees["CameraParams_header"]):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute)
                and node.targets[0].attr == "_fields_" and isinstance(node.targets[0].value, ast.Name)
                and isinstance(node.value, ast.List)):
            fields[node.targets[0].value.id] = {e.elts[0].value for e in node.value.elts
                                                if isinstance(e, ast.Tuple) and isinstance(e.elts[0], ast.Constant)}
    for struct, need in hik_sdk.REQUIRED_STRUCT_FIELDS.items():
        assert struct in fields, struct
        assert not set(need) - fields[struct], (struct, set(need) - fields[struct])


def test_text_and_ip_helpers():
    import ctypes
    arr = (ctypes.c_ubyte * 16)(*b"DB3104127\x00\x00\x00\x00\x00\x00\x00")
    assert hik_sdk.c_text(arr) == "DB3104127"
    assert hik_sdk.ip_from_u32(hik_sdk.u32_from_ip("192.168.100.2")) == "192.168.100.2"
    assert hik_sdk.broadcast_address("192.168.100.2", "255.255.255.0") == "192.168.100.255"
    assert hik_sdk.broadcast_address("169.254.3.4", "255.255.0.0") == "169.254.255.255"
    e = hik_sdk.MvsError("x", 0x80000007)
    assert e.code == 0x80000007 and "0x80000007" in str(e)


# ---- configuration and Action arithmetic -----------------------------------------------------------------------------
def test_action_lead_must_stay_below_one_period():
    check_action_lead(0.5 / 60, 1 / 60, 1e-3)
    with pytest.raises(ValueError):
        check_action_lead(1 / 60, 1 / 60, 1e-3)               # queue depth 1: lead == period halves the rate
    with pytest.raises(ValueError):
        check_action_lead(0.040, 1 / 30, 1e-3)                # the measured failure (40 ms lead at 30 fps)
    with pytest.raises(ValueError):
        check_action_lead(5e-4, 1 / 60, 1e-3)
    with pytest.raises(ValueError):
        CaptureConfig(cameras=(CameraSpec("a"),), action=ActionConfig(lead_fraction_of_period=1.0))


def test_action_fire_ticks_are_exact_on_the_device_grid():
    start = 1_762_000_000_123_456_789                          # ~TAI-epoch ns: beyond float64 integer precision
    for k in (0, 1, 59, 60, 12345, 108_000, 10_000_000):
        exact = start + round(Fraction(k) * Fraction(10**9) / Fraction(60))
        assert abs(action_fire_ticks(start, k, 1e9, 60.0) - exact) <= 1
    assert action_fire_ticks(start, 60, 1e9, 60.0) - start == 1_000_000_000


def test_load_capture_config_defaults_and_overrides():
    cfg = load_capture_config()
    assert cfg.serials == ("DB3104127", "DB3104131", "DB3104143", "DB3104150")
    assert (cfg.trigger_mode, cfg.fps, cfg.binning, cfg.image_shape) == ("ptp_action", 50.0, 2, (620, 812))
    assert cfg.max_skew_s == 1e-4 and cfg.action_lead_s == pytest.approx(0.75 / 50.0)
    assert cfg.gains_db == {"DB3104127": 4.5, "DB3104131": 7.0, "DB3104143": 8.0, "DB3104150": 11.5}
    assert cfg.calibration_asset == "calib_rig_bin2" and cfg.scpd_step_ticks == 1500
    assert load_capture_config(trigger_mode="ptp_freerun").max_skew_s == 8e-3
    full = load_capture_config(binning=1, fps=30.0)
    assert full.image_shape == (1240, 1624) and full.calibration_asset == "calib_rig_full"
    assert full.scpd_step_ticks == 800
    assert load_capture_config(fps=60.0).action_lead_s == pytest.approx(0.75 / 60.0)
    assert set(load_capture_config(gains_db=[3.0]).gains_db.values()) == {3.0}
    assert list(load_capture_config(gains_db=[1, 2, 3, 4]).gains_db.values()) == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        load_capture_config(gains_db=[1, 2, 3])
    with pytest.raises(ValueError):
        load_capture_config(exposure_us=40000.0)                # does not fit the 33.3 ms period
    with pytest.raises(ValueError):
        load_capture_config(fps=60.0, exposure_us=20000.0)      # does not fit the 16.7 ms period at 60 Hz
    asm = build_assembler(cfg)
    assert asm.camera_serials == cfg.serials and asm.min_valid_cams == 4 and asm.image_shape == (620, 812)


# ---- generic session with the simulator ------------------------------------------------------------------------------
def test_latest_bundle_queue_keeps_the_newest():
    q = LatestBundleQueue(maxlen=2)
    assert q.submit("a") and q.submit("b") and not q.submit("c")
    assert q.get(timeout=0) == "b" and q.get(timeout=0) == "c" and q.get(timeout=0) is None
    assert q.stats()["dropped_oldest"] == 1
    t0 = time.perf_counter()
    assert q.get(timeout=0.05) is None and time.perf_counter() - t0 >= 0.04
    threading.Timer(0.02, q.close).start()
    assert q.get(timeout=5.0) is None                          # close() wakes a waiting consumer


def test_threaded_session_one_producer_thread_per_camera():
    rig = SimulatedRig(SimRigConfig(n_frames=120, host_jitter_s=1e-3, image_shape=(8, 10), seed=1))
    q, stats = LatestBundleQueue(maxlen=1000), BundleStats(gate_max_skew_s=1e-4)
    sess = CaptureSession(_asm(), clock=ClockMapper(), sinks=[q, stats], record_queue_len=1024)
    sess.start()
    barrier = threading.Barrier(4)

    def produce(recs):
        for r in recs:
            sess.push_record(r)
            barrier.wait(timeout=30)

    threads = [threading.Thread(target=produce, args=(rig.records_of_camera(c),)) for c in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    sess.stop()
    out = _drain(q)
    assert [b.seq for b in out] == list(range(120))
    assert all(decode_stamp(b.images[c]) == (c, b.seq) for b in out for c in range(4))
    st = sess.stats()
    assert st["records_pushed"] == 480 and st["records_processed"] == 480 and st["error"] is None
    assert set(st["record_queue_drops"].values()) == {0} and st["bundles_dispatched"] == 120
    assert stats.summary(n_cams=4)["complete_fraction"] == 1.0


def test_record_queue_overflow_is_counted_per_camera():
    sess = CaptureSession(_asm(), record_queue_len=2)          # threaded, worker not started yet
    recs = [FrameRecord(SERIALS[0], k + 1, 100.0 + k / 60, 5.0 + k / 60, np.zeros((4, 4), np.uint8))
            for k in range(3)]
    assert [sess.push_record(r) for r in recs] == [True, True, False]
    assert sess.stats()["record_queue_drops"][SERIALS[0]] == 1
    sess.start()
    sess.stop()
    assert sess.stats()["records_processed"] == 2


def test_phase_centred_origin_groups_free_running_cameras():
    # free-run: stable exposure phases 0 / 3.0 / 6.0 / 9.5 ms; the last is more than half a period after camera 0
    cfg = SimRigConfig(n_frames=60, exposure_skew_s=(0.0, 3.0e-3, 6.0e-3, 9.5e-3), image_shape=(6, 8))
    rig = SimulatedRig(cfg)
    q = LatestBundleQueue(maxlen=100)
    naive = CaptureSession(_asm(max_skew_s=8e-3), sinks=[q], threaded=False, origin="first_record")
    for r in rig.records():
        naive.push_record(r)
    naive.stop()
    # first-record origin: camera 3 rounds into the neighbouring slot, every slot mixes exposures k and k+1, and the
    # skew gate rejects all of them (nothing wrong is emitted, but nothing is usable either)
    assert _drain(q) == []
    assert naive.stats()["assembler"]["per_camera"]["SIM03"]["spread_outlier"] >= 58
    sess = CaptureSession(_asm(max_skew_s=8e-3), sinks=[q], threaded=False, origin="phase_centred")
    for r in rig.records():
        sess.push_record(r)
    sess.stop()
    out = _drain(q)
    assert len(out) == 60 and sess.stats()["origin_mode"] == "fixed"
    for b in out:
        ks = {decode_stamp(b.images[c])[1] for c in range(4)}
        assert len(ks) == 1                                    # every view of a bundle from the same exposure k


def test_phase_centred_origin_refuses_cameras_on_different_clocks():
    rig = SimulatedRig(SimRigConfig(n_frames=20, unsynced_cams=(1,), unsynced_offset_s=5.0, image_shape=(4, 4)))
    sess = CaptureSession(_asm(max_skew_s=8e-3), threaded=False, origin="phase_centred", max_origin_spread_s=1.0)
    for r in rig.records():
        sess.push_record(r)
    sess.stop()
    assert sess.error is not None and "clock" in sess.error and sess.stats()["bundles_dispatched"] == 0


def test_deferred_origin_drops_until_set_and_sink_errors_are_counted():
    rig = SimulatedRig(SimRigConfig(n_frames=10, image_shape=(4, 4)))
    recs = list(rig.records())

    class Broken:
        def submit(self, b):
            raise OSError("disk full")

    q = LatestBundleQueue(maxlen=100)
    sess = CaptureSession(_asm(), sinks=[Broken(), q], threaded=False, origin="deferred")
    for r in recs[:8]:
        sess.push_record(r)
    assert sess.stats()["records_before_origin_set"] == 8 and q.stats()["submitted"] == 0
    sess.set_origin(1000.0 + 2 / 60)
    for r in recs[8:]:
        sess.push_record(r)
    sess.stop()
    assert [b.seq for b in _drain(q)] == list(range(8))        # triggers 2..9 relative to the origin
    st = sess.stats()
    assert st["sink_errors"] == 8 and "disk full" in st["last_sink_error"]


def test_session_clock_tracks_the_simulated_host_clock():
    cfg = SimRigConfig(n_frames=60 * 60, host_jitter_s=2e-3, drift_ppm=40.0, camera_delay_s=(0, 2e-4, 4e-4, 6e-4),
                       min_delay_s=0.0045, image_shape=(4, 4), seed=3)
    rig = SimulatedRig(cfg)
    clock = ClockMapper()
    sess = CaptureSession(_asm(), clock=clock, threaded=False)
    errs = []
    for r in rig.records():
        for b in sess.process_record(r):
            if b.seq > 600:
                errs.append(clock.to_host(b.t_capture_s) - (rig.truth.host_from_dev(b.t_capture_s) + cfg.min_delay_s))
    assert np.max(np.abs(errs)) < 2e-4                         # fastest-view envelope: exposure + d_min
    assert abs(clock.stats()["drift_ppm"] - 40.0) < 3.0


# ---- tools ------------------------------------------------------------------------------------------------------------
def _acceptance():
    return load_config("camera_rig")["acceptance"]


def test_evaluate_acceptance_pass_and_fail():
    bundles = {"complete_fraction": 0.9995, "gate_pass_fraction": 0.9995, "spread_us_p99": 0.03,
               "spread_us_max": 0.05, "slot_rate_hz": 60.0001}
    asm = {"per_camera": {s: {"records": 108000, "frames_lost_in_transit": 3} for s in SERIALS}}
    ok = camera_sync_check.evaluate_acceptance(bundles, asm, acceptance=_acceptance(), fps=60.0, duration_s=1800.5,
                                               ptp_changes=[])
    assert ok["pass"], ok
    short = camera_sync_check.evaluate_acceptance(bundles, asm, acceptance=_acceptance(), fps=60.0,
                                                  duration_s=60.0, ptp_changes=[])
    assert not short["pass"] and not short["duration"]["pass"]
    worse = dict(bundles, spread_us_p99=250.0, slot_rate_hz=None)
    v = camera_sync_check.evaluate_acceptance(worse, asm, acceptance=_acceptance(), fps=60.0, duration_s=1800.0,
                                              ptp_changes=[{"t_s": 10.0}])
    assert not v["pass"] and not v["spread_us_p99"]["pass"] and not v["slot_rate_hz"]["pass"]
    assert not v["ptp_stable"]["pass"]
    empty = camera_sync_check.evaluate_acceptance({}, {}, acceptance=_acceptance(), fps=60.0, duration_s=1800.0,
                                                  ptp_changes=[])
    assert not empty["pass"] and not empty["frames_lost_fraction"]["pass"]   # unknown never passes


def test_tool_parsers_and_calibration_reference():
    a = camera_sync_check.build_parser().parse_args([])
    assert a.duration_s is None and a.mode is None and a.progress_s == 10.0
    a = camera_sync_check.build_parser().parse_args(["--fps", "60", "--gain-db", "4.5", "7", "8", "11.5"])
    assert a.fps == 60.0 and a.gain_db == [4.5, 7.0, 8.0, 11.5]
    with pytest.raises(SystemExit):
        record_raw.build_parser().parse_args([])                # --duration-s is required
    assert record_raw.build_parser().parse_args(["--duration-s", "5"]).duration_s == 5.0
    assert record_raw.calibration_reference(None) is None
    assert record_raw.calibration_reference("not_an_asset")["status"] == "not_declared"
    ref = record_raw.calibration_reference("calib_rig_bin2")
    assert ref["asset"] == "calib_rig_bin2" and len(ref["sha256"]) == 64
    assert ref["status"] in ("verified", "missing")             # a sha256 mismatch would be reported as such


# ---- hardware (never run during development) --------------------------------------------------------------------------
@pytest.mark.hardware
def test_hardware_short_ptp_action_capture():
    """Opens the four cameras, locks PTP, captures 3 s with scheduled Action1 commands. Operator-run only."""
    cfg = load_capture_config()
    stats = BundleStats(gate_max_skew_s=cfg.max_skew_s)
    with HikRig(cfg) as rig:
        rig.start(sinks=[stats])
        time.sleep(3.0)
        rig.stop()
        issued = rig.trigger.stats["issued"]
        report = rig.report()
    s = stats.summary(expected_slots=issued, n_cams=len(cfg.cameras))
    assert not report["thread_errors"], report["thread_errors"]
    assert s["complete_fraction"] >= 0.99 and s["spread_us_p99"] <= 100.0, s
