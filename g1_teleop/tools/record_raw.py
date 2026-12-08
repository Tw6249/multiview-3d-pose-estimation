"""HARDWARE tool: record N seconds of synchronised raw camera bundles (camera_rig.recorder format). New code (the old
pipeline recorded BGR frame lists in memory, scripts/hik_record_and_imitate.py record_sequence, or the display window,
scripts/stream_recorder.py). It was NOT run while g1_teleop was written (no hardware access during development).

Usage (repository root; a shell with the MVS environment; no other program may hold the cameras):
  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.record_raw --duration-s 60
  options: --fps 30 --binning 2 --exposure-us 6000 --gain-db 4.5 7 8 11.5 --mode ptp_action|ptp_freerun --out DIR
Input:  configs/camera_rig.json + overrides; the four cameras; the calibration asset for the binning
        (calibration_assets_by_binning: calib_rig_bin2 for 2x2) whose name and sha256 go into meta.json.
Output: DIR (default outputs/g1_teleop/recordings/<YYYYmmdd_HHMMSS>/): meta.json, index.jsonl, cam_<serial>.raw
        (format: g1_teleop/camera_rig/recorder.py) and capture_report.json (settings read back, PTP, Action and
        assembler statistics, recorder summary). Replay: camera_rig.recorder.RawReplay(DIR).bundles().
Rates:  4 x 812 x 620 x 30 Hz = 60.4 MB/s (3.6 GB per minute); the free disk space is checked first (x 1.2).
Failure: exit 2 if the capture or the recorder fails (error in capture_report.json), 1 if bundles were dropped by
        the writer (they are listed in index.jsonl), 0 otherwise. A calibration asset that is missing or has another
        sha256 is recorded as such in meta.json (calibration.status), never silently replaced.
Verified: the CLI parser and the calibration lookup in g1_teleop/tests/test_camera_capture.py; the recorder format by
          test_camera_recorder.py with simulated bundles; the hardware path only by running it on the rig.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

from ..assets import AssetHashMismatch, AssetMissing, asset_entry, asset_path, output_dir
from ..camera_rig.capture import HikRig, load_capture_config
from ..camera_rig.recorder import RawRecorder
from ..camera_rig.sync import BundleStats
from ..config import config_path, load_config


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m g1_teleop.tools.record_raw",
                                 description="Record synchronised raw camera bundles (hardware).")
    ap.add_argument("--duration-s", type=float, required=True)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--binning", type=int, choices=(1, 2), default=None)
    ap.add_argument("--exposure-us", type=float, default=None)
    ap.add_argument("--gain-db", type=float, nargs="+", default=None)
    ap.add_argument("--mode", choices=("ptp_action", "ptp_freerun"), default=None)
    ap.add_argument("--out", type=Path, default=None)
    return ap


def calibration_reference(name: str | None) -> dict | None:
    """{asset, sha256 (manifest), status: verified | missing | sha256_mismatch | not_declared} for meta.json."""
    if name is None:
        return None
    try:
        sha = asset_entry(name).get("sha256")
    except KeyError:
        return {"asset": name, "sha256": None, "status": "not_declared"}
    try:
        asset_path(name)
        status = "verified"
    except AssetMissing:
        status = "missing"
    except AssetHashMismatch:
        status = "sha256_mismatch"
    return {"asset": name, "sha256": sha, "status": status}


def run(args: argparse.Namespace) -> int:
    cfg = load_capture_config(trigger_mode=args.mode, fps=args.fps, binning=args.binning,
                              exposure_us=args.exposure_us, gains_db=args.gain_db)
    raw = load_config("camera_rig")
    rec_cfg = raw.get("recorder", {})
    out_dir = args.out or output_dir("recordings", datetime.now().strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_bytes = 1
    for v in cfg.image_shape:
        frame_bytes *= int(v)
    need = 1.2 * frame_bytes * len(cfg.cameras) * cfg.fps * float(args.duration_s)
    free = shutil.disk_usage(out_dir).free
    if free < need:
        print(f"not enough disk space in {out_dir}: need {need / 1e9:.1f} GB, free {free / 1e9:.1f} GB", flush=True)
        return 2
    calib = calibration_reference(cfg.calibration_asset)
    cfg_sha = hashlib.sha256(config_path("camera_rig").read_bytes()).hexdigest()
    stats = BundleStats(gate_max_skew_s=cfg.max_skew_s)
    rig = HikRig(cfg)
    recorder = None
    report: dict = {"tool": "g1_teleop.tools.record_raw", "hardware_result": True, "out_dir": str(out_dir)}
    code = 2
    try:
        rig.open()
        gains = {c.serial: c.gain_db for c in rig.cams}
        recorder = RawRecorder(
            out_dir, camera_serials=cfg.serials, pixel_format=cfg.pixel_format, image_shape=rig.image_shape,
            fps=cfg.fps, exposure_us=float(rig.cams[0].exposure_us), binning=cfg.binning, gains_db=gains,
            trigger_mode=cfg.trigger_mode, calibration_asset=None if calib is None else calib["asset"],
            calibration_sha256=None if calib is None else calib["sha256"],
            queue_len=int(rec_cfg.get("queue_len", 60)), flush_every_n=int(rec_cfg.get("flush_every_n", 30)),
            extra_meta={"calibration_status": None if calib is None else calib["status"],
                        "camera_rig_json_sha256": cfg_sha, "capture_settings": rig.settings,
                        "ptp_states": rig.ptp_states, "ptp_lock_s": rig.ptp_lock_s,
                        "clock_agreement": rig.agreement, "tick_hz": rig.tick_hz,
                        "exposure_us_per_camera": {c.serial: c.exposure_us for c in rig.cams}})
        session = rig.start(sinks=[recorder, stats])
        t0 = time.monotonic()
        while not rig.thread_errors and session.error is None and time.monotonic() - t0 < float(args.duration_s):
            time.sleep(min(5.0, max(0.0, float(args.duration_s) - (time.monotonic() - t0))))
            s = recorder.summary()
            print(f"[{time.monotonic() - t0:6.1f} s] recorded {s['bundles_recorded']} dropped "
                  f"{s['bundles_dropped_writer_queue_full']} ({s['mean_write_MB_s'] or 0:.1f} MB/s)", flush=True)
        rig.stop()
        summary = recorder.close()
        report.update(recorder=summary, bundles=stats.summary(n_cams=len(cfg.cameras)), rig=rig.report())
        code = 0 if summary["bundles_dropped_writer_queue_full"] == 0 and not rig.thread_errors else 1
    except Exception as e:  # noqa: BLE001 - every failure ends up in the report
        report["error"] = repr(e)
        report["traceback"] = traceback.format_exc()
        try:
            rig.stop()
        except Exception:  # noqa: BLE001
            pass
        if recorder is not None:
            try:
                report["recorder"] = recorder.close()
            except Exception as e2:  # noqa: BLE001
                report["recorder_error"] = repr(e2)
        report["rig"] = rig.report()
    finally:
        rig.close()
        (out_dir / "capture_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: report.get(k) for k in ("recorder", "bundles", "error")}, indent=1, default=str), flush=True)
    return code


def main(argv=None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
