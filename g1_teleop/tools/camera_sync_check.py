"""Ported from scripts/hik_sync_capture_test.py (main: PTP lock, Action capture for N seconds, per-camera frames /
frame-number gaps / lost packets, bundle completeness and spread, report.json) (git 97c45ce + working tree
2026-11-11). Changes: runs the g1_teleop capture (camera_rig.capture.HikRig + CaptureSession) instead of a separate
grab loop; settings come from configs/camera_rig.json; adds the bandwidth plan, read-only NIC status, settings read
back per camera (ResultingFrameRate ...), the production skew gate evaluated on every complete slot, Action
statistics, clock mapper drift, PTP role monitoring during the run, periodic progress and an explicit verdict per
acceptance criterion (configs/camera_rig.json "acceptance", PROPOSED thresholds) with an exit code.

HARDWARE acceptance tool for "30 Hz synchronised for 30 min" (重构方案 §2.1; pass --fps 60 to test 60 Hz). It was NOT run while g1_teleop was written
(no hardware access during development).

Usage (repository root; a shell with the MVS environment; no other program may hold the cameras):
  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.camera_sync_check --duration-s 1800
  options: --fps 30 --binning 2 --exposure-us 6000 --gain-db 4.5 7 8 11.5 --mode ptp_action|ptp_freerun
           --progress-s 10 --out DIR
Input:  configs/camera_rig.json + overrides; the four cameras on the camera NIC.
Output: DIR/report.json (default outputs/g1_teleop/camera/sync_check/<YYYYmmdd_HHMMSS>/) and a printed summary:
        bandwidth plan, NIC status, per-camera settings read back, PTP lock time and clock agreement, Action
        statistics (issued, skipped late, ACK statuses, minimum lead margin), assembler counters per camera,
        bundle spread p50 / p99 / max (us; max - min of the device timestamps of complete bundles), completeness
        (complete bundles / issued triggers), fraction passing the production gate, achieved slot rate (device
        time), clock drift, PTP role changes, verdict per criterion.
        Exit code 0 = every criterion passes, 1 = a criterion fails, 2 = the capture itself failed.
Method: the session runs with a diagnostic skew gate of 0.45 period so every complete slot is measured; the production
        gate (sync.max_skew_s) is evaluated on the same bundles. Device timestamps only: exposure simultaneity is NOT
        verified optically (LED / oscilloscope) by this tool.
Units:  us (spread), Hz, ms, s. Time base: device PTP seconds for rates and spreads, host monotonic for progress.
Failure: any camera / SDK / PTP error -> exit 2 with the error in report.json; nothing is retried.
Verified: evaluate_acceptance() and the CLI parser in g1_teleop/tests/test_camera_capture.py (synthetic numbers);
          the hardware path only by running it on the rig.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
import traceback

from ..assets import output_dir
from ..camera_rig.bandwidth import plan_gige_stream, read_nic_status
from ..camera_rig.capture import CaptureConfig, HikRig, load_capture_config
from ..camera_rig.sync import BundleStats
from ..config import load_config


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m g1_teleop.tools.camera_sync_check",
                                 description="Synchronised capture acceptance check (hardware).")
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--binning", type=int, choices=(1, 2), default=None)
    ap.add_argument("--exposure-us", type=float, default=None)
    ap.add_argument("--gain-db", type=float, nargs="+", default=None, help="one value, or one per camera (serial order)")
    ap.add_argument("--mode", choices=("ptp_action", "ptp_freerun"), default=None)
    ap.add_argument("--duration-s", type=float, default=None, help="default: acceptance.duration_s (1800)")
    ap.add_argument("--progress-s", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=None)
    return ap


def evaluate_acceptance(bundles: dict, assembler: dict, *, acceptance: dict, fps: float, duration_s: float,
                        ptp_changes: list, frames_per_camera: dict | None = None) -> dict:
    """Verdict per criterion of configs/camera_rig.json "acceptance" (pure; unknown numbers fail, never pass)."""
    def crit(value, ok, limit):
        return {"value": value, "limit": limit, "pass": bool(ok)}

    def num(key):
        v = bundles.get(key)
        return v if isinstance(v, (int, float)) and math.isfinite(v) else None

    out: dict = {}
    cf, gp = num("complete_fraction"), num("gate_pass_fraction")
    lo = float(acceptance["min_complete_fraction"])
    out["duration"] = crit(duration_s, duration_s >= float(acceptance["duration_s"]), acceptance["duration_s"])
    out["complete_fraction"] = crit(cf, cf is not None and cf >= lo, lo)
    out["gate_pass_fraction"] = crit(gp, gp is not None and gp >= lo, lo)
    p99, mx = num("spread_us_p99"), num("spread_us_max")
    out["spread_us_p99"] = crit(p99, p99 is not None and p99 <= 1e6 * float(acceptance["max_spread_p99_s"]),
                                1e6 * float(acceptance["max_spread_p99_s"]))
    out["spread_us_max"] = crit(mx, mx is not None and mx <= 1e6 * float(acceptance["max_spread_max_s"]),
                                1e6 * float(acceptance["max_spread_max_s"]))
    rate = num("slot_rate_hz")
    tol = float(acceptance["fps_tolerance_hz"])
    out["slot_rate_hz"] = crit(rate, rate is not None and abs(rate - fps) <= tol, f"{fps} +- {tol}")
    lost_ok, lost = True, {}
    per_cam = assembler.get("per_camera", {}) if assembler else {}
    frac_lim = float(acceptance.get("max_frames_lost_fraction", 0.0))
    for serial, c in per_cam.items():
        n = (frames_per_camera or {}).get(serial) or c.get("records") or 0
        f = (c.get("frames_lost_in_transit", 0) / n) if n else None
        lost[serial] = f
        lost_ok = lost_ok and f is not None and f <= frac_lim
    out["frames_lost_fraction"] = crit(lost, lost_ok and bool(per_cam), frac_lim)
    if acceptance.get("require_stable_ptp", True):
        out["ptp_stable"] = crit(len(ptp_changes), len(ptp_changes) == 0, 0)
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


def _settings_line(s: dict) -> str:
    exp = (s.get("exposure_us") or {}).get("cur")
    gain = (s.get("gain_db") or {}).get("cur")
    return (f"  {s['serial']} {s['ip']}: {s.get('width')}x{s.get('height')} {s.get('pixel_format')} "
            f"exp {exp} us gain {gain} dB trigger {s.get('trigger_mode')}/{s.get('trigger_source')} "
            f"ResultingFrameRate {s.get('resulting_frame_rate')} packet {s.get('packet_size')} "
            f"SCPD {s.get('scpd')} PTP {s.get('ptp_status')}")


def run(args: argparse.Namespace) -> int:
    cfg: CaptureConfig = load_capture_config(trigger_mode=args.mode, fps=args.fps, binning=args.binning,
                                             exposure_us=args.exposure_us, gains_db=args.gain_db)
    raw = load_config("camera_rig")
    acc, bw = raw["acceptance"], raw["bandwidth"]
    duration = float(args.duration_s if args.duration_s is not None else acc["duration_s"])
    out_dir = args.out or output_dir("camera", "sync_check", datetime.now().strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = plan_gige_stream(fps=cfg.fps, binning=cfg.binning, n_cams=len(cfg.cameras), sensor_wh=cfg.sensor_wh,
                            packet_size_bytes=int(bw["packet_size_bytes"]), camera_link_mbps=float(bw["camera_link_mbps"]),
                            uplink_mbps=float(bw["uplink_mbps"]), max_link_utilisation=float(bw["max_link_utilisation"]),
                            exposure_us=cfg.exposure_us)
    report: dict = {"tool": "g1_teleop.tools.camera_sync_check", "hardware_result": True,
                    "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "config": {"trigger_mode": cfg.trigger_mode, "fps": cfg.fps, "binning": cfg.binning,
                               "exposure_us": cfg.exposure_us, "gains_db": cfg.gains_db,
                               "production_max_skew_s": cfg.max_skew_s, "duration_s": duration},
                    "plan": plan.to_dict(), "nic": read_nic_status(str(cfg.host_nic.get("name", "")))}
    print(f"plan: {plan.camera_wire_mbps:.1f} Mb/s per camera ({100 * plan.camera_link_utilisation:.1f} % of link), "
          f"feasible={plan.feasible} {list(plan.reasons)}", flush=True)
    stats = BundleStats(gate_max_skew_s=cfg.max_skew_s)
    rig = HikRig(cfg)
    code = 2
    ptp_changes: list = []
    try:
        rig.open()
        print(f"PTP locked in {rig.ptp_lock_s:.1f} s: {rig.ptp_states}; tick {rig.tick_hz:g} Hz", flush=True)
        for s in rig.settings:
            print(_settings_line(s), flush=True)
        session = rig.start(sinks=[stats], max_skew_s=0.45 / cfg.fps)
        t0 = time.monotonic()
        last_states = dict(rig.ptp_states or {})
        while not rig.thread_errors and session.error is None:
            left = duration - (time.monotonic() - t0)
            if left <= 0:
                break
            time.sleep(min(float(args.progress_s), left))
            states = rig.ptp_status()
            if states != last_states:
                ptp_changes.append({"t_s": round(time.monotonic() - t0, 1), "states": states})
                last_states = states
            s = stats.summary(n_cams=len(cfg.cameras))
            a = session.assembler.stats()
            print(f"[{time.monotonic() - t0:7.1f} s] bundles {s.get('bundles', 0)} rate {s.get('slot_rate_hz', 0):.3f} Hz "
                  f"spread p99 {s.get('spread_us_p99', float('nan')):.2f} us max {s.get('spread_us_max', float('nan')):.2f} us "
                  f"incomplete {a['slots_incomplete']} PTP {states}", flush=True)
        elapsed = time.monotonic() - t0
        rig.stop()
        report["rig"] = rig.report()
        issued = (rig.report().get("action") or {}).get("issued")
        report["bundles"] = stats.summary(expected_slots=issued, n_cams=len(cfg.cameras))
        report["ptp_changes"] = ptp_changes
        report["elapsed_s"] = elapsed
        frames = {k: v.get("frames") for k, v in report["rig"]["grab"].items()}
        verdict = evaluate_acceptance(report["bundles"], report["rig"]["session"]["assembler"], acceptance=acc,
                                      fps=cfg.fps, duration_s=elapsed, ptp_changes=ptp_changes,
                                      frames_per_camera=frames)
        report["acceptance"] = verdict
        code = 0 if verdict["pass"] and not rig.thread_errors and session.error is None else 1
    except Exception as e:  # noqa: BLE001 - every failure ends up in the report
        report["error"] = repr(e)
        report["traceback"] = traceback.format_exc()
        try:
            rig.stop()
        except Exception:  # noqa: BLE001
            pass
        report["rig"] = rig.report()
    finally:
        rig.close()
        (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: report.get(k) for k in ("bundles", "acceptance", "error")}, indent=1, default=str), flush=True)
    print(f"report: {out_dir / 'report.json'}", flush=True)
    return code


def main(argv=None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
