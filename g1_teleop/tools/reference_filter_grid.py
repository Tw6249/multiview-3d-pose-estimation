"""Joint search over the perception temporal filter and the controller reference filter, scored on the RETARGETED
reference (what the robot is asked to do). New file.

  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.reference_filter_grid [--run mamma_3a_rawtri] [--retargeter gmr]

Why: re-selecting the perception One Euro alone (tools/filter_select.py) on real MAMMA noise kept beta 64 (lower beta cut
keypoint jitter but cost one frame of lag = 4x position error on fast motion). The jitter the user sees is in the robot
reference, after retargeting, and the controller low-pass (configs/wbc_controller.json: EMA tau 0.2 s) also trades
jitter for lag. This tool searches both stages together.
Data:   a vision run with the temporal filter OFF (log.npz points_m = raw triangulation of real 3A keypoints).
Truth:  proxy = the retargeter run on the zero-phase 4 Hz Butterworth low-pass of the raw points (non-causal, smooth,
        no lag). Not ground truth: a common reference for every candidate.
Candidates: perception {none, one_euro 1 Hz x beta (64, 16, 4)} x controller filter {none, EMA tau, cascaded 2nd-order
        EMA ("cd2", critically damped) tau, per-group EMA (noisy joints tau x2.5)} applied to the reference stream
        (reset on non-tracking frames, as the controller resets on invalid references).
Score:  on the longest run where candidate and proxy both track: non-wrist joint RMSE vs proxy at lag 0 (deg; includes
        both jitter and lag), >5 Hz RMS per group (deg), best lag vs proxy (s, 0-0.4), frames with a body-joint step
        > 10 deg (%). Rule fixed before running: minimum RMSE; ties within 2 % -> smaller lag.
Output: outputs/g1_teleop/closed_loop/reference_filter_grid_<run>_<retargeter>.json; table on stdout. REPLAY ONLY.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ..assets import OUTPUT_ROOT, output_dir
from ..contracts.messages import Skeleton3D
from ..contracts.robot_spec import load_robot_spec
from ..eval.metrics import best_lag, rms_above_cutoff
from .filter_select import runs_of
from .reference_jitter_ab import refilter, retarget

SPEC = load_robot_spec()
WRIST = [i for i, n in enumerate(SPEC.joint_names) if "wrist" in n]
NONWRIST = [i for i in range(29) if i not in WRIST]
NOISY = [i for i, n in enumerate(SPEC.joint_names)
         if any(s in n for s in ("hip_yaw", "hip_roll", "ankle_pitch", "ankle_roll", "waist_yaw", "waist_roll",
                                 "shoulder_yaw"))]
GROUPS = {"legs": list(range(12)), "waist": [12, 13, 14], "arms": [15, 16, 17, 18, 22, 23, 24, 25]}


def proxy_skeletons(log: dict, cutoff: float = 4.0) -> list[Skeleton3D]:
    from scipy.signal import butter, sosfiltfilt
    t = np.asarray(log["t_capture_s"], dtype=np.float64)
    fs = 1.0 / np.median(np.diff(t))
    sos = butter(4, cutoff, fs=fs, output="sos")
    pts, valid = np.asarray(log["points_m"], dtype=np.float64), np.asarray(log["valid"], dtype=bool)
    sm = np.full_like(pts, np.nan)
    for j in range(pts.shape[1]):
        for a, b in runs_of(valid[:, j]):
            if b - a >= 16:
                sm[a:b, j] = sosfiltfilt(sos, pts[a:b, j], axis=0)
    out = []
    for k in range(t.size):
        v = np.all(np.isfinite(sm[k]), axis=1)
        nv = np.where(v, np.asarray(log["n_views"][k], dtype=np.int64), 0)
        rp = np.where(v & (nv >= 2), np.asarray(log["reproj_px"][k], dtype=np.float64), np.nan)
        out.append(Skeleton3D(seq=int(log["seq"][k]), t_capture_s=float(t[k]), points_m=np.where(v[:, None], sm[k], np.nan),
                              valid=v, n_views=nv, reproj_px=rp, tracking_state=str(log["tracking_state"][k]),
                              filtered="proxy_zero_phase", backend="replay"))
    return out


def ctrl_filter(t, q36, tracking, kind: str, tau: float):
    """Controller-side filter on the joint part of the reference (root passed through), reset on non-tracking."""
    out = q36.copy()
    if kind == "none":
        return out
    y1 = y2 = None
    t_prev = None
    taus = np.full(29, tau)
    if kind == "group":
        taus[NOISY] = 2.5 * tau
    for k in range(t.size):
        if not tracking[k]:
            y1 = y2 = None
            continue
        x = q36[k, 7:]
        if y1 is None:
            y1, y2, t_prev = x.copy(), x.copy(), t[k]
            continue
        dt = t[k] - t_prev
        t_prev = t[k]
        a = dt / (taus + dt)
        y1 = y1 + a * (x - y1)
        if kind == "cd2":
            y2 = y2 + a * (y1 - y2)
            out[k, 7:] = y2
        else:
            out[k, 7:] = y1
    return out


def score(t, q, q_true, mask):
    a, b = max(runs_of(mask), key=lambda r: r[1] - r[0])
    x, y = q[a:b, 7:], q_true[a:b, 7:]
    rmse = float(np.degrees(np.sqrt(np.mean((x[:, NONWRIST] - y[:, NONWRIST]) ** 2))))
    lag, _ = best_lag(y[:, NONWRIST], x[:, NONWRIST], 30.0, 0.4)
    jit = {g: float(np.degrees(np.sqrt(np.mean(rms_above_cutoff(x[:, i], 30.0, 5.0) ** 2)))) for g, i in GROUPS.items()}
    steps = np.abs(np.diff(x[:, NONWRIST], axis=0))
    return {"rmse_deg": rmse, "lag_s": float(lag), "jitter_deg": jit,
            "step_gt_10deg_pct": float(100 * np.mean(np.any(steps > np.radians(10), axis=1))), "frames": int(b - a)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="mamma_3a_rawtri")
    ap.add_argument("--retargeter", default="gmr", choices=("gmr", "keypoint_ik"))
    a = ap.parse_args(argv)
    from ..runtime.vision_process import load_log
    log = load_log(OUTPUT_ROOT / "vision" / a.run / "log.npz")
    t = np.asarray(log["t_capture_s"], dtype=np.float64)
    q_true, st_true = retarget(proxy_skeletons(log), a.retargeter)
    perception = [("none", "none", None), ("oe b64 (current)", "one_euro", {"min_cutoff_hz": 1.0, "beta_s_per_m": 64.0}),
                  ("oe b16", "one_euro", {"min_cutoff_hz": 1.0, "beta_s_per_m": 16.0}),
                  ("oe b4", "one_euro", {"min_cutoff_hz": 1.0, "beta_s_per_m": 4.0})]
    controller = [("none", 0.0)] + [("ema", x) for x in (0.05, 0.1, 0.15, 0.2)] + \
                 [("cd2", x) for x in (0.03, 0.05, 0.07, 0.1)] + [("group", x) for x in (0.04, 0.06, 0.08)]
    results = {}
    for plabel, mode, oe in perception:
        q, st = retarget(refilter(log, mode, oe), a.retargeter)
        tracking = st == "tracking"
        mask = tracking & (st_true == "tracking")
        for kind, tau in controller:
            name = f"{plabel} + ctrl {kind}{'' if kind == 'none' else f' {tau:g}s'}"
            results[name] = score(t, ctrl_filter(t, q, tracking, kind, tau), q_true, mask)
    best = min(v["rmse_deg"] for v in results.values())
    tied = {k: v for k, v in results.items() if v["rmse_deg"] <= 1.02 * best}
    sel = min(tied, key=lambda k: (tied[k]["lag_s"], tied[k]["rmse_deg"]))
    cur = "oe b64 (current) + ctrl ema 0.2s"
    print(f"{'candidate':40s} {'rmse':>6s} {'lag s':>6s} {'legs':>5s} {'waist':>5s} {'arms':>5s} {'step>10':>8s}")
    for k, v in sorted(results.items(), key=lambda kv: kv[1]["rmse_deg"]):
        mark = "  <== selected" if k == sel else ("  (current default)" if k == cur else "")
        j = v["jitter_deg"]
        print(f"{k:40s} {v['rmse_deg']:6.2f} {v['lag_s']:6.2f} {j['legs']:5.2f} {j['waist']:5.2f} {j['arms']:5.2f} "
              f"{v['step_gt_10deg_pct']:7.1f}%{mark}")
    out = output_dir("closed_loop") / f"reference_filter_grid_{a.run}_{a.retargeter}.json"
    out.write_text(json.dumps({"run": a.run, "retargeter": a.retargeter, "proxy": "retargeter on zero-phase 4 Hz "
                               "low-pass of the raw points", "rule": "min rmse_deg (non-wrist, lag 0); ties within 2 % -> "
                               "smaller lag", "selected": sel, "current_default": cur, "results": results}, indent=2),
                   encoding="utf-8")
    print("written:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
