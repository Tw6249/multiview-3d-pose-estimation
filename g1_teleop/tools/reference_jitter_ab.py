"""Where does the jitter of the PUBLISHED reference come from, and what removes it? Offline A/B on one recorded vision
run: the run's own triangulated keypoints are re-filtered with alternative perception temporal filters, then retargeted
with the configured GMR (and keypoint_ik as reference). New file.

  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.reference_jitter_ab --run mamma_3a_gmr

Why: on the MAMMA replay the One Euro filter of perception_3d.json (min_cutoff 1 Hz, beta 64 s/m, selected 2026-11-11
in simulation with iid pixel noise at 60 Hz) opens its cutoff to 40 Hz (p50) at a pelvis speed of 0.6 m/s, i.e. above
the 15 Hz Nyquist limit of 30 Hz video: during motion it does not filter at all, and keypoint noise reaches the
retargeter unfiltered.
Input:  outputs/g1_teleop/vision/<run>/log.npz (points_m = One Euro OUTPUT of the run, valid, n_views, reproj_px,
        fresh = triangulated this frame). The raw triangulation is not logged; the fresh One Euro output is used as
        the "measurement" for the alternatives (an approximation: the alternatives therefore see slightly smoothed
        input; it cannot add jitter). Frames with tracking_state LOST are passed as they were (the retargeter holds).
Variants: perception filter as run (one_euro 1 / 64), one_euro with lower beta (16, 4), kalman_3x3, and the reference
        EMA tau 0.1 / 0.2 s applied to the GMR output (what the controller does) for comparison.
Metrics (offline, zero-phase analysis filters): per joint group >5 Hz RMS (deg) on the longest tracking run; share of
        frames with a body-joint step > 10 deg; lag of the reference vs the as-run reference (best lag, 0-0.4 s).
Output: outputs/g1_teleop/vision/<run>/reference_jitter_ab.json; table on stdout. REPLAY ONLY, no physics.
"""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np

from ..assets import OUTPUT_ROOT
from ..config import load_config
from ..contracts.messages import Skeleton3D
from ..eval.metrics import best_lag, rms_above_cutoff

G = {"legs": list(range(12)), "waist": [12, 13, 14], "arms": [15, 16, 17, 18, 22, 23, 24, 25],
     "wrists": [19, 20, 21, 26, 27, 28]}
NONWRIST = [i for i in range(29) if i not in G["wrists"]]


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    best, k = (0, 0), 0
    while k < mask.size:
        if mask[k]:
            j = k
            while j < mask.size and mask[j]:
                j += 1
            if j - k > best[1] - best[0]:
                best = (k, j)
            k = j
        else:
            k += 1
    return best


def refilter(log: dict, mode: str, one_euro: dict | None) -> list[Skeleton3D]:
    from ..perception_3d.temporal_filter import TemporalFilter3D
    cfg = copy.deepcopy(load_config("perception_3d")["temporal_filter"])
    cfg["mode"] = mode
    if one_euro:
        cfg["one_euro"] = {**cfg["one_euro"], **one_euro}
    f = TemporalFilter3D(cfg) if mode != "as_run" else None
    out = []
    pts, valid, fresh = log["points_m"], log["valid"], log["fresh"]
    for k in range(pts.shape[0]):
        p, v = pts[k].copy(), valid[k].copy()
        state = str(log["tracking_state"][k])
        nv = np.asarray(log["n_views"][k], dtype=np.int64)
        rp = np.asarray(log["reproj_px"][k], dtype=np.float64)
        if f is not None:
            meas_ok = fresh[k] & v
            r = f.process(np.where(meas_ok[:, None], p, np.nan), meas_ok, float(log["t_capture_s"][k]))
            p = np.where(r.valid[:, None], r.points_m, np.nan)
            v = r.valid.copy()
        nv = np.where(v, nv, 0)
        rp = np.where(v & (nv >= 2), rp, np.nan)
        out.append(Skeleton3D(seq=int(log["seq"][k]), t_capture_s=float(log["t_capture_s"][k]), points_m=p, valid=v,
                              n_views=nv, reproj_px=rp, tracking_state=state, filtered=mode, backend="replay"))
    return out


def retarget(skeletons, kind: str) -> tuple[np.ndarray, np.ndarray]:
    if kind == "gmr":
        from ..retargeting.gmr_backend import GmrRetargeter
        r = GmrRetargeter()
    else:
        from ..retargeting.keypoint_ik import KeypointIKRetargeter
        r = KeypointIKRetargeter()
    q, st = [], []
    for sk in skeletons:
        ref = r.step(sk)
        q.append(ref.to_q36())
        st.append(ref.status)
    return np.asarray(q), np.asarray(st)


def metrics(q36: np.ndarray, a: int, b: int, ref_q36: np.ndarray | None = None) -> dict:
    q = q36[a:b, 7:]
    out = {g: float(np.degrees(np.sqrt(np.mean(rms_above_cutoff(q[:, i], 30.0, 5.0) ** 2)))) for g, i in G.items()}
    steps = np.abs(np.diff(q, axis=0))
    out["frames_body_step_gt_10deg_pct"] = float(100 * np.mean(np.any(steps[:, NONWRIST] > np.radians(10), axis=1)))
    if ref_q36 is not None:
        lag, rmse = best_lag(ref_q36[a:b, 7:][:, NONWRIST], q[:, NONWRIST], 30.0, 0.4)
        out["lag_vs_as_run_s"], out["rmse_vs_as_run_deg"] = lag, float(np.degrees(rmse))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="mamma_3a_gmr")
    a = ap.parse_args(argv)
    from ..runtime.vision_process import load_log
    from ..wbc_deploy.reference_guard import CausalReferencePoseFilter
    log = load_log(OUTPUT_ROOT / "vision" / a.run / "log.npz")
    variants = [("as_run (one_euro 1 Hz / beta 64)", "as_run", None),
                ("one_euro beta 16", "one_euro", {"beta_s_per_m": 16.0}),
                ("one_euro beta 4", "one_euro", {"beta_s_per_m": 4.0}),
                ("kalman_3x3", "kalman_3x3", None)]
    results, base = {}, None
    for label, mode, oe in variants:
        sks = refilter(log, mode, oe)
        for kind in ("gmr", "keypoint_ik"):
            q36, st = retarget(sks, kind)
            if base is None:
                base_st = st
            mask = st == "tracking"
            if label.startswith("as_run") and kind == "gmr":
                base = q36
                run = longest_run(mask)
            results[f"{label} | {kind}"] = metrics(q36, *run, ref_q36=base)
            if label.startswith("as_run") and kind == "gmr":
                t = np.asarray(log["t_capture_s"], dtype=np.float64)
                for tau in (0.1, 0.2):
                    f = CausalReferencePoseFilter(tau)
                    qf = np.asarray([f.step(q36[k], float(t[k]), bool(mask[k])) if mask[k] else q36[k]
                                     for k in range(t.size)])
                    qf = np.asarray([x if x is not None else q36[k] for k, x in enumerate(qf)])
                    results[f"{label} | gmr + reference EMA {tau} s"] = metrics(qf, *run, ref_q36=base)
    print(f"longest tracking run of the as-run GMR stream: frames {run[0]}-{run[1] - 1} ({(run[1] - run[0]) / 30:.1f} s)")
    print(f"{'variant':58s} {'legs':>5s} {'waist':>5s} {'arms':>5s} {'wrist':>5s} {'step>10deg':>10s} {'lag s':>6s} {'rmse deg':>8s}")
    for name, r in results.items():
        print(f"{name:58s} {r['legs']:5.2f} {r['waist']:5.2f} {r['arms']:5.2f} {r['wrists']:5.2f} "
              f"{r['frames_body_step_gt_10deg_pct']:9.1f}% {r.get('lag_vs_as_run_s', float('nan')):6.2f} "
              f"{r.get('rmse_vs_as_run_deg', float('nan')):8.2f}")
    out = OUTPUT_ROOT / "vision" / a.run / "reference_jitter_ab.json"
    out.write_text(json.dumps({"label": "REPLAY ONLY (no physics). Units: deg of >5 Hz RMS per joint group on the "
                                        "longest tracking run; lag / rmse vs the as-run GMR reference.",
                               "run": [int(run[0]), int(run[1])], "results": results}, indent=2), encoding="utf-8")
    print("written:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
