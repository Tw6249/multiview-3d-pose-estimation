"""Perception of a vision run on an MPI-INF-3DHP sequence against the dataset's 3D ground truth. New file (2026-11-12).

  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.eval_mpi3dhp --run seq2_upright [--dir data/Seq2]

Input    outputs/g1_teleop/vision/<run>/log.npz (tools/run_vision.py --source mpi3dhp): per frame seq (= dataset frame
         index), points_m (27, 3) in W, valid, n_views, tracking_state, pub_status, q36_pub.
         Ground truth: runtime/source_mpi3dhp.load_ground_truth (annot.mat, markerless mocap, 28 joints, W, metres).
Compared the 12 limb joints present in both skeletons (source_mpi3dhp.GT_TO_KEYPOINT). The definitions differ (mocap
         joint centres vs COCO surface keypoints), so the raw distance contains a definition offset of centimetres.
         Therefore three numbers per joint:
           error_mm      |ours - GT| median / p95 over valid frames (definition offset included);
           offset_mm     length of the median error vector expressed in the pelvis heading frame (the constant part);
           noise_mm      RMS of the > 5 Hz part of the error signal (zero-phase Butterworth, eval.metrics): what the
                         pipeline adds as jitter. A definition offset moves with the body, far below 5 Hz.
         Also: fraction of frames valid, views per joint, tracking states, the best lag of ours against the ground truth
         (a frame offset between videos and annotation would show here), and for the published robot reference the
         share of frames with a body-joint step above 10 deg and the largest steps.
Output   outputs/g1_teleop/vision/<run>/eval_gt.json and a table on stdout. OFFLINE ANALYSIS (non-causal filters);
         nothing here feeds the pipeline. The ground truth itself is a markerless-mocap estimate, not a marker system.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ..assets import OUTPUT_ROOT
from ..contracts.keypoints import KP
from ..contracts.robot_spec import load_robot_spec
from ..eval.metrics import best_lag, rms_above_cutoff
from .filter_select import runs_of


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--dir", default=None, help="sequence folder (default: asset mpi3dhp_seq2)")
    a = ap.parse_args(argv)
    from ..runtime.source_mpi3dhp import GT_JOINTS, GT_TO_KEYPOINT, MPI3DHP_FPS, load_ground_truth
    from ..runtime.vision_process import load_log
    run_dir = OUTPUT_ROOT / "vision" / a.run
    L = load_log(run_dir / "log.npz")
    gt = load_ground_truth(a.dir)
    seq = np.asarray(L["seq"], dtype=np.int64)
    P = np.asarray(L["points_m"], dtype=np.float64)
    valid = np.asarray(L["valid"], dtype=bool)
    nv = np.asarray(L["n_views"], dtype=np.int64)
    G = gt["points_w"][seq]
    gi = {n: i for i, n in enumerate(GT_JOINTS)}
    fs = MPI3DHP_FPS
    # pelvis heading frame of the ground truth (x = forward, y = left, z = up) to express the constant offsets
    lat = G[:, gi["left_hip"]] - G[:, gi["right_hip"]]
    lat[:, 2] = 0.0
    lat /= np.linalg.norm(lat, axis=1, keepdims=True)
    up = np.array([0.0, 0.0, 1.0])
    fwd = np.cross(lat, up)
    rows, lags = {}, []
    for g_name, k_name in GT_TO_KEYPOINT.items():
        j = KP[k_name]
        ok = valid[:, j] & np.all(np.isfinite(P[:, j]), axis=1)
        e = P[:, j] - G[:, gi[g_name]]
        d = np.linalg.norm(e, axis=1)
        local = np.stack([np.einsum("ij,ij->i", e, fwd), np.einsum("ij,ij->i", e, lat), e[:, 2]], axis=1)
        noise, n_noise = 0.0, 0
        for s0, s1 in runs_of(ok):
            if s1 - s0 >= 50:
                r = rms_above_cutoff(e[s0:s1], fs, 5.0)
                noise += float(np.sum(r ** 2)) * (s1 - s0)
                n_noise += s1 - s0
                lag, _ = best_lag(G[s0:s1, gi[g_name]], P[s0:s1, j], fs, 0.2)
                lags.append((lag, s1 - s0))
        rows[k_name] = {"valid_fraction": float(np.mean(ok)),
                        "error_mm_median": float(np.median(d[ok]) * 1e3) if ok.any() else None,
                        "error_mm_p95": float(np.percentile(d[ok], 95) * 1e3) if ok.any() else None,
                        "offset_mm": float(np.linalg.norm(np.median(local[ok], axis=0)) * 1e3) if ok.any() else None,
                        "offset_fwd_left_up_mm": [float(x * 1e3) for x in np.median(local[ok], axis=0)] if ok.any()
                        else None,
                        "noise_mm": float(np.sqrt(noise / n_noise) * 1e3) if n_noise else None,
                        "views_2_3_4_fraction": [float(np.mean(nv[ok, j] == v)) for v in (2, 3, 4)] if ok.any()
                        else None}
    st = np.asarray(L["tracking_state"]).astype(str)
    pub = np.asarray(L["pub_status"]).astype(str)
    q = np.asarray(L["q36_pub"], dtype=np.float64)
    spec = load_robot_spec()
    nonwrist = [i for i, n in enumerate(spec.joint_names) if "wrist" not in n]
    trk = pub == "tracking"
    step = np.degrees(np.abs(np.diff(q[:, 7:], axis=0))[:, nonwrist])
    both = trk[1:] & trk[:-1]
    worst = np.argsort(-step.max(axis=1) * both)[:8]
    out = {"run": a.run, "frames": int(seq.size), "seq_first_last": [int(seq[0]), int(seq[-1])], "fps": fs,
           "tracking_state": {s: int(np.sum(st == s)) for s in sorted(set(st.tolist()))},
           "pub_status": {s: int(np.sum(pub == s)) for s in sorted(set(pub.tolist()))},
           "lag_frames_weighted": float(sum(l * n for l, n in lags) / max(1, sum(n for _, n in lags)) * fs) if lags
           else None,
           "joints": rows,
           "reference": {"frames_step_gt_10deg_pct": float(100 * np.mean(step[both].max(axis=1) > 10.0)) if both.any()
                         else None,
                         "frames_step_gt_20deg_pct": float(100 * np.mean(step[both].max(axis=1) > 20.0)) if both.any()
                         else None,
                         "worst_steps": [{"seq": int(seq[k + 1]), "deg": float(step[k].max()),
                                          "joint": spec.joint_names[nonwrist[int(step[k].argmax())]]} for k in worst]},
           "note": "ground truth = MPI-INF-3DHP markerless mocap; error contains the keypoint-definition offset; "
                   "noise = > 5 Hz RMS of the error signal (offline, zero phase)"}
    (run_dir / "eval_gt.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"run {a.run}: {seq.size} frames (dataset {seq[0]}-{seq[-1]}), tracking {out['tracking_state']}, published "
          f"{out['pub_status']}, lag {out['lag_frames_weighted']:.2f} frames")
    print(f"{'joint':15s} {'valid':>6s} {'err med':>8s} {'p95':>7s} {'offset':>7s} {'noise':>6s}  views 2/3/4")
    for k, r in rows.items():
        if r["error_mm_median"] is None:
            print(f"{k:15s} {r['valid_fraction']:6.2f}   (never valid)")
            continue
        v = r["views_2_3_4_fraction"]
        print(f"{k:15s} {r['valid_fraction']:6.2f} {r['error_mm_median']:7.1f}  {r['error_mm_p95']:6.1f}  {r['offset_mm']:6.1f} "
              f"{r['noise_mm'] if r['noise_mm'] is not None else float('nan'):6.2f}  {v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f}")
    ref = out["reference"]
    print(f"published reference: frames with a body-joint step > 10 deg {ref['frames_step_gt_10deg_pct']:.1f} %, "
          f"> 20 deg {ref['frames_step_gt_20deg_pct']:.1f} %; worst: "
          + ", ".join(f"{w['deg']:.0f} deg {w['joint'].replace('_joint', '')}@{w['seq']}" for w in ref["worst_steps"][:5]))
    print("written:", run_dir / "eval_gt.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
