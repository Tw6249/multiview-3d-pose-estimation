"""Retarget replay (M3 kinematic mirror on recorded real data): live frame log -> keypoint_ik -> references + metrics.

Usage (vision runtime, repository root):
  OPENBLAS_NUM_THREADS=1 outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.retarget_replay \
      --asset live_frames_dqzero --segment longest [--run-name NAME] [--set key.path=JSON ...]
      [--compare-replay-refs replay_refs_raw] [--preview-frames 300 --preview-start 9000] [--collision-stride 1]

Input    a live frame log asset (eval.datasets.iter_live_frame_log: Skeleton3D per vision pass, ~30 Hz, kalman_3x3
         points, world W metres, t_capture_s = vision PTP seconds) and the reference that run published
         (logged_reference_q36, after the old gate / fallback / yaw re-zero). Frames [start, stop) are fed one at a time
         to a fresh KeypointIKRetargeter (configs/retarget_keypoint_ik.json + --set overrides).
         --segment longest: the longest run of logged tracking / recovering frames, started --lead-in frames earlier so
         the operator calibration can run on the same standing frames as the old live run.
Output   outputs/g1_teleop/retarget/<run>/references.npz: t_s (T,), seq (T,), q36 (T, 36), dq35 (T, 35),
         status_code (T,) (contracts REFERENCE_STATUS_CODES), solve_ms (T,), logged_q36 (T, 36), logged_tracking (T,)
         and metrics.json:
           status_fraction (new) and logged_status_fraction (old run, same frames); solve_ms latency summaries;
           jitter per joint group on contiguous tracking runs (split at gaps > 1.5 x median dt, runs shorter than
           --min-run frames skipped): rms_above_cutoff (zero-phase Butterworth order 4 at 5 Hz; RMS over the group's
           joints) and frame_jump_p99 (max over the group's joints of the per-joint p99 |q[t] - q[t-1]|), for the new
           reference AND for the logged reference on its own tracking runs of the same frames;
           comparison vs the logged reference on frames where both are tracking: joint RMSE / p99 per group, root height
           and tilt differences, yaw difference spread after removing its median (the old run re-zeroed yaw and xy),
           best lag over 0..0.3 s (eval.metrics.best_lag) on the longest common run;
           optional comparison vs a replay_refs asset (old IK rebuilt offline, matched by time);
           self-collision minimum signed distance over the IK's collision geom pairs at the output pose (and at the
           logged pose): percentiles, fraction < 0, fraction <= minimum_distance_m, fraction exactly 0.0;
           calibration result, held-group / arm-gate / body-frame reason counts, effective overrides, asset hashes.
         Optional preview.mp4 (retargeting/preview.py, MUJOCO_GL=egl).
Labels   Replay of recorded live data, kinematic reference only: no dynamics, no controller, not a real-robot result.
         The logged reference is not ground truth; differences are disagreements, not errors.
Failure  missing asset -> AssetMissing; wrong asset hash -> AssetHashMismatch; any exception of the retargeter
         propagates (the run is invalid, nothing is hidden); empty tracking -> metrics with NaN / empty sections.
Verified g1_teleop/tests/test_retarget_replay_tool.py (short window, output files, metric keys, preview in a subprocess).
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                           # noqa: E402
import collections                                        # noqa: E402
import copy                                               # noqa: E402
import json                                               # noqa: E402
import math                                               # noqa: E402
import time                                               # noqa: E402

import mujoco                                             # noqa: E402
import numpy as np                                        # noqa: E402

from ..assets import asset_entry, asset_path, output_dir  # noqa: E402
from ..config import REPO_ROOT, load_config               # noqa: E402
from ..contracts.conventions import quat_angle_rad, tilt_rad_from_quat_wxyz, yaw_from_quat_wxyz  # noqa: E402
from ..contracts.messages import REFERENCE_STATUS_CODES, VALID_TRACKING_STATUS  # noqa: E402
from ..eval import metrics as M                           # noqa: E402
from ..eval.datasets import iter_live_frame_log, load_replay_refs  # noqa: E402
from ..retargeting.keypoint_ik import KeypointIKRetargeter  # noqa: E402

PKG = "retarget"


def set_by_path(cfg: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        if k not in d or not isinstance(d[k], dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def parse_overrides(items) -> dict:
    out = {}
    for item in items or ():
        if "=" not in item:
            raise SystemExit(f"--set expects key.path=JSON, got {item!r}")
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def longest_logged_run(asset: str) -> tuple[int, int]:
    best, cur = (0, -1), None
    for fr in iter_live_frame_log(asset):
        if fr.logged_status in VALID_TRACKING_STATUS:
            cur = (fr.index, fr.index) if cur is None else (cur[0], fr.index)
            if cur[1] - cur[0] > best[1] - best[0]:
                best = cur
        else:
            cur = None
    return best


def runs(mask: np.ndarray, t: np.ndarray, max_gap_s: float, min_len: int) -> list[tuple[int, int]]:
    """[(a, b)) index runs where mask holds and consecutive samples are <= max_gap_s apart; shorter runs dropped."""
    out, a = [], None
    for k in range(len(mask)):
        if mask[k] and (a is None or t[k] - t[k - 1] <= max_gap_s):
            a = k if a is None else a
            continue
        if a is not None and k - a >= min_len:
            out.append((a, k))
        a = k if mask[k] else None
    if a is not None and len(mask) - a >= min_len:
        out.append((a, len(mask)))
    return out


def jitter(q36: np.ndarray, run_list, fs: float, groups: dict, cutoff_hz: float = 5.0) -> dict:
    if not run_list:
        return {"n_runs": 0, "n_samples": 0}
    joints = q36[:, 7:]
    sq = np.zeros(joints.shape[1])
    n = 0
    diffs = []
    for a, b in run_list:
        x = joints[a:b]
        r = M.rms_above_cutoff(x, fs, cutoff_hz)
        sq += r ** 2 * (b - a)
        n += b - a
        diffs.append(np.abs(np.diff(x, axis=0)))
    rms = np.sqrt(sq / n)
    p99 = np.percentile(np.concatenate(diffs, axis=0), 99, axis=0)
    out = {"n_runs": len(run_list), "n_samples": int(n), "cutoff_hz": cutoff_hz, "fs_hz": fs, "groups": {}}
    for g, idx in groups.items():
        out["groups"][g] = {"rms_above_cutoff_rad": float(np.sqrt(np.mean(rms[idx] ** 2))),
                            "frame_jump_p99_rad": float(np.max(p99[idx]))}
    out["all_joints"] = {"rms_above_cutoff_rad": float(np.sqrt(np.mean(rms ** 2))),
                         "frame_jump_p99_rad": float(np.max(p99))}
    return out


def compare(qa: np.ndarray, qb: np.ndarray, both: np.ndarray, t: np.ndarray, fs: float, groups: dict,
            max_gap_s: float) -> dict:
    k = np.flatnonzero(both)
    if k.size == 0:
        return {"n_frames": 0}
    d = qa[k, 7:] - qb[k, 7:]
    out = {"n_frames": int(k.size), "groups": {}}
    for g, idx in groups.items():
        out["groups"][g] = {"rmse_rad": float(np.sqrt(np.mean(d[:, idx] ** 2))),
                            "p99_abs_rad": float(np.percentile(np.abs(d[:, idx]), 99)),
                            "max_abs_rad": float(np.max(np.abs(d[:, idx])))}
    out["all_joints_rmse_rad"] = float(np.sqrt(np.mean(d ** 2)))
    dz = qa[k, 2] - qb[k, 2]
    out["root_z_diff_m"] = {"median": float(np.median(dz)), "p95_abs": float(np.percentile(np.abs(dz), 95))}
    tilt = np.array([tilt_rad_from_quat_wxyz(qa[i, 3:7]) - tilt_rad_from_quat_wxyz(qb[i, 3:7]) for i in k])
    out["root_tilt_diff_rad"] = {"median": float(np.median(tilt)), "p95_abs": float(np.percentile(np.abs(tilt), 95))}
    dyaw = np.unwrap(np.array([yaw_from_quat_wxyz(qa[i, 3:7]) - yaw_from_quat_wxyz(qb[i, 3:7]) for i in k]))
    out["root_yaw_diff_rad"] = {"median_offset": float(np.median(dyaw)),
                                "p95_abs_after_offset": float(np.percentile(np.abs(dyaw - np.median(dyaw)), 95))}
    rl = runs(both, t, max_gap_s, 30)
    if rl:
        a, b = max(rl, key=lambda r: r[1] - r[0])
        lag, rmse = M.best_lag(qb[a:b, 7:], qa[a:b, 7:], fs, max_lag_s=0.3)
        out["best_lag"] = {"lag_s_positive_means_new_lags": float(lag), "rmse_rad": float(rmse),
                           "rmse_at_lag0_rad": float(np.sqrt(np.mean((qa[a:b, 7:] - qb[a:b, 7:]) ** 2))),
                           "run_frames": int(b - a)}
    return out


def collision_stats(model, pairs, q36: np.ndarray, mask: np.ndarray, stride: int, min_dist: float,
                    distmax: float = 0.1) -> dict:
    data = mujoco.MjData(model)
    fromto = np.empty(6)
    dmin, argmin = [], collections.Counter()
    name = lambda g: model.body(int(model.geom_bodyid[g])).name          # noqa: E731
    for k in np.flatnonzero(mask)[::max(1, int(stride))]:
        data.qpos[:] = q36[k]
        q = data.qpos[3:7]
        data.qpos[3:7] = q / np.linalg.norm(q)
        mujoco.mj_kinematics(model, data)
        best, bp = distmax, None
        for g1, g2 in pairs:
            dist = float(mujoco.mj_geomDistance(model, data, int(g1), int(g2), distmax, fromto))
            if dist < best:
                best, bp = dist, (g1, g2)
        dmin.append(best)
        if bp is not None:
            argmin[f"{name(bp[0])}|{name(bp[1])}"] += 1
    if not dmin:
        return {"n_frames": 0}
    v = np.array(dmin)
    pc = np.percentile(v, [0, 1, 5, 50])
    return {"n_frames": int(v.size), "stride": int(stride), "distmax_m": distmax,
            "min_m": float(pc[0]), "p1_m": float(pc[1]), "p5_m": float(pc[2]), "p50_m": float(pc[3]),
            "fraction_negative": float(np.mean(v < 0.0)), "fraction_exact_zero": float(np.mean(v == 0.0)),
            "fraction_below_minimum_distance": float(np.mean(v <= min_dist)), "minimum_distance_m": min_dist,
            "most_frequent_closest_pairs": argmin.most_common(5)}


def fractions(values) -> dict:
    c = collections.Counter(values)
    n = max(1, sum(c.values()))
    return {k: c[k] / n for k in sorted(c)}


def run(args) -> dict:
    cfg = load_config("retarget_keypoint_ik")
    overrides = parse_overrides(args.set)
    for k, v in overrides.items():
        set_by_path(cfg, k, v)
    if args.segment == "longest":
        a, b = longest_logged_run(args.asset)
        start, stop = max(0, a - args.lead_in), b + 1
    else:
        start, stop = args.start, args.stop
    rt = KeypointIKRetargeter(copy.deepcopy(cfg))
    stats: dict = {}
    T, SEQ, Q, DQ, ST, MS, LQ, LST = [], [], [], [], [], [], [], []
    held, arm_rej, frame_reasons, hold_reasons = (collections.Counter() for _ in range(4))
    calib_events = []
    t_wall = time.perf_counter()
    for fr in iter_live_frame_log(args.asset, start=start, stop=stop, stats=stats):
        ref = rt.step(fr.skeleton)
        ref.validate()
        dg = rt.last_diagnostics
        T.append(ref.t_capture_s)
        SEQ.append(ref.seq)
        Q.append(ref.to_q36())
        DQ.append(ref.to_dq35())
        ST.append(ref.status)
        MS.append(dg.solve_ms)
        LQ.append(fr.logged_reference_q36)
        LST.append(fr.logged_status)
        if dg.calibration is not None and (dg.calibration.just_calibrated or dg.calibration.recalibrated):
            calib_events.append({"frame": fr.index, "t_s": ref.t_capture_s, "just_calibrated":
                                 dg.calibration.just_calibrated, "restart_reason": dg.calibration.recalibrated})
        if ref.status == "tracking":
            held.update(dg.held_groups)
            arm_rej.update(dg.arm_rejected)
        elif ref.status == "no_valid_reference":
            hold_reasons.update(dg.reasons)
        frame_reasons.update(f"{k}:{v}" for k, v in dg.body_frame_reasons.items())
    wall_s = time.perf_counter() - t_wall
    t = np.array(T)
    q36, dq35, lq = np.array(Q), np.array(DQ), np.array(LQ)
    for i in range(lq.shape[0]):                        # logged quaternions are rounded to 5 decimals
        lq[i, 3:7] /= np.linalg.norm(lq[i, 3:7])
    status = np.array(ST)
    trk = np.isin(status, VALID_TRACKING_STATUS)
    ltrk = np.isin(np.array(LST), VALID_TRACKING_STATUS)
    dt = np.diff(t)
    fs = float(1.0 / np.median(dt)) if dt.size else math.nan
    max_gap = 1.5 / fs if dt.size else math.inf
    spec = rt.spec
    groups = {g: spec.group_indices(g) for g in spec.groups}
    run_new = runs(trk, t, max_gap, args.min_run)
    run_old = runs(ltrk, t, max_gap, args.min_run)
    col_cfg = cfg.get("self_collision_avoidance") or {}
    pairs = rt.collision_limit.geom_id_pairs if rt.collision_limit is not None else []
    if not pairs:                                       # report distances over the default pairs even if disabled
        import mink
        from ..retargeting.robot_model import collision_group_geom_pairs
        group_pairs = collision_group_geom_pairs(rt.model, cfg["robot"]["collision_body_groups"],
                                                 cfg["robot"]["collision_group_pairs"])
        pairs = mink.CollisionAvoidanceLimit(rt.model, geom_pairs=group_pairs).geom_id_pairs
    min_dist = float(col_cfg.get("minimum_distance_m", 0.015))
    res = rt.calibration.result
    out = {
        "label": "REPLAY of recorded live frames through the g1_teleop keypoint_ik retargeter; kinematic reference "
                 "only (no dynamics, no controller); not a real-robot result. The logged reference is the old "
                 "pipeline's output, not ground truth.",
        "asset": args.asset, "asset_sha256": asset_entry(args.asset).get("sha256"),
        "frames": {"start": start, "stop": stop, "n": int(len(t)), "bad_lines": int(stats.get("bad_lines", 0)),
                   "t_first_s": float(t[0]) if len(t) else math.nan, "t_last_s": float(t[-1]) if len(t) else math.nan,
                   "fs_hz_median": fs, "gaps_over_1p5_dt": int(np.sum(dt > max_gap)) if dt.size else 0},
        "overrides": overrides,
        "native_ccd_disabled": bool(rt.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)),
        "wall_s": wall_s,
        "status_fraction": fractions(ST),
        "logged_status_fraction": fractions(LST),
        "solve_ms_all": M.latency_summary(MS),
        "solve_ms_tracking": M.latency_summary(np.array(MS)[status == "tracking"]),
        "calibration": None if res is None else {
            "scale": res.scale, "floor_offset_m": res.floor_offset_m, "n_samples": res.n_samples,
            "t_start_s": res.t_start_s, "t_end_s": res.t_end_s, "standing_hip_height_m": res.standing_hip_height_m,
            "human_leg_length_m": res.human_leg_length_m, "robot_leg_length_m": res.robot_leg_length_m},
        "calibration_events": calib_events,
        "calibration_restarts": rt.calibration.n_restarts,
        "jitter_new": jitter(q36, run_new, fs, groups),
        "jitter_logged": jitter(lq, run_old, fs, groups),
        "vs_logged_reference": compare(q36, lq, trk & ltrk, t, fs, groups, max_gap),
        "self_collision_new": collision_stats(rt.model, pairs, q36, trk, args.collision_stride, min_dist),
        "self_collision_logged": collision_stats(rt.model, pairs, lq, ltrk, args.collision_stride, min_dist),
        "held_group_fraction_of_tracking": {k: v / max(1, int(trk.sum())) for k, v in sorted(held.items())},
        "arm_gate_rejections_of_tracking": {k: v / max(1, int(trk.sum())) for k, v in sorted(arm_rej.items())},
        "no_valid_reference_reasons": dict(hold_reasons.most_common()),
        "body_frame_reasons_all_frames": dict(frame_reasons.most_common()),
    }
    if args.compare_replay_refs:
        segs = load_replay_refs(args.compare_replay_refs)
        by_t = {}
        for _seg, (ts, qs) in segs.items():
            for tt, qq in zip(ts, qs):
                by_t[round(float(tt), 4)] = qq
        rq = np.full_like(q36, np.nan)
        have = np.zeros(len(t), dtype=bool)
        for i, tt in enumerate(t):
            qq = by_t.get(round(float(tt), 4))
            if qq is not None:
                rq[i], have[i] = qq, True
        out[f"vs_{args.compare_replay_refs}"] = compare(q36, np.where(have[:, None], rq, 0.0), trk & have, t, fs,
                                                        groups, max_gap)
        out[f"vs_{args.compare_replay_refs}"]["asset_sha256"] = asset_entry(args.compare_replay_refs).get("sha256")
    run_dir = output_dir(PKG, args.run_name or f"{args.asset}_{start}_{stop}")
    np.savez_compressed(run_dir / "references.npz", t_s=t, seq=np.array(SEQ), q36=q36, dq35=dq35,
                        status_code=np.array([REFERENCE_STATUS_CODES[s] for s in ST], dtype=np.int64),
                        solve_ms=np.array(MS), logged_q36=lq, logged_tracking=ltrk)
    if args.preview_frames > 0:
        from ..retargeting.preview import render_reference_video
        i0 = int(np.searchsorted(np.array(SEQ), args.preview_start)) if args.preview_start is not None else 0
        i1 = min(len(t), i0 + args.preview_frames)
        path = render_reference_video(q36[i0:i1], run_dir / "preview.mp4", model=rt.model, status=ST[i0:i1],
                                      fps=round(fs) if math.isfinite(fs) else 30.0)
        try:
            shown = str(path.relative_to(REPO_ROOT))
        except ValueError:
            shown = str(path)
        out["preview"] = {"path": shown, "frames": int(i1 - i0), "first_seq": int(SEQ[i0]) if i1 > i0 else None}
    (run_dir / "metrics.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    out["run_dir"] = str(run_dir)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--asset", default="live_frames_dqzero")
    ap.add_argument("--segment", choices=("longest", "range"), default="range")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--lead-in", type=int, default=120, help="frames before a --segment longest run (calibration)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--set", action="append", default=[], help="config override key.path=JSON (repeatable)")
    ap.add_argument("--min-run", type=int, default=60, help="shortest tracking run (frames) used for jitter")
    ap.add_argument("--compare-replay-refs", default=None, help="replay_refs asset to compare with (by time)")
    ap.add_argument("--collision-stride", type=int, default=1)
    ap.add_argument("--preview-frames", type=int, default=0)
    ap.add_argument("--preview-start", type=int, default=None, help="log frame index (seq) of the first preview frame")
    args = ap.parse_args(argv)
    asset_path(args.asset)                                # fail early on a missing / modified log
    out = run(args)
    brief = {k: out[k] for k in ("frames", "status_fraction", "solve_ms_tracking", "calibration")}
    brief["jitter_new_all"] = out["jitter_new"].get("all_joints")
    brief["jitter_logged_all"] = out["jitter_logged"].get("all_joints")
    brief["vs_logged_all_rmse_rad"] = out["vs_logged_reference"].get("all_joints_rmse_rad")
    print(json.dumps(brief, indent=1, default=float))
    print("written:", out["run_dir"])


if __name__ == "__main__":
    main()
