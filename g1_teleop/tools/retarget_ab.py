"""Retarget A/B (route 4A vs the baseline, 重构方案 §4.2): the same recorded live frame log through keypoint_ik and gmr.

Usage (vision runtime, repository root):
  OPENBLAS_NUM_THREADS=1 outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.retarget_ab \
      --asset live_frames_dqzero --segment longest [--run-name NAME] [--gmr-set key.path=JSON ...]
      [--kp-set key.path=JSON ...] [--collision-stride 1] [--preview-frames 300 --preview-start 9000]

Input    a live frame log asset (eval.datasets.iter_live_frame_log: one Skeleton3D per vision pass, ~30 Hz, kalman_3x3
         points, world W metres, t_capture_s = vision PTP seconds). Frames [start, stop) are fed one at a time to a
         fresh KeypointIKRetargeter (configs/retarget_keypoint_ik.json + --kp-set) and a fresh GmrRetargeter
         (configs/retarget_gmr.json + --gmr-set), interleaved per frame (the call order alternates) so both see the same
         CPU conditions. --segment longest = the longest run of logged tracking frames, started --lead-in frames earlier
         (same frames as tools/retarget_replay.py, so the operator calibration runs on the same standing frames).
Output   outputs/g1_teleop/retarget_ab/<run>/metrics.json, references.npz (t_s, seq, q36_<name> (T, 36),
         status_<name> (T,) REFERENCE_STATUS_CODES, step_ms_<name> (T,), gmr_ik_ms (T,), logged_q36 (T, 36)), optional
         preview_<name>.mp4. Metric definitions (per retargeter unless stated; "common" = frames where BOTH are
         tracking, the set every comparative number uses):
           status fractions; step wall time (perf_counter around step(), ms) on all and on common frames, GMR IK-only
             time (targets + QP iterations) and iteration counts, fraction of frames above the 30 Hz budget (33.3 ms,
             which perception shares);
           jitter per joint group on common runs (split at gaps > 1.5 x median dt, runs < --min-run frames dropped):
             rms_above_cutoff (eval.metrics, zero-phase Butterworth order 4 at 5 Hz) and frame_jump_p99
             (tools/retarget_replay.jitter, identical definitions to the retarget replay);
           joint-limit hits: fraction of common frames with a joint within --limit-tol of a spec limit (per joint,
             per group, any joint);
           self-collision: minimum signed distance over keypoint_ik's collision geom pairs at each output pose,
             measured with MuJoCo native convex collision (the IK's own query; returns exactly 0.0 for some separated
             mesh pairs, configs/retarget_keypoint_ik.json) and with libccd (mjDSBL_NATIVECCD; measured 2026-11-11 to
             return false deep penetrations, down to -0.27 m, for the two foot boxes 0.2 m apart that mj_collision and
             point sampling show separated), plus "agreed" = per pair max(native, libccd): a pair penetrates only if
             both queries say so (the conservative number to quote);
           limb-direction self-consistency: angle between the robot segment (virtual hip / shoulder of
             robot_model.retarget_geometry -> knee / ankle-pitch / elbow / wrist-yaw link origins) and the observed
             human segment (both keypoints valid with >= min_views_for_new_motion views), per side and segment;
           left/right sanity: (a) lateral order: frames where a human left/right pair (wrists, elbows, ankles, knees)
             is separated by > --lateral-min-m along the hip line; fraction where the robot pair has the same order
             along its pelvis Y axis; (b) same-side vs cross-side Pearson correlation of wrist / ankle height above the
             pelvis between human and robot; (c) correlation of the LEFT-MINUS-RIGHT height and forward (along the
             heading) differences of wrists / ankles, human vs robot: insensitive to common-mode motion (squats move
             both ankles alike, which makes (b) uninformative for ankles); a left/right swap would make it negative;
           lowest sole point z (feet vs floor); GMR vs keypoint_ik disagreement (tools/retarget_replay.compare);
             each vs the logged reference of the old run (context only, not ground truth);
           input diagnostic: rotation of the hand / foot BodyFrames between consecutive frames (perception +
             body_frames property, identical for both retargeters; explains orientation-driven chatter).
Labels   Replay of recorded live data, kinematic references only: no dynamics, no controller, not a real-robot result.
         Timing comes from a CPU shared with other jobs (load average recorded): indicative only.
Failure  missing asset -> AssetMissing; wrong hash -> AssetHashMismatch; any retargeter exception propagates (the run is
         invalid, nothing is hidden); no common tracking frame -> sections with n 0 / NaN.
Verified g1_teleop/tests/test_gmr_ab_tool.py (short window: files, keys, both retargeters tracking, metric sanity).
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                     # noqa: E402
import collections                                                  # noqa: E402
import copy                                                         # noqa: E402
import json                                                         # noqa: E402
import math                                                         # noqa: E402
import platform                                                     # noqa: E402
import time                                                         # noqa: E402

import mujoco                                                       # noqa: E402
import numpy as np                                                  # noqa: E402

from ..assets import asset_entry, output_dir                        # noqa: E402
from ..config import REPO_ROOT, load_config                         # noqa: E402
from ..contracts.conventions import quat_angle_rad                  # noqa: E402
from ..contracts.keypoints import KP                                # noqa: E402
from ..contracts.messages import REFERENCE_STATUS_CODES             # noqa: E402
from ..eval import metrics as M                                     # noqa: E402
from ..eval.datasets import iter_live_frame_log                     # noqa: E402
from ..retargeting.gmr_backend import GMR_COMMIT, GmrRetargeter     # noqa: E402
from ..retargeting.keypoint_ik import KeypointIKRetargeter          # noqa: E402
from ..retargeting.robot_model import body_name                     # noqa: E402
from .retarget_replay import (compare, fractions, jitter, longest_logged_run, parse_overrides, runs,  # noqa: E402
                              set_by_path)

PKG = "retarget_ab"
NAMES = ("keypoint_ik", "gmr")
BUDGET_30HZ_MS = 1000.0 / 30.0
SIDES = ("left", "right")
SEGMENTS = (("thigh", "hip", "knee"), ("shank", "knee", "ankle"), ("upper_arm", "shoulder", "elbow"),
            ("forearm", "elbow", "wrist"))
LATERAL_PAIRS = ("wrist", "elbow", "ankle", "knee")
HEIGHT_PAIRS = ("wrist", "ankle")


class RobotPoints:
    """Robot counterparts of the human keypoints at a q36 (robot_model.retarget_geometry definitions)."""

    def __init__(self, model, geom, bodies: dict) -> None:
        self.model, self.geom = model, geom
        self.d = mujoco.MjData(model)
        bid = lambda n: int(model.body(n).id)                       # noqa: E731
        self.pelvis, self.torso = bid(bodies["pelvis"]), bid(bodies["torso"])
        self.ids = {f"{s}_{k}": bid(body_name(bodies[t], s)) for s in SIDES
                    for k, t in (("knee", "knee"), ("ankle", "ankle"), ("elbow", "elbow"), ("wrist", "hand"),
                                 ("foot", "foot"))}

    def __call__(self, q36: np.ndarray) -> dict:
        d = self.d
        d.qpos[:] = q36
        d.qpos[3:7] = d.qpos[3:7] / np.linalg.norm(d.qpos[3:7])
        mujoco.mj_kinematics(self.model, d)
        g = self.geom
        Rp, pp = d.xmat[self.pelvis].reshape(3, 3).copy(), d.xpos[self.pelvis].copy()
        Rt, pt = d.xmat[self.torso].reshape(3, 3), d.xpos[self.torso]
        out = {"pelvis_pos": pp, "pelvis_R": Rp}
        for s in SIDES:
            out[f"{s}_hip"] = pp + Rp @ g.hip_off[s]
            out[f"{s}_shoulder"] = pt + Rt @ g.sh_off[s]
            for k in ("knee", "ankle", "elbow", "wrist"):
                out[f"{s}_{k}"] = d.xpos[self.ids[f"{s}_{k}"]].copy()
            f = self.ids[f"{s}_foot"]
            out[f"{s}_sole_min_z"] = float((d.xpos[f] + g.sole_local[s] @ d.xmat[f].reshape(3, 3).T)[:, 2].min())
        return out


def _horizontal_unit(v: np.ndarray) -> np.ndarray | None:
    w = np.array([v[0], v[1], 0.0])
    n = float(np.linalg.norm(w))
    return w / n if n > 1e-6 else None


def _stats(values) -> dict:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    p50, p95, p99 = np.percentile(v, [50, 95, 99])
    return {"n": int(v.size), "mean": float(v.mean()), "p50": float(p50), "p95": float(p95), "p99": float(p99),
            "max": float(v.max())}


def _corr(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.size < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def geometry_metrics(model, geom, bodies: dict, q36: np.ndarray, pts: np.ndarray, ok: np.ndarray, mask: np.ndarray,
                     lateral_min_m: float) -> dict:
    """Limb-direction angles, left/right sanity and sole heights on the frames of `mask` (see module docstring)."""
    rp = RobotPoints(model, geom, bodies)
    ang = {f"{s}_{seg}": [] for s in SIDES for seg, _a, _b in SEGMENTS}
    lat = {k: [] for k in LATERAL_PAIRS}
    hts = {k: [] for k in HEIGHT_PAIRS}
    diffs = {k: [] for k in HEIGHT_PAIRS}
    sole = []
    lh, rh = KP["left_hip"], KP["right_hip"]
    for k in np.flatnonzero(mask):
        r = rp(q36[k])
        p, v = pts[k], ok[k]
        sole.append(min(r["left_sole_min_z"], r["right_sole_min_z"]))
        for s in SIDES:
            for seg, a, b in SEGMENTS:
                ia, ib = KP[f"{s}_{a}"], KP[f"{s}_{b}"]
                if not (v[ia] and v[ib]):
                    continue
                uh, ur = p[ib] - p[ia], r[f"{s}_{b}"] - r[f"{s}_{a}"]
                nh, nr = float(np.linalg.norm(uh)), float(np.linalg.norm(ur))
                if nh > 1e-6 and nr > 1e-6:
                    ang[f"{s}_{seg}"].append(math.degrees(math.acos(float(np.clip(uh @ ur / (nh * nr), -1.0, 1.0)))))
        if not (v[lh] and v[rh]):
            continue
        yh, yr = _horizontal_unit(p[lh] - p[rh]), _horizontal_unit(r["pelvis_R"][:, 1])
        mid_z = 0.5 * (p[lh, 2] + p[rh, 2])
        for key in LATERAL_PAIRS:
            il, ir = KP[f"left_{key}"], KP[f"right_{key}"]
            if v[il] and v[ir] and yh is not None and yr is not None:
                lat[key].append((float((p[il] - p[ir]) @ yh), float((r[f"left_{key}"] - r[f"right_{key}"]) @ yr)))
        fh = None if yh is None else np.cross(yh, [0.0, 0.0, 1.0])            # human heading (horizontal)
        fr_ = _horizontal_unit(r["pelvis_R"][:, 0])
        for key in HEIGHT_PAIRS:
            il, ir = KP[f"left_{key}"], KP[f"right_{key}"]
            if v[il] and v[ir]:
                z0 = r["pelvis_pos"][2]
                hts[key].append((p[il, 2] - mid_z, p[ir, 2] - mid_z, r[f"left_{key}"][2] - z0, r[f"right_{key}"][2] - z0))
                if fh is not None and fr_ is not None:
                    dh, dr = p[il] - p[ir], r[f"left_{key}"] - r[f"right_{key}"]
                    diffs[key].append((dh[2], dr[2], float(dh @ fh), float(dr @ fr_)))
    out = {"limb_direction_angle_deg": {k: _stats(a) for k, a in ang.items()},
           "lowest_sole_z_m": _stats(sole), "lateral_order": {}, "height_correlation": {}}
    pooled = [x for a in ang.values() for x in a]
    out["limb_direction_angle_deg"]["all_segments"] = _stats(pooled)
    for key, rows in lat.items():
        a = np.asarray(rows, dtype=np.float64).reshape(-1, 2)
        sep = np.abs(a[:, 0]) > lateral_min_m
        crossed = a[:, 0] < -lateral_min_m
        agree = np.sign(a[:, 0]) == np.sign(a[:, 1])
        out["lateral_order"][key] = {
            "n_frames": int(a.shape[0]), "n_separated": int(sep.sum()),
            "agreement_fraction": float(agree[sep].mean()) if sep.any() else math.nan,
            "n_human_crossed": int(crossed.sum()),
            "agreement_fraction_when_crossed": float(agree[crossed].mean()) if crossed.any() else math.nan}
    for key, rows in hts.items():
        a = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
        out["height_correlation"][key] = {
            "n_frames": int(a.shape[0]),
            "left_human_vs_left_robot": _corr(a[:, 0], a[:, 2]), "left_human_vs_right_robot": _corr(a[:, 0], a[:, 3]),
            "right_human_vs_right_robot": _corr(a[:, 1], a[:, 3]), "right_human_vs_left_robot": _corr(a[:, 1], a[:, 2])}
    out["left_minus_right_correlation"] = {}
    for key, rows in diffs.items():
        a = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
        out["left_minus_right_correlation"][key] = {
            "n_frames": int(a.shape[0]), "height": _corr(a[:, 0], a[:, 1]), "forward": _corr(a[:, 2], a[:, 3]),
            "human_height_diff_std_m": float(np.std(a[:, 0])) if a.shape[0] else math.nan,
            "human_forward_diff_std_m": float(np.std(a[:, 2])) if a.shape[0] else math.nan}
    return out


def collision_dual(model, pairs, q36: np.ndarray, mask: np.ndarray, stride: int, min_dist: float,
                   distmax: float = 0.1) -> dict:
    """Minimum signed distance per frame over geom pairs with native CCD, with libccd, and agreed (see docstring)."""
    m_nat = copy.deepcopy(model)
    m_nat.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    m_ccd = copy.deepcopy(model)
    m_ccd.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    d_nat, d_ccd = mujoco.MjData(m_nat), mujoco.MjData(m_ccd)
    fromto = np.empty(6)
    name = lambda g: model.body(int(model.geom_bodyid[g])).name                     # noqa: E731
    rows = {k: [] for k in ("native", "libccd", "agreed")}
    neg_pairs = {k: collections.Counter() for k in rows}
    closest = {k: collections.Counter() for k in rows}
    for k in np.flatnonzero(mask)[::max(1, int(stride))]:
        for d, mdl in ((d_nat, m_nat), (d_ccd, m_ccd)):
            d.qpos[:] = q36[k]
            d.qpos[3:7] = d.qpos[3:7] / np.linalg.norm(d.qpos[3:7])
            mujoco.mj_kinematics(mdl, d)
        best = {key: (distmax, None) for key in rows}
        for g1, g2 in pairs:
            a = float(mujoco.mj_geomDistance(m_nat, d_nat, int(g1), int(g2), distmax, fromto))
            b = float(mujoco.mj_geomDistance(m_ccd, d_ccd, int(g1), int(g2), distmax, fromto))
            for key, v in (("native", a), ("libccd", b), ("agreed", max(a, b))):
                if v < best[key][0]:
                    best[key] = (v, (g1, g2))
        for key, (v, pr) in best.items():
            rows[key].append(v)
            if pr is not None:
                label = f"{name(pr[0])}|{name(pr[1])}"
                closest[key][label] += 1
                if v < 0.0:
                    neg_pairs[key][label] += 1
    out = {"n_frames": len(rows["native"]), "stride": int(stride), "distmax_m": distmax, "minimum_distance_m": min_dist}
    for key, v in rows.items():
        if not v:
            out[key] = {"n_frames": 0}
            continue
        a = np.array(v)
        pc = np.percentile(a, [0, 1, 5, 50])
        out[key] = {"min_m": float(pc[0]), "p1_m": float(pc[1]), "p5_m": float(pc[2]), "p50_m": float(pc[3]),
                    "fraction_negative": float(np.mean(a < 0.0)), "fraction_below_minus_5mm": float(np.mean(a < -0.005)),
                    "fraction_exact_zero": float(np.mean(a == 0.0)),
                    "fraction_below_minimum_distance": float(np.mean(a <= min_dist)),
                    "negative_frames_by_pair": dict(neg_pairs[key].most_common(6)),
                    "most_frequent_closest_pairs": closest[key].most_common(3)}
    return out


def limit_hits(q36: np.ndarray, mask: np.ndarray, spec, tol: float) -> dict:
    if not mask.any():
        return {"n_frames": 0, "tol_rad": tol}
    j = q36[mask, 7:]
    at = (j <= spec.lower + tol) | (j >= spec.upper - tol)
    per = at.mean(axis=0)
    top = sorted(((spec.joint_names[i], float(per[i])) for i in range(spec.n) if per[i] > 0.0), key=lambda x: -x[1])
    return {"n_frames": int(mask.sum()), "tol_rad": tol, "frames_any_joint_at_limit": float(at.any(axis=1).mean()),
            "groups_any_joint_at_limit": {g: float(at[:, spec.group_indices(g)].any(axis=1).mean()) for g in spec.groups},
            "joints_at_limit_fraction": dict(top)}


def _apply(cfg: dict, overrides: dict) -> dict:
    out = copy.deepcopy(cfg)
    for k, v in overrides.items():
        set_by_path(out, k, v)
    return out


def run(args) -> dict:
    kp_over, gmr_over = parse_overrides(args.kp_set), parse_overrides(args.gmr_set)
    if args.segment == "longest":
        a, b = longest_logged_run(args.asset)
        start, stop = max(0, a - args.lead_in), b + 1
    else:
        start, stop = args.start, args.stop
    rts = {"keypoint_ik": KeypointIKRetargeter(_apply(load_config("retarget_keypoint_ik"), kp_over)),
           "gmr": GmrRetargeter(_apply(load_config("retarget_gmr"), gmr_over))}
    min_views = int(rts["gmr"].cfg["shared"]["min_views_for_new_motion"])
    rec = {n: {"q": [], "dq": [], "st": [], "ms": []} for n in NAMES}
    T, SEQ, LQ, LST, PTS, OK, GMS = [], [], [], [], [], [], []
    iters, vel_lim, vel_frames = [], collections.Counter(), 0
    held = {n: collections.Counter() for n in NAMES}
    rot_bodies, hand_q = collections.Counter(), {s: [] for s in SIDES}
    ends = tuple(f"{s}_{b}" for b in ("hand", "foot") for s in SIDES)
    frame_step = {k: [] for k in ends}                  # input diagnostic: BodyFrames rotation between frames
    prev_frames: tuple[float, dict] | None = None
    stats: dict = {}
    load0 = os.getloadavg()
    t_wall = time.perf_counter()
    for i, fr in enumerate(iter_live_frame_log(args.asset, start=start, stop=stop, stats=stats)):
        order = NAMES if i % 2 == 0 else NAMES[::-1]
        for n in order:
            t0 = time.perf_counter()
            ref = rts[n].step(fr.skeleton)
            ms = 1e3 * (time.perf_counter() - t0)
            ref.validate()
            r = rec[n]
            r["q"].append(ref.to_q36())
            r["dq"].append(ref.to_dq35())
            r["st"].append(ref.status)
            r["ms"].append(ms)
            if ref.status == "tracking":
                held[n].update(rts[n].last_diagnostics.held_groups)
        dg = rts["gmr"].last_diagnostics
        GMS.append(dg.solve_ms if dg.status == "tracking" else math.nan)
        if dg.status == "tracking":
            iters.append(dg.iterations)
            vel_lim.update(rts["gmr"].spec.joint_names[j] for j in dg.velocity_limited)
            vel_frames += int(dg.velocity_limited_joints > 0)
            rot_bodies.update(dg.rotation_bodies)
            for s in SIDES:
                pose = dg.body_frames.poses[f"{s}_hand"]
                if pose.quat_wxyz is not None:
                    hand_q[s].append(pose.orientation_quality)
            cur = {k: dg.body_frames.poses[k].quat_wxyz for k in ends}
            if prev_frames is not None and fr.skeleton.t_capture_s - prev_frames[0] <= args.max_frame_gap_s:
                for k in ends:
                    if cur[k] is not None and prev_frames[1][k] is not None:
                        frame_step[k].append(math.degrees(quat_angle_rad(prev_frames[1][k], cur[k])))
            prev_frames = (fr.skeleton.t_capture_s, cur)
        else:
            prev_frames = None
        sk = fr.skeleton
        T.append(sk.t_capture_s)
        SEQ.append(sk.seq)
        LQ.append(fr.logged_reference_q36)
        LST.append(fr.logged_status)
        PTS.append(np.asarray(sk.points_m, dtype=np.float64))
        OK.append(np.asarray(sk.valid, dtype=bool) & (np.asarray(sk.n_views) >= min_views))
    wall_s = time.perf_counter() - t_wall
    load1 = os.getloadavg()

    t = np.array(T)
    pts, ok = np.array(PTS), np.array(OK)
    lq = np.array(LQ)
    for k in range(lq.shape[0]):
        lq[k, 3:7] /= np.linalg.norm(lq[k, 3:7])                 # logged quaternions are rounded to 5 decimals
    q = {n: np.array(rec[n]["q"]) for n in NAMES}
    st = {n: np.array(rec[n]["st"]) for n in NAMES}
    ms = {n: np.array(rec[n]["ms"]) for n in NAMES}
    trk = {n: st[n] == "tracking" for n in NAMES}
    common = trk["keypoint_ik"] & trk["gmr"]
    ltrk = np.isin(np.array(LST), ("tracking", "recovering"))
    dt = np.diff(t)
    fs = float(1.0 / np.median(dt)) if dt.size else math.nan
    max_gap = 1.5 / fs if dt.size else math.inf
    spec = rts["gmr"].spec
    groups = {g: spec.group_indices(g) for g in spec.groups}
    run_common = runs(common, t, max_gap, args.min_run)
    kp = rts["keypoint_ik"]
    pairs = kp.collision_limit.geom_id_pairs if kp.collision_limit is not None else []
    if not pairs:
        import mink
        from ..retargeting.robot_model import collision_group_geom_pairs
        rcfg = kp.cfg["robot"]
        pairs = mink.CollisionAvoidanceLimit(kp.model, geom_pairs=collision_group_geom_pairs(
            kp.model, rcfg["collision_body_groups"], rcfg["collision_group_pairs"])).geom_id_pairs
    min_dist = float((kp.cfg.get("self_collision_avoidance") or {}).get("minimum_distance_m", 0.015))
    gmr = rts["gmr"]
    it = np.array(iters, dtype=np.float64).reshape(-1, 2)
    n_gmr_trk = max(1, int(trk["gmr"].sum()))
    out = {
        "label": "REPLAY of recorded live frames through keypoint_ik and gmr (same frames, interleaved); kinematic "
                 "references only (no dynamics, no controller); not a real-robot result. Timing on a shared CPU: "
                 "indicative. The logged reference is the old pipeline's output, not ground truth.",
        "asset": args.asset, "asset_sha256": asset_entry(args.asset).get("sha256"),
        "frames": {"start": start, "stop": stop, "n": int(len(t)), "bad_lines": int(stats.get("bad_lines", 0)),
                   "fs_hz_median": fs, "n_common_tracking": int(common.sum()),
                   "common_runs": len(run_common), "common_run_frames": int(sum(b - a for a, b in run_common))},
        "conditions": {"cpu": platform.processor() or platform.machine(), "python": platform.python_version(),
                       "threads_env": {v: os.environ.get(v) for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                                       "MKL_NUM_THREADS")},
                       "cpu_affinity": len(os.sched_getaffinity(0)), "loadavg_start": load0, "loadavg_end": load1,
                       "wall_s": wall_s, "gmr_commit_ported": GMR_COMMIT},
        "overrides": {"keypoint_ik": kp_over, "gmr": gmr_over},
        "gmr_settings": {k: gmr.cfg[k] for k in ("scaling", "root_height", "ik_config", "damping", "max_iter",
                                                 "min_error_decrease", "integration_dt", "free_axis_rotation_scale",
                                                 "rotation_weight_quality_scaling", "rotation_weight_scale",
                                                 "self_collision_enabled")},
        "native_ccd_disabled": {n: bool(rts[n].model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD))
                                for n in NAMES},
        "status_fraction": {n: fractions(list(st[n])) for n in NAMES},
        "logged_status_fraction": fractions(LST),
        "calibration": {n: (None if rts[n].calibration.result is None else
                            {"scale": rts[n].calibration.result.scale,
                             "t_end_s": rts[n].calibration.result.t_end_s,
                             "floor_offset_m": rts[n].calibration.result.floor_offset_m}) for n in NAMES},
        "gmr_scale": gmr.last_diagnostics.scale,
        "timing_ms": {n: {"step_all_frames": M.latency_summary(ms[n]),
                          "step_common_tracking": M.latency_summary(ms[n][common])} for n in NAMES},
        "budget_30hz": {"budget_ms": BUDGET_30HZ_MS,
                        **{n: {"fraction_common_frames_over_budget": float(np.mean(ms[n][common] > BUDGET_30HZ_MS))
                               if common.any() else math.nan} for n in NAMES}},
        "gmr_ik": {"ik_ms_tracking": M.latency_summary(np.array(GMS)[trk["gmr"]]),
                   "iterations_stage1": _stats(it[:, 0]), "iterations_stage2": _stats(it[:, 1]),
                   "frames_with_any_joint_at_velocity_box": vel_frames / n_gmr_trk,
                   "velocity_box_joint_fraction": {k: v / n_gmr_trk for k, v in vel_lim.most_common(10)},
                   "rotation_task_fraction": {k: v / n_gmr_trk for k, v in sorted(rot_bodies.items())},
                   "hand_orientation_quality_when_known": {s: _stats(hand_q[s]) for s in SIDES},
                   "input_frame_rotation_step_deg": {
                       "definition": "geodesic angle between the BodyFrames orientation of consecutive GMR tracking "
                                     "frames (both known, gap <= --max-frame-gap-s): an INPUT property (perception + "
                                     "body_frames), the same for both retargeters",
                       **{k: {**_stats(v), "fraction_over_45deg": float(np.mean(np.array(v) > 45.0)) if v else math.nan,
                              "fraction_over_90deg": float(np.mean(np.array(v) > 90.0)) if v else math.nan}
                          for k, v in frame_step.items()}}},
        "held_group_fraction_of_tracking": {n: {k: v / max(1, int(trk[n].sum())) for k, v in sorted(held[n].items())}
                                            for n in NAMES},
        "jitter_common": {n: jitter(q[n], run_common, fs, groups) for n in NAMES},
        "joint_limit_hits": {n: limit_hits(q[n], common, spec, args.limit_tol) for n in NAMES},
        "self_collision": {n: collision_dual(kp.model, pairs, q[n], common, args.collision_stride, min_dist)
                           for n in NAMES},
        "geometry": {n: geometry_metrics(rts[n].model, rts[n].geom, (rts[n].cfg["robot"] if n == "keypoint_ik" else
                                                                     rts[n].cfg["shared"]["robot"])["bodies"],
                                         q[n], pts, ok, common, args.lateral_min_m) for n in NAMES},
        "gmr_vs_keypoint_ik": compare(q["gmr"], q["keypoint_ik"], common, t, fs, groups, max_gap),
        "vs_logged_reference": {n: compare(q[n], lq, trk[n] & ltrk, t, fs, groups, max_gap) for n in NAMES},
    }
    run_dir = output_dir(PKG, args.run_name or f"{args.asset}_{start}_{stop}")
    np.savez_compressed(run_dir / "references.npz", t_s=t, seq=np.array(SEQ), logged_q36=lq, gmr_ik_ms=np.array(GMS),
                        **{f"q36_{n}": q[n] for n in NAMES},
                        **{f"status_{n}": np.array([REFERENCE_STATUS_CODES[s] for s in st[n]]) for n in NAMES},
                        **{f"step_ms_{n}": ms[n] for n in NAMES})
    if args.preview_frames > 0:
        from ..retargeting.preview import render_reference_video
        seq = np.array(SEQ)
        i0 = int(np.searchsorted(seq, args.preview_start)) if args.preview_start is not None else 0
        i1 = min(len(t), i0 + args.preview_frames)
        out["preview"] = {}
        for n in NAMES:
            path = render_reference_video(q[n][i0:i1], run_dir / f"preview_{n}.mp4", model=rts[n].model,
                                          status=list(st[n][i0:i1]), fps=round(fs) if math.isfinite(fs) else 30.0)
            try:
                shown = str(path.relative_to(REPO_ROOT))
            except ValueError:
                shown = str(path)
            out["preview"][n] = {"path": shown, "frames": int(i1 - i0), "first_seq": int(seq[i0]) if i1 > i0 else None}
    (run_dir / "metrics.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    out["run_dir"] = str(run_dir)
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--asset", default="live_frames_dqzero")
    ap.add_argument("--segment", choices=("longest", "range"), default="longest")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--lead-in", type=int, default=120)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--kp-set", action="append", default=[], help="keypoint_ik override key.path=JSON (repeatable)")
    ap.add_argument("--gmr-set", action="append", default=[], help="gmr override key.path=JSON (repeatable)")
    ap.add_argument("--collision-stride", type=int, default=1)
    ap.add_argument("--min-run", type=int, default=60)
    ap.add_argument("--limit-tol", type=float, default=1e-3, help="rad; joint within this of a spec limit = a hit")
    ap.add_argument("--lateral-min-m", type=float, default=0.10)
    ap.add_argument("--max-frame-gap-s", type=float, default=0.05, help="s; consecutive-frame gap for frame steps")
    ap.add_argument("--preview-frames", type=int, default=0)
    ap.add_argument("--preview-start", type=int, default=None)
    return ap


def main(argv=None) -> dict:
    out = run(build_parser().parse_args(argv))
    short = {k: out[k] for k in ("frames", "status_fraction", "timing_ms", "budget_30hz")}
    print(json.dumps(short, indent=1, default=float))
    print("run_dir:", out["run_dir"])
    return out


if __name__ == "__main__":
    main()
