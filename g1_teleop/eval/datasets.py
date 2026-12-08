"""Loaders that turn the existing recorded material into g1_teleop contract messages (read-only; nothing is modified).

Live frame logs (assets live_frames_dqzero / live_frames_passthrough; g1_imitation hik_realtime_stream --frame-log):
  one JSON object per vision pass at ~30 Hz:
    t_s        vision time (s): camera PTP bundle time minus the first bundle time plus one frame period
    pts        (27, 3) S3 kalman_3x3 OUTPUT (m, W); a point missing in S2 may still be finite (filter hold <= 80 ms)
    raw_valid  (27,) S2 validity of this pass; inliers (27,) S2 inlier camera counts; reproj_px (27,) S2 error
    kp2d_conf  (N_cams, 27) 2D confidences; status / accepted / reasons: gate + fallback of that run
    q_ref_root (7,) [xyz m, wxyz], q_ref_joints (29,) SDK order: the reference published by that run
  -> Skeleton3D with filtered="kalman_3x3", backend="replay:<asset>". Points held by the filter (finite, S2-invalid)
     stay valid with n_views = 0 so the "held, not measured" fact remains visible.
Replay references (replay_refs_raw / replay_refs_kp010): per segment <seg>_t (s) and <seg>_q (N, 36).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Iterator

import numpy as np

from ..assets import asset_path
from ..contracts.keypoints import CORE_TRACKING_JOINTS, NUM_KEYPOINTS, TRUNK, indices
from ..contracts.messages import RobotReference, Skeleton3D

_CORE = indices(CORE_TRACKING_JOINTS)
_TRUNK = indices(TRUNK)


@dataclass
class LiveLogFrame:
    index: int
    skeleton: Skeleton3D
    logged_status: str
    gate_accepted: bool
    gate_reasons: tuple[str, ...]
    kp2d_conf: np.ndarray          # (N_cams, 27)
    logged_reference_q36: np.ndarray  # (36,) [root xyz, wxyz, 29 joints] as published by the logged run


def tracking_state_from_support(valid: np.ndarray, n_views: np.ndarray) -> str:
    """重构方案 §3.3: LOST without a trunk; DEGRADED if any core trunk / leg joint has < 2 supporting views."""
    if not np.all(valid[_TRUNK]):
        return "LOST"
    if np.any(n_views[_CORE] < 2):
        return "DEGRADED"
    return "OK"


def skeleton_from_log_record(d: dict, *, index: int, backend: str) -> Skeleton3D:
    pts = np.array(d["pts"], dtype=np.float64).reshape(NUM_KEYPOINTS, 3)
    raw_valid = np.array(d["raw_valid"], dtype=bool)
    inliers = np.array(d["inliers"], dtype=np.int64)
    reproj = np.array(d["reproj_px"], dtype=np.float64)
    valid = np.all(np.isfinite(pts), axis=1)
    pts[~valid] = np.nan
    measured = valid & raw_valid
    n_views = np.where(measured, inliers, 0).astype(np.int64)
    reproj_px = np.where(measured & (n_views >= 2), reproj, np.nan)
    return Skeleton3D(seq=int(index), t_capture_s=float(d["t_s"]), points_m=pts, valid=valid, n_views=n_views,
                      reproj_px=reproj_px, tracking_state=tracking_state_from_support(valid, n_views),
                      filtered="kalman_3x3", backend=backend)


def iter_live_frame_log(asset: str = "live_frames_dqzero", start: int = 0, stop: int | None = None,
                        stats: dict | None = None) -> Iterator[LiveLogFrame]:
    """Yield frames [start, stop) of a live frame log. Unparseable lines are skipped and counted in stats."""
    path = asset_path(asset)
    if stats is not None:
        stats.setdefault("bad_lines", 0)
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < start:
                continue
            if stop is not None and i >= stop:
                break
            try:
                d = json.loads(line)
                sk = skeleton_from_log_record(d, index=i, backend=f"replay:{asset}")
                q36 = np.array(list(d["q_ref_root"]) + list(d["q_ref_joints"]), dtype=np.float64)
            except (ValueError, KeyError, TypeError):
                if stats is not None:
                    stats["bad_lines"] += 1
                continue
            yield LiveLogFrame(index=i, skeleton=sk, logged_status=str(d.get("status", "unknown")),
                               gate_accepted=bool(d.get("accepted", False)),
                               gate_reasons=tuple(d.get("reasons", ())),
                               kp2d_conf=np.array(d.get("kp2d_conf", []), dtype=np.float64),
                               logged_reference_q36=q36)


def load_replay_refs(asset: str = "replay_refs_raw") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{segment: (t (N,) s, q36 (N, 36))} from a replay reference npz."""
    d = np.load(asset_path(asset))
    out = {}
    for key in d.files:
        if key.endswith("_t"):
            seg = key[:-2]
            t = np.asarray(d[f"{seg}_t"], dtype=np.float64)
            q = np.asarray(d[f"{seg}_q"], dtype=np.float64)
            if q.shape != (t.shape[0], 36):
                raise ValueError(f"segment {seg}: q shape {q.shape} does not match t {t.shape}")
            out[seg] = (t, q)
    return out


def references_from_q36(t: np.ndarray, q36: np.ndarray, *, source: str = "replay",
                        status: str = "tracking") -> list[RobotReference]:
    """RobotReference list with zero velocities (the 2026-11-11 live runs published dq = 0, '--dq-filter zero')."""
    out = []
    for k in range(t.shape[0]):
        q = q36[k].copy()
        n = float(np.linalg.norm(q[3:7]))
        if not math.isfinite(n) or n < 1e-9:
            raise ValueError(f"sample {k}: invalid root quaternion")
        q[3:7] /= n
        out.append(RobotReference.from_q36_dq35(q, None, seq=k, t_capture_s=float(t[k]), status=status,
                                                source=source))
    return out
