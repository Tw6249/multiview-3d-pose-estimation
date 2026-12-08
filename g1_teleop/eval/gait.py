"""Offline gait-fidelity metrics: does the robot lift its feet when, and only when, the reference does?

Analysis tools, NOT runtime filters (they look at whole recorded series). Added 2026-11-16 because the walking
benchmark had no metric for "extra small steps" (reports/2026-11-16-sonic-gait-shuffle-diagnosis.md).

Inputs   Per foot (column 0 = left, 1 = right) and per policy tick (fixed period dt_s, s):
         phys_air (T, 2) bool: the foot has no floor contact (simulator ground truth, metrics only; never fed back);
         ref_air  (T, 2) bool: the reference foot is lifted, e.g. air_from_height() of its kinematic ankle height (m).
         eval_mask (T,) bool: ticks to evaluate (tracking part of the run).
Outputs  swing_intervals: half-open tick intervals [k0, k1) of consecutive "air" ticks.
         gait_fidelity: counts and rates, see its docstring.
Units    ticks, s, m. No frames or coordinate conventions are involved beyond "z up" for the heights.
Failure  Wrong shapes or a non-positive dt_s raise ValueError. Empty evaluation windows give zero counts and nan rates.
Verify   g1_teleop/tests/test_eval_gait.py (synthetic series with known answers).
"""
from __future__ import annotations

import math

import numpy as np

SHORT_LIFTOFF_S = 0.14      # a lift-off shorter than this cannot be a step (walking swing phases last >= 0.3 s)
MATCH_TOLERANCE_S = 0.20    # a lift-off may start / end this much off the (lag-shifted) reference swing
REF_LIFT_HEIGHT_M = 0.02    # reference ankle rise above its standing level that counts as "lifted"


def swing_intervals(air, min_ticks: int = 2) -> list[tuple[int, int]]:
    """[k0, k1) runs of True in ``air`` lasting >= min_ticks that start after the first and end before the last sample
    (a run cut by the window edge has no known duration)."""
    a = np.asarray(air, dtype=bool)
    if a.ndim != 1:
        raise ValueError(f"air must be (T,), got {a.shape}")
    out, k, n = [], 0, a.size
    while k < n:
        if a[k]:
            j = k
            while j < n and a[j]:
                j += 1
            if j - k >= min_ticks and k > 0 and j < n:
                out.append((k, j))
            k = j
        else:
            k += 1
    return out


def air_from_height(z, eval_mask=None, threshold_m: float = REF_LIFT_HEIGHT_M, base_percentile: float = 10.0) -> np.ndarray:
    """(T,) bool: z is more than threshold_m above its standing level (the base_percentile of z over eval_mask)."""
    z = np.asarray(z, dtype=np.float64)
    m = np.ones(z.shape, dtype=bool) if eval_mask is None else np.asarray(eval_mask, dtype=bool)
    if z.ndim != 1 or m.shape != z.shape:
        raise ValueError("z and eval_mask must be (T,)")
    if not m.any():
        return np.zeros(z.shape, dtype=bool)
    return (z - np.percentile(z[m], base_percentile)) > float(threshold_m)


def match_liftoffs(ref_swings, phys_liftoffs, lag_ticks: int, tol_ticks: int) -> tuple[list[int], int]:
    """One-to-one match by largest overlap of each physical lift-off with a reference swing shifted by lag_ticks and
    widened by tol_ticks on both sides. Returns (indices of unmatched physical lift-offs, number of unmatched
    reference swings)."""
    used: set[int] = set()
    extra: list[int] = []
    for i, (a, b) in enumerate(phys_liftoffs):
        best, best_ov = None, 0
        for j, (ra, rb) in enumerate(ref_swings):
            if j in used:
                continue
            ov = min(b, rb + lag_ticks + tol_ticks) - max(a, ra + lag_ticks - tol_ticks)
            if ov > best_ov:
                best, best_ov = j, ov
        if best is None:
            extra.append(i)
        else:
            used.add(best)
    return extra, len(ref_swings) - len(used)


def gait_fidelity(ref_air, phys_air, dt_s: float, *, lag_s: float = 0.0, eval_mask=None,
                  tol_s: float = MATCH_TOLERANCE_S, short_s: float = SHORT_LIFTOFF_S) -> dict:
    """Counts over both feet inside eval_mask:
      ref_swings          reference swings;
      liftoffs            physical lift-offs (>= 2 ticks without floor contact);
      short_liftoffs      physical lift-offs shorter than short_s ("shuffle" steps);
      extra_liftoffs      physical lift-offs without a reference swing at that time (lag_s = how much the robot trails
                          the reference, e.g. the best joint-tracking lag);
      extra_short_liftoffs  both of the above;
      missed_ref_swings   reference swings the robot did not lift the foot for;
      *_per_min           the same per minute of evaluated time."""
    r = np.asarray(ref_air, dtype=bool)
    p = np.asarray(phys_air, dtype=bool)
    if r.ndim != 2 or r.shape[1] != 2 or p.shape != r.shape:
        raise ValueError(f"ref_air and phys_air must both be (T, 2), got {r.shape} and {p.shape}")
    if not (math.isfinite(dt_s) and dt_s > 0.0):
        raise ValueError(f"dt_s must be positive finite, got {dt_s}")
    m = np.ones(r.shape[0], dtype=bool) if eval_mask is None else np.asarray(eval_mask, dtype=bool)
    if m.shape != (r.shape[0],):
        raise ValueError("eval_mask must be (T,)")
    lag, tol = int(round(lag_s / dt_s)), int(round(tol_s / dt_s))
    out = {"ref_swings": 0, "liftoffs": 0, "short_liftoffs": 0, "extra_liftoffs": 0, "extra_short_liftoffs": 0,
           "missed_ref_swings": 0}
    for s in range(2):
        ref_sw = swing_intervals(r[:, s] & m)
        phys_lo = swing_intervals(p[:, s] & m)
        short = [(b - a) * dt_s < short_s for a, b in phys_lo]
        extra, missed = match_liftoffs(ref_sw, phys_lo, lag, tol)
        out["ref_swings"] += len(ref_sw)
        out["liftoffs"] += len(phys_lo)
        out["short_liftoffs"] += int(sum(short))
        out["extra_liftoffs"] += len(extra)
        out["extra_short_liftoffs"] += int(sum(short[i] for i in extra))
        out["missed_ref_swings"] += missed
    minutes = float(m.sum()) * dt_s / 60.0
    out["eval_s"] = round(minutes * 60.0, 2)
    for key in ("liftoffs", "short_liftoffs", "extra_liftoffs"):
        out[f"{key}_per_min"] = round(out[key] / minutes, 2) if minutes > 0.0 else math.nan
    return out
