"""Select the perception temporal filter (One Euro) for the actual frame rate, on REAL triangulation noise. New file.

  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.filter_select [--run mamma_3a_rawtri] [--write-config]

Why: the 2026-11-11 selection (configs/perception_3d.json one_euro 1 Hz / beta 64 s/m) used iid Gaussian pixel noise
on 60 Hz resampled motion. On the MAMMA replay (30 Hz video) that beta opens the cutoff to ~40 Hz at 0.6 m/s pelvis
speed, above the 15 Hz Nyquist limit, so the filter does not filter during motion and the published reference
jitters (tools/reference_jitter_ab.py: 34 % of frames with a body-joint step > 10 deg).
Data:   a vision run with the temporal filter OFF (run_vision --filter-mode none): log.npz points_m = raw triangulation
        of the 3A keypoints (real RTMW noise, real two-person scene), valid = triangulated this frame.
Truth:  none exists. Proxy = zero-phase 4th-order Butterworth low-pass of the raw points at 4 Hz on contiguous valid
        runs (a non-causal estimate of the motion; human body motion is mostly < 3 Hz). Its bias affects all candidates
        alike; it is a selection proxy, not ground truth.
Score per candidate (causal filter run on the raw points at the true frame times):
        rmse_mm   = RMS(filtered - proxy) over the trunk / leg / arm points (what the retargeter consumes),
        jitter_mm = RMS of the > 5 Hz component of the filtered output (what makes the reference shake),
        lag_ms    = best lag of filtered vs proxy (0-200 ms).
Rule (fixed before running): among candidates with lag_ms <= 50, minimise rmse_mm; ties (within 2 %) -> lower jitter.
Grid:   min_cutoff_hz {0.5, 1, 2, 3} x beta_s_per_m {0, 0.5, 1, 2, 4, 8, 16, 64} (derivative cutoff 1 Hz) + kalman_3x3.
Output: outputs/g1_teleop/perc_core/filter_select_<run>.json; with --write-config the selected one_euro parameters
        and the evidence go into configs/perception_3d.json (the old values are kept in its notes).
"""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np

from ..assets import OUTPUT_ROOT, output_dir
from ..config import CONFIG_DIR, load_config
from ..contracts.keypoints import KP
from ..eval.metrics import best_lag, rms_above_cutoff

POINTS = [KP[n] for n in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
                          "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")]


def runs_of(mask):
    out, k = [], 0
    while k < mask.size:
        if mask[k]:
            j = k
            while j < mask.size and mask[j]:
                j += 1
            out.append((k, j))
            k = j
        else:
            k += 1
    return out


def proxy_truth(t, pts, valid, fs, cutoff=4.0):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, cutoff, fs=fs, output="sos")
    truth = np.full_like(pts, np.nan)
    all_ok = np.all(valid[:, POINTS], axis=1)
    for a, b in runs_of(all_ok):
        if b - a >= 30:
            truth[a:b] = sosfiltfilt(sos, pts[a:b], axis=0)
    return truth


def run_filter(t, pts, valid, cfg):
    from ..perception_3d.temporal_filter import TemporalFilter3D
    f = TemporalFilter3D(cfg)
    out = np.full_like(pts, np.nan)
    for k in range(t.size):
        r = f.process(np.where(valid[k][:, None], pts[k], np.nan), valid[k], float(t[k]))
        out[k] = np.where(r.valid[:, None], r.points_m, np.nan)
    return out


def score(t, out, truth, fs):
    ok = np.all(np.isfinite(truth[:, POINTS]), axis=(1, 2)) & np.all(np.isfinite(out[:, POINTS]), axis=(1, 2))
    err = (out[ok][:, POINTS] - truth[ok][:, POINTS]).reshape(-1, 3)
    rmse = float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))) * 1e3)
    jit, lags, n = [], [], 0
    for a, b in runs_of(ok):
        if b - a < 30:
            continue
        x = out[a:b][:, POINTS].reshape(b - a, -1)
        jit.append(np.mean(rms_above_cutoff(x, fs, 5.0) ** 2) * (b - a))
        lag, _ = best_lag(truth[a:b][:, POINTS].reshape(b - a, -1), x, fs, 0.2)
        lags.append(lag * (b - a))
        n += b - a
    return {"rmse_mm": rmse, "jitter_mm": float(np.sqrt(np.sum(jit) / n) * 1e3) * np.sqrt(3),
            "lag_ms": float(np.sum(lags) / n * 1e3), "frames": int(n)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="mamma_3a_rawtri")
    ap.add_argument("--write-config", action="store_true")
    a = ap.parse_args(argv)
    from ..runtime.vision_process import load_log
    L = load_log(OUTPUT_ROOT / "vision" / a.run / "log.npz")
    t = np.asarray(L["t_capture_s"], dtype=np.float64)
    pts = np.asarray(L["points_m"], dtype=np.float64)
    valid = np.asarray(L["valid"], dtype=bool)
    fs = float(1.0 / np.median(np.diff(t)))
    truth = proxy_truth(t, pts, valid, fs)
    base = copy.deepcopy(load_config("perception_3d")["temporal_filter"])
    results = {}
    raw = score(t, np.where(valid[..., None], pts, np.nan), truth, fs)
    results["none (raw)"] = raw
    for fc in (0.5, 1.0, 2.0, 3.0):
        for beta in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0):
            cfg = copy.deepcopy(base)
            cfg["mode"] = "one_euro"
            cfg["one_euro"] = {**cfg["one_euro"], "min_cutoff_hz": fc, "beta_s_per_m": beta, "derivative_cutoff_hz": 1.0}
            results[f"one_euro fc{fc} b{beta}"] = {**score(t, run_filter(t, pts, valid, cfg), truth, fs),
                                                   "min_cutoff_hz": fc, "beta_s_per_m": beta}
    cfg = copy.deepcopy(base)
    cfg["mode"] = "kalman_3x3"
    results["kalman_3x3"] = score(t, run_filter(t, pts, valid, cfg), truth, fs)
    cands = {k: v for k, v in results.items() if k.startswith("one_euro") and v["lag_ms"] <= 50.0}
    best_rmse = min(v["rmse_mm"] for v in cands.values())
    tied = {k: v for k, v in cands.items() if v["rmse_mm"] <= 1.02 * best_rmse}
    sel = min(tied, key=lambda k: tied[k]["jitter_mm"])
    print(f"run {a.run}: {pts.shape[0]} frames at {fs:.1f} Hz; scored frames {results[sel]['frames']}")
    print(f"{'candidate':24s} {'rmse_mm':>8s} {'jitter_mm':>9s} {'lag_ms':>7s}")
    for k, v in results.items():
        mark = "  <== selected" if k == sel else ("  (current config)" if k == "one_euro fc1.0 b64.0" else "")
        print(f"{k:24s} {v['rmse_mm']:8.2f} {v['jitter_mm']:9.2f} {v['lag_ms']:7.1f}{mark}")
    out = output_dir("perc_core") / f"filter_select_{a.run}.json"
    rule = "lag_ms <= 50, min rmse_mm, ties within 2 % -> min jitter_mm"
    out.write_text(json.dumps({"run": a.run, "fs_hz": fs, "proxy": "zero-phase Butterworth 4th order 4 Hz of the raw "
                               "points (non-causal, not ground truth)", "rule": rule, "selected": sel,
                               "results": results}, indent=2), encoding="utf-8")
    print("written:", out)
    if a.write_config:
        p = CONFIG_DIR / "perception_3d.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        oe = d["temporal_filter"]["one_euro"]
        old = {k: oe[k] for k in ("min_cutoff_hz", "beta_s_per_m", "derivative_cutoff_hz")}
        r = results[sel]
        oe["min_cutoff_hz"], oe["beta_s_per_m"], oe["derivative_cutoff_hz"] = r["min_cutoff_hz"], r["beta_s_per_m"], 1.0
        oe["source"] = (f"Re-selected 2026-11-12 (main thread, tools/filter_select.py) on REAL triangulation noise: vision run "
                        f"{a.run} (MAMMA 4-view video, 3A keypoints, temporal filter off), {fs:.0f} Hz, proxy truth = zero-phase "
                        f"4 Hz Butterworth of the raw points (non-causal estimate, not ground truth). Rule fixed before the run: "
                        f"{rule}. Selected: rmse {r['rmse_mm']:.2f} mm, >5 Hz jitter {r['jitter_mm']:.2f} mm, lag {r['lag_ms']:.0f} ms "
                        f"(previous {old}: rmse {results['one_euro fc1.0 b64.0']['rmse_mm']:.2f} mm, jitter "
                        f"{results['one_euro fc1.0 b64.0']['jitter_mm']:.2f} mm, lag {results['one_euro fc1.0 b64.0']['lag_ms']:.0f} ms; raw "
                        f"rmse {raw['rmse_mm']:.2f} mm, jitter {raw['jitter_mm']:.2f} mm). Full table: "
                        f"outputs/g1_teleop/perc_core/filter_select_{a.run}.json.")
        oe["notes"] = ("Previous selection (2026-11-11, perc_core, simulation with iid pixel noise at 60 Hz): min_cutoff 1.0 Hz, "
                       "beta 64 s/m. It opened the cutoff to ~40 Hz at 0.6 m/s on the 30 Hz MAMMA replay (no filtering during "
                       "motion). The new values are selected on 30 Hz data; re-check on 60 Hz recordings of our rig once they "
                       "exist (the cutoff in Hz is rate-independent, but the noise level per frame is not). " + oe.get("notes", ""))
        p.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("configs/perception_3d.json updated:", old, "->", {k: oe[k] for k in old})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
