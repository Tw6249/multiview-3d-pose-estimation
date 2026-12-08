"""Offline evaluation metrics. These are analysis tools, NOT runtime filters: some use zero-phase (non-causal)
filtering and must never be placed in a live data path.

Definitions (kept identical across reports so numbers stay comparable):
- latency_summary: percentiles of a list of durations (ms).
- rms_above_cutoff: RMS of x - lowpass(x), lowpass = zero-phase Butterworth (order 4) at cutoff_hz. With
  cutoff 5 Hz this is the ">5 Hz jitter" of the g1_imitation reports (same idea; not bit-identical to them).
- band_rms: RMS of the zero-phase band-pass component in [lo_hz, hi_hz].
- frame_jump_p99: 99th percentile of |x[t] - x[t-1]| per channel.
- reversal_fraction: fraction of interior samples where the step changes sign and both steps exceed `threshold`
  (back-and-forth chatter).
- best_lag: lag (s) in [0, max_lag_s] minimising RMSE between ref and a delayed output; positive = output lags.
"""
from __future__ import annotations

import math

import numpy as np


def latency_summary(values_ms) -> dict[str, float]:
    v = np.asarray(list(values_ms), dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "mean": math.nan, "p50": math.nan, "p95": math.nan, "p99": math.nan, "p999": math.nan,
                "max": math.nan}
    p50, p95, p99, p999 = np.percentile(v, [50, 95, 99, 99.9])
    return {"n": int(v.size), "mean": float(v.mean()), "p50": float(p50), "p95": float(p95), "p99": float(p99),
            "p999": float(p999), "max": float(v.max())}


def _as_2d(x) -> tuple[np.ndarray, bool]:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        return a[:, None], True
    if a.ndim != 2:
        raise ValueError(f"expected (T,) or (T, D), got {a.shape}")
    return a, False


def _sosfiltfilt(sos, x):
    from scipy.signal import sosfiltfilt
    return sosfiltfilt(sos, x, axis=0)


def rms_above_cutoff(x, fs_hz: float, cutoff_hz: float = 5.0, order: int = 4) -> np.ndarray:
    from scipy.signal import butter
    a, squeeze = _as_2d(x)
    if not np.all(np.isfinite(a)):
        raise ValueError("rms_above_cutoff needs finite samples (segment the series around gaps first)")
    if cutoff_hz >= 0.5 * fs_hz:
        raise ValueError("cutoff must be below the Nyquist frequency")
    sos = butter(order, cutoff_hz, btype="low", fs=fs_hz, output="sos")
    resid = a - _sosfiltfilt(sos, a)
    out = np.sqrt(np.mean(resid ** 2, axis=0))
    return out[0] if squeeze else out


def windowed_hf_rms(x, fs_hz: float, window_s: float = 0.5, cutoff_hz: float = 5.0, order: int = 4) -> np.ndarray:
    """Shake index: RMS over all columns of the > cutoff_hz part of x (zero-phase high-pass over the whole signal),
    per consecutive window of window_s (the last partial window dropped). (T,) or (T, n) -> (n_windows,). Offline."""
    from scipy.signal import butter
    a, _ = _as_2d(x)
    sos = butter(order, cutoff_hz, fs=fs_hz, btype="highpass", output="sos")
    hp = _sosfiltfilt(sos, a)
    w = max(1, int(round(window_s * fs_hz)))
    n = hp.shape[0] // w
    return np.sqrt(np.mean(hp[:n * w].reshape(n, w, -1) ** 2, axis=(1, 2)))


def band_rms(x, fs_hz: float, lo_hz: float, hi_hz: float, order: int = 4) -> np.ndarray:
    from scipy.signal import butter
    a, squeeze = _as_2d(x)
    if not np.all(np.isfinite(a)):
        raise ValueError("band_rms needs finite samples")
    if lo_hz <= 0.0:
        sos = butter(order, hi_hz, btype="low", fs=fs_hz, output="sos")
        comp = _sosfiltfilt(sos, a)
        comp = comp - comp.mean(axis=0)
    elif hi_hz >= 0.5 * fs_hz:
        sos = butter(order, lo_hz, btype="high", fs=fs_hz, output="sos")
        comp = _sosfiltfilt(sos, a)
    else:
        sos = butter(order, [lo_hz, hi_hz], btype="band", fs=fs_hz, output="sos")
        comp = _sosfiltfilt(sos, a)
    out = np.sqrt(np.mean(comp ** 2, axis=0))
    return out[0] if squeeze else out


def frame_jump_p99(x) -> np.ndarray:
    a, squeeze = _as_2d(x)
    d = np.abs(np.diff(a, axis=0))
    out = np.nanpercentile(d, 99, axis=0) if d.shape[0] else np.full(a.shape[1], math.nan)
    return out[0] if squeeze else out


def reversal_fraction(x, threshold: float) -> np.ndarray:
    a, squeeze = _as_2d(x)
    d = np.diff(a, axis=0)
    if d.shape[0] < 2:
        out = np.zeros(a.shape[1])
    else:
        rev = (np.sign(d[1:]) * np.sign(d[:-1]) < 0) & (np.abs(d[1:]) > threshold) & (np.abs(d[:-1]) > threshold)
        out = rev.mean(axis=0)
    return out[0] if squeeze else out


def best_lag(ref, out, fs_hz: float, max_lag_s: float = 0.3) -> tuple[float, float]:
    """(lag_s, rmse) of out[t] ~ ref[t - lag]; both sampled on the same uniform grid."""
    r, _ = _as_2d(ref)
    o, _ = _as_2d(out)
    if r.shape != o.shape:
        raise ValueError("ref and out must have the same shape")
    best = (0.0, math.inf)
    for k in range(int(round(max_lag_s * fs_hz)) + 1):
        if k >= r.shape[0] - 1:
            break
        e = o[k:] - r[: r.shape[0] - k]
        rmse = float(np.sqrt(np.nanmean(e ** 2)))
        if rmse < best[1]:
            best = (k / fs_hz, rmse)
    return best


def resample_zoh(t_src, x_src, t_query) -> np.ndarray:
    """Causal zero-order hold: value of the newest source sample with t_src <= t_query (NaN before the first)."""
    ts = np.asarray(t_src, dtype=np.float64)
    xs = np.asarray(x_src, dtype=np.float64)
    tq = np.asarray(t_query, dtype=np.float64)
    if ts.ndim != 1 or xs.shape[0] != ts.shape[0]:
        raise ValueError("t_src must be (T,) and x_src (T, ...)")
    if np.any(np.diff(ts) <= 0):
        raise ValueError("t_src must be strictly increasing")
    idx = np.searchsorted(ts, tq, side="right") - 1
    out = np.full((tq.shape[0],) + xs.shape[1:], np.nan)
    ok = idx >= 0
    out[ok] = xs[idx[ok]]
    return out
