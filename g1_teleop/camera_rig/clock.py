"""Camera device (PTP) time <-> host monotonic time (重构方案 §2.1; contracts.conventions "Clocks"). New code (the old
pipeline had no clock mapping: it latched once at start, scripts/hik_sync_capture_test.py clock_agreement / issue_actions).

ClockMapper -- from receive pairs (t_dev of a frame or bundle, host time it arrived).
  Model:    t_host_rx = a + b * t_dev + d,  d >= 0 (exposure + readout + transfer + driver + scheduling; jittery and
            heavy-tailed: stalls add tens to hundreds of ms, never negative).
  Method:   sliding device-time window (window_s). Per block of block_s the pair with the smallest delay is kept; the
            mapping is the lower envelope of the block minima: the lower convex hull edge above the mean block time
            (the linear-programming estimate "line below every point, as high as possible at the mean time", cf. Moon,
            Skelly & Towsley 1999 clock-skew estimation), slope limited to 1 +- max_drift_ppm. Before min_span_s of
            data the slope is 1 (offset only; stats()["slope_estimated"] is False).
  Outliers: high pairs (stalls) are harmless for a lower envelope and are kept. Pairs more than
            max_negative_residual_s BELOW the current envelope are physically impossible (negative delay) and are
            rejected; an isolated block minimum that far below both neighbours is dropped from the fit. Low (or high,
            beyond max_positive_residual_s) residuals that persist for step_persist_s of device time are a clock step
            (PTP re-lock, master change): the mapper resets and restarts from the newest pair.
  Meaning:  receive pairs determine a + d_min, not a. The constant minimum latency d_min is NOT observable from them, so
            to_host(t_dev) = earliest host time at which an exposure at t_dev was seen = true host exposure time + d_min.
            host_rx - to_host(t_dev) is the excess delay of a pair (>= 0 up to the estimation error). True photon ages
            need d_min, from LatchClock (latch offset) or an optical measurement.
LatchClock -- from GevTimestampControlLatch samples (device time latched between two host readings).
  The latch happened inside [host_before, host_after]; the midpoint is unbiased if the GVCP request and reply take
  equal times. Samples with a round trip above rtt_keep_factor x median are ignored; offset and slope are a least-
  squares fit over the kept samples (slope 1 before min_span_s). Used to schedule PTP Action commands (capture.py).

Units: seconds everywhere (device and host). Internally times are taken relative to the first sample (precision).
Time bases: t_dev = camera device / PTP time; host = CLOCK_MONOTONIC (contracts.conventions.host_now_s).
Failure: no estimate yet -> to_host / to_dev return NaN (unknown stays unknown); non-finite input is counted and ignored.
         ValueError on a bad configuration.
Verified: g1_teleop/tests/test_camera_clock.py with synthetic data (2 ms receive jitter, 50 ppm drift, drift change,
          stalls, impossible low outliers, clock steps; latch round-trip jitter) in the vision and robot runtimes.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields
import math

import numpy as np


def _from_dict(cls, d: dict | None):
    if not d:
        return cls()
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


@dataclass(frozen=True)
class ClockMapperConfig:
    window_s: float = 30.0                  # device-time window of the fit (drift tracking)
    block_s: float = 0.5                    # per-block minimum (reduces jitter before the hull)
    min_span_s: float = 2.0                 # device-time span before the slope is estimated
    max_negative_residual_s: float = 1.0e-3  # this far below the envelope = impossible (negative delay)
    max_positive_residual_s: float = 0.25   # persistently this far above the envelope = backward clock step
    step_persist_s: float = 1.0             # anomaly lasting this long (device time) = clock step -> reset
    max_drift_ppm: float = 500.0            # plausible |b - 1| (crystal oscillators: tens of ppm)
    residual_history: int = 2048            # excess delays kept for stats()

    def __post_init__(self):
        for name in ("window_s", "block_s", "min_span_s", "max_negative_residual_s", "max_positive_residual_s",
                     "step_persist_s", "max_drift_ppm"):
            v = float(getattr(self, name))
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"ClockMapperConfig.{name} must be finite and > 0")
        if self.block_s >= self.window_s or self.min_span_s >= self.window_s:
            raise ValueError("block_s and min_span_s must be shorter than window_s")
        if int(self.residual_history) < 1:
            raise ValueError("residual_history must be >= 1")

    @classmethod
    def from_dict(cls, d: dict | None) -> "ClockMapperConfig":
        return _from_dict(cls, d)


def _lower_hull(x: np.ndarray, y: np.ndarray) -> list[int]:
    """Indices of the lower convex hull of points sorted by x (monotone chain)."""
    h: list[int] = []
    for i in range(len(x)):
        while len(h) >= 2:
            o, a = h[-2], h[-1]
            cross = (x[a] - x[o]) * (y[i] - y[o]) - (y[a] - y[o]) * (x[i] - x[o])
            if cross <= 0.0:
                h.pop()
            else:
                break
        h.append(i)
    return h


class ClockMapper:
    """Lower-envelope device -> host clock mapping from receive pairs (see module docstring)."""

    def __init__(self, config: ClockMapperConfig | None = None):
        self.cfg = config or ClockMapperConfig()
        # lifetime counters (kept across resets)
        self.n_updates = 0
        self.n_accepted = 0
        self.n_rejected_low = 0
        self.n_isolated_low_blocks = 0
        self.n_invalid = 0
        self.n_resets = 0
        self._resid: deque = deque(maxlen=int(self.cfg.residual_history))
        self._clear_state()

    def _clear_state(self) -> None:
        self._t_ref: float | None = None
        self._h_ref: float | None = None
        self._blocks: list[list[float]] = []      # [block index, tau, eta] sorted by block index
        self._a: float | None = None
        self._b = 1.0
        self._slope_estimated = False
        self._slope_clamped = False
        self._newest_tau = -math.inf
        self._anomaly_kind: str | None = None
        self._anomaly_start_tau = math.nan
        self._resid.clear()

    def reset(self) -> None:
        """Drop every sample (e.g. after the capture restarted). Counted in stats()["n_resets"]."""
        self.n_resets += 1
        self._clear_state()

    # ---- update -----------------------------------------------------------------------------------------------------
    def update(self, t_dev_s: float, t_host_s: float) -> bool:
        """Add one (device time, host receive time) pair; True if it entered the fit.

        Before the slope is estimated (first min_span_s) every pair is accepted: the envelope is still a minimum over
        few samples and a lower pair is the normal case, not an outlier."""
        t, h = float(t_dev_s), float(t_host_s)
        if not (math.isfinite(t) and math.isfinite(h)):
            self.n_invalid += 1
            return False
        self.n_updates += 1
        if self._t_ref is None:
            self._start(t, h)
            return True
        tau, eta = t - self._t_ref, h - self._h_ref
        if tau < self._newest_tau - self.cfg.window_s:      # device time ran backwards by more than the window
            self._restart(t, h)
            return True
        if self._slope_estimated:
            r = eta - (self._a + self._b * tau)
            kind = "low" if r < -self.cfg.max_negative_residual_s else (
                "high" if r > self.cfg.max_positive_residual_s else None)
            if kind is not None:
                if self._anomaly_kind != kind:
                    self._anomaly_kind, self._anomaly_start_tau = kind, tau
                elif tau - self._anomaly_start_tau >= self.cfg.step_persist_s:
                    self._restart(t, h)                       # persistent: a clock step, restart from this pair
                    return True
                if kind == "low":
                    self.n_rejected_low += 1
                    return False
            else:
                self._anomaly_kind = None
            self._resid.append(r)
        self.n_accepted += 1
        self._newest_tau = max(self._newest_tau, tau)
        closed = self._add_to_block(tau, eta)
        self._prune()
        if closed or not self._slope_estimated:
            self._fit()
        return True

    def _start(self, t: float, h: float) -> None:
        self._t_ref, self._h_ref = t, h
        self._blocks = [[0.0, 0.0, 0.0]]
        self._newest_tau = 0.0
        self._a, self._b = 0.0, 1.0
        self._slope_estimated = False
        self.n_accepted += 1

    def _restart(self, t: float, h: float) -> None:
        self.n_resets += 1
        self._clear_state()
        self._start(t, h)

    def _add_to_block(self, tau: float, eta: float) -> bool:
        """Insert into its block (keeping the minimum delay); True if a new block was opened (the previous closed)."""
        bi = float(math.floor(tau / self.cfg.block_s))
        b = self._b
        if not self._blocks or bi > self._blocks[-1][0]:
            self._blocks.append([bi, tau, eta])
            return True
        for j in range(len(self._blocks) - 1, -1, -1):
            blk = self._blocks[j]
            if blk[0] == bi:
                if eta - b * tau < blk[2] - b * blk[1]:
                    blk[1], blk[2] = tau, eta
                return False
            if blk[0] < bi:
                self._blocks.insert(j + 1, [bi, tau, eta])
                return False
        self._blocks.insert(0, [bi, tau, eta])
        return False

    def _prune(self) -> None:
        limit = self._newest_tau - self.cfg.window_s
        while len(self._blocks) > 1 and (self._blocks[0][0] + 1.0) * self.cfg.block_s < limit:
            self._blocks.pop(0)

    def _fit(self) -> None:
        B = np.array([[blk[1], blk[2]] for blk in self._blocks], dtype=np.float64)
        tau, eta = B[:, 0], B[:, 1]
        if tau.size >= 3:                                   # isolated impossible-low block minima
            v = eta - self._b * tau
            left = np.r_[np.inf, v[:-1]]
            right = np.r_[v[1:], np.inf]
            bad = v < np.minimum(left, right) - self.cfg.max_negative_residual_s
            if np.any(bad):
                self.n_isolated_low_blocks += int(np.count_nonzero(bad))
                tau, eta = tau[~bad], eta[~bad]
        span = float(tau.max() - tau.min()) if tau.size else 0.0
        lim = self.cfg.max_drift_ppm * 1e-6
        if tau.size < 2 or span < self.cfg.min_span_s:
            b = self._b if self._slope_estimated else 1.0
            self._a, self._b = float(np.min(eta - b * tau)), b
            return
        hull = _lower_hull(tau, eta)
        tbar = float(tau.mean())
        i, j = hull[0], hull[-1]
        for p, q in zip(hull[:-1], hull[1:]):
            if tau[p] <= tbar <= tau[q]:
                i, j = p, q
                break
        b = float((eta[j] - eta[i]) / (tau[j] - tau[i])) if tau[j] > tau[i] else 1.0
        self._slope_clamped = abs(b - 1.0) > lim
        if self._slope_clamped:
            b = min(max(b, 1.0 - lim), 1.0 + lim)
            a = float(np.min(eta - b * tau))
        else:
            a = float(eta[i] - b * tau[i])
        self._a, self._b = a, b
        self._slope_estimated = True

    # ---- queries ----------------------------------------------------------------------------------------------------
    @property
    def valid(self) -> bool:
        return self._a is not None

    @property
    def slope_estimated(self) -> bool:
        return self._slope_estimated

    def to_host(self, t_dev_s):
        """Host time (s) of the receive envelope at device time t_dev_s (scalar or array); NaN without an estimate."""
        t = np.asarray(t_dev_s, dtype=np.float64)
        if self._a is None:
            out = np.full(t.shape, np.nan)
        else:
            out = self._h_ref + self._a + self._b * (t - self._t_ref)
        return float(out) if out.ndim == 0 else out

    def to_dev(self, t_host_s):
        """Inverse of to_host (device seconds); NaN without an estimate."""
        h = np.asarray(t_host_s, dtype=np.float64)
        if self._a is None:
            out = np.full(h.shape, np.nan)
        else:
            out = self._t_ref + (h - self._h_ref - self._a) / self._b
        return float(out) if out.ndim == 0 else out

    def excess_delay_s(self, t_dev_s: float, t_host_s: float) -> float:
        """t_host - to_host(t_dev): delay above the minimum (>= 0 up to estimation error); NaN without an estimate."""
        return float(t_host_s) - float(self.to_host(t_dev_s))

    def stats(self) -> dict:
        r = np.asarray(self._resid, dtype=np.float64)
        span = 0.0 if len(self._blocks) < 2 else float(self._blocks[-1][1] - self._blocks[0][1])
        return {
            "valid": self.valid,
            "slope_estimated": self._slope_estimated,
            "slope_clamped_to_max_drift": self._slope_clamped,
            "drift_ppm": (self._b - 1.0) * 1e6,
            "t_ref_dev_s": self._t_ref,
            "host_at_ref_s": None if self._a is None else self._h_ref + self._a,
            "span_s": span,
            "blocks": len(self._blocks),
            "n_updates": self.n_updates,
            "n_accepted": self.n_accepted,
            "n_rejected_low": self.n_rejected_low,
            "n_isolated_low_blocks": self.n_isolated_low_blocks,
            "n_invalid": self.n_invalid,
            "n_resets": self.n_resets,
            "excess_delay_ms": None if r.size == 0 else {
                "n": int(r.size), "p50": float(np.percentile(r, 50) * 1e3), "p99": float(np.percentile(r, 99) * 1e3),
                "max": float(r.max() * 1e3), "min": float(r.min() * 1e3)},
        }


# ---- latch-based clock ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LatchClockConfig:
    window: int = 64                 # latch samples kept
    min_span_s: float = 1.0          # device-time span before the slope is fitted
    rtt_keep_factor: float = 2.0     # samples with round trip <= factor x median are used
    max_drift_ppm: float = 500.0

    def __post_init__(self):
        if int(self.window) < 2:
            raise ValueError("LatchClockConfig.window must be >= 2")
        for name in ("min_span_s", "rtt_keep_factor", "max_drift_ppm"):
            v = float(getattr(self, name))
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"LatchClockConfig.{name} must be finite and > 0")

    @classmethod
    def from_dict(cls, d: dict | None) -> "LatchClockConfig":
        return _from_dict(cls, d)


class LatchClock:
    """Device <-> host mapping from latch samples (device time read between two host times; see module docstring)."""

    def __init__(self, config: LatchClockConfig | None = None):
        self.cfg = config or LatchClockConfig()
        self._samples: deque = deque(maxlen=int(self.cfg.window))
        self._t_ref: float | None = None
        self._h_ref: float | None = None
        self._a: float | None = None
        self._b = 1.0
        self._slope_estimated = False
        self.n_added = 0
        self.n_invalid = 0

    def add(self, t_dev_s: float, host_before_s: float, host_after_s: float) -> bool:
        t, hb, ha = float(t_dev_s), float(host_before_s), float(host_after_s)
        if not (math.isfinite(t) and math.isfinite(hb) and math.isfinite(ha)) or ha < hb:
            self.n_invalid += 1
            return False
        if self._t_ref is None:
            self._t_ref, self._h_ref = t, 0.5 * (hb + ha)
        self._samples.append((t - self._t_ref, 0.5 * (hb + ha) - self._h_ref, ha - hb))
        self.n_added += 1
        self._fit()
        return True

    def _fit(self) -> None:
        S = np.array(self._samples, dtype=np.float64)
        tau, eta, rtt = S[:, 0], S[:, 1], S[:, 2]
        keep = rtt <= max(float(np.min(rtt)), self.cfg.rtt_keep_factor * float(np.median(rtt)))
        tau, eta = tau[keep], eta[keep]
        span = float(tau.max() - tau.min())
        lim = self.cfg.max_drift_ppm * 1e-6
        if tau.size >= 2 and span >= self.cfg.min_span_s:
            b, a = np.polyfit(tau, eta, 1)
            b = float(min(max(b, 1.0 - lim), 1.0 + lim))
            self._a, self._b, self._slope_estimated = float(np.mean(eta - b * tau)), b, True
        else:
            b = self._b if self._slope_estimated else 1.0
            self._a, self._b = float(np.mean(eta - b * tau)), b

    @property
    def valid(self) -> bool:
        return self._a is not None

    def to_host(self, t_dev_s):
        t = np.asarray(t_dev_s, dtype=np.float64)
        out = np.full(t.shape, np.nan) if self._a is None else self._h_ref + self._a + self._b * (t - self._t_ref)
        return float(out) if out.ndim == 0 else out

    def to_dev(self, t_host_s):
        h = np.asarray(t_host_s, dtype=np.float64)
        out = np.full(h.shape, np.nan) if self._a is None else self._t_ref + (h - self._h_ref - self._a) / self._b
        return float(out) if out.ndim == 0 else out

    def stats(self) -> dict:
        rtt = np.array([s[2] for s in self._samples], dtype=np.float64)
        return {"valid": self.valid, "slope_estimated": self._slope_estimated, "drift_ppm": (self._b - 1.0) * 1e6,
                "samples": len(self._samples), "n_added": self.n_added, "n_invalid": self.n_invalid,
                "rtt_ms_p50": float(np.median(rtt) * 1e3) if rtt.size else None,
                "rtt_ms_max": float(rtt.max() * 1e3) if rtt.size else None}
