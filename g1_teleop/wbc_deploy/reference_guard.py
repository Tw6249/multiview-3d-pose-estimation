"""Ported from g1_imitation/core/realtime_reference_gate.py (LossFallback, cosine_smooth, _blend_q, _upright) and
g1_imitation/core/reference_pose_filter.py (CausalReferencePoseFilter, FixedLagReferenceSmoother) (git 97c45ce +
working tree 2026-11-11). Changes: HumanFrameGate is not ported (it belongs to the perception side); the helpers are
public (blend_q36, upright_heading_quat); NEW ReferenceConditioner (mode selection off / ema / fixed_lag per control,
formerly inline in r5_g1_lowlevel.G1LowLevelController.__init__ / policy_tick; missing configuration keys take the
old defaults) and NEW TargetSlewLimiter (formerly inline in policy_tick: max_target_rate_rad_s with dt clipped to
[0.005, 0.10] s); LossFallback.step returns arrays that do not alias its memory (the old step returned its own
last-output array, so a caller writing into the result changed the held reference). Numerics are unchanged.

Reference guard of the whole-body controller (重构方案 §5.3 ACTIVE_TRACKING watchdogs): what happens to the
reference between the bus and the policy, and to the policy target before it reaches the PD loop.

Vector layout = legacy q36 / dq35 of contracts.messages.RobotReference:
  q (7 + n,)  = [root xyz (m, world W, z up), root quaternion [w, x, y, z] (W), n joints (rad, SDK order)]
  dq (6 + n,) = [root linear velocity (m/s, W), root angular velocity (rad/s, pelvis frame), n joint velocities]
Time base: host monotonic seconds (contracts.conventions.host_now_s) of the 50 Hz policy tick, strictly increasing.
  FixedLagReferenceSmoother additionally takes each frame's host publish time (RobotReference.t_host_publish_s).

ReferenceConditioner (before the loss fallback): "off" | "ema" = CausalReferencePoseFilter (first-order low-pass,
    alpha = dt / (tau + dt) on joints and root xyz, normalised short-arc linear blend on the root quaternion) |
    "ema2" = CascadedReferencePoseFilter (two such stages in series, critically damped 2nd order; NEW 2026-11-12) |
    "fixed_lag" = FixedLagReferenceSmoother (Gaussian-weighted local linear fit around now - delay_s, clamped to the
    observed values) | "rate_match" = RateMatchedReferenceConditioner (causal linear + SLERP interpolation of distinct
    arriving source keyframes evaluated at now - delay_s to remove 30 Hz -> 50 Hz zero-order-hold staircase beats,
    followed by CausalReferencePoseFilter at q_ema_tau_s when tau > 0). An invalid sample clears the memory; the next
    valid sample passes through unfiltered.
ReferenceVelocityEstimator (NEW 2026-11-12): reference velocities derived from the CONDITIONED pose stream, so the
    policy sees positions and velocities that agree. Before, G1Controller passed the retargeter's backward difference
    of the UNFILTERED reference (RobotReference.joint_vel / root velocities) next to low-passed positions, while every
    closed-loop replay (tools/twist_sim_check.causal_velocities "box5": backward differences of the filtered q,
    causal mean over the last 5 frames) derived them from the filtered q. Streaming form of the same estimate: the
    secant over the last window_s seconds (the mean of uniformly spaced backward differences equals this secant;
    exact for joints and root position, equal for the root rotation when its axis is fixed).
PolicyReferencePath (NEW 2026-11-12): the controller's reference side at the policy tick as one object:
    ReferenceConditioner -> reference velocities (ReferenceVelocityEstimator or the bus values) -> LossFallback.
    G1Controller.policy_tick runs it, and so do the replay tools (tools/vision_to_physics.py --path controller), so a
    simulated replay processes the reference with exactly the controller's code (before, the replays held the last
    tracked frame and low-passed it themselves: no hold timing, no return to stance, no recovery blend).
LossFallback: valid input passes; invalid input never becomes new motion. Before any valid input the caller's q
    passes through ("no_valid_reference"). Two modes (configs/wbc_controller.json loss_fallback.mode):
    "hold_cosine" (the ported behaviour): invalid input holds the last output with dq = 0 for hold_s ("hold"), then
        moves the joints to the stance with a cosine over return_to_stance_s with the root upright at the held heading
        and XY ("returning_to_stance"), then holds the stance ("stance"); after a loss the valid input is blended from
        the last output with a cosine over recover_blend_s ("recovering").
    "natural" (NEW 2026-11-12; the default in wbc_controller.json): no freeze. From the moment of loss the output is a
        critically damped second-order tracker (natural frequency settle_rate_rad_s), started at the last output AND
        its velocity, of a target that moves from the loss pose to the stance along a minimum-jerk S-curve over
        return_s: the motion decelerates smoothly, a short dropout stays practically at the loss pose (the S-curve has
        zero slope and curvature at its start: 2.7 % of the way after 0.3 s of 2.0 s), a long one flows into the return
        without a stop in between. Statuses: "hold" while the target has moved < 2 %, "returning_to_stance", then
        "stance" (exact stance, zero velocity) once return_s + 6 / settle_rate_rad_s has elapsed. When valid input
        returns the output is a minimum-jerk blend over recover_blend_s from the (still running) fallback trajectory to
        the input ("recovering"), continuous in position and velocity at both ends; the output velocities are the
        derivatives of the output pose, EXCEPT the root XY velocity during the recovery blend, which is the blend of
        the two velocities without the catch-up term: the policies follow the root velocity (TWIST observes no root XY),
        so chasing the distance the operator covered during the loss would be commanded as a lunge (0.2 m over a 0.5 s
        blend peaks at 0.75 m/s). State = [root xyz, rotation vector of the root relative to the upright heading
        of the loss pose, joints]; stance = loss XY, stance height, upright at the loss heading, default joints. The
        output is not clipped to joint limits (the overshoot of a stop is v0 / (e * settle_rate): 0.046 rad per rad/s at
        8 rad/s); G1Controller clips policy targets and its PD-reference targets to the limits.
TargetSlewLimiter: clips each joint target step to max_rate_rad_s * dt, dt = clip(t - t_prev, dt_min_s, dt_max_s).
Failure behaviour: wrong shapes, non-finite or non-increasing times and invalid parameters raise ValueError (caller
    bugs); invalid data is signalled by valid=False, never by NaN inside the vectors.
Verification: g1_teleop/tests/test_wbc_core_reference_guard.py (the ported old tests; a frame stamped after the
    fixed-lag window but within reset_gap_s of the previous frame, e.g. a few ms in the future, never changes the
    output while the same frame inside the window does; NOT guarded here: a frame stamped more than reset_gap_s after
    the previous one restarts the buffer and passes through unfiltered, so far-future stamps must be rejected
    upstream, as G1Controller does with watchdog.reference_max_future_ms; the contents of invalid samples never reach
    the fallback output; no aliasing; reset on gaps; exact slew limit) and test_wbc_core_review_fixes.py (conditioner
    defaults, future-published reference never reaching the policy). Closed-loop evidence for the EMA 0.20 s default
    exists only for the OLD controller in MuJoCo (g1_teleop/reports/2026-11-11-sonic-reference-smoothing.md). Simulation only;
    not a claim about the real robot.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

CONDITIONING_MODES = ("off", "ema", "ema2", "fixed_lag", "rate_match", "smooth_lag")
FALLBACK_MODES = ("hold_cosine", "natural")


# ---- cosine helpers and pose blending -------------------------------------------------------------------------------
def cosine_smooth(u: float) -> float:
    """C1 smoothstep 0.5 * (1 - cos(pi * clip(u, 0, 1))): zero velocity at u = 0 and u = 1, 0.5 at u = 0.5."""
    x = float(np.clip(u, 0.0, 1.0))
    return float(0.5 * (1.0 - np.cos(np.pi * x)))


def _rotation_wxyz(q_wxyz: np.ndarray) -> Rotation:
    q = np.asarray(q_wxyz, dtype=np.float64)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


def _wxyz(r: Rotation) -> np.ndarray:
    x, y, z, w = r.as_quat()
    return np.array([w, x, y, z], dtype=np.float64)


def upright_heading_quat(q_root_wxyz: np.ndarray) -> np.ndarray:
    """Yaw-only quaternion [w, x, y, z] with the heading (body +X projected on the floor) of `q_root_wxyz`."""
    f = _rotation_wxyz(q_root_wxyz).apply([1.0, 0.0, 0.0])
    xyzw = Rotation.from_euler("z", float(np.arctan2(f[1], f[0]))).as_quat()
    return np.r_[xyzw[3], xyzw[:3]]


def blend_q36(q_a: np.ndarray, q_b: np.ndarray, a: float) -> np.ndarray:
    """(1 - a) q_a + a q_b on root xyz and joints, geodesic (slerp) interpolation on the root quaternion."""
    q_a = np.asarray(q_a, dtype=np.float64)
    q_b = np.asarray(q_b, dtype=np.float64)
    q = q_a.copy()
    q[:3] = (1.0 - a) * q_a[:3] + a * q_b[:3]
    q[7:] = (1.0 - a) * q_a[7:] + a * q_b[7:]
    r = Rotation.from_quat(np.stack([q_a[[4, 5, 6, 3]], q_b[[4, 5, 6, 3]]]))
    xyzw = (r[0] * Rotation.from_rotvec(a * (r[0].inv() * r[1]).as_rotvec())).as_quat()
    q[3:7] = [xyzw[3], xyzw[0], xyzw[1], xyzw[2]]
    return q


# ---- reference conditioning -----------------------------------------------------------------------------------------
class CausalReferencePoseFilter:
    """First-order low-pass of the reference pose (see the module docstring). step(q, t, valid) -> q or None."""

    def __init__(self, tau_s: float, *, reset_gap_s: float = 0.15) -> None:
        tau_s, reset_gap_s = float(tau_s), float(reset_gap_s)
        if not np.isfinite(tau_s) or tau_s < 0.0:
            raise ValueError("tau_s must be finite and >= 0")
        if not np.isfinite(reset_gap_s) or reset_gap_s <= 0.0:
            raise ValueError("reset_gap_s must be finite and positive")
        self.tau_s, self.reset_gap_s = tau_s, reset_gap_s
        self._last_time_s: float | None = None
        self._dt_prev_t = 0.0
        self.reset()

    def reset(self) -> None:
        self._y: np.ndarray | None = None
        self._last_valid_time_s: float | None = None

    def step(self, q: np.ndarray | None, timestamp_s: float, valid: bool = True) -> np.ndarray | None:
        t_s = float(timestamp_s)
        if not np.isfinite(t_s):
            raise ValueError("timestamp_s must be finite")
        if self._last_time_s is not None and not t_s > self._last_time_s:
            raise ValueError("timestamp_s must be strictly increasing")
        self._last_time_s = t_s
        if not valid:
            self.reset()
            return None
        x = np.asarray(q, dtype=np.float64)
        if x.ndim != 1 or x.size < 8:
            raise ValueError(f"q must be a 1-D vector [xyz, wxyz, joints], got shape {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("q must be finite when valid")
        norm = float(np.linalg.norm(x[3:7]))
        if norm < 1e-9:
            raise ValueError("q root quaternion has zero norm")
        if self.tau_s == 0.0:
            return x.copy()
        restart = (self._y is None or self._y.shape != x.shape
                   or t_s - float(self._last_valid_time_s) > self.reset_gap_s)
        self._last_valid_time_s = t_s
        if restart:
            self._y = x.copy()
            self._y[3:7] /= norm
            self._dt_prev_t = t_s
            return self._y.copy()
        alpha = (t_s - self._dt_prev_t) / (self.tau_s + (t_s - self._dt_prev_t))
        self._dt_prev_t = t_s
        y = self._y
        y[:3] += alpha * (x[:3] - y[:3])
        y[7:] += alpha * (x[7:] - y[7:])
        qx = x[3:7] / norm
        if float(np.dot(qx, y[3:7])) < 0.0:               # q and -q are the same rotation: blend on the short arc
            qx = -qx
        quat = y[3:7] + alpha * (qx - y[3:7])
        y[3:7] = quat / np.linalg.norm(quat)
        return y.copy()


class CascadedReferencePoseFilter:
    """Critically damped second-order low-pass = two CausalReferencePoseFilter stages with the same tau in series
    (NEW 2026-11-12, main thread). Transfer function per channel 1 / (1 + s tau)^2: -40 dB/decade above 1 / (2 pi tau)
    instead of -20, so for the same lag it removes more of the > 5 Hz jitter. Group delay at low frequency = 2 tau
    (tau 0.07 s: about 0.13 s, the same as the first-order tau 0.2 s at 1-2 Hz). Same input contract, validity
    handling and reset rules as CausalReferencePoseFilter (an invalid sample clears both stages)."""

    def __init__(self, tau_s: float, *, reset_gap_s: float = 0.15) -> None:
        self.tau_s = float(tau_s)
        self.reset_gap_s = float(reset_gap_s)
        self.stage1 = CausalReferencePoseFilter(tau_s, reset_gap_s=reset_gap_s)
        self.stage2 = CausalReferencePoseFilter(tau_s, reset_gap_s=reset_gap_s)

    def reset(self) -> None:
        self.stage1.reset()
        self.stage2.reset()

    def step(self, q: np.ndarray | None, timestamp_s: float, valid: bool = True) -> np.ndarray | None:
        y1 = self.stage1.step(q, timestamp_s, valid)
        return self.stage2.step(y1, timestamp_s, valid and y1 is not None)


class FixedLagReferenceSmoother:
    """Fixed-lag (delayed, zero-phase) smoother: output(now) = local fit around now - delay_s of the frames received
    (frame time = host publish time). While fewer than two frames lie in the window the frame nearest to the
    evaluation time is held. A gap > reset_gap_s or a frame time going backwards restarts the buffer."""

    def __init__(self, delay_s: float, *, half_window_s: float | None = None, reset_gap_s: float = 0.25) -> None:
        delay_s = float(delay_s)
        half = delay_s if half_window_s is None else float(half_window_s)
        reset_gap_s = float(reset_gap_s)
        if not np.isfinite(delay_s) or delay_s <= 0.0:
            raise ValueError("delay_s must be finite and positive")
        if not np.isfinite(half) or half <= 0.0 or half > delay_s + 1e-12:
            raise ValueError("half_window_s must be in (0, delay_s]")
        if not np.isfinite(reset_gap_s) or reset_gap_s <= 0.0:
            raise ValueError("reset_gap_s must be finite and positive")
        self.delay_s, self.half_window_s, self.reset_gap_s = delay_s, half, reset_gap_s
        self.sigma_s = 0.5 * half
        self._last_now: float | None = None
        self.reset()

    def reset(self) -> None:
        self._t: list[float] = []
        self._q: list[np.ndarray] = []

    def _push(self, q: np.ndarray, frame_t: float) -> None:
        if self._q and np.array_equal(q, self._q[-1]):
            return                                           # same frame seen again on a later tick
        if self._t and (frame_t < self._t[-1] - 1e-3 or frame_t - self._t[-1] > self.reset_gap_s):
            self.reset()                                     # writer restarted or tracking gap: drop old motion
        if self._t and frame_t <= self._t[-1]:
            frame_t = self._t[-1] + 1e-4                     # keep times strictly increasing (age rounding)
        self._t.append(frame_t)
        self._q.append(q.copy())

    def step(self, q: np.ndarray | None, frame_time_s: float, now_s: float, valid: bool = True) -> np.ndarray | None:
        now = float(now_s)
        if not np.isfinite(now):
            raise ValueError("now_s must be finite")
        if self._last_now is not None and not now > self._last_now:
            raise ValueError("now_s must be strictly increasing")
        self._last_now = now
        if not valid:
            self.reset()
            return None
        x = np.asarray(q, dtype=np.float64)
        ft = float(frame_time_s)
        if x.ndim != 1 or x.size < 8:
            raise ValueError(f"q must be a 1-D vector [xyz, wxyz, joints], got shape {x.shape}")
        if not np.isfinite(x).all() or not np.isfinite(ft):
            raise ValueError("q and frame_time_s must be finite when valid")
        if self._q and self._q[-1].shape != x.shape:
            self.reset()
        nq = float(np.linalg.norm(x[3:7]))
        if nq < 1e-9:
            raise ValueError("q root quaternion has zero norm")
        x = x.copy()
        x[3:7] /= nq
        self._push(x, ft)
        t_eval = now - self.delay_s
        horizon = t_eval - self.half_window_s - 0.05
        while len(self._t) > 2 and self._t[1] < horizon:     # keep one frame before the window for the hold case
            self._t.pop(0)
            self._q.pop(0)
        t = np.asarray(self._t)
        Q = np.asarray(self._q)
        m = np.abs(t - t_eval) <= self.half_window_s
        if int(m.sum()) < 2:
            return Q[int(np.argmin(np.abs(t - t_eval)))].copy()
        tw, Qw = t[m] - t_eval, Q[m]
        w = np.exp(-0.5 * (tw / self.sigma_s) ** 2)
        sw, swt, swtt = w.sum(), (w * tw).sum(), (w * tw * tw).sum()
        den = sw * swtt - swt * swt
        y = np.empty_like(x)
        lin = np.r_[0:3, 7:x.size]
        swy = w @ Qw[:, lin]
        if den > 1e-12 * max(sw * swtt, 1e-30):
            swty = (w * tw) @ Qw[:, lin]
            y[lin] = (swtt * swy - swt * swty) / den         # intercept of the weighted line at t_eval
        else:
            y[lin] = swy / sw
        y[lin] = np.clip(y[lin], Qw[:, lin].min(0), Qw[:, lin].max(0))
        quats = Qw[:, 3:7].copy()
        ref = quats[int(np.argmax(w))]
        quats[(quats @ ref) < 0.0] *= -1.0
        qm = w @ quats
        y[3:7] = qm / np.linalg.norm(qm)
        return y


class WindowedReferenceSmoother:
    """Delayed zero-phase smoother with short-gap bridging and fitted velocities (mode "smooth_lag", NEW 2026-11-20).

    Purpose: trade human-to-robot delay for a band-limited reference. The policy follows whatever the reference
    contains, including its noise (g1_teleop/reports/2026-11-11-sonic-reference-smoothing.md); a causal low-pass
    strong enough to remove it distorts the phase, a delayed symmetric window does not.
    Input:   step(q, frame_time_s, now_s, valid): q (7 + n,) [xyz m, root quaternion wxyz, body], frame_time_s = host
             publish time of that frame, now_s = policy tick time (strictly increasing), valid = this tick's bus
             reference is usable. An invalid tick adds nothing (its q is ignored).
    Output:  (q_out (7 + n,), dq_out (6 + n,), valid_out) for the instant t_eval = now_s - delay_s, or
             (None, None, False) when t_eval is not supported by measured frames.
             q_out = Gaussian-weighted (sigma_s) local LINEAR fit of the buffered frames within +-delay_s of t_eval,
             evaluated at t_eval and clamped to the range of the values in the window (no overshoot); the root
             orientation is fitted as a rotation vector relative to the frame nearest to t_eval. dq_out = the slope of
             the same fit (root linear velocity in W, root angular velocity in the pelvis frame, body rates): position
             and velocity always agree. Frequency response of the Gaussian: -3 dB at 0.133 / sigma_s Hz (sigma 0.05 s:
             2.7 Hz; 0.08 s: 1.7 Hz); choose delay_s >= 2.5 sigma_s so the window is not truncated.
    Bridging: a gap between two consecutive measured frames of at most bridge_max_gap_s (<= delay_s: the frame that
             ends the gap must already have arrived when t_eval reaches the gap) is filled, when that frame arrives,
             with frames interpolated linearly (slerp on the root) every fill_dt_s between the two measured frames
             (only gaps longer than 2.5 fill_dt_s: an ordinary 30 Hz frame interval is not a gap):
             the output moves through the gap on the chord, only interpolation between measurements, never an
             extrapolation. A longer gap is not bridged: valid_out turns False when t_eval passes the last frame
             before it (so the caller's loss fallback starts exactly at the last measured pose) and True again
             delay_s after the reference came back.
    Support: valid_out iff measured (or bridged) frames exist on both sides of t_eval no further apart than
             max(bridge_max_gap_s, support_gap_s).
    Failure: non-finite / non-increasing now_s, non-finite valid input, a zero root quaternion, wrong shapes or invalid
             parameters raise ValueError. A frame time going backwards by more than 1 ms, or a change of the vector
             size, restarts the buffer.
    Verify:  g1_teleop/tests/test_wbc_core_reference_guard.py (smooth_lag tests). Simulation only.
    """

    def __init__(self, delay_s: float, sigma_s: float, *, bridge_max_gap_s: float = 0.0, fill_dt_s: float = 0.02,
                 support_gap_s: float = 0.1) -> None:
        delay_s, sigma_s = float(delay_s), float(sigma_s)
        bridge, fill_dt, support = float(bridge_max_gap_s), float(fill_dt_s), float(support_gap_s)
        if not (np.isfinite(delay_s) and delay_s > 0.0):
            raise ValueError("delay_s must be finite and positive")
        if not (np.isfinite(sigma_s) and 0.0 < sigma_s <= delay_s):
            raise ValueError("sigma_s must be in (0, delay_s]")
        if not (np.isfinite(bridge) and 0.0 <= bridge <= delay_s + 1e-12):
            raise ValueError("bridge_max_gap_s must be in [0, delay_s]")
        if not (np.isfinite(fill_dt) and fill_dt > 0.0 and np.isfinite(support) and support > 0.0):
            raise ValueError("fill_dt_s and support_gap_s must be finite and positive")
        self.delay_s, self.sigma_s, self.bridge_max_gap_s = delay_s, sigma_s, bridge
        self.fill_dt_s, self.support_gap_s = fill_dt, support
        self._last_now: float | None = None
        self.n_bridged_gaps = 0
        self.reset()

    def reset(self) -> None:
        self._t: list[float] = []
        self._q: list[np.ndarray] = []

    def _push(self, x: np.ndarray, ft: float) -> None:
        if self._q and ft <= self._t[-1] + 1e-9 and np.array_equal(x, self._q[-1]):
            return                                           # same frame (same time, same content) seen again
        if self._t and (self._q[-1].shape != x.shape or ft < self._t[-1] - 1e-3):
            self.reset()
        if self._t and ft <= self._t[-1]:
            ft = self._t[-1] + 1e-4
        if self._t:
            gap = ft - self._t[-1]
            if 2.5 * self.fill_dt_s < gap <= self.bridge_max_gap_s:   # bridge: chord between the two measurements
                t0, q0 = self._t[-1], self._q[-1]
                n = int(math.ceil(gap / self.fill_dt_s)) - 1
                for k in range(1, n + 1):
                    u = k / (n + 1.0)
                    self._t.append(t0 + u * gap)
                    self._q.append(blend_q36(q0, x, u))
                self.n_bridged_gaps += 1
        self._t.append(ft)
        self._q.append(x.copy())

    def step(self, q: np.ndarray | None, frame_time_s: float, now_s: float,
             valid: bool = True) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
        now = float(now_s)
        if not np.isfinite(now):
            raise ValueError("now_s must be finite")
        if self._last_now is not None and not now > self._last_now:
            raise ValueError("now_s must be strictly increasing")
        self._last_now = now
        if valid:
            x = np.asarray(q, dtype=np.float64)
            ft = float(frame_time_s)
            if x.ndim != 1 or x.size < 8:
                raise ValueError(f"q must be a 1-D vector [xyz, wxyz, body], got shape {x.shape}")
            if not np.isfinite(x).all() or not np.isfinite(ft):
                raise ValueError("q and frame_time_s must be finite when valid")
            nq = float(np.linalg.norm(x[3:7]))
            if nq < 1e-9:
                raise ValueError("q root quaternion has zero norm")
            x = x.copy()
            x[3:7] /= nq
            self._push(x, ft)
        if not self._t:
            return None, None, False
        t_eval = now - self.delay_s
        horizon = t_eval - self.delay_s - 0.05
        while len(self._t) > 2 and self._t[1] < horizon:
            self._t.pop(0)
            self._q.pop(0)
        t = np.asarray(self._t)
        i_next = int(np.searchsorted(t, t_eval - 1e-9, side="left"))   # first frame at or after t_eval
        if i_next >= t.size or (i_next == 0 and t[0] > t_eval + 1e-9):
            return None, None, False                                 # no frame after / before t_eval
        t_prev = t[i_next] if t[i_next] <= t_eval + 1e-9 else t[i_next - 1]
        if t[i_next] - t_prev > max(self.bridge_max_gap_s, self.support_gap_s):
            return None, None, False                                 # t_eval lies in an unbridged gap
        m = np.abs(t - t_eval) <= self.delay_s
        Q = np.asarray(self._q)[m]
        tw = t[m] - t_eval
        w = np.exp(-0.5 * (tw / self.sigma_s) ** 2)
        sw, swt, swtt = w.sum(), (w * tw).sum(), (w * tw * tw).sum()
        den = sw * swtt - swt * swt
        fit = bool(tw.size >= 2 and den > 1e-12 * max(sw * swtt, 1e-30))
        n = Q.shape[1] - 7
        y, dy = np.empty(7 + n), np.zeros(6 + n)
        lin = np.r_[0:3, 7:7 + n]
        lin_v = np.r_[0:3, 6:6 + n]

        def line(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            swy = w @ Y
            if not fit:
                return swy / sw, np.zeros(Y.shape[1])
            swty = (w * tw) @ Y
            return (swtt * swy - swt * swty) / den, (sw * swty - swt * swy) / den

        a, b = line(Q[:, lin])
        y[lin] = np.clip(a, Q[:, lin].min(0), Q[:, lin].max(0))
        dy[lin_v] = b
        r_ref = _rotation_wxyz(Q[int(np.argmax(w)), 3:7])
        rv = (r_ref.inv() * Rotation.from_quat(Q[:, [4, 5, 6, 3]])).as_rotvec()
        ra, rb = line(rv)
        y[3:7] = _wxyz(r_ref * Rotation.from_rotvec(ra))
        dy[3:6] = so3_right_jacobian(ra) @ rb
        return y, dy, True


class HysteresisDeadband:
    """Play (backlash) operator on a reference vector [root xyz (m), root quat wxyz, body (n,)] (NEW 2026-11-20,
    "hold rather than shake"): the output stays where it is until the input has moved more than the threshold away
    from it, then it follows at exactly that distance. A wobble of peak-to-peak amplitude below twice the threshold
    produces no output motion at all; a sustained motion is reproduced with a constant offset equal to the threshold
    (a static pose error of at most the threshold, by construction, on every component).

    body: per component, |out - in| <= body (units of the body vector: rad for robot joints). Root position: Euclidean
    ball of radius root_pos_m. Root orientation: geodesic ball of radius root_rot_rad. A threshold of 0 passes that
    part through unchanged. The output is continuous in value whenever the input is; it is NOT smooth in velocity
    (it starts moving at the input's speed), so it runs BEFORE the delayed smoother, which rounds those corners and
    supplies the velocities. `step(q)` returns a new array; `reset()` forgets the held pose (the next output equals
    the input). No time base: one call per valid input frame."""

    def __init__(self, body: float = 0.0, root_pos_m: float = 0.0, root_rot_rad: float = 0.0) -> None:
        self.body, self.root_pos_m, self.root_rot_rad = float(body), float(root_pos_m), float(root_rot_rad)
        for v in (self.body, self.root_pos_m, self.root_rot_rad):
            if not math.isfinite(v) or v < 0.0:
                raise ValueError("deadband thresholds must be finite and >= 0")
        self.reset()

    @property
    def enabled(self) -> bool:
        return max(self.body, self.root_pos_m, self.root_rot_rad) > 0.0

    def reset(self) -> None:
        self._y: np.ndarray | None = None

    def describe(self) -> dict:
        return {"body": self.body, "root_pos_m": self.root_pos_m, "root_rot_rad": self.root_rot_rad}

    def step(self, q: np.ndarray) -> np.ndarray:
        x = np.asarray(q, dtype=np.float64)
        if x.ndim != 1 or x.shape[0] < 7 or not np.all(np.isfinite(x)):
            raise ValueError("deadband input must be a finite [root xyz, quat wxyz, body] vector")
        if self._y is None or self._y.shape != x.shape:
            self._y = x.copy()
            return x.copy()
        y = self._y
        if self.root_pos_m > 0.0:
            d = x[0:3] - y[0:3]
            n = float(np.linalg.norm(d))
            if n > self.root_pos_m:
                y[0:3] = x[0:3] - d * (self.root_pos_m / n)
        else:
            y[0:3] = x[0:3]
        if self.root_rot_rad > 0.0:
            ry, rx = _rotation_wxyz(y[3:7]), _rotation_wxyz(x[3:7])
            rv = (ry.inv() * rx).as_rotvec()                  # held -> input, in the held frame
            a = float(np.linalg.norm(rv))
            if a > self.root_rot_rad:
                y[3:7] = _wxyz(ry * Rotation.from_rotvec(rv * ((a - self.root_rot_rad) / a)))
        else:
            y[3:7] = x[3:7]
        if self.body > 0.0:
            y[7:] = np.clip(y[7:], x[7:] - self.body, x[7:] + self.body)
        else:
            y[7:] = x[7:]
        return y.copy()


class RateMatchedReferenceConditioner:
    """Causal rate-matching conditioner for multi-rate bus streams (default 30 Hz vision -> 50 Hz policy ticks).

    Input:   q (7 + n,) pose [xyz (m), root_quat_wxyz, joints (rad)], frame_time_s (source publish/capture monotonic s),
             now_s (strictly increasing controller tick monotonic s), valid (bool).
    Output:  conditioned q (7 + n,) float64 at now_s, or None when valid is False.
    Method:  deduplicates identical repeated polls of a slower bus stream, interpolates causally between arrived
             keyframes at t_eval = now_s - delay_s (clamped to [t_first, t_last] using linear blend on xyz/joints and
             shortest-arc SLERP on root_quat_wxyz), then optionally applies CausalReferencePoseFilter(q_ema_tau_s).
    Failure: non-finite/non-increasing now_s, non-finite inputs when valid, invalid parameter values, or wrong vector
             shape raise ValueError; tracking gaps (> reset_gap_s), backward frame timestamps, or valid=False reset
             both the keyframe buffer and the trailing low-pass state.
    Verify:  g1_teleop/tests/test_wbc_core_reference_guard.py, test_walking_closed_loop.py.
    """

    def __init__(self, delay_s: float = 0.04, q_ema_tau_s: float = 0.045, *, reset_gap_s: float = 0.25) -> None:
        delay_s, q_ema_tau_s, reset_gap_s = float(delay_s), float(q_ema_tau_s), float(reset_gap_s)
        if not np.isfinite(delay_s) or delay_s < 0.0:
            raise ValueError("delay_s must be finite and >= 0")
        if not np.isfinite(q_ema_tau_s) or q_ema_tau_s < 0.0:
            raise ValueError("q_ema_tau_s must be finite and >= 0")
        if not np.isfinite(reset_gap_s) or reset_gap_s <= 0.0:
            raise ValueError("reset_gap_s must be finite and positive")
        self.delay_s = delay_s
        self.q_ema_tau_s = q_ema_tau_s
        self.reset_gap_s = reset_gap_s
        self._last_now: float | None = None
        self._t: list[float] = []
        self._q: list[np.ndarray] = []
        self._filter = (
            CausalReferencePoseFilter(q_ema_tau_s, reset_gap_s=reset_gap_s) if q_ema_tau_s > 0.0 else None
        )

    def reset(self) -> None:
        self._t.clear()
        self._q.clear()
        if self._filter is not None:
            self._filter.reset()

    def _push(self, x: np.ndarray, ft: float) -> None:
        if self._q and abs(ft - self._t[-1]) <= 1e-9 and np.array_equal(x, self._q[-1]):
            return
        if self._t and (
            self._q[-1].shape != x.shape or ft < self._t[-1] - 1e-3 or ft - self._t[-1] > self.reset_gap_s
        ):
            self.reset()
        if self._t and ft <= self._t[-1]:
            ft = self._t[-1] + 1e-4
        self._t.append(ft)
        self._q.append(x.copy())

    def step(self, q: np.ndarray | None, frame_time_s: float, now_s: float, valid: bool = True) -> np.ndarray | None:
        now = float(now_s)
        if not np.isfinite(now):
            raise ValueError("now_s must be finite")
        if self._last_now is not None and not now > self._last_now:
            raise ValueError("now_s must be strictly increasing")
        self._last_now = now
        if not valid:
            self.reset()
            if self._filter is not None:
                self._filter._last_time_s = now
            return None
        x = np.asarray(q, dtype=np.float64)
        ft = float(frame_time_s)
        if x.ndim != 1 or x.size < 8:
            raise ValueError(f"q must be a 1-D vector [xyz, wxyz, joints], got shape {x.shape}")
        if not np.isfinite(x).all() or not np.isfinite(ft):
            raise ValueError("q and frame_time_s must be finite when valid")
        nq = float(np.linalg.norm(x[3:7]))
        if nq < 1e-9:
            raise ValueError("q root quaternion has zero norm")
        x = x.copy()
        x[3:7] /= nq
        if self.delay_s > 0.0:
            self._push(x, ft)
            t_eval = now - self.delay_s
            horizon = t_eval - 0.1
            while len(self._t) > 2 and self._t[1] < horizon:
                self._t.pop(0)
                self._q.pop(0)
            if len(self._t) == 1 or t_eval <= self._t[0]:
                q_interp = self._q[0].copy()
            elif t_eval >= self._t[-1]:
                q_interp = self._q[-1].copy()
            else:
                idx = int(np.searchsorted(self._t, t_eval, side="right"))
                t0, q0 = self._t[idx - 1], self._q[idx - 1]
                t1, q1 = self._t[idx], self._q[idx]
                u = (t_eval - t0) / max(t1 - t0, 1e-9)
                q_interp = blend_q36(q0, q1, u)
        else:
            q_interp = x
        if self._filter is not None:
            out = self._filter.step(q_interp, now, True)
            assert out is not None
            return out
        return q_interp


class ReferenceConditioner:
    """Selects and runs the reference conditioning of one control mode (configs/wbc_controller.json ::
    reference_conditioning). `apply(q, frame_time_s, now_s, valid)` returns the conditioned q (a new array; `q`
    itself when the mode is off or the filter holds no output) and always advances the filter clock."""

    def __init__(self, mode: str = "off", *, q_ema_tau_s: float = 0.0, delay_s: float = 0.0,
                 reset_gap_s: float = 0.25, sigma_s: float = 0.0, bridge_max_gap_s: float = 0.0,
                 deadband: dict | None = None) -> None:
        if mode not in CONDITIONING_MODES:
            raise ValueError(f"reference_conditioning.mode {mode!r} not in {CONDITIONING_MODES}")
        self.q_ema_tau_s = float(q_ema_tau_s) if mode in ("ema", "ema2", "rate_match") else 0.0
        self.delay_s = float(delay_s) if mode in ("fixed_lag", "rate_match", "smooth_lag") else 0.0
        self.reset_gap_s = float(reset_gap_s)
        self.sigma_s = float(sigma_s) if mode == "smooth_lag" else 0.0
        self.bridge_max_gap_s = float(bridge_max_gap_s) if mode == "smooth_lag" else 0.0
        self.filter: CausalReferencePoseFilter | CascadedReferencePoseFilter | None = None
        self.smoother: FixedLagReferenceSmoother | None = None
        self.rate_matcher: RateMatchedReferenceConditioner | None = None
        self.windowed: WindowedReferenceSmoother | None = None
        db = deadband or {}                                  # only with "smooth_lag": the smoother rounds its corners
        self.deadband = HysteresisDeadband(float(db.get("body", 0.0)), float(db.get("root_pos_m", 0.0)),
                                           float(db.get("root_rot_rad", 0.0))) if mode == "smooth_lag" else \
            HysteresisDeadband()
        if mode == "smooth_lag":
            self.windowed = WindowedReferenceSmoother(self.delay_s, self.sigma_s,
                                                      bridge_max_gap_s=self.bridge_max_gap_s)
        elif mode == "ema" and self.q_ema_tau_s > 0.0:
            self.filter = CausalReferencePoseFilter(self.q_ema_tau_s, reset_gap_s=self.reset_gap_s)
        elif mode == "ema2" and self.q_ema_tau_s > 0.0:
            self.filter = CascadedReferencePoseFilter(self.q_ema_tau_s, reset_gap_s=self.reset_gap_s)
        elif mode == "fixed_lag" and self.delay_s > 0.0:
            self.smoother = FixedLagReferenceSmoother(self.delay_s, reset_gap_s=self.reset_gap_s)
        elif mode == "rate_match" and (self.delay_s > 0.0 or self.q_ema_tau_s > 0.0):
            self.rate_matcher = RateMatchedReferenceConditioner(
                self.delay_s, self.q_ema_tau_s, reset_gap_s=self.reset_gap_s
            )
        else:
            mode = "off"
        self.mode = mode

    @classmethod
    def from_config(cls, rc_all: dict, control: str) -> "ReferenceConditioner":
        """Top-level keys overridden by per_control[control]; a control not in apply_to_controls is "off". Missing
        keys take the g1_imitation defaults (mode "ema", apply_to_controls ["policy"] = the old ["sonic"], reset_gap_s
        0.15 s for ema and 0.25 s for fixed_lag / rate_match); configs/wbc_controller.json sets every key explicitly."""
        rc = {**rc_all, **rc_all.get("per_control", {}).get(control, {})}
        applies = control in rc.get("apply_to_controls", ["policy"])
        mode = str(rc.get("mode", "ema")) if applies else "off"
        if mode not in CONDITIONING_MODES:
            raise ValueError(f"reference_conditioning.mode {mode!r} not in {CONDITIONING_MODES}")
        return cls(mode, q_ema_tau_s=float(rc.get("q_ema_tau_s", 0.0)), delay_s=float(rc.get("delay_s", 0.0)),
                   reset_gap_s=float(rc.get("reset_gap_s", 0.15 if mode in ("ema", "ema2") else 0.25)),
                   sigma_s=float(rc.get("smooth_sigma_s", 0.0)), bridge_max_gap_s=float(rc.get("bridge_max_gap_s", 0.0)),
                   deadband=rc.get("deadband"))

    def describe(self) -> dict:
        out = {"mode": self.mode, "q_ema_tau_s": self.q_ema_tau_s, "delay_s": self.delay_s,
               "reset_gap_s": self.reset_gap_s}
        if self.windowed is not None:
            out.update(smooth_sigma_s=self.sigma_s, bridge_max_gap_s=self.bridge_max_gap_s)
            if self.deadband.enabled:
                out["deadband"] = self.deadband.describe()
        return out

    def apply_full(self, q: np.ndarray, frame_time_s: float, now_s: float,
                   valid: bool) -> tuple[np.ndarray, np.ndarray | None, bool]:
        """(conditioned q, its velocities or None, output validity). Every mode but "smooth_lag": (apply(...), None,
        valid). "smooth_lag": the delayed smoother's own pose, fitted velocities and validity (it keeps producing the
        buffered motion for delay_s after the input turned invalid, bridges short gaps, and is invalid for delay_s
        after the input came back); when it is invalid the caller's q is returned unchanged."""
        if self.windowed is None:
            return self.apply(q, frame_time_s, now_s, valid), None, bool(valid)
        q_w = self.deadband.step(q) if (valid and self.deadband.enabled) else q   # held through invalid frames
        y, dy, ok = self.windowed.step(q_w if valid else None, frame_time_s if valid else now_s, now_s, valid)
        if not ok:
            return np.asarray(q, dtype=np.float64), None, False
        return y, dy, True

    def apply(self, q: np.ndarray, frame_time_s: float, now_s: float, valid: bool) -> np.ndarray:
        if self.filter is not None:                         # invalid / stale samples clear the filter memory
            out = self.filter.step(q if valid else None, now_s, valid)
        elif self.smoother is not None:
            out = self.smoother.step(q if valid else None, frame_time_s if valid else now_s, now_s, valid)
        elif self.rate_matcher is not None:
            out = self.rate_matcher.step(q if valid else None, frame_time_s if valid else now_s, now_s, valid)
        else:
            out = None
        return np.asarray(q, dtype=np.float64) if out is None else out


# ---- reference velocities from the conditioned pose ----------------------------------------------------------------
VELOCITY_SOURCES = ("conditioned", "reference")


class ReferenceVelocityEstimator:
    """dq35 (root linear velocity in W, root angular velocity in the pelvis frame, joint velocities; contract
    RobotReference) from a stream of conditioned q36 samples: secant between the newest sample and the oldest one no
    older than window_s (module docstring). The first sample after a reset has zero velocity; a sample whose time does
    not advance returns the last estimate; an invalid sample or a gap > reset_gap_s clears the history."""

    def __init__(self, window_s: float = 5.0 / 30.0, *, reset_gap_s: float = 0.15) -> None:
        if not (math.isfinite(window_s) and window_s > 0.0 and math.isfinite(reset_gap_s) and reset_gap_s > 0.0):
            raise ValueError("window_s and reset_gap_s must be positive")
        self.window_s = float(window_s)
        self.reset_gap_s = float(reset_gap_s)
        self.reset()

    def reset(self) -> None:
        self._hist: list[tuple[float, np.ndarray]] = []
        self._last: np.ndarray | None = None

    def step(self, q: np.ndarray, t_s: float, valid: bool = True) -> np.ndarray:
        t_s = float(t_s)
        if not math.isfinite(t_s):
            raise ValueError("velocity estimator time must be finite")
        q = np.asarray(q, dtype=np.float64)
        if q.ndim != 1 or q.shape[0] < 7:
            raise ValueError("q must be a q36-style vector")
        n = q.shape[0] - 7
        if not valid:
            self.reset()
            return np.zeros(6 + n)
        if self._hist:
            t_prev = self._hist[-1][0]
            if t_s < t_prev:
                raise ValueError("velocity estimator time must not decrease")
            if t_s == t_prev:
                return np.zeros(6 + n) if self._last is None else self._last.copy()
            if t_s - t_prev > self.reset_gap_s:
                self.reset()
        self._hist.append((t_s, q.copy()))
        while len(self._hist) > 1 and self._hist[0][0] < t_s - self.window_s - 1e-9:
            self._hist.pop(0)
        if len(self._hist) == 1:
            self._last = np.zeros(6 + n)
            return self._last.copy()
        t0, q0 = self._hist[0]
        dt = t_s - t0
        dq = np.empty(6 + n)
        dq[0:3] = (q[0:3] - q0[0:3]) / dt
        dq[3:6] = (_rotation_wxyz(q0[3:7]).inv() * _rotation_wxyz(q[3:7])).as_rotvec() / dt
        dq[6:] = (q[7:] - q0[7:]) / dt
        self._last = dq
        return dq.copy()


# ---- the controller's reference path --------------------------------------------------------------------------------
class PolicyReferencePath:
    """Conditioner -> velocities -> loss fallback for one control mode (configs/wbc_controller.json:
    reference_conditioning incl. .velocity, loss_fallback). `step(q_in, dq_in, frame_t, t_s, valid)` returns
    (q_live (7 + n,), dq_live (6 + n,), fallback status); q_in / dq_in are the bus reference (or the caller's stance and
    zeros when invalid), frame_t its host publish time (t_s when invalid), t_s the policy tick time (strictly
    increasing). The objects are public (conditioner, ref_velocity, fallback) for diagnostics and tests."""

    def __init__(self, cfg: dict, control: str, stance_q: np.ndarray, stance_height_m: float) -> None:
        rc = cfg.get("reference_conditioning", {}) or {}
        rc_eff = {**rc, **rc.get("per_control", {}).get(control, {})}
        applies = control in rc_eff.get("apply_to_controls", ["policy"])
        raw_jv_scale = rc_eff.get("joint_vel_scale", 1.0) if applies else 1.0
        if isinstance(raw_jv_scale, bool) or not isinstance(raw_jv_scale, (int, float)):
            raise ValueError(f"reference_conditioning.joint_vel_scale must be finite >= 0, got {raw_jv_scale!r}")
        self.joint_vel_scale = float(raw_jv_scale)
        if not math.isfinite(self.joint_vel_scale) or self.joint_vel_scale < 0.0:
            raise ValueError(f"reference_conditioning.joint_vel_scale must be finite >= 0, got {raw_jv_scale!r}")
        raw_jv_max = rc_eff.get("max_joint_vel_rad_s", 0.0) if applies else 0.0
        if raw_jv_max is None:
            raw_jv_max = 0.0
        if isinstance(raw_jv_max, bool) or not isinstance(raw_jv_max, (int, float)):
            raise ValueError(f"reference_conditioning.max_joint_vel_rad_s must be finite >= 0, got {raw_jv_max!r}")
        self.max_joint_vel_rad_s = float(raw_jv_max)
        if not math.isfinite(self.max_joint_vel_rad_s) or self.max_joint_vel_rad_s < 0.0:
            raise ValueError(f"reference_conditioning.max_joint_vel_rad_s must be finite >= 0, got {raw_jv_max!r}")
        self.conditioner = ReferenceConditioner.from_config(rc, control)
        vcfg = rc.get("velocity", {}) or {}
        self.velocity_source = str(vcfg.get("source", "reference"))
        if self.velocity_source not in VELOCITY_SOURCES:
            raise ValueError(f"reference_conditioning.velocity.source {self.velocity_source!r} not in {VELOCITY_SOURCES}")
        self.ref_velocity = ReferenceVelocityEstimator(float(vcfg.get("window_s", 5.0 / 30.0)),
                                                       reset_gap_s=float(vcfg.get("reset_gap_s", 0.15)))
        self.fallback = LossFallback(cfg["loss_fallback"], stance_q, stance_height_m)
        self.last_conditioned_valid = False

    def step(self, q_in: np.ndarray, dq_in: np.ndarray, frame_t: float, t_s: float,
             valid: bool) -> tuple[np.ndarray, np.ndarray, str]:
        q_c, dq_c, valid = self.conditioner.apply_full(q_in, frame_t, t_s, valid)
        self.last_conditioned_valid = bool(valid)            # "smooth_lag": the smoother's validity, not the input's
        if dq_c is not None:                                 # "smooth_lag": slope of the same fit as the pose
            dq_src = dq_c
        elif self.conditioner.windowed is not None:          # "smooth_lag" without output: nothing to differentiate
            dq_src = np.zeros_like(np.asarray(dq_in, dtype=np.float64))
        elif self.velocity_source == "conditioned":          # velocities that agree with the conditioned pose
            dq_src = self.ref_velocity.step(q_c, t_s, valid)
        else:
            dq_src = np.asarray(dq_in, dtype=np.float64)
        # Advance fallback on unscaled geometric velocities first so LossFallback's critically damped tracker
        # keeps physically consistent initial speeds, then scale/bound joint velocities on the output so
        # recovery catch-up terms ((dr / T_rec) * diff) never bypass joint_vel_scale.
        q_out, dq_out, fb_status = self.fallback.step(q_c, dq_src, t_s, valid)
        if self.joint_vel_scale != 1.0 or self.max_joint_vel_rad_s > 0.0:
            dq_out = dq_out.copy()
            if self.joint_vel_scale != 1.0:
                dq_out[6:] *= self.joint_vel_scale
            if self.max_joint_vel_rad_s > 0.0:
                np.clip(dq_out[6:], -self.max_joint_vel_rad_s, self.max_joint_vel_rad_s, out=dq_out[6:])
        return q_out, dq_out, fb_status

    def describe(self) -> dict:
        out = {**self.conditioner.describe(), "velocity_source": self.velocity_source,
               "velocity_window_s": self.ref_velocity.window_s, "joint_vel_scale": self.joint_vel_scale,
               "loss_fallback": self.fallback.describe()}
        if self.max_joint_vel_rad_s > 0.0:
            out["max_joint_vel_rad_s"] = self.max_joint_vel_rad_s
        return out


# ---- loss fallback --------------------------------------------------------------------------------------------------
def minimum_jerk(u: float) -> tuple[float, float]:
    """(s, ds/du) of the minimum-jerk S-curve 10 x^3 - 15 x^4 + 6 x^5, x = clip(u, 0, 1): zero slope and curvature at
    both ends."""
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x), 30.0 * x * x * (1.0 - x) * (1.0 - x)


def _skew(r: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])


def so3_right_jacobian(r: np.ndarray) -> np.ndarray:
    """J_r(r): body angular velocity = J_r(r) d(r)/dt for R = R0 exp(r)."""
    th = float(np.linalg.norm(r))
    K = _skew(np.asarray(r, dtype=np.float64))
    if th < 1e-6:
        return np.eye(3) - 0.5 * K
    return np.eye(3) - (1.0 - math.cos(th)) / th ** 2 * K + (th - math.sin(th)) / th ** 3 * (K @ K)


def so3_right_jacobian_inv(r: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(r))
    K = _skew(np.asarray(r, dtype=np.float64))
    if th < 1e-6:
        return np.eye(3) + 0.5 * K
    return np.eye(3) + 0.5 * K + (1.0 / th ** 2 - (1.0 + math.cos(th)) / (2.0 * th * math.sin(th))) * (K @ K)


class LossFallback:
    def __init__(self, cfg: dict, default_joints: np.ndarray, stance_height_m: float):
        self.mode = str(cfg.get("mode", "hold_cosine"))
        if self.mode not in FALLBACK_MODES:
            raise ValueError(f"loss_fallback.mode {self.mode!r} not in {FALLBACK_MODES}")
        self.hold_s = float(cfg["hold_s"])
        self.return_s = float(cfg["return_to_stance_s"])
        self.recover_s = float(cfg["recover_blend_s"])
        if min(self.hold_s, self.return_s, self.recover_s) < 0.0 or self.return_s <= 0.0:
            raise ValueError("fallback durations must be non-negative (return_to_stance_s > 0)")
        if self.mode == "natural":
            nat = cfg.get("natural") or {}
            self.nat_return_s = float(nat["return_s"])
            self.nat_rate = float(nat["settle_rate_rad_s"])
            self.nat_recover_s = float(nat["recover_blend_s"])
            if not (self.nat_return_s > 0.0 and self.nat_rate > 0.0 and self.nat_recover_s > 0.0) or \
                    not math.isfinite(self.nat_return_s + self.nat_rate + self.nat_recover_s):
                raise ValueError("loss_fallback.natural return_s, settle_rate_rad_s, recover_blend_s must be positive")
            # coast_s: constant-velocity continuation at the start of a loss; recovery duration =
            # clip(divergence / recover_rate_rad_s, recover_min_s, recover_blend_s) (defaults: no coast, fixed duration)
            self.nat_coast_s = float(nat.get("coast_s", 0.0))
            self.nat_recover_min_s = float(nat.get("recover_min_s", self.nat_recover_s))
            self.nat_recover_rate = float(nat.get("recover_rate_rad_s", 1.0))
            if not (0.0 <= self.nat_coast_s < math.inf and 0.0 < self.nat_recover_min_s <= self.nat_recover_s
                    and 0.0 < self.nat_recover_rate < math.inf):
                raise ValueError("loss_fallback.natural: need coast_s >= 0, 0 < recover_min_s <= recover_blend_s, "
                                 "recover_rate_rad_s > 0")
        self.default_joints = np.asarray(default_joints, np.float64).copy()
        self.stance_height_m = float(stance_height_m)
        self.reset()

    def reset(self) -> None:
        self.last_valid: tuple[float, np.ndarray] | None = None
        self.last_out: np.ndarray | None = None
        self.last_dq: np.ndarray | None = None               # velocity of the last output (natural mode)
        self.loss_start_q: np.ndarray | None = None
        self.recover: tuple[float, np.ndarray] | None = None
        self.last_time: float | None = None
        self._nat: dict | None = None                        # natural mode: running fallback trajectory
        self._nat_recover_t: float | None = None             # natural mode: start of the recovery blend

    def describe(self) -> dict:
        if self.mode == "natural":
            return {"mode": self.mode, "return_s": self.nat_return_s, "settle_rate_rad_s": self.nat_rate,
                    "recover_blend_s": self.nat_recover_s, "coast_s": self.nat_coast_s,
                    "recover_min_s": self.nat_recover_min_s, "recover_rate_rad_s": self.nat_recover_rate}
        return {"mode": self.mode, "hold_s": self.hold_s, "return_to_stance_s": self.return_s,
                "recover_blend_s": self.recover_s}

    # ---- natural mode ----------------------------------------------------------------------------------------------
    def _nat_start(self) -> None:
        """Begin a fallback trajectory at the last output and its velocity (time = that of the last valid input)."""
        q0 = self.last_out
        dq0 = self.last_dq if self.last_dq is not None else np.zeros(q0.shape[0] - 1)
        r_up = _rotation_wxyz(upright_heading_quat(q0[3:7]))
        n = q0.shape[0] - 7
        x0 = np.empty(6 + n)
        x0[0:3] = q0[0:3]
        x0[3:6] = (r_up.inv() * _rotation_wxyz(q0[3:7])).as_rotvec()
        x0[6:] = q0[7:]
        v0 = np.asarray(dq0, dtype=np.float64).copy()
        v0[3:6] = so3_right_jacobian_inv(x0[3:6]) @ v0[3:6]
        xs = x0.copy()
        xs[2] = self.stance_height_m
        xs[3:6] = 0.0
        xs[6:] = self.default_joints
        self._nat = {"t0": float(self.last_valid[0]), "t": float(self.last_valid[0]), "r_up": r_up, "x0": x0,
                     "xs": xs, "y": x0.copy(), "v": v0, "v0": v0.copy(), "coasting": self.nat_coast_s > 0.0}
        self._nat_recover_t = None

    def _nat_advance(self, t_s: float) -> tuple[np.ndarray, np.ndarray, float, bool]:
        """Integrate the tracker to t_s. Returns (q (7 + n,), dq (6 + n,), S-curve value, at_stance)."""
        st = self._nat
        if st["coasting"]:
            e = t_s - st["t0"]
            if e <= self.nat_coast_s:                         # continue at the last velocity
                st["y"], st["t"] = st["x0"] + st["v0"] * e, float(t_s)
            else:                                             # coast over: the settle / return starts from here
                x0 = st["x0"] + st["v0"] * self.nat_coast_s
                st["xs"][0:2] = x0[0:2]
                st.update(x0=x0, y=x0.copy(), v=st["v0"].copy(), t0=st["t0"] + self.nat_coast_s,
                          t=st["t0"] + self.nat_coast_s, coasting=False)
        if st["coasting"]:
            y, v = st["y"], st["v"]
            q = np.empty(y.shape[0] + 1)
            q[0:3] = y[0:3]
            q[3:7] = _wxyz(st["r_up"] * Rotation.from_rotvec(y[3:6]))
            q[7:] = y[6:]
            dq = v.copy()
            dq[3:6] = so3_right_jacobian(y[3:6]) @ v[3:6]
            return q, dq, 0.0, False
        s, _ = minimum_jerk((t_s - st["t0"]) / self.nat_return_s)
        at_stance = (t_s - st["t0"]) >= self.nat_return_s + 6.0 / self.nat_rate
        if at_stance:
            st["y"], st["v"] = st["xs"].copy(), np.zeros_like(st["v"])
        else:
            tgt = st["x0"] + s * (st["xs"] - st["x0"])
            dt = t_s - st["t"]
            w = self.nat_rate
            d = st["y"] - tgt
            c = st["v"] + w * d
            e = math.exp(-w * dt)
            st["y"] = tgt + (d + c * dt) * e                 # exact critically damped step for a constant target
            st["v"] = (st["v"] - w * c * dt) * e
        st["t"] = float(t_s)
        y, v = st["y"], st["v"]
        q = np.empty(y.shape[0] + 1)
        q[0:3] = y[0:3]
        q[3:7] = _wxyz(st["r_up"] * Rotation.from_rotvec(y[3:6]))
        q[7:] = y[6:]
        dq = v.copy()
        dq[3:6] = so3_right_jacobian(y[3:6]) @ v[3:6]
        return q, dq, s, at_stance

    def _step_natural(self, q: np.ndarray, dq: np.ndarray, t_s: float, valid: bool) -> tuple[np.ndarray, np.ndarray, str]:
        if valid:
            out, dq_out, status = q.copy(), dq.copy(), "tracking"
            if self._nat is not None:
                fb_q, fb_dq, _, _ = self._nat_advance(t_s)
                if self._nat_recover_t is None:
                    self._nat_recover_t = float(t_s)         # blend starts on the fallback trajectory (r = 0)
                    div = max(float(np.max(np.abs(q[7:] - fb_q[7:]))), float(np.linalg.norm(
                        (_rotation_wxyz(fb_q[3:7]).inv() * _rotation_wxyz(q[3:7])).as_rotvec())))
                    self._nat_recover_T = float(np.clip(div / self.nat_recover_rate, self.nat_recover_min_s,
                                                        self.nat_recover_s))
                T_rec = self._nat_recover_T
                a = (t_s - self._nat_recover_t) / T_rec
                if a < 1.0:
                    r, dr = minimum_jerk(a)
                    out = blend_q36(fb_q, q, r)
                    diff = np.zeros_like(dq)
                    diff[0:3] = q[0:3] - fb_q[0:3]
                    diff[3:6] = (_rotation_wxyz(fb_q[3:7]).inv() * _rotation_wxyz(q[3:7])).as_rotvec()
                    diff[6:] = q[7:] - fb_q[7:]
                    diff[0:2] = 0.0                          # root XY: velocities blend, the distance is not chased
                    dq_out = (1.0 - r) * fb_dq + r * dq + (dr / T_rec) * diff
                    status = "recovering"
                else:
                    self._nat, self._nat_recover_t = None, None
            self.last_valid = (float(t_s), q.copy())
            self.last_out, self.last_dq = out.copy(), dq_out.copy()
            return out, dq_out, status
        if self.last_valid is None:                          # nothing tracked yet: pass the caller's stance through
            self.last_out, self.last_dq = q.copy(), np.zeros_like(dq)
            return q.copy(), np.zeros_like(dq), "no_valid_reference"
        if self._nat is None or self._nat_recover_t is not None:
            self._nat_start()                                # new loss (also when it interrupts a recovery blend)
        out, dq_out, s, at_stance = self._nat_advance(t_s)
        status = "stance" if at_stance else ("hold" if s < 0.02 else "returning_to_stance")
        self.last_out, self.last_dq = out.copy(), dq_out.copy()
        return out, dq_out, status

    def step(self, q: np.ndarray, dq: np.ndarray, t_s: float, valid: bool) -> tuple[np.ndarray, np.ndarray, str]:
        q = np.asarray(q, np.float64)
        dq = np.asarray(dq, np.float64)
        if q.shape != (7 + len(self.default_joints),) or dq.shape != (6 + len(self.default_joints),):
            raise ValueError("q/dq size does not match the default joint vector")
        if not np.isfinite(t_s) or (self.last_time is not None and not t_s > self.last_time):
            raise ValueError("t_s must be finite and strictly increasing")
        self.last_time = float(t_s)
        if self.mode == "natural":
            return self._step_natural(q, dq, float(t_s), bool(valid))

        if valid:
            out, dq_out, status = q.copy(), dq.copy(), "tracking"
            if self.loss_start_q is not None and self.last_out is not None:
                self.recover = (float(t_s), self.last_out.copy())
            self.loss_start_q = None
            if self.recover is not None:
                a = (t_s - self.recover[0]) / max(self.recover_s, 1e-9)
                if a < 1.0:
                    s = cosine_smooth(a)
                    out = blend_q36(self.recover[1], q, s)
                    dq_out = s * dq_out
                    status = "recovering"
                else:
                    self.recover = None
            self.last_valid = (float(t_s), q.copy())
            self.last_out = out.copy()                       # the caller owns `out`: never alias the memory
            return out, dq_out, status

        self.recover = None
        if self.last_valid is None:                          # nothing tracked yet: pass the caller's stance through
            self.last_out = q.copy()
            return q.copy(), np.zeros_like(dq), "no_valid_reference"
        if self.loss_start_q is None:
            self.loss_start_q = self.last_out.copy() if self.last_out is not None else self.last_valid[1].copy()
        held = self.loss_start_q
        lost_for = float(t_s - self.last_valid[0])
        if lost_for <= self.hold_s:
            out, dq_out, status = held.copy(), np.zeros_like(dq), "hold"
        else:
            a = min(1.0, (lost_for - self.hold_s) / self.return_s)
            s = cosine_smooth(a)
            stance = held.copy()
            stance[2] = self.stance_height_m
            stance[3:7] = upright_heading_quat(held[3:7])
            stance[7:] = self.default_joints
            out = blend_q36(held, stance, s)
            dq_out = np.zeros_like(dq)
            if a < 1.0:
                ds_dt = (0.5 * np.pi / self.return_s) * float(np.sin(np.pi * a))
                dq_out[6:] = ds_dt * (self.default_joints - held[7:])
                status = "returning_to_stance"
            else:
                status = "stance"
        self.last_out = out.copy()
        return out, dq_out, status


# ---- target slew-rate limiter ---------------------------------------------------------------------------------------
class TargetSlewLimiter:
    """|q_out - q_prev| <= eff_rate_rad_s * clip(dt_s, dt_min_s, dt_max_s) per joint (重构方案 §5.3 slew-rate limiter on
    the joint targets sent to the PD loop; g1_imitation used 12 rad/s). ``max_rate_rad_s = 0`` disables it; optional
    ``per_joint_max_rate_rad_s`` further tightens individual joints via ``min(max_rate_rad_s, per_joint_rate_i)``."""

    def __init__(
        self,
        max_rate_rad_s: float,
        *,
        dt_min_s: float = 0.005,
        dt_max_s: float = 0.10,
        per_joint_max_rate_rad_s: np.ndarray | list[float] | tuple[float, ...] | None = None,
    ) -> None:
        self.max_rate_rad_s = float(max_rate_rad_s)
        self.dt_min_s, self.dt_max_s = float(dt_min_s), float(dt_max_s)
        if not math.isfinite(self.max_rate_rad_s) or self.max_rate_rad_s < 0.0:
            raise ValueError("max_rate_rad_s must be finite and >= 0")
        if not (0.0 < self.dt_min_s <= self.dt_max_s) or not math.isfinite(self.dt_max_s):
            raise ValueError("need 0 < dt_min_s <= dt_max_s < inf")
        if per_joint_max_rate_rad_s is None:
            self.per_joint_max_rate_rad_s: np.ndarray | None = None
        else:
            pj = np.asarray(per_joint_max_rate_rad_s, dtype=np.float64)
            if pj.ndim != 1 or pj.size == 0 or not np.all(np.isfinite(pj)) or np.any(pj <= 0.0):
                raise ValueError("per_joint_max_rate_rad_s must be a positive finite 1-D vector")
            self.per_joint_max_rate_rad_s = pj.copy()

    @property
    def enabled(self) -> bool:
        return self.max_rate_rad_s > 0.0

    def effective_rates(self, n_joints: int | None = None) -> np.ndarray | float:
        """Return scalar ``max_rate_rad_s`` or per-joint vector ``min(max_rate_rad_s, per_joint_max_rate_rad_s)``."""
        if not self.enabled or self.per_joint_max_rate_rad_s is None:
            return self.max_rate_rad_s if n_joints is None else np.full(int(n_joints), self.max_rate_rad_s, dtype=np.float64)
        if n_joints is not None and self.per_joint_max_rate_rad_s.shape != (int(n_joints),):
            raise ValueError(
                f"per_joint_max_rate_rad_s shape {self.per_joint_max_rate_rad_s.shape} != ({int(n_joints)},)"
            )
        return np.minimum(self.max_rate_rad_s, self.per_joint_max_rate_rad_s)

    def limit(self, q_des: np.ndarray, q_prev: np.ndarray | None, dt_s: float | None) -> tuple[np.ndarray, bool]:
        """(limited copy of q_des, True if any joint was clipped). No previous target: q_des passes unchanged."""
        q = np.asarray(q_des, dtype=np.float64)
        if not self.enabled or q_prev is None or dt_s is None:
            return q.copy(), False
        prev = np.asarray(q_prev, dtype=np.float64)
        if prev.shape != q.shape:
            raise ValueError("q_prev and q_des shapes differ")
        dt_eff = float(np.clip(float(dt_s), self.dt_min_s, self.dt_max_s))
        if self.per_joint_max_rate_rad_s is not None:
            if self.per_joint_max_rate_rad_s.shape != q.shape:
                raise ValueError(f"per_joint_max_rate_rad_s shape {self.per_joint_max_rate_rad_s.shape} != {q.shape}")
            max_step = np.minimum(self.max_rate_rad_s, self.per_joint_max_rate_rad_s) * dt_eff
        else:
            max_step = self.max_rate_rad_s * dt_eff
        out = np.clip(q, prev - max_step, prev + max_step)
        return out, bool(not np.array_equal(out, q))
