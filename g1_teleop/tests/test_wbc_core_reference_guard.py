"""Ported from tests/test_reference_pose_filter.py (git 97c45ce + working tree 2026-11-11). Changes: imports from
g1_teleop.wbc_deploy.reference_guard (EMA and fixed-lag assertions unchanged); NEW: loss fallback (hold / return to
stance / recovery / invalid contents never used / no aliasing), fixed-lag window causality (paired: a frame stamped
after the window never changes the output), conditioner mode selection per control, exact target slew-rate limit,
cosine helpers. The ported prefix-invariance tests only show determinism of the step API (they cannot fail for an
online filter); the paired tests check what can actually break (review 2026-11-12).

wbc_core: reference guard between the bus and the policy."""
from __future__ import annotations

import copy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.config import load_config
from g1_teleop.wbc_deploy.reference_guard import (
    CausalReferencePoseFilter, FixedLagReferenceSmoother, LossFallback, RateMatchedReferenceConditioner,
    ReferenceConditioner, TargetSlewLimiter, blend_q36, cosine_smooth, upright_heading_quat)

CFG = load_config("wbc_controller")


def _q(joints, yaw=0.0, xyz=(0.0, 0.0, 0.79)):
    x, y, z, w = Rotation.from_euler("z", yaw).as_quat()
    return np.r_[xyz, [w, x, y, z], joints]


# ---- CausalReferencePoseFilter (ported) ----
def test_tau_zero_is_identity_and_input_is_not_modified():
    f = CausalReferencePoseFilter(0.0)
    q = _q(np.linspace(-1, 1, 29), 0.3)
    keep = q.copy()
    out = f.step(q, 0.02)
    assert np.array_equal(out, keep) and np.array_equal(q, keep) and out is not q


def test_first_sample_passes_then_first_order_step_response():
    f = CausalReferencePoseFilter(0.2)
    assert np.allclose(f.step(_q(np.zeros(29)), 0.0), _q(np.zeros(29)))
    out, t = None, 0.0
    for _ in range(10):                                   # 0.2 s = one time constant after the step
        t += 0.02
        out = f.step(_q(np.ones(29)), t)
    expected = 1.0 - (0.2 / 0.22) ** 10                    # alpha = dt / (tau + dt), discrete first order
    assert np.allclose(out[7:], expected, atol=1e-12)
    assert 0.55 < expected < 0.67                          # close to 1 - 1/e
    assert np.isclose(np.linalg.norm(out[3:7]), 1.0)


def test_causal_prefix_invariance():
    # ported: determinism / instance independence of the step API (window causality: the paired fixed-lag test)
    rng = np.random.default_rng(0)
    seq = [_q(rng.normal(0, 0.3, 29), rng.normal(0, 0.2)) for _ in range(40)]
    a, b = CausalReferencePoseFilter(0.1), CausalReferencePoseFilter(0.1)
    out_a = [a.step(q, 0.02 * (k + 1)) for k, q in enumerate(seq)]
    out_b = [b.step(q, 0.02 * (k + 1)) for k, q in enumerate(seq[:25])]
    assert all(np.array_equal(x, y) for x, y in zip(out_a[:25], out_b))


def test_invalid_sample_clears_memory_and_returns_none():
    f = CausalReferencePoseFilter(0.2)
    f.step(_q(np.zeros(29)), 0.02)
    f.step(_q(np.ones(29)), 0.04)
    assert f.step(None, 0.06, valid=False) is None
    fresh = _q(np.full(29, -0.5))
    assert np.allclose(f.step(fresh, 0.08), fresh)          # no leak of the pre-gap state


def test_gap_longer_than_reset_gap_restarts():
    f = CausalReferencePoseFilter(0.2, reset_gap_s=0.15)
    f.step(_q(np.zeros(29)), 0.02)
    late = _q(np.ones(29))
    assert np.allclose(f.step(late, 0.30), late)


def test_quaternion_sign_flip_is_the_same_rotation_and_stays_unit():
    f = CausalReferencePoseFilter(0.1)
    q = _q(np.zeros(29), 0.4)
    f.step(q, 0.02)
    flipped = q.copy()
    flipped[3:7] *= -1.0
    out = f.step(flipped, 0.04)
    assert np.isclose(np.linalg.norm(out[3:7]), 1.0)
    r_out = Rotation.from_quat(out[[4, 5, 6, 3]])
    r_in = Rotation.from_quat(q[[4, 5, 6, 3]])
    assert (r_out * r_in.inv()).magnitude() < 1e-9


def test_attenuates_frame_alternating_jitter_but_follows_slow_motion():
    f = CausalReferencePoseFilter(0.2)
    t, outs, slow = 0.0, [], []
    for k in range(400):
        t += 0.02
        s = 0.5 * np.sin(2 * np.pi * 0.25 * t)             # 0.25 Hz motion
        slow.append(s)
        outs.append(f.step(_q(np.full(29, s + (0.2 if k % 2 else -0.2))), t)[7])
    outs, slow = np.array(outs[100:]), np.array(slow[100:])
    jitter_out = np.abs(np.diff(outs, 2)).max()
    assert jitter_out < 0.2 * 0.8                           # +-0.2 rad alternating input -> second difference 0.8
    assert np.ptp(outs) > 0.85 * np.ptp(slow)               # slow motion amplitude largely kept


def test_variable_dt_matches_time_constant():
    a, b = CausalReferencePoseFilter(0.2), CausalReferencePoseFilter(0.2)
    a.step(_q(np.zeros(29)), 0.0)
    b.step(_q(np.zeros(29)), 0.0)
    for k in range(1, 21):
        ya = a.step(_q(np.ones(29)), 0.02 * k)
    for k in range(1, 11):
        yb = b.step(_q(np.ones(29)), 0.04 * k)
    assert abs(ya[7] - yb[7]) < 0.03                        # same elapsed time, similar response


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        CausalReferencePoseFilter(-0.1)
    with pytest.raises(ValueError):
        CausalReferencePoseFilter(0.1, reset_gap_s=0.0)
    f = CausalReferencePoseFilter(0.1)
    f.step(_q(np.zeros(29)), 1.0)
    with pytest.raises(ValueError):
        f.step(_q(np.zeros(29)), 1.0)                       # time must increase
    bad = _q(np.zeros(29))
    bad[10] = np.nan
    with pytest.raises(ValueError):
        f.step(bad, 2.0)
    with pytest.raises(ValueError):
        f.step(np.zeros(5), 3.0)


# ---- FixedLagReferenceSmoother (ported) ----
def _feed(sm, frames, t_frames, ticks):
    """Zero-order-held frames sampled on a 50 Hz tick grid, as the controller sees them."""
    out = []
    for now in ticks:
        i = int(np.searchsorted(t_frames, now, side="right") - 1)
        out.append(sm.step(frames[i], t_frames[i], now))
    return np.array(out)


def test_fixed_lag_reproduces_linear_motion_delayed_by_delay():
    sm = FixedLagReferenceSmoother(0.15)
    tf = np.arange(0.0, 3.0, 1 / 30)
    frames = np.array([_q(np.full(29, 0.4 * t)) for t in tf])
    ticks = np.arange(0.02, 2.9, 0.02)
    out = _feed(sm, frames, tf, ticks)
    late = ticks > 0.6
    expected = 0.4 * (ticks[late] - 0.15)
    assert np.allclose(out[late, 7], expected, atol=2e-3)       # zero-phase: pure delay, no shape change


def test_fixed_lag_never_leaves_observed_range_and_attenuates_alternating_jitter():
    sm = FixedLagReferenceSmoother(0.15)
    tf = np.arange(0.0, 6.0, 1 / 30)
    base = 0.5 * np.sin(2 * np.pi * 0.3 * tf)
    noisy = base + np.where(np.arange(len(tf)) % 2 == 0, 0.15, -0.15)
    frames = np.array([_q(np.full(29, v)) for v in noisy])
    ticks = np.arange(0.02, 5.9, 0.02)
    out = _feed(sm, frames, tf, ticks)[50:, 7]
    assert out.max() <= noisy.max() + 1e-12 and out.min() >= noisy.min() - 1e-12
    clean = np.interp(ticks[50:] - 0.15, tf, base)
    assert np.sqrt(np.mean((out - clean) ** 2)) < 0.05          # 0.15 rad alternating jitter mostly removed


def test_fixed_lag_is_causal():
    # ported: prefix invariance (determinism); what can break is checked by the paired window test below
    rng = np.random.default_rng(1)
    tf = np.arange(0.0, 2.0, 1 / 30)
    frames = np.array([_q(rng.normal(0, 0.3, 29), rng.normal(0, 0.2)) for _ in tf])
    ticks = np.arange(0.02, 1.9, 0.02)
    a = _feed(FixedLagReferenceSmoother(0.12), frames, tf, ticks)
    b = _feed(FixedLagReferenceSmoother(0.12), frames, tf, ticks[:40])
    assert np.array_equal(a[:40], b)


def test_fixed_lag_frames_after_the_window_never_change_the_output():
    """What can break (review 2026-11-12): at ticks where the stream repeats its newest frame, copy A of the smoother
    gets that frame and copy B a wild frame stamped after the fit window (t_eval + half_window_s; also now + 4 ms, a
    publish stamp the controller still accepts): identical outputs. Control: the same wild frame stamped inside the
    window changes the output, so the comparison is sensitive. Not covered on purpose: a frame more than reset_gap_s
    after the previous one restarts the buffer and passes through (measured 2026-11-12); G1Controller rejects such
    references (published_in_future) before the conditioner."""
    tf = np.arange(0.0, 3.0, 1 / 30)
    frames = [_q(np.full(29, 0.4 * np.sin(np.pi * t)), 0.3 * t) for t in tf]
    wild = _q(np.full(29, 3.0), 2.0)
    for delay, half in ((0.15, None), (0.12, 0.06)):
        sm = FixedLagReferenceSmoother(delay, half_window_s=half)
        h = sm.half_window_s
        prev_i, n_late, inside = None, 0, []
        for now in np.arange(1, 140) * 0.02:
            i = int(np.searchsorted(tf, now, side="right") - 1)
            if now > 1.0 and i == prev_i:
                y = copy.deepcopy(sm).step(frames[i], tf[i], now)
                for t_late in (max(tf[i], now - delay + h) + 1e-3, now + 0.004):    # after the window / future
                    assert np.array_equal(copy.deepcopy(sm).step(wild, t_late, now), y)
                    n_late += 1
                if tf[i] + 1e-3 <= now - delay + h:
                    inside.append(float(np.max(np.abs(copy.deepcopy(sm).step(wild, tf[i] + 1e-3, now) - y))))
            sm.step(frames[i], tf[i], now)
            prev_i = i
        assert n_late >= 40
        if half is None:                                  # window = [now - 2 delay, now]: the newest frames are inside
            assert len(inside) >= 20 and min(inside) > 0.01


def test_fixed_lag_holds_then_resets_on_invalid_and_on_gap():
    sm = FixedLagReferenceSmoother(0.15, reset_gap_s=0.25)
    first = _q(np.full(29, 0.3))
    assert np.allclose(sm.step(first, 0.0, 0.02), first)        # start-up: hold the only frame
    sm.step(_q(np.full(29, 0.31)), 0.033, 0.04)
    assert sm.step(None, 0.0, 0.06, valid=False) is None
    fresh = _q(np.full(29, -0.4))
    assert np.allclose(sm.step(fresh, 0.07, 0.08), fresh)        # nothing from before the invalid frame
    sm2 = FixedLagReferenceSmoother(0.15, reset_gap_s=0.25)
    sm2.step(_q(np.zeros(29)), 0.0, 0.02)
    late = _q(np.ones(29))
    assert np.allclose(sm2.step(late, 1.0, 1.02), late)          # gap > reset_gap_s restarts


def test_fixed_lag_quaternion_unit_and_sign_invariant():
    sm = FixedLagReferenceSmoother(0.1)
    tf = np.arange(0.0, 1.0, 1 / 30)
    frames = []
    for k, t in enumerate(tf):
        q = _q(np.zeros(29), 0.5 * t)
        if k % 2:
            q[3:7] *= -1.0
        frames.append(q)
    out = _feed(sm, np.array(frames), tf, np.arange(0.02, 0.95, 0.02))
    assert np.allclose(np.linalg.norm(out[:, 3:7], axis=1), 1.0)
    yaw = Rotation.from_quat(out[-1][[4, 5, 6, 3]]).as_euler("ZYX")[0]
    assert abs(yaw - 0.5 * (0.94 - 0.1)) < 0.03


def test_fixed_lag_rejects_bad_input():
    with pytest.raises(ValueError):
        FixedLagReferenceSmoother(0.0)
    with pytest.raises(ValueError):
        FixedLagReferenceSmoother(0.1, half_window_s=0.2)
    sm = FixedLagReferenceSmoother(0.1)
    sm.step(_q(np.zeros(29)), 0.0, 1.0)
    with pytest.raises(ValueError):
        sm.step(_q(np.zeros(29)), 0.0, 1.0)                      # now must increase
    bad = _q(np.zeros(29))
    bad[9] = np.inf
    with pytest.raises(ValueError):
        sm.step(bad, 1.0, 2.0)


# ---- cosine helpers ----
def test_cosine_smooth_and_blend():
    assert cosine_smooth(-1.0) == 0.0 and cosine_smooth(2.0) == 1.0 and np.isclose(cosine_smooth(0.5), 0.5)
    a, b = _q(np.zeros(29), 0.0, (0.0, 0.0, 0.7)), _q(np.ones(29), 1.0, (1.0, 0.0, 0.9))
    m = blend_q36(a, b, 0.5)
    assert np.allclose(m[7:], 0.5) and np.allclose(m[:3], [0.5, 0.0, 0.8])
    assert np.isclose(Rotation.from_quat(m[[4, 5, 6, 3]]).as_euler("ZYX")[0], 0.5)
    assert np.allclose(blend_q36(a, b, 0.0), a) and np.allclose(blend_q36(a, b, 1.0)[7:], b[7:])
    tilted = np.r_[Rotation.from_euler("ZYX", [0.7, 0.3, -0.2]).as_quat()[[3, 0, 1, 2]]]
    up = upright_heading_quat(tilted)
    assert np.isclose(Rotation.from_quat(up[[1, 2, 3, 0]]).as_euler("ZYX")[0], 0.7)
    assert np.allclose(Rotation.from_quat(up[[1, 2, 3, 0]]).apply([0, 0, 1]), [0, 0, 1])


# ---- LossFallback ----
def _fb():
    stance = np.full(29, 0.1)
    # the ported behaviour ("hold_cosine"); the default of wbc_controller.json is "natural" since 2026-11-12
    return LossFallback({**CFG["loss_fallback"], "mode": "hold_cosine"}, stance, 0.757), stance


def test_fallback_passes_valid_and_holds_then_returns_to_stance_with_zero_dq():
    fb, stance = _fb()
    hold, ret = CFG["loss_fallback"]["hold_s"], CFG["loss_fallback"]["return_to_stance_s"]
    q_track = _q(np.full(29, 0.8), 0.6, (3.9, 0.4, 0.70))
    dq = np.r_[np.full(6, 0.3), np.full(29, 0.5)]
    out, dq_out, st = fb.step(q_track, dq, 1.0, True)
    assert st == "tracking" and np.array_equal(out, q_track) and np.array_equal(dq_out, dq)
    out, dq_out, st = fb.step(q_track * 0, dq, 1.0 + 0.5 * hold, False)        # invalid input never used
    assert st == "hold" and np.array_equal(out, q_track) and np.all(dq_out == 0.0)
    out, dq_out, st = fb.step(q_track * 0, dq, 1.0 + hold + 0.5 * ret, False)
    assert st == "returning_to_stance"
    assert np.allclose(out[7:], 0.5 * (0.8 + 0.1))                             # cosine at half time = 0.5
    assert np.allclose(out[:2], [3.9, 0.4]) and np.all(dq_out[:6] == 0.0) and np.all(dq_out[6:] < 0.0)
    out, dq_out, st = fb.step(q_track * 0, dq, 1.0 + hold + ret + 0.01, False)
    assert st == "stance" and np.allclose(out[7:], stance) and np.isclose(out[2], 0.757)
    assert np.allclose(Rotation.from_quat(out[[4, 5, 6, 3]]).apply([0, 0, 1]), [0, 0, 1])
    assert np.isclose(Rotation.from_quat(out[[4, 5, 6, 3]]).as_euler("ZYX")[0], 0.6) and np.all(dq_out == 0.0)


def test_fallback_recovery_blend_then_tracking_and_no_reference_before_first_valid():
    fb, stance = _fb()
    st36 = _q(stance)
    out, dq_out, st = fb.step(st36, np.zeros(35), 0.5, False)
    assert st == "no_valid_reference" and np.array_equal(out, st36) and np.all(dq_out == 0.0)
    a = _q(np.full(29, 0.5))
    fb.step(a, np.zeros(35), 1.0, True)
    fb.step(a, np.zeros(35), 1.1, False)                                       # loss: hold a
    b = _q(np.full(29, -0.5))
    rec = CFG["loss_fallback"]["recover_blend_s"]
    out, dq_out, st = fb.step(b, np.ones(35), 1.2, True)
    assert st == "recovering" and np.allclose(out[7:], 0.5) and np.all(dq_out == 0.0)   # blend starts at a
    out, _, st = fb.step(b, np.ones(35), 1.2 + 0.5 * rec, True)
    assert st == "recovering" and np.allclose(out[7:], 0.0)
    out, dq_out, st = fb.step(b, np.ones(35), 1.2 + rec + 1e-6, True)
    assert st == "tracking" and np.allclose(out, b) and np.all(dq_out == 1.0)


def test_fallback_never_uses_invalid_content_or_aliases_its_memory():
    """What can break (review 2026-11-12; the former prefix comparison could not fail): (1) after the first valid
    sample the contents of invalid samples never reach the output (missing data never becomes motion; before it the
    caller's q, i.e. the stance, passes by design): two runs whose invalid samples carry different garbage give
    identical outputs; (2) writing into a returned array does not change the held reference (the ported step
    returned its own memory array)."""
    rng = np.random.default_rng(3)
    seq = [(_q(rng.normal(0, 0.3, 29)), k == 0 or rng.random() > 0.3) for k in range(120)]

    def run(garbage):
        fb, _ = _fb()
        return [fb.step(q if v else garbage, np.zeros(35), 0.02 * (k + 1), v)[0] for k, (q, v) in enumerate(seq)]
    a = run(_q(np.full(29, 50.0), 2.0, (9.0, -9.0, 5.0)))
    b = run(_q(np.full(29, -50.0), -1.0))
    assert sum(not v for _, v in seq) > 20 and all(np.array_equal(x, y) for x, y in zip(a, b))
    fb, _ = _fb()
    out, dq_out, _ = fb.step(_q(np.full(29, 0.5)), np.ones(35), 1.0, True)
    out[:] = 99.0
    dq_out[:] = 99.0
    held, _, st = fb.step(_q(np.zeros(29)), np.zeros(35), 1.02, False)
    assert st == "hold" and np.allclose(held[7:], 0.5) and np.allclose(held[:3], [0.0, 0.0, 0.79])
    held[:] = -99.0
    later, _, st = fb.step(_q(np.zeros(29)), np.zeros(35), 1.04, False)
    assert st == "hold" and np.allclose(later[7:], 0.5)


def test_fallback_rejects_bad_time_and_shapes():
    fb, _ = _fb()
    fb.step(_q(np.zeros(29)), np.zeros(35), 1.0, True)
    with pytest.raises(ValueError):
        fb.step(_q(np.zeros(29)), np.zeros(35), 1.0, True)
    with pytest.raises(ValueError):
        fb.step(np.zeros(30), np.zeros(35), 2.0, True)
    with pytest.raises(ValueError):
        LossFallback({"hold_s": 0.5, "return_to_stance_s": 0.0, "recover_blend_s": 0.3}, np.zeros(29), 0.7)


# ---- ReferenceConditioner ----
def test_conditioner_mode_per_control_from_config():
    rc = CFG["reference_conditioning"]
    pol = ReferenceConditioner.from_config(rc, "policy")
    assert pol.mode == "rate_match" and pol.delay_s == 0.04 and pol.q_ema_tau_s == 0.045 and pol.reset_gap_s == 0.25
    assert isinstance(pol.rate_matcher, RateMatchedReferenceConditioner)
    assert ReferenceConditioner.from_config(rc, "pd_reference").mode == "off"
    assert ReferenceConditioner.from_config({**rc, "apply_to_controls": []}, "policy").mode == "off"
    fl = ReferenceConditioner.from_config({**rc, "per_control": {"policy": {"mode": "fixed_lag"}}}, "policy")
    assert fl.mode == "fixed_lag" and fl.delay_s == 0.15
    assert ReferenceConditioner.from_config({**rc, "per_control": {"policy": {"mode": "ema", "q_ema_tau_s": 0.0}}},
                                            "policy").mode == "off"
    with pytest.raises(ValueError):
        ReferenceConditioner.from_config({**rc, "per_control": {"policy": {"mode": "kalman"}}}, "policy")


def test_conditioner_off_passes_and_ema_resets_on_invalid():
    off = ReferenceConditioner("off")
    q = _q(np.full(29, 0.3))
    assert np.array_equal(off.apply(q, 0.0, 0.02, True), q)
    ema = ReferenceConditioner("ema", q_ema_tau_s=0.2)
    ema.apply(_q(np.zeros(29)), 0.0, 0.02, True)
    y = ema.apply(_q(np.ones(29)), 0.0, 0.04, True)
    assert np.allclose(y[7:], 0.02 / 0.22)
    stance = _q(np.full(29, 0.1))
    assert np.array_equal(ema.apply(stance, 0.0, 0.06, False), stance)    # invalid: caller's q, memory cleared
    fresh = _q(np.full(29, -0.7))
    assert np.allclose(ema.apply(fresh, 0.0, 0.08, True), fresh)          # first valid after a gap passes through


# ---- TargetSlewLimiter ----
def test_slew_limit_is_exact_and_dt_is_clipped():
    lim = TargetSlewLimiter(12.0, dt_min_s=0.005, dt_max_s=0.10)
    prev = np.linspace(-0.5, 0.5, 29)
    want = prev + np.r_[1.5, -1.5, 0.1, np.zeros(26)]
    out, clipped = lim.limit(want, prev, 0.02)
    assert clipped
    assert out[0] - prev[0] == pytest.approx(12.0 * 0.02, abs=1e-12)
    assert prev[1] - out[1] == pytest.approx(12.0 * 0.02, abs=1e-12)
    assert out[2] == want[2] and np.array_equal(out[3:], want[3:])           # within the limit: untouched
    out, _ = lim.limit(want, prev, 0.001)                                     # dt below the floor -> 0.005 s
    assert out[0] - prev[0] == pytest.approx(12.0 * 0.005, abs=1e-12)
    out, _ = lim.limit(want, prev, 5.0)                                       # dt above the ceiling -> 0.10 s
    assert out[0] - prev[0] == pytest.approx(12.0 * 0.10, abs=1e-12)
    small, clipped = lim.limit(prev + 0.01, prev, 0.02)
    assert not clipped and np.array_equal(small, prev + 0.01)
    first, clipped = lim.limit(want, None, None)
    assert not clipped and np.array_equal(first, want)
    off, clipped = TargetSlewLimiter(0.0).limit(want, prev, 0.02)
    assert not clipped and np.array_equal(off, want)
    with pytest.raises(ValueError):
        TargetSlewLimiter(-1.0)
    with pytest.raises(ValueError):
        TargetSlewLimiter(12.0, dt_min_s=0.2, dt_max_s=0.1)


# ---- ema2: critically damped 2nd-order conditioner (added 2026-11-12) ---------------------------------------------------
def _q36(j):
    q = np.zeros(36)
    q[3] = 1.0
    q[7:] = j
    return q


def test_ema2_equals_two_cascaded_ema_stages_and_resets_on_invalid():
    from g1_teleop.wbc_deploy.reference_guard import CascadedReferencePoseFilter, CausalReferencePoseFilter
    rng = np.random.default_rng(3)
    f2 = CascadedReferencePoseFilter(0.07)
    a, b = CausalReferencePoseFilter(0.07), CausalReferencePoseFilter(0.07)
    for k in range(200):
        q = _q36(rng.normal(size=29) * 0.1)
        t = 0.02 * (k + 1)
        y = f2.step(q, t, True)
        z = b.step(a.step(q, t, True), t, True)
        assert np.allclose(y, z)
    assert f2.step(None, 0.02 * 201, False) is None
    q = _q36(np.full(29, 0.3))
    assert np.allclose(f2.step(q, 0.02 * 202, True), q)          # first valid sample after a loss passes through


def test_ema2_keeps_more_motion_and_removes_more_jitter_than_ema():
    """tau_ema2 = 0.07 s vs tau_ema = 0.2 s at the 50 Hz policy tick. Analytic responses (2026-11-12): 1 Hz gain 0.80 vs
    0.61 at 128 vs 137 ms lag; 8 Hz gain 0.064 vs 0.098. Measured here on sine inputs through the filters themselves."""
    from g1_teleop.wbc_deploy.reference_guard import CascadedReferencePoseFilter, CausalReferencePoseFilter
    fs = 50.0
    t = np.arange(1, 1001) / fs

    def gain(filt, f_hz):
        out = [filt.step(_q36(np.full(29, np.sin(2 * np.pi * f_hz * tk))), tk, True)[7] for tk in t]
        return float(np.std(out[500:]) / np.std(np.sin(2 * np.pi * f_hz * t[500:])))
    g1_8, g2_8 = gain(CausalReferencePoseFilter(0.2), 8.0), gain(CascadedReferencePoseFilter(0.07), 8.0)
    g1_1, g2_1 = gain(CausalReferencePoseFilter(0.2), 1.0), gain(CascadedReferencePoseFilter(0.07), 1.0)
    assert g2_8 < 0.75 * g1_8                                    # more of the 8 Hz jitter removed
    assert g2_1 > 1.2 * g1_1                                     # more of the 1 Hz motion kept


def test_conditioner_accepts_ema2_mode():
    from g1_teleop.wbc_deploy.reference_guard import CascadedReferencePoseFilter, ReferenceConditioner
    c = ReferenceConditioner.from_config({"mode": "ema2", "q_ema_tau_s": 0.07, "apply_to_controls": ["policy"]}, "policy")
    assert c.mode == "ema2" and isinstance(c.filter, CascadedReferencePoseFilter)
    assert c.describe()["q_ema_tau_s"] == 0.07


def _replay_box5(t, q36):
    """tools/twist_sim_check.causal_velocities(t, q36, "box5") restated (the robot runtime has no tools import path
    guarantee): backward differences, causal mean over the last 5 differences; root rotation in the body frame."""
    n = t.size
    v = np.zeros((n, 3)); w = np.zeros((n, 3)); dq = np.zeros((n, q36.shape[1] - 7))
    dt = np.diff(t)
    v[1:] = np.diff(q36[:, 0:3], axis=0) / dt[:, None]
    r = Rotation.from_quat(q36[:, [4, 5, 6, 3]])
    w[1:] = (r[:-1].inv() * r[1:]).as_rotvec() / dt[:, None]
    dq[1:] = np.diff(q36[:, 7:], axis=0) / dt[:, None]

    def mean5(x):
        out = np.zeros_like(x)
        for k in range(1, n):
            lo = max(1, k - 4)
            out[k] = x[lo:k + 1].mean(axis=0)
        return out
    return np.hstack([mean5(v), mean5(w), mean5(dq)])


def test_velocity_estimator_equals_the_replay_box5_estimate_at_30_hz():
    """ReferenceVelocityEstimator(window 5/30 s) on 30 Hz frames = the closed-loop replays' box5 velocities: exact for
    root position and joints, and for the root rotation about a fixed axis (yaw). For a general rotation the secant
    and the mean of body-frame increments differ (they do not commute): measured 0.0062 rad/s max at ~0.5 rad/s."""
    from g1_teleop.wbc_deploy.reference_guard import ReferenceVelocityEstimator
    rng = np.random.default_rng(3)
    t = 1.0 + np.arange(60) / 30.0
    yaw = 0.4 * np.sin(1.3 * t) + 0.01 * rng.standard_normal(t.size)
    q = np.zeros((t.size, 36))
    q[:, 0:3] = np.c_[0.3 * t, 0.05 * np.sin(2 * t), 0.75 + 0.01 * rng.standard_normal(t.size)]
    q[:, 3:7] = Rotation.from_euler("z", yaw).as_quat()[:, [3, 0, 1, 2]]
    q[:, 7:] = 0.5 * np.sin(np.outer(t, np.linspace(0.5, 3.0, 29))) + 0.01 * rng.standard_normal((t.size, 29))
    est = ReferenceVelocityEstimator(5.0 / 30.0)
    got = np.array([est.step(q[k], t[k], True) for k in range(t.size)])
    assert np.allclose(got, _replay_box5(t, q), atol=1e-9)
    q[:, 3:7] = Rotation.from_euler("zyx", np.c_[yaw, 0.2 * np.sin(2 * t), 0.1 * np.cos(3 * t)]).as_quat()[:, [3, 0, 1, 2]]
    est.reset()
    got = np.array([est.step(q[k], t[k], True) for k in range(t.size)])
    ref = _replay_box5(t, q)
    assert np.allclose(got[:, 6:], ref[:, 6:], atol=1e-9) and np.allclose(got[:, :3], ref[:, :3], atol=1e-9)
    assert np.max(np.abs(got[:, 3:6] - ref[:, 3:6])) < 0.01       # secant vs mean of non-commuting increments: 0.0062


def test_velocity_estimator_holds_repeated_times_and_resets_on_invalid_or_gaps():
    from g1_teleop.wbc_deploy.reference_guard import ReferenceVelocityEstimator
    est = ReferenceVelocityEstimator(0.1, reset_gap_s=0.15)
    q = lambda x: np.r_[x, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0, np.full(29, x)]                 # noqa: E731
    assert np.all(est.step(q(0.0), 0.00) == 0.0)                  # first sample: zero velocity
    a = est.step(q(0.02), 0.02)
    assert a[0] == pytest.approx(1.0) and a[6] == pytest.approx(1.0)
    assert np.array_equal(est.step(q(0.5), 0.02), a)              # same tick time: last estimate, sample ignored
    assert np.all(est.step(q(0.04), 0.04, valid=False) == 0.0)     # invalid: reset
    assert np.all(est.step(q(0.06), 0.06) == 0.0)                  # first sample after the reset
    assert est.step(q(0.08), 0.08)[0] == pytest.approx(1.0)
    assert np.all(est.step(q(1.0), 0.30) == 0.0)                   # gap 0.22 s > reset_gap_s: restart, no jump
    with pytest.raises(ValueError):
        est.step(q(1.0), 0.20)                                     # time went backwards
    with pytest.raises(ValueError):
        ReferenceVelocityEstimator(0.0)


# ---- natural loss fallback (2026-11-12) -------------------------------------------------------------------------------
def _fb_nat(**over):
    cfg = copy.deepcopy(CFG["loss_fallback"])
    cfg["mode"] = "natural"
    cfg["natural"].update({"coast_s": 0.0, "recover_min_s": 0.5, "recover_blend_s": 0.5})   # no coast, fixed blend
    cfg["natural"].update(over)
    stance = np.linspace(-0.3, 0.3, 29)
    return LossFallback(cfg, stance, 0.757), stance


def _walk(t):
    """Reference walking at 0.3 m/s along +X, yawing at 0.5 rad/s, pitched 0.3 rad, joints swinging: (q36, dq35)."""
    w = np.linspace(0.5, 3.0, 29)
    q = np.zeros(36)
    q[0:3] = [0.3 * t, 0.0, 0.80]
    rot = Rotation.from_euler("z", 0.5 * t) * Rotation.from_euler("y", 0.3)
    q[3:7] = rot.as_quat()[[3, 0, 1, 2]]
    q[7:] = 0.5 * np.sin(w * t)
    dq = np.zeros(35)
    dq[0:3] = [0.3, 0.0, 0.0]
    dq[3:6] = Rotation.from_euler("y", 0.3).inv().apply([0.0, 0.0, 0.5])     # yaw rate in the body frame
    dq[6:] = 0.5 * w * np.cos(w * t)
    return q, dq


def _run(fb, plan, dt=0.02):
    """plan: list of (duration_s, fn(t) -> (q, dq) or None for invalid). Returns t, q (T, 36), dq (T, 35), status."""
    t, T, Q, D, S = 0.0, [], [], [], []
    for dur, fn in plan:
        for _ in range(int(round(dur / dt))):
            t += dt
            if fn is None:
                q, dq, st = fb.step(np.full(36, 9.0), np.full(35, 9.0), t, False)    # garbage must never get out
            else:
                q, dq, st = fb.step(*fn(t), t, True)
            T.append(t)
            Q.append(q)
            D.append(dq)
            S.append(st)
    return np.array(T), np.array(Q), np.array(D), S


def test_natural_fallback_decelerates_from_the_last_velocity_and_ends_exactly_in_the_stance():
    """No freeze at the loss: the first lost step continues with ~85 % of the last velocity (legacy: 0), the velocity
    output is the derivative of the pose output, the deceleration is bounded by 2 x rate x v0, and the trajectory ends
    in the exact stance (loss XY, stance height, upright at the loss heading, default joints) at rest."""
    fb, stance = _fb_nat()
    t, Q, D, S = _run(fb, [(1.0, _walk), (3.2, None)])
    k = 50                                                             # first lost tick
    assert S[k - 1] == "tracking" and S[k] == "hold"
    v0 = D[k - 1]
    step = (Q[k] - Q[k - 1]) / 0.02
    moving = np.abs(v0[6:]) > 0.3
    ratio = step[7:][moving] / v0[6:][moving]
    assert np.all(ratio > 0.7) and np.all(ratio < 1.0), ratio          # exact: exp(-8 * 0.02) = 0.852
    assert 0.7 < step[0] / 0.3 < 1.0                                    # the walk coasts too
    legacy, _ = _fb()
    _, Ql, _, _ = _run(legacy, [(1.0, _walk), (0.1, None)])
    assert np.all(Ql[50] == Ql[49])                                     # the ported mode freezes at once
    # velocity output = derivative of the pose output (joints and root position), central differences
    num = (Q[k + 1:k + 120:1][2:] - Q[k + 1:k + 120][:-2]) / 0.04
    assert np.max(np.abs(num[:, 7:] - D[k + 2:k + 119, 6:])) < 0.05
    assert np.max(np.abs(num[:, 0:3] - D[k + 2:k + 119, 0:3])) < 0.01
    acc = np.abs(np.diff(D[k - 1:k + 150, 6:], axis=0)) / 0.02
    assert np.max(acc) < 2.0 * 8.0 * np.max(np.abs(v0[6:])) * 1.05 + 1.0
    assert "returning_to_stance" in S and S[-1] == "stance"
    i0, i1 = S.index("returning_to_stance"), S.index("stance")
    assert set(S[k:i0]) == {"hold"} and set(S[i0:i1]) == {"returning_to_stance"} and set(S[i1:]) == {"stance"}
    assert t[i1] - t[k - 1] == pytest.approx(2.0 + 6.0 / 8.0, abs=0.021)
    end = Q[-1]
    assert np.array_equal(end[7:], stance) and end[2] == 0.757 and np.all(D[-1] == 0.0)
    assert np.allclose(end[0:2], Q[k - 1][0:2], atol=1e-12)             # XY of the loss pose
    heading = Rotation.from_quat(Q[k - 1][[4, 5, 6, 3]]).apply([1.0, 0.0, 0.0])
    up = Rotation.from_quat(end[[4, 5, 6, 3]])
    assert np.allclose(up.apply([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0], atol=1e-9)
    assert np.allclose(up.apply([1.0, 0.0, 0.0])[:2], heading[:2] / np.linalg.norm(heading[:2]), atol=1e-9)
    assert np.all(np.abs(Q[k:] - 9.0) > 1.0) and np.all(np.abs(D[k:] - 9.0) > 1.0)      # invalid content never used


def test_natural_fallback_short_dropout_barely_moves_and_recovers_without_a_step():
    """A 0.2 s dropout of a static reference far from the stance moves < 1 % of the way (minimum-jerk start); the
    recovery to a reference that jumped meanwhile is a 0.5 s minimum-jerk blend: no step, peak rate 1.875 x distance /
    0.5 s, exact tracking afterwards."""
    fb, stance = _fb_nat()
    a = np.zeros(36)
    a[3] = 1.0
    a[2] = 0.80
    a[7:] = stance + 1.0
    b = a.copy()
    b[7:] = stance + 1.6
    still = lambda q: (lambda t: (q.copy(), np.zeros(35)))                               # noqa: E731
    t, Q, D, S = _run(fb, [(0.5, still(a)), (0.2, None), (1.0, still(b))])
    lost = Q[25:35, 7:]
    assert np.max(np.abs(lost - a[7:])) < 0.01 * 1.0                    # < 1 % of the 1 rad to the stance
    assert set(S[25:35]) == {"hold"}
    rec = [k for k, st in enumerate(S) if st == "recovering"]
    assert rec[0] == 35 and len(rec) == 25 and S[rec[-1] + 1] == "tracking"
    steps = np.abs(np.diff(Q[34:, 7:], axis=0))
    assert np.max(steps) <= 1.875 * 0.61 * 0.02 / 0.5 * 1.02             # no jump: bounded by the blend's peak rate
    assert np.max(np.abs(Q[35, 7:] - Q[34, 7:])) < 1e-3                  # the blend starts on the fallback trajectory
    assert np.array_equal(Q[-1], b) and np.all(D[-1] == 0.0)
    num = (Q[36:59, 7] - Q[34:57, 7]) / 0.04
    assert np.max(np.abs(num - D[35:58, 6])) < 0.05                      # velocity output = derivative of the blend


def test_natural_fallback_loss_during_recovery_and_flicker_stay_continuous():
    fb, _ = _fb_nat()
    plan = [(1.0, _walk), (1.0, None), (0.2, _walk), (0.3, None)] + [(0.04, _walk), (0.06, None)] * 10 + [(1.0, _walk)]
    t, Q, D, S = _run(fb, plan)
    step = np.abs(np.diff(Q[49:, 7:], axis=0))
    vmax = float(np.max(np.abs(_walk(0.0)[1][6:]))) + 0.5 * 3.0 * 1.875 / 0.5        # reference speed + blend rate bound
    assert np.max(step) < vmax * 0.02 * 1.3
    assert S[-1] == "tracking" and np.allclose(Q[-1], _walk(t[-1])[0], atol=1e-12)
    assert np.all(np.abs(np.linalg.norm(Q[:, 3:7], axis=1) - 1.0) < 1e-9)


def test_natural_fallback_returns_arrays_it_does_not_alias_and_checks_its_config():
    fb, _ = _fb_nat()
    q, dq = _walk(0.02)
    out, dout, _ = fb.step(q, dq, 0.02, True)
    out += 5.0
    dout += 5.0
    o2, d2, st = fb.step(np.zeros(36), np.zeros(35), 0.04, False)
    assert st == "hold" and np.max(np.abs(o2[7:] - q[7:])) < 0.1 and np.max(np.abs(d2[6:] - dq[6:])) < 1.0
    o2 += 5.0
    o3, _, _ = fb.step(np.zeros(36), np.zeros(35), 0.06, False)
    assert np.max(np.abs(o3[7:] - q[7:])) < 0.2
    fresh, _ = _fb_nat()
    o, d, st = fresh.step(np.full(36, 0.5), np.ones(35), 0.02, False)   # nothing tracked yet: caller's q, zero dq
    assert st == "no_valid_reference" and np.all(o == 0.5) and np.all(d == 0.0)
    for bad in ({"return_s": 0.0}, {"settle_rate_rad_s": -1.0}, {"recover_blend_s": 0.0}):
        with pytest.raises(ValueError):
            _fb_nat(**bad)
    with pytest.raises(ValueError):
        LossFallback({**CFG["loss_fallback"], "mode": "bogus"}, np.zeros(29), 0.7)
    assert CFG["loss_fallback"]["mode"] == "natural" and fb.describe()["mode"] == "natural"


def test_natural_recovery_blends_root_xy_velocity_without_chasing_the_distance():
    """The operator walks 0.3 m/s; after a 1 s loss the reference is 0.3 m ahead of the fallback pose. The recovery
    blends the root XY velocity from the fallback's (at rest) to the reference's and never exceeds it (a pose-consistent
    blend would command up to 0.3 m x 1.875 / 0.5 s = 1.1 m/s on top); the pose itself still blends continuously."""
    fb, _ = _fb_nat()
    t, Q, D, S = _run(fb, [(1.0, _walk), (1.0, None), (1.0, _walk)])
    rec = [k for k, st in enumerate(S) if st == "recovering"]
    assert len(rec) == 25
    vx = D[rec, 0]
    assert np.all(vx <= 0.3 + 1e-9) and np.all(np.diff(vx) >= -1e-9) and vx[0] < 0.02       # monotone ramp to 0.3 m/s
    assert abs(Q[rec[0], 0] - Q[rec[0] - 1, 0]) < 1e-3                                       # pose: no step ...
    assert Q[rec[-1] + 1, 0] == pytest.approx(0.3 * t[rec[-1] + 1])                          # ... and it rejoins
    j = 7 + 10                                                                                # a joint keeps catching up
    num = (Q[rec[2]:rec[-2], j][2:] - Q[rec[2]:rec[-2], j][:-2]) / 0.04
    assert np.max(np.abs(num - D[rec[3]:rec[-3], j - 1])) < 0.08


def test_natural_recovery_duration_scales_with_the_divergence_and_coast_continues_the_velocity():
    """recover_min_s / recover_rate_rad_s: a 2-tick dropout of a slowly moving reference rejoins in recover_min_s (0.1 s),
    a 1 rad divergence takes the full recover_blend_s. coast_s: the first lost ticks continue at the last velocity."""
    slow = lambda t: (np.r_[0, 0, 0.8, 1, 0, 0, 0, np.full(29, 0.2 * t)], np.r_[np.zeros(6), np.full(29, 0.2)])   # noqa: E731
    fb, _ = _fb_nat(recover_min_s=0.1, recover_rate_rad_s=2.0)
    _, Q, _, S = _run(fb, [(0.5, slow), (0.04, None), (0.5, slow)])
    assert S.count("recovering") == 5 and S[-1] == "tracking"                       # 0.1 s at 50 Hz
    assert np.max(np.abs(np.diff(Q[20:, 7]))) < 0.2 * 0.02 * 2.0                    # no step on rejoining
    far = lambda t: (np.r_[0, 0, 0.8, 1, 0, 0, 0, np.full(29, 1.0)], np.zeros(35))  # noqa: E731
    still = lambda t: (np.r_[0, 0, 0.8, 1, 0, 0, 0, np.zeros(29)], np.zeros(35))    # noqa: E731
    fb, _ = _fb_nat(recover_min_s=0.1, recover_rate_rad_s=2.0)
    fb.default_joints[:] = 0.0
    _, _, _, S = _run(fb, [(0.5, still), (0.1, None), (1.0, far)])
    assert S.count("recovering") == 25                                             # 1 rad / 2 rad/s = 0.5 s (the cap)
    fb, _ = _fb_nat(coast_s=0.1)
    t, Q, D, S = _run(fb, [(0.5, slow), (0.3, None)])
    assert np.allclose(np.diff(Q[24:30, 7]), 0.2 * 0.02, atol=1e-12) and np.allclose(D[25:30, 6], 0.2)   # 5 coast ticks
    assert 0.0 < Q[31, 7] - Q[30, 7] < 0.2 * 0.02                                   # then it decelerates
    with pytest.raises(ValueError):
        _fb_nat(recover_min_s=0.6)


# ---- rate_match: smooth 30 Hz -> 50 Hz rate-matching conditioner --------------------------------------------------------
def test_rate_match_eliminates_zoh_staircase_and_preserves_quaternion():
    """30 Hz ramp + heading rotation sampled at 50 Hz ticks: RateMatchedReferenceConditioner removes the alternating
    hold/jump staircase of Zero-Order Hold + EMA and interpolates quaternions cleanly on the short arc."""
    tf = np.arange(0.0, 2.0, 1.0 / 30.0)
    frames = []
    for k, t in enumerate(tf):
        q = _q(np.full(29, 0.5 * t), yaw=0.4 * t, xyz=(0.3 * t, 0.0, 0.79))
        if k % 2:
            q[3:7] *= -1.0                                      # sign invariance
        frames.append(q)
    frames = np.asarray(frames)
    ticks = np.arange(0.02, 1.90, 0.02)

    rm = RateMatchedReferenceConditioner(delay_s=0.04, q_ema_tau_s=0.045)
    ema = CausalReferencePoseFilter(0.045)
    out_rm, out_ema = [], []
    for now in ticks:
        i = int(np.searchsorted(tf, now, side="right") - 1)
        out_rm.append(rm.step(frames[i], tf[i], now, True))
        out_ema.append(ema.step(frames[i], now, True))
    out_rm = np.asarray(out_rm)
    out_ema = np.asarray(out_ema)

    # Steady state after startup (~0.5 s): 50 Hz step increments are much more uniform than ZOH+EMA
    dq_rm = np.diff(out_rm[25:-5, 7]) / 0.02
    dq_ema = np.diff(out_ema[25:-5, 7]) / 0.02
    assert np.std(dq_rm) < 0.25 * np.std(dq_ema)
    assert np.mean(dq_rm) == pytest.approx(0.5, abs=0.02)
    assert np.allclose(np.linalg.norm(out_rm[:, 3:7], axis=1), 1.0)
    yaw_last = Rotation.from_quat(out_rm[-1, [4, 5, 6, 3]]).as_euler("ZYX")[0]
    assert abs(yaw_last - 0.4 * (ticks[-1] - 0.04 - 0.045)) < 0.03


def test_rate_match_resets_on_invalid_and_gap_and_validates_inputs():
    rm = RateMatchedReferenceConditioner(delay_s=0.04, q_ema_tau_s=0.045, reset_gap_s=0.25)
    first = _q(np.full(29, 0.2))
    assert np.allclose(rm.step(first, 0.0, 0.02, True), first)
    rm.step(_q(np.full(29, 0.25)), 0.033, 0.04, True)
    assert rm.step(None, 0.0, 0.06, False) is None
    fresh = _q(np.full(29, -0.5))
    assert np.allclose(rm.step(fresh, 0.07, 0.08, True), fresh)
    late = _q(np.full(29, 0.8))
    assert np.allclose(rm.step(late, 0.80, 0.82, True), late)   # gap > reset_gap_s restarts cleanly

    cond = ReferenceConditioner("rate_match", delay_s=0.04, q_ema_tau_s=0.045)
    assert cond.describe() == {"mode": "rate_match", "q_ema_tau_s": 0.045, "delay_s": 0.04, "reset_gap_s": 0.25}
    with pytest.raises(ValueError):
        RateMatchedReferenceConditioner(delay_s=-0.01)
    with pytest.raises(ValueError):
        RateMatchedReferenceConditioner(q_ema_tau_s=-0.01)
    with pytest.raises(ValueError):
        RateMatchedReferenceConditioner(reset_gap_s=0.0)
    with pytest.raises(ValueError):
        rm.step(_q(np.zeros(29)), 0.80, 0.82, True)            # now_s must strictly increase


# ---- smooth_lag: delayed zero-phase smoother with gap bridging (NEW 2026-11-20) ---------------------------------------
def _sl_q(t, f=1.0, amp=0.3, yaw_rate=0.4):
    from scipy.spatial.transform import Rotation as _R
    x, y, z, w = _R.from_euler("z", yaw_rate * t).as_quat()
    return np.r_[0.2 * t, 0.0, 0.75, w, x, y, z, amp * np.sin(2 * np.pi * f * t) * np.ones(4)]


def _sl_run(sm, t_end, *, lost=(), dt=0.02, f=1.0, noise=None):
    out = []
    k = 0
    t = 0.0
    while t < t_end - 1e-9:
        t = round((k + 1) * dt, 6)
        valid = not any(a <= t < b for a, b in lost)
        q = _sl_q(t, f)
        if noise is not None:
            q[7:] += noise[k]
        out.append((t,) + sm.step(q if valid else None, t, t, valid))
        k += 1
    return out


def test_smooth_lag_is_delayed_zero_phase_with_matching_velocity():
    from g1_teleop.wbc_deploy.reference_guard import WindowedReferenceSmoother
    d, sig, f = 0.2, 0.05, 1.0
    res = _sl_run(WindowedReferenceSmoother(d, sig), 3.0, f=f)
    assert not res[5][3] and res[5][1] is None                    # t_eval before the first frame: unsupported
    late = [r for r in res if r[0] > 1.0]
    assert all(r[3] for r in late)
    gain = np.exp(-2.0 * (np.pi * sig * f) ** 2)                  # Gaussian response at f
    for t, y, dy, _ in late:
        te = t - d
        assert abs(y[7] - gain * 0.3 * np.sin(2 * np.pi * f * te)) < 4e-3        # no phase shift, known gain
        assert abs(dy[6] - gain * 0.3 * 2 * np.pi * f * np.cos(2 * np.pi * f * te)) < 0.06
        assert abs(y[0] - 0.2 * te) < 1e-6 and abs(dy[0] - 0.2) < 1e-6           # a ramp passes unchanged
        assert abs(dy[5] - 0.4) < 1e-6 and abs(np.linalg.norm(y[3:7]) - 1.0) < 1e-9   # yaw rate, unit quaternion


def test_smooth_lag_attenuates_frame_noise():
    from g1_teleop.wbc_deploy.reference_guard import WindowedReferenceSmoother
    rng = np.random.default_rng(0)
    noise = 0.02 * rng.standard_normal((400, 4))
    res = _sl_run(WindowedReferenceSmoother(0.2, 0.06), 6.0, f=0.5, noise=noise)
    err = np.array([y[7] - np.exp(-2.0 * (np.pi * 0.06 * 0.5) ** 2) * 0.3 * np.sin(2 * np.pi * 0.5 * (t - 0.2))
                    for t, y, _, ok in res if ok and t > 1.0])
    assert err.std() < 0.3 * 0.02                                 # white frame noise cut to < 30 %


def test_smooth_lag_bridges_short_gaps_and_reports_long_ones():
    from g1_teleop.wbc_deploy.reference_guard import WindowedReferenceSmoother
    sm = WindowedReferenceSmoother(0.3, 0.05, bridge_max_gap_s=0.3)
    res = _sl_run(sm, 6.0, lost=((2.0, 2.2), (4.0, 4.6)), f=0.25)
    ok = {round(t, 2): v for t, _, _, v in res}
    assert sm.n_bridged_gaps == 1
    assert all(ok[round(t, 2)] for t in np.arange(1.0, 3.9, 0.02))          # 0.2 s gap: never invalid
    y_mid = next(y for t, y, _, _ in res if abs(t - 2.4) < 1e-6)           # t_eval = 2.1, inside the bridged gap
    chord = 0.5 * (_sl_q(1.98, 0.25)[7] + _sl_q(2.2, 0.25)[7])
    assert abs(y_mid[7] - chord) < 0.02
    # 0.6 s gap: valid until t_eval reaches the last frame before it (3.98 + 0.3), invalid until 0.3 s after return
    assert ok[4.26] and ok[4.28] and not ok[4.32] and not ok[4.88] and ok[4.92]
    y_last = next(y for t, y, _, _ in res if abs(t - 4.28) < 1e-6)
    assert abs(y_last[7] - _sl_q(3.98, 0.25)[7]) < 0.02            # the fallback starts at the last measured pose


def test_smooth_lag_through_policy_reference_path():
    """The path uses the smoother's validity and fitted velocities: a 0.2 s loss never reaches the loss fallback."""
    from g1_teleop.wbc_deploy.reference_guard import PolicyReferencePath
    cfg = copy.deepcopy(CFG)
    cfg["reference_conditioning"]["per_control"]["policy"] = {"mode": "smooth_lag", "delay_s": 0.3,
                                                              "smooth_sigma_s": 0.06, "bridge_max_gap_s": 0.3}
    path = PolicyReferencePath(cfg, "policy", np.zeros(4), 0.75)
    assert path.describe()["mode"] == "smooth_lag" and path.describe()["smooth_sigma_s"] == 0.06
    stance = np.r_[0.0, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0, np.zeros(4)]
    statuses = []
    for k in range(200):
        t = round((k + 1) * 0.02, 6)
        valid = not (2.0 <= t < 2.2)
        q, dq, st = path.step(_sl_q(t, 0.25) if valid else stance, np.full(10, 9.9), t, t, valid)
        statuses.append(st)
        if t > 1.5:
            assert st == "tracking" and abs(dq[0] - 0.2) < 1e-6    # fitted velocity, not the bus value 9.9
    assert statuses[0] == "no_valid_reference" and "recovering" not in statuses[60:]


def test_hysteresis_deadband_holds_small_wobble_and_follows_large_motion():
    """Play operator: a wobble below the threshold gives a constant output; a ramp is followed at exactly the
    threshold distance; root position / orientation use a Euclidean / geodesic ball; 0 disables a part."""
    from g1_teleop.wbc_deploy.reference_guard import HysteresisDeadband
    db = HysteresisDeadband(body=0.02, root_pos_m=0.01, root_rot_rad=0.02)
    base = np.r_[0.1, 0.2, 0.75, 1.0, 0.0, 0.0, 0.0, 0.3, -0.4]
    y0 = db.step(base)
    assert np.array_equal(y0, base)
    rng = np.random.default_rng(3)
    for _ in range(200):                                          # wobble inside every threshold: nothing moves
        q = base.copy()
        q[0:3] += rng.uniform(-0.005, 0.005, 3)
        q[3:7] = (Rotation.from_rotvec(rng.uniform(-0.01, 0.01, 3))).as_quat()[[3, 0, 1, 2]]
        q[7:] += rng.uniform(-0.019, 0.019, 2)
        assert np.array_equal(db.step(q), base)
    for k in range(1, 101):                                       # ramp: follows at the threshold distance
        q = base.copy()
        q[7] += 0.002 * k
        q[0] += 0.001 * k
        q[3:7] = Rotation.from_rotvec([0.0, 0.0, 0.003 * k]).as_quat()[[3, 0, 1, 2]]
        y = db.step(q)
    assert abs((q[7] - y[7]) - 0.02) < 1e-12 and y[8] == base[8]
    assert abs(np.linalg.norm(q[0:3] - y[0:3]) - 0.01) < 1e-12
    ang = np.linalg.norm((Rotation.from_quat(y[[4, 5, 6, 3]]).inv() * Rotation.from_quat(q[[4, 5, 6, 3]])).as_rotvec())
    assert abs(ang - 0.02) < 1e-9
    held = y.copy()
    q[7] -= 0.03                                                  # reversal smaller than twice the threshold: held
    assert np.array_equal(db.step(q), held)
    off = HysteresisDeadband()
    assert not off.enabled and np.array_equal(off.step(base), base) and np.array_equal(off.step(q), q)
    with pytest.raises(ValueError):
        HysteresisDeadband(body=-1.0)


def test_smooth_lag_with_deadband_outputs_a_constant_pose_under_noise():
    """smooth_lag + deadband through the path: frame noise below the threshold leaves pose and velocity exactly still;
    without the deadband the same input still moves."""
    from g1_teleop.wbc_deploy.reference_guard import PolicyReferencePath
    rng = np.random.default_rng(5)
    noise = rng.uniform(-0.01, 0.01, (300, 4))
    out = {}
    for name, db in (("db", {"body": 0.02, "root_pos_m": 0.01, "root_rot_rad": 0.02}), ("plain", None)):
        cfg = copy.deepcopy(CFG)
        pc = {"mode": "smooth_lag", "delay_s": 0.3, "smooth_sigma_s": 0.06, "bridge_max_gap_s": 0.3}
        if db is not None:
            pc["deadband"] = db
        cfg["reference_conditioning"]["per_control"]["policy"] = pc
        path = PolicyReferencePath(cfg, "policy", np.zeros(4), 0.75)
        assert ("deadband" in path.describe()) == (db is not None)
        qs, dqs = [], []
        for k in range(300):
            t = round((k + 1) * 0.02, 6)
            q = np.r_[0.0, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0, 0.3 + noise[k]]
            y, dy, st = path.step(q, np.zeros(10), t, t, True)
            if t > 1.0:
                assert st == "tracking"
                qs.append(y)
                dqs.append(dy)
        out[name] = (np.asarray(qs), np.asarray(dqs))
    assert np.ptp(out["db"][0], axis=0).max() < 1e-12 and np.abs(out["db"][1]).max() < 1e-9
    assert np.ptp(out["plain"][0][:, 7:], axis=0).max() > 1e-3
