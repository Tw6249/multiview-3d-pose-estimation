"""perc_2d: detection-policy decisions (perception_3d/detection_policy.py), pure logic, any runtime."""
from __future__ import annotations

import math

import numpy as np
import pytest

from g1_teleop.contracts.messages import Skeleton3D
from g1_teleop.perception_3d.detection_policy import (
    DetectionPolicy, PolicyConfig, PriorAssessment, assess_prior, make_policy,
)

OK = PriorAssessment(True, "ok", 27, 0.016)
LOST = PriorAssessment(False, "lost", 0, 0.016)
ALL = np.ones(4, bool)


def _skeleton(t=1.0, n_valid=27, state="OK") -> Skeleton3D:
    pts = np.random.default_rng(0).normal(size=(27, 3))
    valid = np.zeros(27, bool)
    valid[:n_valid] = True
    pts[~valid] = np.nan
    return Skeleton3D(seq=0, t_capture_s=t, points_m=pts, valid=valid, n_views=np.where(valid, 3, 0),
                      reproj_px=np.where(valid, 1.0, np.nan), tracking_state=state, filtered="none",
                      backend="synthetic")


def test_assess_prior_cases():
    cfg = PolicyConfig()
    assert assess_prior(None, 1.0, cfg).reason == "no_prior"
    assert assess_prior(_skeleton(state="LOST"), 1.1, cfg).reason == "lost"
    assert assess_prior(_skeleton(n_valid=13), 1.1, cfg).reason == "too_few_points"
    assert assess_prior(_skeleton(t=0.0), 1.0, cfg).reason == "stale"            # 1.0 s > max_prior_age_s 0.5
    assert assess_prior(_skeleton(t=2.0), 1.0, cfg).reason == "from_future"
    a = assess_prior(_skeleton(t=1.0, n_valid=14, state="DEGRADED"), 1.02, cfg)
    assert a.usable and a.reason == "ok" and a.n_valid == 14 and math.isclose(a.age_s, 0.02)


def test_every_frame_detects_every_valid_view():
    p = DetectionPolicy(PolicyConfig(mode="every_frame"))
    valid = np.array([True, False, True, True])
    for _ in range(3):
        plan = p.plan(valid, OK, valid)
        assert np.array_equal(plan.detect, valid) and plan.prior_for_selection and not plan.retry_allowed
        p.observe(np.full((4, 27), 0.9), valid)
    assert not p.plan(valid, LOST, np.zeros(4, bool)).prior_for_selection


def test_every_n_forces_detection_every_n_passes_and_retries_on_low_mean():
    p = DetectionPolicy(PolicyConfig(mode="every_n", every_n=15))
    forced = []
    for k in range(31):
        plan = p.plan(ALL, OK, ALL)
        forced.append(bool(plan.detect.any()))
        conf = np.full((4, 27), 0.8)
        assert not p.retry(plan, conf, ALL).any()
        p.observe(conf, ALL)
    assert [k for k, f in enumerate(forced) if f] == [0, 15, 30]
    plan = p.plan(ALL, OK, ALL)                                    # pass 31: prior crops
    assert not plan.detect.any() and plan.retry_allowed
    assert p.retry(plan, np.full((4, 27), 0.40), ALL).all()        # mean 0.40 < 0.45 -> old same-bundle DETECT
    assert p.plan(ALL, LOST, np.zeros(4, bool)).detect.all()       # unusable prior -> detect


def test_on_loss_calls_detector_only_without_a_usable_prior():
    p = DetectionPolicy(PolicyConfig(mode="on_loss"))
    plan = p.plan(ALL, OK, ALL)
    assert plan.detect.all() and set(plan.reasons) == {"no_previous_result"}     # first bundle: nothing seen yet
    good = np.full((4, 27), 0.85)
    p.observe(good, ALL)
    for _ in range(20):                                            # steady tracking: never the detector
        plan = p.plan(ALL, OK, ALL)
        assert not plan.detect.any()
        assert not p.retry(plan, good, ALL).any()
        p.observe(good, ALL)
    assert p.plan(ALL, LOST, np.zeros(4, bool)).detect.all()               # prior LOST
    p.observe(good, ALL)
    plan = p.plan(ALL, OK, np.array([True, False, True, True]))             # prior not in view 1
    assert np.array_equal(plan.detect, [False, True, False, False]) and plan.reasons[1] == "prior_outside_view"
    weak = good.copy()
    weak[2, :] = 0.1                                                         # view 2 lost its person
    p.observe(weak, ALL)
    plan = p.plan(ALL, OK, ALL)
    assert np.array_equal(plan.detect, [False, False, True, False]) and plan.reasons[2] == "few_points_in_view"
    p.observe(np.full((4, 27), 0.3), ALL)                                   # overall mean 0.30 < 0.45
    assert p.plan(ALL, OK, ALL).detect.all()


def test_invalid_views_are_never_scheduled_and_retry_option():
    p = DetectionPolicy(PolicyConfig(mode="on_loss", retry_same_frame=True))
    valid = np.array([True, True, False, True])
    plan = p.plan(valid, LOST, np.zeros(4, bool))
    assert not plan.detect[2] and plan.reasons[2] == "invalid_camera" and plan.detect[[0, 1, 3]].all()
    p.observe(np.full((4, 27), 0.9), valid)
    plan = p.plan(valid, OK, valid)
    conf = np.full((4, 27), 0.9)
    conf[1] = 0.05
    assert np.array_equal(p.retry(plan, conf, valid), [False, True, False, False])


def test_config_validation_and_factory():
    with pytest.raises(ValueError):
        PolicyConfig(mode="sometimes").validate()
    with pytest.raises(ValueError):
        PolicyConfig(every_n=0).validate()
    p = make_policy({"mode": "every_n", "every_n": 5, "unknown_key": 1})
    assert p.mode == "every_n" and p.cfg.every_n == 5 and p.cfg.retry_enabled
    assert not make_policy({"mode": "on_loss"}).cfg.retry_enabled
    assert make_policy({"mode": "on_loss"}, mode="every_frame").mode == "every_frame"
    with pytest.raises(ValueError):
        DetectionPolicy().plan(np.ones(3, bool), OK, np.ones(4, bool))
