"""wbc_core: tools/alignment_feasibility.py on synthetic segments with known answers, monotonicity of looser
alternatives, and a smoke run on the recorded references when the asset is present. Offline only."""
from __future__ import annotations

import json

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.tools import alignment_feasibility as af

from .conftest import require_asset

CFG = load_config("wbc_controller")
SPEC = load_robot_spec()
STANCE = SPEC.default_stance.copy()


def _segment(duration_s=3.0, hz=30.0, gap_at=None, gap_s=0.0, **offsets):
    t = np.arange(0.0, duration_s, 1.0 / hz) + 100.0
    if gap_at is not None:
        t = np.where(t > 100.0 + gap_at, t + gap_s, t)
    q = np.zeros((t.size, 36))
    q[:, 2] = 0.75
    q[:, 3] = 1.0
    q[:, 7:] = STANCE
    for name, v in offsets.items():
        q[:, 7 + SPEC.index(name)] += v
    return t, q


def _loader(data):
    return lambda name: data[name]


def _run(data, conditionings=("raw", "controller")):
    return af.run(assets=list(data), conditionings=list(conditionings), stances=["controller"], cfg=CFG, spec=SPEC,
                  loader=_loader(data))


def test_known_answers_on_synthetic_segments():
    data = {"synthetic_still": {"still": _segment()},
            "synthetic_knees": {"knees": _segment(left_knee_joint=0.4, right_knee_joint=-0.4)}}
    rep = _run(data)
    for cond in ("raw", "controller"):
        still = rep["results"]["synthetic_still"][f"{cond}/controller"]["alternatives"]
        assert still["plan_default"]["pass_fraction"] == 1.0
        assert still["plan_default"]["first_pass_s"]["still"] == pytest.approx(1.0, abs=1e-6)
        knees = rep["results"]["synthetic_knees"][f"{cond}/controller"]
        alt = knees["alternatives"]
        assert alt["plan_default"]["pass_fraction"] == 0.0 and alt["plan_default"]["first_pass_s"]["knees"] is None
        assert alt["plan_default"]["blocking_fraction"] == {"left_knee_joint": 1.0, "right_knee_joint": 1.0}
        assert alt["legs_0.5"]["pass_fraction"] == 1.0 and alt["upper_body_no_wrists"]["pass_fraction"] == 1.0
        assert knees["group_only_default_threshold"]["only_left_leg"]["pass_fraction"] == 0.0
        assert knees["group_only_default_threshold"]["only_waist"]["pass_fraction"] == 1.0
        dev = knees["joint_deviation_vs_q_meas"]["left_knee_joint"]
        assert dev["signed_p5_p50_p95_rad"] == [0.4, 0.4, 0.4] and dev["abs_ge_0.25_fraction"] == 1.0
    json.dumps(rep)


def test_reference_gap_restarts_the_hold():
    data = {"synthetic_gap": {"gap": _segment(duration_s=4.0, gap_at=2.0, gap_s=0.3)}}
    rep = _run(data, conditionings=("raw",))
    r = rep["results"]["synthetic_gap"]["raw/controller"]["alternatives"]["plan_default"]
    assert 0.0 < r["pass_fraction"] < 1.0 and r["ticks_trackable"] < r["ticks"]


def test_segment_median_diagnostic_removes_a_constant_offset():
    data = {"synthetic_offset": {"off": _segment(left_elbow_joint=-0.6)}}
    rep = af.run(assets=["synthetic_offset"], conditionings=["raw"], stances=["controller", af.DIAG_SEGMENT_MEDIAN],
                 cfg=CFG, spec=SPEC, loader=_loader(data))
    res = rep["results"]["synthetic_offset"]
    assert res["raw/controller"]["alternatives"]["plan_default"]["pass_fraction"] == 0.0
    diag = res[f"raw/{af.DIAG_SEGMENT_MEDIAN}"]
    assert diag["alternatives"]["plan_default"]["pass_fraction"] == 1.0 and "NON-CAUSAL" in diag["note"]


def test_on_recorded_references_looser_alternatives_never_pass_less(tmp_path):
    require_asset("replay_refs_raw")
    out = tmp_path / "alignment_feasibility.json"
    assert af.main(["--assets", "replay_refs_raw", "--conditioning", "raw", "--stances", "controller",
                    "--out", str(out), "--quiet"]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    block = rep["results"]["replay_refs_raw"]["raw/controller"]
    alt = block["alternatives"]
    for name, r in alt.items():
        assert 0.0 <= r["pass_fraction"] <= 1.0 and 0.0 <= r["condition_fraction"] <= 1.0, name
        assert r["ticks"] > 25000 and r["ticks_full_window"] <= r["ticks"]
    base = alt["plan_default"]["pass_fraction"]
    for looser in ("no_wrists", "legs_0.5", "all_0.5", "legs_0.5_no_wrists", "upper_body_no_wrists"):
        assert alt[looser]["pass_fraction"] >= base
    assert alt["legs_0.5_no_wrists"]["pass_fraction"] >= alt["legs_0.5"]["pass_fraction"]
    assert rep["conditions"]["q_meas"].startswith("assumed")
