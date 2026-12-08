"""Ported from tests/test_r5_g1_lowlevel.py (test_release_mode_safety_forbids_ground_and_moving_joints,
test_config_limits_bound_to_sonic_mjcf) (git 97c45ce + working tree 2026-11-11). Changes: the limits now come from
the robot spec, so the MJCF check runs on the spec; NEW: configs/wbc_controller.json status / sources / notes,
parameters identical to the g1_imitation config they were copied from, stage rules that configuration cannot relax,
NaN-safe release-mode guard, safety limits per stage.

wbc_core: controller configuration and stage rules."""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.config import REPO_ROOT, load_config
from g1_teleop.contracts.messages import RobotState
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.wbc_deploy.safety import (
    STAGES, SafetyLimits, check_stage_control, check_stage_rules, policy_engage_allowed, validate_release_mode_safety)

from .conftest import require_asset

CFG = load_config("wbc_controller")
SPEC = load_robot_spec()
OLD_CONFIG = REPO_ROOT / "g1_imitation" / "config" / "g1_real_robot.json"     # frozen source, read as data only


def _state(dq=None, quat=(1.0, 0.0, 0.0, 0.0)):
    return RobotState(t_rx_s=1.0, q=SPEC.default_stance.copy(), dq=np.zeros(29) if dq is None else dq,
                      quat_wxyz=np.asarray(quat, float), gyro_body=np.zeros(3))


def test_config_has_status_sources_and_notes():
    assert CFG["name"] == "wbc_controller" and CFG["robot_spec"] == "robot_g1_29dof"
    status = CFG["status"]
    assert "OLD package" in status and "not on hardware" in status and "simulation" in status
    assert CFG["source"] and "robot_binding" in CFG["source"] and "dds" in CFG["source"]
    for section in ("rates", "watchdog", "startup", "engage", "pose_alignment", "reference_conditioning",
                    "loss_fallback", "shutdown", "stance", "safety", "remote", "independent_stop"):
        assert CFG[section].get("notes"), section
    for section in ("pose_alignment", "stance", "alignment_feasibility"):
        assert CFG[section].get("source"), section
    assert "robot_binding" not in CFG and "dds" not in CFG
    assert "joint_limits_rad" not in CFG and "torque_limits_nm" not in CFG      # single source: the robot spec


def test_copied_parameters_equal_the_g1_imitation_source():
    if not OLD_CONFIG.exists():
        pytest.skip(f"frozen source config not present: {OLD_CONFIG}")
    old = json.loads(OLD_CONFIG.read_text(encoding="utf-8"))
    same_keys = {
        "rates": ("command_hz", "policy_hz", "policy_intra_op_threads", "cpu_affinity"),
        "watchdog": ("lowstate_stale_ms", "reference_stale_ms", "policy_target_stale_ms"),
        "startup": tuple(k for k in old["startup"] if k != "notes"),
        "engage": ("clutch_s", "require_reference_status", "yaw_alignment"),
        "loss_fallback": ("hold_s", "return_to_stance_s", "recover_blend_s"),
        "shutdown": ("stance_hold_s", "gain_decay_s", "final_damping_s"),
        "safety": tuple(k for k in old["safety"]),
        "remote": ("button_bits", "damping_combo", "engage_combo", "disengage_combo"),
        "independent_stop": ("required", "configured"),
        "reference_conditioning": ("mode", "delay_s", "reset_gap_s"),
    }
    for section, keys in same_keys.items():
        for k in keys:
            assert CFG[section][k] == old[section][k], f"{section}.{k}"
    assert CFG["damping_kd"] == old["damping_kd"]
    rc_old, rc_new = old["reference_conditioning"], CFG["reference_conditioning"]
    assert rc_new["q_ema_tau_s"] == 0.045 and rc_new["per_control"]["policy"] == {
        "mode": "rate_match", "delay_s": 0.04, "q_ema_tau_s": 0.045
    }
    assert rc_new["per_control"]["pd_reference"] == rc_old["per_control"]["pd_reference"]
    assert rc_new["apply_to_controls"] == [{"sonic": "policy"}.get(c, c) for c in rc_old["apply_to_controls"]]
    assert np.array_equal(SPEC.lower, old["joint_limits_rad"]["lower"])
    assert np.array_equal(SPEC.upper, old["joint_limits_rad"]["upper"])
    assert np.array_equal(SPEC.torque_limit, old["torque_limits_nm"]["values"])
    assert old["robot_binding"]["mode_machine_expected"] == 5      # passed to G1Controller by the deployment, not here


def test_stage_rules_cannot_be_relaxed_by_configuration():
    check_stage_rules(CFG["safety"])
    for key, stage in (("pd_reference_stages", "ground"), ("release_mode_allowed_stages", "ground"),
                       ("policy_engage_stages", "hang")):
        bad = copy.deepcopy(CFG["safety"])
        bad[key] = list(bad[key]) + [stage]
        with pytest.raises(ValueError, match="must never include"):
            check_stage_rules(bad)
    with pytest.raises(ValueError, match="unknown stages"):
        check_stage_rules({**CFG["safety"], "pd_reference_stages": ["gantry"]})
    assert policy_engage_allowed("ground", "policy", CFG["safety"])
    assert not policy_engage_allowed("hang", "policy", CFG["safety"])
    assert policy_engage_allowed("hang", "pd_reference", CFG["safety"])
    assert policy_engage_allowed("dry_run", "policy", CFG["safety"])
    with pytest.raises(ValueError, match="no balance"):
        check_stage_control("ground", "pd_reference", CFG["safety"])
    for stage in STAGES:
        check_stage_control(stage, "policy", CFG["safety"])


def test_release_mode_safety_forbids_ground_and_moving_or_tilted_robot():
    safety = CFG["safety"]
    validate_release_mode_safety("hang", _state(), safety)
    validate_release_mode_safety("dry_run", _state(), safety)
    with pytest.raises(RuntimeError, match="forbidden in stage 'ground'"):
        validate_release_mode_safety("ground", _state(), safety)
    with pytest.raises(RuntimeError, match="LowState"):
        validate_release_mode_safety("hang", None, safety)
    with pytest.raises(RuntimeError, match="moving"):
        validate_release_mode_safety("hang", _state(dq=np.full(29, 1.5)), safety)
    with pytest.raises(RuntimeError, match="moving"):
        validate_release_mode_safety("hang", _state(dq=np.r_[np.nan, np.zeros(28)]), safety)
    tilted = Rotation.from_euler("x", 30.0, degrees=True).as_quat()[[3, 0, 1, 2]]
    with pytest.raises(RuntimeError, match="tilt"):
        validate_release_mode_safety("hang", _state(quat=tilted), safety)


def test_safety_limits_per_stage():
    for stage, tilt in (("dry_run", 90.0), ("zero_gain", 90.0), ("hang", 25.0), ("ground", 35.0)):
        lim = SafetyLimits.from_config(CFG, SPEC, stage)
        assert lim.max_tilt_deg == tilt
    lim = SafetyLimits.from_config(CFG, SPEC, "ground")
    assert np.allclose(lim.max_torque_nm, SPEC.torque_limit * 1.15)
    assert lim.max_motor_temp_c == 75.0 and lim.joint_limit_margin_rad == 0.1 and lim.max_joint_speed_rad_s == 20.0
    assert lim.max_tracking_error_rad == 1.2 and lim.damping_combo == frozenset({"L2", "B"})
    assert CFG["safety"]["max_target_rate_rad_s"] == 12.0 and CFG["safety"]["target_rate_dt_clip_s"] == [0.005, 0.1]


def test_stance_height_matches_the_forward_kinematics_note():
    assert math.isclose(CFG["stance"]["height_m"], 0.7792)
    assert "0.7792" in CFG["stance"]["source"] and "0.7570" in CFG["stance"]["source"] and "0.793" in CFG["stance"]["source"]


def test_spec_limits_bound_to_the_mjcf_used_by_the_collision_checker():
    mujoco = pytest.importorskip("mujoco")
    path = require_asset(CFG["startup"]["self_collision_mjcf_asset"])
    m = mujoco.MjModel.from_xml_path(str(path))
    ids = [m.joint(n).id for n in SPEC.joint_names]
    np.testing.assert_allclose(SPEC.lower, m.jnt_range[ids, 0], atol=1e-4)
    np.testing.assert_allclose(SPEC.upper, m.jnt_range[ids, 1], atol=1e-4)
    np.testing.assert_allclose(SPEC.torque_limit, m.jnt_actfrcrange[ids, 1], atol=1e-6)
