"""Tests for per-policy controller adaptation contracts, fail-closed validation, and binding."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.conventions import quat_normalize_wxyz
from g1_teleop.contracts.messages import N_JOINTS
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.wbc_deploy.controller import G1Controller
from g1_teleop.wbc_deploy.policies import POLICY_NAMES, Twist2Policy, TwistPolicy, YahmpPolicy, load_policy
from g1_teleop.wbc_deploy.policy_binding import (
    bind_policy_controller_config,
    extract_and_validate_controller_adaptation,
    policy_controller_adaptation,
    policy_sim_plant_variant,
    validate_controller_adaptation,
    validate_sim_plant_for_policy,
)
from g1_teleop.wbc_deploy.reference_guard import PolicyReferencePath


def _dummy_infer(dim_out: int):
    return lambda obs: np.zeros((1, dim_out), dtype=np.float32)


@pytest.mark.parametrize("policy_name", POLICY_NAMES)
def test_every_registered_policy_binds_valid_sim_contract(policy_name: str):
    pol, cfg, _ = load_policy(policy_name, sim=True)
    adaptation = policy_controller_adaptation(pol)
    validated = validate_controller_adaptation(
        adaptation, kp=pol.kp, kd=pol.kd, spec=pol.spec, policy_name=pol.name, check_sim_plant=True
    )
    assert validated == adaptation
    assert cfg["controller_adaptation"]["sim"]["plant_variant"] == policy_sim_plant_variant(pol)

    base = load_config("wbc_controller")
    bound = bind_policy_controller_config(base, pol, spec=pol.spec)
    assert bound["safety"]["max_tracking_error_rad"] == validated["safety"]["max_tracking_error_rad"]
    assert bound["safety"]["max_target_rate_rad_s"] == validated["safety"]["max_target_rate_rad_s"]
    assert (
        bound["reference_conditioning"]["per_control"]["policy"]["joint_vel_scale"]
        == validated["reference_conditioning"]["joint_vel_scale"]
    )
    assert bound["policy_binding"]["policy"] == pol.name
    # Base config dict is never mutated.
    assert "policy_binding" not in base
    assert "joint_vel_scale" not in base["reference_conditioning"]["per_control"]["policy"]


def test_expected_per_policy_adaptation_values():
    twist, _, _ = load_policy("twist", sim=True)
    twist2, _, _ = load_policy("twist2", sim=True)
    yahmp, _, _ = load_policy("yahmp", sim=True)

    assert twist.controller_adaptation["safety"] == {
        "max_tracking_error_rad": 1.2,
        "max_target_rate_rad_s": 12.0,
    }
    assert twist.controller_adaptation["reference_conditioning"]["joint_vel_scale"] == 1.0
    assert twist.controller_adaptation["sim"]["plant_variant"] == "wrist_implicit_damping"

    assert twist2.controller_adaptation["safety"] == {
        "max_tracking_error_rad": 1.2,
        "max_target_rate_rad_s": 12.0,
    }
    assert twist2.controller_adaptation["reference_conditioning"]["joint_vel_scale"] == 1.0
    assert twist2.controller_adaptation["sim"]["plant_variant"] == "twist"

    assert yahmp.controller_adaptation["safety"] == {
        "max_tracking_error_rad": 2.2,
        "max_target_rate_rad_s": 36.0,
        "max_torque_rate_per_s": 16.0,
        "wrist_max_target_rate_rad_s": 8.0,
    }
    assert yahmp.controller_adaptation["reference_conditioning"] == {
        "joint_vel_scale": 0.3,
        "max_joint_vel_rad_s": 6.0,
    }
    assert yahmp.controller_adaptation["sim"]["plant_variant"] == "wrist_implicit_damping"


def test_fail_closed_when_controller_adaptation_missing():
    spec = load_robot_spec()
    for cls, cfg_name in ((Twist2Policy, "wbc_twist2"), (YahmpPolicy, "wbc_yahmp"), (TwistPolicy, "wbc_twist")):
        bad_cfg = copy.deepcopy(load_config(cfg_name))
        bad_cfg.pop("controller_adaptation")
        with pytest.raises(ValueError, match="controller_adaptation"):
            cls(cfg=bad_cfg, infer=_dummy_infer(23 if cls is TwistPolicy else 29))

    # A custom policy carrying .config without controller_adaptation also fails closed at bind time.
    class _UnadaptedPolicy:
        name = "custom_unadapted"
        kp = np.full(N_JOINTS, 100.0)
        kd = np.full(N_JOINTS, 2.0)
        config = {"name": "custom_unadapted"}

    with pytest.raises(ValueError, match="controller_adaptation"):
        bind_policy_controller_config(load_config("wbc_controller"), _UnadaptedPolicy(), spec=spec)


def test_fail_closed_when_twist_limits_or_plant_reused_on_yahmp():
    spec = load_robot_spec()
    yahmp = YahmpPolicy(infer=_dummy_infer(29))

    # 1) Soft hip_pitch PD springs (kp=40.18, tau=88) cannot reach full torque inside TWIST's 1.2 rad limit.
    bad_err = copy.deepcopy(load_config("wbc_yahmp"))
    bad_err["controller_adaptation"]["safety"]["max_tracking_error_rad"] = 1.2
    with pytest.raises(ValueError, match="min body torque authority"):
        YahmpPolicy(cfg=bad_err, infer=_dummy_infer(29))

    # 2) Soft PD springs cannot reach full torque rate inside TWIST's 12.0 rad/s slew limit.
    bad_rate = copy.deepcopy(load_config("wbc_yahmp"))
    bad_rate["controller_adaptation"]["safety"]["max_target_rate_rad_s"] = 12.0
    with pytest.raises(ValueError, match="min body torque slew rate"):
        YahmpPolicy(cfg=bad_rate, infer=_dummy_infer(29))

    # 3) High wrist kd=1.07 cannot use TWIST's explicit-damping 1 ms MuJoCo plant.
    bad_plant = copy.deepcopy(load_config("wbc_yahmp"))
    bad_plant["controller_adaptation"]["sim"]["plant_variant"] = "twist"
    with pytest.raises(ValueError, match="wrist_implicit_damping"):
        YahmpPolicy(cfg=bad_plant, infer=_dummy_infer(29))
    with pytest.raises(ValueError, match="wrist_implicit_damping"):
        validate_sim_plant_for_policy(yahmp, "twist")
    twist2_real = Twist2Policy(gains_variant="real_robot_yaml", infer=_dummy_infer(29))
    with pytest.raises(ValueError, match="wrist_implicit_damping"):
        validate_sim_plant_for_policy(twist2_real, "twist")
    assert validate_sim_plant_for_policy(twist2_real, "wrist_implicit_damping") == "wrist_implicit_damping"

    # 4) Explicit zero slew disables slew limiter cleanly; negative or NaN fails closed.
    zero_rate = copy.deepcopy(yahmp.controller_adaptation)
    zero_rate["safety"]["max_target_rate_rad_s"] = 0.0
    out = validate_controller_adaptation(zero_rate, kp=yahmp.kp, kd=yahmp.kd, spec=spec, policy_name="yahmp")
    assert out["safety"]["max_target_rate_rad_s"] == 0.0

    bad_jv = copy.deepcopy(yahmp.controller_adaptation)
    bad_jv["reference_conditioning"]["joint_vel_scale"] = -0.1
    with pytest.raises(ValueError, match="joint_vel_scale"):
        extract_and_validate_controller_adaptation(
            {"controller_adaptation": bad_jv}, kp=yahmp.kp, kd=yahmp.kd, spec=spec, policy_name="yahmp"
        )


def test_g1_controller_auto_binds_per_policy_and_preserves_caller_overrides():
    yahmp = YahmpPolicy(infer=_dummy_infer(29))
    twist2 = Twist2Policy(gains_variant="sim_mujoco", infer=_dummy_infer(29))

    ctrl_y = G1Controller(yahmp, stage="dry_run")
    assert ctrl_y.limits.max_tracking_error_rad == pytest.approx(2.2)
    assert ctrl_y.slew.max_rate_rad_s == pytest.approx(36.0)
    assert ctrl_y.ref_path.joint_vel_scale == pytest.approx(0.3)
    assert ctrl_y.stats()["policy_binding"]["policy"] == "yahmp_g1_nominal"

    ctrl_t2 = G1Controller(twist2, stage="dry_run")
    assert ctrl_t2.limits.max_tracking_error_rad == pytest.approx(1.2)
    assert ctrl_t2.slew.max_rate_rad_s == pytest.approx(12.0)
    assert ctrl_t2.ref_path.joint_vel_scale == pytest.approx(1.0)
    assert ctrl_t2.stats()["policy_binding"]["policy"] == "twist2_1017_20k"

    # Pre-bind + caller override (e.g. CLI --ref-ema-tau-s or --no-alignment) must not be clobbered.
    pre = bind_policy_controller_config(load_config("wbc_controller"), yahmp)
    pre["reference_conditioning"]["per_control"]["policy"]["q_ema_tau_s"] = 0.09
    pre["pose_alignment"]["enabled"] = False
    ctrl_pre = G1Controller(yahmp, stage="dry_run", cfg=pre)
    assert ctrl_pre.ref_path.conditioner.q_ema_tau_s == pytest.approx(0.09)
    assert ctrl_pre.alignment.cfg.enabled is False
    assert ctrl_pre.ref_path.joint_vel_scale == pytest.approx(0.3)
    assert json.loads(json.dumps(ctrl_pre.stats()))["policy_binding"]["policy"] == "yahmp_g1_nominal"


def test_g1_controller_keeps_legacy_stub_policy_behavior():
    class _StubPolicy:
        name = "stub"
        kp = np.full(N_JOINTS, 80.0)
        kd = np.full(N_JOINTS, 2.0)

        def reset(self) -> None:
            pass

        def step(self, state, reference) -> np.ndarray:
            return np.zeros(N_JOINTS)

    ctrl = G1Controller(_StubPolicy(), stage="dry_run")
    assert ctrl.limits.max_tracking_error_rad == pytest.approx(1.2)
    assert ctrl.slew.max_rate_rad_s == pytest.approx(12.0)
    assert ctrl.ref_path.joint_vel_scale == pytest.approx(1.0)
    assert ctrl.stats()["policy_binding"] is None


def test_policy_reference_path_scales_only_joint_velocities():
    cfg = copy.deepcopy(load_config("wbc_controller"))
    cfg["reference_conditioning"]["per_control"]["policy"]["joint_vel_scale"] = 0.3
    cfg["reference_conditioning"]["velocity"]["source"] = "reference"
    stance = np.zeros(N_JOINTS, dtype=np.float64)

    path = PolicyReferencePath(cfg, "policy", stance, 0.78)
    assert path.describe()["joint_vel_scale"] == pytest.approx(0.3)

    q_in = np.zeros(7 + N_JOINTS, dtype=np.float64)
    q_in[2] = 0.78
    q_in[3:7] = quat_normalize_wxyz([1.0, 0.0, 0.0, 0.0])
    dq_in = np.ones(6 + N_JOINTS, dtype=np.float64) * 2.0
    dq_snapshot = dq_in.copy()

    _, dq_out, status = path.step(q_in, dq_in, 0.02, 0.02, True)
    assert status == "tracking"
    assert np.allclose(dq_in, dq_snapshot)                 # caller array untouched
    assert np.allclose(dq_out[:6], 2.0)                     # root velocity unchanged
    assert np.allclose(dq_out[6:], 0.6)                     # joint velocities scaled by 0.3

    # Controls outside apply_to_controls keep unscaled velocities.
    pd_path = PolicyReferencePath(cfg, "pd_reference", stance, 0.78)
    _, dq_pd, _ = pd_path.step(q_in, dq_in, 0.02, 0.02, True)
    assert pd_path.joint_vel_scale == pytest.approx(1.0)
    assert np.allclose(dq_pd[6:], 2.0)


def test_yahmp_per_joint_slew_and_post_fallback_velocity_scaling():
    spec = load_robot_spec()
    yahmp_sim = YahmpPolicy(gains_variant="mjlab_default", infer=_dummy_infer(29))
    yahmp_real = YahmpPolicy(gains_variant="real_robot", infer=_dummy_infer(29))

    ctrl_sim = G1Controller(yahmp_sim, stage="dry_run", spec=spec)
    ctrl_real = G1Controller(yahmp_real, stage="dry_run", spec=spec)

    rates_sim = ctrl_sim.slew.effective_rates(N_JOINTS)
    rates_real = ctrl_real.slew.effective_rates(N_JOINTS)
    idx = spec.indices

    # hip_pitch keeps high slew (~35.04 rad/s), while stiffer hip_roll (~14.21 rad/s) and wrists (<=8.0 rad/s) tighten.
    assert rates_sim[idx(("left_hip_pitch_joint",))[0]] == pytest.approx(16.0 * 88.0 / yahmp_sim.kp[0], rel=1e-5)
    assert rates_sim[idx(("left_hip_roll_joint",))[0]] == pytest.approx(16.0 * 88.0 / yahmp_sim.kp[1], rel=1e-5)
    assert rates_sim[idx(("left_hip_roll_joint",))[0]] < 15.0
    assert rates_sim[idx(("left_wrist_pitch_joint",))[0]] == pytest.approx(16.0 * 5.0 / yahmp_sim.kp[20], rel=1e-5)
    assert rates_real[idx(("left_wrist_pitch_joint",))[0]] == pytest.approx(8.0)

    # Rejects overly tight max_torque_rate_per_s (< 9.0 /s).
    bad_tr = copy.deepcopy(yahmp_sim.controller_adaptation)
    bad_tr["safety"]["max_torque_rate_per_s"] = 8.5
    with pytest.raises(ValueError, match="min body torque slew rate"):
        validate_controller_adaptation(bad_tr, kp=yahmp_sim.kp, kd=yahmp_sim.kd, spec=spec, policy_name="yahmp")

    # Recovery catch-up velocities in natural LossFallback must NOT bypass joint_vel_scale or max_joint_vel_rad_s.
    cfg_unscaled = copy.deepcopy(load_config("wbc_controller"))
    cfg_unscaled["reference_conditioning"]["per_control"]["policy"]["mode"] = "off"
    cfg_unscaled["reference_conditioning"]["per_control"]["policy"]["joint_vel_scale"] = 1.0
    cfg_scaled = bind_policy_controller_config(copy.deepcopy(cfg_unscaled), yahmp_real, spec=spec)

    stance = spec.default_stance.copy()
    p_raw = PolicyReferencePath(cfg_unscaled, "policy", stance, 0.78)
    p_yah = PolicyReferencePath(cfg_scaled, "policy", stance, 0.78)

    q0 = np.r_[0.0, 0.0, 0.78, 1.0, 0.0, 0.0, 0.0, stance]
    z_dq = np.zeros(6 + N_JOINTS)
    p_raw.step(q0, z_dq, 0.02, 0.02, True)
    p_yah.step(q0, z_dq, 0.02, 0.02, True)
    # Trigger loss, then big pose jump on recovery -> large minimum-jerk catch-up term (dr / T_rec) * diff
    p_raw.step(q0, z_dq, 0.10, 0.10, False)
    p_yah.step(q0, z_dq, 0.10, 0.10, False)

    q_jump = q0.copy()
    q_jump[7:] += 1.2
    for step_t in (0.12, 0.25, 0.35):
        _, dq_r, st_r = p_raw.step(q_jump, z_dq, step_t, step_t, True)
        _, dq_y, st_y = p_yah.step(q_jump, z_dq, step_t, step_t, True)
        assert st_r == st_y == "recovering"
        expected = np.clip(0.3 * dq_r[6:], -6.0, 6.0)
        assert np.allclose(dq_y[6:], expected, atol=1e-9)
        assert np.max(np.abs(dq_y[6:])) <= 6.0 + 1e-9
