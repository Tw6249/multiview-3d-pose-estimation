"""Per-policy controller adaptation contracts and fail-closed validation.

Each whole-body policy ships its own ``controller_adaptation`` block alongside its PD gains,
action scale, and default reference in ``configs/wbc_<policy>.json``:

- ``safety.max_tracking_error_rad``: tracking-error fault threshold consistent with body PD stiffness
- ``safety.max_target_rate_rad_s``: target slew limit consistent with body PD torque rate (``0.0`` disables)
- ``reference_conditioning.joint_vel_scale``: causal joint-velocity scaling fed into the policy observation
- ``sim.plant_variant``: MuJoCo plant damping model compatible with the policy's wrist ``kd``

Keeping these coupled parameters bound per policy prevents new policies from silently inheriting
another controller's incompatible safety thresholds, reference velocity scaling, or MuJoCo damping plant.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from ..contracts.robot_spec import RobotSpec, load_robot_spec

SIM_PLANT_VARIANTS = ("twist", "wrist_implicit_damping", "roban_s17")

# Minimum torque-authority guarantees across non-wrist actuated joints:
# - At max_tracking_error_rad, steady spring torque kp * e_max >= 0.90 * torque_limit
#   (TWIST & TWIST2 @ 1.2 rad = 0.960; YAHMP @ 2.2 rad = 1.004; YAHMP @ 1.2 rad = 0.548).
# - If slew limiting is enabled (> 0), kp * max_rate >= 9.0 * torque_limit (~<= 0.11 s to full torque).
MIN_BODY_TORQUE_ERROR_RATIO = 0.90
MIN_BODY_TORQUE_RATE_PER_S = 9.0
MAX_EXPLICIT_WRIST_KD = 0.50


def _body_and_wrist_masks(spec: RobotSpec, kp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wrist = np.asarray(["wrist" in name for name in spec.joint_names], dtype=bool)
    body = (~wrist) & (kp > 0.0) & (spec.torque_limit > 0.0)
    if not np.any(body):
        raise ValueError("RobotSpec/kp must have at least one non-wrist actuated joint")
    return body, wrist


def _require_mapping(parent: dict, key: str, *, ctx: str) -> dict:
    val = parent.get(key)
    if not isinstance(val, dict):
        raise ValueError(f"{ctx}: missing required mapping {key!r}")
    return val


def _finite_nonneg(val: Any, *, name: str, positive: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if positive and f <= 0.0:
        raise ValueError(f"{name} must be > 0, got {f}")
    if not positive and f < 0.0:
        raise ValueError(f"{name} must be >= 0, got {f}")
    return f


def compute_per_joint_max_target_rates(
    safety_cfg: dict,
    *,
    kp: np.ndarray,
    spec: RobotSpec,
) -> np.ndarray | None:
    """Derive 29-D per-joint slew limits from optional ``max_torque_rate_per_s`` / ``wrist_max_target_rate_rad_s``.

    Returns ``None`` when neither optional refinement is configured or when ``max_target_rate_rad_s == 0``.
    Otherwise, for each joint ``i``:
      ``rate_i = min(max_target_rate_rad_s, max_torque_rate_per_s * torque_limit_i / kp_i, wrist_cap_if_wrist)``.
    """
    max_rate = float(safety_cfg.get("max_target_rate_rad_s", 0.0))
    tau_rate_ratio = safety_cfg.get("max_torque_rate_per_s")
    wrist_cap = safety_cfg.get("wrist_max_target_rate_rad_s")
    if max_rate <= 0.0 or (tau_rate_ratio is None and wrist_cap is None):
        return None
    kp_arr = np.asarray(kp, dtype=np.float64)
    rates = np.full(len(spec.joint_names), max_rate, dtype=np.float64)
    if tau_rate_ratio is not None:
        tr = float(tau_rate_ratio)
        active = (kp_arr > 0.0) & (spec.torque_limit > 0.0)
        rates[active] = np.minimum(rates[active], (tr * spec.torque_limit[active]) / kp_arr[active])
    if wrist_cap is not None:
        _, wrist_mask = _body_and_wrist_masks(spec, kp_arr)
        rates[wrist_mask] = np.minimum(rates[wrist_mask], float(wrist_cap))
    return rates


def validate_controller_adaptation(
    adaptation: dict,
    *,
    kp: np.ndarray,
    kd: np.ndarray,
    spec: RobotSpec | None = None,
    policy_name: str = "",
    check_sim_plant: bool = True,
) -> dict:
    """Validate and normalize a policy's ``controller_adaptation`` contract against its PD gains."""
    ctx = policy_name or "policy"
    if not isinstance(adaptation, dict):
        raise ValueError(f"{ctx}: controller_adaptation must be a dict")

    spec = load_robot_spec() if spec is None else spec
    kp_arr = np.asarray(kp, dtype=np.float64)
    kd_arr = np.asarray(kd, dtype=np.float64)
    n_dof = len(spec.joint_names)
    if kp_arr.shape != (n_dof,) or kd_arr.shape != (n_dof,):
        raise ValueError(f"{ctx}: kp/kd shape mismatch with RobotSpec ({n_dof}); got {kp_arr.shape}, {kd_arr.shape}")

    safety_raw = _require_mapping(adaptation, "safety", ctx=ctx)
    rc_raw = _require_mapping(adaptation, "reference_conditioning", ctx=ctx)
    sim_raw = _require_mapping(adaptation, "sim", ctx=ctx)
    notes = adaptation.get("notes")
    if not isinstance(notes, str) or not notes.strip():
        raise ValueError(f"{ctx}: controller_adaptation.notes must be a non-empty string")

    max_err = _finite_nonneg(safety_raw.get("max_tracking_error_rad"),
                             name=f"{ctx}.controller_adaptation.safety.max_tracking_error_rad", positive=True)
    max_rate = _finite_nonneg(safety_raw.get("max_target_rate_rad_s"),
                              name=f"{ctx}.controller_adaptation.safety.max_target_rate_rad_s", positive=False)
    tau_rate_ratio = (
        None
        if safety_raw.get("max_torque_rate_per_s") is None
        else _finite_nonneg(
            safety_raw.get("max_torque_rate_per_s"),
            name=f"{ctx}.controller_adaptation.safety.max_torque_rate_per_s",
            positive=True,
        )
    )
    wrist_max_rate = (
        None
        if safety_raw.get("wrist_max_target_rate_rad_s") is None
        else _finite_nonneg(
            safety_raw.get("wrist_max_target_rate_rad_s"),
            name=f"{ctx}.controller_adaptation.safety.wrist_max_target_rate_rad_s",
            positive=True,
        )
    )
    jv_scale = _finite_nonneg(rc_raw.get("joint_vel_scale", 1.0),
                              name=f"{ctx}.controller_adaptation.reference_conditioning.joint_vel_scale",
                              positive=False)
    jv_max = (
        None
        if rc_raw.get("max_joint_vel_rad_s") is None
        else _finite_nonneg(
            rc_raw.get("max_joint_vel_rad_s"),
            name=f"{ctx}.controller_adaptation.reference_conditioning.max_joint_vel_rad_s",
            positive=False,
        )
    )

    plant_variant = sim_raw.get("plant_variant")
    if plant_variant not in SIM_PLANT_VARIANTS:
        raise ValueError(
            f"{ctx}: controller_adaptation.sim.plant_variant {plant_variant!r} not in {SIM_PLANT_VARIANTS}"
        )

    body_mask, wrist_mask = _body_and_wrist_masks(spec, kp_arr)
    body_err_ratios = (kp_arr[body_mask] * max_err) / spec.torque_limit[body_mask]
    min_err_ratio = float(np.min(body_err_ratios))
    if min_err_ratio < MIN_BODY_TORQUE_ERROR_RATIO:
        worst_idx = int(np.flatnonzero(body_mask)[int(np.argmin(body_err_ratios))])
        raise ValueError(
            f"{ctx}: max_tracking_error_rad={max_err:.3f} gives min body torque authority "
            f"{min_err_ratio:.3f} < {MIN_BODY_TORQUE_ERROR_RATIO:.2f} at {spec.joint_names[worst_idx]} "
            f"(kp={kp_arr[worst_idx]:.2f}, tau_limit={spec.torque_limit[worst_idx]:.1f})"
        )

    safety_out: dict[str, Any] = {
        "max_tracking_error_rad": max_err,
        "max_target_rate_rad_s": max_rate,
    }
    if tau_rate_ratio is not None:
        safety_out["max_torque_rate_per_s"] = tau_rate_ratio
    if wrist_max_rate is not None:
        safety_out["wrist_max_target_rate_rad_s"] = wrist_max_rate

    if max_rate > 0.0:
        pj_rates = compute_per_joint_max_target_rates(safety_out, kp=kp_arr, spec=spec)
        eff_body_rates = max_rate if pj_rates is None else pj_rates[body_mask]
        body_rate_ratios = (kp_arr[body_mask] * eff_body_rates) / spec.torque_limit[body_mask]
        min_rate_ratio = float(np.min(body_rate_ratios))
        if min_rate_ratio < MIN_BODY_TORQUE_RATE_PER_S:
            worst_idx = int(np.flatnonzero(body_mask)[int(np.argmin(body_rate_ratios))])
            raise ValueError(
                f"{ctx}: slew config (max_target_rate_rad_s={max_rate:.3f}, max_torque_rate_per_s={tau_rate_ratio}) "
                f"gives min body torque slew rate "
                f"{min_rate_ratio:.3f}/s < {MIN_BODY_TORQUE_RATE_PER_S:.1f}/s at {spec.joint_names[worst_idx]} "
                f"(kp={kp_arr[worst_idx]:.2f}, tau_limit={spec.torque_limit[worst_idx]:.1f})"
            )

    if check_sim_plant and np.any(wrist_mask):
        max_wrist_kd = float(np.max(kd_arr[wrist_mask]))
        if plant_variant == "twist" and max_wrist_kd >= MAX_EXPLICIT_WRIST_KD:
            raise ValueError(
                f"{ctx}: sim.plant_variant='twist' (explicit damping at 1 ms) is incompatible with "
                f"wrist kd={max_wrist_kd:.3f} >= {MAX_EXPLICIT_WRIST_KD:.2f}; use 'wrist_implicit_damping'"
            )

    rc_out: dict[str, Any] = {"joint_vel_scale": jv_scale}
    if jv_max is not None:
        rc_out["max_joint_vel_rad_s"] = jv_max

    return {
        "safety": safety_out,
        "reference_conditioning": rc_out,
        "sim": {
            "plant_variant": str(plant_variant),
        },
        "notes": notes.strip(),
    }


def extract_and_validate_controller_adaptation(
    policy_cfg: dict,
    *,
    kp: np.ndarray,
    kd: np.ndarray,
    spec: RobotSpec | None = None,
    policy_name: str = "",
    check_sim_plant: bool = True,
) -> dict:
    """Extract ``controller_adaptation`` from a policy config dict and validate it (fail closed if missing)."""
    ctx = policy_name or "policy"
    if not isinstance(policy_cfg, dict) or "controller_adaptation" not in policy_cfg:
        raise ValueError(
            f"{ctx}: missing required 'controller_adaptation' section in policy config; "
            "each controller must explicitly declare its own safety, reference_conditioning, and sim contract"
        )
    return validate_controller_adaptation(
        policy_cfg["controller_adaptation"],
        kp=kp,
        kd=kd,
        spec=spec,
        policy_name=ctx,
        check_sim_plant=check_sim_plant,
    )


def _policy_spec(policy: Any, spec: RobotSpec | None = None) -> RobotSpec | None:
    if spec is not None:
        return spec
    ps = getattr(policy, "spec", None)
    return ps if isinstance(ps, RobotSpec) else None


def policy_controller_adaptation(policy: Any, *, spec: RobotSpec | None = None) -> dict:
    """Return a validated copy of the policy's bound ``controller_adaptation`` contract."""
    policy_name = str(getattr(policy, "name", "") or type(policy).__name__)
    adaptation = getattr(policy, "controller_adaptation", None)
    if adaptation is None:
        cfg = getattr(policy, "config", None)
        if not isinstance(cfg, dict) or "controller_adaptation" not in cfg:
            raise ValueError(f"{policy_name}: policy does not define controller_adaptation")
        adaptation = cfg["controller_adaptation"]
    kp = getattr(policy, "kp", None)
    kd = getattr(policy, "kd", None)
    eff_spec = _policy_spec(policy, spec)
    if kp is not None and kd is not None:
        return validate_controller_adaptation(
            adaptation, kp=kp, kd=kd, spec=eff_spec, policy_name=policy_name, check_sim_plant=False
        )
    return copy.deepcopy(adaptation)


def policy_sim_plant_variant(policy: Any, *, check_wrist_kd: bool = True, spec: RobotSpec | None = None) -> str:
    """Resolve and validate the MuJoCo plant variant declared by ``policy``."""
    eff_spec = _policy_spec(policy, spec)
    adaptation = policy_controller_adaptation(policy, spec=eff_spec)
    variant = str(adaptation["sim"]["plant_variant"])
    if check_wrist_kd:
        kp = getattr(policy, "kp", None)
        kd = getattr(policy, "kd", None)
        if kp is not None and kd is not None:
            policy_name = str(getattr(policy, "name", "") or type(policy).__name__)
            validate_controller_adaptation(
                adaptation, kp=kp, kd=kd, spec=eff_spec, policy_name=policy_name, check_sim_plant=True
            )
    return variant


def validate_sim_plant_for_policy(policy: Any, plant_variant: str, *, spec: RobotSpec | None = None) -> str:
    """Validate an explicit simulator ``plant_variant`` override against ``policy``'s gains."""
    if plant_variant not in SIM_PLANT_VARIANTS:
        raise ValueError(f"unknown plant_variant {plant_variant!r}; expected one of {SIM_PLANT_VARIANTS}")
    kp = getattr(policy, "kp", None)
    kd = getattr(policy, "kd", None)
    eff_spec = _policy_spec(policy, spec)
    if kp is not None and kd is not None:
        adaptation = copy.deepcopy(policy_controller_adaptation(policy, spec=eff_spec))
        adaptation["sim"]["plant_variant"] = str(plant_variant)
        policy_name = str(getattr(policy, "name", "") or type(policy).__name__)
        validate_controller_adaptation(
            adaptation, kp=kp, kd=kd, spec=eff_spec, policy_name=policy_name, check_sim_plant=True
        )
    return str(plant_variant)


def bind_policy_controller_config(
    ctrl_cfg: dict,
    policy: Any,
    *,
    spec: RobotSpec | None = None,
    force: bool = False,
) -> dict:
    """Return a deep copy of ``ctrl_cfg`` with ``policy``'s controller adaptation applied.

    Idempotent when ``ctrl_cfg`` already records a ``policy_binding`` for the same policy name
    unless ``force=True``, so callers can pre-bind before applying CLI/test overrides and pass
    the result into ``G1Controller`` without their overrides being overwritten.

    Minimal test stubs that provide neither ``controller_adaptation`` nor ``config`` are left
    unchanged; real policy classes carrying ``config`` fail closed if ``controller_adaptation``
    is absent or invalid.
    """
    out = copy.deepcopy(ctrl_cfg)
    has_attr = getattr(policy, "controller_adaptation", None) is not None
    has_cfg = isinstance(getattr(policy, "config", None), dict)
    if not has_attr and not has_cfg:
        return out

    policy_name = str(getattr(policy, "name", "") or type(policy).__name__)
    existing = out.get("policy_binding")
    if not force and isinstance(existing, dict) and existing.get("policy") == policy_name:
        return out

    eff_spec = _policy_spec(policy, spec)
    if eff_spec is None:
        eff_spec = load_robot_spec()
    adaptation = policy_controller_adaptation(policy, spec=eff_spec)
    kp = getattr(policy, "kp", None)
    kd = getattr(policy, "kd", None)
    if kp is not None and kd is not None:
        adaptation = validate_controller_adaptation(
            adaptation, kp=kp, kd=kd, spec=eff_spec, policy_name=policy_name, check_sim_plant=False
        )

    safety = out.setdefault("safety", {})
    safety["max_tracking_error_rad"] = adaptation["safety"]["max_tracking_error_rad"]
    safety["max_target_rate_rad_s"] = adaptation["safety"]["max_target_rate_rad_s"]
    pj_rates = None if kp is None else compute_per_joint_max_target_rates(adaptation["safety"], kp=kp, spec=eff_spec)
    if pj_rates is not None:
        safety["per_joint_max_target_rate_rad_s"] = [round(float(x), 6) for x in pj_rates]
    else:
        safety.pop("per_joint_max_target_rate_rad_s", None)

    rc = out.setdefault("reference_conditioning", {})
    rc_adapt = adaptation["reference_conditioning"]
    per_policy = rc.setdefault("per_control", {}).setdefault("policy", {})
    per_policy["joint_vel_scale"] = rc_adapt["joint_vel_scale"]
    if "max_joint_vel_rad_s" in rc_adapt:
        per_policy["max_joint_vel_rad_s"] = rc_adapt["max_joint_vel_rad_s"]
    else:
        per_policy.pop("max_joint_vel_rad_s", None)

    out["policy_binding"] = {
        "policy": policy_name,
        "adaptation": copy.deepcopy(adaptation),
    }
    return out
