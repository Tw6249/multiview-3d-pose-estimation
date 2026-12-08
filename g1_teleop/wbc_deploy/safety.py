"""Ported from g1_imitation/core/r5_g1_lowlevel.py (tilt_deg, heading_yaw, G1LowLevelController._safety_fault,
diagnose_startup_readiness, the stage / control rules of the constructor) and
g1_imitation/core/r5_unitree_sdk2_transport.py (validate_release_mode_safety) (git 97c45ce + working tree
2026-11-11). Changes: the state monitors are a pure function over a SafetyLimits value (built from
configs/wbc_controller.json + the robot spec) instead of controller methods; joint names come from the robot spec;
NEW hard stage rules that configuration cannot relax (check_stage_rules): pd_reference never on the ground,
release mode never on the ground, a whole-body RL policy never engaged in stage "hang"; NEW first monitor
state_malformed (wrong shapes, non-numeric arrays, mode_machine not an integer, buttons not a set; the old code
raised); NEW monitor telemetry_nonfinite (a present motor_temp_c / tau_est entry that is NaN or inf, checked only
while its monitor is enabled; the old >= / > comparisons let NaN pass silently); NaN-safe comparisons in the startup
pose and speed gates and the release-mode guard (a NaN joint, speed or tilt now fails; the old comparisons let NaN
pass). Check order, thresholds and messages otherwise unchanged.

Safety monitors of the whole-body controller (重构方案 §5.3 watchdogs / EMERGENCY_DAMPING triggers).
Input   contracts.messages.RobotState (q / dq rad, rad/s SDK order; pelvis IMU quaternion [w, x, y, z], Z up, yaw
        origin arbitrary; gyro rad/s body frame; optional tau_est N m, motor_temp_c deg C, motor_error bitmask;
        pressed remote buttons), the stage, configs/wbc_controller.json.
Output  state_fault(state, limits) -> None or the first fault in this order: state_malformed, state_nonfinite,
        tilt_exceeded, joint_outside_limits, joint_speed_exceeded, motor_driver_fault (non-zero or NaN error word),
        telemetry_nonfinite, motor_overtemp, motor_overtorque, remote_damping_combo. Absent telemetry is None and not
        checked; present telemetry must be finite (a producer without a measurement passes None, not NaN).
        diagnose_startup_readiness -> (fault | None, RampPlan, detail): startup_pose_unsafe (a joint not within
        max_initial_stance_deviation_rad of the stance, or its max_initial_stance_deviation_rad_per_joint entry, NaN included), startup_motion_unsafe (max |dq| not <=
        max_initial_speed_rad_s), startup_self_collision_risk (ramp path, MuJoCo); detail is JSON-safe (None for a
        non-finite number). validate_release_mode_safety raises RuntimeError when releasing the high-level motion
        service would be unsafe.
Stages  dry_run (the runner publishes nothing), zero_gain (kp = kd = 0), hang (gantry, feet off the ground), ground.
        Hard rules (encoded lessons of 2026-11-11, G1真机运行命令.md / g1_teleop/reports/2026-11-11-sonic-reference-smoothing.md):
        - pd_reference (reference joints straight to PD, no balance) only in dry_run / zero_gain and the gantry
          stages of safety.pd_reference_stages; never "ground".
        - releasing the high-level motion service (robot goes limp) only in safety.release_mode_allowed_stages;
          never "ground".
        - a whole-body RL policy is engaged (CLUTCH / TRACK) only in safety.policy_engage_stages; never "hang": on the
          real gantry with the feet off the ground SONIC self-oscillated at 3.8 Hz (ankle pitch speed RMS 3-3.8
          rad/s, torque peak 77 N m); the policy may hold the STANCE there, it may not follow a reference.
Units   rad, rad/s, deg (tilt), N m, deg C. Time base: none here (freshness is checked by the controller).
Failure behaviour: invalid stage / control / configuration raises ValueError at construction; faults are returned,
        never raised, so the controller can latch DAMPING (state_shape_ok / state_fault never raise, whatever the
        RobotState holds).
Verification: g1_teleop/tests/test_wbc_core_controller.py (every monitor triggers DAMPING),
        test_wbc_core_config.py (stage rules, release-mode guard), test_wbc_core_ramp_collision.py (startup gate),
        test_wbc_core_review_fixes.py (malformed state fields, unknown telemetry, non-finite startup input).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numbers

import numpy as np
from scipy.spatial.transform import Rotation

from .ramp import RampPlan, build_ramp_plan

STAGES = ("dry_run", "zero_gain", "hang", "ground")
POWERED_STAGES = ("hang", "ground")
UNPOWERED_STAGES = ("dry_run", "zero_gain")
CONTROLS = ("policy", "pd_reference")
STATE_FAULTS = ("state_malformed", "state_nonfinite", "tilt_exceeded", "joint_outside_limits", "joint_speed_exceeded",
                "motor_driver_fault", "telemetry_nonfinite", "motor_overtemp", "motor_overtorque",
                "remote_damping_combo")
# Stages a rule may never include, whatever the configuration says (see the module docstring).
FORBIDDEN_STAGES = {"pd_reference_stages": ("ground",), "release_mode_allowed_stages": ("ground",),
                    "policy_engage_stages": ("hang",)}


def tilt_deg(quat_wxyz: np.ndarray) -> float:
    """Angle between body Z and world Z (deg); +inf for a non-finite or zero quaternion."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    n = w * w + x * x + y * y + z * z
    if not np.isfinite(n) or n < 1e-9:
        return float("inf")
    zz = 1.0 - 2.0 * (x * x + y * y) / n
    return float(np.degrees(np.arccos(np.clip(zz, -1.0, 1.0))))


def quat_usable(quat_wxyz: np.ndarray) -> bool:
    q = np.asarray(quat_wxyz, dtype=np.float64)
    return bool(q.shape == (4,) and np.all(np.isfinite(q)) and float(np.dot(q, q)) > 1e-9)


def heading_yaw(quat_wxyz: np.ndarray) -> float:
    """Heading of body +X projected on the floor, from world +X towards +Y (rad). ValueError on a zero quaternion."""
    r = Rotation.from_quat(np.asarray(quat_wxyz, np.float64)[[1, 2, 3, 0]])
    f = r.apply([1.0, 0.0, 0.0])
    return float(np.arctan2(f[1], f[0]))


# ---- stage rules ----------------------------------------------------------------------------------------------------
def check_stage_rules(safety_cfg: dict) -> None:
    """Reject a configuration that lists a forbidden stage in a rule (ValueError)."""
    for key, forbidden in FORBIDDEN_STAGES.items():
        stages = list(safety_cfg.get(key, ()))
        unknown = [s for s in stages if s not in STAGES]
        if unknown:
            raise ValueError(f"safety.{key} has unknown stages {unknown}")
        bad = [s for s in stages if s in forbidden]
        if bad:
            raise ValueError(f"safety.{key} must never include {bad} (lesson of the 2026-11-11 real-robot runs)")


def check_stage_control(stage: str, control: str, safety_cfg: dict) -> None:
    """Constructor-time check of a (stage, control) pair (ValueError)."""
    if stage not in STAGES or control not in CONTROLS:
        raise ValueError(f"stage {stage!r} / control {control!r} not in {STAGES} / {CONTROLS}")
    check_stage_rules(safety_cfg)
    if control == "pd_reference" and stage not in ("dry_run", "zero_gain", *safety_cfg["pd_reference_stages"]):
        raise ValueError(f"pd_reference has no balance and is not allowed in stage {stage!r}")


def policy_engage_allowed(stage: str, control: str, safety_cfg: dict) -> bool:
    """May the operator engage (CLUTCH -> TRACK) in this stage? pd_reference: wherever it may run at all; a
    whole-body RL policy: only in safety.policy_engage_stages (never 'hang')."""
    check_stage_rules(safety_cfg)
    if control == "pd_reference":
        return True
    return stage in tuple(safety_cfg.get("policy_engage_stages", ("dry_run", "zero_gain", "ground")))


def validate_release_mode_safety(stage: str, state, safety_cfg: dict) -> None:
    """Guard releasing the high-level motion service (the robot goes limp): never on the ground or while moving."""
    check_stage_rules(safety_cfg)
    allowed = tuple(safety_cfg.get("release_mode_allowed_stages", ("dry_run", "zero_gain", "hang")))
    if stage not in allowed:
        raise RuntimeError(
            f"--release-mode is forbidden in stage {stage!r} (allowed only in {allowed} with gantry support; "
            "releasing high-level mode on the ground makes the robot collapse immediately)."
        )
    if state is None:
        raise RuntimeError("Cannot release high-level mode before receiving a valid LowState telemetry frame.")
    max_spd = float(safety_cfg.get("release_mode_max_speed_rad_s", 1.0))
    cur_spd = float(np.max(np.abs(state.dq)))
    if not cur_spd <= max_spd:
        raise RuntimeError(
            f"Refusing --release-mode while robot joints are moving (max|dq|={cur_spd:.3f} > {max_spd:.3f} rad/s)."
        )
    tilt_cfg = safety_cfg.get("max_tilt_deg", {})
    max_tilt = float(tilt_cfg.get(stage, tilt_cfg.get("zero_gain", 90.0)))
    cur_tilt = tilt_deg(state.quat_wxyz)
    if not cur_tilt <= max_tilt:
        raise RuntimeError(
            f"Refusing --release-mode at excessive body tilt ({cur_tilt:.1f} deg > {max_tilt:.1f} deg for stage {stage!r})."
        )


# ---- state monitors -------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SafetyLimits:
    max_tilt_deg: float
    lower: np.ndarray
    upper: np.ndarray
    joint_limit_margin_rad: float
    max_joint_speed_rad_s: float
    max_tracking_error_rad: float
    max_motor_temp_c: float | None
    max_torque_nm: np.ndarray | None
    check_motor_error: bool
    damping_combo: frozenset
    joint_limit_margin_per_joint: np.ndarray | None = None

    def effective_joint_limit_margin(self) -> np.ndarray | float:
        """Per-joint margin vector when unpowered droop overrides apply, else uniform scalar margin."""
        return self.joint_limit_margin_rad if self.joint_limit_margin_per_joint is None else self.joint_limit_margin_per_joint

    @classmethod
    def from_config(cls, cfg: dict, spec, stage: str) -> "SafetyLimits":
        safety = cfg["safety"]
        tilt_cfg = safety["max_tilt_deg"]
        torque_ratio = safety.get("max_torque_ratio")
        temp = safety.get("max_motor_temp_c")
        base_margin = float(safety["joint_limit_margin_rad"])
        if not (math.isfinite(base_margin) and base_margin >= 0.0):
            raise ValueError(f"safety.joint_limit_margin_rad must be finite >= 0, got {base_margin!r}")

        per_joint_margin: np.ndarray | None = None
        raw_per_joint = safety.get("unpowered_joint_limit_margin_rad_per_joint")
        if raw_per_joint is not None:
            if not isinstance(raw_per_joint, dict):
                raise ValueError("safety.unpowered_joint_limit_margin_rad_per_joint must be a mapping")
            name_to_idx = {n: i for i, n in enumerate(spec.joint_names)}
            vec = np.full(len(spec.joint_names), base_margin, dtype=np.float64)
            for jname, raw_val in raw_per_joint.items():
                if jname not in name_to_idx:
                    raise ValueError(f"unknown joint {jname!r} in safety.unpowered_joint_limit_margin_rad_per_joint")
                val = float(raw_val)
                if not (math.isfinite(val) and val >= base_margin):
                    raise ValueError(
                        f"safety.unpowered_joint_limit_margin_rad_per_joint[{jname!r}]={raw_val!r} must be >= {base_margin}"
                    )
                vec[name_to_idx[jname]] = val
            if stage in UNPOWERED_STAGES and raw_per_joint:
                per_joint_margin = vec

        return cls(
            max_tilt_deg=float(tilt_cfg.get(stage, tilt_cfg["zero_gain"])),
            lower=np.asarray(spec.lower, np.float64).copy(), upper=np.asarray(spec.upper, np.float64).copy(),
            joint_limit_margin_rad=base_margin,
            max_joint_speed_rad_s=float(safety["max_joint_speed_rad_s"]),
            max_tracking_error_rad=float(safety["max_tracking_error_rad"]),
            max_motor_temp_c=None if temp is None else float(temp),
            max_torque_nm=None if torque_ratio is None else np.asarray(spec.torque_limit, np.float64) * float(torque_ratio),
            check_motor_error=bool(safety.get("check_motor_error", True)),
            damping_combo=frozenset(cfg["remote"]["damping_combo"]),
            joint_limit_margin_per_joint=per_joint_margin,
        )


def as_real(x) -> float | None:
    """float(x) for a real scalar (Python / NumPy int or float, or a 0-d numeric array; bool excluded), else None.
    NaN and inf are returned unchanged: the caller decides what a non-finite value means."""
    if isinstance(x, np.ndarray):
        if x.shape != () or x.dtype.kind not in "iuf":
            return None
        x = x.item()
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        return None
    return float(x)


def as_integer(x) -> int | None:
    """int(x) for an integer scalar or an integer-valued finite real (bool excluded), else None."""
    if isinstance(x, np.ndarray):
        if x.shape != () or x.dtype.kind not in "iuf":
            return None
        x = x.item()
    if isinstance(x, bool):
        return None
    if isinstance(x, numbers.Integral):
        return int(x)
    v = as_real(x)
    return int(v) if v is not None and math.isfinite(v) and v.is_integer() else None


def _numeric(x, shape: tuple[int, ...]) -> bool:
    """x is a numeric (bool / int / float) array of this shape. Never raises (ragged input is not numeric)."""
    try:
        a = np.asarray(x)
    except (TypeError, ValueError):
        return False
    return a.shape == shape and a.dtype.kind in "biuf"


def state_shape_ok(s, n: int) -> bool:
    """Well-formed RobotState: numeric q, dq (n,), quaternion (4,), gyro (3,), optional numeric telemetry (n,) or None,
    integer mode_machine, buttons a (frozen) set. Never raises (a missing attribute is malformed too)."""
    try:
        arrays = (_numeric(s.q, (n,)) and _numeric(s.dq, (n,)) and _numeric(s.quat_wxyz, (4,))
                  and _numeric(s.gyro_body, (3,))
                  and all(getattr(s, k) is None or _numeric(getattr(s, k), (n,))
                          for k in ("tau_est", "motor_temp_c", "motor_error")))
        return bool(arrays and as_integer(s.mode_machine) is not None and isinstance(s.buttons, (set, frozenset)))
    except AttributeError:
        return False


def state_fault(s, lim: SafetyLimits) -> str | None:
    """First failing monitor (order of STATE_FAULTS) or None. Never raises."""
    if not state_shape_ok(s, lim.lower.shape[0]):
        return "state_malformed"
    q, dq = np.asarray(s.q, np.float64), np.asarray(s.dq, np.float64)
    quat, gyro = np.asarray(s.quat_wxyz, np.float64), np.asarray(s.gyro_body, np.float64)
    if not (np.isfinite(q).all() and np.isfinite(dq).all() and np.isfinite(quat).all() and np.isfinite(gyro).all()):
        return "state_nonfinite"
    if tilt_deg(quat) > lim.max_tilt_deg:
        return "tilt_exceeded"
    m = lim.effective_joint_limit_margin()
    if np.any(q < lim.lower - m) or np.any(q > lim.upper + m):
        return "joint_outside_limits"
    if np.any(np.abs(dq) > lim.max_joint_speed_rad_s):
        return "joint_speed_exceeded"
    if lim.check_motor_error and s.motor_error is not None and np.any(np.asarray(s.motor_error, np.float64) != 0):
        return "motor_driver_fault"                                  # NaN != 0: an unreadable error word fails too
    # telemetry a monitor uses must be known: NaN >= limit is False, so a NaN reading would pass silently
    temp = None if lim.max_motor_temp_c is None or s.motor_temp_c is None else np.asarray(s.motor_temp_c, np.float64)
    tau = None if lim.max_torque_nm is None or s.tau_est is None else np.asarray(s.tau_est, np.float64)
    if (temp is not None and not np.isfinite(temp).all()) or (tau is not None and not np.isfinite(tau).all()):
        return "telemetry_nonfinite"
    if temp is not None and np.any(temp >= lim.max_motor_temp_c):
        return "motor_overtemp"
    if tau is not None and np.any(np.abs(tau) > lim.max_torque_nm):
        return "motor_overtorque"
    if lim.damping_combo and lim.damping_combo <= s.buttons:
        return "remote_damping_combo"
    return None


def state_fault_detail(
    s,
    lim: SafetyLimits,
    joint_names: tuple[str, ...] | list[str],
) -> dict | None:
    """JSON-safe per-joint diagnostic payload for the active ``state_fault(s, lim)`` (or None). Never raises."""
    try:
        fault = state_fault(s, lim)
        if fault is None or fault in ("state_malformed", "state_nonfinite", "remote_damping_combo"):
            return None
        names = tuple(str(n) for n in joint_names)
        if fault == "tilt_exceeded":
            return {
                "tilt_deg": _json_num(tilt_deg(np.asarray(s.quat_wxyz, np.float64)), 2),
                "max_tilt_deg": _json_num(lim.max_tilt_deg, 2),
            }
        if fault == "joint_outside_limits":
            q = np.asarray(s.q, np.float64)
            m = lim.effective_joint_limit_margin()
            lo, hi = lim.lower - m, lim.upper + m
            over = np.maximum(lo - q, q - hi)
            idxs = [int(i) for i in np.flatnonzero(over > 0.0)]
            if not idxs:
                return None
            w = max(idxs, key=lambda i: float(over[i]))
            return {
                "worst_joint": names[w] if w < len(names) else str(w),
                "worst_excess_rad": _json_num(over[w], 4),
                "violations_rad": {
                    (names[i] if i < len(names) else str(i)): [_json_num(q[i], 4), _json_num(lo[i], 4), _json_num(hi[i], 4)]
                    for i in idxs
                },
            }
        if fault == "joint_speed_exceeded":
            dq = np.asarray(s.dq, np.float64)
            adq = np.abs(dq)
            idxs = [int(i) for i in np.flatnonzero(adq > lim.max_joint_speed_rad_s)]
            if not idxs:
                return None
            w = max(idxs, key=lambda i: float(adq[i]))
            return {
                "worst_joint": names[w] if w < len(names) else str(w),
                "worst_abs_dq_rad_s": _json_num(adq[w], 3),
                "max_joint_speed_rad_s": _json_num(lim.max_joint_speed_rad_s, 3),
                "violations_rad_s": {
                    (names[i] if i < len(names) else str(i)): _json_num(dq[i], 3) for i in idxs
                },
            }
        if fault == "motor_driver_fault" and s.motor_error is not None:
            err = np.asarray(s.motor_error, np.float64)
            idxs = [int(i) for i in range(err.size) if not (math.isfinite(float(err[i])) and float(err[i]) == 0.0)]
            return {
                "fault_joints": {
                    (names[i] if i < len(names) else str(i)): _json_num(err[i], 0) for i in idxs
                }
            }
        if fault == "telemetry_nonfinite":
            bad_temp = (
                [] if lim.max_motor_temp_c is None or s.motor_temp_c is None
                else [names[int(i)] for i in np.flatnonzero(~np.isfinite(np.asarray(s.motor_temp_c, np.float64))) if int(i) < len(names)]
            )
            bad_tau = (
                [] if lim.max_torque_nm is None or s.tau_est is None
                else [names[int(i)] for i in np.flatnonzero(~np.isfinite(np.asarray(s.tau_est, np.float64))) if int(i) < len(names)]
            )
            return {"nonfinite_temp_joints": bad_temp, "nonfinite_tau_joints": bad_tau}
        if fault == "motor_overtemp" and s.motor_temp_c is not None and lim.max_motor_temp_c is not None:
            temp = np.asarray(s.motor_temp_c, np.float64)
            idxs = [int(i) for i in np.flatnonzero(temp >= lim.max_motor_temp_c)]
            if not idxs:
                return None
            w = max(idxs, key=lambda i: float(temp[i]))
            return {
                "worst_joint": names[w] if w < len(names) else str(w),
                "worst_temp_c": _json_num(temp[w], 1),
                "max_motor_temp_c": _json_num(lim.max_motor_temp_c, 1),
                "violations_c": {(names[i] if i < len(names) else str(i)): _json_num(temp[i], 1) for i in idxs},
            }
        if fault == "motor_overtorque" and s.tau_est is not None and lim.max_torque_nm is not None:
            tau = np.asarray(s.tau_est, np.float64)
            atau = np.abs(tau)
            idxs = [int(i) for i in np.flatnonzero(atau > lim.max_torque_nm)]
            if not idxs:
                return None
            ratios = atau / np.maximum(lim.max_torque_nm, 1e-9)
            w = max(idxs, key=lambda i: float(ratios[i]))
            return {
                "worst_joint": names[w] if w < len(names) else str(w),
                "worst_abs_tau_nm": _json_num(atau[w], 3),
                "limit_nm": _json_num(lim.max_torque_nm[w], 3),
                "worst_ratio": _json_num(ratios[w], 3),
                "violations_nm": {
                    (names[i] if i < len(names) else str(i)): [_json_num(tau[i], 3), _json_num(lim.max_torque_nm[i], 3)]
                    for i in idxs
                },
            }
    except Exception:  # noqa: BLE001 - diagnostic helper must never interfere with DAMPING latch
        return None
    return None


# ---- pre-power gate -------------------------------------------------------------------------------------------------
def _json_num(x, digits: int) -> float | None:
    """Rounded float, or None for NaN / inf (keeps the event log strict JSON)."""
    v = float(x)
    return round(v, digits) if math.isfinite(v) else None


def diagnose_startup_readiness(q: np.ndarray, dq: np.ndarray, stance_q: np.ndarray, lower: np.ndarray,
                               upper: np.ndarray, startup_cfg: dict, *, joint_names: tuple[str, ...],
                               check_collision: bool = True,
                               collision_checker=None) -> tuple[str | None, RampPlan, dict]:
    """Pre-power joint deviation, joint speed and two-stage ramp self-collision clearance (see module docstring).
    A non-finite joint fails the pose gate and a non-finite speed the speed gate; the collision check is skipped for
    non-finite input (the gate has already failed and a NaN pose has no meaningful contacts)."""
    q_arr = np.asarray(q, np.float64)
    dq_arr = np.asarray(dq, np.float64)
    stance_q = np.asarray(stance_q, np.float64)
    dev = np.abs(q_arr - stance_q)
    max_dev_lim = float(startup_cfg.get("max_initial_stance_deviation_rad", 1.50))
    dev_lim = np.full(len(joint_names), max_dev_lim, dtype=np.float64)
    for name, lim in (startup_cfg.get("max_initial_stance_deviation_rad_per_joint") or {}).items():
        if name == "notes":
            continue
        if name not in joint_names:
            raise ValueError(f"startup.max_initial_stance_deviation_rad_per_joint: unknown joint {name!r}")
        v = float(lim)
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"startup.max_initial_stance_deviation_rad_per_joint[{name!r}] must be positive finite")
        dev_lim[tuple(joint_names).index(name)] = v
    max_spd_lim = float(startup_cfg.get("max_initial_speed_rad_s", 1.0))
    bad_joints = [
        {"index": int(i), "joint": joint_names[i], "q_rad": _json_num(q_arr[i], 4),
         "q_deg": _json_num(np.degrees(q_arr[i]), 1), "stance_rad": _json_num(stance_q[i], 4),
         "deviation_rad": _json_num(dev[i], 4), "limit_rad": _json_num(dev_lim[i], 4)}
        for i in range(len(joint_names)) if not dev[i] <= dev_lim[i]           # NaN fails the gate
    ]
    finite_input = bool(np.all(np.isfinite(q_arr)) and np.all(np.isfinite(dq_arr)))
    plan = build_ramp_plan(q_arr, stance_q, lower, upper, startup_cfg, joint_names=joint_names)
    col_report = None
    col_ok = True
    if check_collision and finite_input and bool(startup_cfg.get("check_ramp_self_collision", True)):
        if collision_checker is None:
            from .self_collision import G1SelfCollisionChecker
            collision_checker = G1SelfCollisionChecker.shared(
                startup_cfg.get("self_collision_mjcf_asset", "g1_mjcf_sonic_scene43"))
        col_ok, col_report = collision_checker.verify_ramp_plan(
            plan,
            max_initial_penetration_m=float(startup_cfg.get("max_initial_penetration_m", 0.020)),
            max_new_penetration_m=float(startup_cfg.get("max_ramp_new_penetration_m", 0.003)),
            max_worsening_m=float(startup_cfg.get("max_ramp_worsening_m", 0.001)),
        )
    max_spd = float(np.max(np.abs(dq_arr)))
    fault = None
    if bad_joints:
        fault = "startup_pose_unsafe"
    elif not max_spd <= max_spd_lim:
        fault = "startup_motion_unsafe"
    elif not col_ok:
        fault = "startup_self_collision_risk"
    detail = {
        "max_stance_deviation_rad": _json_num(np.max(dev), 4),
        "max_initial_speed_rad_s": _json_num(max_spd, 4),
        "joints_exceeding_deviation_gate": bad_joints,
        "ramp_two_stage": plan.two_stage,
        "ramp_stage1_s": round(plan.stage1_s, 3),
        "ramp_total_s": round(plan.total_s, 3),
        "ramp_collision": col_report,
    }
    return fault, plan, detail
