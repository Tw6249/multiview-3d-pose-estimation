"""Automated multi-stage collision-free gantry joint homing for Unitree G1 EDU 29-DoF.

Solves the manual limb-straightening ("手掰") bottleneck on G1 by imitating Roban 2.2's powered ready-pose workflow:
from any unpowered / curled / twisted hanging pose on the gantry (within mechanical limits + passive unloaded ankle
droop), verifies a multi-stage C1 cosine homing trajectory with MuJoCo G1SelfCollisionChecker before sending any
torque, softly ramps PD gains up, homes all 29 joints smoothly to `default_stance`, and holds `HOLD_STANCE` so the
operator can lower both feet onto the ground cleanly before transitioning to ground control.

Contract
--------
Inputs:
  q0 (29,), dq0 (29,) measured joints (rad, rad/s, SDK order); RobotSpec; configs/g1_homing.json; RobotState at 500 Hz.
Outputs:
  MultiStagePlan (waypoints, durations_s, labels, candidate_name) and MotorCommand per 500 Hz tick in phases:
  WAIT_STATE -> HOMING -> HOLD_STANCE -> SOFT_STOP -> DAMPING.
Units / Frame / Time base:
  rad, rad/s, N m, deg C, s; SDK 29-DoF joint order; host CLOCK_MONOTONIC seconds.
Failure behaviour:
  Gantry-only (never for balance on ground; never engages RL policy). Any non-finite state, excessive tilt (> 25 deg),
  motor driver fault, overtemp, overtorque, remote L2+B, stale LowState, excessive initial speed, or failed MuJoCo
  self-collision check across all clearance candidates fails closed (refuses power-up or latches DAMPING immediately).
Verification:
  g1_teleop/tests/test_g1_homing.py (all 7 real recorded G1 refused hanging poses of 2026-11-16/17/18 + adversarial
  poses in MuJoCo G1SelfCollisionChecker, peak speed bounds, ankle-droop recovery, and full controller state machine).
  NOT YET VERIFIED ON PHYSICAL G1 HARDWARE.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
from typing import Any

import numpy as np

from ..config import load_config
from ..contracts.messages import MotorCommand, RobotState
from ..contracts.robot_spec import RobotSpec, load_robot_spec
from .reference_guard import cosine_smooth
from .safety import SafetyLimits, as_integer, as_real, state_fault, state_fault_detail

HOMING_CONFIG_NAME = "g1_homing"
HOMING_PHASES = ("WAIT_STATE", "HOMING", "HOLD_STANCE", "SOFT_STOP", "DAMPING")
_F32_MAX = float(np.finfo(np.float32).max)

_HOMING_JOINT_ROLES = {
    "left_hip_pitch": "left_hip_pitch_joint",
    "left_hip_roll": "left_hip_roll_joint",
    "left_hip_yaw": "left_hip_yaw_joint",
    "left_knee": "left_knee_joint",
    "right_hip_pitch": "right_hip_pitch_joint",
    "right_hip_roll": "right_hip_roll_joint",
    "right_hip_yaw": "right_hip_yaw_joint",
    "right_knee": "right_knee_joint",
    "waist_yaw": "waist_yaw_joint",
    "left_shoulder_pitch": "left_shoulder_pitch_joint",
    "left_shoulder_roll": "left_shoulder_roll_joint",
    "left_shoulder_yaw": "left_shoulder_yaw_joint",
    "left_elbow": "left_elbow_joint",
    "left_wrist_pitch": "left_wrist_pitch_joint",
    "left_wrist_yaw": "left_wrist_yaw_joint",
    "right_shoulder_pitch": "right_shoulder_pitch_joint",
    "right_shoulder_roll": "right_shoulder_roll_joint",
    "right_shoulder_yaw": "right_shoulder_yaw_joint",
    "right_elbow": "right_elbow_joint",
    "right_wrist_pitch": "right_wrist_pitch_joint",
    "right_wrist_yaw": "right_wrist_yaw_joint",
}


def load_homing_config(name: str = HOMING_CONFIG_NAME) -> dict:
    return load_config(name)


def resolve_homing_gains(cfg: dict, spec: RobotSpec) -> tuple[np.ndarray, np.ndarray]:
    """Build per-joint (kp, kd) vectors (29,) in SDK order from configs/g1_homing.json::gains."""
    g = cfg["gains"]
    kp = np.zeros(spec.n, dtype=np.float64)
    kd = np.zeros(spec.n, dtype=np.float64)
    for grp, val in (g.get("kp_by_group") or {}).items():
        if grp not in spec.groups:
            raise ValueError(f"g1_homing.gains.kp_by_group: unknown group {grp!r}")
        kp[spec.group_indices(grp)] = float(val)
    for grp, val in (g.get("kd_by_group") or {}).items():
        if grp not in spec.groups:
            raise ValueError(f"g1_homing.gains.kd_by_group: unknown group {grp!r}")
        kd[spec.group_indices(grp)] = float(val)
    for jname, val in (g.get("per_joint_kp") or {}).items():
        kp[spec.index(jname)] = float(val)
    for jname, val in (g.get("per_joint_kd") or {}).items():
        kd[spec.index(jname)] = float(val)
    if not (np.all(np.isfinite(kp)) and np.all(np.isfinite(kd))) or np.any(kp < 0.0) or np.any(kd < 0.0):
        raise ValueError("g1_homing gains must be finite and non-negative")
    return kp, kd


def _passive_droop_margin_vec(cfg: dict, spec: RobotSpec) -> np.ndarray:
    base = float(cfg["safety"].get("joint_limit_margin_rad", 0.10))
    vec = np.full(spec.n, base, dtype=np.float64)
    for jname, val in (cfg["safety"].get("homing_passive_droop_margin_rad_per_joint") or {}).items():
        v = float(val)
        if not (math.isfinite(v) and v >= base):
            raise ValueError(f"homing_passive_droop_margin_rad_per_joint[{jname!r}] must be >= {base}")
        vec[spec.index(jname)] = v
    return vec


def build_homing_safety_limits(cfg: dict, spec: RobotSpec, *, allow_passive_droop: bool) -> SafetyLimits:
    """Build SafetyLimits for G1HomingController (passive ankle droop allowed only during WAIT_STATE / HOMING)."""
    s = cfg["safety"]
    base_margin = float(s.get("joint_limit_margin_rad", 0.10))
    per_joint_margin = _passive_droop_margin_vec(cfg, spec) if allow_passive_droop else None
    torque_ratio = s.get("max_torque_ratio")
    max_tau = None if torque_ratio is None else spec.torque_limit * float(torque_ratio)
    temp = s.get("max_motor_temp_c")
    return SafetyLimits(
        max_tilt_deg=float(s.get("max_tilt_deg", 25.0)),
        lower=spec.lower.copy(),
        upper=spec.upper.copy(),
        joint_limit_margin_rad=base_margin,
        joint_limit_margin_per_joint=per_joint_margin,
        max_joint_speed_rad_s=float(s.get("max_joint_speed_rad_s", 10.0)),
        max_tracking_error_rad=float(s.get("max_tracking_error_rad", 1.5)),
        max_motor_temp_c=None if temp is None else float(temp),
        max_torque_nm=max_tau,
        check_motor_error=bool(s.get("check_motor_error", True)),
        damping_combo=frozenset(s.get("damping_combo", ("L2", "B"))),
    )


@dataclass(frozen=True)
class MultiStagePlan:
    """N-stage C1-smooth cosine trajectory with zero joint velocity at every waypoint."""

    waypoints: tuple[np.ndarray, ...]
    durations_s: tuple[float, ...]
    labels: tuple[str, ...]
    candidate_name: str = "standard"

    def __post_init__(self) -> None:
        if len(self.waypoints) < 2:
            raise ValueError("MultiStagePlan requires at least 2 waypoints")
        if len(self.durations_s) != len(self.waypoints) - 1:
            raise ValueError("durations_s must have len(waypoints) - 1 entries")
        if len(self.labels) != len(self.durations_s):
            raise ValueError("labels must match durations_s length")
        if any(not (math.isfinite(float(d)) and float(d) > 0.0) for d in self.durations_s):
            raise ValueError("all segment durations must be finite > 0")

    @property
    def q0(self) -> np.ndarray:
        return self.waypoints[0]

    @property
    def q_stance(self) -> np.ndarray:
        return self.waypoints[-1]

    @property
    def total_s(self) -> float:
        return float(sum(self.durations_s))

    @property
    def n_stages(self) -> int:
        return len(self.durations_s)

    def sample_normalized(self, u: float) -> np.ndarray:
        x = float(np.clip(u, 0.0, 1.0))
        return self.evaluate(x * self.total_s)[0]

    def evaluate(self, elapsed_s: float) -> tuple[np.ndarray, bool]:
        t = float(max(0.0, elapsed_s))
        if t >= self.total_s:
            return self.waypoints[-1].copy(), True
        acc = 0.0
        for idx, dur in enumerate(self.durations_s):
            if t < acc + dur or idx == len(self.durations_s) - 1:
                s = cosine_smooth((t - acc) / max(dur, 1e-6))
                q = (1.0 - s) * self.waypoints[idx] + s * self.waypoints[idx + 1]
                return q, False
            acc += dur
        return self.waypoints[-1].copy(), True

    def peak_speed_rad_s(self) -> float:
        """Analytic peak joint speed across all cosine segments: pi/2 * max|dq| / dur."""
        worst = 0.0
        for i, dur in enumerate(self.durations_s):
            d = float(np.max(np.abs(self.waypoints[i + 1] - self.waypoints[i])))
            worst = max(worst, 0.5 * math.pi * d / float(dur))
        return worst

    def describe(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate_name,
            "n_stages": self.n_stages,
            "labels": list(self.labels),
            "durations_s": [round(float(d), 3) for d in self.durations_s],
            "total_s": round(self.total_s, 3),
            "peak_speed_rad_s": round(self.peak_speed_rad_s(), 4),
        }


def _resolve_indices(joint_names: tuple[str, ...]) -> dict[str, int]:
    name_to_idx = {n: i for i, n in enumerate(joint_names)}
    missing = [v for v in _HOMING_JOINT_ROLES.values() if v not in name_to_idx]
    if missing:
        raise ValueError(f"G1 homing planner missing required joints: {missing[:4]}")
    return {role: name_to_idx[jname] for role, jname in _HOMING_JOINT_ROLES.items()}


def _build_candidate_plan(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    idx: dict[str, int],
    planner_cfg: dict,
    cand: dict,
) -> MultiStagePlan:
    arm_thr = float(planner_cfg.get("arm_adducted_threshold_rad", 0.35))
    hip_thr = float(planner_cfg.get("hip_adducted_threshold_rad", 0.15))
    hip_yaw_thr = float(planner_cfg.get("hip_yaw_twisted_threshold_rad", 0.40))
    knee_thr = float(planner_cfg.get("knee_folded_threshold_rad", 0.90))
    arm_yaw_thr = float(planner_cfg.get("arm_yaw_twisted_threshold_rad", 0.60))
    arm_pitch_thr = float(planner_cfg.get("arm_pitch_extreme_threshold_rad", 1.00))
    max_spd = max(float(planner_cfg.get("max_homing_joint_speed_rad_s", 0.40)), 0.05)
    stage_min = max(float(planner_cfg.get("stage_min_s", 0.8)), 0.2)
    base_stage_s = max(float(planner_cfg.get("base_stage_s", 2.0)), stage_min)

    arm_clear = float(cand.get("arm_clear_rad", 0.55))
    hip_clear = float(cand.get("hip_clear_rad", 0.22))
    overhead_clear = float(cand.get("overhead_arm_clear_rad", max(arm_clear, 0.85)))
    unbend_elbow_first = bool(cand.get("unbend_elbow_first", False))
    elbow_clear = float(cand.get("elbow_clear_rad", 0.35))
    legs_before_arms = bool(cand.get("separate_legs_before_arms", False))

    lr, rr = idx["left_shoulder_roll"], idx["right_shoulder_roll"]
    lp, rp = idx["left_shoulder_pitch"], idx["right_shoulder_pitch"]
    ly, ry = idx["left_shoulder_yaw"], idx["right_shoulder_yaw"]
    le, re = idx["left_elbow"], idx["right_elbow"]
    lwp, lwy = idx["left_wrist_pitch"], idx["left_wrist_yaw"]
    rwp, rwy = idx["right_wrist_pitch"], idx["right_wrist_yaw"]
    lhr, rhr = idx["left_hip_roll"], idx["right_hip_roll"]
    lhy, rhy = idx["left_hip_yaw"], idx["right_hip_yaw"]
    lkn, rkn = idx["left_knee"], idx["right_knee"]
    wy = idx["waist_yaw"]

    l_arm_extreme = abs(float(q_start[lp])) > arm_pitch_thr
    r_arm_extreme = abs(float(q_start[rp])) > arm_pitch_thr
    l_arm_twisted = (
        abs(float(q_start[ly])) > arm_yaw_thr
        or abs(float(q_start[lwp])) > arm_yaw_thr
        or abs(float(q_start[lwy])) > arm_yaw_thr
        or l_arm_extreme
        or abs(float(q_start[le] - q_goal[le])) > 0.75
    )
    r_arm_twisted = (
        abs(float(q_start[ry])) > arm_yaw_thr
        or abs(float(q_start[rwp])) > arm_yaw_thr
        or abs(float(q_start[rwy])) > arm_yaw_thr
        or r_arm_extreme
        or abs(float(q_start[re] - q_goal[re])) > 0.75
    )

    l_arm_target = overhead_clear if l_arm_extreme else arm_clear
    r_arm_target = overhead_clear if r_arm_extreme else arm_clear
    need_l_arm = (float(q_start[lr]) < arm_thr) or (l_arm_twisted and float(q_start[lr]) < l_arm_target) or l_arm_extreme
    need_r_arm = (float(q_start[rr]) > -arm_thr) or (r_arm_twisted and float(q_start[rr]) > -r_arm_target) or r_arm_extreme

    legs_active = (
        float(q_start[lhr]) < hip_thr
        or float(q_start[rhr]) > -hip_thr
        or abs(float(q_start[lhy])) > hip_yaw_thr
        or abs(float(q_start[rhy])) > hip_yaw_thr
        or float(q_start[lkn]) > knee_thr
        or float(q_start[rkn]) > knee_thr
        or abs(float(q_start[wy])) > 0.8
    )

    raw_pts: list[tuple[str, np.ndarray]] = [("start", q_start.copy())]
    cur = q_start.copy()

    # If already very close to stance (e.g. re-home after minor bump), home directly without flaring limbs out.
    if float(np.max(np.abs(q_goal - q_start))) <= 0.15:
        dur = float(max(stage_min, 0.5 * math.pi * float(np.max(np.abs(q_goal - q_start))) / max_spd))
        return MultiStagePlan(
            waypoints=(q_start.copy(), q_goal.copy()),
            durations_s=(dur,),
            labels=("align_stance",),
            candidate_name=str(cand.get("name", "standard")),
        )

    def _push(label: str, nxt: np.ndarray) -> None:
        nonlocal cur
        nxt_c = np.clip(nxt, lower, upper)
        if float(np.max(np.abs(nxt_c - cur))) > 1e-4:
            raw_pts.append((label, nxt_c.copy()))
            cur = nxt_c.copy()

    def _abduct_arms() -> None:
        nxt = cur.copy()
        if need_l_arm:
            nxt[lr] = np.clip(max(float(cur[lr]), float(q_goal[lr]), l_arm_target), lower[lr], upper[lr])
        if need_r_arm:
            nxt[rr] = np.clip(min(float(cur[rr]), float(q_goal[rr]), -r_arm_target), lower[rr], upper[rr])
        _push("abduct_arms", nxt)

    def _abduct_legs() -> None:
        if not legs_active:
            return
        nxt = cur.copy()
        nxt[lhr] = np.clip(max(float(cur[lhr]), float(q_goal[lhr]), hip_clear), lower[lhr], upper[lhr])
        nxt[rhr] = np.clip(min(float(cur[rhr]), float(q_goal[rhr]), -hip_clear), lower[rhr], upper[rhr])
        _push("abduct_legs", nxt)

    if legs_before_arms:
        _abduct_legs()
        _abduct_arms()
    else:
        _abduct_arms()
        _abduct_legs()

    if unbend_elbow_first:
        nxt = cur.copy()
        if float(cur[le]) > elbow_clear:
            nxt[le] = np.clip(elbow_clear, lower[le], upper[le])
        if float(cur[re]) > elbow_clear:
            nxt[re] = np.clip(elbow_clear, lower[re], upper[re])
        _push("open_elbows", nxt)

    # Untwist and align all body joints to stance while keeping cleared shoulder_roll & hip_roll wide
    hold_l_arm = max(float(cur[lr]), float(q_goal[lr]), l_arm_target) if (need_l_arm or l_arm_twisted) else float(q_goal[lr])
    hold_r_arm = min(float(cur[rr]), float(q_goal[rr]), -r_arm_target) if (need_r_arm or r_arm_twisted) else float(q_goal[rr])
    hold_l_hip = max(float(cur[lhr]), float(q_goal[lhr]), hip_clear) if legs_active else float(q_goal[lhr])
    hold_r_hip = min(float(cur[rhr]), float(q_goal[rhr]), -hip_clear) if legs_active else float(q_goal[rhr])

    # If shoulder_pitch started extreme (e.g. arms overhead at -3.06 rad, shoulder_roll +2.25 rad), bring
    # shoulder_pitch/yaw/elbow/wrists to stance while keeping shoulder_roll wide first; if shoulder_roll was
    # inverted (> 1.4 rad), moderate it gently only AFTER shoulder_pitch is safe.
    untwist = q_goal.copy()
    untwist[lr] = np.clip(hold_l_arm, lower[lr], upper[lr])
    untwist[rr] = np.clip(hold_r_arm, lower[rr], upper[rr])
    untwist[lhr] = np.clip(hold_l_hip, lower[lhr], upper[lhr])
    untwist[rhr] = np.clip(hold_r_hip, lower[rhr], upper[rhr])
    _push("untwist_align", untwist)

    # Close hips first (arms still wide), then close arms cleanly into final stance
    close_legs = q_goal.copy()
    close_legs[lr] = cur[lr]
    close_legs[rr] = cur[rr]
    _push("close_legs", close_legs)
    _push("close_arms", q_goal.copy())

    if len(raw_pts) == 1:
        # Already at stance: short hold ramp of base_stage_s
        return MultiStagePlan(
            waypoints=(q_start.copy(), q_goal.copy()),
            durations_s=(float(stage_min),),
            labels=("hold_stance",),
            candidate_name=str(cand.get("name", "standard")),
        )

    waypoints = tuple(pt for _, pt in raw_pts)
    labels = tuple(lbl for lbl, _ in raw_pts[1:])
    durations: list[float] = []
    for i, lbl in enumerate(labels):
        d = float(np.max(np.abs(waypoints[i + 1] - waypoints[i])))
        floor_s = base_stage_s if lbl == "untwist_align" else stage_min
        durations.append(float(max(floor_s, 0.5 * math.pi * d / max_spd)))
    return MultiStagePlan(
        waypoints=waypoints,
        durations_s=tuple(durations),
        labels=labels,
        candidate_name=str(cand.get("name", "standard")),
    )


def build_homing_plan(
    q0: np.ndarray,
    stance_q: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    cfg: dict,
    *,
    joint_names: tuple[str, ...] | None = None,
    check_collision: bool | None = None,
    collision_checker=None,
) -> tuple[MultiStagePlan | None, dict[str, Any]]:
    """Build and MuJoCo-verify a collision-free multi-stage gantry homing plan from arbitrary hanging pose `q0`.

    Unlike startup RAMP (which refuses initial deviations > 1.5 rad), homing accepts any finite pose within
    mechanical limits (+ passive unloaded ankle droop) and searches ordered clearance profiles until MuJoCo
    G1SelfCollisionChecker confirms zero new/worsening/endpoint collisions. Fails closed if none is safe.
    """
    spec = load_robot_spec(cfg.get("robot_spec", "robot_g1_29dof"))
    names = tuple(spec.joint_names if joint_names is None else joint_names)
    q_in = np.asarray(q0, dtype=np.float64)
    q_st = np.asarray(stance_q, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if q_in.shape != (len(names),) or q_st.shape != (len(names),):
        raise ValueError(f"Expected ({len(names)},) joint arrays")
    if not (np.all(np.isfinite(q_in)) and np.all(np.isfinite(q_st))):
        return None, {"fault": "nonfinite_pose", "candidates_tried": [], "ramp_collision": None}

    droop = _passive_droop_margin_vec(cfg, spec) if names == tuple(spec.joint_names) else np.full(len(names), 0.10)
    # Keep q_start equal to measured q0 when within passive droop envelope (zero torque step at t=0);
    # enforce strict mechanical limits on all subsequent waypoints and goal.
    q_start = np.clip(q_in, lo - droop, hi + droop)
    q_goal = np.clip(q_st, lo, hi)
    idx = _resolve_indices(names)
    planner_cfg = cfg["planner"]
    candidates = list(planner_cfg.get("candidates") or [{"name": "standard"}])
    do_check = bool(planner_cfg.get("check_self_collision", True)) if check_collision is None else bool(check_collision)
    if do_check and collision_checker is None:
        from .self_collision import G1SelfCollisionChecker
        collision_checker = G1SelfCollisionChecker.shared(
            planner_cfg.get("self_collision_mjcf_asset", "g1_mjcf_sonic_scene43"),
            joint_names=names,
        )

    samples_per_stage = max(9, int(planner_cfg.get("verify_samples_per_stage", 21)))
    max_init_pen = float(planner_cfg.get("max_initial_penetration_m", 0.025))
    max_new_pen = float(planner_cfg.get("max_new_penetration_m", 0.003))
    max_worsen = float(planner_cfg.get("max_worsening_m", 0.001))

    tried: list[dict[str, Any]] = []
    last_report: dict[str, Any] | None = None
    for cand in candidates:
        plan = _build_candidate_plan(q_start, q_goal, lo, hi, idx, planner_cfg, cand)
        if not do_check:
            detail = {
                "fault": None,
                "selected_candidate": plan.candidate_name,
                "plan": plan.describe(),
                "candidates_tried": [{"candidate": plan.candidate_name, "ok": True}],
                "ramp_collision": None,
            }
            return plan, detail
        n_samples = max(41, plan.n_stages * samples_per_stage + 1)
        ok, rep = collision_checker.verify_ramp_plan(
            plan,
            n_samples=n_samples,
            max_initial_penetration_m=max_init_pen,
            max_new_penetration_m=max_new_pen,
            max_worsening_m=max_worsen,
        )
        tried.append({
            "candidate": plan.candidate_name,
            "ok": bool(ok),
            "total_s": round(plan.total_s, 3),
            "violations": rep.get("violations", [])[:2],
        })
        last_report = rep
        if ok:
            return plan, {
                "fault": None,
                "selected_candidate": plan.candidate_name,
                "plan": plan.describe(),
                "candidates_tried": tried,
                "ramp_collision": rep,
            }

    return None, {
        "fault": "homing_self_collision_risk",
        "selected_candidate": None,
        "plan": None,
        "candidates_tried": tried,
        "ramp_collision": last_report,
    }


@dataclass
class _HomingShared:
    phase: str = "WAIT_STATE"
    damping_reason: str | None = None
    t_phase_s: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)


class G1HomingController:
    """500 Hz gantry-only auto-homing controller: WAIT_STATE -> HOMING -> HOLD_STANCE -> SOFT_STOP -> DAMPING."""

    def __init__(
        self,
        *,
        cfg: dict | None = None,
        spec: RobotSpec | None = None,
        stance_q: np.ndarray | None = None,
        t_start_s: float = 0.0,
        mode_machine_expected: int | None = None,
        collision_checker=None,
    ) -> None:
        self.cfg = load_homing_config() if cfg is None else cfg
        self.spec = load_robot_spec(self.cfg.get("robot_spec", "robot_g1_29dof")) if spec is None else spec
        self.n_joints = int(self.spec.n)
        self.joint_names = tuple(self.spec.joint_names)
        self.lower = self.spec.lower.copy()
        self.upper = self.spec.upper.copy()
        self.stance_q = np.asarray(self.spec.default_stance if stance_q is None else stance_q, dtype=np.float64).copy()
        if self.stance_q.shape != (self.n_joints,) or not np.all(np.isfinite(self.stance_q)):
            raise ValueError("stance_q must be finite with shape (n_joints,)")
        if np.any(self.stance_q < self.lower) or np.any(self.stance_q > self.upper):
            raise ValueError("stance_q outside joint limits")

        self.kp, self.kd = resolve_homing_gains(self.cfg, self.spec)
        self.homing_limits = build_homing_safety_limits(self.cfg, self.spec, allow_passive_droop=True)
        self.hold_limits = build_homing_safety_limits(self.cfg, self.spec, allow_passive_droop=False)
        self.max_initial_speed_rad_s = float(self.cfg["safety"].get("max_initial_speed_rad_s", 1.0))
        self.state_stale_s = 1e-3 * float(self.cfg["safety"].get("lowstate_stale_ms", 50.0))
        self.state_future_s = 1e-3 * float(self.cfg["safety"].get("lowstate_max_future_ms", 50.0))
        self.gain_ramp_s = max(0.0, float(self.cfg["planner"].get("gain_ramp_s", 1.0)))
        sh = self.cfg.get("shutdown", {})
        self.stop_gain_decay_s = max(0.0, float(sh.get("gain_decay_s", 1.5)))
        self.stop_final_damping_s = max(0.0, float(sh.get("final_damping_s", 0.5)))
        self.damping_kd = np.full(self.n_joints, float(sh.get("damping_kd", 3.0)), dtype=np.float64)
        self.mode_machine_expected = None if mode_machine_expected is None else int(mode_machine_expected)

        if collision_checker is None and bool(self.cfg["planner"].get("check_self_collision", True)):
            from .self_collision import G1SelfCollisionChecker
            collision_checker = G1SelfCollisionChecker.shared(
                self.cfg["planner"].get("self_collision_mjcf_asset", "g1_mjcf_sonic_scene43"),
                joint_names=self.joint_names,
            )
            collision_checker.contacts(self.stance_q)
        self._collision_checker = collision_checker

        self._lock = threading.Lock()
        self._s = _HomingShared(t_phase_s=float(t_start_s))
        self._plan: MultiStagePlan | None = None
        self._plan_detail: dict[str, Any] | None = None
        self._rehome_req = False
        self._soft_stop_q: np.ndarray | None = None
        self._soft_stop_kp0: np.ndarray | None = None
        self._soft_stop_kd0: np.ndarray | None = None
        self._last_cmd_q: np.ndarray | None = None
        self._last_cmd_gains: tuple[np.ndarray, np.ndarray] | None = None
        self._heard = False
        self._rehome_from_hold = False
        self.mode_machine: int | None = None
        self._n_ticks = 0

    @property
    def phase(self) -> str:
        return self._s.phase

    @property
    def damping_reason(self) -> str | None:
        return self._s.damping_reason

    @property
    def events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._s.events)

    @property
    def plan(self) -> MultiStagePlan | None:
        with self._lock:
            return self._plan

    @property
    def plan_detail(self) -> dict[str, Any] | None:
        with self._lock:
            return None if self._plan_detail is None else dict(self._plan_detail)

    def request_rehome(self) -> None:
        with self._lock:
            if self._s.phase == "HOLD_STANCE":
                self._rehome_req = True

    def request_safe_stop(self, t_s: float) -> None:
        with self._lock:
            if self._s.phase in ("SOFT_STOP", "DAMPING"):
                return
            if self._s.phase == "WAIT_STATE":
                self._damp("safe_stop", float(t_s))
                return
            q_hold = self._last_cmd_q if self._last_cmd_q is not None else self.stance_q
            kp0, kd0 = self._last_cmd_gains if self._last_cmd_gains is not None else (self.kp, self.kd)
            self._soft_stop_q = np.clip(q_hold.copy(), self.lower, self.upper)
            self._soft_stop_kp0 = kp0.copy()
            self._soft_stop_kd0 = kd0.copy()
            self._set_phase("SOFT_STOP", float(t_s), "safe_stop_requested")

    def request_damping(self, reason: str, t_s: float) -> None:
        with self._lock:
            self._damp(str(reason), float(t_s))

    def is_safe_stop_done(self, t_s: float) -> bool:
        with self._lock:
            if self._s.phase != "DAMPING":
                return False
            if not self._heard:
                return True
            return (float(t_s) - self._s.t_phase_s) >= self.stop_final_damping_s

    def _set_phase(self, phase: str, t_s: float, reason: str | None = None, extra: dict | None = None) -> None:
        if phase != self._s.phase:
            ev: dict[str, Any] = {"t_s": round(float(t_s), 4), "from": self._s.phase, "to": phase, "reason": reason}
            if extra:
                ev.update(extra)
            self._s.events.append(ev)
            self._s.phase = phase
            self._s.t_phase_s = float(t_s)

    def _damp(self, reason: str, t_s: float, extra: dict | None = None) -> None:
        if self._s.phase != "DAMPING":
            self._s.damping_reason = reason
            self._set_phase("DAMPING", t_s, reason, extra=extra)

    def _damping_command(self, state: RobotState | None) -> MotorCommand:
        zeros = np.zeros(self.n_joints, dtype=np.float64)
        q_meas = zeros
        if state is not None:
            try:
                q = np.asarray(getattr(state, "q", None), dtype=np.float64)
                if q.shape == (self.n_joints,):
                    q_meas = np.where(np.isfinite(q) & (np.abs(q) <= _F32_MAX), q, 0.0)
            except (TypeError, ValueError):
                pass
        return MotorCommand(q_meas.copy(), zeros, zeros.copy(), self.damping_kd.copy(), zeros.copy(), "DAMPING")

    def command_tick_damping(self, state: RobotState | None) -> MotorCommand:
        return self._damping_command(state)

    def _active_limits(self, phase: str) -> SafetyLimits:
        return self.homing_limits if phase in ("WAIT_STATE", "HOMING") else self.hold_limits

    def _lowstate_age(self, state: RobotState | None, t_s: float) -> tuple[str, float]:
        if state is None:
            return "none", math.nan
        t_rx = as_real(getattr(state, "t_rx_s", None))
        age_s = math.nan if t_rx is None else t_s - t_rx
        if not math.isfinite(age_s):
            return "bad_time", math.nan
        if age_s < -self.state_future_s:
            return "future", age_s
        if age_s > self.state_stale_s:
            return "stale", age_s
        return "fresh", age_s

    def _start_homing_from_state(self, state: RobotState, t_s: float, *, from_hold: bool) -> str | None:
        dq_max = float(np.max(np.abs(np.asarray(state.dq, dtype=np.float64))))
        if not (math.isfinite(dq_max) and dq_max <= self.max_initial_speed_rad_s):
            return "homing_motion_unsafe"
        plan, detail = build_homing_plan(
            state.q,
            self.stance_q,
            self.lower,
            self.upper,
            self.cfg,
            joint_names=self.joint_names,
            collision_checker=self._collision_checker,
        )
        self._plan_detail = detail
        if plan is None:
            return str(detail.get("fault") or "homing_self_collision_risk")
        self._plan = plan
        self._rehome_from_hold = bool(from_hold)
        self._set_phase("HOMING", t_s, "rehome" if from_hold else "startup_homing", extra={"plan": plan.describe()})
        return None

    def command_tick(self, state: RobotState | None, t_s: float) -> MotorCommand | None:
        t_s = float(t_s)
        if not math.isfinite(t_s):
            raise ValueError("command_tick time must be finite")
        with self._lock:
            self._n_ticks += 1
            ph = self._s.phase
            age_status, age_s = self._lowstate_age(state, t_s)
            fresh = age_status == "fresh"
            if fresh:
                self._heard = True

            if ph == "WAIT_STATE":
                if not fresh:
                    return None
                lim = self._active_limits("WAIT_STATE")
                fault = state_fault(state, lim)
                reported = as_integer(getattr(state, "mode_machine", None))
                if fault is None and self.mode_machine_expected is not None and reported != self.mode_machine_expected:
                    fault = "mode_machine_mismatch"
                if fault is not None:
                    fdetail = state_fault_detail(state, lim, self.joint_names)
                    self._damp(fault, t_s, extra={"fault_detail": fdetail} if fdetail else None)
                else:
                    self.mode_machine = reported
                    plan_fault = self._start_homing_from_state(state, t_s, from_hold=False)
                    if plan_fault is not None:
                        self._damp(plan_fault, t_s, extra={"homing": self._plan_detail})
                ph = self._s.phase
            elif ph != "DAMPING":
                if age_status in ("future", "bad_time"):
                    self._damp("lowstate_clock_invalid", t_s, extra={"age_ms": None if not math.isfinite(age_s) else round(1e3 * age_s, 3)})
                elif not fresh:
                    self._damp("lowstate_stale", t_s, extra={"age_ms": None if not math.isfinite(age_s) else round(1e3 * age_s, 3)})
                else:
                    lim = self._active_limits(ph)
                    fault = state_fault(state, lim)
                    if fault is not None:
                        fdetail = state_fault_detail(state, lim, self.joint_names)
                        self._damp(fault, t_s, extra={"fault_detail": fdetail} if fdetail else None)
                ph = self._s.phase

            zeros = np.zeros(self.n_joints, dtype=np.float64)
            if ph == "DAMPING":
                return self._damping_command(state) if self._heard else None

            if ph == "SOFT_STOP":
                elapsed = t_s - self._s.t_phase_s
                if self.stop_gain_decay_s <= 0.0 or elapsed >= self.stop_gain_decay_s:
                    self._damp("safe_stop", t_s)
                    return self._damping_command(state)
                s = cosine_smooth(elapsed / max(self.stop_gain_decay_s, 1e-6))
                kp_soft = (1.0 - s) * self._soft_stop_kp0
                kd_soft = (1.0 - s) * self._soft_stop_kd0 + s * self.damping_kd
                return MotorCommand(self._soft_stop_q.copy(), zeros, kp_soft, kd_soft, zeros.copy(), ph)

            if ph == "HOLD_STANCE" and self._rehome_req:
                self._rehome_req = False
                assert state is not None
                plan_fault = self._start_homing_from_state(state, t_s, from_hold=True)
                if plan_fault is not None:
                    self._damp(plan_fault, t_s, extra={"homing": self._plan_detail})
                    return self._damping_command(state)
                ph = self._s.phase

            if ph == "HOMING":
                assert self._plan is not None
                elapsed = t_s - self._s.t_phase_s
                q_cmd, done = self._plan.evaluate(elapsed)
                r_kp, r_kd = self.kp.copy(), self.kd.copy()
                if not self._rehome_from_hold and self.gain_ramp_s > 0.0:
                    g = cosine_smooth(elapsed / self.gain_ramp_s)
                    r_kp, r_kd = g * r_kp, g * r_kd
                if done:
                    self._set_phase("HOLD_STANCE", t_s, "homing_complete")
                    ph = "HOLD_STANCE"
            else:
                q_cmd = self.stance_q.copy()
                r_kp, r_kd = self.kp.copy(), self.kd.copy()

            # Tracking error monitor once gains are fully engaged
            assert state is not None
            lim = self._active_limits(ph)
            if ph == "HOLD_STANCE" or (ph == "HOMING" and (t_s - self._s.t_phase_s) >= self.gain_ramp_s):
                err = np.abs(q_cmd - np.asarray(state.q, dtype=np.float64))
                w = int(np.argmax(err))
                if float(err[w]) > lim.max_tracking_error_rad:
                    self._damp(
                        "tracking_error_exceeded",
                        t_s,
                        extra={
                            "worst_joint": self.joint_names[w],
                            "worst_err_rad": round(float(err[w]), 4),
                            "max_tracking_error_rad": round(float(lim.max_tracking_error_rad), 4),
                        },
                    )
                    return self._damping_command(state)

            self._last_cmd_q = q_cmd.copy()
            self._last_cmd_gains = (r_kp.copy(), r_kd.copy())
            return MotorCommand(q_cmd, zeros, r_kp, r_kd, zeros.copy(), ph)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "phase": self._s.phase,
                "damping_reason": self._s.damping_reason,
                "mode_machine": self.mode_machine,
                "n_command_ticks": int(self._n_ticks),
                "plan": None if self._plan is None else self._plan.describe(),
                "plan_detail": self._plan_detail,
                "events": list(self._s.events),
            }
