"""Ported from g1_imitation/core/r5_g1_lowlevel.py (RampPlan, build_ramp_plan) (git 97c45ce + working tree 2026-11-11).
Changes: joints addressed by name through the robot spec instead of hard-coded motor indices 1, 7, 15-17, 22-24;
constants are read from startup_cfg (configs/wbc_controller.json::startup); the floors on ramp_to_stance_s (0.2 s)
and max_ramp_joint_speed_rad_s (0.05 rad/s) stay hard-coded as in the old code.
2026-11-18 update (real_ground_sonic_p025_stats_20261118_002659 startup_self_collision_risk fix):
stage 1 purely abducts shoulder_roll outward (without swinging shoulder_pitch forward simultaneously, which dragged a
twisted left wrist into left_hip_pitch_link by 4.53 mm at u=0.05), triggers arm abduction whenever shoulder_yaw or
wrist pitch/yaw is twisted even if shoulder_roll is in [arm_thr, arm_clear), defers hip_roll clearing until after
arms are abducted when both need clearing, and keeps twisted arms abducted in stage 2 (q_clear -> q_untwist) until
other joints reach stance before adducting shoulder_roll cleanly in stage 3 (q_untwist -> q_stance).

Multi-stage collision-avoiding cosine ramp from the measured pose to the controller stance (RAMP phase).
Input   q0 (29,) measured joints (rad, SDK order), stance_q (29,), joint limits lower / upper (29,), startup_cfg
        (configs/wbc_controller.json::startup), optional joint_names (SDK order; default = robot spec).
Output  RampPlan: q0 (clipped to limits), q_clear (stage-1 waypoint), q_stance (clipped), stage1_s, stage2_s, plus
        optional q_untwist / stage3_s when a twisted arm stays abducted while untwisting toward stance.
        evaluate(elapsed_s) -> (q (29,), done): C1 cosine segments with zero joint velocity at every waypoint; each
        segment lasts at least pi/2 * max|dq| / max_ramp_joint_speed_rad_s, so peak speed <= max_ramp_joint_speed_rad_s.
Time base: elapsed seconds since the RAMP phase started (host monotonic difference).
Failure behaviour: none raised for finite input (values are clipped to the limits); collisions are not checked here
        (self_collision.G1SelfCollisionChecker.verify_ramp_plan does that).
Verification: g1_teleop/tests/test_wbc_core_ramp_collision.py (2026-11-11 hanging telemetry + 2026-11-18 00:26:59
        limp pose, peak speed bound, collision-free path on the MuJoCo model).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .reference_guard import cosine_smooth

_G1_RAMP_JOINT_MAP = {
    "left_hip_roll": "left_hip_roll_joint",
    "right_hip_roll": "right_hip_roll_joint",
    "left_shoulder_pitch": "left_shoulder_pitch_joint",
    "left_shoulder_roll": "left_shoulder_roll_joint",
    "left_shoulder_yaw": "left_shoulder_yaw_joint",
    "right_shoulder_pitch": "right_shoulder_pitch_joint",
    "right_shoulder_roll": "right_shoulder_roll_joint",
    "right_shoulder_yaw": "right_shoulder_yaw_joint",
}
_ROBAN_S17_RAMP_JOINT_MAP = {
    "left_hip_roll": "leg_l2_joint",
    "right_hip_roll": "leg_r2_joint",
    "left_shoulder_pitch": "zarm_l1_joint",
    "left_shoulder_roll": "zarm_l2_joint",
    "left_shoulder_yaw": "zarm_l3_joint",
    "right_shoulder_pitch": "zarm_r1_joint",
    "right_shoulder_roll": "zarm_r2_joint",
    "right_shoulder_yaw": "zarm_r3_joint",
}
_RAMP_JOINTS = tuple(_G1_RAMP_JOINT_MAP.values())
_WRIST_TWIST_JOINTS = ("left_wrist_pitch_joint", "left_wrist_yaw_joint",
                       "right_wrist_pitch_joint", "right_wrist_yaw_joint")


def _resolve_ramp_joint_indices(names: tuple[str, ...], startup_cfg: dict) -> dict[str, int]:
    """Map canonical ramp joint roles to indices in `names` (supports explicit startup_cfg['ramp_joint_map'],
    G1 29-DoF, and Leju Roban S17 21-DoF)."""
    cfg_map = startup_cfg.get("ramp_joint_map")
    candidates = [cfg_map] if isinstance(cfg_map, dict) else [_G1_RAMP_JOINT_MAP, _ROBAN_S17_RAMP_JOINT_MAP]
    name_to_idx = {n: idx for idx, n in enumerate(names)}
    for jmap in candidates:
        if all(role in jmap and jmap[role] in name_to_idx for role in _G1_RAMP_JOINT_MAP):
            return {role: name_to_idx[jmap[role]] for role in _G1_RAMP_JOINT_MAP}
    raise ValueError(f"ramp planner needs arm / hip roll & yaw joint mapping for joints {names[:4]}...")


@lru_cache(maxsize=1)
def _default_joint_names() -> tuple[str, ...]:
    from ..contracts.robot_spec import load_robot_spec
    return tuple(load_robot_spec().joint_names)


@dataclass(frozen=True)
class RampPlan:
    q0: np.ndarray
    q_clear: np.ndarray
    q_stance: np.ndarray
    stage1_s: float
    stage2_s: float
    q_untwist: np.ndarray | None = None
    stage3_s: float = 0.0

    @property
    def total_s(self) -> float:
        return float(self.stage1_s + self.stage2_s + self.stage3_s)

    @property
    def two_stage(self) -> bool:
        return self.stage1_s > 0.0

    def sample_normalized(self, u: float) -> np.ndarray:
        """Trajectory at normalised progress u in [0, 1]."""
        x = float(np.clip(u, 0.0, 1.0))
        return self.evaluate(x * self.total_s)[0]

    def evaluate(self, elapsed_s: float) -> tuple[np.ndarray, bool]:
        t = float(max(0.0, elapsed_s))
        if t >= self.total_s:
            return self.q_stance.copy(), True
        if self.stage1_s > 0.0 and t < self.stage1_s:
            s = cosine_smooth(t / max(self.stage1_s, 1e-6))
            return (1.0 - s) * self.q0 + s * self.q_clear, False
        t2 = t - self.stage1_s
        base = self.q_clear if self.stage1_s > 0.0 else self.q0
        if self.stage3_s > 0.0 and self.q_untwist is not None:
            if t2 < self.stage2_s:
                s = cosine_smooth(t2 / max(self.stage2_s, 1e-6))
                return (1.0 - s) * base + s * self.q_untwist, False
            s = cosine_smooth((t2 - self.stage2_s) / max(self.stage3_s, 1e-6))
            return (1.0 - s) * self.q_untwist + s * self.q_stance, False
        s = cosine_smooth(t2 / max(self.stage2_s, 1e-6))
        return (1.0 - s) * base + s * self.q_stance, False


def _is_arm_twisted(q: np.ndarray, yaw_idx: int, wrist_indices: tuple[int, ...], yaw_twist: float) -> bool:
    return any(abs(float(q[idx])) > yaw_twist for idx in (yaw_idx, *wrist_indices))


def build_ramp_plan(q0: np.ndarray, stance_q: np.ndarray, lower: np.ndarray, upper: np.ndarray, startup_cfg: dict,
                    *, joint_names: tuple[str, ...] | None = None) -> RampPlan:
    """C1-smooth collision-avoiding ramp:
    Stage 1 abducts shoulder_roll outward purely laterally (no premature shoulder_pitch forward swing across thighs),
    stage 2 homes twisted joints / hips while abducted arms stay clear if twisted, and stage 3 closes arms to stance."""
    names = tuple(joint_names) if joint_names is not None else _default_joint_names()
    i = _resolve_ramp_joint_indices(names, startup_cfg)
    name_to_idx = {n: idx for idx, n in enumerate(names)}
    l_wrist = tuple(name_to_idx[n] for n in _WRIST_TWIST_JOINTS[:2] if n in name_to_idx)
    r_wrist = tuple(name_to_idx[n] for n in _WRIST_TWIST_JOINTS[2:] if n in name_to_idx)

    lower = np.asarray(lower, np.float64)
    upper = np.asarray(upper, np.float64)
    q_start = np.clip(np.asarray(q0, np.float64), lower, upper)
    q_goal = np.clip(np.asarray(stance_q, np.float64), lower, upper)
    arm_thr = float(startup_cfg.get("arm_adducted_threshold_rad", 0.30))
    arm_clear = float(startup_cfg.get("arm_clearance_roll_rad", 0.45))
    hip_thr = float(startup_cfg.get("hip_adducted_threshold_rad", 0.15))
    yaw_twist = float(startup_cfg.get("arm_yaw_twisted_threshold_rad", 0.6))
    stage1_min = float(startup_cfg.get("ramp_stage1_min_s", 0.8))
    max_spd = max(float(startup_cfg.get("max_ramp_joint_speed_rad_s", 0.50)), 0.05)
    base_s = max(float(startup_cfg.get("ramp_to_stance_s", 3.0)), 0.2)

    wp = q_start.copy()
    lr, ly = i["left_shoulder_roll"], i["left_shoulder_yaw"]
    rr, ry = i["right_shoulder_roll"], i["right_shoulder_yaw"]
    lh, rh = i["left_hip_roll"], i["right_hip_roll"]
    l_twisted = _is_arm_twisted(wp, ly, l_wrist, yaw_twist)
    r_twisted = _is_arm_twisted(wp, ry, r_wrist, yaw_twist)
    need_l = (float(wp[lr]) < arm_thr) or (l_twisted and float(wp[lr]) < arm_clear)
    need_r = (float(wp[rr]) > -arm_thr) or (r_twisted and float(wp[rr]) > -arm_clear)
    if need_l:
        wp[lr] = np.clip(max(float(wp[lr]), float(q_goal[lr]), arm_clear), lower[lr], upper[lr])
    if need_r:
        wp[rr] = np.clip(min(float(wp[rr]), float(q_goal[rr]), -arm_clear), lower[rr], upper[rr])
    # Clear adducted hips immediately only when arms are already wide; otherwise arms abduct first so hips do not
    # swing outward toward an adducted hand/wrist.
    if not (need_l or need_r):
        if wp[lh] < -hip_thr:
            wp[lh] = np.clip(max(0.0, float(q_goal[lh])), lower[lh], upper[lh])
        if wp[rh] > hip_thr:
            wp[rh] = np.clip(min(0.0, float(q_goal[rh])), lower[rh], upper[rh])

    d1 = float(np.max(np.abs(wp - q_start)))
    if d1 <= 1e-4:
        d2 = float(np.max(np.abs(q_goal - q_start)))
        t2 = max(base_s, 0.5 * np.pi * d2 / max_spd)
        return RampPlan(q0=q_start, q_clear=wp, q_stance=q_goal, stage1_s=0.0, stage2_s=float(t2))

    t1 = max(stage1_min, 0.5 * np.pi * d1 / max_spd)
    hold_l = need_l and l_twisted and abs(float(wp[lr]) - float(q_goal[lr])) > 1e-4
    hold_r = need_r and r_twisted and abs(float(wp[rr]) - float(q_goal[rr])) > 1e-4
    if hold_l or hold_r:
        q_untwist = q_goal.copy()
        if hold_l:
            q_untwist[lr] = wp[lr]
        if hold_r:
            q_untwist[rr] = wp[rr]
        d2 = float(np.max(np.abs(q_untwist - wp)))
        d3 = float(np.max(np.abs(q_goal - q_untwist)))
        t2 = max(base_s, 0.5 * np.pi * d2 / max_spd)
        t3 = max(stage1_min, 0.5 * np.pi * d3 / max_spd)
        return RampPlan(q0=q_start, q_clear=wp, q_stance=q_goal, stage1_s=float(t1),
                        stage2_s=float(t2), q_untwist=q_untwist, stage3_s=float(t3))

    d2 = float(np.max(np.abs(q_goal - wp)))
    t2 = max(base_s, 0.5 * np.pi * d2 / max_spd)
    return RampPlan(q0=q_start, q_clear=wp, q_stance=q_goal, stage1_s=float(t1), stage2_s=float(t2))
