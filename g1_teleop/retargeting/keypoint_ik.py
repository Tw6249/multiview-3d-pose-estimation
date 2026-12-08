"""Ported from g1_imitation/core/s45c_keypoint_ik.py::KeypointIKRetargeter and g1_imitation/core/ik_observation_gate.py
(ArmObservationGate + GatedKeypointIKRetargeter mode "arm_freeze", the live-stream setting) (git 97c45ce + working tree
2026-11-11). Changes: G1 29-DoF only (Roban S17, HEFT CSV export and the optional branch search dropped); contract
input / output (Skeleton3D -> RobotReference, statuses of retargeting/interfaces.py); pelvis / torso / foot / hand
frames come from body_frames.GramSchmidtBodyFrames (pelvis Y-primary by default, see there); operator calibration and
the calibrated-body frame checks of the old HumanFrameGate run inside (operator_calibration.py; in the old stream they
were a separate gate in front of the IK); the arm gate takes its bone medians from that calibration; points with fewer
than min_views_for_new_motion supporting views are treated as missing; the sole clearance subtracts the calibrated
floor offset (apply_floor_offset); joint limits are the robot spec limits; dq is differenced against the last
calibrating / tracking output (the old stream only called the IK on gate-accepted frames, so its difference spanned
rejected frames too).

Keypoint-IK baseline retargeter (the default S45c of the old live stream): Skeleton3D -> RobotReference, causal.

Input    step(Skeleton3D): golden-27 points (27, 3), world W metres (right-handed +X fwd, +Y left, +Z up, floor z = 0),
         NaN / valid=False = unobserved; t_capture_s camera PTP seconds, strictly increasing.
Output   contracts RobotReference: root_pos_m (W, z = pelvis height), root_quat_wxyz (W), joint_pos_rad (29, SDK order,
         within the robot spec limits), root_lin_vel_m_s (W), root_ang_vel_rad_s (PELVIS frame), joint_vel_rad_s;
         t_capture_s = the skeleton's; t_host_publish_s NaN (the bus stamps it); source "keypoint_ik"; status
           "calibrating"         operator calibration not finished (or restarted): pose = posture default stance at the
                                 hip-line heading, dq = 0. Never to be tracked.
           "tracking"            solution from this frame's observations (also during the startup blend).
           "no_valid_reference"  skeleton LOST, rejected by the calibrated-body checks, trunk frames degenerate or the
                                 QP infeasible: pose = the last output (held), dq = 0. Never to be tracked; the
                                 consumer applies its loss fallback. Missing data is held, never extrapolated.
         Velocities are backward differences (q_k - q_ref) / (t_k - t_ref) against the newest calibrating / tracking
         output (root angular velocity = rotvec(R_ref^T R_k) / dt, body frame). They are NOT filtered; consumers may
         filter them (the old stream offered zero / ema / passthrough).
         last_diagnostics (StepDiagnostics): held groups, arm-gate reasons, calibration reasons, body frames, costs, ms.
Method   1. Operator calibration (operator_calibration.py): standing samples -> median bones -> scale s = robot leg /
            human leg, floor offset. Startup: the output ramps linearly (slerp for the root rotation) from the
            calibration stance to the IK solution over startup_blend_s (held group "blend").
         2. Direction transfer: every robot limb segment points along the human segment (hip-knee, knee-ankle,
            shoulder-elbow, elbow-wrist) with the robot's own lengths, attached to the pelvis / torso frames.
            Missing segments keep their last direction (held group "<side>_<segment>"); missing foot / hand frames
            keep their last rotation.
         3. Root: xy = s x (mid-hip displacement since tracking start) in W; z puts the lowest robot sole point at the
            human sole clearance max(0, lowest sole keypoint z - floor offset) (flight phases kept).
         4. Mink differential IK (DAQP), warm-started, ik_iterations steps per frame: pelvis 6D, torso orientation, knee
            and elbow / hand positions, foot 6D, weak posture task; configuration limits = spec joint limits;
            self-collision avoidance between arm / trunk / arm and leg / leg capsule-mesh groups.
         5. Optional arm gate "arm_freeze": an arm whose upper arm or forearm length is missing or outside
            [length_ratio_min, length_ratio_max] x its calibrated median gets all 7 joints zero-velocity constrained in
            the QP and its elbow / hand costs removed (held group "<side>_arm_quality_arm_freeze").
         6. Hand orientation is NOT tracked by default (wrist_iterations 0: wrists stay at the posture default).
Assumptions (not measurements): pelvis pitch = trunk_share x trunk pitch (body_frames); upper-arm twist with a straight
         elbow and leg twist with a straight knee are unobservable and pulled to the posture default by the weak
         posture task; with wrist_iterations > 0 the hand-frame -> wrist-link offset is an unverified assumption.
Failure  ValueError for a wrong shape / non-increasing time / bad config; RuntimeError if the IK result is non-finite or
         leaves the joint limits by more than 1e-4 rad (smaller numerical excursions are clipped to the limits).
         A QP failure (mink.NoSolutionFound) is not an exception: status no_valid_reference, pose held.
Verified g1_teleop/tests/test_retarget_keypoint_ik.py (left-arm raise moves the left shoulder only, mirrored skeleton
         -> spec.mirror(q), limits, status transitions, LOST hold, determinism, arm freeze, missing limbs) and
         test_retarget_live_log.py (600 recorded live frames, every RobotReference.validate() passes);
         g1_teleop/tools/retarget_replay.py compares replays with the reference the old pipeline published.
Runtime  vision runtime only (needs mink 1.1 + DAQP); about 2-3 ms per frame on the 2026-11-11 workstation (indicative).
Simulation / replay only: this is a kinematic reference, not a dynamics or real-robot result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time

import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..config import load_config
from ..contracts.conventions import quat_wxyz_from_rotation, rotation_from_quat_wxyz
from ..contracts.keypoints import KP, NUM_KEYPOINTS
from ..contracts.messages import N_JOINTS, BodyFrames, RobotReference, Skeleton3D
from ..contracts.robot_spec import RobotSpec, load_robot_spec
from .body_frames import GramSchmidtBodyFrames, deep_update, rotation_matrix
from .operator_calibration import CalibrationObservation, OperatorCalibration
from .robot_model import body_name, collision_group_geom_pairs, load_kinematic_model, retarget_geometry

SIDES = ("left", "right")
TRUNK_CORNER_NAMES = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
LIMB_SEGMENTS = (("thigh", "hip", "knee"), ("shank", "knee", "ankle"), ("upper", "shoulder", "elbow"),
                 ("fore", "elbow", "wrist"))
LIMIT_TOLERANCE_RAD = 1e-4


@dataclass
class StepDiagnostics:
    status: str = "calibrating"
    held_groups: tuple[str, ...] = ()
    solve_ms: float = 0.0
    ik_task_cost: float = math.nan
    calibration_state: str = "waiting"
    calibration: CalibrationObservation | None = None
    arm_gate: dict = field(default_factory=dict)
    arm_rejected: tuple[str, ...] = ()
    body_frames: BodyFrames | None = None
    body_frame_reasons: dict = field(default_factory=dict)
    trunk_bridged: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


class ArmObservationGate:
    """Causal per-arm quality gate (port of g1_imitation ArmObservationGate): bone lengths vs calibrated medians."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        if not 0.0 < float(cfg["length_ratio_min"]) < 1.0 < float(cfg["length_ratio_max"]):
            raise ValueError("length ratio interval must contain one")
        if int(cfg["min_calibration_samples"]) < 3:
            raise ValueError("at least three calibration samples required")

    def inspect(self, points: np.ndarray, calibration) -> dict:
        """{side: {reasons, lengths_m, bend_sine, swivel_observable}}; `calibration` = OperatorCalibrationResult."""
        out = {}
        for side in SIDES:
            reasons, lengths, vectors = [], {}, []
            for bone, seg, start, end in (("upper", "upper_arm", "shoulder", "elbow"),
                                          ("fore", "forearm", "elbow", "wrist")):
                v = points[KP[f"{side}_{end}"]] - points[KP[f"{side}_{start}"]]
                length = float(np.linalg.norm(v))
                lengths[bone] = length
                vectors.append(v)
                if not math.isfinite(length) or length <= 1e-6:
                    reasons.append(f"{bone}_missing_or_degenerate")
                    continue
                key = f"{side}_{seg}"
                n = calibration.segment_sample_counts.get(key, 0)
                median = calibration.segment_lengths_m.get(key)
                if median is None or n < int(self.cfg["min_calibration_samples"]):
                    reasons.append(f"{bone}_uncalibrated")
                elif not float(self.cfg["length_ratio_min"]) * median <= length <= \
                        float(self.cfg["length_ratio_max"]) * median:
                    reasons.append(f"{bone}_length_outlier")
            bend = None
            if not reasons:
                bend = float(np.linalg.norm(np.cross(*vectors)) / (lengths["upper"] * lengths["fore"]))
            out[side] = dict(reasons=reasons, lengths_m=lengths, bend_sine=bend,
                             swivel_observable=bool(bend is not None and bend >= float(self.cfg["swivel_min_sin_bend"])))
        return out


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if math.isfinite(n) and n > 1e-6 else None


def _pelvis_yaw_R(Rp: np.ndarray) -> np.ndarray:
    """Horizontal pelvis heading rotation Rz(yaw) extracted from pelvis rotation matrix Rp."""
    psi = math.atan2(float(Rp[1, 0]), float(Rp[0, 0]))
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


class _JointBoxLimit(mink.Limit):
    """Box constraint `lo <= q + dq <= hi` on named hinge joints across all QP iterations (never mutates MjModel)."""

    def __init__(self, model: mujoco.MjModel, joint_names) -> None:
        jids = [model.joint(n).id for n in joint_names]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids], dtype=np.int64)
        dadr = np.array([model.jnt_dofadr[j] for j in jids], dtype=np.int64)
        P = np.eye(model.nv)[dadr]
        self.G = np.vstack([P, -P])
        self.lo: np.ndarray | None = None
        self.hi: np.ndarray | None = None

    def set_bounds(self, lo: np.ndarray, hi: np.ndarray) -> None:
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)

    def compute_qp_inequalities(self, configuration, dt):
        del dt
        q = configuration.data.qpos[self.qadr]
        return mink.Constraint(G=self.G, h=np.hstack([np.maximum(self.hi - q, 0.0), np.maximum(q - self.lo, 0.0)]))


class KeypointIKRetargeter:
    """retargeting/interfaces.Retargeter "keypoint_ik" (multi-robot: G1 29-DoF, Roban S17 21-DoF, ...)."""

    name = "keypoint_ik"

    def __init__(self, cfg: dict | str | None = None, *, spec: RobotSpec | None = None,
                 model: mujoco.MjModel | None = None, body_frames_cfg: dict | None = None) -> None:
        if cfg is None:
            self.cfg = load_config("retarget_keypoint_ik")
        elif isinstance(cfg, str):
            self.cfg = load_config(cfg)
        else:
            self.cfg = cfg
        c = self.cfg
        rcfg = c["robot"]
        self.spec = spec if spec is not None else load_robot_spec(rcfg["spec_config"])
        self.n_joints = int(self.spec.n)
        if self.n_joints < 1:
            raise ValueError("robot spec must define at least one joint")
        self.model = model if model is not None else load_kinematic_model(rcfg, self.spec)
        if self.model.nq != 7 + self.n_joints or [self.model.joint(i).name for i in range(1, self.model.njnt)] \
                != list(self.spec.joint_names):
            raise ValueError(f"model must be the {self.n_joints}-joint kinematic model in SDK joint order")
        self.lo = self.spec.lower.copy()
        self.hi = self.spec.upper.copy()
        if np.any(self.model.jnt_range[1:, 0] < self.lo - 1e-9) or np.any(self.model.jnt_range[1:, 1] > self.hi + 1e-9):
            raise ValueError("model joint ranges must not exceed the robot spec limits (use load_kinematic_model)")
        self._limit_overrides: dict[str, tuple[float, float]] = {}
        ov = c.get("joint_limit_overrides_rad") or {}
        for jname, pair in ov.items():
            idx = self.spec.index(str(jname))
            lo_o, hi_o = float(pair[0]), float(pair[1])
            if not (math.isfinite(lo_o) and math.isfinite(hi_o) and lo_o < hi_o):
                raise ValueError(f"joint_limit_overrides_rad[{jname!r}] must be finite [lo, hi] with lo < hi")
            if lo_o < self.spec.lower[idx] - 1e-9 or hi_o > self.spec.upper[idx] + 1e-9:
                raise ValueError(f"joint_limit_overrides_rad[{jname!r}] must stay within robot spec limits")
            lo_c = max(float(self.spec.lower[idx]), lo_o)
            hi_c = min(float(self.spec.upper[idx]), hi_o)
            self.lo[idx] = lo_c
            self.hi[idx] = hi_c
            self._limit_overrides[str(jname)] = (lo_c, hi_c)
        self.posture_q = np.asarray(c["posture_default_q_sdk_order"]["values"], dtype=np.float64)
        if self.posture_q.shape != (self.n_joints,) or np.any(self.posture_q < self.lo) or np.any(self.posture_q > self.hi):
            raise ValueError(f"posture_default_q_sdk_order must be {self.n_joints} values within the joint limits")
        self.geom = retarget_geometry(self.model, rcfg["bodies"])
        bf_cfg = body_frames_cfg if body_frames_cfg is not None else load_config("body_frames")
        self.frames_builder = GramSchmidtBodyFrames(deep_update(bf_cfg, c.get("body_frames_overrides") or {}))
        self.calibration = OperatorCalibration(c["operator_calibration"], c.get("frame_plausibility"),
                                               self.geom.robot_leg_length_m)
        self.min_views = int(c["min_views_for_new_motion"])
        gate_cfg = c.get("arm_gate") or {"mode": "off"}
        self.arm_gate_mode = str(gate_cfg.get("mode", "off"))
        if self.arm_gate_mode not in ("arm_freeze", "off"):
            raise ValueError("arm_gate.mode must be 'arm_freeze' or 'off'")
        self.arm_gate = ArmObservationGate(gate_cfg) if self.arm_gate_mode == "arm_freeze" else None
        fh = c.get("foot_orientation_hold") or {"enabled": False}
        self.foot_hold_enabled = bool(fh.get("enabled", False))
        self.foot_hold_tau_s = float(fh.get("decay_tau_s", 0.25))
        self.foot_recover_max_rad_s = float(fh.get("recover_max_rad_s", 4.0))
        if not (math.isfinite(self.foot_hold_tau_s) and self.foot_hold_tau_s >= 0.0
                and math.isfinite(self.foot_recover_max_rad_s) and self.foot_recover_max_rad_s >= 0.0):
            raise ValueError("foot_orientation_hold requires finite decay_tau_s >= 0 and recover_max_rad_s >= 0")
        b2 = c.get("arm_two_view_bridge") or {"enabled": False}
        self.arm_bridge_enabled = bool(b2.get("enabled", False))
        self.arm_bridge_max_reproj = float(b2.get("max_reproj_px", 5.0))
        self.arm_bridge_len_lo = float(b2.get("length_ratio_min", 0.70))
        self.arm_bridge_len_hi = float(b2.get("length_ratio_max", 1.30))
        self.arm_bridge_max_speed = float(b2.get("max_speed_m_s", 4.0))
        mb = b2.get("max_bridge_s", None)
        self.arm_bridge_max_s: float | None = None if mb is None else float(mb)
        if self.arm_bridge_enabled:
            if not (self.arm_bridge_max_reproj > 0.0 and 0.0 < self.arm_bridge_len_lo < 1.0 < self.arm_bridge_len_hi
                    and self.arm_bridge_max_speed > 0.0):
                raise ValueError("invalid arm_two_view_bridge thresholds")
            if self.arm_bridge_max_s is not None and not (math.isfinite(self.arm_bridge_max_s) and self.arm_bridge_max_s > 0.0):
                raise ValueError("arm_two_view_bridge.max_bridge_s must be > 0 or null")
        tb2 = c.get("trunk_two_view_bridge") or {"enabled": False}
        self.trunk_bridge_enabled = bool(tb2.get("enabled", False))
        self.trunk_bridge_max_reproj = float(tb2.get("max_reproj_px", 5.0))
        self.trunk_bridge_min_3v_anchors = int(tb2.get("min_3v_anchors", 2))
        self.trunk_bridge_len_lo = float(tb2.get("length_ratio_min", 0.65))
        self.trunk_bridge_len_hi = float(tb2.get("length_ratio_max", 1.35))
        self.trunk_bridge_max_speed = float(tb2.get("max_speed_m_s", 4.0))
        tmb = tb2.get("max_bridge_s", 1.5)
        self.trunk_bridge_max_s: float | None = None if tmb is None else float(tmb)
        if self.trunk_bridge_enabled:
            if not (self.trunk_bridge_max_reproj > 0.0 and 1 <= self.trunk_bridge_min_3v_anchors <= 3
                    and 0.0 < self.trunk_bridge_len_lo < 1.0 < self.trunk_bridge_len_hi
                    and self.trunk_bridge_max_speed > 0.0):
                raise ValueError("invalid trunk_two_view_bridge thresholds")
            if self.trunk_bridge_max_s is not None and not (
                    math.isfinite(self.trunk_bridge_max_s) and self.trunk_bridge_max_s > 0.0):
                raise ValueError("trunk_two_view_bridge.max_bridge_s must be > 0 or null")
        self.arm_release_blend_s = float(c.get("arm_release_blend_s", 0.0))
        if not (math.isfinite(self.arm_release_blend_s) and self.arm_release_blend_s >= 0.0):
            raise ValueError("arm_release_blend_s must be finite and >= 0")
        mv = c.get("max_joint_vel_rad_s", None)
        self.max_joint_vel_rad_s: float | None = None if mv is None or float(mv) <= 0.0 else float(mv)
        if mv is not None and not math.isfinite(float(mv)):
            raise ValueError("max_joint_vel_rad_s must be finite or null")
        self.wrist_iterations = int(c.get("wrist_iterations", 0))
        wrist_tpls = list(rcfg.get("wrist_joints") or ())
        self._has_wrists = bool(wrist_tpls)
        if self.arm_gate is not None and self.wrist_iterations != 0:
            raise ValueError("arm_gate arm_freeze requires wrist_iterations 0 (untracked wrists), as in the old stream")
        if self.wrist_iterations > 0 and not self._has_wrists:
            raise ValueError("wrist_iterations > 0 requires robot.wrist_joints to be configured")
        hand_off_cfg = c.get("hand_frame_to_wrist_link")
        if hand_off_cfg is not None:
            self.hand_offset = {s: np.asarray(hand_off_cfg[s], dtype=np.float64) for s in SIDES}
            for s in SIDES:
                R = self.hand_offset[s]
                if R.shape != (3, 3) or not np.allclose(R.T @ R, np.eye(3), atol=1e-9) or np.linalg.det(R) < 0.0:
                    raise ValueError("hand_frame_to_wrist_link must be proper rotation matrices")
        else:
            if self.wrist_iterations > 0:
                raise ValueError("wrist_iterations > 0 requires hand_frame_to_wrist_link")
            self.hand_offset = {s: np.eye(3, dtype=np.float64) for s in SIDES}
        self._build_tasks()
        self.last_diagnostics = StepDiagnostics()
        self.reset()

    # ---- construction ------------------------------------------------------------------------------------------------
    def _build_tasks(self) -> None:
        c, rcfg, m = self.cfg, self.cfg["robot"], self.model
        b = rcfg["bodies"]
        self.b_pelvis, self.b_torso = str(b["pelvis"]), str(b["torso"])
        self.b_knee = {s: body_name(b["knee"], s) for s in SIDES}
        self.b_foot = {s: body_name(b["foot"], s) for s in SIDES}
        self.b_elbow = {s: body_name(b["elbow"], s) for s in SIDES}
        self.b_hand = {s: body_name(b["hand"], s) for s in SIDES}
        lm = float(c["task_lm_damping"])
        mk = lambda n, p, o: mink.FrameTask(n, "body", position_cost=p, orientation_cost=o, lm_damping=lm)  # noqa
        scales = {}
        for key in ("pelvis_orientation_axis_scale", "torso_orientation_axis_scale", "foot_orientation_axis_scale"):
            v = np.asarray(c.get(key, [1.0, 1.0, 1.0]), dtype=np.float64)
            if v.shape != (3,) or not np.all(np.isfinite(v)) or np.any(v < 0.0):
                raise ValueError(f"{key} must be a finite non-negative 3-vector [local x, y, z]")
            scales[key] = v
        self.configuration = mink.Configuration(m)
        self.t_pelvis = mk(self.b_pelvis, c["pelvis_position_cost"], c["pelvis_orientation_cost"])
        self.t_pelvis.cost[3:] *= scales["pelvis_orientation_axis_scale"]   # residual rows 3:6 = local rotation axes
        self.t_torso = mk(self.b_torso, 0.0, c["torso_orientation_cost"])
        self.t_torso.cost[3:] *= scales["torso_orientation_axis_scale"]
        self.t_knee = {s: mk(self.b_knee[s], c["knee_position_cost"], 0.0) for s in SIDES}
        self.t_foot = {s: mk(self.b_foot[s], c["foot_position_cost"], c["foot_orientation_cost"]) for s in SIDES}
        for s in SIDES:
            self.t_foot[s].cost[3:] *= scales["foot_orientation_axis_scale"]
        self.t_elbow = {s: mk(self.b_elbow[s], c["elbow_position_cost"], 0.0) for s in SIDES}
        self.t_hand = {s: mk(self.b_hand[s], c["wrist_position_cost"], 0.0) for s in SIDES}
        self.t_posture = mink.PostureTask(m, cost=c["posture_cost"])
        self.t_posture.set_target(self._stance_q(0.0))
        self.limits = [mink.ConfigurationLimit(m)]
        self.override_limit = None
        if self._limit_overrides:
            ov_names = list(self._limit_overrides)
            self.override_limit = _JointBoxLimit(m, ov_names)
            self.override_limit.set_bounds(
                [self._limit_overrides[n][0] for n in ov_names],
                [self._limit_overrides[n][1] for n in ov_names],
            )
            self.limits.append(self.override_limit)
        self.vel_limit = _JointBoxLimit(m, list(self.spec.joint_names)) if self.max_joint_vel_rad_s is not None else None
        self.collision_limit = None
        col = c.get("self_collision_avoidance") or {}
        if bool(col.get("enabled", False)):
            pairs = collision_group_geom_pairs(m, rcfg["collision_body_groups"], rcfg["collision_group_pairs"])
            if pairs:
                self.collision_limit = mink.CollisionAvoidanceLimit(
                    m, geom_pairs=pairs, gain=float(col["gain"]),
                    minimum_distance_from_collisions=float(col["minimum_distance_m"]),
                    collision_detection_distance=float(col["detection_distance_m"]))
                self.limits.append(self.collision_limit)
        self.arm_limits = {}
        self._arm_qadr: dict[str, np.ndarray] = {}
        for s in SIDES:
            names = [body_name(t, s) for t in rcfg["arm_joints"]]
            self.arm_limits[s] = mink.VelocityLimit(m, {n: 0.0 for n in names})
            self._arm_qadr[s] = np.array([m.jnt_qposadr[m.joint(n).id] for n in names], dtype=np.int64)
        self._wd = mujoco.MjData(m)
        self._jr = np.zeros((3, m.nv))
        self._wrist_body = {s: m.body(self.b_hand[s]).id for s in SIDES}
        wrist_tpls = list(rcfg.get("wrist_joints") or ())
        if wrist_tpls:
            wj = {s: [m.joint(body_name(t, s)).id for t in wrist_tpls] for s in SIDES}
            self._wrist_dof = {s: m.jnt_dofadr[wj[s]].copy() for s in SIDES}
            self._wrist_qadr = {s: m.jnt_qposadr[wj[s]].copy() for s in SIDES}
            self._wrist_rng = {s: m.jnt_range[wj[s]].copy() for s in SIDES}
        else:
            self._wrist_dof = {s: np.empty(0, dtype=np.int32) for s in SIDES}
            self._wrist_qadr = {s: np.empty(0, dtype=np.int32) for s in SIDES}
            self._wrist_rng = {s: np.empty((0, 2), dtype=np.float64) for s in SIDES}

    def _stance_q(self, yaw: float) -> np.ndarray:
        return np.r_[0.0, 0.0, self.geom.pelvis_rest_z, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2), self.posture_q]

    @property
    def pelvis_rest_z(self) -> float:
        return self.geom.pelvis_rest_z

    @property
    def scale(self) -> float | None:
        r = self.calibration.result
        return None if r is None else r.scale

    # ---- state -------------------------------------------------------------------------------------------------------
    def reset(self) -> None:
        self.calibration.reset()
        self._t_prev: float | None = None
        self._reset_ik_state()

    def _reset_ik_state(self) -> None:
        self._origin_h: np.ndarray | None = None
        self._dirs: dict[str, np.ndarray] = {}
        self._foot_R = {s: np.eye(3) for s in SIDES}
        self._foot_R_rel = {s: np.eye(3) for s in SIDES}
        self._foot_held = {s: False for s in SIDES}
        self._foot_recovering = {s: False for s in SIDES}
        self._hand_R = {s: np.eye(3) for s in SIDES}
        self._clear = 0.0
        self._yaw = 0.0
        q0 = self._stance_q(0.0)
        self._q_out = q0.copy()                      # last published pose (held on invalid frames)
        self._q_stance = q0.copy()
        self._t_calib_end = -math.inf
        self._t_last_track: float | None = None
        self._ref_for_dq: tuple[float, np.ndarray] | None = None
        self._arm_was_frozen = {s: False for s in SIDES}
        self._arm_blend: dict[str, tuple[float, np.ndarray]] = {}
        self._arm_last_pos: dict[int, tuple[float, np.ndarray]] = {}
        self._arm_last_3v_t: dict[int, float] = {}
        self._trunk_last_pos: dict[int, tuple[float, np.ndarray]] = {}
        self._trunk_last_3v_t: dict[int, float] = {}
        self.configuration.update(q0)

    # ---- helpers -----------------------------------------------------------------------------------------------------
    def _eval_trunk_bridge(self, sk: Skeleton3D) -> tuple[tuple[str, ...], tuple[int, ...]]:
        """Evaluate post-calibration 2-view trunk bridge candidates without mutating `_trunk_last_pos` for
        bridged corners yet (committed only if OperatorCalibration accepts the frame)."""
        if not self.trunk_bridge_enabled:
            return (), ()
        p_raw = np.asarray(sk.points_m, dtype=np.float64)
        nv_raw = np.asarray(sk.n_views)
        rp_raw = np.asarray(sk.reproj_px, dtype=np.float64)
        raw_ok = np.asarray(sk.valid, dtype=bool) & np.all(np.isfinite(p_raw), axis=1)
        keep_3v = raw_ok & (nv_raw >= self.min_views)
        t_s = float(sk.t_capture_s)

        trunk_pairs = [(name, KP[name]) for name in TRUNK_CORNER_NAMES]
        for _, idx in trunk_pairs:
            if keep_3v[idx]:
                self._trunk_last_pos[idx] = (t_s, p_raw[idx].copy())
                self._trunk_last_3v_t[idx] = t_s

        if sk.tracking_state == "LOST" or self.calibration.state != "calibrated":
            return (), ()
        res_trunk = self.calibration.result
        if res_trunk is None:
            return (), ()

        n_3v = sum(1 for _, idx in trunk_pairs if keep_3v[idx])
        missing = [(name, idx) for name, idx in trunk_pairs if not keep_3v[idx]]
        if not missing or n_3v < self.trunk_bridge_min_3v_anchors:
            return (), ()

        for _, idx in missing:
            if not (raw_ok[idx] and int(nv_raw[idx]) >= 2):
                return (), ()
            rp = float(rp_raw[idx])
            if not (math.isfinite(rp) and rp <= self.trunk_bridge_max_reproj):
                return (), ()
            if self.trunk_bridge_max_s is not None:
                t3 = self._trunk_last_3v_t.get(idx)
                if t3 is None or (t_s - t3) > self.trunk_bridge_max_s:
                    return (), ()
            prev = self._trunk_last_pos.get(idx)
            if prev is not None:
                dt = t_s - prev[0]
                if dt > 1e-6 and float(np.linalg.norm(p_raw[idx] - prev[1])) / dt > self.trunk_bridge_max_speed:
                    return (), ()

        ls, rs = p_raw[KP["left_shoulder"]], p_raw[KP["right_shoulder"]]
        lh, rh = p_raw[KP["left_hip"]], p_raw[KP["right_hip"]]
        med_hw = res_trunk.segment_lengths_m.get("hip_width")
        med_sw = res_trunk.segment_lengths_m.get("shoulder_width")
        med_tl = float(res_trunk.torso_length_m)
        if not (med_hw is not None and med_hw > 1e-6 and med_sw is not None and med_sw > 1e-6
                and math.isfinite(med_tl) and med_tl > 1e-6):
            return (), ()
        hw = float(np.linalg.norm(lh - rh))
        sw = float(np.linalg.norm(ls - rs))
        tl = float(np.linalg.norm(0.5 * (ls + rs) - 0.5 * (lh + rh)))
        lo_r, hi_r = self.trunk_bridge_len_lo, self.trunk_bridge_len_hi
        if not (lo_r * med_hw <= hw <= hi_r * med_hw
                and lo_r * med_sw <= sw <= hi_r * med_sw
                and lo_r * med_tl <= tl <= hi_r * med_tl):
            return (), ()

        return tuple(name for name, _ in missing), tuple(idx for _, idx in missing)

    def _motion_skeleton(self, sk: Skeleton3D, *, allow_arm_bridge: bool = False,
                         bridged_trunk_indices: tuple[int, ...] = ()) -> Skeleton3D:
        """Copy in which points with fewer than min_views supporting views are invalid (never new motion).
        Post-calibration, optional quality bridges upgrade validated 2-view trunk corners (`trunk_two_view_bridge`)
        and 2-view elbows/wrists (`arm_two_view_bridge`) without altering their reported `n_views`."""
        p_raw = np.asarray(sk.points_m, dtype=np.float64)
        nv_raw = np.asarray(sk.n_views)
        rp_raw = np.asarray(sk.reproj_px, dtype=np.float64)
        raw_ok = np.asarray(sk.valid, dtype=bool) & np.all(np.isfinite(p_raw), axis=1)
        keep = raw_ok & (nv_raw >= self.min_views)
        t_s = float(sk.t_capture_s)

        for idx in bridged_trunk_indices:
            if raw_ok[idx] and int(nv_raw[idx]) >= 2:
                keep[idx] = True
                self._trunk_last_pos[idx] = (t_s, p_raw[idx].copy())

        res = self.calibration.result if allow_arm_bridge else None
        if self.arm_bridge_enabled and res is not None:
            min_cal_n = int(self.arm_gate.cfg["min_calibration_samples"]) if self.arm_gate is not None else 3
            for s in SIDES:
                for parent_name, child_name, seg_key in (
                    (f"{s}_shoulder", f"{s}_elbow", f"{s}_upper_arm"),
                    (f"{s}_elbow", f"{s}_wrist", f"{s}_forearm"),
                ):
                    p_idx, c_idx = KP[parent_name], KP[child_name]
                    if keep[c_idx]:
                        self._arm_last_pos[c_idx] = (t_s, p_raw[c_idx].copy())
                        self._arm_last_3v_t[c_idx] = t_s
                        continue
                    if not (raw_ok[c_idx] and int(nv_raw[c_idx]) >= 2 and keep[p_idx]):
                        continue
                    rp = float(rp_raw[c_idx])
                    if not (math.isfinite(rp) and rp <= self.arm_bridge_max_reproj):
                        continue
                    med = res.segment_lengths_m.get(seg_key)
                    cnt = res.segment_sample_counts.get(seg_key, 0)
                    if med is None or cnt < min_cal_n:
                        continue
                    bone = float(np.linalg.norm(p_raw[c_idx] - p_raw[p_idx]))
                    if not (self.arm_bridge_len_lo * med <= bone <= self.arm_bridge_len_hi * med):
                        continue
                    if self.arm_bridge_max_s is not None:
                        t3 = self._arm_last_3v_t.get(c_idx)
                        if t3 is None or (t_s - t3) > self.arm_bridge_max_s:
                            continue
                    prev = self._arm_last_pos.get(c_idx)
                    if prev is not None:
                        dt = t_s - prev[0]
                        if dt > 1e-6 and float(np.linalg.norm(p_raw[c_idx] - prev[1])) / dt > self.arm_bridge_max_speed:
                            continue
                    keep[c_idx] = True
                    self._arm_last_pos[c_idx] = (t_s, p_raw[c_idx].copy())
        pts = np.where(keep[:, None], p_raw, np.nan)
        return Skeleton3D(seq=sk.seq, t_capture_s=sk.t_capture_s, points_m=pts, valid=keep,
                          n_views=np.where(keep, nv_raw, 0), reproj_px=np.where(keep, rp_raw, np.nan),
                          tracking_state=sk.tracking_state, filtered=sk.filtered, backend=sk.backend)

    def _reference(self, sk: Skeleton3D, q: np.ndarray, dq: np.ndarray, status: str) -> RobotReference:
        return RobotReference(seq=int(sk.seq), t_capture_s=float(sk.t_capture_s), t_host_publish_s=math.nan,
                              root_pos_m=q[0:3].copy(), root_quat_wxyz=q[3:7].copy(), joint_pos_rad=q[7:].copy(),
                              root_lin_vel_m_s=dq[0:3].copy(), root_ang_vel_rad_s=dq[3:6].copy(),
                              joint_vel_rad_s=dq[6:].copy(), status=status, source=self.name)

    def _velocity(self, q: np.ndarray, t_s: float) -> np.ndarray:
        dq = np.zeros(6 + self.n_joints)
        if self._ref_for_dq is not None:
            t0, q0 = self._ref_for_dq
            dt = t_s - t0
            dq[:3] = (q[:3] - q0[:3]) / dt
            r0, r1 = rotation_from_quat_wxyz(q0[3:7]), rotation_from_quat_wxyz(q[3:7])
            dq[3:6] = (r0.inv() * r1).as_rotvec() / dt
            dq[6:] = (q[7:] - q0[7:]) / dt
        return dq

    def _hold(self, sk, diag: StepDiagnostics, t0: float, *reasons: str) -> RobotReference:
        diag.status = "no_valid_reference"
        diag.reasons = tuple(reasons)
        diag.solve_ms = 1e3 * (time.perf_counter() - t0)
        self.last_diagnostics = diag
        return self._reference(sk, self._q_out, np.zeros(6 + self.n_joints), "no_valid_reference")

    def _solve_wrists(self, q: np.ndarray, sides: list[str]) -> np.ndarray:
        """Turn only the wrist roll / pitch / yaw joints of `sides` towards the hand frames (damped Gauss-Newton)."""
        if self.wrist_iterations <= 0 or not sides or not self._has_wrists:
            return q.copy()
        m, d = self.model, self._wd
        d.qpos[:] = q
        lam = float(self.cfg["wrist_damping"])
        for _ in range(self.wrist_iterations):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            for s in sides:
                b = self._wrist_body[s]
                target = self._hand_R[s] @ self.hand_offset[s]
                e = Rotation.from_matrix(target @ d.xmat[b].reshape(3, 3).T).as_rotvec()       # world frame
                mujoco.mj_jacBody(m, d, None, self._jr, b)
                J = self._jr[:, self._wrist_dof[s]]
                step = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), e)
                qa, rng = self._wrist_qadr[s], self._wrist_rng[s]
                d.qpos[qa] = np.clip(d.qpos[qa] + step, rng[:, 0], rng[:, 1])
        return d.qpos.copy()

    # ---- one frame ---------------------------------------------------------------------------------------------------
    def step(self, skeleton: Skeleton3D) -> RobotReference:
        t0 = time.perf_counter()
        p_all = np.asarray(skeleton.points_m, dtype=np.float64)
        if p_all.shape != (NUM_KEYPOINTS, 3):
            raise ValueError(f"points_m must be ({NUM_KEYPOINTS}, 3)")
        t_s = float(skeleton.t_capture_s)
        if not math.isfinite(t_s) or (self._t_prev is not None and not t_s > self._t_prev):
            raise ValueError("t_capture_s must be finite and strictly increasing")
        self._t_prev = t_s
        bridged_trunk_names, bridged_trunk_indices = self._eval_trunk_bridge(skeleton)
        obs = self.calibration.observe(skeleton, bridged_trunk_indices=bridged_trunk_indices)
        diag = StepDiagnostics(calibration_state=obs.state, calibration=obs)
        if obs.recalibrated is not None:
            self._reset_ik_state()
            bridged_trunk_names, bridged_trunk_indices = (), ()
        post_cal = bool(obs.calibrated and not obs.just_calibrated)
        active_trunk_idx = bridged_trunk_indices if (post_cal and obs.frame_accepted) else ()
        sk = self._motion_skeleton(skeleton, allow_arm_bridge=post_cal, bridged_trunk_indices=active_trunk_idx)
        diag.trunk_bridged = bridged_trunk_names if active_trunk_idx else ()
        frames, frame_reasons = self.frames_builder.build_with_reasons(sk)
        diag.body_frames, diag.body_frame_reasons = frames, frame_reasons
        p = sk.points_m

        if not obs.calibrated or obs.just_calibrated:                      # calibration phase: stance, never tracked
            lh, rh = p[KP["left_hip"]], p[KP["right_hip"]]
            if np.all(np.isfinite(lh)) and np.all(np.isfinite(rh)) and np.all(np.isfinite(p[[KP["left_shoulder"],
                                                                                             KP["right_shoulder"]]])):
                lat = lh - rh
                self._yaw = float(math.atan2(lat[1], lat[0]) - math.pi / 2)
            q = self._stance_q(self._yaw)
            self.configuration.update(q)
            self._q_out = self._q_stance = q
            self._t_calib_end = t_s
            self._ref_for_dq = (t_s, q.copy())
            diag.status, diag.held_groups, diag.reasons = "calibrating", ("calibration",), obs.reasons
            diag.solve_ms = 1e3 * (time.perf_counter() - t0)
            self.last_diagnostics = diag
            return self._reference(skeleton, q, np.zeros(6 + self.n_joints), "calibrating")

        if skeleton.tracking_state == "LOST":
            return self._hold(skeleton, diag, t0, "skeleton_lost")
        if not obs.frame_accepted:
            return self._hold(skeleton, diag, t0, *obs.reasons)
        Rp = rotation_matrix(frames.poses["pelvis"])
        Rt = rotation_matrix(frames.poses["torso"])
        if Rp is None or Rt is None:
            return self._hold(skeleton, diag, t0, "trunk_frames_unknown",
                              *(f"{k}:{v}" for k, v in frame_reasons.items() if k in ("pelvis", "torso")))

        held: list[str] = []
        res = self.calibration.result
        scale = res.scale
        # ---- arm gate ----
        rejected: list[str] = []
        if self.arm_gate is not None:
            gate = self.arm_gate.inspect(p, res)
            diag.arm_gate = gate
            rejected = [s for s in SIDES if gate[s]["reasons"]]
        diag.arm_rejected = tuple(rejected)

        # ---- limb directions, foot and hand frames ----
        seg: dict[str, np.ndarray | None] = {}
        dt_step = (t_s - self._t_last_track) if self._t_last_track is not None else 0.02
        dt_step = max(0.0, min(dt_step, 0.5))
        Rz_pelvis = _pelvis_yaw_R(Rp) if self.foot_hold_enabled else None
        for s in SIDES:
            for name, a, b in LIMB_SEGMENTS:
                key = f"{s}_{name}"
                u = _unit(p[KP[f"{s}_{b}"]] - p[KP[f"{s}_{a}"]])
                if u is None:
                    held.append(key)
                    u = self._dirs.get(key)
                else:
                    self._dirs[key] = u
                seg[key] = u
            Rf = rotation_matrix(frames.poses[f"{s}_foot"])
            if self.foot_hold_enabled:
                assert Rz_pelvis is not None
                if Rf is not None:
                    if (self._foot_held[s] or self._foot_recovering[s]) and self.foot_recover_max_rad_s > 0.0 and dt_step > 0.0:
                        rv = Rotation.from_matrix(self._foot_R[s].T @ Rf).as_rotvec()
                        ang = float(np.linalg.norm(rv))
                        max_step = self.foot_recover_max_rad_s * dt_step
                        if ang > max_step + 1e-9:
                            self._foot_R[s] = self._foot_R[s] @ Rotation.from_rotvec(rv * (max_step / ang)).as_matrix()
                            self._foot_recovering[s] = True
                        else:
                            self._foot_R[s] = Rf
                            self._foot_recovering[s] = False
                    else:
                        self._foot_R[s] = Rf
                        self._foot_recovering[s] = False
                    self._foot_R_rel[s] = Rz_pelvis.T @ self._foot_R[s]
                    self._foot_held[s] = False
                else:
                    held.append(f"{s}_foot")
                    self._foot_held[s] = True
                    if self.foot_hold_tau_s > 0.0 and dt_step > 0.0:
                        rv_rel = Rotation.from_matrix(self._foot_R_rel[s]).as_rotvec()
                        decay = math.exp(-dt_step / self.foot_hold_tau_s)
                        self._foot_R_rel[s] = Rotation.from_rotvec(rv_rel * decay).as_matrix()
                    else:
                        self._foot_R_rel[s] = np.eye(3)
                    # Hold relative to current horizontal pelvis yaw so turning does not wind up hip yaw.
                    self._foot_R[s] = Rz_pelvis @ self._foot_R_rel[s]
            else:
                if Rf is not None:
                    self._foot_R[s] = Rf
                else:
                    held.append(f"{s}_foot")
            Rh = rotation_matrix(frames.poses[f"{s}_hand"])
            if Rh is not None:
                self._hand_R[s] = Rh
            else:
                held.append(f"{s}_hand")

        # ---- robot targets relative to the pelvis origin ----
        g = self.geom
        rel: dict[str, np.ndarray] = {}
        torso_rel = Rp @ g.torso_off
        for s in SIDES:
            hip = Rp @ g.hip_off[s]
            if seg[f"{s}_thigh"] is not None and seg[f"{s}_shank"] is not None:
                knee = hip + g.lengths[s]["thigh"] * seg[f"{s}_thigh"]
                ankle = knee + g.lengths[s]["shank"] * seg[f"{s}_shank"]
                rel[f"{s}_knee"] = knee
                rel[f"{s}_foot"] = ankle + self._foot_R[s] @ g.ankle_roll_off[s]
            sh = torso_rel + Rt @ g.sh_off[s]
            if seg[f"{s}_upper"] is not None and seg[f"{s}_fore"] is not None:
                elbow = sh + g.lengths[s]["upper"] * seg[f"{s}_upper"]
                rel[f"{s}_elbow"] = elbow
                rel[f"{s}_hand"] = elbow + g.lengths[s]["fore"] * seg[f"{s}_fore"]

        # ---- root: scaled mid-hip displacement; height from the sole clearance ----
        mid_hip = frames.poses["pelvis"].position_m
        robot_mid_hip_rel = Rp @ (0.5 * (g.hip_off["left"] + g.hip_off["right"]))
        if self._origin_h is None:
            self._origin_h = mid_hip[:2].copy()
        xy = scale * (mid_hip[:2] - self._origin_h) - robot_mid_hip_rel[:2]
        sole_h = [p[KP[f"{s}_{n}"]][2] for s in SIDES for n in ("heel", "big_toe", "small_toe")
                  if np.all(np.isfinite(p[KP[f"{s}_{n}"]]))]
        if sole_h:
            offset = res.floor_offset_m if bool(self.cfg["apply_floor_offset"]) and math.isfinite(res.floor_offset_m) \
                else 0.0
            self._clear = max(0.0, float(min(sole_h)) - offset)
        sole_r = [(rel[f"{s}_foot"] + g.sole_local[s] @ self._foot_R[s].T)[:, 2].min() for s in SIDES
                  if f"{s}_foot" in rel]
        z = self._clear - min(sole_r) if sole_r else float(self._q_out[2])
        P = np.array([xy[0], xy[1], z])

        # ---- tasks ----
        SE3 = lambda R, t: mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R), t)    # noqa: E731
        self.t_pelvis.set_target(SE3(Rp, P))
        self.t_torso.set_target(SE3(Rt, P + torso_rel))
        tasks = [self.t_pelvis, self.t_torso, self.t_posture]
        pos_only = []
        for s in SIDES:
            if f"{s}_knee" in rel:
                self.t_foot[s].set_target(SE3(self._foot_R[s], P + rel[f"{s}_foot"]))
                pos_only.append((self.t_knee[s], self.b_knee[s], P + rel[f"{s}_knee"]))
                tasks += [self.t_knee[s], self.t_foot[s]]
            if f"{s}_elbow" in rel and s not in rejected:
                pos_only += [(self.t_elbow[s], self.b_elbow[s], P + rel[f"{s}_elbow"]),
                             (self.t_hand[s], self.b_hand[s], P + rel[f"{s}_hand"])]
                tasks += [self.t_elbow[s], self.t_hand[s]]
        if self.arm_release_blend_s > 0.0:
            for s in rejected:
                if s in self._arm_blend:
                    qa = self._arm_qadr[s]
                    q_sync = self.configuration.q.copy()
                    q_sync[qa] = self._q_out[qa]
                    self.configuration.update(q_sync)
                    self._arm_blend.pop(s, None)
        limits = self.limits + [self.arm_limits[s] for s in rejected]
        q_warm = self.configuration.q.copy()
        vel_active = False
        if self.vel_limit is not None and dt_step > 1e-6 and self._t_last_track is not None:
            half_w = self.max_joint_vel_rad_s * dt_step
            q_c = q_warm[self.vel_limit.qadr]
            self.vel_limit.set_bounds(np.maximum(self.lo, q_c - half_w), np.minimum(self.hi, q_c + half_w))
            limits = limits + [self.vel_limit]
            vel_active = True
        solver = str(self.cfg["ik_solver"])
        damping = float(self.cfg["ik_damping"])

        def _run_ik(active_limits) -> None:
            for _ in range(int(self.cfg["ik_iterations"])):
                # Mink's SE(3) log couples translation with rotation unless position-only targets use the current FK
                # rotation (S45c note).
                for task, body, pos in pos_only:
                    cur = self.configuration.get_transform_frame_to_world(body, "body").rotation()
                    task.set_target(mink.SE3.from_rotation_and_translation(cur, pos))
                v = mink.solve_ik(self.configuration, tasks, 1.0, solver=solver, damping=damping, limits=active_limits)
                self.configuration.integrate_inplace(v, 1.0)

        try:
            _run_ik(limits)
        except mink.NoSolutionFound:
            self.configuration.update(q_warm)
            if vel_active:
                try:
                    _run_ik(limits[:-1])
                except mink.NoSolutionFound:
                    self.configuration.update(q_warm)
                    diag.held_groups = tuple(held) + ("ik_infeasible",)
                    return self._hold(skeleton, diag, t0, "ik_infeasible")
            else:
                diag.held_groups = tuple(held) + ("ik_infeasible",)
                return self._hold(skeleton, diag, t0, "ik_infeasible")
        cost_sq = 0.0
        for task in tasks:
            if task is self.t_posture:
                continue
            w = np.asarray(task.cost, dtype=np.float64) * np.asarray(task.compute_error(self.configuration))
            cost_sq += float(np.dot(w, w))
        q = self._solve_wrists(self.configuration.q, [s for s in SIDES if f"{s}_elbow" in rel and s not in rejected])
        self.configuration.update(q)
        if not np.all(np.isfinite(q)):
            raise RuntimeError("keypoint IK returned non-finite values")
        if np.any(q[7:] < self.lo - LIMIT_TOLERANCE_RAD) or np.any(q[7:] > self.hi + LIMIT_TOLERANCE_RAD):
            raise RuntimeError("keypoint IK left the joint limits")
        q = q.copy()
        q[7:] = np.clip(q[7:], self.lo, self.hi)            # numerical excursions <= 1e-4 rad only (checked above)
        q[3:7] /= np.linalg.norm(q[3:7])
        a = (t_s - self._t_calib_end) / max(float(self.cfg["startup_blend_s"]), 1e-9)
        if a < 1.0:                                         # start-up ramp from the calibration stance
            st = self._q_stance
            q_out = q.copy()
            q_out[:3] = st[:3] + a * (q[:3] - st[:3])
            q_out[7:] = st[7:] + a * (q[7:] - st[7:])
            r0, r1 = rotation_from_quat_wxyz(st[3:7]), rotation_from_quat_wxyz(q[3:7])
            q_out[3:7] = quat_wxyz_from_rotation(r0 * Rotation.from_rotvec(a * (r0.inv() * r1).as_rotvec()))
            q = q_out
            held.append("blend")
        if self.arm_release_blend_s > 0.0:
            for s in SIDES:
                qa = self._arm_qadr[s]
                if s in rejected:
                    self._arm_was_frozen[s] = True
                    self._arm_blend.pop(s, None)
                else:
                    if self._arm_was_frozen[s]:
                        self._arm_blend[s] = (t_s, self._q_out[qa].copy())
                        self._arm_was_frozen[s] = False
                    if s in self._arm_blend:
                        tb, qb0 = self._arm_blend[s]
                        u_b = (t_s - tb) / self.arm_release_blend_s
                        if u_b >= 1.0:
                            self._arm_blend.pop(s, None)
                        else:
                            q[qa] = qb0 + u_b * (q[qa] - qb0)
                            held.append(f"{s}_arm_release_blend")
        held += [f"{s}_arm_quality_{self.arm_gate_mode}" for s in rejected]
        dq = self._velocity(q, t_s)
        self._q_out = q
        self._t_last_track = t_s
        self._ref_for_dq = (t_s, q.copy())
        diag.status = "tracking"
        diag.held_groups = tuple(held)
        diag.ik_task_cost = float(math.sqrt(max(cost_sq, 0.0)))
        diag.solve_ms = 1e3 * (time.perf_counter() - t0)
        self.last_diagnostics = diag
        return self._reference(skeleton, q, dq, "tracking")


def retarget_skeletons(skeletons, retargeter: KeypointIKRetargeter | None = None) -> dict:
    """Offline driver (identical to streaming: frames fed one at a time after reset()). Returns q (T, 7+n),
    dq (T, 6+n) (plus legacy q36/dq35 aliases when n == 29), status (T,) str, solve_ms (T,), held, references."""
    rt = retargeter if retargeter is not None else KeypointIKRetargeter()
    rt.reset()
    refs, held, ms = [], [], []
    for sk in skeletons:
        refs.append(rt.step(sk))
        held.append(rt.last_diagnostics.held_groups)
        ms.append(rt.last_diagnostics.solve_ms)
    q = np.array([r.to_q() for r in refs])
    dq = np.array([r.to_dq() for r in refs])
    out = dict(q=q, dq=dq, status=np.array([r.status for r in refs]), solve_ms=np.array(ms), held=held,
               references=refs)
    if rt.n_joints == N_JOINTS:
        out["q36"] = q
        out["dq35"] = dq
    return out


__all__ = ["KeypointIKRetargeter", "ArmObservationGate", "StepDiagnostics", "retarget_skeletons"]
