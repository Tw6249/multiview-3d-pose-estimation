"""Ported from outputs/third_party/GMR/general_motion_retargeting/motion_retarget.py (YanjieZe/GMR git
25f56db79ac411258b377b6d4ccba0c8ff3372ac, MIT License, Copyright 2025 Yanjieze; clone of 2026-11-11). Changes: only the
per-frame core of GeneralMotionRetargeting is ported (scale_human_data, offset_human_data, apply_ground_offset,
update_targets, the two-stage solve loop with its error-decrease stop rule); GMR's package cannot be imported in the
vision runtime (it imports `rich`, and its __init__ also needs loop_rate_limiters / imageio / torch-side modules), and a
separate venv would not give an in-process Retargeter. The port reproduces GMR's own golden regression
(tests/data/golden_qpos_unitree_g1.npy, smplx_to_g1 + g1_mocap_29dof.xml) to 2e-9 (test_gmr_core.py). Additions for
g1_teleop: bodies may be absent per frame (their tasks are dropped); a body without an orientation becomes a
position-only task whose target rotation is the link's current rotation (GMR always has a rotation; mink's SE(3) error
couples translation and rotation otherwise); rotation weights scaled per body (orientation quality); extra limits per
solve; integration dt is a parameter (GMR uses model.opt.timestep).

GMR backend (route 4A, 重构方案 §4.2): Skeleton3D -> BodyFrames -> human_data -> GMR two-stage Mink IK -> RobotReference.

Input    step(Skeleton3D): golden-27 points (27, 3) in W metres (+X fwd, +Y left, +Z up, floor z = 0); NaN / valid False
         = unobserved; points with fewer than min_views_for_new_motion supporting views are treated as unobserved;
         t_capture_s camera PTP seconds, strictly increasing.
Output   contracts RobotReference (source "gmr"): root_pos_m (W, z = pelvis height), root_quat_wxyz (W), joint_pos_rad
         (29, SDK order, within the robot spec limits), root_lin_vel_m_s (W), root_ang_vel_rad_s (pelvis frame),
         joint_vel_rad_s (backward differences against the newest calibrating / tracking output, unfiltered);
         t_capture_s = the skeleton's, t_host_publish_s NaN. Status semantics of retargeting/interfaces.py:
           "calibrating"        operator calibration not finished: posture-default stance at the hip-line heading,
                                dq = 0, never to be tracked.
           "tracking"           solution from this frame's observations (also during the start-up blend).
           "no_valid_reference" skeleton LOST, frame rejected by the calibrated-body checks, pelvis / torso frame
                                unknown or the QP failed: last output held, dq = 0, never to be tracked.
         last_diagnostics (GmrStepDiagnostics): held limbs, iterations per stage, active task costs, velocity-limited
         joints, timing (solve_ms = targets + IK; total_ms = whole step).
Method   1. Operator calibration (operator_calibration.py, same configuration as keypoint_ik through
            configs/retarget_gmr.json "shared_config"): standing medians -> s_leg = robot leg / human leg; floor
            offset; standing mid-hip height. Ground shift dz = robot standing hip-centre height - s_leg x human
            standing mid-hip height above the floor, so the calibration stance maps onto the robot stance.
         2. Body frames (body_frames.GramSchmidtBodyFrames): 6D pelvis / torso / feet / hands, positions of elbows /
            knees.
         3. Scaled human data, two modes (configs/retarget_gmr.json "scaling"):
            "segment" (default): every limb segment keeps its measured direction and gets the robot's segment length
              (thigh and shank x leg_reach_scale, Method 3b), attached to the robot hip / shoulder points placed in the
              measured pelvis / torso frames; mid-hip xy = s_leg x displacement since tracking start. Mid-hip z
              ("root_height"): "sole_clearance" (default, the keypoint_ik rule: the lowest robot sole point of the foot
              targets sits at max(0, lowest sole keypoint z - floor offset); held when no sole point is seen) or
              "scaled_hip" (s_leg x height above the floor + dz). With leg_reach_scale = 1.0 and "sole_clearance" the
              target geometry equals keypoint_ik's; leg_reach_scale = 0.982 (default since 2026-11-13) maps vertical
              human legs onto ~0.38 rad G1 knee bend matching TWIST's nominal 0.40 rad stance.
            "root_relative": GMR's own scale_human_data (positions relative to the root times a per-body factor =
              human_scale_table multiplier x calibrated group factor: "leg" s_leg for pelvis / knees / feet, "upper"
              s_upper = (robot trunk + arm) / (human trunk + arm) for torso / elbows / hands), then GMR's ground offset
              (-dz), i.e. the root height is the scaled hip height.
         4. GMR offsets (configs/gmr_ik/g1_from_body_frames.json, derived by derive_ik_offsets: rotation offset
            R_link = R_human R_off, position offset in the rotated link frame) and GMR's two stages (ik_match_table1
            then 2; each stage solves until the unweighted task error decreases by less than min_error_decrease or
            max_iter extra solves). Rotation weights x orientation_quality; a frame without orientation (quat None)
            gets NO rotation task (position only), never a fabricated rotation. Elbows / knees are position-only.
         5. Limits in every QP: mink ConfigurationLimit (spec joint limits), a per-frame joint velocity box
            |q_k - q_{k-1}| <= v_max (t_k - t_{k-1}) around the previous IK solution (GMR's use_velocity_limit applies
            3 pi rad/s per QP iteration with dt = 2 ms instead, see configs/retarget_gmr.json; the start-up blend
            output is published on top of the limited IK solution, as keypoint_ik), and mink
            CollisionAvoidanceLimit over keypoint_ik's geom groups (GMR does not expose collision avoidance).
            Integration dt = 1 so mink's collision bound gain (d - d_min) / dt is a displacement bound as in
            keypoint_ik (GMR's dt = 2 ms would loosen it 500x; with configuration limits only, dt does not change the
            solution: 2e-9 rad on GMR's golden motion).
         6. A limb (knee + foot, or elbow + hand) with an unknown body position is held: its tasks are dropped and its
            joints get a zero velocity limit for this frame (held group "<side>_leg" / "<side>_arm").
            NOT in GMR: the shared arm observation gate (configs/retarget_keypoint_ik.json arm_gate, keypoint_ik's
            ArmObservationGate, mode arm_freeze) holds an arm the same way when its upper arm or forearm length leaves
            [0.55, 1.45] x the calibrated median (held groups "<side>_arm" + "<side>_arm_quality_arm_freeze").
            Added 2026-11-12: on MAMMA the right arm's held / degraded keypoints (elbow-wrist distance 0.19-0.62 m,
            frames 110-116) drove GMR's position-only elbow / hand targets to the shoulder-yaw limit.
         7. Start-up: linear blend (root rotation slerp) from the calibration stance over startup_blend_s, as
            keypoint_ik (held group "blend").
         8. NOT in GMR: elbow branch. The G1 elbow range reaches 2.094 rad, 0.58 rad past the straight-arm angle
            of the retargeting geometry (1.516 rad, elbow_straight_angle()). With position-only elbow / hand targets
            a hyperextended elbow with the shoulder yaw turned by ~pi reproduces a flexed arm, and a local IK that
            starts in that basin stays there: on MAMMA (2026-11-12) GMR entered it when the right arm straightened
            quickly (299 / 405 frames past straight, shoulder yaw at its limit); keypoint_ik has the same defect (a
            synthetic fast straightening put it 69 frames past straight). Two measures:
            (a) IK upper bound of each elbow = straight + elbow_max_hyperextension_rad (0 by default). Alone it turns
                the alias into a straight arm stuck at the bound (synthetic test: bend error 1.2 rad).
            (b) elbow angle task (elbow_angle_cost): the measured bend fixes the elbow joint, q = straight - bend
                (exact for the G1 chain, forward kinematics), tracked as a joint task while the arm is tracked; the
                position targets then leave only the shoulder to solve. Targets and positions are consistent by
                construction (both from the measured directions), so the cost shapes the path, not the optimum.
            (c) knee hyperextension bound (knee_min_rad, default 0.0 rad since 2026-11-13): prevents stepping into G1's
                [-0.0873, 0) backward-knee range when legs straighten.
         9. NOT in GMR (2026-11-12 / 2026-11-13): holds that do not jump.
            (a) swivel hold (config swivel_hold): with the arm nearly straight (sin(measured bend) < hold threshold)
                the shoulder yaw is held at its current value (zero-width IK box; the swivel is not observable from
                three collinear points); released when sin(bend) >= the release threshold (hysteresis). Held group
                "<side>_swivel_hold".
            (b) release blend (config release_blend_s): a joint held in the previous frame (held limb or swivel hold)
                that is free again is published as a linear blend from its last published value to the IK solution
                over release_blend_s; a running blend continues towards the current IK value even if the joint is
                held again, and a new release restarts it from the published value. Whole-body holds (status
                no_valid_reference) are not blended here: the controller's loss fallback blends the robot back
                (wbc_controller.json recover_blend_s), and blending twice would only add delay.
            (c) trunk hold (config trunk_hold_max_s): a frame rejected ONLY because a hip / shoulder point is missing
                or has too few views (operator_calibration reasons trunk_few_views / trunk_missing) no longer holds
                the whole body. For up to trunk_hold_max_s after the last frame with a supported trunk, the pelvis and
                torso frames of that frame are used again (root and waist stay where they were, held group
                "trunk_hold"), the limb attached to the unobserved point is held as any limb with a missing point,
                and the other limbs keep following their own keypoints. The status stays "tracking", so the
                controller does not enter its loss fallback for a one- or two-frame gap. When the trunk is observed
                again the root pose and the waist joints reach the IK solution through the release blend. After
                trunk_hold_max_s the frame is held as before (no_valid_reference). The other plausibility checks
                (segment lengths, hip height, speed) cannot run without the trunk and are skipped for these frames.
            (d) foot orientation hold (config foot_orientation_hold, enabled by default since 2026-11-13): when a
                tracked foot's measured 6D orientation is None (e.g. <3-view toes while hip/knee/ankle stay >=3 views),
                BodyFrames keeps quat_wxyz = None and held_groups still records "<side>_foot_orientation_unknown",
                while the IK foot rotation target holds the last >=3-view foot orientation relative to the horizontal
                pelvis heading Rz(yaw) and slerps exponentially (decay_tau_s) toward flat heading-aligned I_3 (clamped
                after max_hold_s), preventing position-only ankle pitch runaway (-0.873 rad stop) and hip_yaw drift.
            (e) consistency-gated 2-view bridge (config two_view_bridge, OFF by default): optional post-calibration
                upgrade for 2-view body joints (never toes/fingers/head, never during calibration) gated by
                reprojection error, >=3-view neighbor anchor, calibrated bone-length tolerance, max speed, and max
                bridge duration since the last genuine >=3-view observation.
Assumptions (not measurements): pelvis pitch = trunk_share x trunk pitch (body_frames free axis "y"; tracked with
         weight x free_axis_rotation_scale); hand frame -> wrist link correspondence (G1 wrist zero = neutral
         handshake hand, +X distal, +Z thumb side; unverified, as keypoint_ik's hand_frame_to_wrist_link); robot hip /
         shoulder attachment points and segment lengths from the zero-pose MJCF (robot_model.retarget_geometry);
         weak posture task (NOT in GMR, posture_cost, keypoint_ik's cost and target): unobservable twists are pulled
         towards posture_default_q only as far as cost 0.05 lets them; without it they stay where the warm start and
         the damping leave them.
Failure  ValueError for malformed input / non-increasing time / bad configuration (unknown link, non-unit offset, table2
         offsets differing from table1: GMR applies table1's offsets to both stages); RuntimeError if the IK result is
         non-finite or leaves the joint limits by more than 1e-4 rad (smaller excursions clipped). mink.NoSolutionFound
         -> status no_valid_reference with the pose held.
Verified g1_teleop/tests/test_gmr_core.py (port vs GMR golden), test_gmr_config.py (IK config, links, derived offsets),
         test_gmr_retargeter.py (standing, left-arm raise, mirror, unknown hand/foot orientation, limits, velocity box,
         statuses, determinism), test_gmr_live_log.py (300 live frames, RobotReference.validate()), and
         test_gmr_ab_tool.py (g1_teleop/tools/retarget_ab.py A/B against keypoint_ik).
Measured (replay, live_frames_dqzero frames 7881-11500, 3499 tracking frames at 30 Hz, OPENBLAS_NUM_THREADS=1,
         shared CPU, Intel Core Ultra 7 270K Plus, 2026-11-12): whole step p50 3.6 / p99 7.7 / max 8.3 ms (keypoint_ik
         2.0 / 2.3 / 5.4 ms); > 5 Hz jitter all joints 0.0765 rad vs keypoint_ik 0.0344 rad (GMR worse, wrists worst),
         right leg at a joint limit in up to 16% of frames vs 0.4% (see the package report).
Runtime  vision runtime only (mink 1.1 + DAQP). Replay / simulation only: a kinematic reference, not a dynamics or
         real-robot result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import json
import math
import time

import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..config import CONFIG_DIR, load_config
from ..contracts.conventions import (matrix_from_quat_wxyz, quat_canonical_wxyz, quat_wxyz_from_matrix,
                                     quat_wxyz_from_rotation, rotation_from_quat_wxyz)
from ..contracts.keypoints import KP, NUM_KEYPOINTS
from ..contracts.messages import N_JOINTS, BodyFrames, RobotReference, Skeleton3D
from ..contracts.robot_spec import RobotSpec, load_robot_spec
from .body_frames import GramSchmidtBodyFrames, deep_update, rotation_matrix
from .keypoint_ik import ArmObservationGate
from .operator_calibration import CalibrationObservation, OperatorCalibration
from .robot_model import body_name, collision_group_geom_pairs, load_kinematic_model, retarget_geometry

GMR_COMMIT = "25f56db79ac411258b377b6d4ccba0c8ff3372ac"
SIDES = ("left", "right")
LIMBS = {f"{s}_{k}": tuple(f"{s}_{b}" for b in bodies) for s in SIDES
         for k, bodies in (("leg", ("knee", "foot")), ("arm", ("elbow", "hand")))}
LIMB_JOINTS = {"leg": ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"),
               "arm": ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch",
                       "wrist_yaw")}
HUMAN_BODIES = ("pelvis", "torso", "left_foot", "right_foot", "left_hand", "right_hand", "left_elbow", "right_elbow",
                "left_knee", "right_knee")
LIMIT_TOLERANCE_RAD = 1e-4
# Anatomical correspondence of the hand (ASSUMPTION): columns = human hand axes (contract BodyPose) in wrist_yaw_link
# coordinates when the wrist joints are zero: X_h = +X_link (distal), Y_h = +Z_link (left: pinky -> index points to
# the thumb side) / -Z_link (right: index -> pinky), Z_h = X_h x Y_h (palmar).
HAND_AXES_IN_LINK = {"left": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
                     "right": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])}


# ---- IK configuration (GMR schema) ---------------------------------------------------------------------------------
def load_ik_config(name: str) -> dict:
    """configs/gmr_ik/<name>.json (GMR ik_config schema plus g1_teleop keys)."""
    if "/" in name or "\\" in name or name.endswith(".json"):
        raise ValueError(f"IK config name must be a bare name, got {name!r}")
    path = CONFIG_DIR / "gmr_ik" / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"missing GMR IK config {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_ik_config(ik: dict, model: mujoco.MjModel, human_bodies=None, *, strict_offsets: bool = False) -> None:
    """Schema, link existence, weights and offset shapes. GMR applies table1's offsets (keyed by human body) to both
    stages and silently ignores table2's (its own smplx_to_g1.json has different table2 foot offsets);
    strict_offsets=True (g1_teleop configs) rejects table2 offsets that differ, so a config never states an offset
    that is not used. A human body mapped twice in one table is always rejected (GMR would not set both targets)."""
    for key in ("robot_root_name", "human_root_name", "ground_height", "use_ik_match_table1", "use_ik_match_table2",
                "human_scale_table", "ik_match_table1", "ik_match_table2"):
        if key not in ik:
            raise ValueError(f"IK config misses {key!r}")
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(ik["robot_root_name"])) < 0:
        raise ValueError(f"robot root {ik['robot_root_name']!r} not in the model")
    offsets1 = {}
    for tname in ("ik_match_table1", "ik_match_table2"):
        seen: set = set()
        for link, entry in ik[tname].items():
            if len(entry) != 5:
                raise ValueError(f"{tname}.{link}: expected [human_body, pos_w, rot_w, pos_offset, rot_offset_wxyz]")
            body, pw, rw, po, ro = entry
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(link)) < 0:
                raise ValueError(f"{tname}: robot link {link!r} not in the model")
            if human_bodies is not None and body not in human_bodies:
                raise ValueError(f"{tname}.{link}: unknown human body {body!r}")
            if not (float(pw) >= 0.0 and float(rw) >= 0.0):
                raise ValueError(f"{tname}.{link}: weights must be >= 0")
            po, ro = np.asarray(po, dtype=np.float64), np.asarray(ro, dtype=np.float64)
            if po.shape != (3,) or ro.shape != (4,) or not np.all(np.isfinite(po)) or abs(np.linalg.norm(ro) - 1) > 1e-6:
                raise ValueError(f"{tname}.{link}: pos offset must be (3,) and rot offset a unit wxyz quaternion")
            if body in seen:
                raise ValueError(f"{tname}: human body {body!r} is mapped to more than one link")
            seen.add(body)
            if tname == "ik_match_table1":
                offsets1[body] = (po, ro)
            elif body not in offsets1:
                raise ValueError(f"{tname}.{link}: body {body!r} has no table1 entry (GMR takes offsets from table1)")
            elif strict_offsets:
                po1, ro1 = offsets1[body]
                same_rot = min(np.linalg.norm(ro - ro1), np.linalg.norm(ro + ro1)) < 1e-9
                if not (np.allclose(po, po1, atol=1e-12) and same_rot):
                    raise ValueError(f"{link}: table2 offsets differ from table1 (GMR uses table1's for both stages)")


def gmr_scale_human_data(human_data: dict, root_name: str, scale_table: dict) -> dict:
    """Port of GeneralMotionRetargeting.scale_human_data: root position x its factor (about the world origin), every
    other body = (p - root) x its factor + scaled root. Bodies missing from scale_table are dropped (as GMR).
    human_data: {body: (pos (3,), quat_wxyz (4,) or None)}."""
    root_pos, root_quat = human_data[root_name]
    root_pos = np.asarray(root_pos, dtype=np.float64)
    scaled_root = float(scale_table[root_name]) * root_pos
    out = {root_name: (scaled_root, root_quat)}
    for name, (pos, quat) in human_data.items():
        if name == root_name or name not in scale_table:
            continue
        out[name] = ((np.asarray(pos, dtype=np.float64) - root_pos) * float(scale_table[name]) + scaled_root, quat)
    return out


# ---- limits ---------------------------------------------------------------------------------------------------------
class JointBoxLimit(mink.Limit):
    """Per-frame joint velocity box: q_c - w <= q + dq <= q_c + w for the hinge joints (dq = QP displacement, dt-free).
    The bound is relative to q_c (the previous frame's IK solution), so it holds for the whole frame however many
    QP iterations run. Rounding can make a bound -1e-16: bounds are floored at 0 (dq = 0 stays feasible)."""

    def __init__(self, model: mujoco.MjModel, joint_names) -> None:
        jids = [model.joint(n).id for n in joint_names]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids], dtype=np.int64)
        dadr = np.array([model.jnt_dofadr[j] for j in jids], dtype=np.int64)
        P = np.eye(model.nv)[dadr]
        self.G = np.vstack([P, -P])
        self.lo: np.ndarray | None = None
        self.hi: np.ndarray | None = None

    def set_box(self, q_center: np.ndarray, half_width) -> None:
        c = np.asarray(q_center, dtype=np.float64)[self.qadr]
        self.lo, self.hi = c - half_width, c + half_width

    def compute_qp_inequalities(self, configuration, dt):
        del dt
        q = configuration.data.qpos[self.qadr]
        return mink.Constraint(G=self.G, h=np.hstack([np.maximum(self.hi - q, 0.0), np.maximum(q - self.lo, 0.0)]))


# ---- GMR core -------------------------------------------------------------------------------------------------------
@dataclass
class _Entry:
    link: str
    body: str
    task: mink.FrameTask
    pos_w: float
    rot_w: float
    pos_off: np.ndarray
    rot_off: Rotation
    axis_scale: np.ndarray            # (3,) per link rotation axis (free-axis handling); ones by default
    target_pos: np.ndarray | None = None
    position_only: bool = False


class GmrCore:
    """Port of GeneralMotionRetargeting's per-frame core on a given model and IK config (GMR schema)."""

    def __init__(self, model: mujoco.MjModel, ik: dict, *, solver: str = "daqp", damping: float = 0.5,
                 max_iter: int = 10, min_error_decrease: float = 1e-3, dt: float | None = None, limits=None,
                 lm_damping: float = 1.0, axis_scales: dict | None = None) -> None:
        validate_ik_config(ik, model)
        self.model = model
        self.ik = ik
        self.solver, self.damping = str(solver), float(damping)
        self.max_iter, self.min_error_decrease = int(max_iter), float(min_error_decrease)
        self.dt = float(model.opt.timestep if dt is None else dt)
        if not self.dt > 0.0:
            raise ValueError("dt must be positive")
        self.limits = list(limits) if limits is not None else [mink.ConfigurationLimit(model)]
        self.extra_tasks: list = []          # added to every stage's QP (not GMR: see GmrRetargeter posture_cost)
        self.ground = float(ik["ground_height"]) * np.array([0.0, 0.0, 1.0])
        self.use1, self.use2 = bool(ik["use_ik_match_table1"]), bool(ik["use_ik_match_table2"])
        self.configuration = mink.Configuration(model)
        self.stages: list[list[_Entry]] = []
        axis_scales = axis_scales or {}
        # GMR: offsets come from table1 (keyed by human body; pos offset minus ground_height * z, as GMR) and are
        # applied to the targets of both stages.
        off1 = {b: (np.asarray(po, dtype=np.float64) - self.ground,
                    rotation_from_quat_wxyz(np.asarray(ro, dtype=np.float64)))
                for _link, (b, _pw, _rw, po, ro) in ik["ik_match_table1"].items()}
        for tname in ("ik_match_table1", "ik_match_table2"):
            entries = []
            for link, (body, pw, rw, _po, _ro) in ik[tname].items():
                if float(pw) == 0.0 and float(rw) == 0.0:
                    continue                                  # GMR creates no task for an all-zero entry
                task = mink.FrameTask(link, "body", position_cost=float(pw), orientation_cost=float(rw),
                                      lm_damping=float(lm_damping))
                entries.append(_Entry(link=link, body=body, task=task, pos_w=float(pw), rot_w=float(rw),
                                      pos_off=off1[body][0], rot_off=off1[body][1],
                                      axis_scale=np.asarray(axis_scales.get(body, (1.0, 1.0, 1.0)), dtype=np.float64)))
            self.stages.append(entries)
        self.active: list[list[_Entry]] = [[], []]

    @property
    def q(self) -> np.ndarray:
        return self.configuration.q

    def _link_rotation(self, link: str) -> np.ndarray:
        return self.configuration.get_transform_frame_to_world(link, "body").rotation().as_matrix()

    def set_targets(self, scaled: dict, rot_scale: dict | None = None, ground_offset: float = 0.0) -> None:
        """GMR offset_human_data + apply_ground_offset + task targets. scaled: {body: (pos, quat_wxyz or None)} after
        scaling. A body absent from `scaled` has no task this frame; quat None -> position-only task."""
        rot_scale = rot_scale or {}
        for k, entries in enumerate(self.stages):
            active = []
            for e in entries:
                if e.body not in scaled:
                    continue
                pos, quat = scaled[e.body]
                pos = np.asarray(pos, dtype=np.float64)
                if not np.all(np.isfinite(pos)):
                    continue
                s = float(rot_scale.get(e.body, 1.0)) if quat is not None else 0.0
                if quat is not None and e.rot_w * s > 0.0:
                    R = (rotation_from_quat_wxyz(np.asarray(quat, dtype=np.float64)) * e.rot_off).as_matrix()
                    e.position_only = False
                else:                                         # no (weighted) orientation: position-only task
                    R = self._link_rotation(e.link)
                    s = 0.0
                    e.position_only = True
                tgt = pos + R @ e.pos_off
                tgt = tgt - np.array([0.0, 0.0, float(ground_offset)])
                e.target_pos = tgt
                e.task.set_position_cost(e.pos_w)
                e.task.set_orientation_cost(e.rot_w * s * e.axis_scale)
                if e.pos_w == 0.0 and not np.any(e.task.cost[3:] > 0.0):
                    continue                                  # nothing left to track for this body
                e.task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R), tgt))
                active.append(e)
            self.active[k] = active

    def _refresh_position_only(self, entries) -> None:
        for e in entries:
            if e.position_only:
                cur = self.configuration.get_transform_frame_to_world(e.link, "body").rotation()
                e.task.set_target(mink.SE3.from_rotation_and_translation(cur, e.target_pos))

    def _error(self, entries) -> float:
        self._refresh_position_only(entries)
        return float(np.linalg.norm(np.concatenate([e.task.compute_error(self.configuration) for e in entries])))

    def solve(self, extra_limits=()) -> dict:
        """GMR retarget(): per enabled stage, solve + integrate, repeat while the error drops by more than
        min_error_decrease (at most max_iter extra solves). Returns iterations and final errors per stage."""
        limits = self.limits + list(extra_limits)
        iters, errs = [0, 0], [math.nan, math.nan]
        for k, use in enumerate((self.use1, self.use2)):
            entries = self.active[k]
            if not use or not entries:
                continue
            tasks = [e.task for e in entries] + list(self.extra_tasks)
            curr = self._error(entries)
            v = mink.solve_ik(self.configuration, tasks, self.dt, self.solver, self.damping, limits=limits)
            self.configuration.integrate_inplace(v, self.dt)
            nxt = self._error(entries)
            n = 0
            while curr - nxt > self.min_error_decrease and n < self.max_iter:
                curr = nxt
                self._refresh_position_only(entries)
                v = mink.solve_ik(self.configuration, tasks, self.dt, self.solver, self.damping, limits=limits)
                self.configuration.integrate_inplace(v, self.dt)
                nxt = self._error(entries)
                n += 1
            iters[k], errs[k] = n + 1, nxt
        return {"iterations": tuple(iters), "errors": tuple(errs)}


# ---- offsets derived from the contract conventions and the robot model ---------------------------------------------
def derive_ik_offsets(model: mujoco.MjModel, geom, links: dict | None = None) -> dict[str, dict]:
    """GMR offsets for the human bodies of BodyFrames, computed (not tuned) from the robot model at the reference pose
    q_ref = 0 (upright, legs straight, feet flat, upper arms down, forearms forward, wrists neutral) and the contract
    BodyPose conventions. R_off = R_human_ref^T R_link(q_ref); pos_off = robot link origin relative to the robot point
    that corresponds to the human frame origin, in link coordinates.
      pelvis -> pelvis link:        human ref = W axes (upright); origin mid-hip <-> mean of the robot hip centres.
      torso  -> torso_link:         human ref = W axes; origin mid-shoulder <-> mean of the robot shoulder points.
      foot   -> ankle_roll_link:    human ref = W axes (flat foot, X forward); origin ankle <-> ankle-pitch origin.
      hand   -> wrist_yaw_link:     human ref = R_link(q_ref) HAND_AXES_IN_LINK (assumed correspondence); origin wrist.
      knee / elbow -> knee_link / elbow_link: position only, origin = joint origin, no rotation offset.
    Returns {human_body: {"link", "pos_offset" (3,), "rot_offset_wxyz" (4,)}}."""
    links = links or {"pelvis": "pelvis", "torso": "torso_link", "foot": "{side}_ankle_roll_link",
                      "hand": "{side}_wrist_yaw_link", "knee": "{side}_knee_link", "elbow": "{side}_elbow_link"}
    d = mujoco.MjData(model)
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0
    mujoco.mj_kinematics(model, d)
    Rl = lambda name: d.xmat[model.body(name).id].reshape(3, 3).copy()                  # noqa: E731
    out: dict[str, dict] = {}

    def put(body, link, R_h, pos_off_world):
        R_link = Rl(link)
        R_off = R_h.T @ R_link
        out[body] = {"link": link, "pos_offset": R_link.T @ np.asarray(pos_off_world, dtype=np.float64),
                     "rot_offset_wxyz": quat_canonical_wxyz(quat_wxyz_from_matrix(R_off))}

    mid_hip = 0.5 * (geom.hip_off["left"] + geom.hip_off["right"])                  # rel. pelvis origin, W axes
    put("pelvis", links["pelvis"], np.eye(3), -mid_hip)
    mid_sh = 0.5 * (geom.sh_off["left"] + geom.sh_off["right"])                     # rel. torso origin, W axes
    put("torso", links["torso"], np.eye(3), -mid_sh)
    for s in SIDES:
        foot = body_name(links["foot"], s)
        put(f"{s}_foot", foot, np.eye(3), geom.ankle_roll_off[s])           # W vector at q_ref
        hand = body_name(links["hand"], s)
        put(f"{s}_hand", hand, Rl(hand) @ HAND_AXES_IN_LINK[s], np.zeros(3))
        for b in ("knee", "elbow"):
            out[f"{s}_{b}"] = {"link": body_name(links[b], s), "pos_offset": np.zeros(3),
                               "rot_offset_wxyz": np.array([1.0, 0.0, 0.0, 0.0])}
    return out


# ---- retargeter -----------------------------------------------------------------------------------------------------
@dataclass
class GmrStepDiagnostics:
    status: str = "calibrating"
    held_groups: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    solve_ms: float = 0.0
    total_ms: float = 0.0
    iterations: tuple[int, int] = (0, 0)
    task_error: tuple[float, float] = (math.nan, math.nan)
    active_costs: dict = field(default_factory=dict)
    rotation_bodies: tuple[str, ...] = ()
    velocity_limited_joints: int = 0
    velocity_limited: tuple[int, ...] = ()           # SDK indices of joints at the per-frame velocity box
    calibration_state: str = "waiting"
    calibration: CalibrationObservation | None = None
    body_frames: BodyFrames | None = None
    body_frame_reasons: dict = field(default_factory=dict)
    scale: dict | None = None
    arm_gate: dict = field(default_factory=dict)          # ArmObservationGate.inspect() of this frame (if enabled)
    arm_rejected: tuple[str, ...] = ()                    # sides whose arm the gate froze this frame
    elbow_bend_rad: dict = field(default_factory=dict)    # measured bend per tracked arm (elbow angle task targets)
    swivel_held: tuple[str, ...] = ()                     # sides whose shoulder yaw is held (Method 9a)
    release_blending: int = 0                             # joints published through a release blend (Method 9b)
    trunk_hold: bool = False                              # pelvis / torso frames reused from the last good frame (9c)
    two_view_bridged: tuple[str, ...] = ()                # keypoints upgraded by two_view_bridge (Method 9e)
    velocity_box_fallback: bool = False                   # tight human velocity box infeasible -> hardware box retry
    leg_relaxed: tuple[str, ...] = ()                     # occluded legs softly relaxed toward stance (Method 9f)
    foot_recovering: tuple[str, ...] = ()                 # feet in SO(3) smooth recovery after orientation loss (9d)


def load_effective_config(cfg: dict | None = None) -> dict:
    """configs/retarget_gmr.json plus cfg["shared"] = the sections `shared_keys` copied from `shared_config`
    (configs/retarget_keypoint_ik.json: robot model, operator calibration, plausibility, collision groups, ...), so
    both retargeters see the same calibration and model; `shared_overrides` is deep-merged on top (A/B variants)."""
    own = copy.deepcopy(cfg if cfg is not None else load_config("retarget_gmr"))
    shared = load_config(str(own["shared_config"]))
    base = {k: copy.deepcopy(shared[k]) for k in own["shared_keys"]}
    for k in list(own.get("shared_overrides", {}) or {}):
        base[k] = deep_update(base.get(k, {}), own["shared_overrides"][k]) if isinstance(base.get(k), dict) \
            else own["shared_overrides"][k]
    own["shared"] = base
    return own


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if math.isfinite(n) and n > 1e-6 else None


def elbow_straight_angle(model: mujoco.MjModel, bodies: dict, side: str) -> float:
    """Elbow joint angle (rad) at which the retargeting arm is straight: the forearm (elbow body -> hand body origin)
    continues the upper arm of the target construction (robot_model.retarget_geometry puts the shoulder point above
    the elbow at the zero pose, so the upper arm points straight down there). Zero pose, forward kinematics only."""
    from scipy.optimize import minimize_scalar
    d = mujoco.MjData(model)
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0
    jid = model.joint(f"{side}_elbow_joint").id
    eb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name(bodies["elbow"], side))
    hb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name(bodies["hand"], side))
    qadr = int(model.jnt_qposadr[jid])
    lo, hi = (float(x) for x in model.jnt_range[jid])

    def misalignment(e: float) -> float:              # 1 - cos(angle between forearm and the downward upper arm)
        d.qpos[qadr] = e
        mujoco.mj_kinematics(model, d)
        v = d.xpos[hb] - d.xpos[eb]
        return 1.0 + float(v[2] / np.linalg.norm(v))

    r = minimize_scalar(misalignment, bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
    if not r.success or r.fun > 1e-3:                 # > 2.6 deg out of line: no straight configuration
        raise ValueError(f"{side} elbow: no straight-arm angle within the joint range (residual {r.fun:.2e})")
    return float(r.x)


class GmrRetargeter:
    """retargeting/interfaces.Retargeter "gmr" (G1 29-DoF). See the module docstring."""

    name = "gmr"

    def __init__(self, cfg: dict | None = None, *, spec: RobotSpec | None = None, model: mujoco.MjModel | None = None,
                 body_frames_cfg: dict | None = None, ik_config: dict | None = None) -> None:
        self.cfg = load_effective_config(cfg)
        c, sh = self.cfg, self.cfg["shared"]
        rcfg = sh["robot"]
        self.spec = spec if spec is not None else load_robot_spec(rcfg["spec_config"])
        if self.spec.n != N_JOINTS:
            raise ValueError(f"gmr supports the {N_JOINTS}-joint G1 only")
        self.model = model if model is not None else load_kinematic_model(rcfg, self.spec)
        if self.model.nq != 7 + N_JOINTS or [self.model.joint(i).name for i in range(1, self.model.njnt)] \
                != list(self.spec.joint_names):
            raise ValueError("model must be the 29-joint G1 kinematic model in SDK joint order")
        self.lo, self.hi = self.spec.lower.copy(), self.spec.upper.copy()
        if np.any(self.model.jnt_range[1:, 0] < self.lo - 1e-9) or np.any(self.model.jnt_range[1:, 1] > self.hi + 1e-9):
            raise ValueError("model joint ranges must not exceed the robot spec limits (use load_kinematic_model)")
        self.posture_q = np.asarray(sh["posture_default_q_sdk_order"]["values"], dtype=np.float64)
        if self.posture_q.shape != (N_JOINTS,) or np.any(self.posture_q < self.lo) or np.any(self.posture_q > self.hi):
            raise ValueError("posture_default_q_sdk_order must be 29 values within the joint limits")
        self.geom = retarget_geometry(self.model, rcfg["bodies"])
        bf_cfg = body_frames_cfg if body_frames_cfg is not None else load_config("body_frames")
        self.frames_builder = GramSchmidtBodyFrames(deep_update(bf_cfg, sh.get("body_frames_overrides") or {}))
        self.calibration = OperatorCalibration(sh["operator_calibration"], sh.get("frame_plausibility"),
                                               self.geom.robot_leg_length_m)
        self.min_views = int(sh["min_views_for_new_motion"])
        self.scaling = str(c["scaling"])
        if self.scaling not in ("segment", "root_relative"):
            raise ValueError("scaling must be 'segment' or 'root_relative'")
        self.leg_reach_scale = float(c.get("leg_reach_scale", 1.0))
        if not (math.isfinite(self.leg_reach_scale) and 0.0 < self.leg_reach_scale <= 1.0):
            raise ValueError("leg_reach_scale must be finite and in (0, 1]")
        self.root_height = str(c["root_height"])
        if self.root_height not in ("sole_clearance", "scaled_hip"):
            raise ValueError("root_height must be 'sole_clearance' or 'scaled_hip'")
        self.apply_floor_offset = bool(sh["apply_floor_offset"])
        self.ik = copy.deepcopy(ik_config if ik_config is not None else load_ik_config(str(c["ik_config"])))
        validate_ik_config(self.ik, self.model, HUMAN_BODIES, strict_offsets=True)
        groups = self.ik.get("scale_groups", {})
        if set(groups) != set(self.ik["human_scale_table"]) or not set(groups.values()) <= {"leg", "upper"}:
            raise ValueError("scale_groups must name 'leg' or 'upper' for every human_scale_table body")
        if self.ik["robot_root_name"] != "pelvis" or self.ik["human_root_name"] != "pelvis":
            raise ValueError("the G1 body-frame config must map human 'pelvis' to robot 'pelvis'")
        self.free_scale = float(c["free_axis_rotation_scale"])
        if not 0.0 <= self.free_scale <= 1.0:
            raise ValueError("free_axis_rotation_scale must be in [0, 1]")
        # pelvis free axis "y" (body_frames): the pelvis rotation offset is checked to keep the link axes aligned.
        Rp_off = Rotation.from_quat(np.asarray(self.ik["ik_match_table1"]["pelvis"][4])[[1, 2, 3, 0]]).as_matrix()
        if not np.allclose(np.abs(Rp_off), np.eye(3), atol=1e-6):
            raise ValueError("pelvis rotation offset must keep the axes aligned (free-axis weighting)")
        self.quality_scaling = bool(c["rotation_weight_quality_scaling"])
        rws = c.get("rotation_weight_scale") or {}
        if set(rws) - {"pelvis", "torso", "foot", "hand"} or any(not float(v) >= 0.0 for v in rws.values()):
            raise ValueError("rotation_weight_scale keys must be pelvis / torso / foot / hand with values >= 0")
        kind = lambda n: n.split("_", 1)[1] if n.startswith(("left_", "right_")) else n           # noqa: E731
        self.rot_weight_scale = {n: float(rws.get(kind(n), 1.0)) for n in HUMAN_BODIES}
        self.limits = [mink.ConfigurationLimit(self.model)]
        self.collision_limit = None
        col = sh.get("self_collision_avoidance") or {}
        if bool(c["self_collision_enabled"]) and bool(col.get("enabled", False)):
            pairs = collision_group_geom_pairs(self.model, rcfg["collision_body_groups"], rcfg["collision_group_pairs"])
            if pairs:
                self.collision_limit = mink.CollisionAvoidanceLimit(
                    self.model, geom_pairs=pairs, gain=float(col["gain"]),
                    minimum_distance_from_collisions=float(col["minimum_distance_m"]),
                    collision_detection_distance=float(col["detection_distance_m"]))
                self.limits.append(self.collision_limit)
        # Elbow hyperextension bound (NOT in GMR; module docstring Method 8): IK upper bound of each elbow = its
        # straight-arm angle + elbow_max_hyperextension_rad. null disables.
        self.elbow_limit = None
        self.elbow_straight_rad: dict[str, float] = {}
        ext = c.get("elbow_max_hyperextension_rad")
        if ext is not None:
            ext = float(ext)
            if not ext >= 0.0:
                raise ValueError("elbow_max_hyperextension_rad must be >= 0 (or null)")
            names = [f"{s}_elbow_joint" for s in SIDES]
            self.elbow_straight_rad = {s: elbow_straight_angle(self.model, rcfg["bodies"], s) for s in SIDES}
            idx = self.spec.indices(names)
            self.elbow_limit = JointBoxLimit(self.model, names)
            self.elbow_limit.lo = self.lo[idx].copy()
            self.elbow_limit.hi = np.minimum(self.hi[idx], [self.elbow_straight_rad[s] + ext for s in SIDES])
            self.limits.append(self.elbow_limit)
        # Knee hyperextension bound (NOT in GMR; module docstring Method 8c). null disables.
        self.knee_limit = None
        kmin = c.get("knee_min_rad")
        if kmin is not None:
            kmin = float(kmin)
            knames = [f"{s}_knee_joint" for s in SIDES]
            kidx = self.spec.indices(knames)
            if not math.isfinite(kmin) or np.any(kmin < self.lo[kidx]) or np.any(kmin > self.hi[kidx]):
                raise ValueError("knee_min_rad must be finite and within the knee joint limits (or null)")
            self.knee_limit = JointBoxLimit(self.model, knames)
            self.knee_limit.lo = np.maximum(self.lo[kidx], kmin)
            self.knee_limit.hi = self.hi[kidx].copy()
            self.limits.append(self.knee_limit)
        vl = c["velocity_limit"]
        self.v_max: np.ndarray | None = None
        self.v_max_hw: np.ndarray | None = None
        if bool(vl["enabled"]):
            v = np.broadcast_to(np.asarray(vl["rad_s"], dtype=np.float64), (N_JOINTS,)).copy()
            if not np.all(np.isfinite(v)) or np.any(v <= 0.0):
                raise ValueError("velocity_limit.rad_s must be positive (scalar or 29 values, SDK order)")
            self.v_max_hw = v
            if bool(vl.get("human_enabled", False)):
                if "human_rad_s" not in vl:
                    raise ValueError("velocity_limit.human_rad_s is required when human_enabled is true")
                vh = np.broadcast_to(np.asarray(vl["human_rad_s"], dtype=np.float64), (N_JOINTS,)).copy()
                if not np.all(np.isfinite(vh)) or np.any(vh <= 0.0):
                    raise ValueError("velocity_limit.human_rad_s must be positive (scalar or 29 values, SDK order)")
                self.v_max = np.minimum(v, vh)
            else:
                self.v_max = v.copy()
        vf = c.get("velocity_filter") or {}
        self._vel_filter_mode = str(vf.get("mode", "off"))
        if self._vel_filter_mode not in ("off", "ema"):
            raise ValueError(f"velocity_filter.mode must be 'off' or 'ema', got {self._vel_filter_mode!r}")
        self._vel_ema_tau_s = float(vf.get("tau_s", 0.06))
        self._vel_reset_gap_s = float(vf.get("reset_gap_s", 0.25))
        if not (math.isfinite(self._vel_ema_tau_s) and self._vel_ema_tau_s >= 0.0):
            raise ValueError("velocity_filter.tau_s must be >= 0")
        if not (math.isfinite(self._vel_reset_gap_s) and self._vel_reset_gap_s > 0.0):
            raise ValueError("velocity_filter.reset_gap_s must be > 0")
        self.box = JointBoxLimit(self.model, self.spec.joint_names)
        # Wrist joints of a hand whose rotation task is OFF by configuration (rotation_weight_scale.hand = 0): the
        # wrist position task alone leaves the three wrist joints unobserved, and the IK then used them freely
        # (standing test 2026-11-12: wrist pitch -0.18 rad). They are held at the posture default instead, as
        # keypoint_ik does (wrist_iterations 0: wrists stay at the posture default). A per-frame orientation loss
        # (quat None) keeps the old behaviour (position-only task, joints free within the velocity box).
        self.wrist_hold = None
        if self.rot_weight_scale["left_hand"] == 0.0 or self.rot_weight_scale["right_hand"] == 0.0:
            names = [f"{sd}_wrist_{a}_joint" for sd in SIDES for a in ("roll", "pitch", "yaw")
                     if self.rot_weight_scale[f"{sd}_hand"] == 0.0]
            self.wrist_hold = JointBoxLimit(self.model, names)
            idx = self.spec.indices(names)
            hold_q = np.zeros(self.model.nq)
            hold_q[self.wrist_hold.qadr] = self.posture_q[idx]
            self.wrist_hold.set_box(hold_q, 0.0)
            self.wrist_hold_names = tuple(names)
        self.limb_freeze = {}
        for limb in LIMBS:
            side, part = limb.split("_")
            self.limb_freeze[limb] = mink.VelocityLimit(self.model, {f"{side}_{j}_joint": 0.0
                                                                     for j in LIMB_JOINTS[part]})
        self.waist_freeze = mink.VelocityLimit(self.model, {n: 0.0 for n in self.spec.joint_names
                                                            if n.startswith("waist_")})
        # Arm observation gate (NOT in GMR; module docstring Method 6): shared with keypoint_ik so the A/B compares the
        # IK, not the input quality rule. shared_overrides {"arm_gate": {"mode": "off"}} disables it.
        gate_cfg = sh.get("arm_gate") or {"mode": "off"}
        self.arm_gate_mode = str(gate_cfg.get("mode", "off"))
        if self.arm_gate_mode not in ("arm_freeze", "off"):
            raise ValueError("arm_gate.mode must be 'arm_freeze' or 'off'")
        self.arm_gate = ArmObservationGate(gate_cfg) if self.arm_gate_mode == "arm_freeze" else None
        self.core = GmrCore(self.model, self.ik, solver=str(c["solver"]), damping=float(c["damping"]),
                            max_iter=int(c["max_iter"]), min_error_decrease=float(c["min_error_decrease"]),
                            dt=float(c["integration_dt"]), limits=self.limits, lm_damping=float(c["task_lm_damping"]),
                            axis_scales={"pelvis": (1.0, self.free_scale, 1.0)})
        # Weak posture task (NOT in GMR): GMR has none, and with position-only elbows / hands the arm's swivel about
        # the shoulder-wrist line is unobserved; on MAMMA the right shoulder yaw then drifted to its +2.62 rad limit
        # and stayed there (285 / 426 frames, 2026-11-12, main thread) while keypoint_ik, which has this task, stayed
        # within +-0.8 rad. Same cost and target as keypoint_ik (posture_cost 0.05 x posture_default_q); 0 disables.
        pc = float(c.get("posture_cost", 0.0))
        if not pc >= 0.0:
            raise ValueError("posture_cost must be >= 0")
        lr = c.get("leg_occlusion_relax") or {"enabled": False}
        self.leg_relax_enabled = bool(lr.get("enabled", False))
        self.leg_relax_grace_s = float(lr.get("grace_s", 0.15))
        self.leg_relax_ramp_s = float(lr.get("relax_ramp_s", 0.30))
        self.leg_relax_posture_cost = float(lr.get("posture_cost", 2.5))
        self.leg_relax_max_rad_s = float(lr.get("max_rad_s", 1.8))
        self.leg_relax_timeout_s = float(lr.get("timeout_s", 2.5))
        if not (math.isfinite(self.leg_relax_grace_s) and self.leg_relax_grace_s >= 0.0 and
                math.isfinite(self.leg_relax_ramp_s) and self.leg_relax_ramp_s >= 0.0 and
                math.isfinite(self.leg_relax_posture_cost) and self.leg_relax_posture_cost >= 0.0 and
                math.isfinite(self.leg_relax_max_rad_s) and self.leg_relax_max_rad_s > 0.0 and
                math.isfinite(self.leg_relax_timeout_s) and self.leg_relax_timeout_s >= self.leg_relax_grace_s):
            raise ValueError("leg_occlusion_relax requires grace_s >= 0, relax_ramp_s >= 0, posture_cost >= 0, "
                             "max_rad_s > 0, timeout_s >= grace_s")
        self._base_posture_cost = np.full(self.model.nv, pc, dtype=np.float64)
        self.posture_task = None
        if pc > 0.0 or self.leg_relax_enabled:
            self.posture_task = mink.PostureTask(self.model, cost=self._base_posture_cost.copy())
            self.posture_task.set_target(np.r_[0.0, 0.0, self.geom.pelvis_rest_z, 1.0, 0.0, 0.0, 0.0, self.posture_q])
            self.core.extra_tasks = [self.posture_task]
        self._leg_dof_adr: dict[str, np.ndarray] = {}
        self._leg_relax_box: dict[str, JointBoxLimit] = {}
        for side in SIDES:
            jnames = [f"{side}_{j}_joint" for j in LIMB_JOINTS["leg"]]
            self._leg_dof_adr[f"{side}_leg"] = np.array(
                [int(self.model.jnt_dofadr[self.model.joint(n).id]) for n in jnames], dtype=np.int64
            )
            self._leg_relax_box[f"{side}_leg"] = JointBoxLimit(self.model, jnames)
        # Elbow angle task (NOT in GMR; module docstring Method 8b). Per-DoF cost: only the elbows of tracked arms.
        eac = float(c.get("elbow_angle_cost", 0.0))
        if not eac >= 0.0:
            raise ValueError("elbow_angle_cost must be >= 0")
        self.elbow_angle_cost = eac
        self.elbow_task = None
        if eac > 0.0:
            if not self.elbow_straight_rad:
                self.elbow_straight_rad = {s: elbow_straight_angle(self.model, rcfg["bodies"], s) for s in SIDES}
            self._elbow_adr = {}
            for s in SIDES:
                j = self.model.joint(f"{s}_elbow_joint")
                self._elbow_adr[s] = (int(self.model.jnt_qposadr[j.id]), int(self.model.jnt_dofadr[j.id]),
                                      self.spec.index(f"{s}_elbow_joint"))
            self.elbow_task = mink.PostureTask(self.model, cost=np.zeros(self.model.nv))
            self.core.extra_tasks = list(self.core.extra_tasks) + [self.elbow_task]
        # Swivel hold and release blend (NOT in GMR; module docstring Method 9).
        sw = c.get("swivel_hold") or {"enabled": False}
        self.swivel_hold_sin: tuple[float, float] | None = None
        self._swivel_limit = {}
        if bool(sw.get("enabled", False)):
            lo, hi = (float(v) for v in sw["sin_bend_hold_release"])
            if not 0.0 < lo <= hi < 1.0:
                raise ValueError("swivel_hold.sin_bend_hold_release must satisfy 0 < hold <= release < 1")
            self.swivel_hold_sin = (lo, hi)
            for s in SIDES:
                self._swivel_limit[s] = JointBoxLimit(self.model, [f"{s}_shoulder_yaw_joint"])
        self._yaw_adr = {s: int(self.model.jnt_qposadr[self.model.joint(f"{s}_shoulder_yaw_joint").id]) for s in SIDES}
        self.release_blend_s = float(c.get("release_blend_s", 0.0))
        if not self.release_blend_s >= 0.0:
            raise ValueError("release_blend_s must be >= 0")
        self.trunk_hold_max_s = float(c.get("trunk_hold_max_s", 0.0))
        if not self.trunk_hold_max_s >= 0.0:
            raise ValueError("trunk_hold_max_s must be >= 0")
        fh = c.get("foot_orientation_hold") or {"enabled": False}
        self.foot_hold_enabled = bool(fh.get("enabled", False))
        self.foot_hold_tau_s = float(fh.get("decay_tau_s", 0.25))
        self.foot_hold_max_s = float(fh.get("max_hold_s", 0.75))
        self.foot_hold_quality = float(fh.get("quality", 0.8))
        self.foot_min_recover_frames = int(fh.get("min_recover_frames", 1))
        self.foot_recover_max_rad_s = float(fh.get("recover_max_rad_s", 0.0))
        if not (math.isfinite(self.foot_hold_tau_s) and self.foot_hold_tau_s >= 0.0 and
                math.isfinite(self.foot_hold_max_s) and self.foot_hold_max_s >= 0.0 and
                math.isfinite(self.foot_hold_quality) and 0.0 <= self.foot_hold_quality <= 1.0 and
                self.foot_min_recover_frames >= 1 and
                math.isfinite(self.foot_recover_max_rad_s) and self.foot_recover_max_rad_s >= 0.0):
            raise ValueError("foot_orientation_hold requires decay_tau_s >= 0, max_hold_s >= 0, quality in [0, 1], "
                             "min_recover_frames >= 1, recover_max_rad_s >= 0")
        tvb = c.get("two_view_bridge") or {"enabled": False}
        self.two_view_bridge_enabled = bool(tvb.get("enabled", False))
        self.two_view_max_reproj_px = float(tvb.get("max_reproj_px", 5.0))
        self.two_view_length_tol = float(tvb.get("length_tol_ratio", 0.10))
        self.two_view_max_speed = float(tvb.get("max_speed_m_s", 1.8))
        self.two_view_max_bridge_s = float(tvb.get("max_bridge_s", 0.5))
        if not (math.isfinite(self.two_view_max_reproj_px) and self.two_view_max_reproj_px > 0.0 and
                math.isfinite(self.two_view_length_tol) and 0.0 < self.two_view_length_tol < 1.0 and
                math.isfinite(self.two_view_max_speed) and self.two_view_max_speed > 0.0 and
                math.isfinite(self.two_view_max_bridge_s) and self.two_view_max_bridge_s > 0.0):
            raise ValueError("two_view_bridge requires max_reproj_px > 0, length_tol_ratio in (0, 1), "
                             "max_speed_m_s > 0, max_bridge_s > 0")
        self._waist_idx = self.spec.indices([n for n in self.spec.joint_names if n.startswith("waist_")])
        self._limb_joint_idx = {limb: self.spec.indices([f"{limb.split('_')[0]}_{j}_joint"
                                                          for j in LIMB_JOINTS[limb.split('_')[1]]]) for limb in LIMBS}
        g = self.geom
        self._foot_link, self._foot_pos_off, self._foot_rot_off = {}, {}, {}
        for link, (body, _pw, _rw, po, ro) in self.ik["ik_match_table1"].items():
            for s in SIDES:
                if body == f"{s}_foot":
                    self._foot_link[s] = link
                    self._foot_pos_off[s] = np.asarray(po, dtype=np.float64) - float(self.ik["ground_height"]) * \
                        np.array([0.0, 0.0, 1.0])
                    self._foot_rot_off[s] = matrix_from_quat_wxyz(np.asarray(ro, dtype=np.float64))
        if self.root_height == "sole_clearance" and any(
                self._foot_link.get(s) != body_name(rcfg["bodies"]["foot"], s) for s in SIDES):
            raise ValueError("sole_clearance needs the IK foot links to be the robot foot bodies of the sole geometry")
        self._mid_hip_off = 0.5 * (g.hip_off["left"] + g.hip_off["right"])
        self._mid_sh_off = 0.5 * (g.sh_off["left"] + g.sh_off["right"])
        self.robot_hip_standing_z = float(g.pelvis_rest_z + self._mid_hip_off[2])
        self.robot_trunk_m = float(np.linalg.norm(g.torso_off + self._mid_sh_off - self._mid_hip_off))
        self.robot_arm_m = float(np.mean([g.lengths[s]["upper"] + g.lengths[s]["fore"] for s in SIDES]))
        self.last_diagnostics = GmrStepDiagnostics()
        self.reset()

    # ---- state ---------------------------------------------------------------------------------------------------
    def _stance_q(self, yaw: float) -> np.ndarray:
        return np.r_[0.0, 0.0, self.geom.pelvis_rest_z, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2), self.posture_q]

    @property
    def pelvis_rest_z(self) -> float:
        return self.geom.pelvis_rest_z

    @property
    def scale(self) -> float | None:
        r = self.calibration.result
        return None if r is None else r.scale

    def reset(self) -> None:
        self.calibration.reset()
        self._t_prev: float | None = None
        self._reset_ik_state()

    def _reset_ik_state(self) -> None:
        self._origin_xy: np.ndarray | None = None
        self._yaw = 0.0
        self._scale_info: dict | None = None
        self._clear = 0.0
        self._last_root_z = self.robot_hip_standing_z
        q0 = self._stance_q(0.0)
        self._q_out = q0.copy()
        self._q_stance = q0.copy()
        self._t_calib_end = -math.inf
        self._t_solve: float | None = None
        self._ref_for_dq: tuple[float, np.ndarray] | None = None
        self._dq_ema: np.ndarray | None = None
        self._swivel_held: dict[str, float | None] = {s: None for s in SIDES}
        self._held_prev = np.zeros(N_JOINTS, dtype=bool)       # joints held in the last tracking frame
        self._blend_from = np.full(N_JOINTS, np.nan)            # release blend: published value at release
        self._blend_t0 = np.full(N_JOINTS, np.nan)              # release time (NaN = no blend running)
        self._trunk_last: tuple | None = None                  # (t, pelvis BodyPose, torso BodyPose) of the last good trunk
        self._trunk_held_prev = False
        self._root_blend: tuple[float, np.ndarray] | None = None   # (release time, published root pose (7,))
        self._foot_rel_R: dict[str, np.ndarray] = {s: np.eye(3) for s in SIDES}
        self._foot_rel_t: dict[str, float] = {s: -math.inf for s in SIDES}
        self._foot_eff_rel_R: dict[str, np.ndarray] = {s: np.eye(3) for s in SIDES}
        self._foot_eff_t: dict[str, float | None] = {s: None for s in SIDES}
        self._foot_valid_streak: dict[str, int] = {s: 0 for s in SIDES}
        self._foot_was_unknown: dict[str, bool] = {s: False for s in SIDES}
        self._foot_orientation_held: set[str] = set()
        self._foot_recovering: set[str] = set()
        self._leg_missing_t0: dict[str, float | None] = {"left_leg": None, "right_leg": None}
        if self.posture_task is not None:
            self.posture_task.set_cost(self._base_posture_cost.copy())
        self._last_3v_t = np.full(NUM_KEYPOINTS, -math.inf, dtype=np.float64)
        self._last_3v_pts = np.full((NUM_KEYPOINTS, 3), np.nan, dtype=np.float64)
        self.core.configuration.update(q0)

    # ---- helpers -------------------------------------------------------------------------------------------------
    def _motion_skeleton(self, sk: Skeleton3D) -> Skeleton3D:
        keep = np.asarray(sk.valid, dtype=bool) & np.all(np.isfinite(sk.points_m), axis=1) & \
            (np.asarray(sk.n_views) >= self.min_views)
        pts = np.where(keep[:, None], np.asarray(sk.points_m, dtype=np.float64), np.nan)
        return Skeleton3D(seq=sk.seq, t_capture_s=sk.t_capture_s, points_m=pts, valid=keep,
                          n_views=np.where(keep, sk.n_views, 0), reproj_px=np.where(keep, sk.reproj_px, np.nan),
                          tracking_state=sk.tracking_state, filtered=sk.filtered, backend=sk.backend)

    def _upgrade_two_view_skeleton(self, sk: Skeleton3D) -> tuple[Skeleton3D, tuple[str, ...]]:
        """Post-calibration consistency-gated 2-view bridge (Method 9e; OFF by default). Never active during operator
        calibration and never upgrades head, toes, or hand MCP keypoints."""
        res = self.calibration.result
        if not self.two_view_bridge_enabled or self.calibration.state != "calibrated" or res is None:
            return sk, ()
        p = np.asarray(sk.points_m, dtype=np.float64)
        nv_orig = np.asarray(sk.n_views, dtype=np.int64)
        rp = np.asarray(sk.reproj_px, dtype=np.float64)
        valid = np.asarray(sk.valid, dtype=bool) & np.all(np.isfinite(p), axis=1)
        cand = valid & (nv_orig == 2) & np.isfinite(rp) & (rp <= self.two_view_max_reproj_px)
        if not np.any(cand):
            return sk, ()
        segs = {
            "hip_width": ("left_hip", "right_hip"),
            "shoulder_width": ("left_shoulder", "right_shoulder"),
            "left_thigh": ("left_hip", "left_knee"),
            "right_thigh": ("right_hip", "right_knee"),
            "left_shank": ("left_knee", "left_ankle"),
            "right_shank": ("right_knee", "right_ankle"),
            "left_upper_arm": ("left_shoulder", "left_elbow"),
            "right_upper_arm": ("right_shoulder", "right_elbow"),
            "left_forearm": ("left_elbow", "left_wrist"),
            "right_forearm": ("right_elbow", "right_wrist"),
        }
        ref_len = res.segment_lengths_m
        adj: dict[int, list[tuple[int, float]]] = {}
        for sname, (a, b) in segs.items():
            if sname in ref_len:
                ia, ib = KP[a], KP[b]
                adj.setdefault(ia, []).append((ib, float(ref_len[sname])))
                adj.setdefault(ib, []).append((ia, float(ref_len[sname])))
        idx_to_name = {idx: name for name, idx in KP.items()}
        nv = nv_orig.copy()
        t_s = float(sk.t_capture_s)
        tol = self.two_view_length_tol
        bridged: list[str] = []
        for j in np.flatnonzero(cand):
            ji = int(j)
            neighbors = adj.get(ji)
            if not neighbors:
                continue
            if not any(valid[nb] and nv_orig[nb] >= self.min_views for nb, _ in neighbors):
                continue
            dt = t_s - float(self._last_3v_t[ji])
            if not (0.0 < dt <= self.two_view_max_bridge_s and np.all(np.isfinite(self._last_3v_pts[ji]))):
                continue
            if float(np.linalg.norm(p[ji] - self._last_3v_pts[ji])) / dt > self.two_view_max_speed:
                continue
            if not all((1.0 - tol) * l_ref <= float(np.linalg.norm(p[ji] - p[nb])) <= (1.0 + tol) * l_ref
                       for nb, l_ref in neighbors if valid[nb] and nv_orig[nb] >= 2):
                continue
            nv[ji] = self.min_views
            bridged.append(idx_to_name[ji])
        if not bridged:
            return sk, ()
        return Skeleton3D(seq=sk.seq, t_capture_s=sk.t_capture_s, points_m=sk.points_m, valid=sk.valid,
                          n_views=nv, reproj_px=sk.reproj_px, tracking_state=sk.tracking_state,
                          filtered=sk.filtered, backend=sk.backend), tuple(bridged)

    def _reference(self, sk: Skeleton3D, q: np.ndarray, dq: np.ndarray, status: str) -> RobotReference:
        return RobotReference(seq=int(sk.seq), t_capture_s=float(sk.t_capture_s), t_host_publish_s=math.nan,
                              root_pos_m=q[0:3].copy(), root_quat_wxyz=q[3:7].copy(), joint_pos_rad=q[7:].copy(),
                              root_lin_vel_m_s=dq[0:3].copy(), root_ang_vel_rad_s=dq[3:6].copy(),
                              joint_vel_rad_s=dq[6:].copy(), status=status, source=self.name)

    def _velocity(self, q: np.ndarray, t_s: float) -> np.ndarray:
        dq = np.zeros(6 + N_JOINTS)
        dt = 0.0
        if self._ref_for_dq is not None:
            t0, q0 = self._ref_for_dq
            dt = t_s - t0
            dq[:3] = (q[:3] - q0[:3]) / dt
            dq[3:6] = (rotation_from_quat_wxyz(q0[3:7]).inv() * rotation_from_quat_wxyz(q[3:7])).as_rotvec() / dt
            dq[6:] = (q[7:] - q0[7:]) / dt
        if self._vel_filter_mode == "ema" and self._vel_ema_tau_s > 0.0 and dt > 0.0:
            if self._dq_ema is None or dt > self._vel_reset_gap_s:
                self._dq_ema = dq.copy()
            else:
                alpha = dt / (self._vel_ema_tau_s + dt)
                self._dq_ema = self._dq_ema + alpha * (dq - self._dq_ema)
            return self._dq_ema.copy()
        return dq

    def _hold(self, sk, diag: GmrStepDiagnostics, t0: float, *reasons: str) -> RobotReference:
        self._dq_ema = None
        diag.status = "no_valid_reference"
        diag.reasons = tuple(reasons)
        diag.total_ms = 1e3 * (time.perf_counter() - t0)
        self.last_diagnostics = diag
        return self._reference(sk, self._q_out, np.zeros(6 + N_JOINTS), "no_valid_reference")

    def _calibrate_scales(self) -> dict:
        """Scale factors and ground shift from the frozen operator calibration (module docstring, Method 1 and 3)."""
        res = self.calibration.result
        s_leg = float(res.scale)
        use_floor = self.apply_floor_offset and math.isfinite(res.floor_offset_m)
        floor = float(res.floor_offset_m) if use_floor else 0.0
        notes = [] if use_floor else ["floor_offset_not_applied"]
        arms = [res.segment_lengths_m[f"{s}_upper_arm"] + res.segment_lengths_m[f"{s}_forearm"] for s in SIDES
                if f"{s}_upper_arm" in res.segment_lengths_m and f"{s}_forearm" in res.segment_lengths_m]
        if arms:
            s_upper = (self.robot_trunk_m + self.robot_arm_m) / (float(res.torso_length_m) + float(np.mean(arms)))
        else:
            s_upper = s_leg
            notes.append("arm_medians_missing_s_upper_eq_s_leg")
        dz = self.robot_hip_standing_z - s_leg * (float(res.standing_hip_height_m) - floor)
        groups = {"leg": s_leg, "upper": s_upper}
        table = {body: float(mult) * groups[self.ik["scale_groups"][body]]
                 for body, mult in self.ik["human_scale_table"].items()}
        return {"s_leg": s_leg, "s_upper": s_upper, "floor_offset_m": floor, "ground_shift_m": float(dz),
                "table": table, "notes": tuple(notes)}

    def _scaled_data(self, p: np.ndarray, frames: BodyFrames, Rp: np.ndarray, Rt: np.ndarray,
                     hold_root_z: bool = False) -> dict:
        """{human body: (scaled position (3,), quat_wxyz or None)}; bodies whose position is unknown are omitted."""
        info = self._scale_info
        poses = frames.poses
        t_s = float(frames.t_capture_s)
        self._foot_orientation_held = set()
        self._foot_recovering = set()
        eff_quat: dict[str, np.ndarray | None] = {
            n: (None if poses[n].quat_wxyz is None else np.asarray(poses[n].quat_wxyz, dtype=np.float64))
            for n in HUMAN_BODIES
        }
        if self.foot_hold_enabled:
            yaw = math.atan2(float(Rp[1, 0]), float(Rp[0, 0]))
            cy, sy = math.cos(yaw), math.sin(yaw)
            Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
            for s in SIDES:
                fname = f"{s}_foot"
                t_prev_f = self._foot_eff_t[s]
                dt_f = 0.02 if t_prev_f is None else max(1e-4, min(t_s - t_prev_f, 0.2))
                self._foot_eff_t[s] = t_s
                if eff_quat[fname] is not None:
                    R_meas_rel = Rz.T @ matrix_from_quat_wxyz(eff_quat[fname])
                    self._foot_valid_streak[s] += 1
                    if self._foot_was_unknown[s]:
                        if self._foot_valid_streak[s] < self.foot_min_recover_frames:
                            R_eff = self._foot_eff_rel_R[s]
                            self._foot_orientation_held.add(fname)
                            self._foot_recovering.add(fname)
                        elif self.foot_recover_max_rad_s > 0.0:
                            R_prev = self._foot_eff_rel_R[s]
                            rotvec = Rotation.from_matrix(R_prev.T @ R_meas_rel).as_rotvec()
                            ang = float(np.linalg.norm(rotvec))
                            max_ang = self.foot_recover_max_rad_s * dt_f
                            if ang > max_ang:
                                R_eff = R_prev @ Rotation.from_rotvec(rotvec * (max_ang / ang)).as_matrix()
                                self._foot_recovering.add(fname)
                            else:
                                R_eff = R_meas_rel
                                self._foot_was_unknown[s] = False
                        else:
                            R_eff = R_meas_rel
                            self._foot_was_unknown[s] = False
                    else:
                        R_eff = R_meas_rel
                    self._foot_eff_rel_R[s] = R_eff
                    self._foot_rel_R[s] = R_eff
                    self._foot_rel_t[s] = t_s
                    eff_quat[fname] = quat_wxyz_from_matrix(Rz @ R_eff)
                elif self.rot_weight_scale[fname] > 0.0:
                    self._foot_valid_streak[s] = 0
                    self._foot_was_unknown[s] = True
                    age = max(0.0, t_s - self._foot_rel_t[s]) if math.isfinite(self._foot_rel_t[s]) else math.inf
                    if age >= self.foot_hold_max_s or self.foot_hold_max_s == 0.0 or self.foot_hold_tau_s == 0.0:
                        R_rel = np.eye(3)
                    else:
                        w = math.exp(-age / self.foot_hold_tau_s)
                        R_rel = Rotation.from_rotvec(w * Rotation.from_matrix(self._foot_rel_R[s]).as_rotvec()).as_matrix()
                    self._foot_eff_rel_R[s] = R_rel
                    eff_quat[fname] = quat_wxyz_from_matrix(Rz @ R_rel)
                    self._foot_orientation_held.add(fname)
        quat = lambda n: eff_quat[n]                                                        # noqa: E731
        mid_hip = poses["pelvis"].position_m
        shift = np.array([self._origin_xy[0], self._origin_xy[1], info["floor_offset_m"]])
        if self.scaling == "root_relative":
            data = {n: (np.asarray(poses[n].position_m) - shift, quat(n)) for n in HUMAN_BODIES
                    if np.all(np.isfinite(poses[n].position_m))}
            return gmr_scale_human_data(data, "pelvis", info["table"])
        g, s_leg = self.geom, info["s_leg"]
        P = s_leg * (mid_hip - shift)
        if self.root_height == "scaled_hip":
            P[2] += info["ground_shift_m"]
        else:
            P[2] = 0.0                                        # set from the sole clearance below
        data = {"pelvis": (P, quat("pelvis"))}
        torso_base = P + Rp @ (g.torso_off - self._mid_hip_off)
        data["torso"] = (torso_base + Rt @ self._mid_sh_off, quat("torso"))
        for s in SIDES:
            hip = P + Rp @ (g.hip_off[s] - self._mid_hip_off)
            u1 = _unit(p[KP[f"{s}_knee"]] - p[KP[f"{s}_hip"]])
            u2 = _unit(p[KP[f"{s}_ankle"]] - p[KP[f"{s}_knee"]])
            if u1 is not None and u2 is not None:
                knee = hip + (self.leg_reach_scale * g.lengths[s]["thigh"]) * u1
                data[f"{s}_knee"] = (knee, None)
                data[f"{s}_foot"] = (knee + (self.leg_reach_scale * g.lengths[s]["shank"]) * u2, quat(f"{s}_foot"))
            shoulder = torso_base + Rt @ g.sh_off[s]
            u3 = _unit(p[KP[f"{s}_elbow"]] - p[KP[f"{s}_shoulder"]])
            u4 = _unit(p[KP[f"{s}_wrist"]] - p[KP[f"{s}_elbow"]])
            if u3 is not None and u4 is not None:
                elbow = shoulder + g.lengths[s]["upper"] * u3
                data[f"{s}_elbow"] = (elbow, None)
                data[f"{s}_hand"] = (elbow + g.lengths[s]["fore"] * u4, quat(f"{s}_hand"))
        if self.root_height == "scaled_hip":
            self._last_root_z = float(P[2])
            return data
        soles = [p[KP[f"{s}_{n}"], 2] for s in SIDES for n in ("heel", "big_toe", "small_toe")
                 if np.all(np.isfinite(p[KP[f"{s}_{n}"]]))]
        if soles:
            self._clear = max(0.0, float(min(soles)) - info["floor_offset_m"])
        lows = []
        for s in SIDES:
            if f"{s}_foot" not in data:
                continue
            pos, q_h = data[f"{s}_foot"]
            if q_h is not None:
                R_link = matrix_from_quat_wxyz(q_h) @ self._foot_rot_off[s]
            else:                                             # position-only foot: its current rotation
                R_link = self.core.configuration.get_transform_frame_to_world(
                    self._foot_link[s], "body").rotation().as_matrix()
            origin = pos + R_link @ self._foot_pos_off[s]
            lows.append(float((origin + g.sole_local[s] @ R_link.T)[:, 2].min()))
        z = self._clear - min(lows) if lows and not hold_root_z else self._last_root_z
        self._last_root_z = float(z)
        dz = np.array([0.0, 0.0, z])
        return {n: (pos + dz, q_h) for n, (pos, q_h) in data.items()}

    # ---- one frame -----------------------------------------------------------------------------------------------
    def step(self, skeleton: Skeleton3D) -> RobotReference:
        t0 = time.perf_counter()
        p_all = np.asarray(skeleton.points_m, dtype=np.float64)
        if p_all.shape != (NUM_KEYPOINTS, 3):
            raise ValueError(f"points_m must be ({NUM_KEYPOINTS}, 3)")
        t_s = float(skeleton.t_capture_s)
        if not math.isfinite(t_s) or (self._t_prev is not None and not t_s > self._t_prev):
            raise ValueError("t_capture_s must be finite and strictly increasing")
        self._t_prev = t_s
        sk_in, bridged = self._upgrade_two_view_skeleton(skeleton)
        obs = self.calibration.observe(sk_in)
        diag = GmrStepDiagnostics(calibration_state=obs.state, calibration=obs, two_view_bridged=bridged)
        if obs.recalibrated is not None:
            self._reset_ik_state()
        sk = self._motion_skeleton(sk_in)
        frames, frame_reasons = self.frames_builder.build_with_reasons(sk)
        diag.body_frames, diag.body_frame_reasons = frames, frame_reasons
        p = sk.points_m

        if not obs.calibrated or obs.just_calibrated:                      # calibration phase: stance, never tracked
            lh, rh = p[KP["left_hip"]], p[KP["right_hip"]]
            if np.all(np.isfinite(p[[KP["left_hip"], KP["right_hip"], KP["left_shoulder"], KP["right_shoulder"]]])):
                lat = lh - rh
                self._yaw = float(math.atan2(lat[1], lat[0]) - math.pi / 2)
            q = self._stance_q(self._yaw)
            self.core.configuration.update(q)
            self._q_out = self._q_stance = q
            self._t_calib_end = t_s
            self._t_solve = t_s
            self._ref_for_dq = (t_s, q.copy())
            self._dq_ema = None
            if obs.just_calibrated:
                self._scale_info = self._calibrate_scales()
                keep_3v = (np.asarray(skeleton.valid, dtype=bool) & np.all(np.isfinite(p_all), axis=1) &
                           (np.asarray(skeleton.n_views) >= self.min_views))
                self._last_3v_t[keep_3v] = t_s
                self._last_3v_pts[keep_3v] = p_all[keep_3v]
            diag.status, diag.held_groups, diag.reasons = "calibrating", ("calibration",), obs.reasons
            diag.scale = self._scale_info
            diag.total_ms = 1e3 * (time.perf_counter() - t0)
            self.last_diagnostics = diag
            return self._reference(skeleton, q, np.zeros(6 + N_JOINTS), "calibrating")

        diag.scale = self._scale_info
        if skeleton.tracking_state == "LOST":
            return self._hold(skeleton, diag, t0, "skeleton_lost")
        trunk_hold = False
        if not obs.frame_accepted:
            if set(obs.reasons) <= {"trunk_few_views", "trunk_missing"} and self._trunk_last is not None and \
                    t_s - self._trunk_last[0] <= self.trunk_hold_max_s:
                trunk_hold = True                             # Method 9c: only the trunk is unobserved, briefly
                poses = dict(frames.poses)
                poses["pelvis"], poses["torso"] = self._trunk_last[1], self._trunk_last[2]
                frames = BodyFrames(frames.seq, frames.t_capture_s, poses)
                diag.body_frames, diag.trunk_hold = frames, True
            else:
                return self._hold(skeleton, diag, t0, *obs.reasons)
        Rp = rotation_matrix(frames.poses["pelvis"])
        Rt = rotation_matrix(frames.poses["torso"])
        if Rp is None or Rt is None or not np.all(np.isfinite(frames.poses["pelvis"].position_m)):
            return self._hold(skeleton, diag, t0, "trunk_frames_unknown",
                              *(f"{k}:{v}" for k, v in frame_reasons.items() if k in ("pelvis", "torso")))
        if self._origin_xy is None:
            self._origin_xy = np.asarray(frames.poses["pelvis"].position_m[:2], dtype=np.float64).copy()
        if not trunk_hold:
            self._trunk_last = (t_s, frames.poses["pelvis"], frames.poses["torso"])

        t1 = time.perf_counter()
        data = self._scaled_data(p, frames, Rp, Rt, hold_root_z=trunk_hold)
        held = ["trunk_hold"] if trunk_hold else []
        extra = [self.waist_freeze] if trunk_hold else []
        rejected: list[str] = []
        if self.arm_gate is not None:
            gate = self.arm_gate.inspect(p, self.calibration.result)
            diag.arm_gate = gate
            rejected = [s for s in SIDES if gate[s]["reasons"]]
            for s in rejected:                                # held below like an unknown limb (zero velocity)
                data.pop(f"{s}_elbow", None)
                data.pop(f"{s}_hand", None)
        diag.arm_rejected = tuple(rejected)
        posture_cost = self._base_posture_cost.copy()
        relaxed_legs: list[str] = []
        leg_timeout_reason: str | None = None
        for limb, members in LIMBS.items():
            is_leg = limb in ("left_leg", "right_leg")
            if not all(m in data for m in members):
                held.append(limb)
                for m in members:
                    data.pop(m, None)
                if is_leg and self.leg_relax_enabled and not trunk_hold:
                    if self._leg_missing_t0[limb] is None:
                        self._leg_missing_t0[limb] = t_s
                    dur = max(0.0, t_s - self._leg_missing_t0[limb])
                    if dur > self.leg_relax_timeout_s:
                        leg_timeout_reason = f"{limb}_hold_timeout"
                    elif dur > self.leg_relax_grace_s:
                        dt_lr = 0.02 if self._t_solve is None else max(1e-3, min(t_s - self._t_solve, 0.1))
                        box = self._leg_relax_box[limb]
                        box.set_box(self.core.configuration.q, self.leg_relax_max_rad_s * dt_lr)
                        extra.append(box)
                        ramp = 1.0 if self.leg_relax_ramp_s == 0.0 else min(
                            1.0, (dur - self.leg_relax_grace_s) / self.leg_relax_ramp_s
                        )
                        adr = self._leg_dof_adr[limb]
                        posture_cost[adr] = (
                            self._base_posture_cost[adr] * (1.0 - ramp) + self.leg_relax_posture_cost * ramp
                        )
                        relaxed_legs.append(limb)
                        held.append(f"{limb}_relax")
                    else:
                        extra.append(self.limb_freeze[limb])
                else:
                    extra.append(self.limb_freeze[limb])
            elif is_leg:
                self._leg_missing_t0[limb] = None
        if self.posture_task is not None:
            self.posture_task.set_cost(posture_cost)
        diag.leg_relaxed = tuple(relaxed_legs)
        diag.foot_recovering = tuple(sorted(self._foot_recovering))
        if leg_timeout_reason is not None:
            diag.held_groups = tuple(held)
            return self._hold(skeleton, diag, t0, leg_timeout_reason)
        held += [f"{s}_arm_quality_{self.arm_gate_mode}" for s in rejected]
        if self.elbow_task is not None:
            cost = np.zeros(self.model.nv)
            tgt = self.core.configuration.q.copy()
            for s in SIDES:
                if f"{s}_elbow" not in data or f"{s}_hand" not in data:
                    continue                                  # held arm: frozen by limb_freeze, no angle task
                u3 = _unit(p[KP[f"{s}_elbow"]] - p[KP[f"{s}_shoulder"]])
                u4 = _unit(p[KP[f"{s}_wrist"]] - p[KP[f"{s}_elbow"]])
                bend = math.acos(float(np.clip(np.dot(u3, u4), -1.0, 1.0)))
                qa, da, si = self._elbow_adr[s]
                tgt[qa] = float(np.clip(self.elbow_straight_rad[s] - bend, self.lo[si], self.hi[si]))
                cost[da] = self.elbow_angle_cost
                diag.elbow_bend_rad[s] = bend
            self.elbow_task.set_cost(cost)
            self.elbow_task.set_target(tgt)
        if self.swivel_hold_sin is not None:
            lo, hi = self.swivel_hold_sin
            for s in SIDES:
                if f"{s}_elbow" not in data or f"{s}_hand" not in data:
                    continue                                  # arm held: limb_freeze already keeps the yaw
                u3 = _unit(p[KP[f"{s}_elbow"]] - p[KP[f"{s}_shoulder"]])
                u4 = _unit(p[KP[f"{s}_wrist"]] - p[KP[f"{s}_elbow"]])
                sin_b = float(np.linalg.norm(np.cross(u3, u4)))
                if self._swivel_held[s] is None and sin_b < lo:
                    self._swivel_held[s] = float(self.core.configuration.q[self._yaw_adr[s]])
                elif self._swivel_held[s] is not None and sin_b >= hi:
                    self._swivel_held[s] = None
                if self._swivel_held[s] is not None:
                    hold_q = np.zeros(self.model.nq)
                    hold_q[self._yaw_adr[s]] = self._swivel_held[s]
                    self._swivel_limit[s].set_box(hold_q, 0.0)
                    extra.append(self._swivel_limit[s])
                    held.append(f"{s}_swivel_hold")
            diag.swivel_held = tuple(s for s in SIDES if self._swivel_held[s] is not None)
        for n in ("left_foot", "right_foot", "left_hand", "right_hand"):
            if n in data and frames.poses[n].quat_wxyz is None:
                held.append(f"{n}_orientation_unknown")
        rot_scale = {}
        for n in HUMAN_BODIES:
            if n in self._foot_orientation_held:
                q_qual = self.foot_hold_quality if self.quality_scaling else 1.0
            else:
                q_qual = float(frames.poses[n].orientation_quality) if self.quality_scaling else 1.0
            rot_scale[n] = self.rot_weight_scale[n] * q_qual
        ground = -self._scale_info["ground_shift_m"] if self.scaling == "root_relative" else 0.0
        self.core.set_targets(data, rot_scale, ground_offset=ground)
        q_prev = self.core.configuration.q.copy()
        hw = None
        if self.v_max is not None and self._t_solve is not None:
            hw = self.v_max * (t_s - self._t_solve)
            self.box.set_box(q_prev, hw)
            extra.append(self.box)
        if self.wrist_hold is not None:
            extra.append(self.wrist_hold)
        try:
            res = self.core.solve(extra_limits=extra)
        except mink.NoSolutionFound:
            if (self.v_max_hw is not None and self.v_max is not None and self._t_solve is not None
                    and not np.array_equal(self.v_max_hw, self.v_max)):
                self.core.configuration.update(q_prev)
                hw = self.v_max_hw * (t_s - self._t_solve)
                self.box.set_box(q_prev, hw)
                diag.velocity_box_fallback = True
                try:
                    res = self.core.solve(extra_limits=extra)
                except mink.NoSolutionFound:
                    self.core.configuration.update(q_prev)
                    diag.held_groups = tuple(held) + ("ik_infeasible",)
                    return self._hold(skeleton, diag, t0, "ik_infeasible")
            else:
                self.core.configuration.update(q_prev)
                diag.held_groups = tuple(held) + ("ik_infeasible",)
                return self._hold(skeleton, diag, t0, "ik_infeasible")
        diag.solve_ms = 1e3 * (time.perf_counter() - t1)
        self._t_solve = t_s
        q = self.core.configuration.q
        if not np.all(np.isfinite(q)):
            raise RuntimeError("GMR IK returned non-finite values")
        if np.any(q[7:] < self.lo - LIMIT_TOLERANCE_RAD) or np.any(q[7:] > self.hi + LIMIT_TOLERANCE_RAD):
            raise RuntimeError("GMR IK left the joint limits")
        q = q.copy()
        q[7:] = np.clip(q[7:], self.lo, self.hi)            # numerical excursions <= 1e-4 rad only (checked above)
        q[3:7] /= np.linalg.norm(q[3:7])
        self.core.configuration.update(q)
        if hw is not None:
            at_box = np.flatnonzero(np.abs(q[7:] - q_prev[7:]) >= hw - 1e-6)
            diag.velocity_limited_joints = int(at_box.size)
            diag.velocity_limited = tuple(int(i) for i in at_box)
        a = (t_s - self._t_calib_end) / max(float(self.cfg["shared"]["startup_blend_s"]), 1e-9)
        if a < 1.0:
            st = self._q_stance
            q_out = q.copy()
            q_out[:3] = st[:3] + a * (q[:3] - st[:3])
            q_out[7:] = st[7:] + a * (q[7:] - st[7:])
            r0, r1 = rotation_from_quat_wxyz(st[3:7]), rotation_from_quat_wxyz(q[3:7])
            q_out[3:7] = quat_wxyz_from_rotation(r0 * Rotation.from_rotvec(a * (r0.inv() * r1).as_rotvec()))
            q = q_out
            held.append("blend")
        held_now = np.zeros(N_JOINTS, dtype=bool)
        for limb in LIMBS:
            if limb in held:
                held_now[self._limb_joint_idx[limb]] = True
        for s in SIDES:
            if f"{s}_swivel_hold" in held:
                held_now[self.spec.index(f"{s}_shoulder_yaw_joint")] = True
        if trunk_hold:
            held_now[self._waist_idx] = True
        if self.release_blend_s > 0.0:
            if self._trunk_held_prev and not trunk_hold:
                self._root_blend = (t_s, self._q_out[:7].copy())
            if self._root_blend is not None:
                a_r = (t_s - self._root_blend[0]) / self.release_blend_s
                if a_r < 1.0:
                    q = q.copy()
                    r0 = rotation_from_quat_wxyz(self._root_blend[1][3:7])
                    r1 = rotation_from_quat_wxyz(q[3:7])
                    q[:3] = self._root_blend[1][:3] + a_r * (q[:3] - self._root_blend[1][:3])
                    q[3:7] = quat_wxyz_from_rotation(r0 * Rotation.from_rotvec(a_r * (r0.inv() * r1).as_rotvec()))
                else:
                    self._root_blend = None
            released = self._held_prev & ~held_now
            if np.any(released):
                self._blend_from[released] = self._q_out[7:][released]
                self._blend_t0[released] = t_s
            active = np.isfinite(self._blend_t0)
            if np.any(active):
                a_j = np.clip((t_s - self._blend_t0[active]) / self.release_blend_s, 0.0, 1.0)
                q = q.copy()
                q[7:][active] = self._blend_from[active] + a_j * (q[7:][active] - self._blend_from[active])
                done = np.flatnonzero(active)[a_j >= 1.0]
                self._blend_t0[done] = np.nan
                self._blend_from[done] = np.nan
                diag.release_blending = int(np.sum(a_j < 1.0))
                if diag.release_blending:
                    held.append("release_blend")
        self._held_prev = held_now
        self._trunk_held_prev = trunk_hold
        dq = self._velocity(q, t_s)
        self._q_out = q
        self._ref_for_dq = (t_s, q.copy())
        keep_3v = (np.asarray(skeleton.valid, dtype=bool) & np.all(np.isfinite(p_all), axis=1) &
                   (np.asarray(skeleton.n_views) >= self.min_views))
        self._last_3v_t[keep_3v] = t_s
        self._last_3v_pts[keep_3v] = p_all[keep_3v]
        diag.status = "tracking"
        diag.held_groups = tuple(held)
        diag.iterations, diag.task_error = res["iterations"], res["errors"]
        diag.active_costs = {f"{k + 1}:{e.link}": (float(e.task.cost[0]), tuple(float(x) for x in e.task.cost[3:]))
                             for k in range(2) for e in self.core.active[k]}
        diag.rotation_bodies = tuple(sorted({e.body for k in range(2) for e in self.core.active[k]
                                             if not e.position_only and np.any(e.task.cost[3:] > 0.0)}))
        diag.total_ms = 1e3 * (time.perf_counter() - t0)
        self.last_diagnostics = diag
        return self._reference(skeleton, q, dq, "tracking")


def retarget_skeletons_gmr(skeletons, retargeter: GmrRetargeter | None = None) -> dict:
    """Offline driver (frames fed one at a time after reset()). Returns q36 (T, 36), dq35 (T, 35), status (T,),
    total_ms (T,), solve_ms (T,), held (list), diagnostics (list), references (list)."""
    rt = retargeter if retargeter is not None else GmrRetargeter()
    rt.reset()
    refs, held, total, solve, diags = [], [], [], [], []
    for sk in skeletons:
        refs.append(rt.step(sk))
        d = rt.last_diagnostics
        held.append(d.held_groups)
        total.append(d.total_ms)
        solve.append(d.solve_ms)
        diags.append(d)
    return dict(q36=np.array([r.to_q36() for r in refs]), dq35=np.array([r.to_dq35() for r in refs]),
                status=np.array([r.status for r in refs]), total_ms=np.array(total), solve_ms=np.array(solve),
                held=held, diagnostics=diags, references=refs)


__all__ = ["GmrRetargeter", "GmrCore", "GmrStepDiagnostics", "JointBoxLimit", "derive_ik_offsets",
           "gmr_scale_human_data", "load_effective_config", "load_ik_config", "retarget_skeletons_gmr",
           "validate_ik_config", "GMR_COMMIT", "HUMAN_BODIES", "HAND_AXES_IN_LINK"]
