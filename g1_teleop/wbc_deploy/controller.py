"""Ported from g1_imitation/core/r5_g1_lowlevel.py (G1LowLevelController) (git 97c45ce + working tree 2026-11-11).
Changes: contracts types (RobotState, MotorCommand, RobotReference) replace the module-local ones and the R3 seqlock
snapshot (reference age = t_s - reference.t_host_publish_s); the policy is a wbc_deploy.interfaces.WholeBodyPolicy
and receives the conditioned RobotReference (step(state, reference)); control "sonic" is renamed "policy"; NEW
pose-alignment gate (alignment.py) before CLUTCH; NEW hard rule: a whole-body RL policy is never engaged in stage
"hang" (safety.py); reference root XY is expressed relative to the engage point and the root linear velocity is
rotated with the yaw offset (the old code blended raw camera-world XY, unused by SONIC); a reference published more
than watchdog.reference_max_future_ms in the future is invalid (clock mix-up), and so is one whose metadata breaks
the contract (seq not an integer or t_capture_s not finite: "malformed"; unknown source: "source_unknown"); a
LowState stamped more than watchdog.lowstate_max_future_ms in the future is not fresh (WAIT_STATE keeps waiting and
logs it once, later phases latch DAMPING "lowstate_clock_invalid"; the old one-sided age check accepted a frozen
state stamped by another clock forever); policy exceptions latch DAMPING inside the controller (the old runner did
that); a wrongly shaped / typed RobotState latches DAMPING (state_malformed) instead of raising, NaN telemetry
latches telemetry_nonfinite (safety.py); in WAIT_STATE the first failing check wins (unusable frame, state monitors,
mode_machine, startup gate) and a mode_machine mismatch is always written into the DAMPING event (the old code let
mode_machine_mismatch override a state fault and then ran the startup diagnosis on a malformed / NaN pose); nothing
is sent before a fresh LowState was seen, also when DAMPING was requested earlier, and the 50 Hz tick never latches
on a bad state in WAIT_STATE (the 500 Hz check decides once the robot is heard); a non-finite / out-of-limit stance
or a non-finite / non-positive stance height is rejected at construction; the damping command's q is finite and
float32-representable (kp = 0: it has no effect); every engage rejection is logged, and a reference still blended by
the loss fallback is rejected as "reference_fallback_<status>" (the old message said "reference_tracking_fresh");
stats(); the stance comes from the robot spec (SONIC v1.1 default_q) unless given. Phase names, event format (keys
only added), gains, thresholds and timing are unchanged; the order of the checks is unchanged outside WAIT_STATE.

G1 whole-body controller: state machine and safety layer between the reference bus, a whole-body policy and the
low-level motor command (重构方案 §5.2-5.3). Transport independent: the same object runs against the MuJoCo bench, the
DDS simulator and the real robot; the runner calls command_tick at 500 Hz and policy_tick at 50 Hz from two threads.

Constructor (the MuJoCo bench, the policy adapters and the transport runners build against this):
    G1Controller(policy, *, stage, control="policy", cfg=None, spec=None, stance_q=None, stance_height_m=None,
                 t_start_s=0.0, mode_machine_expected=None, collision_checker=None)
  policy                 wbc_deploy.interfaces.WholeBodyPolicy: kp, kd (29,) SDK order gains used in every powered
                         phase (RAMP uses them with the open-loop waist floor), step(state, reference) -> (29,) q
                         targets, reset() before the first STANCE step. With control "pd_reference" step() is never
                         called, only the gains are used.
  stage                  "dry_run" | "zero_gain" | "hang" | "ground" (safety.STAGES).
  control                "policy" (whole-body policy) | "pd_reference" (reference joints straight to PD, no balance:
                         dry_run / zero_gain / safety.pd_reference_stages only, never "ground").
  cfg                    configs/wbc_controller.json as a dict (default: loaded); callers may pass a modified copy.
  spec                   contracts.robot_spec.RobotSpec (default load_robot_spec(cfg["robot_spec"])): joint names,
                         limits, torque limits, groups, default stance.
  stance_q               (29,) controller stance (default spec.default_stance); target of RAMP, STANCE reference,
                         loss-fallback stance, alignment comparison.
  stance_height_m        pelvis height of the stance reference (default cfg["stance"]["height_m"]).
  t_start_s              host monotonic time of construction (origin of the WAIT_STATE phase clock).
  mode_machine_expected  LowState_.mode_machine the robot must report (from the robot binding), None = not checked.
  collision_checker      object with verify_ramp_plan(plan, ...) -> (ok, report) (default: the shared MuJoCo
                         self_collision.G1SelfCollisionChecker in powered stages when startup.check_ramp_self_collision;
                         loading it takes ~1 s and raises AssetMissing / AssetHashMismatch if the pinned MJCF is absent
                         or different: no powered stage without the pre-power collision gate).
  Raises ValueError for an unknown stage / control, pd_reference outside its stages, a configuration that lists a
  forbidden stage (safety.check_stage_rules), wrong gain / stance shapes, negative or non-finite gains, a non-finite
  stance or one outside the joint limits, a non-finite or non-positive stance height, or watchdog times that are not
  finite and positive; KeyError for a missing configuration key.
Calls
  command_tick(state, t_s) -> MotorCommand | None   500 Hz; None as long as no fresh RobotState has been seen, in every
                         phase (nothing is sent before the robot is heard, also after an early request_damping).
                         t_s = host monotonic time (s); a non-finite t_s raises ValueError (caller bug), nothing
                         inside a RobotState makes it raise.
  policy_tick(state, reference, t_s) -> dict        50 Hz, t_s strictly increasing; reference = newest
                         contracts RobotReference from the bus or None. Returns diagnostics (phase, ref_status,
                         ref_valid, ref_invalid, ref_age_ms, fallback, alignment, engage_rejected, q_ref (36,),
                         q_des (29,), reference = the conditioned RobotReference given to the policy).
  request_engage() / request_disengage() / request_safe_stop(t_s) / request_damping(reason, t_s),
  is_safe_stop_done(t_s), events, stats(), phase, damping_reason, startup_detail, mode_machine.
Inputs  RobotState: t_rx_s host monotonic receive time (fresh iff -lowstate_max_future_ms <= t_s - t_rx_s <=
        lowstate_stale_ms); q, dq (29,) rad, rad/s SDK order; pelvis IMU quaternion [w, x, y, z] (Z up, yaw origin
        arbitrary); body gyro rad/s; optional tau_est N m, motor_temp_c deg C, motor_error bitmask (absent = None; a
        NaN entry is a fault, never "unknown, carry on"); integer mode_machine; pressed remote buttons (frozenset).
        RobotReference (contracts.messages): root pose / velocities in the reference world W (+X fwd, +Y left, +Z up),
        joints SDK order; valid iff not None, status in VALID_TRACKING_STATUS ("tracking", "recovering"), finite, unit
        root quaternion, integer seq, finite t_capture_s, source a REFERENCE_SOURCE_CODES key, and
        -reference_max_future_ms <= age <= reference_stale_ms (age = t_s - t_host_publish_s).
Outputs MotorCommand per command tick: q target (rad), dq = 0, kp, kd, tau = 0, SDK order, plus the phase.
        The policy receives the conditioned RobotReference: STANCE -> the stance at the robot's measured heading
        (status "stance"); CLUTCH -> cosine blend over clutch_s from the stance to the aligned live reference;
        TRACK -> aligned live reference (status = loss-fallback status); UNCLUTCH -> blend back to the stance
        (status "returning_to_stance"). Aligned = yaw offset fixed once at engage (robot IMU heading - reference
        heading) applied to the root orientation and linear velocity, root XY relative to the engage point, z and
        joints unchanged. Its t_host_publish_s is the policy tick time.
Phases  WAIT_STATE -> RAMP (pre-power gate; two-stage collision-free cosine ramp + cosine gain soft start, open-loop
        waist kp floor) -> STANCE -> [engage: STANCE only, trackable reference, pose alignment passed, stage allows it]
        CLUTCH (2 s cosine) -> TRACK -> [disengage] UNCLUTCH -> STANCE.
        Safe stop: TRACK / CLUTCH -> UNCLUTCH -> STANCE (hold stance_hold_s) -> SOFT_STOP (kp -> 0, kd -> damping_kd,
        cosine over gain_decay_s) -> DAMPING. Any fault -> DAMPING immediately, latched (kp = 0, kd = damping_kd).
Stall (NEW 2026-11-17): a LowState older than lowstate_stale_ms or a policy target older than policy_target_stale_ms
        in RAMP / STANCE / CLUTCH / TRACK / UNCLUTCH first repeats the last command unchanged for up to stall_hold_ms
        (event "stall"); if the stall ends in time the run continues (event "stall_end") and a robot that was following
        (CLUTCH / TRACK) blends back to the stance (UNCLUTCH, reason "stall_recovered"); otherwise DAMPING as below.
Failure behaviour (DAMPING, latched): LowState older than lowstate_stale_ms + stall_hold_ms ("lowstate_stale"), stamped more than
        lowstate_max_future_ms in the future or with a non-finite stamp ("lowstate_clock_invalid"; in WAIT_STATE
        both only mean "not heard yet": nothing is sent); policy target older than policy_target_stale_ms + stall_hold_ms; any
        safety.state_fault (malformed or non-finite state, tilt per stage, joint outside limits + margin, joint speed,
        motor error, non-finite telemetry, temperature, torque ratio, remote damping combo); |q target - q| >
        max_tracking_error_rad in powered stages; unexpected mode_machine; unsafe startup pose / speed /
        self-collision path in powered stages; non-finite or wrongly shaped policy output; a policy exception
        ("policy_exception:<Type>"); a malformed state or an unusable IMU quaternion in the policy tick (after
        WAIT_STATE; in WAIT_STATE it is only reported); operator request.
        A stale or invalid REFERENCE is not a fault: it goes through the loss fallback (hold, then back to the stance)
        while the policy keeps balancing. The policy target is slew-rate limited and clipped to the joint limits.
Units   rad, rad/s, N m, s, m. Time base: host monotonic seconds (contracts.conventions.host_now_s) for every t_s and
        age; capture time is never used for control timing.
SMPL references (NEW 2026-11-20): with a policy whose encoder_mode is "smpl" (SONIC Mode 2) the bus reference is a
        contracts.smpl.SmplReference instead of a RobotReference (reference_kind "smpl"). The same state machine,
        watchdogs, conditioning, loss fallback, blends and engage alignment run on its controller vector
        (contracts.smpl.smpl_reference_to_vector: root xyz, root quaternion, 23 root-local joint positions, 6 wrist
        angles; reference velocities are zero: SONIC Mode 2 reads none); the stance is the neutral SMPL standing pose
        (smpl_reference.load_smpl_stance, or smpl_stance), the policy receives a conditioned SmplReference, and the
        pose-alignment gate compares SMPL bone directions with the stance (smpl_reference.SmplAlignment,
        cfg["pose_alignment_smpl"]). A reference of the other type is invalid ("wrong_reference_type"). control
        "pd_reference" needs joint angles and is refused with an SMPL policy (ValueError). Everything on the motor side
        (RAMP, gains, slew limit, tracking-error and state monitors, DAMPING) is unchanged. Simulation only so far.
Verification: g1_teleop/tests/test_wbc_core_controller.py and test_wbc_core_review_fixes.py (fake policy, ideal
        synthetic plant, synthetic RobotState / RobotReference sequences including malformed, non-finite and wrongly
        stamped ones). The OLD controller was validated in MuJoCo and partially exercised on the real G1 on
        2026-11-11 (dry_run, zero_gain, hang pd_reference; hang SONIC engage = negative result); this port has not
        run on hardware or on a physics bench yet.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import threading

import numpy as np
from scipy.spatial.transform import Rotation

from ..config import load_config
from ..contracts.messages import (N_JOINTS, REFERENCE_SOURCE_CODES, VALID_TRACKING_STATUS, MotorCommand,
                                  RobotReference)
from ..contracts.robot_spec import RobotSpec, load_robot_spec
from ..contracts.smpl import SmplReference, smpl_reference_from_vector, smpl_reference_to_vector
from .alignment import AlignmentConfig, AlignmentStatus, PoseAlignmentGate
from .policy_binding import bind_policy_controller_config
from .ramp import RampPlan
from .reference_guard import PolicyReferencePath, TargetSlewLimiter, blend_q36, cosine_smooth
from .safety import (POWERED_STAGES, SafetyLimits, as_integer, as_real, check_stage_control,
                     diagnose_startup_readiness, heading_yaw, policy_engage_allowed, quat_usable, state_fault,
                     state_fault_detail, state_shape_ok)

CONFIG_NAME = "wbc_controller"
PHASES = ("WAIT_STATE", "RAMP", "STANCE", "CLUTCH", "TRACK", "UNCLUTCH", "SOFT_STOP", "DAMPING")
POLICY_PHASES = ("STANCE", "CLUTCH", "TRACK", "UNCLUTCH")
_F32_MAX = float(np.finfo(np.float32).max)      # LowCmd_ packs q as float32


def load_controller_config(name: str = CONFIG_NAME) -> dict:
    return load_config(name)


def _wxyz(r: Rotation) -> np.ndarray:
    x, y, z, w = r.as_quat()
    return np.array([w, x, y, z], dtype=np.float64)


def _rot(q_wxyz: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.asarray(q_wxyz, np.float64)[[1, 2, 3, 0]])


@dataclass
class _Shared:
    phase: str = "WAIT_STATE"
    damping_reason: str | None = None
    t_phase_s: float = 0.0
    events: list = field(default_factory=list)


class G1Controller:
    def __init__(self, policy, *, stage: str, control: str = "policy", cfg: dict | None = None,
                 spec: RobotSpec | None = None, stance_q: np.ndarray | None = None,
                 stance_height_m: float | None = None, t_start_s: float = 0.0,
                 mode_machine_expected: int | None = None, collision_checker=None,
                 bind_policy_adaptation: bool = True, smpl_stance: SmplReference | None = None) -> None:
        cfg = load_controller_config() if cfg is None else cfg
        self.spec = load_robot_spec(cfg.get("robot_spec", "robot_g1_29dof")) if spec is None else spec
        self.n_joints = int(self.spec.n)
        if self.n_joints < 1:
            raise ValueError(f"robot spec must define at least one joint, got {self.n_joints}")
        if bind_policy_adaptation:
            cfg = bind_policy_controller_config(cfg, policy, spec=self.spec)
        safety = cfg["safety"]
        check_stage_control(stage, control, safety)
        self.cfg, self.policy, self.stage, self.control = cfg, policy, stage, control
        self.joint_names = tuple(self.spec.joint_names)
        self.kp = np.asarray(policy.kp, np.float64).copy()
        self.kd = np.asarray(policy.kd, np.float64).copy()
        self.stance_q = np.asarray(self.spec.default_stance if stance_q is None else stance_q, np.float64).copy()
        if self.kp.shape != (self.n_joints,) or self.kd.shape != (self.n_joints,) or self.stance_q.shape != (self.n_joints,):
            raise ValueError(f"policy gains and stance must have {self.n_joints} entries")
        if not (np.all(np.isfinite(self.kp)) and np.all(np.isfinite(self.kd))) or np.any(self.kp < 0) or np.any(
                self.kd < 0):
            raise ValueError("policy gains must be finite and non-negative")
        self.stance_height_m = float(cfg["stance"]["height_m"] if stance_height_m is None else stance_height_m)
        if not (math.isfinite(self.stance_height_m) and self.stance_height_m > 0.0):
            raise ValueError(f"stance_height_m must be finite and positive, got {self.stance_height_m}")
        self.lower = np.asarray(self.spec.lower, np.float64).copy()
        self.upper = np.asarray(self.spec.upper, np.float64).copy()
        if not np.all(np.isfinite(self.stance_q)):                 # NaN would pass the limit comparisons below
            raise ValueError("stance must be finite")
        if np.any(self.stance_q < self.lower) or np.any(self.stance_q > self.upper):
            raise ValueError("stance outside the joint limits")
        self.limits = SafetyLimits.from_config(cfg, self.spec, stage)
        self.max_tilt_deg = self.limits.max_tilt_deg
        self.max_err = self.limits.max_tracking_error_rad
        dt_lo, dt_hi = safety.get("target_rate_dt_clip_s", [0.005, 0.10])
        self.slew = TargetSlewLimiter(
            float(safety.get("max_target_rate_rad_s", 12.0)),
            dt_min_s=float(dt_lo),
            dt_max_s=float(dt_hi),
            per_joint_max_rate_rad_s=safety.get("per_joint_max_target_rate_rad_s"),
        )
        self.policy_engage_allowed = policy_engage_allowed(stage, control, safety)
        wd = cfg["watchdog"]
        self.state_stale_s = 1e-3 * float(wd["lowstate_stale_ms"])
        self.state_future_s = 1e-3 * float(wd["lowstate_max_future_ms"])
        self.ref_stale_s = 1e-3 * float(wd["reference_stale_ms"])
        self.ref_future_s = 1e-3 * float(wd["reference_max_future_ms"])
        self.target_stale_s = 1e-3 * float(wd["policy_target_stale_ms"])
        for key in ("lowstate_stale_ms", "lowstate_max_future_ms", "reference_stale_ms", "reference_max_future_ms",
                    "policy_target_stale_ms"):
            if not (math.isfinite(float(wd[key])) and float(wd[key]) > 0.0):
                raise ValueError(f"watchdog.{key} must be finite and positive")
        self.stall_hold_s = 1e-3 * float(wd.get("stall_hold_ms", 0.0))
        if not (math.isfinite(self.stall_hold_s) and self.stall_hold_s >= 0.0):
            raise ValueError("watchdog.stall_hold_ms must be finite and >= 0")
        self._stall: dict | None = None             # an ongoing stall (stale LowState / policy target), see _stall_hold
        st = cfg["startup"]
        self.startup_cfg = dict(st)
        self.gain_ramp_s = float(st.get("gain_ramp_s", 0.0))
        self.ramp_gain = float(st["ramp_gain_scale"])
        self.stance_arm_handoff_s = float(st.get("stance_arm_handoff_s", 0.0))
        if not (math.isfinite(self.stance_arm_handoff_s) and self.stance_arm_handoff_s >= 0.0):
            raise ValueError(f"startup.stance_arm_handoff_s must be finite >= 0, got {self.stance_arm_handoff_s}")
        arm_groups = [self.spec.group_indices(g) for g in ("left_arm", "left_wrist", "right_arm", "right_wrist")
                      if g in self.spec.groups]
        self._arm_wrist_idx = np.concatenate(arm_groups) if arm_groups else np.empty(0, dtype=np.int64)
        waist = self.spec.group_indices("waist") if "waist" in self.spec.groups else np.empty(0, dtype=np.int64)
        self.open_loop_kp_min = np.zeros(self.n_joints)
        self.open_loop_kd_min = np.zeros(self.n_joints)
        self.open_loop_kp_min[waist] = float(st.get("open_loop_waist_kp_min", 0.0))
        self.open_loop_kd_min[waist] = float(st.get("open_loop_waist_kd_min", 0.0))
        en = cfg["engage"]
        self.clutch_s = float(en["clutch_s"])
        self.engage_status = tuple(en["require_reference_status"])
        max_yaw_jump = en.get("max_reengage_yaw_jump_rad")
        if max_yaw_jump is None:
            self.max_reengage_yaw_jump_rad: float | None = None
        else:
            yj = float(max_yaw_jump)
            if not (math.isfinite(yj) and yj > 0.0):
                raise ValueError(f"engage.max_reengage_yaw_jump_rad must be finite > 0 or None, got {max_yaw_jump!r}")
            self.max_reengage_yaw_jump_rad = yj
        sh = cfg.get("shutdown", {})
        self.stop_stance_hold_s = float(sh.get("stance_hold_s", 0.5))
        self.stop_gain_decay_s = float(sh.get("gain_decay_s", 1.5))
        self.stop_final_damping_s = float(sh.get("final_damping_s", 0.5))
        self.damping_kd = np.full(self.n_joints, float(cfg["damping_kd"]))
        rem = cfg["remote"]
        self.combo_engage = frozenset(rem["engage_combo"])
        self.combo_disengage = frozenset(rem["disengage_combo"])
        self.mode_machine_expected = None if mode_machine_expected is None else int(mode_machine_expected)
        self.reference_kind = "smpl" if str(getattr(policy, "encoder_mode", "g1")) == "smpl" else "robot"
        self.smpl_alignment = None
        if self.reference_kind == "smpl":
            if control != "policy":
                raise ValueError("an SMPL reference (policy encoder_mode 'smpl') has no joint angles: control must be "
                                 f"'policy', got {control!r}")
            from .smpl_reference import SmplAlignment, load_smpl_stance
            st_ref = load_smpl_stance() if smpl_stance is None else smpl_stance
            st_ref.validate()
            st_vec = smpl_reference_to_vector(st_ref)
            self.ref_stance_body = st_vec[7:].copy()                # stance body of the reference vector
            self.ref_stance_height_m = float(st_ref.root_pos_m[2])
            if not (math.isfinite(self.ref_stance_height_m) and self.ref_stance_height_m > 0.0):
                raise ValueError("SMPL stance pelvis height must be finite and positive")
            self.smpl_alignment = SmplAlignment(cfg["pose_alignment_smpl"], st_ref)
            self.alignment = PoseAlignmentGate(self.smpl_alignment.config)
        else:
            self.ref_stance_body = self.stance_q.copy()
            self.ref_stance_height_m = self.stance_height_m
            self.alignment = PoseAlignmentGate(AlignmentConfig.from_dict(cfg["pose_alignment"], self.spec))
        self.n_ref = int(self.ref_stance_body.shape[0])            # 29 joints, or 75 SMPL body values
        self.ref_path = PolicyReferencePath(cfg, control, self.ref_stance_body, self.ref_stance_height_m)
        self.fallback = self.ref_path.fallback                      # aliases (diagnostics, tests)
        self.conditioner = self.ref_path.conditioner
        self.ref_velocity = self.ref_path.ref_velocity
        self.velocity_source = self.ref_path.velocity_source
        self.ref_mode = self.conditioner.mode
        if collision_checker is None and stage in POWERED_STAGES and bool(st.get("check_ramp_self_collision", True)):
            from .self_collision import G1SelfCollisionChecker
            collision_checker = G1SelfCollisionChecker.shared(
                st.get("self_collision_mjcf_asset", "g1_mjcf_sonic_scene43"),
                joint_names=self.joint_names,
                removed_subtree_roots=st.get("self_collision_removed_subtree_roots"),
            )
            collision_checker.contacts(self.stance_q)               # warm up before the 500 Hz loop starts
        self._collision_checker = collision_checker

        self._lock = threading.Lock()
        self._s = _Shared(t_phase_s=float(t_start_s))
        self._ramp_plan: RampPlan | None = None
        self._startup_detail: dict | None = None
        self._target: tuple[np.ndarray, float] | None = None      # (q target 29, time s)
        self._engage_req = False
        self._disengage_req = False
        self._prev_buttons: frozenset = frozenset()
        self._yaw_offset = 0.0
        self._prev_engage_yaw_offset: float | None = None
        self._anchor_xy = np.zeros(2)                              # reference-world XY at engage
        self._engage_xy0 = np.zeros(2)                             # stance XY at engage
        self._stance_xy = np.zeros(2)                              # XY of the last reference given in a policy phase
        self._clutch_from: np.ndarray | None = None
        self._last_ref: np.ndarray | None = None
        self._last_valid_meta: tuple[int, float, str] | None = None   # (seq, t_capture_s, source)
        self._last_policy_t: float | None = None
        self._policy_reset_pending = False
        self._ramp_done_t_s: float | None = None
        self._unclutched_to_stance = False
        self._safe_stop_req_t: float | None = None
        self._soft_stop_q: np.ndarray | None = None
        self._soft_stop_kp0: np.ndarray | None = None
        self._soft_stop_kd0: np.ndarray | None = None
        self._last_cmd_q: np.ndarray | None = None
        self._last_cmd_gains: tuple[np.ndarray, np.ndarray] | None = None
        self._alignment_passed = False
        self._heard = False                                        # command_tick has seen a fresh RobotState
        self._clock_warned = False                                 # WAIT_STATE future-stamped LowState logged once
        self.slew_clipped_steps = 0
        self.mode_machine: int | None = None
        self._n = Counter()                                        # tick counters (stats)
        self._ref_invalid = Counter()
        self._fallback_status = Counter()
        self._engage_rejected = Counter()

    # ---- operator interface ----
    @property
    def phase(self) -> str:
        return self._s.phase

    @property
    def damping_reason(self) -> str | None:
        return self._s.damping_reason

    @property
    def events(self) -> list:
        with self._lock:
            return list(self._s.events)

    @property
    def startup_detail(self) -> dict | None:
        with self._lock:
            return None if self._startup_detail is None else dict(self._startup_detail)

    @property
    def alignment_status(self) -> AlignmentStatus:
        with self._lock:
            return self.alignment.status

    def request_engage(self) -> None:
        with self._lock:
            self._engage_req = True

    def request_disengage(self) -> None:
        with self._lock:
            self._disengage_req = True

    def request_damping(self, reason: str, t_s: float) -> None:
        with self._lock:
            self._damp(reason, t_s)

    def request_safe_stop(self, t_s: float) -> None:
        """Graceful stop: return to STANCE if tracking / clutching, softly decay gains to 0, then hold damping."""
        with self._lock:
            if self._s.phase in ("DAMPING", "SOFT_STOP") or self._safe_stop_req_t is not None:
                return
            self._safe_stop_req_t = float(t_s)
            self._s.events.append({"t_s": round(float(t_s), 4), "safe_stop_requested": self._s.phase})
            if self._s.phase == "WAIT_STATE":
                return
            if self.stage in ("dry_run", "zero_gain"):
                self._damp("safe_stop", t_s)
                return
            if self._s.phase in ("CLUTCH", "TRACK"):
                self._disengage_req = True
            elif self._s.phase == "RAMP":
                self._enter_soft_stop(t_s, reason="safe_stop_from_ramp")

    def is_safe_stop_done(self, t_s: float) -> bool:
        with self._lock:
            if self._safe_stop_req_t is None and self._s.phase != "DAMPING":
                return False
            if self._s.phase == "WAIT_STATE":
                return True
            if self._s.phase != "DAMPING":
                return False
            if self.stage == "dry_run" or not self._heard:           # never heard: nothing was ever sent
                return True
            return (float(t_s) - self._s.t_phase_s) >= self.stop_final_damping_s

    def stats(self) -> dict:
        """Counters and configuration digest for run reports (JSON-friendly)."""
        with self._lock:
            al = self.alignment.status
            return {
                "phase": self._s.phase, "damping_reason": self._s.damping_reason, "stage": self.stage,
                "control": self.control, "policy": str(getattr(self.policy, "name", type(self.policy).__name__)),
                "reference_kind": self.reference_kind,
                "n_command_ticks": int(self._n["command"]), "n_policy_ticks": int(self._n["policy"]),
                "n_policy_steps": int(self._n["policy_step"]), "slew_clipped_steps": int(self.slew_clipped_steps),
                "ref_valid_ticks": int(self._n["ref_valid"]), "ref_invalid_ticks": dict(self._ref_invalid),
                "fallback_status_ticks": dict(self._fallback_status), "engage_rejected": dict(self._engage_rejected),
                "alignment": {**self.alignment.cfg.describe(), "last": al.summary(),
                              "gap_resets": int(self.alignment.n_gap_resets)},
                "reference_conditioning": self.ref_path.describe(),
                "policy_binding": self.cfg.get("policy_binding"),
                "mode_machine": self.mode_machine,
                "policy_engage_allowed": bool(self.policy_engage_allowed), "n_events": len(self._s.events),
                "lowstate_heard": bool(self._heard),
                "lowstate_clock_invalid_ticks": int(self._n["lowstate_clock_invalid"]),
                "stall_hold_ticks": int(self._n["stall_hold"]),
            }

    # ---- internals (caller holds the lock) ----
    def _set_phase(self, phase: str, t_s: float, reason: str | None = None, extra: dict | None = None) -> None:
        if phase != self._s.phase:
            ev = {"t_s": round(float(t_s), 4), "from": self._s.phase, "to": phase, "reason": reason}
            if extra:
                ev.update(extra)
            self._s.events.append(ev)
            self._s.phase = phase
            self._s.t_phase_s = float(t_s)

    def _damp(self, reason: str, t_s: float, extra: dict | None = None) -> None:
        if self._s.phase != "DAMPING":
            self._s.damping_reason = reason
            self._set_phase("DAMPING", t_s, reason, extra=extra)

    def _stall_hold(self, reason: str, t_s: float, age_ms: float | None) -> MotorCommand | None:
        """A stall = stale LowState or stale policy target in RAMP / STANCE / CLUTCH / TRACK / UNCLUTCH (2026-11-17,
        real robot: one 20.8 ms Python garbage collection froze every thread, the LowState was 23.4 ms old, the old
        rule latched DAMPING and the standing robot collapsed). For at most stall_hold_s after the stall is detected
        the last command is repeated unchanged (same q target and gains: what the motor drivers do anyway when no new
        LowCmd arrives; nothing new is generated from stale data). Returns that command, or None when it cannot be
        held (no previous command, hold disabled, or the stall lasted too long): the caller then damps."""
        if self.stall_hold_s <= 0.0 or self._last_cmd_q is None or self._last_cmd_gains is None:
            return None
        if self._stall is None:
            self._stall = {"reason": reason, "t0": float(t_s), "phase": self._s.phase, "max_age_ms": age_ms}
            self._s.events.append({"t_s": round(float(t_s), 4), "stall": reason, "phase": self._s.phase,
                                   "age_ms": age_ms})
        elif t_s - self._stall["t0"] > self.stall_hold_s:
            return None
        if age_ms is not None and (self._stall["max_age_ms"] is None or age_ms > self._stall["max_age_ms"]):
            self._stall["max_age_ms"] = age_ms
        self._n["stall_hold"] += 1
        kp, kd = self._last_cmd_gains
        zeros = np.zeros(self.n_joints)
        return MotorCommand(self._last_cmd_q.copy(), zeros, kp.copy(), kd.copy(), zeros.copy(), self._s.phase)

    def _end_stall(self, t_s: float) -> None:
        """First healthy tick after a stall: log it; if the robot was following (CLUTCH / TRACK) it stops following
        and blends back to the stance (UNCLUTCH) while the policy keeps balancing; the operator re-engages with 'e'."""
        st, self._stall = self._stall, None
        dur_ms = round(1e3 * (float(t_s) - st["t0"]), 3)
        self._s.events.append({"t_s": round(float(t_s), 4), "stall_end": st["reason"], "held_ms": dur_ms,
                               "max_age_ms": st["max_age_ms"], "phase": self._s.phase})
        if self._s.phase in ("CLUTCH", "TRACK") and self._last_ref is not None:
            self._clutch_from = self._last_ref.copy()
            self._set_phase("UNCLUTCH", t_s, "stall_recovered")

    def _enter_soft_stop(self, t_s: float, *, reason: str, fallback_q: np.ndarray | None = None) -> None:
        q_hold = self._last_cmd_q if self._last_cmd_q is not None else (
            fallback_q if fallback_q is not None else self.stance_q)
        kp0, kd0 = self._last_cmd_gains if self._last_cmd_gains is not None else self._gains()
        self._soft_stop_q = np.clip(q_hold.copy(), self.lower, self.upper)
        self._soft_stop_kp0 = kp0.copy()
        self._soft_stop_kd0 = kd0.copy()
        self._set_phase("SOFT_STOP", t_s, reason)

    def _stance_ref(self, quat_wxyz: np.ndarray) -> np.ndarray:
        q = np.zeros(7 + self.n_ref)
        q[:2] = self._stance_xy
        q[2] = self.ref_stance_height_m
        q[3:7] = _wxyz(Rotation.from_euler("z", heading_yaw(quat_wxyz)))
        q[7:] = self.ref_stance_body
        return q

    def _reference_vectors(self, ref) -> tuple[np.ndarray, np.ndarray]:
        """(q (7 + n_ref,), dq (6 + n_ref,)) of a bus reference of this controller's reference kind. TypeError for a
        reference of the other kind, ValueError / AttributeError for a malformed one."""
        if self.reference_kind == "smpl":
            if not isinstance(ref, SmplReference):
                raise TypeError("wrong_reference_type")
            if float(np.linalg.norm(np.asarray(ref.joints_local_m, dtype=np.float64)[0])) > 1e-4:
                raise ValueError("SMPL pelvis joint not at the root-local origin")
            return smpl_reference_to_vector(ref), np.zeros(6 + self.n_ref)
        if isinstance(ref, SmplReference):
            raise TypeError("wrong_reference_type")
        return ref.to_q(), ref.to_dq()

    def _align(self, q_live: np.ndarray, dq_live: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rz = Rotation.from_euler("z", self._yaw_offset)
        q = q_live.copy()
        q[3:7] = _wxyz(rz * _rot(q_live[3:7]))
        c, s = math.cos(self._yaw_offset), math.sin(self._yaw_offset)
        d = q_live[:2] - self._anchor_xy
        q[:2] = self._engage_xy0 + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
        dq = dq_live.copy()
        dq[:3] = rz.apply(dq_live[:3])
        return q, dq

    def _gains(self) -> tuple[np.ndarray, np.ndarray]:
        if self.stage == "zero_gain":
            return np.zeros(self.n_joints), np.zeros(self.n_joints)
        return self.kp.copy(), self.kd.copy()

    def _open_loop_gains(self, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        if self.stage == "zero_gain":
            return np.zeros(self.n_joints), np.zeros(self.n_joints)
        return np.maximum(self.kp * scale, self.open_loop_kp_min), np.maximum(self.kd * scale, self.open_loop_kd_min)

    def _reference_validity(self, ref, t_s: float) -> tuple[bool, str, str | None, float, tuple | None]:
        """(valid, status, invalid_reason, age_s, meta) of a bus reference at host time t_s; meta = (seq, t_capture_s,
        source) of a valid reference (contract-checked, so the conditioned reference built from it validates), else
        None. Never raises: anything that breaks the RobotReference contract is invalid, i.e. it goes through the
        loss fallback instead of reaching the policy."""
        if ref is None:
            return False, "none", "no_reference", math.nan, None
        status = getattr(ref, "status", None)
        if not isinstance(status, str):
            return False, "malformed", "malformed", math.nan, None
        t_pub = as_real(getattr(ref, "t_host_publish_s", None))
        if t_pub is None:
            return False, status, "malformed", math.nan, None
        age_s = t_s - t_pub
        if not math.isfinite(age_s):
            return False, status, "not_published", math.nan, None
        if age_s > self.ref_stale_s:
            return False, status, "stale", age_s, None
        if age_s < -self.ref_future_s:
            return False, status, "published_in_future", age_s, None
        if status not in VALID_TRACKING_STATUS:
            return False, status, f"status_{status}", age_s, None
        try:
            q36, dq35 = self._reference_vectors(ref)
        except TypeError as e:
            return False, status, "wrong_reference_type" if str(e) == "wrong_reference_type" else "malformed", age_s, None
        except (ValueError, AttributeError):
            return False, status, "malformed", age_s, None
        if q36.shape != (7 + self.n_ref,) or dq35.shape != (6 + self.n_ref,):
            return False, status, "malformed", age_s, None
        seq = as_integer(getattr(ref, "seq", None))
        t_cap = as_real(getattr(ref, "t_capture_s", None))
        source = getattr(ref, "source", None)
        if seq is None or t_cap is None or not math.isfinite(t_cap) or not isinstance(source, str):
            return False, status, "malformed", age_s, None
        if source not in REFERENCE_SOURCE_CODES:
            return False, status, "source_unknown", age_s, None
        if not (np.isfinite(q36).all() and np.isfinite(dq35).all()):
            return False, status, "nonfinite", age_s, None
        if abs(float(np.linalg.norm(q36[3:7])) - 1.0) > 1e-3:
            return False, status, "root_quaternion_not_unit", age_s, None
        return True, status, None, age_s, (seq, t_cap, source)

    def _make_reference(self, q36: np.ndarray, dq35: np.ndarray, phase: str, fb_status: str,
                        t_s: float) -> RobotReference | SmplReference:
        if phase == "STANCE" or self._last_valid_meta is None:
            seq, t_cap, source = -1, 0.0, "stance"
        else:
            seq, t_cap, source = self._last_valid_meta
        status = {"STANCE": "stance", "UNCLUTCH": "returning_to_stance"}.get(phase, fb_status)
        if self.reference_kind == "smpl":
            return smpl_reference_from_vector(q36, seq=seq, t_capture_s=t_cap, t_host_publish_s=float(t_s),
                                              status=status, source=source)
        return RobotReference.from_q_dq(q36.copy(), dq35.copy(), seq=seq, t_capture_s=t_cap, status=status,
                                        source=source, t_host_publish_s=float(t_s), n_joints=self.n_joints)

    def _log_alignment_transition(self, al: AlignmentStatus, t_s: float) -> None:
        if al.passed != self._alignment_passed:
            self._alignment_passed = al.passed
            self._s.events.append({"t_s": round(float(t_s), 4),
                                   "alignment": "passed" if al.passed else "lost", **al.summary()})

    def _lowstate_age(self, state, t_s: float) -> tuple[str, float]:
        """("none" | "fresh" | "stale" | "future" | "bad_time", age_s) of a LowState at host time t_s. Fresh iff
        -lowstate_max_future_ms <= t_s - t_rx_s <= lowstate_stale_ms; a missing / non-finite stamp is "bad_time"."""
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

    # ---- 500 Hz ----
    def command_tick(self, state, t_s: float) -> MotorCommand | None:
        t_s = float(t_s)
        if not math.isfinite(t_s):
            raise ValueError("command_tick time must be finite (host monotonic s)")
        with self._lock:
            self._n["command"] += 1
            ph = self._s.phase
            age_status, age_s = self._lowstate_age(state, t_s)
            fresh = age_status == "fresh"
            clock_bad = age_status in ("future", "bad_time")
            if fresh:
                self._heard = True
            elif clock_bad:
                self._n["lowstate_clock_invalid"] += 1
            age_ms = round(1e3 * age_s, 3) if math.isfinite(age_s) else None
            if ph == "WAIT_STATE":
                if not fresh:                                # not heard: send nothing, keep waiting
                    if clock_bad and not self._clock_warned:
                        self._clock_warned = True
                        self._s.events.append({"t_s": round(t_s, 4), "lowstate_clock_invalid": age_status,
                                               "age_ms": age_ms})
                    return None
                # first failing check wins: state monitors (STATE_FAULTS order), mode_machine, startup gate
                fault = state_fault(state, self.limits)      # never raises
                usable = fault not in ("state_malformed", "state_nonfinite")
                reported = as_integer(getattr(state, "mode_machine", None))
                mm_bad = self.mode_machine_expected is not None and reported != self.mode_machine_expected
                if fault is None and mm_bad:
                    fault = "mode_machine_mismatch"
                powered = self.stage in POWERED_STAGES
                if usable:
                    st_fault, plan, detail = diagnose_startup_readiness(
                        state.q, state.dq, self.stance_q, self.lower, self.upper, self.startup_cfg,
                        joint_names=self.joint_names, check_collision=powered,
                        collision_checker=self._collision_checker)
                else:                                        # wrongly shaped / non-finite pose: nothing to diagnose
                    st_fault, plan, detail = None, None, None
                self._startup_detail = detail
                if fault is None and powered and st_fault is not None:
                    fault = st_fault
                if fault is not None:
                    extra = {"startup": detail} if fault == st_fault else {}
                    fdetail = state_fault_detail(state, self.limits, self.joint_names)
                    if fdetail:
                        extra["fault_detail"] = fdetail
                    if mm_bad:                               # logged even when another fault won
                        extra.update(mode_machine_expected=self.mode_machine_expected,
                                     mode_machine_reported=reported)
                    self._damp(fault, t_s, extra=extra or None)
                else:
                    self.mode_machine = as_integer(state.mode_machine)
                    self._ramp_plan = plan
                    extra = {"startup_advisory": st_fault, **detail} if st_fault is not None else {
                        "ramp_two_stage": plan.two_stage, "ramp_total_s": round(plan.total_s, 3)}
                    self._set_phase("RAMP", t_s, extra=extra)
                    if self._safe_stop_req_t is not None:
                        self._damp("safe_stop", t_s)
                ph = self._s.phase
            elif ph != "DAMPING":
                if clock_bad:
                    self._damp("lowstate_clock_invalid", t_s, extra={"age_ms": age_ms})
                elif not fresh:
                    held = None if ph == "SOFT_STOP" else self._stall_hold("lowstate_stale", t_s, age_ms)
                    if held is not None:
                        return held
                    stall = self._stall
                    self._damp("lowstate_stale", t_s, extra=None if stall is None else {
                        "stall_held_ms": round(1e3 * (t_s - stall["t0"]), 3), "max_age_ms": stall["max_age_ms"]})
                else:
                    fault = state_fault(state, self.limits)
                    if fault is not None:
                        fdetail = state_fault_detail(state, self.limits, self.joint_names)
                        self._damp(fault, t_s, extra={"fault_detail": fdetail} if fdetail else None)
                ph = self._s.phase

            if fresh and ph != "DAMPING":            # remote combos (rising edge); this state passed the monitors
                buttons = frozenset(state.buttons)
                new = buttons - self._prev_buttons
                if self.combo_engage and self.combo_engage <= buttons and new & self.combo_engage:
                    self._engage_req = True
                if self.combo_disengage and self.combo_disengage <= buttons and new & self.combo_disengage:
                    self._disengage_req = True
                self._prev_buttons = buttons

            zeros = np.zeros(self.n_joints)
            if ph == "DAMPING":                              # nothing is sent before the robot was heard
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
            kp, kd = self._gains()
            if ph == "RAMP":
                elapsed = t_s - self._s.t_phase_s
                q_cmd, done = self._ramp_plan.evaluate(elapsed)
                if done:
                    self._target = (self.stance_q.copy(), float(t_s))
                    self._policy_reset_pending = True
                    self._ramp_done_t_s = float(t_s)
                    self._unclutched_to_stance = False
                    self._set_phase("STANCE", t_s)
                r_kp, r_kd = self._open_loop_gains(self.ramp_gain)
                if self.gain_ramp_s > 0.0 and self.stage != "zero_gain":
                    g = cosine_smooth(elapsed / self.gain_ramp_s)
                    r_kp, r_kd = g * r_kp, g * r_kd
                self._last_cmd_q = q_cmd.copy()
                self._last_cmd_gains = (r_kp.copy(), r_kd.copy())
                if self._stall is not None:
                    self._end_stall(t_s)
                return MotorCommand(q_cmd, zeros, r_kp, r_kd, zeros.copy(), ph)

            # graceful stop progression once safely in STANCE
            if self._safe_stop_req_t is not None and ph == "STANCE":
                stance_hold = self.stop_stance_hold_s
                if self._unclutched_to_stance:
                    # Wait for any causal policy preview buffer (e.g. SONIC 1.0 s) to flush to stance before SOFT_STOP.
                    eff_prev = float(getattr(self.policy, "effective_preview_s", 0.0) or 0.0)
                    if math.isfinite(eff_prev) and eff_prev > 0.0:
                        stance_hold = max(stance_hold, eff_prev)
                ready_t = max(self._s.t_phase_s + stance_hold, self._safe_stop_req_t)
                if t_s >= ready_t:
                    self._enter_soft_stop(t_s, reason="safe_stop_stance", fallback_q=self.stance_q)
                    return MotorCommand(self._soft_stop_q.copy(), zeros, self._soft_stop_kp0.copy(),
                                        self._soft_stop_kd0.copy(), zeros.copy(), "SOFT_STOP")

            # policy phases: zero-order hold of the newest policy target
            if self._target is None or t_s - self._target[1] > self.target_stale_s:
                if self._target is not None:
                    held = self._stall_hold("policy_target_stale", t_s, round(1e3 * (t_s - self._target[1]), 3))
                    if held is not None:
                        return held
                stall = self._stall
                self._damp("policy_target_stale", t_s, extra=None if stall is None else {
                    "stall_held_ms": round(1e3 * (t_s - stall["t0"]), 3), "max_age_ms": stall["max_age_ms"]})
                return self._damping_command(state)
            if self._stall is not None:
                self._end_stall(t_s)
                ph = self._s.phase
            q_cmd = self._target[0].copy()
            if self.stage not in ("dry_run", "zero_gain"):
                abs_err = np.abs(q_cmd - state.q)
                w_idx = int(np.argmax(abs_err))
                if float(abs_err[w_idx]) > self.max_err:
                    self._damp(
                        "tracking_error_exceeded",
                        t_s,
                        extra={
                            "worst_joint": self.joint_names[w_idx],
                            "worst_err_rad": round(float(abs_err[w_idx]), 4),
                            "max_tracking_error_rad": round(float(self.max_err), 4),
                        },
                    )
                    return self._damping_command(state)
            if self.control == "pd_reference":
                kp, kd = self._open_loop_gains(1.0)
            self._last_cmd_q = q_cmd.copy()
            self._last_cmd_gains = (kp.copy(), kd.copy())
            return MotorCommand(q_cmd, zeros, kp, kd, zeros.copy(), ph)

    def _damping_command(self, state) -> MotorCommand:
        """kp = 0, kd = damping_kd, q = measured q where it is finite and float32-representable, else 0 (kp = 0: q
        has no effect, but the LowCmd packs it as float32 and runners log it; np.nan_to_num(inf) = 1.8e308 did not
        pack). Never raises, whatever the state holds."""
        zeros = np.zeros(self.n_joints)
        q_meas = zeros
        if state is not None:
            try:
                q = np.asarray(getattr(state, "q", None), dtype=np.float64)
            except (TypeError, ValueError):
                q = None
            if q is not None and q.shape == (self.n_joints,):
                q_meas = np.where(np.isfinite(q) & (np.abs(q) <= _F32_MAX), q, 0.0)
        return MotorCommand(q_meas.copy(), zeros, zeros.copy(), self.damping_kd.copy(), zeros.copy(), "DAMPING")

    def command_tick_damping(self, state) -> MotorCommand:
        """Pure damping command (kp = 0, kd = damping_kd) for runners that must stop without a tick (exit paths)."""
        return self._damping_command(state)

    # ---- 50 Hz ----
    def policy_tick(self, state, reference: RobotReference | SmplReference | None, t_s: float) -> dict:
        """Run one policy step (see the module docstring). `reference` = newest bus reference (RobotReference, or
        SmplReference when reference_kind is "smpl") or None.
        A malformed state or an unusable IMU quaternion latches DAMPING, except in WAIT_STATE: before the 500 Hz tick
        has heard the robot this only returns the diagnosis (the command tick checks the same state once it is
        fresh). Raises ValueError for a non-finite or non-increasing t_s (caller bug), before changing any state."""
        t_s = float(t_s)
        if not math.isfinite(t_s):
            raise ValueError("policy_tick time must be finite (host monotonic s)")
        diag: dict = {}
        with self._lock:
            ph = self._s.phase
            if self._last_policy_t is not None and not t_s > self._last_policy_t:
                raise ValueError("policy_tick time must be strictly increasing")
            self._last_policy_t = t_s
            self._n["policy"] += 1
            if state is None:
                return {"phase": ph}
            error = None
            if not state_shape_ok(state, self.n_joints):                  # never raises
                error = "state_malformed"
            elif not quat_usable(state.quat_wxyz):
                error = "state_quaternion_invalid"
            if error is not None:
                if ph != "WAIT_STATE":       # before the robot is heard the 500 Hz check decides (nothing sent yet)
                    self._damp(error, t_s)
                return {"phase": self._s.phase, "error": error}
            # reference side (always advanced so the filter / fallback clocks stay monotonic)
            stance = self._stance_ref(state.quat_wxyz)
            valid, status, why, age_s, meta = self._reference_validity(reference, t_s)
            diag["ref_status"] = status
            if math.isfinite(age_s):
                diag["ref_age_ms"] = 1e3 * age_s
            if valid:
                q_in, dq_in = self._reference_vectors(reference)
                q_in[3:7] /= np.linalg.norm(q_in[3:7])
                self._last_valid_meta = meta
                self._n["ref_valid"] += 1
            else:
                q_in, dq_in = stance, np.zeros(6 + self.n_ref)
                diag["ref_invalid"] = why
                self._ref_invalid[why] += 1
            frame_t = float(reference.t_host_publish_s) if valid else t_s
            q_live, dq_live, fb_status = self.ref_path.step(q_in, dq_in, frame_t, t_s, valid)
            self._fallback_status[fb_status] += 1
            diag.update(ref_valid=bool(valid), fallback=fb_status)
            trackable = bool(valid and status in self.engage_status and fb_status == "tracking")

            if ph not in POLICY_PHASES:                       # requests made before STANCE are dropped
                self._engage_req = self._disengage_req = False
                self.alignment.reset()
                self._alignment_passed = False
                diag["phase"] = ph
                return diag
            al = None
            if ph == "STANCE":                                # pose alignment gate (重构方案 §5.3)
                if self.smpl_alignment is not None:          # SMPL: bone angles to the stance vs zero
                    al = self.alignment.update(t_s, self.smpl_alignment.bone_angles(q_live[7:]),
                                               self.smpl_alignment.zeros, trackable)
                else:
                    al = self.alignment.update(t_s, q_live[7:], np.asarray(state.q, np.float64), trackable)
                self._log_alignment_transition(al, t_s)
                diag["alignment"] = al.summary()
            else:
                self.alignment.reset()
                self._alignment_passed = False
            # engage / disengage requests
            if self._engage_req:
                self._engage_req = False
                reason = None
                if self._safe_stop_req_t is not None:
                    reason = "safe_stop_active"
                elif ph != "STANCE":
                    reason = f"phase_{ph}"
                elif not self.policy_engage_allowed:
                    reason = f"policy_engage_forbidden_in_stage_{self.stage}"
                elif not (valid and status in self.engage_status):
                    reason = f"reference_{status}_{'fresh' if valid else 'stale_or_invalid'}"
                elif not trackable:
                    reason = f"reference_fallback_{fb_status}"
                elif not al.passed:
                    reason = f"pose_alignment_{al.reason}"
                cand_yaw_offset = heading_yaw(state.quat_wxyz) - heading_yaw(q_live[3:7])
                raw_yaw_offset = heading_yaw(state.quat_wxyz) - heading_yaw(q_in[3:7])
                yaw_jump_rad: float | None = None
                if (
                    reason is None
                    and self.max_reengage_yaw_jump_rad is not None
                    and self._prev_engage_yaw_offset is not None
                ):
                    d_live = cand_yaw_offset - self._prev_engage_yaw_offset
                    d_raw = raw_yaw_offset - self._prev_engage_yaw_offset
                    yaw_jump_rad = max(
                        abs(math.atan2(math.sin(d_live), math.cos(d_live))),
                        abs(math.atan2(math.sin(d_raw), math.cos(d_raw))),
                    )
                    if yaw_jump_rad > self.max_reengage_yaw_jump_rad:
                        reason = "reengage_yaw_jump"
                if reason is not None:
                    diag["engage_rejected"] = reason
                    self._engage_rejected[reason] += 1
                    ev = {"t_s": round(t_s, 4), "engage_rejected": reason}
                    if reason.startswith("pose_alignment"):
                        ev["alignment"] = al.summary()
                    elif reason == "reengage_yaw_jump" and yaw_jump_rad is not None:
                        ev["yaw_jump_rad"] = round(yaw_jump_rad, 4)
                        ev["max_reengage_yaw_jump_rad"] = round(float(self.max_reengage_yaw_jump_rad), 4)
                    self._s.events.append(ev)
                else:
                    self._yaw_offset = cand_yaw_offset
                    self._prev_engage_yaw_offset = cand_yaw_offset
                    self._anchor_xy = q_live[:2].copy()
                    self._engage_xy0 = self._stance_xy.copy()
                    self._clutch_from = stance.copy()
                    self._unclutched_to_stance = False
                    self._set_phase("CLUTCH", t_s, "operator_engage",
                                    extra={"yaw_offset_rad": round(self._yaw_offset, 4),
                                           "alignment_held_s": None if al is None or not math.isfinite(al.held_s)
                                           else round(al.held_s, 3)})
            if self._disengage_req:
                self._disengage_req = False
                if self._s.phase in ("CLUTCH", "TRACK") and self._last_ref is not None:
                    self._clutch_from = self._last_ref.copy()
                    self._set_phase("UNCLUTCH", t_s, "operator_disengage")
            ph = self._s.phase
            t_phase = self._s.t_phase_s

            a = min(1.0, (t_s - t_phase) / max(self.clutch_s, 1e-6))
            s_blend = cosine_smooth(a)
            zeros_dq = np.zeros(6 + self.n_ref)
            if ph == "STANCE":
                ref, dq_ref = stance, zeros_dq
            elif ph == "CLUTCH":
                aligned, dq_aligned = self._align(q_live, dq_live)
                ref, dq_ref = blend_q36(self._clutch_from, aligned, s_blend), s_blend * dq_aligned
                if a >= 1.0:
                    self._set_phase("TRACK", t_s)
            elif ph == "TRACK":
                ref, dq_ref = self._align(q_live, dq_live)
            else:                                                    # UNCLUTCH
                ref, dq_ref = blend_q36(self._clutch_from, stance, s_blend), zeros_dq
                if a >= 1.0:
                    self._unclutched_to_stance = True
                    self._set_phase("STANCE", t_s)
            self._last_ref = ref.copy()
            if ph != "STANCE":
                self._stance_xy = ref[:2].copy()
            cond_ref = self._make_reference(ref, dq_ref, ph, fb_status, t_s)
            reset_policy, self._policy_reset_pending = self._policy_reset_pending, False
        # ---- inference outside the lock (the 500 Hz loop must not wait for it) ----
        error = None
        q_des = None
        try:
            if reset_policy and hasattr(self.policy, "reset"):
                self.policy.reset()
            if self.control == "policy":
                q_des = np.asarray(self.policy.step(state, cond_ref), np.float64)
            else:
                q_des = cond_ref.joint_pos_rad.copy()
        except Exception as exc:  # noqa: BLE001 - any policy failure latches damping (fail safe)
            error = exc
        with self._lock:
            if error is not None:
                reason = f"policy_exception:{type(error).__name__}"
                self._damp(reason, t_s, extra={"error": repr(error)[:300]})
                diag["error"] = reason
            elif q_des.shape != (self.n_joints,) or not np.isfinite(q_des).all():
                self._damp("policy_nonfinite", t_s)
            elif self._s.phase in POLICY_PHASES:
                self._n["policy_step"] += 1
                q_target = q_des
                if self._s.phase == "STANCE" and self.stance_arm_handoff_s > 0.0 and self._ramp_done_t_s is not None:
                    elapsed_handoff = max(0.0, t_s - self._ramp_done_t_s)
                    if elapsed_handoff < self.stance_arm_handoff_s:
                        s_arm = cosine_smooth(elapsed_handoff / self.stance_arm_handoff_s)
                        q_target = q_des.copy()
                        q_target[self._arm_wrist_idx] = (
                            (1.0 - s_arm) * self.stance_q[self._arm_wrist_idx]
                            + s_arm * q_des[self._arm_wrist_idx]
                        )
                    else:
                        self._ramp_done_t_s = None
                elif self._s.phase != "STANCE":
                    self._ramp_done_t_s = None
                prev = self._target
                q_bounded, clipped = self.slew.limit(q_target, None if prev is None else prev[0],
                                                     None if prev is None else t_s - prev[1])
                if clipped:
                    self.slew_clipped_steps += 1
                self._target = (np.clip(q_bounded, self.lower, self.upper), float(t_s))
            diag.update(phase=self._s.phase, q_ref=ref, q_des=q_des, reference=cond_ref,
                        reference_kind=self.reference_kind)
        return diag


WholeBodyController = G1Controller
