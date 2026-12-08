"""Message types exchanged between g1_teleop stages. Every field states its unit, frame, order and time base.

Data flow (重构方案 §1.1):
  camera_rig  --FrameBundle-->  perception_3d  --Keypoints2D (internal)-->  --Skeleton3D-->  retargeting
  retargeting --BodyFrames (internal)-->  --RobotReference-->  bus  -->  wbc_deploy  --MotorCommand-->  robot / sim
  robot / sim --RobotState-->  wbc_deploy

Conventions: g1_teleop.contracts.conventions (world W right-handed +X fwd / +Y left / +Z up, floor z = 0; quaternions
[w, x, y, z]; capture time = camera PTP seconds; host time = CLOCK_MONOTONIC seconds).
Missing data is NaN (positions) or None (orientations); it is never replaced by a plausible-looking value here.
`validate()` raises ValueError on any contract violation; producers call it in tests, consumers may call it at
process boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .keypoints import NUM_KEYPOINTS

N_JOINTS = 29   # Unitree G1 29-DoF body, SDK / motor order = contracts.robot_spec joint names

PIXEL_FORMATS = ("BayerRG8", "BGR8", "Mono8")
TRACKING_STATES = ("OK", "DEGRADED", "LOST")

# Reference status (same codes as the hardware-tested g1_imitation R5 controller so logs stay comparable).
REFERENCE_STATUS_CODES: dict[str, int] = {
    "no_valid_reference": 0, "calibrating": 1, "tracking": 2, "recovering": 3,
    "hold": 4, "returning_to_stance": 5, "stance": 6,
}
REFERENCE_STATUS_NAMES: dict[int, str] = {v: k for k, v in REFERENCE_STATUS_CODES.items()}
VALID_TRACKING_STATUS = ("tracking", "recovering")

REFERENCE_SOURCE_CODES: dict[str, int] = {
    "unknown": 0, "keypoint_ik": 1, "gmr": 2, "replay": 3, "synthetic": 4, "compact_reference": 5, "stance": 6,
    "smpl_ik": 7, "gmr_mhe": 8, "smpl_ik_v2": 9,
}
REFERENCE_SOURCE_NAMES: dict[int, str] = {v: k for k, v in REFERENCE_SOURCE_CODES.items()}

BODY_FRAMES_6D = ("pelvis", "torso", "left_foot", "right_foot", "left_hand", "right_hand")
BODY_POINTS_3D = ("left_elbow", "right_elbow", "left_knee", "right_knee")


def _arr(x, shape: tuple[int, ...], name: str, *, dtype=np.float64) -> np.ndarray:
    a = np.asarray(x)
    if a.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {a.shape}")
    return a.astype(dtype, copy=False)


def _finite(x: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be finite")


def _is_unit_quat(q: np.ndarray, tol: float = 1e-6) -> bool:
    return bool(q.shape == (4,) and np.all(np.isfinite(q)) and abs(float(np.linalg.norm(q)) - 1.0) < tol)


# ---- camera_rig -> perception ---------------------------------------------------------------------------------------
@dataclass
class FrameBundle:
    """One synchronised multi-camera exposure.

    seq:              strictly increasing bundle number (trigger / slot index).
    t_capture_s:      PTP device time of the exposure (mean of valid cameras' device timestamps), s. Finite.
    t_host_rx_s:      host monotonic time when the bundle was complete, s.
    images:           (N, H, W) uint8 for BayerRG8 / Mono8, (N, H, W, 3) uint8 for BGR8; invalid views zero-filled.
    pixel_format:     one of PIXEL_FORMATS.
    valid_cam_mask:   (N,) bool; a view is valid only if it belongs to this exposure (never a stale frame).
    dev_timestamps_s: (N,) float64 per-camera device time, NaN where invalid.
    camera_serials:   N serial strings, the order of every per-camera array downstream.
    exposure_us:      exposure time, microseconds.
    """
    seq: int
    t_capture_s: float
    t_host_rx_s: float
    images: np.ndarray
    pixel_format: str
    valid_cam_mask: np.ndarray
    dev_timestamps_s: np.ndarray
    camera_serials: tuple[str, ...]
    exposure_us: float

    @property
    def n_cams(self) -> int:
        return len(self.camera_serials)

    @property
    def bundle_valid(self) -> bool:
        return int(np.count_nonzero(self.valid_cam_mask)) >= 2

    def validate(self) -> None:
        n = self.n_cams
        if n < 1:
            raise ValueError("FrameBundle needs at least one camera")
        if self.pixel_format not in PIXEL_FORMATS:
            raise ValueError(f"pixel_format {self.pixel_format!r} not in {PIXEL_FORMATS}")
        img = np.asarray(self.images)
        if img.dtype != np.uint8:
            raise ValueError("images must be uint8")
        want_ndim = 4 if self.pixel_format == "BGR8" else 3
        if img.ndim != want_ndim or img.shape[0] != n or (want_ndim == 4 and img.shape[3] != 3):
            raise ValueError(f"images shape {img.shape} does not match {n} cameras / {self.pixel_format}")
        m = _arr(self.valid_cam_mask, (n,), "valid_cam_mask", dtype=bool)
        ts = _arr(self.dev_timestamps_s, (n,), "dev_timestamps_s")
        if np.any(m & ~np.isfinite(ts)):
            raise ValueError("a valid camera must carry a finite device timestamp")
        if not math.isfinite(float(self.t_capture_s)) or not math.isfinite(float(self.t_host_rx_s)):
            raise ValueError("t_capture_s and t_host_rx_s must be finite")
        if not (float(self.exposure_us) > 0.0):
            raise ValueError("exposure_us must be positive")


# ---- perception internal: 2D keypoints ----------------------------------------------------------------------------
@dataclass
class Keypoints2D:
    """Golden-27 2D keypoints of one bundle.

    uvc: (N, 27, 3) = [u, v, confidence]; u, v in pixels of the ORIGINAL (distorted, full-size) image of that camera;
         confidence in [0, 1]; a missing point has confidence 0 (its u, v are then meaningless).
    boxes_xyxy: (N, 4) person crop boxes used for the pose network (pixels), or None.
    stage_ms: wall times of the backend's sub-steps (e.g. {"detect": .., "pose": ..}).
    """
    seq: int
    t_capture_s: float
    uvc: np.ndarray
    camera_serials: tuple[str, ...]
    backend: str
    boxes_xyxy: np.ndarray | None = None
    stage_ms: dict[str, float] = field(default_factory=dict)

    def validate(self) -> None:
        n = len(self.camera_serials)
        uvc = _arr(self.uvc, (n, NUM_KEYPOINTS, 3), "uvc")
        c = uvc[..., 2]
        if not np.all(np.isfinite(c)) or np.any(c < 0.0) or np.any(c > 1.0):
            raise ValueError("confidence must be finite and in [0, 1]")
        if np.any((c > 0.0) & ~np.all(np.isfinite(uvc[..., :2]), axis=-1)):
            raise ValueError("a keypoint with confidence > 0 needs finite pixel coordinates")
        if self.boxes_xyxy is not None:
            _arr(self.boxes_xyxy, (n, 4), "boxes_xyxy")


# ---- perception -> retargeting --------------------------------------------------------------------------------------
@dataclass
class Skeleton3D:
    """Golden-27 3D skeleton of one capture instant, world frame W, metres.

    points_m:       (27, 3) float64; NaN rows = not observed this frame (never extrapolated or invented).
    valid:          (27,) bool, True iff the row is finite and accepted by triangulation (and the filter).
    n_views:        (27,) int, inlier cameras that supported the point (0 when invalid).
    reproj_px:      (27,) float64 mean inlier reprojection error (px), NaN when invalid.
    tracking_state: "OK" | "DEGRADED" (some CORE_TRACKING_JOINTS have < 2 supporting views) | "LOST" (no person).
    filtered:       which temporal filter produced points_m ("none", "one_euro", "kalman_3x3", ...).
    backend:        producer id ("3A_ort", "3B_trt", "replay:<source>", "synthetic").
    t_capture_s:    capture time (PTP s) the points refer to. Fixed-lag smoothing would make this earlier than the
                    newest bundle; that shift must be visible here, not hidden.
    t_host_rx_s / t_host_done_s: host time when the bundle arrived / when this skeleton was finished (NaN if unknown).
    """
    seq: int
    t_capture_s: float
    points_m: np.ndarray
    valid: np.ndarray
    n_views: np.ndarray
    reproj_px: np.ndarray
    tracking_state: str
    filtered: str
    backend: str
    t_host_rx_s: float = math.nan
    t_host_done_s: float = math.nan
    stage_ms: dict[str, float] = field(default_factory=dict)
    covariance_m2: np.ndarray | None = None

    def validate(self) -> None:
        p = _arr(self.points_m, (NUM_KEYPOINTS, 3), "points_m")
        v = _arr(self.valid, (NUM_KEYPOINTS,), "valid", dtype=bool)
        nv = _arr(self.n_views, (NUM_KEYPOINTS,), "n_views", dtype=np.int64)
        rp = _arr(self.reproj_px, (NUM_KEYPOINTS,), "reproj_px")
        finite_rows = np.all(np.isfinite(p), axis=1)
        if np.any(v & ~finite_rows):
            raise ValueError("a valid keypoint must have finite coordinates")
        if np.any(~v & np.any(np.isfinite(p), axis=1)):
            raise ValueError("an invalid keypoint must be all-NaN (unknown stays unknown)")
        if np.any(nv < 0) or np.any(~v & (nv != 0)):
            raise ValueError("n_views must be >= 0 and 0 for invalid keypoints")
        if np.any(v & (nv >= 2) & ~np.isfinite(rp)):
            raise ValueError("a keypoint supported by >= 2 views needs a finite reprojection error")
        if self.covariance_m2 is not None:
            cov = _arr(self.covariance_m2, (NUM_KEYPOINTS, 3, 3), "covariance_m2")
            if np.any(~v & np.any(np.isfinite(cov), axis=(1, 2))):
                raise ValueError("covariance_m2 for an invalid keypoint must be all-NaN")
        if self.tracking_state not in TRACKING_STATES:
            raise ValueError(f"tracking_state {self.tracking_state!r} not in {TRACKING_STATES}")
        if not math.isfinite(float(self.t_capture_s)):
            raise ValueError("t_capture_s must be finite")


# ---- retargeting internal: rigid body frames ------------------------------------------------------------------------
@dataclass
class BodyPose:
    """Pose of one human body frame in W (重构方案 §4.1, Gram-Schmidt from keypoints).

    position_m:          (3,) metres; NaN if unknown.
    quat_wxyz:           (4,) unit quaternion of the local frame in W, or None when the orientation is not
                         observable this frame (missing / collinear points). Elbows and knees never carry one.
    position_quality:    [0, 1]; 0 = unknown. Derived from supporting views / reprojection, not a probability.
    orientation_quality: [0, 1]; 0 = unknown (then quat_wxyz is None).
    free_axis:           local axis ("x" | "y" | "z") about which the rotation is NOT measured and was filled by
                         `assumption`, or None if all three rotational DoF are measured.
    assumption:          human-readable rule used for `free_axis` (e.g. "pelvis pitch = 0.5 x trunk pitch").

    Local frame conventions (all right-handed):
      pelvis:  origin mid-hip;      +Y right_hip -> left_hip,  +Z up towards the trunk, +X = Y x Z (forward).
      torso:   origin mid-shoulder; +Y right -> left shoulder,  +Z mid-hip -> mid-shoulder, +X forward.
      *_foot:  origin ankle;        +X heel -> toe midpoint (forward), +Z sole normal (up), +Y = Z x X (left).
      *_hand:  origin wrist;        +X wrist -> MCP midpoint (distal); +Y left hand: pinky -> index MCP,
                                    right hand: index -> pinky MCP; +Z = X x Y (palmar normal). In the anatomical
                                    pose (arms down, palms forward) both hands have X = -Z_W, Y = +Y_W, Z = +X_W.
    """
    position_m: np.ndarray
    quat_wxyz: np.ndarray | None
    position_quality: float
    orientation_quality: float
    free_axis: str | None = None
    assumption: str | None = None

    def validate(self, name: str = "pose") -> None:
        p = _arr(self.position_m, (3,), f"{name}.position_m")
        if not (0.0 <= float(self.position_quality) <= 1.0 and 0.0 <= float(self.orientation_quality) <= 1.0):
            raise ValueError(f"{name}: qualities must be in [0, 1]")
        known = bool(np.all(np.isfinite(p)))
        if not known and (np.any(np.isfinite(p)) or float(self.position_quality) > 0.0):
            raise ValueError(f"{name}: unknown position must be all-NaN with quality 0")
        if self.quat_wxyz is None:
            if float(self.orientation_quality) > 0.0:
                raise ValueError(f"{name}: orientation quality > 0 without an orientation")
        else:
            q = np.asarray(self.quat_wxyz, dtype=np.float64)
            if not _is_unit_quat(q):
                raise ValueError(f"{name}: quat_wxyz must be a finite unit quaternion")
        if self.free_axis not in (None, "x", "y", "z"):
            raise ValueError(f"{name}: free_axis must be None, 'x', 'y' or 'z'")
        if self.free_axis is not None and not self.assumption:
            raise ValueError(f"{name}: a free axis must state the assumption that filled it")


@dataclass
class BodyFrames:
    """Human body frames of one capture instant: 6D for BODY_FRAMES_6D, position-only for BODY_POINTS_3D."""
    seq: int
    t_capture_s: float
    poses: dict[str, BodyPose]

    def validate(self) -> None:
        missing = [n for n in BODY_FRAMES_6D + BODY_POINTS_3D if n not in self.poses]
        if missing:
            raise ValueError(f"BodyFrames missing {missing}")
        for name, pose in self.poses.items():
            pose.validate(name)
            if name in BODY_POINTS_3D and pose.quat_wxyz is not None:
                raise ValueError(f"{name} is position-only (重构方案 §4.1: no elbow / knee orientation)")


# ---- retargeting -> bus -> wbc --------------------------------------------------------------------------------------
@dataclass
class RobotReference:
    """Whole-body robot reference (what the robot is asked to track) for one instant.

    seq:                source Skeleton3D seq (or replay index).
    t_capture_s:        capture time (PTP s) the reference corresponds to (after any fixed-lag delay).
    t_host_publish_s:   host monotonic time of publication on the bus (NaN before publishing). Consumers compute
                        reference age = host_now_s() - t_host_publish_s.
    root_pos_m:         (3,) pelvis position in W (z = pelvis height above the floor).
    root_quat_wxyz:     (4,) pelvis orientation in W.
    joint_pos_rad:      (29,) SDK order.
    root_lin_vel_m_s:   (3,) pelvis linear velocity in W.
    root_ang_vel_rad_s: (3,) pelvis angular velocity in the PELVIS (body) frame.
    joint_vel_rad_s:    (29,) SDK order.
    status:             key of REFERENCE_STATUS_CODES; only VALID_TRACKING_STATUS may drive tracking.
    source:             key of REFERENCE_SOURCE_CODES.
    Legacy layout (g1_imitation R3 / SONIC tooling): q36 = [root xyz, root wxyz, 29 joints],
    dq35 = [root lin vel W, root ang vel body, 29 joint vel].
    """
    seq: int
    t_capture_s: float
    t_host_publish_s: float
    root_pos_m: np.ndarray
    root_quat_wxyz: np.ndarray
    joint_pos_rad: np.ndarray
    root_lin_vel_m_s: np.ndarray
    root_ang_vel_rad_s: np.ndarray
    joint_vel_rad_s: np.ndarray
    status: str
    source: str

    @property
    def n_joints(self) -> int:
        a = np.asarray(self.joint_pos_rad)
        return int(a.shape[0]) if a.ndim == 1 else -1

    @property
    def is_trackable(self) -> bool:
        return self.status in VALID_TRACKING_STATUS

    def validate(self, n_joints: int | None = None) -> None:
        n = int(n_joints) if n_joints is not None else self.n_joints
        if n < 1:
            raise ValueError(f"joint_pos_rad must be a non-empty 1-D array, got shape {np.asarray(self.joint_pos_rad).shape}")
        for name, shape in (("root_pos_m", (3,)), ("root_quat_wxyz", (4,)), ("joint_pos_rad", (n,)),
                            ("root_lin_vel_m_s", (3,)), ("root_ang_vel_rad_s", (3,)), ("joint_vel_rad_s", (n,))):
            _finite(_arr(getattr(self, name), shape, name), name)
        if not _is_unit_quat(np.asarray(self.root_quat_wxyz, dtype=np.float64)):
            raise ValueError("root_quat_wxyz must be a unit quaternion [w, x, y, z]")
        if self.status not in REFERENCE_STATUS_CODES:
            raise ValueError(f"unknown status {self.status!r}")
        if self.source not in REFERENCE_SOURCE_CODES:
            raise ValueError(f"unknown source {self.source!r}")
        if not math.isfinite(float(self.t_capture_s)):
            raise ValueError("t_capture_s must be finite")

    def to_q(self) -> np.ndarray:
        """Generic floating-base + joint vector [root xyz, root wxyz, n_joints]."""
        return np.concatenate([self.root_pos_m, self.root_quat_wxyz, self.joint_pos_rad]).astype(np.float64)

    def to_dq(self) -> np.ndarray:
        """Generic floating-base + joint velocity vector [root lin vel W, root ang vel body, n_joints]."""
        return np.concatenate([self.root_lin_vel_m_s, self.root_ang_vel_rad_s, self.joint_vel_rad_s]).astype(np.float64)

    def to_q36(self) -> np.ndarray:
        q = self.to_q()
        if q.shape != (7 + N_JOINTS,):
            raise ValueError(f"to_q36 requires {N_JOINTS} joints, got {self.n_joints}")
        return q

    def to_dq35(self) -> np.ndarray:
        dq = self.to_dq()
        if dq.shape != (6 + N_JOINTS,):
            raise ValueError(f"to_dq35 requires {N_JOINTS} joints, got {self.n_joints}")
        return dq

    @classmethod
    def from_q_dq(cls, q: np.ndarray, dq: np.ndarray | None, *, seq: int, t_capture_s: float,
                  status: str, source: str, t_host_publish_s: float = math.nan,
                  n_joints: int | None = None) -> "RobotReference":
        q_arr = np.asarray(q, dtype=np.float64)
        if q_arr.ndim != 1 or q_arr.size < 8:
            raise ValueError(f"q must be 1-D with length >= 8, got shape {q_arr.shape}")
        n = int(q_arr.size - 7) if n_joints is None else int(n_joints)
        q_arr = _arr(q_arr, (7 + n,), "q")
        dq_arr = np.zeros(6 + n) if dq is None else _arr(dq, (6 + n,), "dq")
        return cls(seq=int(seq), t_capture_s=float(t_capture_s), t_host_publish_s=float(t_host_publish_s),
                   root_pos_m=q_arr[0:3].copy(), root_quat_wxyz=q_arr[3:7].copy(), joint_pos_rad=q_arr[7:].copy(),
                   root_lin_vel_m_s=dq_arr[0:3].copy(), root_ang_vel_rad_s=dq_arr[3:6].copy(),
                   joint_vel_rad_s=dq_arr[6:].copy(), status=status, source=source)

    @classmethod
    def from_q36_dq35(cls, q36: np.ndarray, dq35: np.ndarray | None, *, seq: int, t_capture_s: float,
                      status: str, source: str, t_host_publish_s: float = math.nan) -> "RobotReference":
        q = _arr(q36, (7 + N_JOINTS,), "q36")
        dq = np.zeros(6 + N_JOINTS) if dq35 is None else _arr(dq35, (6 + N_JOINTS,), "dq35")
        return cls.from_q_dq(q, dq, seq=seq, t_capture_s=t_capture_s, status=status, source=source,
                             t_host_publish_s=t_host_publish_s, n_joints=N_JOINTS)


# Flat float64 layout of a RobotReference (shared-memory / Redis payload). Bump the version on any change.
REFERENCE_LAYOUT_VERSION = 1
_REF_FIELDS = (("layout_version", 1), ("seq", 1), ("t_capture_s", 1), ("t_host_publish_s", 1), ("status", 1),
               ("source", 1), ("root_pos_m", 3), ("root_quat_wxyz", 4), ("joint_pos_rad", N_JOINTS),
               ("root_lin_vel_m_s", 3), ("root_ang_vel_rad_s", 3), ("joint_vel_rad_s", N_JOINTS))
REFERENCE_PACKED_SLICES: dict[str, slice] = {}
_o = 0
for _name, _n in _REF_FIELDS:
    REFERENCE_PACKED_SLICES[_name] = slice(_o, _o + _n)
    _o += _n
REFERENCE_PACKED_SIZE = _o   # 77 float64


def pack_reference(ref: RobotReference) -> np.ndarray:
    out = np.empty(REFERENCE_PACKED_SIZE, dtype=np.float64)
    s = REFERENCE_PACKED_SLICES
    out[s["layout_version"]] = REFERENCE_LAYOUT_VERSION
    out[s["seq"]] = float(ref.seq)
    out[s["t_capture_s"]] = float(ref.t_capture_s)
    out[s["t_host_publish_s"]] = float(ref.t_host_publish_s)
    out[s["status"]] = REFERENCE_STATUS_CODES[ref.status]
    out[s["source"]] = REFERENCE_SOURCE_CODES[ref.source]
    for name in ("root_pos_m", "root_quat_wxyz", "joint_pos_rad", "root_lin_vel_m_s", "root_ang_vel_rad_s",
                 "joint_vel_rad_s"):
        out[s[name]] = np.asarray(getattr(ref, name), dtype=np.float64)
    return out


def unpack_reference(buf: np.ndarray) -> RobotReference:
    a = _arr(buf, (REFERENCE_PACKED_SIZE,), "packed reference")
    s = REFERENCE_PACKED_SLICES
    version = int(a[s["layout_version"]][0])
    if version != REFERENCE_LAYOUT_VERSION:
        raise ValueError(f"reference layout version {version} != {REFERENCE_LAYOUT_VERSION}")
    status_code = int(a[s["status"]][0])
    source_code = int(a[s["source"]][0])
    if status_code not in REFERENCE_STATUS_NAMES or source_code not in REFERENCE_SOURCE_NAMES:
        raise ValueError("packed reference has an unknown status or source code")
    return RobotReference(
        seq=int(a[s["seq"]][0]), t_capture_s=float(a[s["t_capture_s"]][0]),
        t_host_publish_s=float(a[s["t_host_publish_s"]][0]),
        root_pos_m=a[s["root_pos_m"]].copy(), root_quat_wxyz=a[s["root_quat_wxyz"]].copy(),
        joint_pos_rad=a[s["joint_pos_rad"]].copy(), root_lin_vel_m_s=a[s["root_lin_vel_m_s"]].copy(),
        root_ang_vel_rad_s=a[s["root_ang_vel_rad_s"]].copy(), joint_vel_rad_s=a[s["joint_vel_rad_s"]].copy(),
        status=REFERENCE_STATUS_NAMES[status_code], source=REFERENCE_SOURCE_NAMES[source_code])


# ---- robot <-> wbc --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RobotState:
    """Measured robot state (LowState_ on hardware, MuJoCo on the bench).

    t_rx_s:       host monotonic receive time, s.
    q, dq:        (29,) motor positions (rad) / velocities (rad/s), SDK order.
    quat_wxyz:    (4,) pelvis IMU orientation (IMU frame Z up; yaw origin arbitrary on hardware).
    gyro_body:    (3,) body-frame angular velocity, rad/s.
    tau_est / motor_temp_c / motor_error: optional (29,) telemetry (N m, deg C, bitmask).
    """
    t_rx_s: float
    q: np.ndarray
    dq: np.ndarray
    quat_wxyz: np.ndarray
    gyro_body: np.ndarray
    mode_machine: int = 0
    tick: int = 0
    buttons: frozenset = frozenset()
    tau_est: np.ndarray | None = None
    motor_temp_c: np.ndarray | None = None
    motor_error: np.ndarray | None = None

    @property
    def n_joints(self) -> int:
        a = np.asarray(self.q)
        return int(a.shape[0]) if a.ndim == 1 else -1

    def validate(self, n_joints: int | None = None) -> None:
        n = int(n_joints) if n_joints is not None else self.n_joints
        if n < 1:
            raise ValueError(f"q must be a non-empty 1-D array, got shape {np.asarray(self.q).shape}")
        _arr(self.q, (n,), "q")
        _arr(self.dq, (n,), "dq")
        _arr(self.quat_wxyz, (4,), "quat_wxyz")
        _arr(self.gyro_body, (3,), "gyro_body")
        for name in ("tau_est", "motor_temp_c", "motor_error"):
            v = getattr(self, name)
            if v is not None:
                _arr(v, (n,), name)


@dataclass(frozen=True)
class MotorCommand:
    """One low-level command (500 Hz on hardware): per motor q target (rad), dq (rad/s), kp, kd, feed-forward tau (N m),
    SDK order, plus the controller phase that produced it."""
    q: np.ndarray
    dq: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau: np.ndarray
    phase: str

    @property
    def n_joints(self) -> int:
        a = np.asarray(self.q)
        return int(a.shape[0]) if a.ndim == 1 else -1

    def validate(self, n_joints: int | None = None) -> None:
        n = int(n_joints) if n_joints is not None else self.n_joints
        if n < 1:
            raise ValueError(f"q must be a non-empty 1-D array, got shape {np.asarray(self.q).shape}")
        for name in ("q", "dq", "kp", "kd", "tau"):
            _finite(_arr(getattr(self, name), (n,), name), name)
        if np.any(np.asarray(self.kp) < 0.0) or np.any(np.asarray(self.kd) < 0.0):
            raise ValueError("gains must be non-negative")
