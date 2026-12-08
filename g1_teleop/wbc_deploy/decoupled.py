"""Pure-Python/NumPy upper/lower body decoupled controller for Unitree G1 EDU 29-DoF.

Lower body tracks leg-length-scaled human body-frame velocity and closed-loop pelvis IMU heading (sent to Unitree's
built-in `ai` service via `LocoClient.SetVelocity` with a finite short watchdog duration); upper body tracks human
14-DoF arms (plus optional `waist_yaw`) via `rt/arm_sdk` (`LowCmd_` with blend weight at `motor_cmd[29].q`).

Note per AGENTS.md:
  Whole-body markerless imitation (GMR/SMPL + SONIC) remains the primary project goal; this module provides an
  auxiliary decoupled teleop mode cleanly separated from transport/DDS so it is fully unit-testable in both Py3.11
  and Py3.10.

Contract
--------
Inputs:
  RobotState (from `rt/lowstate`: `q` (29,), `quat_wxyz` (4,), `motor_temp_c`, `motor_error`, `buttons`, `t_rx_s`);
  RobotReference (from SHM/UDP bus: `root_pos_m` (3,) leg-length-scaled, `root_quat_wxyz` (4,), `joint_pos_rad` (29,),
  `t_capture_s`, `t_host_publish_s`, `status`, `seq`); host monotonic time `t_s` (s); configs/g1_decoupled.json.
Outputs:
  G1DecoupledOutput per 50 Hz tick:
    - `phase`: "WAIT_STATE" | "STANDBY" | "ENGAGING" | "TRACK" | "DISENGAGING" | "SAFE_STOP" | "DAMPING"
    - `vel_cmd`: G1DecoupledVelCmd (`vx_m_s`, `vy_m_s`, `wz_rad_s`, strictly 0 unless `phase == "TRACK"`)
    - `arm_cmd`: G1ArmSdkCommand | None (`joint_indices` = 12..28, `q`, `kp`, `kd`, `weight` in [0, 1])
    - `want_damp`: bool (True only on hardware fault / L2+B / explicit operator `damp`)
Units / Frame / Time base:
  m, m/s, rad, rad/s, s; world W (+X fwd, +Y left, +Z up); robot body frame (+X fwd, +Y left, +Z CCW);
  host CLOCK_MONOTONIC seconds for freshness and smoothing; capture PTP seconds for finite-difference velocity.
Failure behaviour (fail-closed):
  - Any stale/invalid/non-tracking reference immediately zeroes lower-body velocity `(0, 0, 0)` and holds the last
    clamped safe arm target without jumping.
  - Stale LowState, excessive tilt (> 35 deg), motor driver fault, overtemp, or remote L2+B latches `DAMPING`
    with immediate zero velocity and `arm_sdk` weight = 0.0.
Verification:
  g1_teleop/tests/test_g1_decoupled.py (kinematics, closed-loop heading, fail-closed dropout, arm slew/margin/weight
  ramps, state machine transitions, and Py3.10 CycloneDDS `rt/arm_sdk` CRC loopback). NOT verified on real G1 hardware.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
from typing import Any

import numpy as np

from ..config import load_config
from ..contracts.messages import N_JOINTS, VALID_TRACKING_STATUS, RobotReference, RobotState
from ..contracts.robot_spec import RobotSpec, load_robot_spec
from .reference_guard import cosine_smooth
from .safety import as_real, tilt_deg

DECOUPLED_CONFIG_NAME = "g1_decoupled"
DECOUPLED_PHASES = ("WAIT_STATE", "STANDBY", "ENGAGING", "TRACK", "DISENGAGING", "SAFE_STOP", "DAMPING")
UPPER_BODY_INDICES: tuple[int, ...] = tuple(range(12, 29))  # waist 12..14 + left arm 15..21 + right arm 22..28
ARM_ONLY_INDICES: tuple[int, ...] = tuple(range(15, 29))    # 14-DoF arms
WAIST_YAW_INDEX = 12
WAIST_ROLL_INDEX = 13
WAIST_PITCH_INDEX = 14
DEFAULT_WEIGHT_JOINT_INDEX = 29


def load_decoupled_config(name: str = DECOUPLED_CONFIG_NAME) -> dict:
    return load_config(name)


def _wrap_pi(angle_rad: float) -> float:
    a = (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if a <= -math.pi else a


def yaw_from_quat_wxyz(quat: Any) -> float | None:
    """World-frame ZYX yaw (rad, CCW about +Z) from [w, x, y, z]; None if non-finite, near-zero, or pitched vertical."""
    if quat is None:
        return None
    try:
        arr = np.asarray(quat, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape != (4,) or not np.all(np.isfinite(arr)):
        return None
    n = float(np.linalg.norm(arr))
    if n < 1e-6:
        return None
    w, x, y, z = (float(v) / n for v in arr)
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (w * z + x * y)
    if math.hypot(fx, fy) < 0.2:
        return None
    return math.atan2(fy, fx)


def _soft_deadband(val: float, deadband: float) -> float:
    db = max(0.0, float(deadband))
    v = float(val)
    if abs(v) <= db:
        return 0.0
    return math.copysign(abs(v) - db, v)


@dataclass(frozen=True)
class G1DecoupledVelConfig:
    """Velocity and heading mapping config for G1 lower-body `LocoClient.SetVelocity`."""

    heading_mode: str = "auto"  # "auto" | "imu_closed_loop" | "yaw_rate"
    linear_scale: float = 1.0
    lateral_scale: float = 1.0
    yaw_rate_scale: float = 1.0
    yaw_kp: float = 1.4
    yaw_ff_gain: float = 0.25
    yaw_deadband_deg: float = 8.0
    vel_ema_tau_s: float = 0.18
    yaw_ema_tau_s: float = 0.12
    deadband_vx_m_s: float = 0.08
    deadband_vy_m_s: float = 0.12
    deadband_wz_rad_s: float = 0.15
    max_fwd_m_s: float = 0.60
    max_bwd_m_s: float = 0.35
    max_lat_m_s: float = 0.35
    max_yaw_rad_s: float = 0.80
    max_raw_lin_speed_m_s: float = 2.5
    max_raw_yaw_rate_rad_s: float = 4.5
    max_step_dt_s: float = 0.15

    def __post_init__(self) -> None:
        if self.heading_mode not in ("auto", "imu_closed_loop", "yaw_rate"):
            raise ValueError(f"heading_mode must be 'auto', 'imu_closed_loop', or 'yaw_rate', got {self.heading_mode!r}")
        for name in (
            "linear_scale", "lateral_scale", "yaw_rate_scale", "yaw_kp", "yaw_ff_gain", "yaw_deadband_deg",
            "vel_ema_tau_s", "yaw_ema_tau_s", "deadband_vx_m_s", "deadband_vy_m_s", "deadband_wz_rad_s",
            "max_fwd_m_s", "max_bwd_m_s", "max_lat_m_s", "max_yaw_rad_s",
            "max_raw_lin_speed_m_s", "max_raw_yaw_rate_rad_s",
        ):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"{name} must be finite >= 0, got {v}")
        if not (math.isfinite(float(self.max_step_dt_s)) and float(self.max_step_dt_s) > 0.0):
            raise ValueError(f"max_step_dt_s must be finite > 0, got {self.max_step_dt_s}")

    @classmethod
    def from_dict(cls, d: dict) -> "G1DecoupledVelConfig":
        valid_keys = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in valid_keys})


@dataclass(frozen=True)
class G1DecoupledVelCmd:
    vx_m_s: float
    vy_m_s: float
    wz_rad_s: float
    heading_source: str  # "imu" | "rate" | "imu_missing" | "idle"
    yaw_err_deg: float
    human_yaw_deg: float
    robot_yaw_deg: float
    reason: str


class G1DecoupledVelocityTracker:
    """Causal, fail-closed human-root -> G1 body-frame `(vx, vy, wz)` velocity & IMU heading tracker."""

    def __init__(self, cfg: G1DecoupledVelConfig | None = None) -> None:
        self.cfg = G1DecoupledVelConfig() if cfg is None else cfg
        self.reset()

    def reset(self) -> None:
        self._prev_t: float | None = None
        self._prev_pos: tuple[float, float] | None = None
        self._prev_yaw: float | None = None
        self._human_yaw_unwrapped: float | None = None
        self._human_yaw_filt: float | None = None
        self._robot_yaw_prev: float | None = None
        self._robot_yaw_unwrapped: float | None = None
        self._vx_filt: float = 0.0
        self._vy_filt: float = 0.0
        self._wz_filt: float = 0.0
        self._yaw_offset: float | None = None

    def _clear_motion(self) -> None:
        self._prev_t = None
        self._prev_pos = None
        self._prev_yaw = None
        self._vx_filt = 0.0
        self._vy_filt = 0.0
        self._wz_filt = 0.0

    @staticmethod
    def zero_cmd(
        *,
        heading_source: str = "idle",
        human_yaw_deg: float = math.nan,
        robot_yaw_deg: float = math.nan,
        reason: str = "idle",
    ) -> G1DecoupledVelCmd:
        return G1DecoupledVelCmd(
            vx_m_s=0.0,
            vy_m_s=0.0,
            wz_rad_s=0.0,
            heading_source=heading_source,
            yaw_err_deg=math.nan,
            human_yaw_deg=human_yaw_deg,
            robot_yaw_deg=robot_yaw_deg,
            reason=reason,
        )

    def update(
        self,
        *,
        valid: bool,
        root_pos_xy: tuple[float, float] | np.ndarray | None,
        root_quat_wxyz: np.ndarray | tuple[float, ...] | None,
        t_capture_s: float,
        robot_quat_wxyz: np.ndarray | tuple[float, ...] | None = None,
    ) -> G1DecoupledVelCmd:
        c = self.cfg
        robot_yaw = yaw_from_quat_wxyz(robot_quat_wxyz)
        robot_yaw_deg = math.degrees(robot_yaw) if robot_yaw is not None else math.nan
        if robot_yaw is not None:
            if self._robot_yaw_unwrapped is None or self._robot_yaw_prev is None:
                self._robot_yaw_unwrapped = robot_yaw
            else:
                self._robot_yaw_unwrapped += _wrap_pi(robot_yaw - self._robot_yaw_prev)
            self._robot_yaw_prev = robot_yaw

        if not valid:
            self._clear_motion()
            return self.zero_cmd(robot_yaw_deg=robot_yaw_deg, reason="invalid_reference")

        if not math.isfinite(float(t_capture_s)):
            self._clear_motion()
            return self.zero_cmd(robot_yaw_deg=robot_yaw_deg, reason="nonfinite_time")
        if root_pos_xy is None or len(root_pos_xy) < 2:
            self._clear_motion()
            return self.zero_cmd(robot_yaw_deg=robot_yaw_deg, reason="missing_pos")
        px, py = float(root_pos_xy[0]), float(root_pos_xy[1])
        if not (math.isfinite(px) and math.isfinite(py)):
            self._clear_motion()
            return self.zero_cmd(robot_yaw_deg=robot_yaw_deg, reason="nonfinite_pos")
        human_yaw = yaw_from_quat_wxyz(root_quat_wxyz)
        if human_yaw is None:
            self._clear_motion()
            return self.zero_cmd(robot_yaw_deg=robot_yaw_deg, reason="degenerate_human_yaw")

        t_now = float(t_capture_s)
        pos = (px, py)
        if self._prev_t is not None and t_now < self._prev_t - 1e-6:
            self.reset()
            if robot_yaw is not None:
                self._robot_yaw_unwrapped = robot_yaw
                self._robot_yaw_prev = robot_yaw

        if self._prev_t is None or self._prev_pos is None or self._prev_yaw is None:
            self._prev_t = t_now
            self._prev_pos = pos
            self._prev_yaw = human_yaw
            if self._human_yaw_filt is None:
                self._human_yaw_unwrapped = human_yaw
                self._human_yaw_filt = human_yaw
            else:
                self._human_yaw_unwrapped = self._human_yaw_filt + _wrap_pi(human_yaw - self._human_yaw_filt)
                self._human_yaw_filt = self._human_yaw_unwrapped
            if self._robot_yaw_unwrapped is not None and self._yaw_offset is None:
                self._yaw_offset = self._robot_yaw_unwrapped - self._human_yaw_filt
            return self.zero_cmd(
                heading_source="imu" if (robot_yaw is not None and c.heading_mode != "yaw_rate") else "rate",
                human_yaw_deg=math.degrees(human_yaw),
                robot_yaw_deg=robot_yaw_deg,
                reason="seed",
            )

        dt = t_now - self._prev_t
        if dt > c.max_step_dt_s:
            # Dropout gap: re-seed position/yaw without velocity spike, keeping existing heading anchor
            self._clear_motion()
            self._prev_t = t_now
            self._prev_pos = pos
            self._prev_yaw = human_yaw
            if self._human_yaw_filt is None:
                self._human_yaw_unwrapped = human_yaw
                self._human_yaw_filt = human_yaw
            else:
                self._human_yaw_unwrapped = self._human_yaw_filt + _wrap_pi(human_yaw - self._human_yaw_filt)
                self._human_yaw_filt = self._human_yaw_unwrapped
            return self.zero_cmd(
                heading_source="imu" if (robot_yaw is not None and c.heading_mode != "yaw_rate") else "rate",
                human_yaw_deg=math.degrees(human_yaw),
                robot_yaw_deg=robot_yaw_deg,
                reason="gap_reseed",
            )

        if dt >= 1e-4:
            dx = pos[0] - self._prev_pos[0]
            dy = pos[1] - self._prev_pos[1]
            dyaw = _wrap_pi(human_yaw - self._prev_yaw)
            # Midpoint heading projects world displacement into body frame accurately during turns
            mid_yaw = _wrap_pi(self._prev_yaw + 0.5 * dyaw)
            cos_h, sin_h = math.cos(mid_yaw), math.sin(mid_yaw)
            vx_raw = (dx * cos_h + dy * sin_h) / dt
            vy_raw = (-dx * sin_h + dy * cos_h) / dt
            wz_raw = dyaw / dt

            lin_mag = math.hypot(vx_raw, vy_raw)
            if lin_mag > c.max_raw_lin_speed_m_s and lin_mag > 1e-9:
                s_clip = c.max_raw_lin_speed_m_s / lin_mag
                vx_raw *= s_clip
                vy_raw *= s_clip
            wz_raw = max(-c.max_raw_yaw_rate_rad_s, min(c.max_raw_yaw_rate_rad_s, wz_raw))

            alpha_v = 1.0 if c.vel_ema_tau_s <= 1e-6 else (1.0 - math.exp(-dt / c.vel_ema_tau_s))
            alpha_y = 1.0 if c.yaw_ema_tau_s <= 1e-6 else (1.0 - math.exp(-dt / c.yaw_ema_tau_s))
            self._vx_filt += alpha_v * (vx_raw - self._vx_filt)
            self._vy_filt += alpha_v * (vy_raw - self._vy_filt)
            self._wz_filt += alpha_y * (wz_raw - self._wz_filt)
            if self._human_yaw_unwrapped is None:
                self._human_yaw_unwrapped = human_yaw
            else:
                self._human_yaw_unwrapped += dyaw
            if self._human_yaw_filt is None:
                self._human_yaw_filt = self._human_yaw_unwrapped
            else:
                self._human_yaw_filt += alpha_y * (self._human_yaw_unwrapped - self._human_yaw_filt)
            self._prev_t = t_now
            self._prev_pos = pos
            self._prev_yaw = human_yaw

        # Linear velocity: scale -> soft deadband -> asymmetric limits
        vx_scaled = self._vx_filt * c.linear_scale
        vy_scaled = self._vy_filt * c.lateral_scale
        vx_cmd = _soft_deadband(vx_scaled, c.deadband_vx_m_s)
        vy_cmd = _soft_deadband(vy_scaled, c.deadband_vy_m_s)
        vx_cmd = max(-c.max_bwd_m_s, min(c.max_fwd_m_s, vx_cmd))
        vy_cmd = max(-c.max_lat_m_s, min(c.max_lat_m_s, vy_cmd))

        # Heading / angular velocity (continuous unwrapped tracking prevents +-180 deg reversal shock)
        human_yaw_use = self._human_yaw_filt if self._human_yaw_filt is not None else human_yaw
        yaw_err_deg = math.nan
        use_imu = c.heading_mode in ("auto", "imu_closed_loop") and robot_yaw is not None and self._robot_yaw_unwrapped is not None
        if use_imu:
            assert self._robot_yaw_unwrapped is not None
            if self._yaw_offset is None:
                self._yaw_offset = self._robot_yaw_unwrapped - human_yaw_use
            desired_robot_yaw = human_yaw_use + self._yaw_offset
            yaw_err = desired_robot_yaw - self._robot_yaw_unwrapped
            if abs(yaw_err) >= 2.0 * math.pi:
                k_rev = math.trunc(yaw_err / (2.0 * math.pi))
                self._yaw_offset -= k_rev * 2.0 * math.pi
                yaw_err -= k_rev * 2.0 * math.pi
            yaw_err_deg = math.degrees(yaw_err)
            err_after_db = _soft_deadband(yaw_err, math.radians(c.yaw_deadband_deg))
            wz_ff = _soft_deadband(self._wz_filt * c.yaw_rate_scale, c.deadband_wz_rad_s)
            wz_cmd = c.yaw_kp * err_after_db + c.yaw_ff_gain * wz_ff
            heading_source = "imu"
        elif c.heading_mode == "imu_closed_loop":
            wz_cmd = 0.0
            heading_source = "imu_missing"
        else:
            wz_cmd = _soft_deadband(self._wz_filt * c.yaw_rate_scale, c.deadband_wz_rad_s)
            heading_source = "rate"

        wz_cmd = max(-c.max_yaw_rad_s, min(c.max_yaw_rad_s, wz_cmd))
        return G1DecoupledVelCmd(
            vx_m_s=float(vx_cmd),
            vy_m_s=float(vy_cmd),
            wz_rad_s=float(wz_cmd),
            heading_source=heading_source,
            yaw_err_deg=yaw_err_deg,
            human_yaw_deg=math.degrees(_wrap_pi(human_yaw_use)),
            robot_yaw_deg=robot_yaw_deg,
            reason="ok",
        )


def resolve_arm_sdk_gains(cfg: dict, spec: RobotSpec) -> tuple[np.ndarray, np.ndarray]:
    """Build (kp, kd) vectors of length 17 matching `UPPER_BODY_INDICES` (joints 12..28)."""
    acfg = cfg["arm_sdk"]
    kp_full = np.zeros(spec.n, dtype=np.float64)
    kd_full = np.zeros(spec.n, dtype=np.float64)
    for grp, val in (acfg.get("kp_by_group") or {}).items():
        if grp not in spec.groups:
            raise ValueError(f"g1_decoupled.arm_sdk.kp_by_group: unknown group {grp!r}")
        kp_full[spec.group_indices(grp)] = float(val)
    for grp, val in (acfg.get("kd_by_group") or {}).items():
        if grp not in spec.groups:
            raise ValueError(f"g1_decoupled.arm_sdk.kd_by_group: unknown group {grp!r}")
        kd_full[spec.group_indices(grp)] = float(val)
    for jname, val in (acfg.get("per_joint_kp") or {}).items():
        kp_full[spec.index(jname)] = float(val)
    for jname, val in (acfg.get("per_joint_kd") or {}).items():
        kd_full[spec.index(jname)] = float(val)
    kp = kp_full[list(UPPER_BODY_INDICES)].copy()
    kd = kd_full[list(UPPER_BODY_INDICES)].copy()
    if not (np.all(np.isfinite(kp)) and np.all(np.isfinite(kd))) or np.any(kp < 0.0) or np.any(kd < 0.0):
        raise ValueError("arm_sdk gains must be finite and non-negative")
    return kp, kd


@dataclass(frozen=True)
class G1ArmSdkCommand:
    """Upper-body command for `rt/arm_sdk` (17 joints 12..28 + weight at index 29)."""

    joint_indices: tuple[int, ...]
    q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    weight: float
    weight_index: int = DEFAULT_WEIGHT_JOINT_INDEX


@dataclass(frozen=True)
class G1DecoupledOutput:
    phase: str
    vel_cmd: G1DecoupledVelCmd
    arm_cmd: G1ArmSdkCommand | None
    want_damp: bool
    ref_valid: bool
    ref_reason: str | None
    fault_reason: str | None


class G1DecoupledController:
    """50 Hz upper/lower decoupled state machine (transport-independent, Py3.10+ & Py3.11)."""

    def __init__(
        self,
        *,
        cfg: dict | None = None,
        spec: RobotSpec | None = None,
        t_start_s: float = 0.0,
        track_waist_yaw: bool | None = None,
        vel_overrides: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = load_decoupled_config() if cfg is None else cfg
        self.spec = load_robot_spec(self.cfg.get("robot_spec", "robot_g1_29dof")) if spec is None else spec
        if self.spec.n != N_JOINTS:
            raise ValueError(f"G1DecoupledController expects {N_JOINTS}-DoF spec, got {self.spec.n}")

        vdict = dict(self.cfg["velocity"])
        if vel_overrides:
            for k, v in vel_overrides.items():
                if v is not None:
                    vdict[k] = v
        self.vel_cfg = G1DecoupledVelConfig.from_dict(vdict)
        self.vel_tracker = G1DecoupledVelocityTracker(self.vel_cfg)

        acfg = self.cfg["arm_sdk"]
        self.weight_joint_index = int(acfg.get("weight_joint_index", DEFAULT_WEIGHT_JOINT_INDEX))
        self.track_waist_yaw = bool(acfg.get("track_waist_yaw", False)) if track_waist_yaw is None else bool(track_waist_yaw)
        self.waist_yaw_max_rad = max(0.0, float(acfg.get("waist_yaw_max_rad", 0.45)))
        self.arm_margin_rad = max(0.0, float(acfg.get("arm_limit_margin_rad", 0.06)))
        self.arm_ema_tau_s = max(0.0, float(acfg.get("arm_ema_tau_s", 0.06)))
        self.max_arm_speed_rad_s = max(0.1, float(acfg.get("max_arm_speed_rad_s", 2.0)))
        self.engage_blend_s = max(0.0, float(acfg.get("engage_blend_s", 1.5)))
        self.weight_engage_s = max(0.0, float(acfg.get("weight_engage_s", 1.0)))
        self.weight_release_s = max(0.0, float(acfg.get("weight_release_s", 1.5)))
        self.arm_kp, self.arm_kd = resolve_arm_sdk_gains(self.cfg, self.spec)

        # Safe lower/upper bounds for joints 12..28
        lo_all = self.spec.lower[list(UPPER_BODY_INDICES)].copy()
        hi_all = self.spec.upper[list(UPPER_BODY_INDICES)].copy()
        lo_m = lo_all + self.arm_margin_rad
        hi_m = hi_all - self.arm_margin_rad
        self._upper_lo = np.where(lo_m <= hi_m, lo_m, lo_all)
        self._upper_hi = np.where(lo_m <= hi_m, hi_m, hi_all)
        # Clamp waist_yaw conservatively and lock waist_roll / waist_pitch to 0.0
        wy_lim = min(self.waist_yaw_max_rad, float(abs(self._upper_lo[0])), float(abs(self._upper_hi[0])))
        self._upper_lo[0], self._upper_hi[0] = -wy_lim, wy_lim
        self._upper_lo[1], self._upper_hi[1] = 0.0, 0.0
        self._upper_lo[2], self._upper_hi[2] = 0.0, 0.0

        scfg = self.cfg["safety"]
        self.lowstate_stale_s = 1e-3 * float(scfg.get("lowstate_stale_ms", 150.0))
        self.lowstate_future_s = 1e-3 * float(scfg.get("lowstate_max_future_ms", 50.0))
        self.ref_stale_s = 1e-3 * float(scfg.get("reference_stale_ms", 150.0))
        self.ref_future_s = 1e-3 * float(scfg.get("reference_max_future_ms", 10.0))
        self.max_tilt_deg = float(scfg.get("max_tilt_deg", 35.0))
        temp = scfg.get("max_motor_temp_c", 75.0)
        self.max_motor_temp_c = None if temp is None else float(temp)
        self.check_motor_error = bool(scfg.get("check_motor_error", True))
        self.damping_combo = frozenset(scfg.get("damping_combo", ("L2", "B")))
        self.damp_on_hardware_fault = bool(scfg.get("damp_on_hardware_fault", True))

        self._lock = threading.Lock()
        self._phase = "WAIT_STATE"
        self._t_phase_s = float(t_start_s)
        self._fault_reason: str | None = None
        self._events: list[dict[str, Any]] = []
        self._engage_req = False
        self._disengage_req = False
        self._exit_after_release = False
        self._want_damp = False
        self._weight = 0.0
        self._release_weight0 = 0.0
        self._release_zero_frames = 0
        self._engage_q0: np.ndarray | None = None
        self._arm_filt: np.ndarray | None = None
        self._last_arm_q: np.ndarray | None = None
        self._last_tick_t: float | None = None
        self._n_ticks = 0
        self._n_track_ticks = 0
        self._engage_rejected: dict[str, int] = {}

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def fault_reason(self) -> str | None:
        return self._fault_reason

    @property
    def weight(self) -> float:
        return self._weight

    @property
    def events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)

    def _set_phase(self, phase: str, t_s: float, reason: str | None = None, extra: dict | None = None) -> None:
        if phase != self._phase:
            ev: dict[str, Any] = {"t_s": round(float(t_s), 4), "from": self._phase, "to": phase, "reason": reason}
            if extra:
                ev.update(extra)
            self._events.append(ev)
            self._phase = phase
            self._t_phase_s = float(t_s)

    def request_engage(self) -> None:
        with self._lock:
            self._engage_req = True

    def request_disengage(self) -> None:
        with self._lock:
            self._disengage_req = True

    def request_safe_stop(self, t_s: float) -> None:
        with self._lock:
            if self._phase in ("SAFE_STOP", "DAMPING"):
                return
            self._exit_after_release = True
            self.vel_tracker.reset()
            if self._phase in ("ENGAGING", "TRACK"):
                self._release_weight0 = self._weight
                self._set_phase("DISENGAGING", float(t_s), "operator_safe_stop")
            elif self._phase != "DISENGAGING":
                self._weight = 0.0
                self._set_phase("SAFE_STOP", float(t_s), "operator_safe_stop")

    def request_emergency_stop(self, reason: str, t_s: float, *, damp: bool = False) -> None:
        with self._lock:
            self.vel_tracker.reset()
            self._weight = 0.0
            self._fault_reason = str(reason)
            if damp:
                self._want_damp = True
                self._set_phase("DAMPING", float(t_s), str(reason))
            else:
                self._set_phase("SAFE_STOP", float(t_s), str(reason))

    def _check_state_fault(self, state: RobotState, t_s: float) -> str | None:
        t_rx = as_real(getattr(state, "t_rx_s", None))
        if t_rx is None or not math.isfinite(t_rx):
            return "lowstate_clock_invalid"
        age = t_s - t_rx
        if age < -self.lowstate_future_s:
            return "lowstate_clock_invalid"
        if age > self.lowstate_stale_s:
            return "lowstate_stale"
        q = np.asarray(state.q, dtype=np.float64)
        quat = np.asarray(state.quat_wxyz, dtype=np.float64)
        if q.shape != (N_JOINTS,) or not np.all(np.isfinite(q)) or quat.shape != (4,) or not np.all(np.isfinite(quat)):
            return "state_nonfinite"
        td = tilt_deg(quat)
        if not math.isfinite(td) or td > self.max_tilt_deg:
            return "tilt_exceeded"
        if self.check_motor_error and state.motor_error is not None:
            me = np.asarray(state.motor_error, dtype=np.float64)
            if me.shape != (N_JOINTS,) or not np.all(np.isfinite(me)) or np.any(me != 0.0):
                return "motor_driver_fault"
        if self.max_motor_temp_c is not None and state.motor_temp_c is not None:
            mt = np.asarray(state.motor_temp_c, dtype=np.float64)
            if mt.shape != (N_JOINTS,) or not np.all(np.isfinite(mt)):
                return "telemetry_nonfinite"
            if float(np.max(mt)) >= self.max_motor_temp_c:
                return "motor_overtemp"
        if self.damping_combo and self.damping_combo <= frozenset(state.buttons):
            return "remote_damping_combo"
        return None

    def _validate_reference(self, ref: RobotReference | None, t_s: float) -> tuple[bool, str | None]:
        if ref is None:
            return False, "no_reference"
        t_pub = as_real(getattr(ref, "t_host_publish_s", None))
        if t_pub is None or not math.isfinite(t_pub):
            return False, "not_published"
        age = t_s - t_pub
        if age > self.ref_stale_s:
            return False, "stale"
        if age < -self.ref_future_s:
            return False, "published_in_future"
        status = getattr(ref, "status", None)
        if status not in VALID_TRACKING_STATUS:
            return False, f"status_{status}"
        q_j = np.asarray(ref.joint_pos_rad, dtype=np.float64)
        r_pos = np.asarray(ref.root_pos_m, dtype=np.float64)
        r_quat = np.asarray(ref.root_quat_wxyz, dtype=np.float64)
        if (
            q_j.shape != (N_JOINTS,) or not np.all(np.isfinite(q_j))
            or r_pos.shape != (3,) or not np.all(np.isfinite(r_pos))
            or r_quat.shape != (4,) or not np.all(np.isfinite(r_quat))
            or abs(float(np.linalg.norm(r_quat)) - 1.0) > 1e-2
        ):
            return False, "malformed_or_nonfinite"
        return True, None

    def _extract_upper_target(self, ref: RobotReference) -> np.ndarray:
        raw = np.asarray(ref.joint_pos_rad, dtype=np.float64)[list(UPPER_BODY_INDICES)].copy()
        if not self.track_waist_yaw:
            raw[0] = 0.0
        raw[1] = 0.0  # waist_roll upright
        raw[2] = 0.0  # waist_pitch upright
        return np.clip(raw, self._upper_lo, self._upper_hi)

    def _make_arm_cmd(self, q_upper: np.ndarray, weight: float) -> G1ArmSdkCommand:
        return G1ArmSdkCommand(
            joint_indices=UPPER_BODY_INDICES,
            q=np.clip(q_upper, self._upper_lo, self._upper_hi),
            kp=self.arm_kp.copy(),
            kd=self.arm_kd.copy(),
            weight=float(np.clip(weight, 0.0, 1.0)),
            weight_index=self.weight_joint_index,
        )

    def step(self, state: RobotState | None, reference: RobotReference | None, t_s: float) -> G1DecoupledOutput:
        t_s = float(t_s)
        if not math.isfinite(t_s):
            raise ValueError("step time must be finite")
        with self._lock:
            self._n_ticks += 1
            dt = 0.02 if self._last_tick_t is None else max(1e-4, min(0.2, t_s - self._last_tick_t))
            self._last_tick_t = t_s

            ref_valid, ref_reason = self._validate_reference(reference, t_s)
            zero_vel = G1DecoupledVelocityTracker.zero_cmd(reason="standby")

            # Terminal phases
            if self._phase in ("SAFE_STOP", "DAMPING"):
                q_rel = self._last_arm_q if self._last_arm_q is not None else np.zeros(len(UPPER_BODY_INDICES))
                return G1DecoupledOutput(
                    phase=self._phase,
                    vel_cmd=zero_vel,
                    arm_cmd=self._make_arm_cmd(q_rel, 0.0),
                    want_damp=self._want_damp,
                    ref_valid=ref_valid,
                    ref_reason=ref_reason,
                    fault_reason=self._fault_reason,
                )

            # WAIT_STATE -> STANDBY
            if self._phase == "WAIT_STATE":
                if state is None:
                    return G1DecoupledOutput("WAIT_STATE", zero_vel, None, False, ref_valid, ref_reason, None)
                sf = self._check_state_fault(state, t_s)
                if sf in ("lowstate_stale", "lowstate_clock_invalid"):
                    return G1DecoupledOutput("WAIT_STATE", zero_vel, None, False, ref_valid, ref_reason, None)
                if sf is not None:
                    self._fault_reason = sf
                    self._want_damp = self.damp_on_hardware_fault or (sf == "remote_damping_combo")
                    self._set_phase("DAMPING", t_s, sf)
                    return G1DecoupledOutput("DAMPING", zero_vel, None, self._want_damp, ref_valid, ref_reason, sf)
                self._set_phase("STANDBY", t_s, "lowstate_ready")

            # Live hardware monitors in STANDBY / ENGAGING / TRACK / DISENGAGING
            if state is None:
                sf = "lowstate_stale"
            else:
                sf = self._check_state_fault(state, t_s)
            if sf is not None:
                self.vel_tracker.reset()
                self._weight = 0.0
                self._fault_reason = sf
                self._want_damp = self.damp_on_hardware_fault or (sf == "remote_damping_combo")
                q_rel = self._last_arm_q if self._last_arm_q is not None else (
                    np.zeros(len(UPPER_BODY_INDICES)) if state is None
                    else np.asarray(state.q, dtype=np.float64)[list(UPPER_BODY_INDICES)]
                )
                self._set_phase("DAMPING", t_s, sf)
                return G1DecoupledOutput(
                    phase="DAMPING",
                    vel_cmd=zero_vel,
                    arm_cmd=self._make_arm_cmd(q_rel, 0.0),
                    want_damp=self._want_damp,
                    ref_valid=ref_valid,
                    ref_reason=ref_reason,
                    fault_reason=sf,
                )

            assert state is not None
            q_meas_upper = np.asarray(state.q, dtype=np.float64)[list(UPPER_BODY_INDICES)].copy()

            # Operator engage / disengage handling
            if self._engage_req:
                self._engage_req = False
                if self._phase == "STANDBY":
                    if not ref_valid:
                        why = str(ref_reason or "invalid_reference")
                        self._engage_rejected[why] = self._engage_rejected.get(why, 0) + 1
                        self._events.append({"t_s": round(t_s, 4), "engage_rejected": why})
                    else:
                        self._engage_q0 = np.clip(q_meas_upper, self._upper_lo, self._upper_hi)
                        self._arm_filt = self._engage_q0.copy()
                        self._last_arm_q = self._engage_q0.copy()
                        self._weight = 0.0
                        self.vel_tracker.reset()
                        self._set_phase("ENGAGING", t_s, "operator_engage")

            if self._disengage_req:
                self._disengage_req = False
                if self._phase in ("ENGAGING", "TRACK"):
                    self.vel_tracker.reset()
                    self._release_weight0 = self._weight
                    self._set_phase("DISENGAGING", t_s, "operator_disengage")

            # Phase execution
            if self._phase == "STANDBY":
                self._weight = 0.0
                if self._release_zero_frames > 0:
                    self._release_zero_frames -= 1
                    q_hold = self._last_arm_q if self._last_arm_q is not None else q_meas_upper
                    return G1DecoupledOutput("STANDBY", zero_vel, self._make_arm_cmd(q_hold, 0.0), False, ref_valid, ref_reason, None)
                return G1DecoupledOutput("STANDBY", zero_vel, None, False, ref_valid, ref_reason, None)

            if self._phase == "DISENGAGING":
                elapsed = t_s - self._t_phase_s
                if self.weight_release_s <= 1e-6 or elapsed >= self.weight_release_s:
                    self._weight = 0.0
                    q_hold = self._last_arm_q if self._last_arm_q is not None else q_meas_upper
                    arm_out = self._make_arm_cmd(q_hold, 0.0)
                    if self._exit_after_release:
                        self._set_phase("SAFE_STOP", t_s, "arm_released")
                    else:
                        self._release_zero_frames = 2
                        self._set_phase("STANDBY", t_s, "arm_released")
                    return G1DecoupledOutput(self._phase, zero_vel, arm_out, False, ref_valid, ref_reason, None)
                s = cosine_smooth(elapsed / self.weight_release_s)
                self._weight = float(self._release_weight0 * (1.0 - s))
                q_hold = self._last_arm_q if self._last_arm_q is not None else q_meas_upper
                return G1DecoupledOutput(
                    "DISENGAGING", zero_vel, self._make_arm_cmd(q_hold, self._weight), False, ref_valid, ref_reason, None
                )

            # ENGAGING or TRACK: update filtered & slew-limited upper-body target
            if ref_valid and reference is not None:
                raw_upper = self._extract_upper_target(reference)
                if self._arm_filt is None:
                    self._arm_filt = raw_upper.copy()
                else:
                    alpha = 1.0 if self.arm_ema_tau_s <= 1e-6 else (1.0 - math.exp(-dt / self.arm_ema_tau_s))
                    self._arm_filt = self._arm_filt + alpha * (raw_upper - self._arm_filt)
                des_upper = self._arm_filt.copy()
            else:
                des_upper = self._last_arm_q.copy() if self._last_arm_q is not None else q_meas_upper

            if self._phase == "ENGAGING":
                elapsed = t_s - self._t_phase_s
                w_prog = 1.0 if self.weight_engage_s <= 1e-6 else min(1.0, elapsed / self.weight_engage_s)
                b_prog = 1.0 if self.engage_blend_s <= 1e-6 else min(1.0, elapsed / self.engage_blend_s)
                self._weight = float(cosine_smooth(w_prog))
                q0_arm = self._engage_q0 if self._engage_q0 is not None else q_meas_upper
                s_b = cosine_smooth(b_prog)
                target_q = (1.0 - s_b) * q0_arm + s_b * des_upper
                q_cmd = self._apply_arm_slew(target_q, dt)
                if w_prog >= 1.0 and b_prog >= 1.0:
                    self.vel_tracker.reset()
                    self._set_phase("TRACK", t_s, "engage_complete")
                return G1DecoupledOutput(
                    self._phase, zero_vel, self._make_arm_cmd(q_cmd, self._weight), False, ref_valid, ref_reason, None
                )

            # TRACK
            self._n_track_ticks += 1
            self._weight = 1.0
            q_cmd = self._apply_arm_slew(des_upper, dt)
            vel_cmd = self.vel_tracker.update(
                valid=ref_valid and reference is not None,
                root_pos_xy=None if reference is None else reference.root_pos_m[:2],
                root_quat_wxyz=None if reference is None else reference.root_quat_wxyz,
                t_capture_s=math.nan if reference is None else float(reference.t_capture_s),
                robot_quat_wxyz=state.quat_wxyz,
            )
            return G1DecoupledOutput(
                "TRACK", vel_cmd, self._make_arm_cmd(q_cmd, self._weight), False, ref_valid, ref_reason, None
            )

    def _apply_arm_slew(self, target_q: np.ndarray, dt: float) -> np.ndarray:
        clamped = np.clip(target_q, self._upper_lo, self._upper_hi)
        if self._last_arm_q is None:
            self._last_arm_q = clamped.copy()
            return clamped
        max_step = self.max_arm_speed_rad_s * dt
        delta = np.clip(clamped - self._last_arm_q, -max_step, max_step)
        out = np.clip(self._last_arm_q + delta, self._upper_lo, self._upper_hi)
        self._last_arm_q = out.copy()
        return out

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "phase": self._phase,
                "fault_reason": self._fault_reason,
                "want_damp": bool(self._want_damp),
                "weight": round(float(self._weight), 4),
                "n_ticks": int(self._n_ticks),
                "n_track_ticks": int(self._n_track_ticks),
                "track_waist_yaw": bool(self.track_waist_yaw),
                "heading_mode": self.vel_cfg.heading_mode,
                "engage_rejected": dict(self._engage_rejected),
                "events": list(self._events),
            }
