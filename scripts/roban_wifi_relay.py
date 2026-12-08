#!/usr/bin/env python3
"""Self-contained onboard Wi-Fi UDP -> local CycloneDDS relay for Leju Roban S17 (`heft_pico`).

Designed to run directly on the Roban 2.2 (RK3588 / aarch64) onboard computer with ZERO repo checkout
and ZERO external packages beyond Python 3.10 stdlib + Roban's preinstalled `cyclonedds`:
  - Preserves Roban's stock `/etc/cyclonedds/cyclonedds_shm.xml` (internal `lan1` 192.168.26.1 +
    iceoryx shared memory) untouched — no root edits, no service restarts, and zero risk of domain-0
    cross-talk between multiple Roban units on the same Wi-Fi subnet.
  - Receives 552-byte atomic CRC-32 UDP datagrams (`G1TREFUD`, `payload="roban_s17"`, 61 `<f8`) sent
    over Wi-Fi from the workstation (`run_vision --route roban --bus udp://<robot_ip>:28766` or
    `run_roban_heft_bridge --udp-to <robot_ip>:28766`).
  - Maps workstation `CLOCK_MONOTONIC` timestamps onto the robot's `CLOCK_MONOTONIC` using a sliding
    lower-envelope skew/delay estimator (`OneWayClockMapper`), enforces competing-publisher conflict
    lockout and strict staleness guarding (`--max-age-ms`, default 100 ms), converts 21-DoF Roban SDK
    order to HEFT wire order with `waist_yaw_joint` sign `-1.0`, and publishes
    `leju::msgs::HeftReference` onto local CycloneDDS (`/rt/pico/heft_reference`, `schema_version=1`,
    `robot_version="roban_s17"`).

Contract
--------
Inputs:
  552-byte little-endian UDP datagrams (`G1TREFUD` v1, payload layout `2001`, 61 float64) on
  `--bind`:`--port` (default `0.0.0.0:28766`, bus tag `g1_teleop_reference_roban_s17`).
Outputs:
  Local CycloneDDS `leju::msgs::HeftReference` samples on `--topic` (default `/rt/pico/heft_reference`)
  at `--rate-hz` (default 50 Hz), using stock `file:///etc/cyclonedds/cyclonedds_shm.xml`.
Units & Coordinate Frames:
  Metres, radians, rad/s, seconds; world frame W (+X fwd, +Y left, +Z up); root quaternion [w, x, y, z].
  HEFT joint order (`waist_yaw, leg_l1..l6, leg_r1..r6, zarm_l1..l4, zarm_r1..r4`) with
  `waist_yaw_joint` negated (`-1.0`), verified against `Lejulab_ARM` `config_heft.yaml`.
Time Base:
  - `header_sec` / `header_nanosec`: robot UNIX wall-clock (`time.time()`).
  - `capture_timestamp_ms`: int64 ms from payload `t_capture_s` (or wall clock if non-finite).
  - Freshness check uses robot `time.monotonic()` against lower-envelope mapped sender publish time.
Failure Behavior (Fail-Closed):
  - Malformed / wrong-layout / wrong-bus / bad-CRC / duplicate / out-of-order datagrams are dropped
    and counted without raising.
  - Competing senders (>= 2 distinct `sender_epoch`s within `--owner-lease-s`) lock out reference
    updates and immediately emit `valid=False` with zero velocities.
  - Missing, calibrating, non-trackable, stale (`age > max_age_ms`), or future (`age < -5 ms`)
    references NEVER inject new motion: the relay emits `valid=False` with zero velocities so
    `leju-rl-controller`'s `LiveHeftReferenceProvider` holds safely and falls back to `amp`.
  - Ctrl-C / SIGTERM emits explicit `valid=False` stop frames before exiting.
Safety Notice:
  - This relay ONLY forwards kinematic references; it never enables motors or switches controllers.
  - Real-robot execution requires the onboard `Lejulab_ARM` stack (`launch_real.sh`), gantry
    protection, hardware e-stop, and explicit joystick switching to `heft_pico` (and back to `amp`).
Verification:
  - `g1_teleop/tests/test_roban_heft_bridge.py` (wire interop, waist sign, clock mapper, stall/conflict
    fail-closed tests).
  - Live Wi-Fi -> onboard relay -> local SHM CycloneDDS `--monitor` test on a non-control topic
    (e.g. `--topic /rt/test/heft_wifi_verify`).
"""
from __future__ import annotations

import argparse
from collections import deque
import ctypes
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
import zlib
from typing import Any, Callable

# ---- Wire protocol constants (pinned to g1_teleop/bus/udp_bus.py & g1_teleop/contracts/roban.py) ----
UDP_FRAME_MAGIC = b"G1TREFUD"
UDP_LAYOUT_VERSION = 1
ROBAN_REFERENCE_LAYOUT_VERSION = 2001
ROBAN_REFERENCE_PACKED_SIZE = 61
N_ROBAN_JOINTS = 21
DEFAULT_ROBAN_BUS_NAME = "g1_teleop_reference_roban_s17"
DEFAULT_ROBAN_UDP_PORT = 28766

UDP_FRAME_HEADER = struct.Struct("<8sIIIIQ16s16s")  # 64 bytes
UDP_PAYLOAD_STRUCT = struct.Struct(f"<{ROBAN_REFERENCE_PACKED_SIZE}d")  # 488 bytes
ROBAN_UDP_FRAME_SIZE = UDP_FRAME_HEADER.size + UDP_PAYLOAD_STRUCT.size  # 552 bytes

HEFT_REFERENCE_TOPIC = "/rt/pico/heft_reference"
ARM_TRAJECTORY_TOPIC = "/rt/arm_trajectory"
CMD_VEL_TOPIC = "/rt/cmd_vel"
IMU_STATE_TOPIC = "/rt/imu_state"
HEFT_SCHEMA_VERSION = 1
ROBAN_S17_ROBOT_VERSION = "roban_s17"
N_ARM_JOINTS = 8
AMP_VELOCITY_DEADZONE = 0.01  # Pinned to Lejulab_ARM input_source.h VelocityDeadzone

# DDS-RPC service names & enums pinned to Lejulab_ARM installed/include/lejusdk-vr/data_types.h
SVC_GET_RUNTIME_STATE = "ControllerService/GetRuntimeState"
SVC_GET_CONTROLLER_STATE = "ControllerService/GetControllerState"
SVC_START_RUNTIME = "ControllerService/StartRuntime"

LIFECYCLE_WAITING_FOR_READY = 0
LIFECYCLE_WAITING_FOR_START = 1
LIFECYCLE_RUNNING = 2
LIFECYCLE_EXITING = 3
LIFECYCLE_STATE_NAMES = {
    LIFECYCLE_WAITING_FOR_READY: "WaitingForReady",
    LIFECYCLE_WAITING_FOR_START: "WaitingForStart",
    LIFECYCLE_RUNNING: "Running",
    LIFECYCLE_EXITING: "Exiting",
}

HARDWARE_UNKNOWN = 0
HARDWARE_INITIALIZING = 1
HARDWARE_READY_OK = 2
HARDWARE_ERROR = 3
HARDWARE_STOPPED = 4
HARDWARE_STATE_NAMES = {
    HARDWARE_UNKNOWN: "Unknown",
    HARDWARE_INITIALIZING: "Initializing",
    HARDWARE_READY_OK: "ReadyOk",
    HARDWARE_ERROR: "Error",
    HARDWARE_STOPPED: "Stopped",
}

CONTROL_MODE_NAMES = {
    0: "KeepPose",
    1: "Auto",
    2: "External",
}

# Roban S17 (biped_s17.xml) hard limits for [zarm_l1..4, zarm_r1..4] (rad)
ARM_LIMITS_LOWER = (-3.14159, -0.52, -1.5708, -2.26893, -3.14159, -3.3161, -1.5708, -2.26893)
ARM_LIMITS_UPPER = (2.0944, 3.316, 1.5708, 0.08726, 2.0944, 0.52, 1.5708, 0.08726)
ARM_SOFT_MARGIN_RAD = 0.05

# Payload float64 indices matching g1_teleop/contracts/roban.py:_ROBAN_REF_FIELDS
_IDX_LAYOUT = 0
_IDX_SEQ = 1
_IDX_T_CAPTURE = 2
_IDX_T_HOST_PUB = 3
_IDX_STATUS = 4
_IDX_SOURCE = 5
_SLICE_ROOT_POS = slice(6, 9)
_SLICE_ROOT_QUAT = slice(9, 13)
_SLICE_Q_SDK = slice(13, 34)
_SLICE_ROOT_LIN_VEL = slice(34, 37)
_SLICE_ROOT_ANG_VEL = slice(37, 40)
_SLICE_QD_SDK = slice(40, 61)

# Exact status/source codes pinned to g1_teleop/contracts/messages.py
STATUS_NO_VALID_REF = 0
STATUS_CALIBRATING = 1
STATUS_TRACKING = 2
STATUS_RECOVERING = 3
STATUS_HOLD = 4
STATUS_RETURNING_TO_STANCE = 5
STATUS_STANCE = 6
TRACKABLE_STATUS_CODES = (STATUS_TRACKING, STATUS_RECOVERING)
VALID_STATUS_CODES = (
    STATUS_NO_VALID_REF,
    STATUS_CALIBRATING,
    STATUS_TRACKING,
    STATUS_RECOVERING,
    STATUS_HOLD,
    STATUS_RETURNING_TO_STANCE,
    STATUS_STANCE,
)
VALID_SOURCE_CODES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

# SDK order: leg_l1..6 [0..5], leg_r1..6 [6..11], waist_yaw [12], zarm_l1..4 [13..16], zarm_r1..4 [17..20]
# HEFT order: waist_yaw [0], leg_l1..6 [1..6], leg_r1..6 [7..12], zarm_l1..4 [13..16], zarm_r1..4 [17..20]
SDK_TO_HEFT_IDX = (12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20)
HEFT_JOINT_SIGN = (-1.0,) + (1.0,) * (N_ROBAN_JOINTS - 1)

_NEUTRAL_ROOT_POS = (0.0, 0.0, 0.75)
_NEUTRAL_ROOT_QUAT = (1.0, 0.0, 0.0, 0.0)
_NEUTRAL_Q = (0.0,) * N_ROBAN_JOINTS
_ZERO_QD = (0.0,) * N_ROBAN_JOINTS

# Agile continuity / post-gap jump-slew defaults for HEFT 50 Hz live streaming (Dec 7 post-mortem):
#   - Normal continuous tracking limits stay above 99.5%+ of healthy human turns (zero drag on normal motion).
#   - Post-invalid resume limits bound per-tick step (using nominal 1/rate_hz, NEVER gap duration) so a 340 ms
#     blackout + 60 deg yaw jump catches up smoothly in ~0.25 s instead of injecting a 57 deg step across
#     LiveHeftReferenceProvider's time-gap buffer.
DEFAULT_HEFT_MAX_ROOT_ROT_RAD_S = 5.5
DEFAULT_HEFT_RESUME_ROOT_ROT_RAD_S = 4.2
DEFAULT_HEFT_MAX_ROOT_POS_M_S = 2.5
DEFAULT_HEFT_RESUME_ROOT_POS_M_S = 2.0
DEFAULT_HEFT_MAX_JOINT_VEL_RAD_S = 8.0
DEFAULT_HEFT_RESUME_JOINT_VEL_RAD_S = 6.5


def bus_id_bytes(name: str) -> bytes:
    """BLAKE2s-128 tag matching `g1_teleop.bus.udp_bus.bus_id_bytes`."""
    clean = str(name).strip()
    if not clean:
        raise ValueError("bus name must be non-empty")
    return hashlib.blake2s(clean.encode("ascii"), digest_size=16).digest()


def _canonical_unit_quat_wxyz(quat: tuple[float, ...]) -> tuple[float, float, float, float]:
    if len(quat) != 4 or not all(math.isfinite(x) for x in quat):
        raise ValueError("non-finite root_quat")
    n = math.sqrt(quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3])
    if n < 1e-6:
        raise ValueError("near-zero root_quat")
    w, x, y, z = quat[0] / n, quat[1] / n, quat[2] / n, quat[3] / n
    flip = False
    if w < -1e-12:
        flip = True
    elif abs(w) <= 1e-12:
        for c in (x, y, z):
            if abs(c) > 1e-12:
                flip = c < 0.0
                break
    if flip:
        return (-w, -x, -y, -z)
    return (w, x, y, z)


def _quat_slerp_step(
    q0: list[float] | tuple[float, ...],
    q1: list[float] | tuple[float, ...],
    max_angle_rad: float,
) -> tuple[list[float], float, bool]:
    """Shortest-arc SLERP from unit wxyz `q0` towards `q1` capped at `max_angle_rad`.

    Returns `(q_out_list, full_geodesic_angle_rad, clamped)`. Pure stdlib math.
    """
    w0, x0, y0, z0 = _canonical_unit_quat_wxyz(tuple(q0))
    w1, x1, y1, z1 = _canonical_unit_quat_wxyz(tuple(q1))
    dot = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
    if dot < 0.0:
        w1, x1, y1, z1 = -w1, -x1, -y1, -z1
        dot = -dot
    dot = max(-1.0, min(1.0, dot))
    half_theta = math.acos(dot)
    angle = 2.0 * half_theta
    if max_angle_rad <= 0.0 or angle <= max_angle_rad + 1e-12:
        return list(_canonical_unit_quat_wxyz((w1, x1, y1, z1))), angle, False
    t = max(0.0, min(1.0, max_angle_rad / angle))
    sin_h = math.sin(half_theta)
    if sin_h < 1e-8:
        a = 1.0 - t
        b = t
    else:
        a = math.sin((1.0 - t) * half_theta) / sin_h
        b = math.sin(t * half_theta) / sin_h
    out = _canonical_unit_quat_wxyz((a * w0 + b * w1, a * x0 + b * x1, a * y0 + b * y1, a * z0 + b * z1))
    return list(out), angle, True


def sdk_to_heft_q_qd(
    q_sdk: tuple[float, ...],
    qd_sdk: tuple[float, ...],
) -> tuple[list[float], list[float]]:
    """Reorder 21-DoF Roban S17 SDK joint vectors to HEFT order and apply `waist_yaw_joint` sign `-1.0`."""
    if len(q_sdk) != N_ROBAN_JOINTS or len(qd_sdk) != N_ROBAN_JOINTS:
        raise ValueError("expected 21-DoF joint arrays")
    if not (all(math.isfinite(v) for v in q_sdk) and all(math.isfinite(v) for v in qd_sdk)):
        raise ValueError("non-finite joint values")
    q_heft = [q_sdk[SDK_TO_HEFT_IDX[i]] * HEFT_JOINT_SIGN[i] for i in range(N_ROBAN_JOINTS)]
    qd_heft = [qd_sdk[SDK_TO_HEFT_IDX[i]] * HEFT_JOINT_SIGN[i] for i in range(N_ROBAN_JOINTS)]
    return q_heft, qd_heft


def extract_safe_arm_q(q_heft: list[float] | tuple[float, ...], *, margin_rad: float = ARM_SOFT_MARGIN_RAD) -> list[float]:
    """Extract 8-DoF `[zarm_l1..4, zarm_r1..4]` (rad, all direction +1) clamped inside Roban S17 safe limits."""
    if len(q_heft) != N_ROBAN_JOINTS:
        raise ValueError(f"expected {N_ROBAN_JOINTS}-DoF HEFT vector, got {len(q_heft)}")
    m = max(0.0, float(margin_rad))
    out: list[float] = []
    for i in range(N_ARM_JOINTS):
        v = float(q_heft[13 + i])
        if not math.isfinite(v):
            raise ValueError(f"non-finite arm joint angle at index {i}")
        lo = ARM_LIMITS_LOWER[i] + m
        hi = ARM_LIMITS_UPPER[i] - m
        if lo > hi:
            lo, hi = ARM_LIMITS_LOWER[i], ARM_LIMITS_UPPER[i]
        out.append(max(lo, min(hi, v)))
    return out


# ---- Pure-Python upper/lower decoupled lower-body velocity & heading tracker (AMP /rt/cmd_vel + /rt/imu_state) ----
def _wrap_pi(angle_rad: float) -> float:
    """Wrap angle in radians to (-pi, pi]."""
    a = (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if a <= -math.pi else a


def _yaw_from_quat_wxyz(quat: tuple[float, ...] | list[float] | None) -> float | None:
    """Extract world-frame ZYX yaw (rad, CCW positive about +Z) from [w, x, y, z] unit quaternion.

    Returns None when non-finite, near-zero norm, or pitched nearly vertical (horizontal forward projection < 0.2).
    """
    if quat is None or len(quat) != 4:
        return None
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    if not (math.isfinite(w) and math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-6:
        return None
    w, x, y, z = w / n, x / n, y / n, z / n
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (w * z + x * y)
    if math.hypot(fx, fy) < 0.2:
        return None
    return math.atan2(fy, fx)


def _soft_deadband(val: float, deadband: float) -> float:
    """Continuous deadband: 0 inside [-deadband, +deadband], linear slope outside."""
    db = max(0.0, float(deadband))
    v = float(val)
    if abs(v) <= db:
        return 0.0
    return math.copysign(abs(v) - db, v)


@dataclass(frozen=True)
class DecoupledVelConfig:
    """Configuration for Roban S17 AMP lower-body velocity & heading tracking (`--mode decoupled`).

    Units & Frames:
      - Human root_pos / root_quat: metres, unit [w, x, y, z] in world W (+X fwd, +Y left, +Z up).
        KeypointIKRetargeter already scales root_pos by robot_leg_length / human_leg_length (~0.55x for Roban S17).
      - Desired body velocity `(vx_m_s, vy_m_s, wz_rad_s)`: robot body frame (+X fwd, +Y left, +Z CCW).
      - Wire command `(wire_x, wire_y, wire_z)`: normalized [-1, 1] for `leju::msgs::VelocityCmd` (`/rt/cmd_vel`),
        matching Lejulab_ARM `ExternalInterface::onVelocityCmd` + `GenericRLController` (`config_amp.yaml`):
          * `amp_linear_x_direct=True`: `linear_x` is passed directly in m/s (plus +0.10 m/s external_arm_linear_x_boost
            inside AMP when arm=External and linear_x > 0).
          * `linear_y` is multiplied by `amp_linear_y_scale` (0.4 m/s) inside AMP.
          * `angular_z` is multiplied by `amp_angular_z_scale` (1.2 rad/s) inside AMP.
    """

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
    deadband_vy_m_s: float = 0.14
    deadband_wz_rad_s: float = 0.18
    max_fwd_m_s: float = 0.55
    max_bwd_m_s: float = 0.35
    max_lat_m_s: float = 0.30
    max_yaw_rad_s: float = 0.80
    max_raw_lin_speed_m_s: float = 2.0
    max_raw_yaw_rate_rad_s: float = 4.0
    max_step_dt_s: float = 0.15
    imu_stale_s: float = 0.5
    lateral_suppress_vx_m_s: float = 0.15
    lateral_suppress_wz_rad_s: float = 0.25
    amp_linear_x_direct: bool = True
    amp_linear_x_scale: float = 0.75
    amp_linear_y_scale: float = 0.4
    amp_angular_z_scale: float = 1.2

    def __post_init__(self) -> None:
        if self.heading_mode not in ("auto", "imu_closed_loop", "yaw_rate"):
            raise ValueError(f"heading_mode must be 'auto', 'imu_closed_loop', or 'yaw_rate', got {self.heading_mode!r}")
        for name in (
            "linear_scale", "lateral_scale", "yaw_rate_scale", "yaw_kp", "yaw_ff_gain",
            "yaw_deadband_deg", "vel_ema_tau_s", "yaw_ema_tau_s",
            "deadband_vx_m_s", "deadband_vy_m_s", "deadband_wz_rad_s",
            "max_fwd_m_s", "max_bwd_m_s", "max_lat_m_s", "max_yaw_rad_s",
            "max_raw_lin_speed_m_s", "max_raw_yaw_rate_rad_s", "max_step_dt_s", "imu_stale_s",
            "lateral_suppress_vx_m_s", "lateral_suppress_wz_rad_s",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite >= 0, got {val}")
        for name in ("amp_linear_x_scale", "amp_linear_y_scale", "amp_angular_z_scale", "max_step_dt_s", "imu_stale_s"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite > 0, got {val}")


@dataclass(frozen=True)
class DecoupledVelCmd:
    """Output of one `DecoupledVelocityTracker.update` tick (physical m/s & rad/s + AMP wire [-1, 1])."""

    vx_m_s: float
    vy_m_s: float
    wz_rad_s: float
    wire_x: float
    wire_y: float
    wire_z: float
    heading_source: str  # "imu" | "rate" | "imu_missing" | "idle"
    yaw_err_deg: float
    human_yaw_deg: float
    robot_yaw_deg: float
    reason: str


class DecoupledVelocityTracker:
    """Causal, fail-closed human-root -> Roban AMP `/rt/cmd_vel` velocity & heading controller.

    Inputs:
      `HeftOutFrame` (`valid`, `calibration_epoch`, `root_pos`, `root_quat`), `t_capture_s` (s), and optional
      onboard robot IMU quaternion (`imu_quat_wxyz`, `imu_age_s`) from `/rt/imu_state`.
    Outputs:
      `DecoupledVelCmd` with physical `(vx_m_s, vy_m_s, wz_rad_s)` and AMP wire `(wire_x, wire_y, wire_z)` in [-1, 1].
    Failure Behavior (Fail-Closed):
      - Invalid/stale/non-finite references or degenerate yaw immediately reset velocity differentiators and emit
        exact zeros `(0.0, 0.0, 0.0)`.
      - Recovery after a dropout or `calibration_epoch` change never produces a velocity spike (first valid frame
        re-seeds position/yaw and outputs zero).
      - When `heading_mode == "auto"` and `/rt/imu_state` is absent or stale (> `imu_stale_s`), falls back cleanly
        to filtered open-loop yaw-rate tracking; when `heading_mode == "imu_closed_loop"` and IMU is missing, commands
        zero yaw rate.
    """

    def __init__(self, cfg: DecoupledVelConfig | None = None) -> None:
        self.cfg = DecoupledVelConfig() if cfg is None else cfg
        self.reset()

    def reset(self) -> None:
        """Clear differentiators, EMA filters, and initial heading alignment (call on engage/pause/stop)."""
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
        self._last_epoch: int | None = None

    def _clear_motion(self) -> None:
        self._prev_t = None
        self._prev_pos = None
        self._prev_yaw = None
        self._vx_filt = 0.0
        self._vy_filt = 0.0
        self._wz_filt = 0.0

    def _zero_cmd(
        self,
        *,
        heading_source: str = "idle",
        human_yaw_deg: float = math.nan,
        robot_yaw_deg: float = math.nan,
        reason: str = "idle",
    ) -> DecoupledVelCmd:
        return DecoupledVelCmd(
            vx_m_s=0.0,
            vy_m_s=0.0,
            wz_rad_s=0.0,
            wire_x=0.0,
            wire_y=0.0,
            wire_z=0.0,
            heading_source=heading_source,
            yaw_err_deg=math.nan,
            human_yaw_deg=human_yaw_deg,
            robot_yaw_deg=robot_yaw_deg,
            reason=reason,
        )

    def _to_wire(self, vx: float, vy: float, wz: float) -> tuple[float, float, float]:
        c = self.cfg
        wx = vx if c.amp_linear_x_direct else (vx / c.amp_linear_x_scale)
        wy = vy / c.amp_linear_y_scale
        wz_w = wz / c.amp_angular_z_scale
        wx = max(-1.0, min(1.0, wx))
        wy = max(-1.0, min(1.0, wy))
        wz_w = max(-1.0, min(1.0, wz_w))
        if abs(wx) < AMP_VELOCITY_DEADZONE:
            wx = 0.0
        if abs(wy) < AMP_VELOCITY_DEADZONE:
            wy = 0.0
        if abs(wz_w) < AMP_VELOCITY_DEADZONE:
            wz_w = 0.0
        return wx, wy, wz_w

    def update(
        self,
        frame: "HeftOutFrame",
        *,
        t_capture_s: float,
        imu_quat_wxyz: tuple[float, ...] | list[float] | None = None,
        imu_age_s: float = math.inf,
    ) -> DecoupledVelCmd:
        c = self.cfg
        imu_fresh = (
            imu_quat_wxyz is not None
            and math.isfinite(imu_age_s)
            and 0.0 <= float(imu_age_s) <= c.imu_stale_s
        )
        robot_yaw = _yaw_from_quat_wxyz(imu_quat_wxyz) if imu_fresh else None
        robot_yaw_deg = math.degrees(robot_yaw) if robot_yaw is not None else math.nan
        if robot_yaw is not None:
            if self._robot_yaw_unwrapped is None or self._robot_yaw_prev is None:
                self._robot_yaw_unwrapped = robot_yaw
            else:
                self._robot_yaw_unwrapped += _wrap_pi(robot_yaw - self._robot_yaw_prev)
            self._robot_yaw_prev = robot_yaw

        if not frame.valid:
            if self._last_epoch is not None and frame.calibration_epoch != self._last_epoch:
                self.reset()
            else:
                self._clear_motion()
            return self._zero_cmd(heading_source="idle", robot_yaw_deg=robot_yaw_deg, reason="invalid_frame")

        if self._last_epoch is not None and frame.calibration_epoch != self._last_epoch:
            self.reset()
            if robot_yaw is not None:
                self._robot_yaw_unwrapped = robot_yaw
                self._robot_yaw_prev = robot_yaw
        self._last_epoch = int(frame.calibration_epoch)

        if not math.isfinite(t_capture_s):
            self._clear_motion()
            return self._zero_cmd(heading_source="idle", robot_yaw_deg=robot_yaw_deg, reason="nonfinite_time")
        if len(frame.root_pos) < 2 or not (math.isfinite(frame.root_pos[0]) and math.isfinite(frame.root_pos[1])):
            self._clear_motion()
            return self._zero_cmd(heading_source="idle", robot_yaw_deg=robot_yaw_deg, reason="nonfinite_pos")
        human_yaw = _yaw_from_quat_wxyz(frame.root_quat)
        if human_yaw is None:
            self._clear_motion()
            return self._zero_cmd(heading_source="idle", robot_yaw_deg=robot_yaw_deg, reason="degenerate_human_yaw")

        pos = (float(frame.root_pos[0]), float(frame.root_pos[1]))
        t_now = float(t_capture_s)

        if self._prev_t is not None and t_now < self._prev_t - 1e-6:
            # Capture time jumped backwards (restarted upstream stream) -> full reset
            self.reset()
            self._last_epoch = int(frame.calibration_epoch)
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
            self._vx_filt = 0.0
            self._vy_filt = 0.0
            self._wz_filt = 0.0
            if self._robot_yaw_unwrapped is not None and self._yaw_offset is None:
                self._yaw_offset = self._human_yaw_filt - self._robot_yaw_unwrapped
            return self._zero_cmd(
                heading_source=("imu" if robot_yaw is not None and c.heading_mode != "yaw_rate" else "rate"),
                human_yaw_deg=math.degrees(human_yaw),
                robot_yaw_deg=robot_yaw_deg,
                reason="seed",
            )

        dt = t_now - self._prev_t
        if dt > c.max_step_dt_s:
            # Gap too wide -> re-seed cleanly with zero velocity spike while preserving heading continuity
            self._prev_t = t_now
            self._prev_pos = pos
            self._prev_yaw = human_yaw
            if self._human_yaw_filt is None:
                self._human_yaw_unwrapped = human_yaw
                self._human_yaw_filt = human_yaw
            else:
                self._human_yaw_unwrapped = self._human_yaw_filt + _wrap_pi(human_yaw - self._human_yaw_filt)
                self._human_yaw_filt = self._human_yaw_unwrapped
            self._vx_filt = 0.0
            self._vy_filt = 0.0
            self._wz_filt = 0.0
            return self._zero_cmd(
                heading_source=("imu" if robot_yaw is not None and c.heading_mode != "yaw_rate" else "rate"),
                human_yaw_deg=math.degrees(human_yaw),
                robot_yaw_deg=robot_yaw_deg,
                reason="gap_reseed",
            )

        if dt > 1e-4:
            vx_w = (pos[0] - self._prev_pos[0]) / dt
            vy_w = (pos[1] - self._prev_pos[1]) / dt
            spd = math.hypot(vx_w, vy_w)
            if spd > c.max_raw_lin_speed_m_s and spd > 1e-9:
                sc = c.max_raw_lin_speed_m_s / spd
                vx_w *= sc
                vy_w *= sc
            dyaw = _wrap_pi(human_yaw - self._prev_yaw)
            psi_mid = _wrap_pi(self._prev_yaw + 0.5 * dyaw)
            cos_p, sin_p = math.cos(psi_mid), math.sin(psi_mid)
            v_fwd_raw = cos_p * vx_w + sin_p * vy_w
            v_lat_raw = -sin_p * vx_w + cos_p * vy_w
            wz_raw = max(-c.max_raw_yaw_rate_rad_s, min(c.max_raw_yaw_rate_rad_s, dyaw / dt))

            alpha_v = 1.0 - math.exp(-dt / c.vel_ema_tau_s) if c.vel_ema_tau_s > 0.0 else 1.0
            alpha_y = 1.0 - math.exp(-dt / c.yaw_ema_tau_s) if c.yaw_ema_tau_s > 0.0 else 1.0
            self._vx_filt += alpha_v * (v_fwd_raw - self._vx_filt)
            self._vy_filt += alpha_v * (v_lat_raw - self._vy_filt)
            self._wz_filt += alpha_v * (wz_raw - self._wz_filt)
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

        assert self._human_yaw_filt is not None
        vx = _soft_deadband(self._vx_filt, c.deadband_vx_m_s) * c.linear_scale
        vy = _soft_deadband(self._vy_filt, c.deadband_vy_m_s) * c.lateral_scale
        vx = max(-c.max_bwd_m_s, min(c.max_fwd_m_s, vx))
        vy = max(-c.max_lat_m_s, min(c.max_lat_m_s, vy))

        yaw_err_deg = math.nan
        if c.heading_mode == "yaw_rate":
            wz = _soft_deadband(self._wz_filt, c.deadband_wz_rad_s) * c.yaw_rate_scale
            wz = max(-c.max_yaw_rad_s, min(c.max_yaw_rad_s, wz))
            heading_source = "rate"
        elif robot_yaw is not None and self._robot_yaw_unwrapped is not None:
            if self._yaw_offset is None:
                self._yaw_offset = self._human_yaw_filt - self._robot_yaw_unwrapped
            target_robot_yaw = self._human_yaw_filt - self._yaw_offset
            yaw_err = target_robot_yaw - self._robot_yaw_unwrapped
            # Fold complete >=360 deg revolutions without reversing direction across +-180 deg.
            if abs(yaw_err) >= 2.0 * math.pi:
                k_rev = math.trunc(yaw_err / (2.0 * math.pi))
                self._yaw_offset += k_rev * 2.0 * math.pi
                yaw_err -= k_rev * 2.0 * math.pi
            yaw_err_deg = math.degrees(yaw_err)
            err_db = _soft_deadband(yaw_err, math.radians(c.yaw_deadband_deg))
            wz_ff = _soft_deadband(self._wz_filt, c.deadband_wz_rad_s) * c.yaw_ff_gain
            wz = max(-c.max_yaw_rad_s, min(c.max_yaw_rad_s, c.yaw_kp * err_db + wz_ff))
            heading_source = "imu"
        elif c.heading_mode == "imu_closed_loop":
            wz = 0.0
            heading_source = "imu_missing"
        else:
            # heading_mode == "auto" fallback when IMU is absent/stale
            wz = _soft_deadband(self._wz_filt, c.deadband_wz_rad_s) * c.yaw_rate_scale
            wz = max(-c.max_yaw_rad_s, min(c.max_yaw_rad_s, wz))
            heading_source = "rate"

        # Prevent small lateral sway during forward walking or turning from triggering AMP's off_cmdx_after_lateral.
        if (c.lateral_suppress_vx_m_s > 0.0 and abs(vx) > c.lateral_suppress_vx_m_s) or (
            c.lateral_suppress_wz_rad_s > 0.0 and abs(wz) > c.lateral_suppress_wz_rad_s
        ):
            vy = 0.0

        wire_x, wire_y, wire_z = self._to_wire(vx, vy, wz)
        if wire_x == 0.0:
            vx = 0.0
        if wire_y == 0.0:
            vy = 0.0
        if wire_z == 0.0:
            wz = 0.0

        return DecoupledVelCmd(
            vx_m_s=vx,
            vy_m_s=vy,
            wz_rad_s=wz,
            wire_x=wire_x,
            wire_y=wire_y,
            wire_z=wire_z,
            heading_source=heading_source,
            yaw_err_deg=yaw_err_deg,
            human_yaw_deg=math.degrees(_wrap_pi(self._human_yaw_filt)),
            robot_yaw_deg=robot_yaw_deg,
            reason="ok",
        )


# ---- Pure-Python lower-envelope cross-host clock mapper (mirrors g1_teleop/bus/udp_bus.py) ----
def _lower_hull_indices(xs: list[float], ys: list[float]) -> list[int]:
    hull: list[int] = []
    for i in range(len(xs)):
        while len(hull) >= 2:
            o, a = hull[-2], hull[-1]
            cross = (xs[a] - xs[o]) * (ys[i] - ys[o]) - (ys[a] - ys[o]) * (xs[i] - xs[o])
            if cross <= 0.0:
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


class OneWayClockMapper:
    """Pure-Python sliding lower-envelope sender -> receiver monotonic clock mapper."""

    def __init__(
        self,
        *,
        window_s: float = 30.0,
        block_s: float = 0.5,
        min_span_s: float = 2.0,
        max_negative_residual_s: float = 0.002,
        max_positive_residual_s: float = 0.25,
        step_persist_s: float = 1.0,
        max_drift_ppm: float = 500.0,
        residual_history: int = 2048,
    ) -> None:
        self.window_s = float(window_s)
        self.block_s = float(block_s)
        self.min_span_s = float(min_span_s)
        self.max_negative_residual_s = float(max_negative_residual_s)
        self.max_positive_residual_s = float(max_positive_residual_s)
        self.step_persist_s = float(step_persist_s)
        self.max_drift_ppm = float(max_drift_ppm)
        self.n_updates = 0
        self.n_accepted = 0
        self.n_rejected_low = 0
        self.n_resets = 0
        self._resid: deque[float] = deque(maxlen=int(residual_history))
        self._clear()

    def _clear(self) -> None:
        self._tx_ref: float | None = None
        self._rx_ref: float | None = None
        self._blocks: list[list[float]] = []  # [block_idx, tau_tx, eta_rx]
        self._a: float | None = None
        self._b: float = 1.0
        self._slope_estimated = False
        self._newest_tau = -math.inf
        self._anomaly_kind: str | None = None
        self._anomaly_start_tau = math.nan
        self._resid.clear()

    def reset(self) -> None:
        self.n_resets += 1
        self._clear()

    def _start(self, tx: float, rx: float) -> None:
        self._tx_ref, self._rx_ref = tx, rx
        self._blocks = [[0.0, 0.0, 0.0]]
        self._a, self._b = 0.0, 1.0
        self._slope_estimated = False
        self._newest_tau = 0.0
        self._anomaly_kind = None
        self._anomaly_start_tau = math.nan
        self.n_accepted += 1
        self._resid.append(0.0)

    def _refit(self) -> None:
        n = len(self._blocks)
        if n == 0:
            self._a, self._b, self._slope_estimated = None, 1.0, False
            return
        taus = [b[1] for b in self._blocks]
        etas = [b[2] for b in self._blocks]
        span = taus[-1] - taus[0]
        if n < 2 or span < self.min_span_s:
            self._b = 1.0
            self._a = min(e - t for t, e in zip(taus, etas))
            self._slope_estimated = False
            return
        hull = _lower_hull_indices(taus, etas)
        th = [taus[i] for i in hull]
        eh = [etas[i] for i in hull]
        if len(hull) < 2:
            b = 1.0
        else:
            t_mid = 0.5 * (taus[0] + taus[-1])
            idx = 1
            while idx < len(th) - 1 and th[idx] <= t_mid:
                idx += 1
            dt = th[idx] - th[idx - 1]
            b = (eh[idx] - eh[idx - 1]) / dt if dt > 1e-9 else 1.0
        max_d = 1e-6 * self.max_drift_ppm
        b = max(1.0 - max_d, min(1.0 + max_d, b))
        self._b = b
        self._a = min(e - b * t for t, e in zip(taus, etas))
        self._slope_estimated = True

    def update_and_map(self, t_tx_s: float, t_rx_s: float) -> float:
        tx, rx = float(t_tx_s), float(t_rx_s)
        if not (math.isfinite(tx) and math.isfinite(rx)):
            return rx
        self.n_updates += 1
        if self._tx_ref is None or self._rx_ref is None or self._a is None:
            self._start(tx, rx)
            return rx

        tau = tx - self._tx_ref
        eta = rx - self._rx_ref
        if tau < self._newest_tau - self.window_s:
            self.n_resets += 1
            self._clear()
            self._start(tx, rx)
            return rx

        if self._slope_estimated:
            pred = self._a + self._b * tau
            resid = eta - pred
            kind = (
                "low"
                if resid < -self.max_negative_residual_s
                else ("high" if resid > self.max_positive_residual_s else None)
            )
            if kind is not None:
                if self._anomaly_kind != kind:
                    self._anomaly_kind, self._anomaly_start_tau = kind, tau
                elif tau - self._anomaly_start_tau >= self.step_persist_s:
                    self.n_resets += 1
                    self._clear()
                    self._start(tx, rx)
                    return rx
                if kind == "low":
                    self.n_rejected_low += 1
                    return min(rx, self._rx_ref + pred)
            else:
                self._anomaly_kind = None

        self._newest_tau = max(self._newest_tau, tau)
        b_idx = math.floor(tau / self.block_s)
        offset_1 = eta - tau
        if not self._blocks or b_idx > self._blocks[-1][0]:
            self._blocks.append([float(b_idx), tau, eta])
        else:
            pos = len(self._blocks) - 1
            while pos >= 0 and self._blocks[pos][0] > b_idx:
                pos -= 1
            if pos >= 0 and self._blocks[pos][0] == b_idx:
                prev_off = self._blocks[pos][2] - self._blocks[pos][1]
                if offset_1 < prev_off:
                    self._blocks[pos][1], self._blocks[pos][2] = tau, eta
            else:
                self._blocks.insert(pos + 1, [float(b_idx), tau, eta])

        cutoff = self._newest_tau - self.window_s
        while len(self._blocks) > 1 and self._blocks[0][1] < cutoff:
            self._blocks.pop(0)

        self._refit()
        self.n_accepted += 1
        assert self._a is not None
        est = self._rx_ref + self._a + self._b * tau
        self._resid.append(max(0.0, rx - est))
        return min(rx, est)

    def excess_delay_ms_stats(self) -> dict[str, float | int]:
        if not self._resid:
            return {"n": 0, "p50": 0.0, "p99": 0.0, "max": 0.0}
        arr = sorted(1e3 * x for x in self._resid)
        n = len(arr)

        def _pct(p: float) -> float:
            k = (n - 1) * (p / 100.0)
            lo = int(math.floor(k))
            hi = min(n - 1, lo + 1)
            return arr[lo] + (k - lo) * (arr[hi] - arr[lo])

        return {
            "n": n,
            "p50": round(_pct(50.0), 2),
            "p99": round(_pct(99.0), 2),
            "max": round(arr[-1], 2),
        }

    def drift_ppm(self) -> float:
        return round(1e6 * (self._b - 1.0), 2)


# ---- Decoded UDP sample & stateful receiver + HEFT translator ----
@dataclass(frozen=True)
class DecodedRobanSample:
    tx_seq: int
    sender_epoch: bytes
    seq: int
    t_capture_s: float
    t_mapped_mono_s: float
    status_code: int
    source_code: int
    root_pos: tuple[float, float, float]
    root_quat: tuple[float, float, float, float]
    root_lin_vel: tuple[float, float, float]
    root_ang_vel: tuple[float, float, float]
    q_heft: list[float]
    qd_heft: list[float]


@dataclass(frozen=True)
class HeftOutFrame:
    header_sec: int
    header_nanosec: int
    schema_version: int
    robot_version: str
    seq: int
    calibration_epoch: int
    capture_timestamp_ms: int
    valid: bool
    calibrated: bool
    root_pos: list[float]
    root_quat: list[float]
    q: list[float]
    qd: list[float]


class RobanUdpRelayCore:
    """Pure-Python UDP validator, cross-host clock mapper, conflict guard, and HEFT frame translator."""

    def __init__(
        self,
        *,
        bus_name: str = DEFAULT_ROBAN_BUS_NAME,
        robot_version: str = ROBAN_S17_ROBOT_VERSION,
        max_age_s: float = 0.10,
        future_tolerance_s: float = 0.005,
        owner_lease_s: float = 2.0,
        time_mode: str = "clock_mapper",
        initial_epoch: int = 0,
        rate_hz: float = 50.0,
        enable_slew_guard: bool = True,
        heft_max_root_rot_rad_s: float = DEFAULT_HEFT_MAX_ROOT_ROT_RAD_S,
        heft_resume_root_rot_rad_s: float = DEFAULT_HEFT_RESUME_ROOT_ROT_RAD_S,
        heft_max_root_pos_m_s: float = DEFAULT_HEFT_MAX_ROOT_POS_M_S,
        heft_resume_root_pos_m_s: float = DEFAULT_HEFT_RESUME_ROOT_POS_M_S,
        heft_max_joint_vel_rad_s: float = DEFAULT_HEFT_MAX_JOINT_VEL_RAD_S,
        heft_resume_joint_vel_rad_s: float = DEFAULT_HEFT_RESUME_JOINT_VEL_RAD_S,
    ) -> None:
        if time_mode not in ("clock_mapper", "arrival", "same_host"):
            raise ValueError(f"invalid time_mode: {time_mode!r}")
        if not (math.isfinite(max_age_s) and max_age_s > 0.0):
            raise ValueError(f"max_age_s must be > 0, got {max_age_s}")
        if not (math.isfinite(rate_hz) and rate_hz > 0.0):
            raise ValueError(f"rate_hz must be > 0, got {rate_hz}")
        for lname, lval in (
            ("heft_max_root_rot_rad_s", heft_max_root_rot_rad_s),
            ("heft_resume_root_rot_rad_s", heft_resume_root_rot_rad_s),
            ("heft_max_root_pos_m_s", heft_max_root_pos_m_s),
            ("heft_resume_root_pos_m_s", heft_resume_root_pos_m_s),
            ("heft_max_joint_vel_rad_s", heft_max_joint_vel_rad_s),
            ("heft_resume_joint_vel_rad_s", heft_resume_joint_vel_rad_s),
        ):
            if not (math.isfinite(lval) and lval >= 0.0):
                raise ValueError(f"{lname} must be finite and >= 0, got {lval}")
        self.bus_name = str(bus_name)
        self._bus_id = bus_id_bytes(self.bus_name)
        self.robot_version = str(robot_version)
        self.max_age_s = float(max_age_s)
        self.future_tolerance_s = float(future_tolerance_s)
        self.owner_lease_s = float(owner_lease_s)
        self.time_mode = time_mode
        self.rate_hz = float(rate_hz)
        self.enable_slew_guard = bool(enable_slew_guard)
        self.heft_max_root_rot_rad_s = float(heft_max_root_rot_rad_s)
        self.heft_resume_root_rot_rad_s = float(heft_resume_root_rot_rad_s)
        self.heft_max_root_pos_m_s = float(heft_max_root_pos_m_s)
        self.heft_resume_root_pos_m_s = float(heft_resume_root_pos_m_s)
        self.heft_max_joint_vel_rad_s = float(heft_max_joint_vel_rad_s)
        self.heft_resume_joint_vel_rad_s = float(heft_resume_joint_vel_rad_s)

        self._clock = OneWayClockMapper()
        self._active_epoch: bytes | None = None
        self._epoch_last_rx: dict[bytes, float] = {}
        self._in_conflict = False
        self._last_tx_seq = 0
        self._last_mapped_t = -math.inf
        self._last_peer: tuple[str, int] | None = None
        self._latest: DecodedRobanSample | None = None

        # HEFT output state
        self.out_seq = 0
        self._initial_epoch = int(initial_epoch) & 0xFFFFFFFF
        self.calibration_epoch = self._initial_epoch
        self._has_calibrated = False
        self._was_calibrating = True
        self._has_emitted_valid = False
        self._was_invalid = True
        self._in_resume_ramp = False
        self._last_valid_mono_s = -math.inf
        self._last_pos = list(_NEUTRAL_ROOT_POS)
        self._last_quat = list(_NEUTRAL_ROOT_QUAT)
        self._last_q = list(_NEUTRAL_Q)
        self.last_reason = "no_reference"
        self.last_slew_active = False

        # Telemetry
        self.n_datagrams = 0
        self.n_accepted = 0
        self.n_bad_layout = 0
        self.n_wrong_bus = 0
        self.n_crc_bad = 0
        self.n_invalid_ref = 0
        self.n_duplicate = 0
        self.n_out_of_order = 0
        self.n_seq_gaps = 0
        self.n_missing_packets = 0
        self.n_competing = 0
        self.n_epoch_switches = 0
        self.n_slew_clamped = 0
        self.max_clamped_rot_deg = 0.0

    def ingest_datagram(self, raw: bytes, t_rx_mono_s: float, peer: tuple[str, int] | None = None) -> bool:
        """Validate and ingest one UDP datagram. Returns True if accepted as the newest sample."""
        self.n_datagrams += 1
        if len(raw) != ROBAN_UDP_FRAME_SIZE:
            self.n_bad_layout += 1
            return False
        magic, layout, pl, pc, crc, tx_seq, epoch, bid = UDP_FRAME_HEADER.unpack_from(raw, 0)
        if magic != UDP_FRAME_MAGIC or layout != UDP_LAYOUT_VERSION:
            self.n_bad_layout += 1
            return False
        if pl != ROBAN_REFERENCE_LAYOUT_VERSION or pc != ROBAN_REFERENCE_PACKED_SIZE:
            self.n_bad_layout += 1
            return False
        if bid != self._bus_id:
            self.n_wrong_bus += 1
            return False
        payload_bytes = raw[UDP_FRAME_HEADER.size:]
        if (zlib.crc32(payload_bytes, zlib.crc32(bid)) & 0xFFFFFFFF) != crc:
            self.n_crc_bad += 1
            return False
        if tx_seq < 1:
            self.n_crc_bad += 1
            return False

        vals = UDP_PAYLOAD_STRUCT.unpack(payload_bytes)
        if int(vals[_IDX_LAYOUT]) != ROBAN_REFERENCE_LAYOUT_VERSION:
            self.n_invalid_ref += 1
            return False
        status_code = int(vals[_IDX_STATUS])
        source_code = int(vals[_IDX_SOURCE])
        if status_code not in VALID_STATUS_CODES or source_code not in VALID_SOURCE_CODES:
            self.n_invalid_ref += 1
            return False
        t_tx_s = float(vals[_IDX_T_HOST_PUB])
        if not math.isfinite(t_tx_s):
            self.n_invalid_ref += 1
            return False
        root_pos = tuple(float(x) for x in vals[_SLICE_ROOT_POS])
        if not all(math.isfinite(x) for x in root_pos):
            self.n_invalid_ref += 1
            return False
        root_lin_vel = tuple(float(x) for x in vals[_SLICE_ROOT_LIN_VEL])
        root_ang_vel = tuple(float(x) for x in vals[_SLICE_ROOT_ANG_VEL])
        if not (all(math.isfinite(x) for x in root_lin_vel) and all(math.isfinite(x) for x in root_ang_vel)):
            self.n_invalid_ref += 1
            return False
        try:
            root_quat = _canonical_unit_quat_wxyz(vals[_SLICE_ROOT_QUAT])
            q_heft, qd_heft = sdk_to_heft_q_qd(vals[_SLICE_Q_SDK], vals[_SLICE_QD_SDK])
        except ValueError:
            self.n_invalid_ref += 1
            return False

        # Competing-publisher lease tracking
        expired = [ep for ep, ts in self._epoch_last_rx.items() if (t_rx_mono_s - ts) > self.owner_lease_s]
        for ep in expired:
            del self._epoch_last_rx[ep]
        self._epoch_last_rx[epoch] = t_rx_mono_s
        if len(self._epoch_last_rx) > 8:
            oldest = min(self._epoch_last_rx.items(), key=lambda kv: kv[1])[0]
            if oldest != epoch:
                del self._epoch_last_rx[oldest]

        if len(self._epoch_last_rx) > 1:
            self.n_competing += 1
            self._in_conflict = True
            self._latest = None
            return False
        self._in_conflict = False

        if self._active_epoch != epoch:
            if self._active_epoch is not None:
                self.n_epoch_switches += 1
                self.calibration_epoch = (self.calibration_epoch + 1) & 0xFFFFFFFF
                if self.calibration_epoch == 0:
                    self.calibration_epoch = 1
                self._was_calibrating = False
                self._has_emitted_valid = False
                self._in_resume_ramp = False
                self._was_invalid = True
            self._active_epoch = epoch
            self._last_tx_seq = 0
            self._last_mapped_t = -math.inf
            self._clock.reset()

        if tx_seq == self._last_tx_seq:
            self.n_duplicate += 1
            return False
        if tx_seq < self._last_tx_seq:
            self.n_out_of_order += 1
            return False
        if self._last_tx_seq > 0 and tx_seq > self._last_tx_seq + 1:
            self.n_seq_gaps += 1
            self.n_missing_packets += int(tx_seq - self._last_tx_seq - 1)
        self._last_tx_seq = tx_seq

        if self.time_mode == "same_host":
            t_mapped = t_tx_s
        elif self.time_mode == "arrival":
            t_mapped = t_rx_mono_s
        else:
            t_mapped = self._clock.update_and_map(t_tx_s, t_rx_mono_s)
            if self._last_mapped_t > -math.inf and t_mapped < self._last_mapped_t:
                t_mapped = min(t_rx_mono_s, self._last_mapped_t)
            self._last_mapped_t = t_mapped

        self._latest = DecodedRobanSample(
            tx_seq=int(tx_seq),
            sender_epoch=epoch,
            seq=int(vals[_IDX_SEQ]),
            t_capture_s=float(vals[_IDX_T_CAPTURE]),
            t_mapped_mono_s=float(t_mapped),
            status_code=status_code,
            source_code=source_code,
            root_pos=root_pos,
            root_quat=root_quat,
            root_lin_vel=root_lin_vel,
            root_ang_vel=root_ang_vel,
            q_heft=q_heft,
            qd_heft=qd_heft,
        )
        self.n_accepted += 1
        if peer is not None:
            self._last_peer = (str(peer[0]), int(peer[1]))
        return True

    def _wall_stamp(self, wall_s: float | None = None) -> tuple[int, int, float]:
        now = time.time() if wall_s is None else float(wall_s)
        sec = int(now)
        nsec = max(0, min(999_999_999, int((now - sec) * 1e9)))
        return sec, nsec, now

    def make_invalid_frame(
        self,
        *,
        calibrated: bool = True,
        wall_s: float | None = None,
        reason: str = "shutdown",
    ) -> HeftOutFrame:
        self.out_seq += 1
        self.last_reason = reason
        self._was_invalid = True
        self.last_slew_active = False
        sec, nsec, wall_now = self._wall_stamp(wall_s)
        return HeftOutFrame(
            header_sec=sec,
            header_nanosec=nsec,
            schema_version=HEFT_SCHEMA_VERSION,
            robot_version=self.robot_version,
            seq=self.out_seq,
            calibration_epoch=self.calibration_epoch,
            capture_timestamp_ms=int(round(wall_now * 1000.0)),
            valid=False,
            calibrated=bool(calibrated),
            root_pos=list(self._last_pos),
            root_quat=list(self._last_quat),
            q=list(self._last_q),
            qd=list(_ZERO_QD),
        )

    def build_frame(self, now_mono_s: float, *, wall_s: float | None = None) -> tuple[HeftOutFrame, float]:
        """Build the next 50 Hz fail-closed `HeftOutFrame` and return `(frame, age_s)`."""
        # Expire stale conflict lease even when no new packets arrive
        if self._epoch_last_rx:
            expired = [ep for ep, ts in self._epoch_last_rx.items() if (now_mono_s - ts) > self.owner_lease_s]
            for ep in expired:
                del self._epoch_last_rx[ep]
            if len(self._epoch_last_rx) <= 1:
                self._in_conflict = False

        if self._in_conflict:
            return self.make_invalid_frame(calibrated=self._has_calibrated, wall_s=wall_s, reason="conflict"), math.nan

        sample = self._latest
        if sample is None:
            return self.make_invalid_frame(calibrated=self._has_calibrated, wall_s=wall_s, reason="no_reference"), math.nan

        age_s = float(now_mono_s) - sample.t_mapped_mono_s
        if sample.status_code == STATUS_CALIBRATING:
            self._was_calibrating = True
            return self.make_invalid_frame(calibrated=False, wall_s=wall_s, reason="calibrating"), age_s
        if age_s > self.max_age_s:
            return self.make_invalid_frame(calibrated=True, wall_s=wall_s, reason=f"stale({age_s * 1e3:.0f}ms)"), age_s
        if age_s < -self.future_tolerance_s:
            return self.make_invalid_frame(calibrated=True, wall_s=wall_s, reason=f"future({age_s * 1e3:.0f}ms)"), age_s
        if sample.status_code not in TRACKABLE_STATUS_CODES:
            return self.make_invalid_frame(calibrated=True, wall_s=wall_s, reason=f"status:{sample.status_code}"), age_s

        if not self._has_calibrated or self._was_calibrating:
            self.calibration_epoch = (self.calibration_epoch + 1) & 0xFFFFFFFF
            if self.calibration_epoch == 0:
                self.calibration_epoch = 1
            self._has_calibrated = True
            self._was_calibrating = False
            self._has_emitted_valid = False
            self._in_resume_ramp = False
            self._was_invalid = False

        out_pos = list(sample.root_pos)
        out_quat = list(sample.root_quat)
        out_q = list(sample.q_heft)
        out_qd = list(sample.qd_heft)
        slew_active = False

        if self.enable_slew_guard and self._has_emitted_valid:
            if self._was_invalid:
                self._in_resume_ramp = True
            dt_nom = 1.0 / self.rate_hz
            # CRITICAL: on resume from invalid/blackout, ALWAYS use one nominal tick (dt_nom),
            # never the elapsed gap duration; otherwise a 340 ms blackout allows a -57 deg step straight
            # into LiveHeftReferenceProvider's time-gap buffer.
            if self._was_invalid or not math.isfinite(self._last_valid_mono_s):
                dt_step = dt_nom
            else:
                dt_elapsed = float(now_mono_s) - self._last_valid_mono_s
                dt_step = min(max(dt_elapsed, 1e-3), 1.5 * dt_nom) if dt_elapsed > 0.0 else dt_nom

            if self._in_resume_ramp:
                rot_lim = self.heft_resume_root_rot_rad_s
                pos_lim = self.heft_resume_root_pos_m_s
                q_lim = self.heft_resume_joint_vel_rad_s
            else:
                rot_lim = self.heft_max_root_rot_rad_s
                pos_lim = self.heft_max_root_pos_m_s
                q_lim = self.heft_max_joint_vel_rad_s

            c_rot = False
            rot_ang = 0.0
            if rot_lim > 0.0:
                out_quat, rot_ang, c_rot = _quat_slerp_step(self._last_quat, out_quat, rot_lim * dt_step)

            c_pos = False
            if pos_lim > 0.0:
                dpx = out_pos[0] - self._last_pos[0]
                dpy = out_pos[1] - self._last_pos[1]
                dpz = out_pos[2] - self._last_pos[2]
                dn = math.sqrt(dpx * dpx + dpy * dpy + dpz * dpz)
                max_dp = pos_lim * dt_step
                if dn > max_dp + 1e-12:
                    sc = max_dp / dn
                    out_pos = [self._last_pos[0] + dpx * sc, self._last_pos[1] + dpy * sc, self._last_pos[2] + dpz * sc]
                    c_pos = True

            c_q = False
            if q_lim > 0.0:
                max_dq = q_lim * dt_step
                for idx_j in range(N_ROBAN_JOINTS):
                    dq_j = out_q[idx_j] - self._last_q[idx_j]
                    if dq_j > max_dq + 1e-12:
                        out_q[idx_j] = self._last_q[idx_j] + max_dq
                        c_q = True
                    elif dq_j < -(max_dq + 1e-12):
                        out_q[idx_j] = self._last_q[idx_j] - max_dq
                        c_q = True

            if c_rot or c_pos or c_q:
                slew_active = True
                self.n_slew_clamped += 1
                if c_rot:
                    self.max_clamped_rot_deg = max(self.max_clamped_rot_deg, math.degrees(rot_ang))
                out_qd = [(out_q[idx_j] - self._last_q[idx_j]) / dt_step for idx_j in range(N_ROBAN_JOINTS)]
            else:
                self._in_resume_ramp = False

        self.out_seq += 1
        self._has_emitted_valid = True
        self._was_invalid = False
        self._last_valid_mono_s = float(now_mono_s)
        self._last_pos = out_pos
        self._last_quat = out_quat
        self._last_q = out_q
        self.last_slew_active = slew_active
        self.last_reason = "ok"

        sec, nsec, wall_now = self._wall_stamp(wall_s)
        cap_s = sample.t_capture_s if math.isfinite(sample.t_capture_s) else wall_now
        frame = HeftOutFrame(
            header_sec=sec,
            header_nanosec=nsec,
            schema_version=HEFT_SCHEMA_VERSION,
            robot_version=self.robot_version,
            seq=self.out_seq,
            calibration_epoch=self.calibration_epoch,
            capture_timestamp_ms=int(round(cap_s * 1000.0)),
            valid=True,
            calibrated=True,
            root_pos=list(out_pos),
            root_quat=list(out_quat),
            q=list(out_q),
            qd=list(out_qd),
        )
        return frame, age_s

    @property
    def latest_capture_s(self) -> float:
        """Capture timestamp (s) of the newest accepted UDP sample, or NaN if unavailable."""
        s = self._latest
        return float(s.t_capture_s) if s is not None else math.nan

    def stats(self) -> dict[str, Any]:
        return {
            "peer": None if self._last_peer is None else f"{self._last_peer[0]}:{self._last_peer[1]}",
            "in_conflict": self._in_conflict,
            "datagrams": self.n_datagrams,
            "accepted": self.n_accepted,
            "missing": self.n_missing_packets,
            "seq_gaps": self.n_seq_gaps,
            "duplicates": self.n_duplicate,
            "out_of_order": self.n_out_of_order,
            "bad_layout": self.n_bad_layout,
            "wrong_bus": self.n_wrong_bus,
            "crc_bad": self.n_crc_bad,
            "invalid_ref": self.n_invalid_ref,
            "competing": self.n_competing,
            "slew_clamped": self.n_slew_clamped,
            "max_clamped_rot_deg": round(self.max_clamped_rot_deg, 2),
            "drift_ppm": self._clock.drift_ppm(),
            "excess_delay_ms": self._clock.excess_delay_ms_stats(),
        }


# ---- Local CycloneDDS environment auto-setup (matches Lejulab_ARM stock SHM config) ----
def _build_rpc_cyclonedds_uri(stock_shm_path: Path = Path("/etc/cyclonedds/cyclonedds_shm.xml")) -> str:
    """Build an inline CycloneDDS XML URI with SharedMemory disabled for Python DDS-RPC calls.

    Fixed-size C++ `dds_rpc` replies (e.g. `GetRuntimeStateReply`, `TriggerRequest`) use iceoryx
    zero-copy layout when SHM is enabled on both sides, which Python `cyclonedds` CDR cannot read.
    Disabling SHM on the Python RPC client while preserving the stock XML's `<Interfaces>` and
    `<Discovery>` makes CycloneDDS use standard CDR over local UDP cleanly on domain 0.
    """
    if stock_shm_path.is_file():
        xml = stock_shm_path.read_text(encoding="utf-8", errors="replace")
        if re.search(r"<SharedMemory>.*?</SharedMemory>", xml, flags=re.DOTALL):
            return re.sub(
                r"<SharedMemory>.*?</SharedMemory>",
                "<SharedMemory><Enable>false</Enable></SharedMemory>",
                xml,
                count=1,
                flags=re.DOTALL,
            )
        if "<Domain" in xml:
            return re.sub(
                r"(<Domain\b[^>]*>)",
                r"\1<SharedMemory><Enable>false</Enable></SharedMemory>",
                xml,
                count=1,
            )
        return xml
    return (
        "<CycloneDDS><Domain Id=\"any\">"
        "<SharedMemory><Enable>false</Enable></SharedMemory>"
        "<Discovery><EnableTopicDiscoveryEndpoints>true</EnableTopicDiscoveryEndpoints></Discovery>"
        "</Domain></CycloneDDS>"
    )


def _configure_lejulab_cyclonedds_env(
    cyclonedds_uri: str | None = None,
    lejulab_root: str | None = None,
    *,
    disable_shm: bool = False,
) -> dict[str, str]:
    info: dict[str, str] = {}
    if cyclonedds_uri:
        os.environ["CYCLONEDDS_URI"] = cyclonedds_uri
    elif disable_shm:
        stock_shm = Path("/etc/cyclonedds/cyclonedds_shm.xml")
        if stock_shm.is_file():
            os.environ["CYCLONEDDS_URI"] = _build_rpc_cyclonedds_uri(stock_shm)
    elif not os.environ.get("CYCLONEDDS_URI"):
        stock_shm = Path("/etc/cyclonedds/cyclonedds_shm.xml")
        if stock_shm.is_file():
            os.environ["CYCLONEDDS_URI"] = f"file://{stock_shm}"
    info["CYCLONEDDS_URI"] = os.environ.get("CYCLONEDDS_URI", "<default>")

    if not os.environ.get("CYCLONEDDS_HOME"):
        machine = platform.machine().lower()
        arch_dir = "aarch64" if machine in ("aarch64", "arm64") else ("x86_64" if machine in ("x86_64", "amd64") else None)
        roots = []
        if lejulab_root:
            roots.append(Path(lejulab_root).expanduser())
        roots.append(Path.home() / "Lejulab_ARM")
        roots.append(Path.home() / "lejulab_platform")
        for root in roots:
            if arch_dir:
                cands = sorted((root / "src/lejusdk/3rd_party" / arch_dir).glob("cyclonedds-*"), key=lambda p: p.name)
                c_core = [p for p in cands if not p.name.startswith("cyclonedds-cxx")]
                if c_core:
                    os.environ["CYCLONEDDS_HOME"] = str(c_core[-1])
                    break
    info["CYCLONEDDS_HOME"] = os.environ.get("CYCLONEDDS_HOME", "<default>")

    # Preload bundled libddsc.so (with iceoryx SHM enabled) before importing cyclonedds
    if os.environ.get("CYCLONEDDS_PRELOADED") != "1":
        lib_candidates = []
        if os.environ.get("CYCLONEDDS_HOME"):
            lib_candidates.append(Path(os.environ["CYCLONEDDS_HOME"]) / "lib" / "libddsc.so")
        lib_candidates.append(Path.home() / "Lejulab_ARM/installed/lib/libddsc.so")
        for lib_p in lib_candidates:
            if lib_p.is_file():
                try:
                    ctypes.CDLL(str(lib_p))
                    os.environ["CYCLONEDDS_PRELOADED"] = "1"
                    info["libddsc"] = str(lib_p)
                    break
                except OSError:
                    pass
    return info


def _load_dds_types():
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.idl import IdlStruct
    from cyclonedds.idl.annotations import final
    from cyclonedds.idl.types import array, float64, int32, int64, sequence, uint32, uint64
    from cyclonedds.pub import DataWriter
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic

    HeftReference = dataclass(
        type(
            "HeftReference",
            (IdlStruct,),
            {
                "__annotations__": {
                    "header_sec": int32,
                    "header_nanosec": uint32,
                    "schema_version": uint32,
                    "robot_version": str,
                    "seq": uint64,
                    "calibration_epoch": uint32,
                    "capture_timestamp_ms": int64,
                    "valid": bool,
                    "calibrated": bool,
                    "root_pos": array[float64, 3],
                    "root_quat": array[float64, 4],
                    "q": sequence[float64],
                    "qd": sequence[float64],
                }
            },
            typename="leju::msgs::HeftReference",
        )
    )
    JointTrajectoryPoint = dataclass(
        type(
            "JointTrajectoryPoint",
            (IdlStruct,),
            {
                "__annotations__": {
                    "header_sec": int32,
                    "header_nanosec": uint32,
                    "q": sequence[float64],
                    "v": sequence[float64],
                    "acc": sequence[float64],
                }
            },
            typename="leju::msgs::JointTrajectoryPoint",
        )
    )
    # Pinned to Lejulab_ARM src/lejusdk/lejusdk-comm-dds/lejusdk-dds-idl/idl/VelocityCmd.idl (@final)
    VelocityCmd = final(
        dataclass(
            type(
                "VelocityCmd",
                (IdlStruct,),
                {
                    "__annotations__": {
                        "header_sec": int32,
                        "header_nanosec": uint32,
                        "linear_x": float64,
                        "linear_y": float64,
                        "angular_z": float64,
                    }
                },
                typename="leju::msgs::VelocityCmd",
            )
        )
    )
    # Pinned to Lejulab_ARM src/lejusdk/lejusdk-comm-dds/lejusdk-dds-idl/idl/ImuData.idl (@final)
    ImuData = final(
        dataclass(
            type(
                "ImuData",
                (IdlStruct,),
                {
                    "__annotations__": {
                        "header_sec": int32,
                        "header_nanosec": uint32,
                        "gyro": array[float64, 3],
                        "acc": array[float64, 3],
                        "free_acc": array[float64, 3],
                        "quat": array[float64, 4],
                    }
                },
                typename="leju::msgs::ImuData",
            )
        )
    )
    return {
        "DomainParticipant": DomainParticipant,
        "Topic": Topic,
        "DataWriter": DataWriter,
        "DataReader": DataReader,
        "Qos": Qos,
        "Policy": Policy,
        "HeftReference": HeftReference,
        "JointTrajectoryPoint": JointTrajectoryPoint,
        "VelocityCmd": VelocityCmd,
        "ImuData": ImuData,
    }


def _load_rpc_types():
    """Load CycloneDDS DDS-RPC types matching Lejulab_ARM `dds_rpc` / `std_srvs` / `leju::srv` IDL."""
    from cyclonedds.core import DDSStatus
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.idl import IdlEnum, IdlStruct
    from cyclonedds.idl.annotations import final
    from cyclonedds.idl.types import array, int32, int64, sequence, uint8
    from cyclonedds.pub import DataWriter, Publisher
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.sub import DataReader, Subscriber
    from cyclonedds.topic import Topic

    class RemoteExceptionCode(IdlEnum, typename="dds_rpc::RemoteExceptionCode"):
        REMOTE_EX_OK = 0
        REMOTE_EX_UNSUPPORTED = 1
        REMOTE_EX_INVALID_ARGUMENT = 2
        REMOTE_EX_OUT_OF_RESOURCES = 3
        REMOTE_EX_UNKNOWN_OPERATION = 4
        REMOTE_EX_UNKNOWN_EXCEPTION = 5

    SampleIdentity = final(
        dataclass(
            type(
                "SampleIdentity",
                (IdlStruct,),
                {
                    "__annotations__": {
                        "writer_guid": array[uint8, 16],
                        "sequence_number": int64,
                    },
                    "writer_guid": field(default_factory=lambda: [0] * 16),
                    "sequence_number": 0,
                },
                typename="dds_rpc::SampleIdentity",
            )
        )
    )
    RequestHeader = final(
        dataclass(
            type(
                "RequestHeader",
                (IdlStruct,),
                {
                    "__annotations__": {
                        "request_id": SampleIdentity,
                        "instance_name": str,
                    },
                    "request_id": field(default_factory=SampleIdentity),
                    "instance_name": "",
                },
                typename="dds_rpc::RequestHeader",
            )
        )
    )
    ReplyHeader = final(
        dataclass(
            type(
                "ReplyHeader",
                (IdlStruct,),
                {
                    "__annotations__": {
                        "related_request_id": SampleIdentity,
                        "remote_ex": RemoteExceptionCode,
                    },
                    "related_request_id": field(default_factory=SampleIdentity),
                    "remote_ex": RemoteExceptionCode.REMOTE_EX_OK,
                },
                typename="dds_rpc::ReplyHeader",
            )
        )
    )
    TriggerRequest = final(
        dataclass(
            type(
                "TriggerRequest",
                (IdlStruct,),
                {
                    "__annotations__": {"header": RequestHeader},
                    "header": field(default_factory=RequestHeader),
                },
                typename="std_srvs::TriggerRequest",
            )
        )
    )
    TriggerReply = final(
        dataclass(
            type(
                "TriggerReply",
                (IdlStruct,),
                {
                    "__annotations__": {
                        "header": ReplyHeader,
                        "success": bool,
                        "message": str,
                    },
                    "header": field(default_factory=ReplyHeader),
                    "success": False,
                    "message": "",
                },
                typename="std_srvs::TriggerReply",
            )
        )
    )
    GetRuntimeStateRequest = final(
        dataclass(
            type(
                "GetRuntimeStateRequest",
                (IdlStruct,),
                {
                    "__annotations__": {"header": RequestHeader},
                    "header": field(default_factory=RequestHeader),
                },
                typename="leju::srv::GetRuntimeStateRequest",
            )
        )
    )
    GetRuntimeStateReply = final(
        dataclass(
            type(
                "GetRuntimeStateReply",
                (IdlStruct,),
                {
                    "__annotations__": {
                        "header": ReplyHeader,
                        "data_ready": bool,
                        "hardware_state": int32,
                        "lifecycle_state": int32,
                    },
                    "header": field(default_factory=ReplyHeader),
                    "data_ready": False,
                    "hardware_state": 0,
                    "lifecycle_state": 0,
                },
                typename="leju::srv::GetRuntimeStateReply",
            )
        )
    )
    GetControllerStateRequest = final(
        dataclass(
            type(
                "GetControllerStateRequest",
                (IdlStruct,),
                {
                    "__annotations__": {"header": RequestHeader},
                    "header": field(default_factory=RequestHeader),
                },
                typename="leju::srv::GetControllerStateRequest",
            )
        )
    )
    GetControllerStateReply = final(
        dataclass(
            type(
                "GetControllerStateReply",
                (IdlStruct,),
                {
                    "__annotations__": {
                        "header": ReplyHeader,
                        "current_controller": str,
                        "arm_mode": int32,
                        "head_mode": int32,
                        "waist_mode": int32,
                        "controller_transitioning": bool,
                        "available_controllers": sequence[str],
                    },
                    "header": field(default_factory=ReplyHeader),
                    "current_controller": "",
                    "arm_mode": 0,
                    "head_mode": 0,
                    "waist_mode": 0,
                    "controller_transitioning": False,
                    "available_controllers": field(default_factory=list),
                },
                typename="leju::srv::GetControllerStateReply",
            )
        )
    )
    return {
        "DDSStatus": DDSStatus,
        "DomainParticipant": DomainParticipant,
        "Publisher": Publisher,
        "Subscriber": Subscriber,
        "Topic": Topic,
        "DataWriter": DataWriter,
        "DataReader": DataReader,
        "Policy": Policy,
        "Qos": Qos,
        "SampleIdentity": SampleIdentity,
        "RequestHeader": RequestHeader,
        "ReplyHeader": ReplyHeader,
        "TriggerRequest": TriggerRequest,
        "TriggerReply": TriggerReply,
        "GetRuntimeStateRequest": GetRuntimeStateRequest,
        "GetRuntimeStateReply": GetRuntimeStateReply,
        "GetControllerStateRequest": GetControllerStateRequest,
        "GetControllerStateReply": GetControllerStateReply,
    }


def _dds_rpc_call(
    dp: Any,
    rpc_types: dict[str, Any],
    service_name: str,
    request_cls: Any,
    reply_cls: Any,
    *,
    request: Any = None,
    timeout_s: float = 2.0,
    settle_s: float = 0.4,
) -> Any | None:
    """Single-shot CycloneDDS RPC call matching Lejulab_ARM `rq/<svc>/Request` & `rr/<svc>/Reply` QoS."""
    Policy = rpc_types["Policy"]
    Qos = rpc_types["Qos"]
    Topic = rpc_types["Topic"]
    Publisher = rpc_types["Publisher"]
    Subscriber = rpc_types["Subscriber"]
    DataWriter = rpc_types["DataWriter"]
    DataReader = rpc_types["DataReader"]
    SampleIdentity = rpc_types["SampleIdentity"]
    RequestHeader = rpc_types["RequestHeader"]

    # Match Lejulab_ARM C++ Replier QoS: TransientLocal request writer, Volatile reply reader.
    DDSStatus = rpc_types.get("DDSStatus")
    request_qos = Qos(
        Policy.Reliability.Reliable(1_000_000_000),
        Policy.Durability.TransientLocal,
        Policy.History.KeepLast(100),
    )
    reply_qos = Qos(
        Policy.Reliability.Reliable(1_000_000_000),
        Policy.Durability.Volatile,
        Policy.History.KeepLast(100),
    )
    req_topic = Topic(dp, f"rq/{service_name}/Request", request_cls, qos=request_qos)
    rep_topic = Topic(dp, f"rr/{service_name}/Reply", reply_cls, qos=reply_qos)
    writer = DataWriter(Publisher(dp), req_topic, qos=request_qos)
    reader = DataReader(Subscriber(dp), rep_topic, qos=reply_qos)

    # Wait briefly for local SEDP endpoint discovery before writing request.
    settle_deadline = time.monotonic() + max(0.0, float(settle_s))
    matched = False
    while time.monotonic() < settle_deadline:
        try:
            if DDSStatus is not None:
                pub_ok = bool(writer.get_status_changes() & DDSStatus.PublicationMatched)
                sub_ok = bool(reader.get_status_changes() & DDSStatus.SubscriptionMatched)
                if pub_ok and sub_ok:
                    matched = True
                    break
        except Exception:
            pass
        time.sleep(0.02)
    if matched:
        time.sleep(0.03)

    guid = list(uuid.uuid4().bytes)
    seq = 1
    req = request if request is not None else request_cls()
    req.header = RequestHeader(
        request_id=SampleIdentity(writer_guid=guid, sequence_number=seq),
        instance_name="",
    )
    writer.write(req)

    want_guid = tuple(guid)
    deadline = time.monotonic() + max(0.05, float(timeout_s))
    while time.monotonic() < deadline:
        try:
            samples = reader.take(16)
        except Exception:
            samples = ()
        for s in samples:
            if not isinstance(s, reply_cls):
                continue
            rid = getattr(getattr(s, "header", None), "related_request_id", None)
            if rid is None:
                continue
            if tuple(rid.writer_guid) == want_guid and int(rid.sequence_number) == seq:
                return s
        time.sleep(0.01)
    return None


def format_runtime_state(
    rt_reply: Any | None,
    ctrl_reply: Any | None = None,
    *,
    error: str = "",
) -> dict[str, Any]:
    """Normalize `GetRuntimeStateReply` (+ optional `GetControllerStateReply`) into a JSON-safe dict."""
    if rt_reply is None:
        return {
            "reachable": False,
            "data_ready": False,
            "hardware_state": None,
            "hardware_name": "Unreachable",
            "lifecycle_state": None,
            "lifecycle_name": "",
            "current_controller": "",
            "arm_mode": None,
            "arm_mode_name": "",
            "waist_mode": None,
            "waist_mode_name": "",
            "controller_transitioning": False,
            "available_controllers": [],
            "error": str(error or "GetRuntimeState RPC timeout (launch_real.sh 未运行或 DDS 未就绪)"),
        }

    hw_val = int(getattr(rt_reply, "hardware_state", HARDWARE_UNKNOWN))
    lc_val = int(getattr(rt_reply, "lifecycle_state", LIFECYCLE_WAITING_FOR_READY))
    out: dict[str, Any] = {
        "reachable": True,
        "data_ready": bool(getattr(rt_reply, "data_ready", False)),
        "hardware_state": hw_val,
        "hardware_name": HARDWARE_STATE_NAMES.get(hw_val, f"Unknown({hw_val})"),
        "lifecycle_state": lc_val,
        "lifecycle_name": LIFECYCLE_STATE_NAMES.get(lc_val, f"Unknown({lc_val})"),
        "current_controller": "",
        "arm_mode": None,
        "arm_mode_name": "",
        "waist_mode": None,
        "waist_mode_name": "",
        "controller_transitioning": False,
        "available_controllers": [],
        "error": str(error or ""),
    }
    if ctrl_reply is not None:
        arm_m = int(getattr(ctrl_reply, "arm_mode", 0))
        waist_m = int(getattr(ctrl_reply, "waist_mode", 0))
        out["current_controller"] = str(getattr(ctrl_reply, "current_controller", "") or "").strip()
        out["arm_mode"] = arm_m
        out["arm_mode_name"] = CONTROL_MODE_NAMES.get(arm_m, f"Unknown({arm_m})")
        out["waist_mode"] = waist_m
        out["waist_mode_name"] = CONTROL_MODE_NAMES.get(waist_m, f"Unknown({waist_m})")
        out["controller_transitioning"] = bool(getattr(ctrl_reply, "controller_transitioning", False))
        out["available_controllers"] = [str(x) for x in (getattr(ctrl_reply, "available_controllers", None) or ())]
    return out


def evaluate_start_runtime(
    rt_state: dict[str, Any],
    trigger_fn: Callable[[], Any | None],
) -> dict[str, Any]:
    """Fail-closed state guard for `ControllerService/StartRuntime` (mirrors `leju_joy_autostart_manager`)."""
    if not rt_state.get("reachable"):
        return {
            "ok": False,
            "already_running": False,
            "lifecycle_state": None,
            "lifecycle_name": "",
            "message": rt_state.get("error") or "runtime RPC unreachable",
        }
    lc_val = rt_state.get("lifecycle_state")
    lc_name = str(rt_state.get("lifecycle_name") or "")
    hw_val = rt_state.get("hardware_state")
    hw_name = str(rt_state.get("hardware_name") or "")

    if lc_val == LIFECYCLE_RUNNING:
        return {
            "ok": True,
            "already_running": True,
            "lifecycle_state": lc_val,
            "lifecycle_name": lc_name or "Running",
            "message": "runtime already running",
        }
    if hw_val in (HARDWARE_ERROR, HARDWARE_STOPPED):
        return {
            "ok": False,
            "already_running": False,
            "lifecycle_state": lc_val,
            "lifecycle_name": lc_name,
            "message": f"hardware state is {hw_name} ({hw_val}); refusing StartRuntime",
        }
    if lc_val != LIFECYCLE_WAITING_FOR_START:
        return {
            "ok": False,
            "already_running": False,
            "lifecycle_state": lc_val,
            "lifecycle_name": lc_name,
            "message": f"runtime lifecycle is {lc_name or lc_val} (expected WaitingForStart)",
        }

    reply = trigger_fn()
    if reply is None:
        return {
            "ok": False,
            "already_running": False,
            "lifecycle_state": lc_val,
            "lifecycle_name": lc_name,
            "message": "StartRuntime RPC timed out",
        }
    ok = bool(getattr(reply, "success", False))
    msg = str(getattr(reply, "message", "") or ("startRuntime ok" if ok else "startRuntime rejected"))
    return {
        "ok": ok,
        "already_running": False,
        "lifecycle_state": lc_val,
        "lifecycle_name": lc_name,
        "message": msg,
    }


def query_runtime_state(
    *,
    domain_id: int = 0,
    cyclonedds_uri: str | None = None,
    lejulab_root: str | None = None,
    timeout_s: float = 2.0,
    settle_s: float = 0.4,
) -> dict[str, Any]:
    """Query local Roban `GetRuntimeState` (+ `GetControllerState` when reachable) via CycloneDDS RPC."""
    try:
        _configure_lejulab_cyclonedds_env(cyclonedds_uri, lejulab_root, disable_shm=True)
        rpc = _load_rpc_types()
        dp = rpc["DomainParticipant"](int(domain_id))
        rt_reply = _dds_rpc_call(
            dp,
            rpc,
            SVC_GET_RUNTIME_STATE,
            rpc["GetRuntimeStateRequest"],
            rpc["GetRuntimeStateReply"],
            timeout_s=timeout_s,
            settle_s=settle_s,
        )
        ctrl_reply = None
        if rt_reply is not None:
            ctrl_reply = _dds_rpc_call(
                dp,
                rpc,
                SVC_GET_CONTROLLER_STATE,
                rpc["GetControllerStateRequest"],
                rpc["GetControllerStateReply"],
                timeout_s=min(float(timeout_s), 1.5),
                settle_s=min(float(settle_s), 0.25),
            )
        return format_runtime_state(rt_reply, ctrl_reply)
    except Exception as exc:
        return format_runtime_state(None, error=f"runtime state query failed: {exc}")


def call_start_runtime(
    *,
    domain_id: int = 0,
    cyclonedds_uri: str | None = None,
    lejulab_root: str | None = None,
    timeout_s: float = 3.0,
    settle_s: float = 0.4,
) -> dict[str, Any]:
    """Safely trigger `ControllerService/StartRuntime` when Roban runtime is in `WaitingForStart`."""
    try:
        _configure_lejulab_cyclonedds_env(cyclonedds_uri, lejulab_root, disable_shm=True)
        rpc = _load_rpc_types()
        dp = rpc["DomainParticipant"](int(domain_id))
        rt_reply = _dds_rpc_call(
            dp,
            rpc,
            SVC_GET_RUNTIME_STATE,
            rpc["GetRuntimeStateRequest"],
            rpc["GetRuntimeStateReply"],
            timeout_s=min(float(timeout_s), 2.0),
            settle_s=settle_s,
        )
        rt_state = format_runtime_state(rt_reply)

        def _trigger():
            return _dds_rpc_call(
                dp,
                rpc,
                SVC_START_RUNTIME,
                rpc["TriggerRequest"],
                rpc["TriggerReply"],
                timeout_s=timeout_s,
                settle_s=min(float(settle_s), 0.25),
            )

        return evaluate_start_runtime(rt_state, _trigger)
    except Exception as exc:
        return {
            "ok": False,
            "already_running": False,
            "lifecycle_state": None,
            "lifecycle_name": "",
            "message": f"start runtime RPC failed: {exc}",
        }


def _find_controller_cli(lejulab_root: str | None = None) -> Path | None:
    roots: list[Path] = []
    if lejulab_root:
        roots.append(Path(lejulab_root).expanduser())
    roots.append(Path.home() / "Lejulab_ARM")
    roots.append(Path.home() / "lejulab_platform")
    for root in roots:
        for rel in (
            "build/src/lejusdk/examples/vr_08_controller_cli",
            "installed/bin/vr_08_controller_cli",
        ):
            cand = root / rel
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
    return None


def send_controller_cli_command(
    command: str,
    *,
    cyclonedds_uri: str | None = None,
    lejulab_root: str | None = None,
    timeout_s: float = 5.0,
) -> tuple[bool, str]:
    """Run one non-interactive RPC command via LejuSDK `vr_08_controller_cli` (no joystick needed)."""
    cli = _find_controller_cli(lejulab_root)
    if cli is None:
        return False, "vr_08_controller_cli not found under ~/Lejulab_ARM"
    env_info = _configure_lejulab_cyclonedds_env(cyclonedds_uri, lejulab_root)
    env = dict(os.environ)
    if cyclonedds_uri:
        env["CYCLONEDDS_URI"] = str(cyclonedds_uri)
    else:
        stock_shm = Path("/etc/cyclonedds/cyclonedds_shm.xml")
        if stock_shm.is_file():
            env["CYCLONEDDS_URI"] = f"file://{stock_shm}"
        elif env_info.get("CYCLONEDDS_URI") and env_info["CYCLONEDDS_URI"] != "<default>":
            env["CYCLONEDDS_URI"] = env_info["CYCLONEDDS_URI"]
    lib_dirs: list[str] = []
    for root in (
        Path(lejulab_root).expanduser() if lejulab_root else Path.home() / "Lejulab_ARM",
        Path.home() / "Lejulab_ARM",
    ):
        for rel in (
            "installed/lib",
            "src/lejusdk/3rd_party/aarch64/cyclonedds-0.10.2/lib",
            "src/lejusdk/3rd_party/x86_64/cyclonedds-0.10.2/lib",
        ):
            p = root / rel
            if p.is_dir() and str(p) not in lib_dirs:
                lib_dirs.append(str(p))
    if env.get("LD_LIBRARY_PATH"):
        lib_dirs.append(env["LD_LIBRARY_PATH"])
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)

    clean_cmd = str(command).strip()
    if not clean_cmd:
        return False, "empty controller command"

    last_out = ""
    for attempt in range(2):
        settle_s = 0.5 if attempt == 0 else 0.9
        proc = None
        try:
            proc = subprocess.Popen(
                [str(cli)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            # Wait for CycloneDDS SEDP endpoint discovery before sending the RPC
            time.sleep(settle_s)
            stdout, stderr = proc.communicate(input=f"{clean_cmd}\nquit\n", timeout=float(timeout_s))
        except subprocess.TimeoutExpired:
            if proc is not None:
                proc.kill()
                proc.communicate()
            last_out = f"vr_08_controller_cli timed out after {timeout_s:.1f}s for {clean_cmd!r}"
            continue
        except OSError as exc:
            return False, f"failed to invoke vr_08_controller_cli: {exc}"

        combined = ((stdout or "") + ("\n" + stderr if stderr else "")).strip()
        last_out = combined
        ok = proc.returncode == 0 and ("Error:" not in combined) and ("Unknown command:" not in combined)
        if ok:
            return True, combined
        if "timeout" not in combined.lower():
            return False, combined
    return False, last_out


def _resolve_topic(args) -> str:
    if args.topic:
        return str(args.topic)
    return ARM_TRAJECTORY_TOPIC if args.mode in ("arm", "decoupled") else HEFT_REFERENCE_TOPIC


def _build_decoupled_cfg(args) -> DecoupledVelConfig:
    return DecoupledVelConfig(
        heading_mode=str(getattr(args, "heading_mode", "auto")),
        linear_scale=float(getattr(args, "vel_linear_scale", 1.0)),
        lateral_scale=float(getattr(args, "vel_lateral_scale", 1.0)),
        yaw_rate_scale=float(getattr(args, "vel_yaw_scale", 1.0)),
        yaw_kp=float(getattr(args, "vel_yaw_kp", 1.4)),
        yaw_ff_gain=float(getattr(args, "vel_yaw_ff", 0.25)),
        yaw_deadband_deg=float(getattr(args, "vel_yaw_deadband_deg", 8.0)),
        vel_ema_tau_s=float(getattr(args, "vel_ema_tau_s", 0.18)),
        yaw_ema_tau_s=float(getattr(args, "vel_yaw_ema_tau_s", 0.12)),
        deadband_vx_m_s=float(getattr(args, "vel_deadband_vx", 0.08)),
        deadband_vy_m_s=float(getattr(args, "vel_deadband_vy", 0.14)),
        deadband_wz_rad_s=float(getattr(args, "vel_deadband_wz", 0.18)),
        max_fwd_m_s=float(getattr(args, "vel_max_fwd", 0.55)),
        max_bwd_m_s=float(getattr(args, "vel_max_bwd", 0.35)),
        max_lat_m_s=float(getattr(args, "vel_max_lat", 0.30)),
        max_yaw_rad_s=float(getattr(args, "vel_max_yaw", 0.80)),
        max_raw_lin_speed_m_s=float(getattr(args, "vel_max_raw_lin", 2.0)),
        max_raw_yaw_rate_rad_s=float(getattr(args, "vel_max_raw_yaw", 4.0)),
        max_step_dt_s=float(getattr(args, "vel_max_step_dt_s", 0.15)),
        imu_stale_s=float(getattr(args, "imu_stale_s", 0.5)),
        lateral_suppress_vx_m_s=float(getattr(args, "vel_lateral_suppress_vx", 0.15)),
        lateral_suppress_wz_rad_s=float(getattr(args, "vel_lateral_suppress_wz", 0.25)),
        amp_linear_x_direct=not bool(getattr(args, "amp_linear_x_normalized", False)),
        amp_linear_x_scale=float(getattr(args, "amp_linear_x_scale", 0.75)),
        amp_linear_y_scale=float(getattr(args, "amp_linear_y_scale", 0.4)),
        amp_angular_z_scale=float(getattr(args, "amp_angular_z_scale", 1.2)),
    )


def _install_stop_handler() -> list[bool]:
    stop = [False]

    def _on_sig(_signum, _frame):
        stop[0] = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _on_sig)
    return stop


class RobanInteractiveController:
    """Thread-safe operator key state machine (`e` / `x` / `s` / `q` / `d`) for onboard Roban relay.

    Runs RPC calls (`switch heft_pico` / `switch amp` / `mode arm external` / `mode arm auto`) on a single
    background worker thread so the 50 Hz UDP -> local DDS loop never stalls during CycloneDDS SEDP discovery.
    """

    def __init__(
        self,
        *,
        mode: str,
        dry_run: bool = False,
        min_valid_ticks: int = 10,
        rpc_fn: Callable[[str], tuple[bool, str]] | None = None,
        emit_fn: Callable[[str], None] | None = None,
        async_rpc: bool = True,
    ) -> None:
        if mode not in ("heft", "arm", "decoupled"):
            raise ValueError(f"unsupported relay mode {mode!r}")
        self.mode = mode
        self.dry_run = bool(dry_run)
        self.min_valid_ticks = max(1, int(min_valid_ticks))
        self.activate_cmd = "mode arm external" if mode in ("arm", "decoupled") else "switch heft_pico"
        self.restore_cmd = "mode arm auto" if mode in ("arm", "decoupled") else "switch amp"
        self._rpc_fn = rpc_fn
        self._emit = emit_fn or (lambda msg: print(msg, flush=True))
        self._async_rpc = bool(async_rpc)

        self._lock = threading.Lock()
        self.phase: str = "STANDBY"
        self._busy: bool = False
        self._stop_requested: bool = False
        self._needs_restore_on_exit: bool = False
        self._restored: bool = False
        self._engage_generation: int = 0
        self._worker: threading.Thread | None = None
        self.history: list[str] = []

    @property
    def stop_requested(self) -> bool:
        with self._lock:
            return self._stop_requested

    @property
    def allow_arm_publish(self) -> bool:
        """In arm/decoupled modes, publish /rt/arm_trajectory only while engaging or actively tracking."""
        with self._lock:
            return self.phase in ("ENGAGING", "TRACK")

    @property
    def allow_vel_publish(self) -> bool:
        """In decoupled mode, publish non-zero /rt/cmd_vel ONLY once TRACK is active (after arm external RPC succeeds)."""
        with self._lock:
            return self.phase == "TRACK"

    @property
    def engage_generation(self) -> int:
        with self._lock:
            return self._engage_generation

    def banner(self) -> None:
        mode_desc = {
            "arm": "仅上肢 8-DoF (AMP arm)",
            "decoupled": "上下身解耦 (AMP 下半身速度/方向 + 上半身 8-DoF)",
            "heft": "全身 21-DoF (heft_pico)",
        }[self.mode]
        self._emit(
            f"[roban_wifi_relay] phase STANDBY | 模式={mode_desc}（保持安全待机 amp / arm auto）\n"
            f"[roban_wifi_relay] 操作按键：e=开始跟随 · x=暂停回amp · s=查板载状态 · q或d=安全退出"
            f"（首要急停：手柄摇杆随时接管 / X 切回 amp / LB+B 冻结双臂 / 机身急停）"
        )

    def _run_rpc_call(self, cmd: str) -> tuple[bool, str]:
        if self.dry_run:
            return True, f"dry-run: {cmd}"
        if self._rpc_fn is None:
            return False, "no RPC handler configured"
        return self._rpc_fn(cmd)

    def _dispatch_rpc(self, kind: str, cmd: str) -> None:
        def _worker() -> None:
            ok, out = self._run_rpc_call(cmd)
            last_line = out.splitlines()[-1].strip() if out else ""
            with self._lock:
                self._busy = False
                if kind == "engage":
                    if self._stop_requested:
                        return
                    if ok:
                        self.phase = "TRACK"
                        self._engage_generation += 1
                        self._restored = False
                        self.history.append(f"engage_ok:{cmd}")
                        msg = f"[roban_wifi_relay] phase TRACK | 已切入跟随 ({cmd}) {last_line}".rstrip()
                    else:
                        self.phase = "STANDBY"
                        self.history.append(f"engage_fail:{cmd}")
                        msg = f"[roban_wifi_relay] phase STANDBY | 切入失败 ({cmd}): {last_line}"
                elif kind == "disengage":
                    self.phase = "STANDBY"
                    if ok:
                        self._restored = True
                        self._needs_restore_on_exit = False
                        self.history.append(f"disengage_ok:{cmd}")
                        msg = f"[roban_wifi_relay] phase STANDBY | 已暂停并退回安全模式 ({cmd}) {last_line}".rstrip()
                    else:
                        self.history.append(f"disengage_fail:{cmd}")
                        msg = f"[roban_wifi_relay] phase STANDBY | 退回命令返回异常 ({cmd}): {last_line}"
                else:
                    self.history.append(f"status:{'ok' if ok else 'fail'}")
                    msg = f"[roban_wifi_relay] 板载状态 ({'OK' if ok else 'FAILED'}):\n{out or '(无输出)'}"
            self._emit(msg)

        if self._async_rpc:
            t = threading.Thread(target=_worker, name=f"roban_rpc_{kind}", daemon=True)
            with self._lock:
                self._worker = t
            t.start()
        else:
            _worker()

    def handle_command(self, raw_cmd: str, *, frame_valid: bool, consec_valid: int, reason: str) -> bool:
        """Process one operator line. Returns True if relay should exit."""
        key = str(raw_cmd or "").strip().lower()
        if not key:
            return False

        if key in ("d", "q", "quit", "exit"):
            with self._lock:
                self._stop_requested = True
                self.phase = "SAFE_STOP"
                self._needs_restore_on_exit = True
                self.history.append(f"stop:{key}")
            self._emit(
                f"[roban_wifi_relay] phase SAFE_STOP | 收到 {key!r}，正在退回安全模式 ({self.restore_cmd}) 并退出…"
            )
            return True

        if key == "x":
            with self._lock:
                if self._busy:
                    self._emit("[roban_wifi_relay] 上一条切换命令执行中，请稍候；急停请按 d 或手柄 X。")
                    return False
                self._busy = True
                self.phase = "DISENGAGING"
                self._needs_restore_on_exit = True
            self._emit(f"[roban_wifi_relay] phase DISENGAGING | 暂停跟随 -> {self.restore_cmd}")
            self._dispatch_rpc("disengage", self.restore_cmd)
            return False

        if key == "e":
            with self._lock:
                if self._busy:
                    self._emit("[roban_wifi_relay] 上一条切换命令执行中，请稍候。")
                    return False
                if not frame_valid or consec_valid < self.min_valid_ticks:
                    self.history.append(f"engage_refused:{reason}")
                    self._emit(
                        f"[roban_wifi_relay] 拒绝开始跟随 (e)：当前视觉参考不可用 "
                        f"(valid={int(frame_valid)}, streak={consec_valid}/{self.min_valid_ticks}, reason={reason})。"
                        f"请先确认人员站入视野且视觉进入 tracking。"
                    )
                    return False
                self._busy = True
                self.phase = "ENGAGING"
                self._needs_restore_on_exit = True
                self._restored = False
            self._emit(f"[roban_wifi_relay] phase ENGAGING | 开始跟随 -> {self.activate_cmd}")
            self._dispatch_rpc("engage", self.activate_cmd)
            return False

        if key in ("s", "status", "list"):
            with self._lock:
                if self._busy:
                    self._emit("[roban_wifi_relay] 上一条命令执行中，请稍候。")
                    return False
                self._busy = True
            self._dispatch_rpc("status", "list")
            return False

        self._emit(f"[roban_wifi_relay] 未知输入 {key!r}（可用：e=开始跟随 / x=暂停回amp / s=查状态 / q或d=安全退出）")
        return False

    def shutdown_restore(self, *, skip_restore: bool = False) -> tuple[bool, str]:
        """Wait for any in-flight RPC and ensure safe mode (`switch amp` / `mode arm auto`) is restored on exit."""
        with self._lock:
            worker = self._worker
            self._stop_requested = True
            self.phase = "SAFE_STOP"
        if worker is not None and worker.is_alive():
            worker.join(timeout=3.0)
        if skip_restore:
            return True, "skipped"
        with self._lock:
            already_clean = self._restored and not self._needs_restore_on_exit
        if already_clean:
            return True, "already_restored"
        ok, out = self._run_rpc_call(self.restore_cmd)
        with self._lock:
            if ok:
                self._restored = True
                self._needs_restore_on_exit = False
            self.history.append(f"shutdown_restore:{'ok' if ok else 'fail'}:{self.restore_cmd}")
        self._emit(
            f"[roban_wifi_relay] SAFE-RESTORE ({self.restore_cmd!r}) -> {'OK' if ok else 'FAILED'}"
        )
        return ok, out


def run_monitor(args) -> int:
    topic_name = _resolve_topic(args)
    vel_topic_name = str(getattr(args, "vel_topic", CMD_VEL_TOPIC) or CMD_VEL_TOPIC)
    is_decoupled = args.mode == "decoupled"
    # Fixed-size @final VelocityCmd / ImuData require CDR over local UDP (disable_shm=True) to interoperate
    # cleanly with C++ cyclonedds-cxx endpoints without iceoryx zero-copy raw-struct layout mismatch.
    env_info = _configure_lejulab_cyclonedds_env(args.cyclonedds_uri, args.lejulab_root, disable_shm=is_decoupled)
    dds = _load_dds_types()
    DomainParticipant = dds["DomainParticipant"]
    Topic = dds["Topic"]
    DataReader = dds["DataReader"]
    HeftReference = dds["HeftReference"]
    JointTrajectoryPoint = dds["JointTrajectoryPoint"]
    VelocityCmd = dds["VelocityCmd"]

    dp = DomainParticipant(int(args.domain_id))
    msg_cls = JointTrajectoryPoint if args.mode in ("arm", "decoupled") else HeftReference
    tp = Topic(dp, topic_name, msg_cls)
    reader = DataReader(dp, tp)
    vel_reader = DataReader(dp, Topic(dp, vel_topic_name, VelocityCmd)) if is_decoupled else None
    stop = _install_stop_handler()

    topic_desc = f"{topic_name} + {vel_topic_name}" if is_decoupled else topic_name
    print(
        f"[roban_wifi_relay] MONITOR mode={args.mode} local DDS domain={args.domain_id} topic={topic_desc} "
        f"uri={env_info['CYCLONEDDS_URI']}",
        flush=True,
    )
    t0 = time.monotonic()
    last_print = t0
    print_period = 1.0 / float(args.print_hz) if float(args.print_hz) > 0.0 else 0.5
    win_count = 0
    vel_win_count = 0
    total = 0
    vel_total = 0
    n_valid = 0
    n_invalid = 0
    last_msg = None
    last_vel_msg = None
    try:
        while not stop[0]:
            now = time.monotonic()
            if args.duration_s is not None and (now - t0) >= float(args.duration_s):
                break
            for msg in reader.take(64):
                if not isinstance(msg, msg_cls):
                    continue
                win_count += 1
                total += 1
                if args.mode in ("arm", "decoupled"):
                    n_valid += 1
                elif msg.valid:
                    n_valid += 1
                else:
                    n_invalid += 1
                last_msg = msg
            if vel_reader is not None:
                for vmsg in vel_reader.take(64):
                    if not isinstance(vmsg, VelocityCmd):
                        continue
                    vel_win_count += 1
                    vel_total += 1
                    last_vel_msg = vmsg
            if (now - last_print) >= print_period:
                dt_win = max(now - last_print, 1e-6)
                hz = win_count / dt_win
                if is_decoupled:
                    vhz = vel_win_count / dt_win
                    vel_str = (
                        f"vel_rx={vhz:5.1f}Hz({vel_total}) wire=({last_vel_msg.linear_x:+.2f},{last_vel_msg.linear_y:+.2f},{last_vel_msg.angular_z:+.2f})"
                        if last_vel_msg is not None
                        else f"vel=waiting({vel_topic_name})"
                    )
                    if last_msg is not None and len(last_msg.q) >= N_ARM_JOINTS:
                        qdeg = [math.degrees(x) for x in last_msg.q]
                        arm_str = (
                            f"arm_rx={hz:5.1f}Hz({total}) L=[{qdeg[0]:+5.1f},{qdeg[1]:+5.1f},{qdeg[2]:+5.1f},{qdeg[3]:+5.1f}] "
                            f"R=[{qdeg[4]:+5.1f},{qdeg[5]:+5.1f},{qdeg[6]:+5.1f},{qdeg[7]:+5.1f}]deg"
                        )
                    else:
                        arm_str = f"arm=waiting({topic_name})"
                    print(f"[dds-monitor] {vel_str} | {arm_str}", flush=True)
                elif last_msg is None:
                    print(f"[dds-monitor] waiting on {topic_name} (total=0)", flush=True)
                elif args.mode == "arm":
                    qdeg = [math.degrees(x) for x in last_msg.q]
                    print(
                        f"[dds-monitor] rx={hz:5.1f}Hz total={total} dof={len(last_msg.q)} v_len={len(last_msg.v)} "
                        f"L=[{qdeg[0]:+5.1f},{qdeg[1]:+5.1f},{qdeg[2]:+5.1f},{qdeg[3]:+5.1f}]deg "
                        f"R=[{qdeg[4]:+5.1f},{qdeg[5]:+5.1f},{qdeg[6]:+5.1f},{qdeg[7]:+5.1f}]deg",
                        flush=True,
                    )
                else:
                    waist_deg = math.degrees(last_msg.q[0]) if len(last_msg.q) == N_ROBAN_JOINTS else math.nan
                    print(
                        f"[dds-monitor] rx={hz:5.1f}Hz total={total} (valid={n_valid} invalid={n_invalid}) "
                        f"seq={last_msg.seq} epoch={last_msg.calibration_epoch} ver={last_msg.robot_version} "
                        f"valid={int(last_msg.valid)} cal={int(last_msg.calibrated)} "
                        f"z={last_msg.root_pos[2]:.3f}m waist_heft={waist_deg:+5.1f}deg",
                        flush=True,
                    )
                win_count = 0
                vel_win_count = 0
                last_print = now
            time.sleep(0.005)
    finally:
        print(
            f"[roban_wifi_relay] monitor finished: total={total} vel_total={vel_total} valid={n_valid} invalid={n_invalid}",
            flush=True,
        )
    return 0


def run_relay(args) -> int:
    topic_name = _resolve_topic(args)
    vel_topic_name = str(getattr(args, "vel_topic", CMD_VEL_TOPIC) or CMD_VEL_TOPIC)
    imu_topic_name = str(getattr(args, "imu_topic", IMU_STATE_TOPIC) or IMU_STATE_TOPIC)
    is_decoupled = args.mode == "decoupled"
    rate_hz = float(args.rate_hz)
    if not (math.isfinite(rate_hz) and rate_hz > 0.0):
        raise ValueError(f"--rate-hz must be > 0, got {rate_hz}")
    dt = 1.0 / rate_hz
    print_period = 1.0 / float(args.print_hz) if float(args.print_hz) > 0.0 else math.inf

    decoupled_cfg = _build_decoupled_cfg(args) if is_decoupled else None
    vel_tracker = DecoupledVelocityTracker(decoupled_cfg) if decoupled_cfg is not None else None

    # Unique per-process uint32 epoch base so restarting the relay always resets
    # LiveHeftReferenceProvider's last_seq_ on the first frame.
    session_epoch_base = ((int(time.time()) & 0x00FFFFFF) << 8)
    core = RobanUdpRelayCore(
        bus_name=args.bus_name,
        robot_version=args.robot_version,
        max_age_s=float(args.max_age_ms) * 1e-3,
        owner_lease_s=float(args.owner_lease_s),
        time_mode=args.time_mode,
        initial_epoch=session_epoch_base,
        rate_hz=rate_hz,
        enable_slew_guard=(args.mode == "heft"),
        heft_max_root_rot_rad_s=float(args.heft_max_rot_rad_s),
        heft_resume_root_rot_rad_s=float(args.heft_resume_rot_rad_s),
        heft_max_root_pos_m_s=float(args.heft_max_pos_m_s),
        heft_resume_root_pos_m_s=float(args.heft_resume_pos_m_s),
        heft_max_joint_vel_rad_s=float(args.heft_max_joint_vel_rad_s),
        heft_resume_joint_vel_rad_s=float(args.heft_resume_joint_vel_rad_s),
    )

    writer = None
    vel_writer = None
    imu_reader = None
    HeftReference = None
    JointTrajectoryPoint = None
    VelocityCmd = None
    ImuData = None
    env_info = {"CYCLONEDDS_URI": "<dry-run>"}
    if not args.dry_run:
        # In decoupled mode, fixed-size @final VelocityCmd (/rt/cmd_vel) & ImuData (/rt/imu_state) must use
        # CDR over local UDP (disable_shm=True) rather than iceoryx zero-copy SHM layout.
        env_info = _configure_lejulab_cyclonedds_env(
            args.cyclonedds_uri,
            args.lejulab_root,
            disable_shm=is_decoupled,
        )
        dds = _load_dds_types()
        DomainParticipant = dds["DomainParticipant"]
        Topic = dds["Topic"]
        DataWriter = dds["DataWriter"]
        DataReader = dds["DataReader"]
        Qos = dds["Qos"]
        Policy = dds["Policy"]
        HeftReference = dds["HeftReference"]
        JointTrajectoryPoint = dds["JointTrajectoryPoint"]
        VelocityCmd = dds["VelocityCmd"]
        ImuData = dds["ImuData"]

        dp = DomainParticipant(int(args.domain_id))
        msg_cls = JointTrajectoryPoint if args.mode in ("arm", "decoupled") else HeftReference
        tp = Topic(dp, topic_name, msg_cls)
        writer = DataWriter(dp, tp)
        if is_decoupled:
            vel_writer = DataWriter(dp, Topic(dp, vel_topic_name, VelocityCmd))
            if decoupled_cfg is not None and decoupled_cfg.heading_mode != "yaw_rate":
                # Matches Lejulab_ARM dds_communicator.cpp makeBestEffortQos() on /rt/imu_state.
                imu_qos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(8))
                imu_reader = DataReader(dp, Topic(dp, imu_topic_name, ImuData), qos=imu_qos)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
    except OSError:
        pass
    sock.setblocking(False)
    sock.bind((args.bind, int(args.port)))
    bound_port = int(sock.getsockname()[1])
    stop = _install_stop_handler()

    dds_desc = (
        f"local DDS domain={args.domain_id} arm={topic_name} vel={vel_topic_name}"
        + (f" imu={imu_topic_name}" if imu_reader is not None else " imu=off")
        if is_decoupled
        else f"local DDS domain={args.domain_id} topic={topic_name}"
    )
    print(
        f"[roban_wifi_relay] mode={args.mode} UDP {args.bind}:{bound_port} (bus={args.bus_name}, 552 B) -> "
        f"{'DRY-RUN' if args.dry_run else dds_desc} "
        f"rate={rate_hz:.1f}Hz max_age={args.max_age_ms:.0f}ms uri={env_info['CYCLONEDDS_URI']}",
        flush=True,
    )
    if args.mode == "arm":
        print(
            "[roban_wifi_relay] ARM SAFETY: publishes 8-DoF rad with EMPTY v=[]/acc=[] (keeps AMP min-jerk approach, "
            "5 Hz LPF, and 2.0 rad/s speed limit active); holds silently on stale/invalid frames. "
            "Toggle arms with joystick LB+Y (LB+B freezes arms).",
            flush=True,
        )
    elif is_decoupled and decoupled_cfg is not None:
        print(
            f"[roban_wifi_relay] DECOUPLED SAFETY: lower-body AMP /rt/cmd_vel (heading={decoupled_cfg.heading_mode}, "
            f"max_fwd={decoupled_cfg.max_fwd_m_s:.2f} max_bwd={decoupled_cfg.max_bwd_m_s:.2f} "
            f"max_lat={decoupled_cfg.max_lat_m_s:.2f} m/s, max_yaw={decoupled_cfg.max_yaw_rad_s:.2f} rad/s) + "
            f"upper-body 8-DoF /rt/arm_trajectory (empty v/acc). Joy priority (kJoy=0) ALWAYS overrides /rt/cmd_vel "
            f"(kExternal=3); stale/invalid/pause emits immediate zero VelocityCmd.",
            flush=True,
        )

    def _emit_heft(f: HeftOutFrame) -> None:
        if writer is not None and HeftReference is not None:
            writer.write(
                HeftReference(
                    header_sec=f.header_sec,
                    header_nanosec=f.header_nanosec,
                    schema_version=f.schema_version,
                    robot_version=f.robot_version,
                    seq=f.seq,
                    calibration_epoch=f.calibration_epoch,
                    capture_timestamp_ms=f.capture_timestamp_ms,
                    valid=f.valid,
                    calibrated=f.calibrated,
                    root_pos=f.root_pos,
                    root_quat=f.root_quat,
                    q=f.q,
                    qd=f.qd,
                )
            )

    def _emit_arm(f: HeftOutFrame) -> list[float] | None:
        if not f.valid:
            return None
        q_arm = extract_safe_arm_q(f.q, margin_rad=float(args.arm_limit_margin_rad))
        if writer is not None and JointTrajectoryPoint is not None:
            # IMPORTANT: keep v=[] and acc=[] empty! Non-empty v bypasses MultiModeArmController's
            # 5 Hz low-pass filter and 2.0 rad/s VelocityLimitedGenerator (multi_mode_arm_controller.cpp:228).
            writer.write(
                JointTrajectoryPoint(
                    header_sec=f.header_sec,
                    header_nanosec=f.header_nanosec,
                    q=q_arm,
                    v=[],
                    acc=[],
                )
            )
        return q_arm

    def _emit_vel(header_sec: int, header_nanosec: int, wire_x: float, wire_y: float, wire_z: float) -> None:
        if vel_writer is not None and VelocityCmd is not None:
            vel_writer.write(
                VelocityCmd(
                    header_sec=int(header_sec),
                    header_nanosec=int(header_nanosec),
                    linear_x=float(wire_x),
                    linear_y=float(wire_y),
                    angular_z=float(wire_z),
                )
            )

    t0 = time.monotonic()
    next_tick = t0
    last_print = t0
    n_pub = 0
    n_vel_pub = 0
    n_valid = 0
    n_invalid = 0
    last_arm_q: list[float] = [0.0] * N_ARM_JOINTS
    last_vel_cmd: DecoupledVelCmd | None = None
    last_imu_quat: tuple[float, float, float, float] | None = None
    last_imu_rx_mono: float = -math.inf

    interactive = bool(getattr(args, "interactive", False))
    auto_activate = bool(getattr(args, "auto_activate", False)) and not bool(args.dry_run) and not interactive
    activate_ticks = int(
        getattr(args, "activate_ticks", 0)
        or (10 if args.mode in ("arm", "decoupled") else (10 if interactive else 25))
    )
    activate_cmd = "mode arm external" if args.mode in ("arm", "decoupled") else "switch heft_pico"
    restore_cmd = "mode arm auto" if args.mode in ("arm", "decoupled") else "switch amp"
    consec_valid = 0
    activation_started = False
    activated_ok = [False]
    activate_thread: threading.Thread | None = None
    last_engage_gen = -1
    was_vel_allowed = False

    interactive_ctrl: RobanInteractiveController | None = None
    cmd_q: queue.Queue[str | None] | None = None
    if interactive:
        def _rpc_call(cmd: str) -> tuple[bool, str]:
            return send_controller_cli_command(
                cmd,
                cyclonedds_uri=args.cyclonedds_uri,
                lejulab_root=args.lejulab_root,
            )

        interactive_ctrl = RobanInteractiveController(
            mode=args.mode,
            dry_run=bool(args.dry_run),
            min_valid_ticks=activate_ticks,
            rpc_fn=_rpc_call,
            async_rpc=True,
        )
        interactive_ctrl.banner()
        cmd_q = queue.Queue()

        def _stdin_reader() -> None:
            try:
                for line in sys.stdin:
                    cmd_q.put(line)
            except Exception:
                pass
            finally:
                cmd_q.put(None)

        threading.Thread(target=_stdin_reader, name="roban_stdin_reader", daemon=True).start()
    elif auto_activate:
        print(
            f"[roban_wifi_relay] AUTO-ACTIVATE armed: will run {activate_cmd!r} via RPC after "
            f"{activate_ticks} consecutive valid ticks, and restore {restore_cmd!r} on exit "
            f"(joystick/e-stop remains independent emergency override).",
            flush=True,
        )

    def _trigger_auto_activate() -> None:
        ok, out = send_controller_cli_command(
            activate_cmd,
            cyclonedds_uri=args.cyclonedds_uri,
            lejulab_root=args.lejulab_root,
        )
        activated_ok[0] = ok
        status_tag = "OK" if ok else "FAILED"
        last_line = out.splitlines()[-1] if out else ""
        print(f"[roban_wifi_relay] AUTO-ACTIVATE ({activate_cmd!r}) -> {status_tag} {last_line}", flush=True)

    last_frame_valid = False
    standby_ready_notified = False
    try:
        while not stop[0]:
            # Drain incoming UDP packets up to next 50 Hz tick deadline
            while True:
                if cmd_q is not None and interactive_ctrl is not None:
                    while True:
                        try:
                            raw_line = cmd_q.get_nowait()
                        except queue.Empty:
                            break
                        if raw_line is None:
                            print("[roban_wifi_relay] phase SAFE_STOP | stdin EOF，正在退回安全模式并退出…", flush=True)
                            stop[0] = True
                            break
                        if interactive_ctrl.handle_command(
                            raw_line,
                            frame_valid=last_frame_valid,
                            consec_valid=consec_valid,
                            reason=core.last_reason,
                        ):
                            stop[0] = True
                            break
                if stop[0]:
                    break
                now = time.monotonic()
                if args.duration_s is not None and (now - t0) >= float(args.duration_s):
                    stop[0] = True
                    break
                rem = next_tick - now
                if rem <= 0.0:
                    break
                rlist, _, _ = select.select([sock], [], [], min(rem, 0.005))
                if rlist:
                    for _ in range(256):
                        try:
                            raw, peer = sock.recvfrom(2048)
                        except (BlockingIOError, InterruptedError):
                            break
                        core.ingest_datagram(raw, time.monotonic(), peer)

            if stop[0]:
                break

            # Final non-blocking drain immediately before building this tick's output frame
            for _ in range(256):
                try:
                    raw, peer = sock.recvfrom(2048)
                except (BlockingIOError, InterruptedError):
                    break
                core.ingest_datagram(raw, time.monotonic(), peer)

            now_tick = time.monotonic()

            if imu_reader is not None and ImuData is not None:
                try:
                    for imu_msg in imu_reader.take(64):
                        if isinstance(imu_msg, ImuData) and len(imu_msg.quat) == 4:
                            last_imu_quat = (
                                float(imu_msg.quat[0]),
                                float(imu_msg.quat[1]),
                                float(imu_msg.quat[2]),
                                float(imu_msg.quat[3]),
                            )
                            last_imu_rx_mono = now_tick
                except Exception:
                    pass

            frame, age_s = core.build_frame(now_tick)
            last_frame_valid = bool(frame.valid)
            if frame.valid:
                consec_valid += 1
            else:
                consec_valid = 0

            if args.mode == "arm":
                arm_allowed = True if interactive_ctrl is None else interactive_ctrl.allow_arm_publish
                if arm_allowed:
                    sent_arm = _emit_arm(frame)
                    if sent_arm is not None:
                        last_arm_q = sent_arm
                        n_pub += 1
                        n_valid += 1
                    else:
                        n_invalid += 1
                else:
                    if frame.valid:
                        last_arm_q = extract_safe_arm_q(frame.q, margin_rad=float(args.arm_limit_margin_rad))
                        n_valid += 1
                    else:
                        n_invalid += 1
            elif is_decoupled and vel_tracker is not None:
                arm_allowed = True if interactive_ctrl is None else interactive_ctrl.allow_arm_publish
                if interactive_ctrl is not None:
                    vel_allowed = interactive_ctrl.allow_vel_publish
                    cur_gen = interactive_ctrl.engage_generation
                    if cur_gen != last_engage_gen:
                        vel_tracker.reset()
                        last_engage_gen = cur_gen
                elif auto_activate:
                    vel_allowed = bool(activated_ok[0])
                else:
                    vel_allowed = True

                imu_age_s = (now_tick - last_imu_rx_mono) if last_imu_quat is not None else math.inf
                cap_s = core.latest_capture_s
                if not math.isfinite(cap_s):
                    cap_s = now_tick

                if arm_allowed:
                    sent_arm = _emit_arm(frame)
                    if sent_arm is not None:
                        last_arm_q = sent_arm
                        n_pub += 1
                        n_valid += 1
                    else:
                        n_invalid += 1
                else:
                    if frame.valid:
                        last_arm_q = extract_safe_arm_q(frame.q, margin_rad=float(args.arm_limit_margin_rad))
                        n_valid += 1
                    else:
                        n_invalid += 1

                if vel_allowed:
                    vcmd = vel_tracker.update(
                        frame,
                        t_capture_s=cap_s,
                        imu_quat_wxyz=last_imu_quat,
                        imu_age_s=imu_age_s,
                    )
                    last_vel_cmd = vcmd
                    _emit_vel(frame.header_sec, frame.header_nanosec, vcmd.wire_x, vcmd.wire_y, vcmd.wire_z)
                    n_vel_pub += 1
                else:
                    if was_vel_allowed:
                        # Immediately command zero velocity on pause/disengage instead of waiting 0.5 s timeout.
                        _emit_vel(frame.header_sec, frame.header_nanosec, 0.0, 0.0, 0.0)
                        n_vel_pub += 1
                        vel_tracker.reset()
                    last_vel_cmd = None
                was_vel_allowed = vel_allowed
            else:
                _emit_heft(frame)
                n_pub += 1
                if frame.valid:
                    n_valid += 1
                else:
                    n_invalid += 1

            if auto_activate and not activation_started and consec_valid >= activate_ticks:
                activation_started = True
                activate_thread = threading.Thread(target=_trigger_auto_activate, name="roban_auto_activate", daemon=True)
                activate_thread.start()
            elif interactive_ctrl is not None:
                if interactive_ctrl.phase == "STANDBY" and consec_valid >= activate_ticks and not standby_ready_notified:
                    standby_ready_notified = True
                    print(
                        f"[roban_wifi_relay] 视觉参考已就绪 (valid=1)，输入 e 回车开始跟随"
                        f"（{interactive_ctrl.activate_cmd}；x=暂停回amp / q或d=退出）",
                        flush=True,
                    )
                elif interactive_ctrl.phase != "STANDBY" or not frame.valid:
                    standby_ready_notified = False

            if (now_tick - last_print) >= print_period:
                st = core.stats()
                ex = st["excess_delay_ms"]
                age_ms = age_s * 1e3 if math.isfinite(age_s) else math.nan
                ph_tag = f" phase={interactive_ctrl.phase}" if interactive_ctrl is not None else ""
                if args.mode == "arm":
                    ad = [math.degrees(x) for x in last_arm_q]
                    print(
                        f"[arm-relay]{ph_tag} tx={n_pub} (ok={n_valid} hold={n_invalid}) valid={int(frame.valid)} "
                        f"reason={core.last_reason} age={age_ms:5.1f}ms rx={st['accepted']} miss={st['missing']} "
                        f"L=[{ad[0]:+5.1f},{ad[1]:+5.1f},{ad[2]:+5.1f},{ad[3]:+5.1f}] "
                        f"R=[{ad[4]:+5.1f},{ad[5]:+5.1f},{ad[6]:+5.1f},{ad[7]:+5.1f}]deg peer={st['peer']}",
                        flush=True,
                    )
                elif is_decoupled:
                    ad = [math.degrees(x) for x in last_arm_q]
                    imu_age_s = (now_tick - last_imu_rx_mono) if last_imu_quat is not None else math.inf
                    ry = _yaw_from_quat_wxyz(last_imu_quat) if (last_imu_quat is not None and imu_age_s <= (decoupled_cfg.imu_stale_s if decoupled_cfg else 0.5)) else None
                    imu_tag = f"OK({math.degrees(ry):+.1f}deg)" if ry is not None else "NONE"
                    if last_vel_cmd is not None:
                        ye = f"{last_vel_cmd.yaw_err_deg:+.1f}deg" if math.isfinite(last_vel_cmd.yaw_err_deg) else "n/a"
                        vel_tag = (
                            f"v=({last_vel_cmd.vx_m_s:+.2f},{last_vel_cmd.vy_m_s:+.2f},{last_vel_cmd.wz_rad_s:+.2f}) "
                            f"wire=({last_vel_cmd.wire_x:+.2f},{last_vel_cmd.wire_y:+.2f},{last_vel_cmd.wire_z:+.2f}) "
                            f"hdg={last_vel_cmd.heading_source}(err={ye})"
                        )
                    else:
                        vel_tag = "v=STANDBY"
                    print(
                        f"[decoupled-relay]{ph_tag} arm_tx={n_pub} vel_tx={n_vel_pub} valid={int(frame.valid)} "
                        f"reason={core.last_reason} age={age_ms:5.1f}ms rx={st['accepted']} miss={st['missing']} "
                        f"imu={imu_tag} {vel_tag} "
                        f"L=[{ad[0]:+5.1f},{ad[1]:+5.1f},{ad[2]:+5.1f},{ad[3]:+5.1f}] "
                        f"R=[{ad[4]:+5.1f},{ad[5]:+5.1f},{ad[6]:+5.1f},{ad[7]:+5.1f}]deg peer={st['peer']}",
                        flush=True,
                    )
                else:
                    slew_tag = f" slew={st['slew_clamped']}(max={st['max_clamped_rot_deg']:.1f}deg)" if st["slew_clamped"] else ""
                    print(
                        f"[relay]{ph_tag} pub={n_pub} (ok={n_valid} hold={n_invalid}) valid={int(frame.valid)} "
                        f"reason={core.last_reason} age={age_ms:5.1f}ms rx={st['accepted']} miss={st['missing']} "
                        f"delay_ms(p50={ex['p50']}/p99={ex['p99']}/max={ex['max']}) "
                        f"waist_heft={math.degrees(frame.q[0]):+5.1f}deg{slew_tag} peer={st['peer']}",
                        flush=True,
                    )
                last_print = now_tick

            next_tick += dt
            if next_tick < now_tick - 5.0 * dt:
                next_tick = now_tick
    finally:
        if args.mode == "heft":
            for _ in range(3):
                try:
                    _emit_heft(core.make_invalid_frame(reason="shutdown"))
                    time.sleep(0.01)
                except Exception:
                    break
        elif is_decoupled:
            for _ in range(3):
                try:
                    sec, nsec, _ = core._wall_stamp()
                    _emit_vel(sec, nsec, 0.0, 0.0, 0.0)
                    time.sleep(0.01)
                except Exception:
                    break
        if activate_thread is not None and activate_thread.is_alive():
            activate_thread.join(timeout=2.0)
        if interactive_ctrl is not None:
            interactive_ctrl.shutdown_restore(skip_restore=bool(getattr(args, "no_auto_restore", False)))
        elif auto_activate and activation_started and not getattr(args, "no_auto_restore", False):
            ok, out = send_controller_cli_command(
                restore_cmd,
                cyclonedds_uri=args.cyclonedds_uri,
                lejulab_root=args.lejulab_root,
            )
            print(
                f"[roban_wifi_relay] AUTO-RESTORE ({restore_cmd!r}) -> {'OK' if ok else 'FAILED'}",
                flush=True,
            )
        sock.close()
        st = core.stats()
        ex = st["excess_delay_ms"]
        print(
            f"[roban_wifi_relay] mode={args.mode} stopped cleanly: pub={n_pub} vel_pub={n_vel_pub} "
            f"valid={n_valid} hold={n_invalid} udp_rx={st['accepted']}/{st['datagrams']} "
            f"missing={st['missing']} crc_bad={st['crc_bad']} bad_layout={st['bad_layout']} "
            f"delay_ms(p50={ex['p50']}/p99={ex['p99']}/max={ex['max']}) drift_ppm={st['drift_ppm']}",
            flush=True,
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="roban_wifi_relay.py",
        description="Self-contained Roban S17 onboard Wi-Fi UDP -> local CycloneDDS relay "
                    "(HEFT whole-body, AMP arm-only, or AMP decoupled velocity/heading + arm tracking)",
    )
    ap.add_argument(
        "--ctl",
        default=None,
        metavar="CMD",
        help="run a one-shot LejuSDK RPC controller command (e.g. 'list', 'mode arm external', 'mode arm auto', "
             "'mode arm keep', 'switch heft_pico', 'switch amp') and exit",
    )
    ap.add_argument(
        "--runtime-state",
        action="store_true",
        help="query onboard GetRuntimeState (+ GetControllerState) via local SHM CycloneDDS, print JSON, and exit",
    )
    ap.add_argument(
        "--start-runtime",
        action="store_true",
        help="trigger onboard ControllerService/StartRuntime when lifecycle is WaitingForStart (stand up to amp), "
             "print JSON, and exit",
    )
    ap.add_argument(
        "--rpc-timeout-s",
        type=float,
        default=2.0,
        help="timeout in seconds for --runtime-state / --start-runtime DDS RPC calls (default: 2.0)",
    )
    ap.add_argument(
        "--rpc-settle-s",
        type=float,
        default=0.4,
        help="SEDP discovery wait in seconds before sending one-shot DDS RPC requests (default: 0.4)",
    )
    ap.add_argument(
        "--mode",
        choices=("heft", "arm", "decoupled"),
        default="heft",
        help="output DDS mode: 'heft' -> /rt/pico/heft_reference (21-DoF whole-body), "
             "'arm' -> /rt/arm_trajectory (8-DoF arm under AMP), "
             "'decoupled' -> /rt/cmd_vel (AMP lower-body velocity/heading) + /rt/arm_trajectory (8-DoF arm)",
    )
    ap.add_argument(
        "--interactive",
        action="store_true",
        help="start in safe STANDBY (amp / arm auto) and read line commands on stdin: "
             "'e' engage tracking, 'x' pause back to amp / arm auto, 's' onboard status, 'q'/'d' safe restore & exit",
    )
    ap.add_argument(
        "--auto-activate",
        action="store_true",
        help="automatically switch controller/arm mode via RPC once valid stream stabilizes "
             "('mode arm external' for --mode arm/decoupled; 'switch heft_pico' for --mode heft), "
             "and restore ('mode arm auto' / 'switch amp') on clean exit",
    )
    ap.add_argument(
        "--activate-ticks",
        type=int,
        default=0,
        help="consecutive valid 50 Hz ticks required before --auto-activate triggers (default: 10 arm/decoupled / 25 heft)",
    )
    ap.add_argument(
        "--no-auto-restore",
        action="store_true",
        help="with --auto-activate, skip automatic 'mode arm auto' / 'switch amp' on exit",
    )
    ap.add_argument("--bind", default="0.0.0.0", help="UDP listen address (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=DEFAULT_ROBAN_UDP_PORT, help=f"UDP listen port (default: {DEFAULT_ROBAN_UDP_PORT})")
    ap.add_argument("--bus-name", default=DEFAULT_ROBAN_BUS_NAME, help=f"expected UDP bus_id name (default: {DEFAULT_ROBAN_BUS_NAME})")
    ap.add_argument(
        "--topic",
        default=None,
        help=f"local CycloneDDS topic (default: {HEFT_REFERENCE_TOPIC} for --mode heft, {ARM_TRAJECTORY_TOPIC} for --mode arm/decoupled)",
    )
    ap.add_argument("--vel-topic", default=CMD_VEL_TOPIC, help=f"decoupled velocity DDS topic (default: {CMD_VEL_TOPIC})")
    ap.add_argument("--imu-topic", default=IMU_STATE_TOPIC, help=f"decoupled robot IMU DDS topic (default: {IMU_STATE_TOPIC})")
    ap.add_argument(
        "--heading-mode",
        choices=("auto", "imu_closed_loop", "yaw_rate"),
        default="auto",
        help="decoupled heading tracking mode: 'auto' (IMU closed-loop if /rt/imu_state fresh else yaw_rate), "
             "'imu_closed_loop', or 'yaw_rate' (default: auto)",
    )
    ap.add_argument("--vel-linear-scale", type=float, default=1.0, help="decoupled forward/back speed scale on leg-scaled root velocity (default: 1.0)")
    ap.add_argument("--vel-lateral-scale", type=float, default=1.0, help="decoupled lateral speed scale on leg-scaled root velocity (default: 1.0)")
    ap.add_argument("--vel-yaw-scale", type=float, default=1.0, help="decoupled open-loop yaw-rate scale (default: 1.0)")
    ap.add_argument("--vel-yaw-kp", type=float, default=1.4, help="decoupled closed-loop heading P gain in (rad/s)/rad (default: 1.4)")
    ap.add_argument("--vel-yaw-ff", type=float, default=0.25, help="decoupled closed-loop heading feedforward yaw-rate gain (default: 0.25)")
    ap.add_argument("--vel-yaw-deadband-deg", type=float, default=8.0, help="decoupled closed-loop heading deadband in deg (default: 8.0)")
    ap.add_argument("--vel-ema-tau-s", type=float, default=0.18, help="decoupled linear/yaw-rate EMA time constant in s (default: 0.18)")
    ap.add_argument("--vel-yaw-ema-tau-s", type=float, default=0.12, help="decoupled human heading angle EMA time constant in s (default: 0.12)")
    ap.add_argument("--vel-deadband-vx", type=float, default=0.08, help="decoupled forward/back velocity deadband in m/s (default: 0.08)")
    ap.add_argument("--vel-deadband-vy", type=float, default=0.14, help="decoupled lateral velocity deadband in m/s (default: 0.14)")
    ap.add_argument("--vel-deadband-wz", type=float, default=0.18, help="decoupled yaw-rate deadband in rad/s (default: 0.18)")
    ap.add_argument("--vel-max-fwd", type=float, default=0.55, help="decoupled max forward cmd in m/s (default: 0.55)")
    ap.add_argument("--vel-max-bwd", type=float, default=0.35, help="decoupled max backward cmd in m/s (default: 0.35)")
    ap.add_argument("--vel-max-lat", type=float, default=0.30, help="decoupled max lateral cmd in m/s (default: 0.30)")
    ap.add_argument("--vel-max-yaw", type=float, default=0.80, help="decoupled max yaw rate cmd in rad/s (default: 0.80)")
    ap.add_argument("--vel-max-raw-lin", type=float, default=2.0, help="decoupled raw linear speed spike clip in m/s (default: 2.0)")
    ap.add_argument("--vel-max-raw-yaw", type=float, default=4.0, help="decoupled raw yaw-rate spike clip in rad/s (default: 4.0)")
    ap.add_argument("--vel-max-step-dt-s", type=float, default=0.15, help="decoupled max capture gap before re-seeding in s (default: 0.15)")
    ap.add_argument("--imu-stale-s", type=float, default=0.5, help="decoupled robot IMU freshness cutoff in s (default: 0.5)")
    ap.add_argument("--vel-lateral-suppress-vx", type=float, default=0.15, help="suppress lateral cmd when |vx| exceeds this m/s (default: 0.15)")
    ap.add_argument("--vel-lateral-suppress-wz", type=float, default=0.25, help="suppress lateral cmd when |wz| exceeds this rad/s (default: 0.25)")
    ap.add_argument("--amp-linear-x-normalized", action="store_true", help="divide wire linear_x by --amp-linear-x-scale (for AMP configs with forward_direct=false)")
    ap.add_argument("--amp-linear-x-scale", type=float, default=0.75, help="AMP linear_x scale when --amp-linear-x-normalized is set (default: 0.75)")
    ap.add_argument("--amp-linear-y-scale", type=float, default=0.4, help="AMP velocity_scale.walking.linear_y divisor (default: 0.4)")
    ap.add_argument("--amp-angular-z-scale", type=float, default=1.2, help="AMP velocity_scale.walking.angular_z divisor (default: 1.2)")
    ap.add_argument("--domain-id", type=int, default=0, help="local CycloneDDS domain ID (default: 0)")
    ap.add_argument("--robot-version", default=ROBAN_S17_ROBOT_VERSION, help=f"IDL robot_version (default: {ROBAN_S17_ROBOT_VERSION})")
    ap.add_argument("--rate-hz", type=float, default=50.0, help="local DDS publish rate in Hz (default: 50.0)")
    ap.add_argument("--max-age-ms", type=float, default=100.0, help="stale reference cutoff in ms (default: 100.0)")
    ap.add_argument(
        "--heft-max-rot-rad-s",
        type=float,
        default=DEFAULT_HEFT_MAX_ROOT_ROT_RAD_S,
        help=f"HEFT continuous root rotation slew limit in rad/s (0 disables; default: {DEFAULT_HEFT_MAX_ROOT_ROT_RAD_S})",
    )
    ap.add_argument(
        "--heft-resume-rot-rad-s",
        type=float,
        default=DEFAULT_HEFT_RESUME_ROOT_ROT_RAD_S,
        help=f"HEFT post-gap resume root rotation slew limit in rad/s (default: {DEFAULT_HEFT_RESUME_ROOT_ROT_RAD_S})",
    )
    ap.add_argument(
        "--heft-max-pos-m-s",
        type=float,
        default=DEFAULT_HEFT_MAX_ROOT_POS_M_S,
        help=f"HEFT continuous root position slew limit in m/s (0 disables; default: {DEFAULT_HEFT_MAX_ROOT_POS_M_S})",
    )
    ap.add_argument(
        "--heft-resume-pos-m-s",
        type=float,
        default=DEFAULT_HEFT_RESUME_ROOT_POS_M_S,
        help=f"HEFT post-gap resume root position slew limit in m/s (default: {DEFAULT_HEFT_RESUME_ROOT_POS_M_S})",
    )
    ap.add_argument(
        "--heft-max-joint-vel-rad-s",
        type=float,
        default=DEFAULT_HEFT_MAX_JOINT_VEL_RAD_S,
        help=f"HEFT continuous joint velocity slew limit in rad/s (0 disables; default: {DEFAULT_HEFT_MAX_JOINT_VEL_RAD_S})",
    )
    ap.add_argument(
        "--heft-resume-joint-vel-rad-s",
        type=float,
        default=DEFAULT_HEFT_RESUME_JOINT_VEL_RAD_S,
        help=f"HEFT post-gap resume joint velocity slew limit in rad/s (default: {DEFAULT_HEFT_RESUME_JOINT_VEL_RAD_S})",
    )
    ap.add_argument("--arm-limit-margin-rad", type=float, default=ARM_SOFT_MARGIN_RAD, help="arm mode soft limit margin in rad (default: 0.05)")
    ap.add_argument("--owner-lease-s", type=float, default=2.0, help="competing-publisher conflict lease in s (default: 2.0)")
    ap.add_argument("--time-mode", choices=("clock_mapper", "arrival", "same_host"), default="clock_mapper")
    ap.add_argument("--cyclonedds-uri", default=None, help="override CYCLONEDDS_URI (default: /etc/cyclonedds/cyclonedds_shm.xml)")
    ap.add_argument("--lejulab-root", default=None, help="override Lejulab_ARM path for bundled libddsc.so discovery")
    ap.add_argument("--dry-run", action="store_true", help="receive/validate UDP without opening CycloneDDS")
    ap.add_argument("--monitor", action="store_true", help="subscribe to local CycloneDDS --topic and print received frames")
    ap.add_argument("--duration-s", type=float, default=None, help="optional max run duration in seconds")
    ap.add_argument("--print-hz", type=float, default=2.0, help="status print rate in Hz (default: 2.0)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.interactive and args.auto_activate:
        ap.error("--interactive and --auto-activate are mutually exclusive")
    if args.runtime_state:
        st = query_runtime_state(
            domain_id=int(args.domain_id),
            cyclonedds_uri=args.cyclonedds_uri,
            lejulab_root=args.lejulab_root,
            timeout_s=float(args.rpc_timeout_s),
            settle_s=float(args.rpc_settle_s),
        )
        print(json.dumps(st, ensure_ascii=False), flush=True)
        return 0
    if args.start_runtime:
        res = call_start_runtime(
            domain_id=int(args.domain_id),
            cyclonedds_uri=args.cyclonedds_uri,
            lejulab_root=args.lejulab_root,
            timeout_s=max(float(args.rpc_timeout_s), 3.0),
            settle_s=float(args.rpc_settle_s),
        )
        print(json.dumps(res, ensure_ascii=False), flush=True)
        return 0 if res.get("ok") else 1
    if args.ctl is not None:
        ok, out = send_controller_cli_command(
            args.ctl,
            cyclonedds_uri=args.cyclonedds_uri,
            lejulab_root=args.lejulab_root,
        )
        if out:
            print(out, flush=True)
        return 0 if ok else 1
    if args.monitor:
        return run_monitor(args)
    return run_relay(args)


if __name__ == "__main__":
    raise SystemExit(main())
