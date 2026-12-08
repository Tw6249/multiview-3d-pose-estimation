"""CycloneDDS `leju::msgs::HeftReference` adapter for Leju Roban S17 (`lejulab_platform` Option A bridge).

Publishes 21-DoF Roban S17 whole-body tracking references onto the upstream CycloneDDS topic consumed by
`Leek-LYK/lejulab_platform` `heft_pico` (`HeftRLController` / `LiveHeftReferenceProvider`).

Contract
--------
Inputs:
  `RobotReference` (`contracts.messages`, `n_joints == 21` in Roban S17 SDK joint order) stamped with
  `t_host_publish_s` (host CLOCK_MONOTONIC seconds) and `t_capture_s` (PTP / video capture seconds).
Outputs:
  CycloneDDS `leju::msgs::HeftReference` (IDL wire layout pinned to
  `Leek-LYK/lejulab_platform@3d904079` `src/lejusdk/lejusdk-comm-dds/lejusdk-dds-idl/idl/HeftReference.idl`):
    - topic: `/rt/pico/heft_reference` (configurable)
    - `schema_version = 1`, `robot_version = "roban_s17"`
    - `seq`: strictly monotonic uint64 starting at 1
    - `calibration_epoch`: uint32 incremented on fresh calibration completion or publisher restart
    - `root_pos`: `[x, y, z]` m in world W (+X fwd, +Y left, +Z up)
    - `root_quat`: unit `[w, x, y, z]` in world W
    - `q`, `qd`: 21-dim HEFT order (`waist_yaw_joint, leg_l1..l6, leg_r1..r6, zarm_l1..l4, zarm_r1..r4`)
      with `waist_yaw_joint` multiplied by `-1.0` (verified against `leju_gmr_common/app.py:514` and
      `heft_rl_controller.cpp:568-595`).
Time Base:
  - `header_sec` / `header_nanosec`: wall-clock UNIX epoch seconds/nanoseconds (`time.time()`), matching
    `leju_gmr_common/dds_io.py`.
  - `capture_timestamp_ms`: int64 milliseconds from `t_capture_s` (or wall clock if non-finite).
  - Freshness check uses host CLOCK_MONOTONIC (`host_now_s() - t_host_publish_s <= max_age_s`).
Failure Behavior:
  - Missing `cyclonedds` raises `RuntimeError` pointing to `outputs/g1_robot/runtime/bin/python` (Py3.10).
  - Missing, stale, non-trackable (`calibrating` / `no_valid_reference`), wrong-DoF, or non-finite input
    never becomes new motion: `HeftReferenceTranslator` emits `valid=False` with zero velocities so
    upstream `LiveHeftReferenceProvider` rejects the frame, holds safely up to `hold_timeout`, and
    falls back to `amp`.
  - `HeftDdsPublisher` validates every outgoing frame (`len(q) == 21`, unit quat, finite arrays) and
    raises `ValueError` on malformed wire fields.
Verification:
  - Pure-NumPy translator tests in both Py3.11 and Py3.10 (`g1_teleop/tests/test_roban_heft_bridge.py`).
  - Real CycloneDDS 0.10.2 pub/sub loopback + `HeftPolicy` / `RobanPhysicsPlant` closed-loop test in
    `outputs/g1_robot/runtime` (Py3.10).
  - NOTE: Real-robot deployment requires the Roban onboard `lejulab_platform` stack (`leju-hardware` +
    `leju-rl-controller` `heft_pico`) with hardware e-stop and gantry-first verification.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time
from typing import Any

import numpy as np

from ..contracts.conventions import host_now_s, quat_canonical_wxyz, quat_normalize_wxyz
from ..contracts.messages import RobotReference
from ..contracts.roban import N_ROBAN_JOINTS, heft_q_to_roban_sdk, roban_reference_to_heft_q_qd
from ..contracts.robot_spec import RobotSpec

HEFT_REFERENCE_TOPIC = "/rt/pico/heft_reference"
HEFT_SCHEMA_VERSION = 1
ROBAN_S17_ROBOT_VERSION = "roban_s17"

_NEUTRAL_ROOT_POS = np.array([0.0, 0.0, 0.75], dtype=np.float64)
_NEUTRAL_ROOT_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
_NEUTRAL_Q = np.zeros(N_ROBAN_JOINTS, dtype=np.float64)


def build_cyclonedds_uri(iface: str) -> str:
    """Build a minimal CycloneDDS XML URI binding to a specific network interface name or IP."""
    name = str(iface).strip()
    if not name:
        raise ValueError("iface must be a non-empty network interface name or IP address")
    if any(ch in name for ch in ('"', "'", "<", ">", "&")):
        raise ValueError(f"invalid characters in network interface name: {name!r}")
    return (
        "<CycloneDDS><Domain><General><Interfaces>"
        f'<NetworkInterface name="{name}" priority="default" multicast="default"/>'
        "</Interfaces></General></Domain></CycloneDDS>"
    )


def configure_cyclonedds_interface(iface: str | None) -> str | None:
    """Set `CYCLONEDDS_URI` for `iface` before creating a `DomainParticipant`; returns URI or None."""
    if iface is None or not str(iface).strip():
        return os.environ.get("CYCLONEDDS_URI")
    uri = build_cyclonedds_uri(iface)
    os.environ["CYCLONEDDS_URI"] = uri
    return uri


@dataclass(frozen=True)
class HeftWireFrame:
    """Pure-Python / NumPy mirror of `leju::msgs::HeftReference` (13 wire fields)."""

    header_sec: int
    header_nanosec: int
    schema_version: int
    robot_version: str
    seq: int
    calibration_epoch: int
    capture_timestamp_ms: int
    valid: bool
    calibrated: bool
    root_pos: np.ndarray       # (3,) m
    root_quat: np.ndarray      # (4,) wxyz unit
    q: np.ndarray              # (21,) rad HEFT order + sign
    qd: np.ndarray             # (21,) rad/s HEFT order + sign (or empty (0,))

    def validate(self) -> None:
        if int(self.schema_version) != HEFT_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {HEFT_SCHEMA_VERSION}, got {self.schema_version}")
        if not self.robot_version:
            raise ValueError("robot_version must be non-empty")
        if int(self.seq) < 1:
            raise ValueError(f"seq must be >= 1, got {self.seq}")
        pos = np.asarray(self.root_pos, dtype=np.float64)
        quat = np.asarray(self.root_quat, dtype=np.float64)
        q = np.asarray(self.q, dtype=np.float64)
        qd = np.asarray(self.qd, dtype=np.float64)
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            raise ValueError(f"root_pos must be finite (3,), got {pos.shape}")
        if quat.shape != (4,) or not np.all(np.isfinite(quat)) or abs(float(np.linalg.norm(quat)) - 1.0) > 1e-3:
            raise ValueError(f"root_quat must be a finite unit quaternion (4,), got {quat}")
        if q.shape != (N_ROBAN_JOINTS,) or not np.all(np.isfinite(q)):
            raise ValueError(f"q must be finite ({N_ROBAN_JOINTS},), got {q.shape}")
        if qd.size not in (0, N_ROBAN_JOINTS) or not np.all(np.isfinite(qd)):
            raise ValueError(f"qd must be finite (0,) or ({N_ROBAN_JOINTS},), got {qd.shape}")

    def to_roban_sdk_reference(self, *, t_host_publish_s: float = math.nan, source: str = "replay") -> RobotReference:
        """Decode a wire frame back into a 21-DoF Roban SDK-order `RobotReference`."""
        self.validate()
        q_sdk = heft_q_to_roban_sdk(self.q)
        qd_sdk = heft_q_to_roban_sdk(self.qd) if self.qd.size == N_ROBAN_JOINTS else np.zeros(N_ROBAN_JOINTS)
        status = "tracking" if self.valid else ("calibrating" if not self.calibrated else "no_valid_reference")
        return RobotReference(
            seq=int(self.seq),
            t_capture_s=float(self.capture_timestamp_ms) * 1e-3,
            t_host_publish_s=float(t_host_publish_s),
            root_pos_m=np.asarray(self.root_pos, dtype=np.float64).copy(),
            root_quat_wxyz=np.asarray(self.root_quat, dtype=np.float64).copy(),
            joint_pos_rad=q_sdk,
            root_lin_vel_m_s=np.zeros(3, dtype=np.float64),
            root_ang_vel_rad_s=np.zeros(3, dtype=np.float64),
            joint_vel_rad_s=qd_sdk,
            status=status,
            source=source,
        )


def _wall_stamp(wall_s: float | None = None) -> tuple[int, int]:
    now = time.time() if wall_s is None else float(wall_s)
    sec = int(now)
    nsec = max(0, min(999_999_999, int((now - sec) * 1e9)))
    return sec, nsec


class HeftReferenceTranslator:
    """Stateful, fail-closed translator from 21-DoF Roban `RobotReference` to `HeftWireFrame`.

    Ensures:
      - `seq` strictly increases on every emitted frame (`LiveHeftReferenceProvider` drops `seq <= last_seq_`);
      - `calibration_epoch` increments whenever entering tracking from `calibrating` or after a restarted publisher;
      - Stale (`age > max_age_s`), future (`age < -future_tolerance_s`), non-trackable, or malformed references
        always emit `valid=False` with zero velocities and never inject new motion.
    """

    def __init__(
        self,
        *,
        robot_version: str = ROBAN_S17_ROBOT_VERSION,
        max_age_s: float = 0.1,
        future_tolerance_s: float = 0.005,
        spec: RobotSpec | None = None,
        initial_epoch: int = 0,
    ) -> None:
        if not (math.isfinite(max_age_s) and max_age_s > 0.0):
            raise ValueError(f"max_age_s must be positive finite, got {max_age_s}")
        if not (math.isfinite(future_tolerance_s) and future_tolerance_s >= 0.0):
            raise ValueError(f"future_tolerance_s must be finite >= 0, got {future_tolerance_s}")
        self.robot_version = str(robot_version)
        self.max_age_s = float(max_age_s)
        self.future_tolerance_s = float(future_tolerance_s)
        self.spec = spec
        self.seq = 0
        self.calibration_epoch = int(initial_epoch) & 0xFFFFFFFF
        self._has_calibrated = False
        self._was_calibrating = True
        self._last_pub_stamp: float | None = None
        self._last_pos = _NEUTRAL_ROOT_POS.copy()
        self._last_quat = _NEUTRAL_ROOT_QUAT.copy()
        self._last_q = _NEUTRAL_Q.copy()
        self.last_reason = "no_reference"

    def bump_epoch(self) -> int:
        self.calibration_epoch += 1
        return self.calibration_epoch

    def make_invalid_frame(
        self,
        *,
        calibrated: bool = True,
        wall_s: float | None = None,
        reason: str = "shutdown",
    ) -> HeftWireFrame:
        """Emit an explicit `valid=False` frame (used on shutdown / freeze-stop so `heft_pico` exits safely)."""
        self.seq += 1
        self.last_reason = reason
        sec, nsec = _wall_stamp(wall_s)
        cap_ms = int(round((time.time() if wall_s is None else float(wall_s)) * 1000.0))
        return HeftWireFrame(
            header_sec=sec,
            header_nanosec=nsec,
            schema_version=HEFT_SCHEMA_VERSION,
            robot_version=self.robot_version,
            seq=self.seq,
            calibration_epoch=self.calibration_epoch,
            capture_timestamp_ms=cap_ms,
            valid=False,
            calibrated=bool(calibrated),
            root_pos=self._last_pos.copy(),
            root_quat=self._last_quat.copy(),
            q=self._last_q.copy(),
            qd=np.zeros(N_ROBAN_JOINTS, dtype=np.float64),
        )

    def translate(
        self,
        ref: RobotReference | None,
        *,
        now_host_s: float | None = None,
        wall_s: float | None = None,
        check_freshness: bool = True,
    ) -> HeftWireFrame:
        """Convert the latest `RobotReference` (or `None`) into a validated `HeftWireFrame`."""
        now_h = host_now_s() if now_host_s is None else float(now_host_s)
        sec, nsec = _wall_stamp(wall_s)
        wall_now = time.time() if wall_s is None else float(wall_s)

        if ref is None:
            return self.make_invalid_frame(calibrated=self._has_calibrated, wall_s=wall_now, reason="no_reference")

        # Detect restarted upstream publisher (monotonic host stamp jumped backwards)
        t_pub = float(ref.t_host_publish_s)
        if math.isfinite(t_pub):
            if self._last_pub_stamp is not None and t_pub < self._last_pub_stamp - 1e-6:
                self.calibration_epoch += 1
                self._was_calibrating = False
            self._last_pub_stamp = t_pub

        if ref.status == "calibrating":
            self._was_calibrating = True
            return self.make_invalid_frame(calibrated=False, wall_s=wall_now, reason="calibrating")

        if check_freshness:
            if not math.isfinite(t_pub):
                return self.make_invalid_frame(calibrated=True, wall_s=wall_now, reason="unstamped")
            age = now_h - t_pub
            if age > self.max_age_s:
                return self.make_invalid_frame(calibrated=True, wall_s=wall_now, reason=f"stale({age * 1e3:.0f}ms)")
            if age < -self.future_tolerance_s:
                return self.make_invalid_frame(calibrated=True, wall_s=wall_now, reason=f"future({age * 1e3:.0f}ms)")

        if not ref.is_trackable:
            return self.make_invalid_frame(calibrated=True, wall_s=wall_now, reason=f"status:{ref.status}")

        try:
            q_heft, qd_heft = roban_reference_to_heft_q_qd(ref, spec=self.spec)
            pos = np.asarray(ref.root_pos_m, dtype=np.float64).copy()
            quat = quat_canonical_wxyz(quat_normalize_wxyz(np.asarray(ref.root_quat_wxyz, dtype=np.float64)))
        except (ValueError, TypeError) as exc:
            return self.make_invalid_frame(calibrated=True, wall_s=wall_now, reason=f"invalid:{exc}")

        if not self._has_calibrated or self._was_calibrating:
            self.calibration_epoch = (self.calibration_epoch + 1) & 0xFFFFFFFF
            if self.calibration_epoch == 0:
                self.calibration_epoch = 1
            self._has_calibrated = True
            self._was_calibrating = False

        self.seq += 1
        self._last_pos = pos
        self._last_quat = quat
        self._last_q = q_heft.copy()
        self.last_reason = "ok"

        cap_s = float(ref.t_capture_s) if math.isfinite(float(ref.t_capture_s)) else wall_now
        frame = HeftWireFrame(
            header_sec=sec,
            header_nanosec=nsec,
            schema_version=HEFT_SCHEMA_VERSION,
            robot_version=self.robot_version,
            seq=self.seq,
            calibration_epoch=self.calibration_epoch,
            capture_timestamp_ms=int(round(cap_s * 1000.0)),
            valid=True,
            calibrated=True,
            root_pos=pos,
            root_quat=quat,
            q=q_heft,
            qd=qd_heft,
        )
        frame.validate()
        return frame


_DDS_CACHE: dict[str, Any] = {}


def _load_cyclonedds_types():
    """Lazy-import `cyclonedds` and define the exact `leju::msgs::HeftReference` IdlStruct once."""
    if _DDS_CACHE:
        return _DDS_CACHE
    try:
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.idl import IdlStruct
        from cyclonedds.idl.types import array, float64, int32, int64, sequence, uint32, uint64
        from cyclonedds.pub import DataWriter
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
    except ImportError as exc:
        raise RuntimeError(
            "cyclonedds is not installed in this Python runtime. Run the Roban CycloneDDS bridge with "
            "outputs/g1_robot/runtime/bin/python (Python 3.10 with cyclonedds==0.10.2)."
        ) from exc

    # Construct concrete IdlStruct annotations directly so `from __future__ import annotations`
    # never leaves unresolved string annotations for cyclonedds.idl._type_normalize.
    HeftReferenceIdl = dataclass(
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

    _DDS_CACHE.update(
        DomainParticipant=DomainParticipant,
        DataWriter=DataWriter,
        DataReader=DataReader,
        Topic=Topic,
        HeftReferenceIdl=HeftReferenceIdl,
    )
    return _DDS_CACHE


class HeftDdsPublisher:
    """CycloneDDS publisher for `leju::msgs::HeftReference` (Option A -> `lejulab_platform` `heft_pico`)."""

    def __init__(
        self,
        *,
        domain_id: int = 0,
        topic: str = HEFT_REFERENCE_TOPIC,
        iface: str | None = None,
    ) -> None:
        self.cyclonedds_uri = configure_cyclonedds_interface(iface)
        dds = _load_cyclonedds_types()
        self.domain_id = int(domain_id)
        self.topic_name = str(topic)
        self._idl_cls = dds["HeftReferenceIdl"]
        self._participant = dds["DomainParticipant"](self.domain_id)
        self._topic = dds["Topic"](self._participant, self.topic_name, self._idl_cls)
        self._writer = dds["DataWriter"](self._participant, self._topic)
        self.n_published = 0
        self.closed = False

    def write(self, frame: HeftWireFrame) -> None:
        if self.closed:
            raise RuntimeError("HeftDdsPublisher is closed")
        frame.validate()
        msg = self._idl_cls(
            header_sec=int(frame.header_sec),
            header_nanosec=int(frame.header_nanosec),
            schema_version=int(frame.schema_version),
            robot_version=str(frame.robot_version),
            seq=int(frame.seq),
            calibration_epoch=int(frame.calibration_epoch),
            capture_timestamp_ms=int(frame.capture_timestamp_ms),
            valid=bool(frame.valid),
            calibrated=bool(frame.calibrated),
            root_pos=[float(x) for x in frame.root_pos],
            root_quat=[float(x) for x in frame.root_quat],
            q=[float(x) for x in frame.q],
            qd=[float(x) for x in frame.qd],
        )
        self._writer.write(msg)
        self.n_published += 1

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._writer = None
        self._topic = None
        self._participant = None

    def __enter__(self) -> "HeftDdsPublisher":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class HeftDdsSubscriber:
    """CycloneDDS subscriber for `leju::msgs::HeftReference` (diagnostics, monitoring, and loopback tests)."""

    def __init__(
        self,
        *,
        domain_id: int = 0,
        topic: str = HEFT_REFERENCE_TOPIC,
        iface: str | None = None,
    ) -> None:
        self.cyclonedds_uri = configure_cyclonedds_interface(iface)
        dds = _load_cyclonedds_types()
        self.domain_id = int(domain_id)
        self.topic_name = str(topic)
        self._idl_cls = dds["HeftReferenceIdl"]
        self._participant = dds["DomainParticipant"](self.domain_id)
        self._topic = dds["Topic"](self._participant, self.topic_name, self._idl_cls)
        self._reader = dds["DataReader"](self._participant, self._topic)
        self.closed = False

    def take(self, max_samples: int = 64) -> list[HeftWireFrame]:
        if self.closed:
            raise RuntimeError("HeftDdsSubscriber is closed")
        out: list[HeftWireFrame] = []
        for msg in self._reader.take(N=int(max_samples)):
            if not isinstance(msg, self._idl_cls):
                continue
            out.append(
                HeftWireFrame(
                    header_sec=int(msg.header_sec),
                    header_nanosec=int(msg.header_nanosec),
                    schema_version=int(msg.schema_version),
                    robot_version=str(msg.robot_version),
                    seq=int(msg.seq),
                    calibration_epoch=int(msg.calibration_epoch),
                    capture_timestamp_ms=int(msg.capture_timestamp_ms),
                    valid=bool(msg.valid),
                    calibrated=bool(msg.calibrated),
                    root_pos=np.asarray(msg.root_pos, dtype=np.float64),
                    root_quat=np.asarray(msg.root_quat, dtype=np.float64),
                    q=np.asarray(msg.q, dtype=np.float64),
                    qd=np.asarray(msg.qd, dtype=np.float64),
                )
            )
        return out

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._reader = None
        self._topic = None
        self._participant = None

    def __enter__(self) -> "HeftDdsSubscriber":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = [
    "HEFT_REFERENCE_TOPIC",
    "HEFT_SCHEMA_VERSION",
    "ROBAN_S17_ROBOT_VERSION",
    "HeftDdsPublisher",
    "HeftDdsSubscriber",
    "HeftReferenceTranslator",
    "HeftWireFrame",
    "build_cyclonedds_uri",
    "configure_cyclonedds_interface",
]
