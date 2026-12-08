"""Ported from g1_imitation/core/r5_unitree_sdk2_transport.py (2026-11-11 hardware-tested Unitree SDK2 / CycloneDDS
transport, dual-IP XML selection, LowState_ wire CRC check, MotionSwitcherClient mode check/release, and clean callback
teardown) onto g1_teleop contracts.

Input   Robot target ('robot' or 'sim') + configs/real_robot.json + configs/wbc_controller.json; MotorCommand
        (q rad, dq rad/s, tau N m, kp N m/rad, kd N m s/rad; SDK 29-DoF order).
Output  Latest verified RobotState (t_rx_s host CLOCK_MONOTONIC s, q/dq rad & rad/s, quat_wxyz [w,x,y,z], gyro_body
        rad/s, tau_est N m, motor_temp_c deg C, motor_error bitmask, buttons, mode_machine, tick); DDS stats dict;
        motion switcher state (code, name).
Frame / Units / Time base:
        Unitree HG wire order (0..28 SDK motor slots, 29..34 unused); rad, rad/s, N m, deg C; receive stamp
        t_rx_s = time.perf_counter() (Linux CLOCK_MONOTONIC, shared with shm_seqlock and G1Controller).
Failure behaviour:
        Pure helpers (CRC, XML, decoding) never import unitree_sdk2py and raise ValueError on malformed inputs.
        Live UnitreeSdk2Transport raises RuntimeError if target NIC is down / missing expected IPv4 address (when
        verify_network=True), or if read_only=True is asked to publish, or if CycloneDDS domain initialisation fails.
        Incoming LowState_ packets failing HG CRC are rejected and counted (`lowstate_crc_bad`), never fed upstream.
Verification:
        g1_teleop/tests/test_unitree_transport.py (pure LowState CRC check, decoding, dual-IP XML, endpoint resolution,
        plus live unitree_sdk2py CRC parity & CycloneDDS loopback pub/sub in outputs/g1_robot/runtime).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import re
import struct
import subprocess
import threading
import time
from typing import Any

import numpy as np

from ..contracts.messages import N_JOINTS, RobotState
from .lowcmd import N_MOTOR_IDL, crc32_mpeg2_bytes, fill_hg_lowcmd_message, hg_lowcmd_fields, parse_remote_buttons

# unitree_hg.msg.dds_.LowState_ packed layout (unitree_sdk2py/utils/crc.py __packFmtHGLowState, 2092 bytes).
HG_LOWSTATE_FORMAT = "<2I2B2xI" + "13fh2x" + "B3x4f2hf7I" * N_MOTOR_IDL + "40B5I"
HG_LOWSTATE_SIZE = struct.calcsize(HG_LOWSTATE_FORMAT)      # 2092
HG_LOWSTATE_CRC_WORDS = HG_LOWSTATE_SIZE // 4 - 1           # 522
HG_LOWSTATE_CDR_SIZE = 2092                                 # 4B XCDR1 LE header + 2088B wire payload
_HG_LOWSTATE_CDR_HEADER = b"\x00\x01\x00\x00"
_HG_LOWSTATE_STRUCT = struct.Struct(HG_LOWSTATE_FORMAT)
_HG_LOWSTATE_WORDS_STRUCT = struct.Struct(f"<{HG_LOWSTATE_CRC_WORDS}I")
_MOTOR_CDR_STRIDE = 56
_DDS_ANY_STATE = 1 | 2 | 4 | 8 | 16 | 32 | 64

_CHANNEL_LOCK = threading.Lock()
_CHANNEL_ENDPOINT: tuple[int, str, str | None] | None = None


@dataclass(frozen=True)
class DdsEndpoint:
    target: str
    domain_id: int
    interface: str
    address: str | None
    robot_ip: str | None
    verify_network: bool
    lowstate_topic: str
    lowcmd_topic: str
    high_level_mode_name: str
    motion_switcher_timeout_s: float


def resolve_dds_endpoint(
    real_cfg: dict,
    target: str,
    *,
    domain_id: int | None = None,
    interface: str | None = None,
    address: str | None = None,
    verify_network: bool | None = None,
) -> DdsEndpoint:
    """Resolve CycloneDDS network settings for `target` ('robot' or 'sim') from configs/real_robot.json."""
    dds = real_cfg["dds"]
    targets = dds["targets"]
    if target not in targets:
        raise ValueError(f"Unknown DDS target {target!r}; expected one of {tuple(targets)}")
    prof = targets[target]
    topics = dds.get("topics", {})
    ms = dds.get("motion_switcher", {})
    return DdsEndpoint(
        target=target,
        domain_id=int(prof["domain_id"] if domain_id is None else domain_id),
        interface=str(prof["interface"] if interface is None else interface),
        address=prof.get("address") if address is None else address,
        robot_ip=prof.get("robot_ip"),
        verify_network=bool(prof.get("verify_network", target == "robot")
                            if verify_network is None else verify_network),
        lowstate_topic=str(topics.get("lowstate", "rt/lowstate")),
        lowcmd_topic=str(topics.get("lowcmd", "rt/lowcmd")),
        high_level_mode_name=str(ms.get("high_level_mode_name", "ai")),
        motion_switcher_timeout_s=float(ms.get("timeout_s", 5.0)),
    )


def _xml_escape_attr(val: str) -> str:
    return val.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def cyclonedds_config_xml(interface: str, address: str | None = None) -> str:
    """Build CycloneDDS XML binding an interface (and optional dual-IP source address)."""
    iface_attr = _xml_escape_attr(str(interface))
    addr_part = f' address="{_xml_escape_attr(str(address))}"' if address else ""
    return (
        '<?xml version="1.0" encoding="UTF-8" ?>\n'
        '<CycloneDDS>\n'
        '    <Domain Id="any">\n'
        '        <General>\n'
        '            <Interfaces>\n'
        f'                <NetworkInterface name="{iface_attr}"{addr_part} priority="default" multicast="default"/>\n'
        '            </Interfaces>\n'
        '        </General>\n'
        '    </Domain>\n'
        '</CycloneDDS>'
    )


def interface_exists(interface: str) -> bool:
    return Path(f"/sys/class/net/{interface}").is_dir()


def interface_is_up(interface: str) -> bool:
    """True when Linux NIC has IFF_UP (and LOWER_UP unless loopback)."""
    net_dir = Path(f"/sys/class/net/{interface}")
    if not net_dir.is_dir():
        return False
    try:
        flags = int((net_dir / "flags").read_text(encoding="utf-8").strip(), 16)
    except OSError:
        return False
    iff_up = bool(flags & 0x1)
    if not iff_up:
        return False
    if interface == "lo":
        return True
    try:
        carrier = (net_dir / "carrier").read_text(encoding="utf-8").strip()
        return carrier == "1"
    except OSError:
        return True


def interface_ipv4_addresses(interface: str) -> list[str]:
    """All IPv4 addresses assigned to `interface` (handles secondary/dual-IP configurations)."""
    if not interface_exists(interface):
        return []
    proc = subprocess.run(
        ["ip", "-o", "-4", "addr", "show", "dev", interface],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        return []
    ips: list[str] = []
    for line in proc.stdout.splitlines():
        m = re.search(r"\binet\s+(\d+\.\d+\.\d+\.\d+)(?:/\d+)?\b", line)
        if m:
            ips.append(m.group(1))
    return ips


def check_network_interface(interface: str, address: str | None = None) -> None:
    """Fail fast before DDS start if the robot NIC is down or lacks the expected dual-IP address."""
    if not interface_exists(interface):
        raise RuntimeError(f"DDS interface {interface!r} does not exist.")
    if not interface_is_up(interface):
        raise RuntimeError(
            f"DDS interface {interface!r} is DOWN / no carrier. Check Ethernet cable to G1 "
            "or configure network via `sudo bash scripts/setup_g1_robot_network.sh`."
        )
    if address:
        ips = interface_ipv4_addresses(interface)
        if address not in ips:
            raise RuntimeError(
                f"DDS interface {interface!r} does not have address {address!r} (found {ips}). "
                "Run `sudo bash scripts/setup_g1_robot_network.sh`."
            )


def _pack_hg_lowstate_raw(msg: Any) -> bytes:
    """Pack a duck-typed unitree_hg LowState_ (35 motor slots) into its 2092-byte little-endian wire layout."""
    version = msg.version
    if len(version) != 2:
        raise ValueError(f"LowState_.version must have length 2, got {len(version)}")
    imu = msg.imu_state
    quat, gyro, accel, rpy = imu.quaternion, imu.gyroscope, imu.accelerometer, imu.rpy
    if len(quat) != 4 or len(gyro) != 3 or len(accel) != 3 or len(rpy) != 3:
        raise ValueError("Invalid LowState_.imu_state array length")
    motors = msg.motor_state
    if len(motors) != N_MOTOR_IDL:
        raise ValueError(f"LowState_.motor_state must have length {N_MOTOR_IDL}, got {len(motors)}")
    remote, reserve = msg.wireless_remote, msg.reserve
    if len(remote) != 40 or len(reserve) != 4:
        raise ValueError("Invalid LowState_.wireless_remote or reserve length")

    vals: list[Any] = [
        int(version[0]), int(version[1]), int(msg.mode_pr), int(msg.mode_machine), int(msg.tick),
        float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]),
        float(gyro[0]), float(gyro[1]), float(gyro[2]),
        float(accel[0]), float(accel[1]), float(accel[2]),
        float(rpy[0]), float(rpy[1]), float(rpy[2]),
        int(imu.temperature),
    ]
    extend = vals.extend
    for m in motors:
        temp, sensor, m_res = m.temperature, m.sensor, m.reserve
        if len(temp) != 2 or len(sensor) != 2 or len(m_res) != 4:
            raise ValueError("Invalid MotorState_ array length")
        extend((
            int(m.mode),
            float(m.q), float(m.dq), float(m.ddq), float(m.tau_est),
            int(temp[0]), int(temp[1]),
            float(m.vol),
            int(sensor[0]), int(sensor[1]),
            int(m.motorstate),
            int(m_res[0]), int(m_res[1]), int(m_res[2]), int(m_res[3]),
        ))
    extend(int(b) for b in remote)
    extend(int(r) for r in reserve)
    vals.append(int(getattr(msg, "crc", 0)))
    return _HG_LOWSTATE_STRUCT.pack(*vals)


def hg_lowstate_words(msg: Any) -> list[int]:
    """Pack a duck-typed unitree_hg LowState_ (35 motor slots) into the 522 uint32 words covered by its CRC."""
    return list(_HG_LOWSTATE_WORDS_STRUCT.unpack_from(_pack_hg_lowstate_raw(msg), 0))


def hg_lowstate_crc(msg: Any) -> int:
    """Compute CRC-32/MPEG-2 checksum matching unitree_sdk2py CRC().Crc(HGLowState_)."""
    raw = _pack_hg_lowstate_raw(msg)
    # Byte-swap each little-endian uint32 word to MSB-first order without Python integer loops.
    be_bytes = np.frombuffer(raw, dtype="<u4", count=HG_LOWSTATE_CRC_WORDS).byteswap().tobytes()
    return crc32_mpeg2_bytes(be_bytes)


def verify_hg_lowstate_crc(msg: Any) -> bool:
    """Verify incoming unitree_hg LowState_.crc against its wire payload."""
    try:
        expected = hg_lowstate_crc(msg)
        return (int(msg.crc) & 0xFFFFFFFF) == expected
    except (AttributeError, TypeError, ValueError, struct.error):
        return False


def decode_hg_lowstate(msg: Any, *, t_rx_s: float, button_bits: tuple[str, ...] | list[str]) -> RobotState:
    """Convert a unitree_hg LowState_ message into a g1_teleop RobotState (29 SDK DoFs)."""
    motors = msg.motor_state
    if len(motors) < N_JOINTS:
        raise ValueError(f"Expected >= {N_JOINTS} motor_state entries, got {len(motors)}")
    q = np.array([float(motors[i].q) for i in range(N_JOINTS)], dtype=np.float64)
    dq = np.array([float(motors[i].dq) for i in range(N_JOINTS)], dtype=np.float64)
    tau_est = np.array([float(motors[i].tau_est) for i in range(N_JOINTS)], dtype=np.float64)
    motor_temp_c = np.array([float(max(int(t) for t in motors[i].temperature)) for i in range(N_JOINTS)],
                            dtype=np.float64)
    motor_error = np.array([float(int(motors[i].motorstate)) for i in range(N_JOINTS)], dtype=np.float64)
    quat_wxyz = np.array([float(v) for v in msg.imu_state.quaternion], dtype=np.float64)
    gyro_body = np.array([float(v) for v in msg.imu_state.gyroscope], dtype=np.float64)
    buttons = parse_remote_buttons(msg.wireless_remote, button_bits)
    return RobotState(
        t_rx_s=float(t_rx_s),
        q=q,
        dq=dq,
        quat_wxyz=quat_wxyz,
        gyro_body=gyro_body,
        mode_machine=int(msg.mode_machine),
        tick=int(msg.tick),
        buttons=buttons,
        tau_est=tau_est,
        motor_temp_c=motor_temp_c,
        motor_error=motor_error,
    )


def hg_lowstate_cdr_to_c_body(cdr: bytes) -> bytes:
    """Convert 2092-byte XCDR1 LE LowState_ wire bytes into the 2088-byte C-struct body covered by CRC."""
    if len(cdr) != HG_LOWSTATE_CDR_SIZE or cdr[:4] != _HG_LOWSTATE_CDR_HEADER:
        raise ValueError(f"Expected {HG_LOWSTATE_CDR_SIZE}-byte XCDR1 LE LowState_ payload")
    # XCDR1 puts 2B (not 4B) pad after imu.temperature (offset 72..74) and 1B (not 3B) after motor[0].mode (74..75);
    # from motor[0].q at byte 76 onward all 2016 bytes align identically with HG_LOWSTATE_FORMAT.
    return cdr[4:74] + b"\x00\x00" + cdr[74:75] + b"\x00\x00\x00" + cdr[76:2088]


def verify_hg_lowstate_cdr_crc(cdr: bytes) -> bool:
    """Verify incoming XCDR1 LE unitree_hg LowState_ bytes directly without IDL deserialization."""
    try:
        c_body = hg_lowstate_cdr_to_c_body(cdr)
        wire_crc = int.from_bytes(cdr[2088:2092], "little")
        be_bytes = np.frombuffer(c_body, dtype="<u4").byteswap().tobytes()
        return crc32_mpeg2_bytes(be_bytes) == wire_crc
    except (TypeError, ValueError):
        return False


def decode_hg_lowstate_cdr(
    cdr: bytes,
    *,
    t_rx_s: float,
    button_bits: tuple[str, ...] | list[str],
) -> RobotState:
    """Decode XCDR1 LE unitree_hg LowState_ bytes into a fresh RobotState via strided numpy views."""
    if len(cdr) != HG_LOWSTATE_CDR_SIZE or cdr[:4] != _HG_LOWSTATE_CDR_HEADER:
        raise ValueError(f"Expected {HG_LOWSTATE_CDR_SIZE}-byte XCDR1 LE LowState_ payload")
    mv = memoryview(cdr)
    s = _MOTOR_CDR_STRIDE
    q = np.ndarray((N_JOINTS,), dtype="<f4", buffer=mv, offset=76, strides=(s,)).astype(np.float64)
    dq = np.ndarray((N_JOINTS,), dtype="<f4", buffer=mv, offset=80, strides=(s,)).astype(np.float64)
    tau_est = np.ndarray((N_JOINTS,), dtype="<f4", buffer=mv, offset=88, strides=(s,)).astype(np.float64)
    temps = np.ndarray((N_JOINTS, 2), dtype="<i2", buffer=mv, offset=92, strides=(s, 2))
    motor_temp_c = temps.max(axis=1).astype(np.float64)
    motor_error = np.ndarray((N_JOINTS,), dtype="<u4", buffer=mv, offset=108, strides=(s,)).astype(np.float64)
    quat_wxyz = np.frombuffer(mv, dtype="<f4", count=4, offset=20).astype(np.float64)
    gyro_body = np.frombuffer(mv, dtype="<f4", count=3, offset=36).astype(np.float64)
    buttons = parse_remote_buttons(mv[2032:2072], button_bits)
    return RobotState(
        t_rx_s=float(t_rx_s),
        q=q,
        dq=dq,
        quat_wxyz=quat_wxyz,
        gyro_body=gyro_body,
        mode_machine=int(cdr[13]),
        tick=int.from_bytes(mv[16:20], "little"),
        buttons=buttons,
        tau_est=tau_est,
        motor_temp_c=motor_temp_c,
        motor_error=motor_error,
    )


def decode_hg_lowstate_meta_cdr(cdr: bytes) -> dict[str, Any]:
    """Decode lowstate metadata dict from 2092-byte XCDR1 LE LowState_ wire payload."""
    mv = memoryview(cdr)
    return {
        "version": [int.from_bytes(mv[4:8], "little"), int.from_bytes(mv[8:12], "little")],
        "mode_pr": int(cdr[12]),
        "mode_machine": int(cdr[13]),
        "tick": int.from_bytes(mv[16:20], "little"),
        "rpy_rad": [float(v) for v in np.frombuffer(mv, dtype="<f4", count=3, offset=60)],
        "accel_m_s2": [float(v) for v in np.frombuffer(mv, dtype="<f4", count=3, offset=48)],
    }


def _find_loaded_ddsc() -> ctypes.CDLL | None:
    """Bind the libddsc shared library already mapped by cyclonedds._clayer without reloading a second copy."""
    try:
        maps = Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    for line in maps.splitlines():
        if "libddsc" not in line:
            continue
        for tok in line.split():
            if ".so" in tok:
                try:
                    lib = ctypes.CDLL(tok)
                    # Verify required C symbols exist before binding signatures
                    if all(hasattr(lib, fn) for fn in (
                        "dds_takecdr", "ddsi_serdata_size", "ddsi_serdata_to_ser", "ddsi_serdata_unref",
                    )):
                        return lib
                except OSError:
                    continue
    return None


class _DdscRawLowStateReader:
    """Non-blocking C-level CDR reader over CycloneDDS DataReader(KeepLast) avoiding Python IDL deserialization."""

    def __init__(self, participant: Any, topic_name: str, msg_type: Any, *, depth: int = 32) -> None:
        import cyclonedds._clayer  # noqa: F401 - maps libddsc.so into /proc/self/maps
        import cyclonedds.internal as ci
        from cyclonedds.qos import Policy, Qos
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic

        ddsc = _find_loaded_ddsc()
        if ddsc is None or participant is None:
            raise RuntimeError("libddsc raw CDR reader unavailable")

        ddsc.dds_takecdr.argtypes = [
            ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32,
            ctypes.POINTER(ci.dds_c_t.sample_info), ctypes.c_uint32,
        ]
        ddsc.dds_takecdr.restype = ctypes.c_int32
        ddsc.ddsi_serdata_size.argtypes = [ctypes.c_void_p]
        ddsc.ddsi_serdata_size.restype = ctypes.c_uint32
        ddsc.ddsi_serdata_to_ser.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
        ddsc.ddsi_serdata_unref.argtypes = [ctypes.c_void_p]

        self._ddsc = ddsc
        self._topic = Topic(participant, topic_name, msg_type)
        self._reader = DataReader(participant, self._topic, Qos(Policy.History.KeepLast(int(depth))))
        self._depth = int(depth)
        self._ptrs = (ctypes.c_void_p * self._depth)()
        self._infos = (ci.dds_c_t.sample_info * self._depth)()
        self._buf = (ctypes.c_ubyte * HG_LOWSTATE_CDR_SIZE)()

    def drain(self) -> tuple[bytes | None, int, int]:
        """Drain queued CDR samples, verifying every sample's CRC; returns (newest_valid_cdr, n_good, n_bad)."""
        if self._reader is None:
            return None, 0, 0
        last_good: bytes | None = None
        n_good = 0
        n_bad = 0
        ddsc = self._ddsc
        ref = int(self._reader._ref)
        for _ in range(4):
            n = int(ddsc.dds_takecdr(ref, self._ptrs, self._depth, self._infos, _DDS_ANY_STATE))
            if n <= 0:
                break
            try:
                for i in range(n):
                    if not bool(self._infos[i].valid_data):
                        continue
                    sz = int(ddsc.ddsi_serdata_size(self._ptrs[i]))
                    if sz != HG_LOWSTATE_CDR_SIZE:
                        n_bad += 1
                        continue
                    ddsc.ddsi_serdata_to_ser(self._ptrs[i], 0, HG_LOWSTATE_CDR_SIZE, self._buf)
                    raw = bytes(self._buf)
                    if verify_hg_lowstate_cdr_crc(raw):
                        n_good += 1
                        last_good = raw
                    else:
                        n_bad += 1
            finally:
                for i in range(n):
                    if self._ptrs[i]:
                        ddsc.ddsi_serdata_unref(self._ptrs[i])
            if n < self._depth:
                break
        return last_good, n_good, n_bad

    def close(self) -> None:
        self._reader = None
        self._topic = None


def ensure_channel_factory(domain_id: int, interface: str, address: str | None = None) -> None:
    """Initialise unitree_sdk2py ChannelFactory once with explicit CycloneDDS NIC + dual-IP XML."""
    from unitree_sdk2py.core import channel as sdk_channel

    req = (int(domain_id), str(interface), None if address is None else str(address))
    global _CHANNEL_ENDPOINT
    with _CHANNEL_LOCK:
        if _CHANNEL_ENDPOINT is not None:
            if _CHANNEL_ENDPOINT != req:
                raise RuntimeError(
                    f"ChannelFactory already initialised on {_CHANNEL_ENDPOINT}; cannot re-init on {req}."
                )
            return
        sdk_channel.ChannelConfigHasInterface = cyclonedds_config_xml(req[1], req[2])
        sdk_channel.ChannelFactoryInitialize(req[0], req[1])
        _CHANNEL_ENDPOINT = req


class UnitreeSdk2Transport:
    """Live CycloneDDS transport over unitree_sdk2py (rt/lowstate subscriber + optional rt/lowcmd publisher)."""

    def __init__(
        self,
        endpoint: DdsEndpoint,
        *,
        button_bits: tuple[str, ...] | list[str],
        read_only: bool = False,
    ) -> None:
        self.endpoint = endpoint
        self.button_bits = tuple(button_bits)
        self.read_only = bool(read_only)
        if endpoint.verify_network:
            check_network_interface(endpoint.interface, endpoint.address)

        ensure_channel_factory(endpoint.domain_id, endpoint.interface, endpoint.address)

        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from unitree_sdk2py.core.channel import ChannelFactory, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self._rx_lock = threading.Lock()
        self._decode_lock = threading.Lock()
        self._closed = False
        self._pending_msg: Any = None
        self._pending_t_rx: float = 0.0
        self._latest_state: RobotState | None = None
        self._latest_meta_src: Any = None
        self._latest_meta_is_cdr: bool = False
        self._latest_meta: dict[str, Any] = {}
        self._lowstate_received = 0
        self._lowstate_crc_bad = 0
        self._commands_sent = 0
        self._write_errors = 0

        self._crc = CRC()
        self._lowcmd_msg = unitree_hg_msg_dds__LowCmd_()
        self._lowcmd_msg.reserve = [0, 0, 0, 0]

        self._pub = None
        if not self.read_only:
            self._pub = ChannelPublisher(endpoint.lowcmd_topic, LowCmd_)
            self._pub.Init()

        self._cdr_reader: _DdscRawLowStateReader | None = None
        self._sub = None
        try:
            participant = getattr(ChannelFactory(), "_ChannelFactory__participant", None)
            self._cdr_reader = _DdscRawLowStateReader(participant, endpoint.lowstate_topic, LowState_, depth=32)
        except Exception:
            self._sub = ChannelSubscriber(endpoint.lowstate_topic, LowState_)
            self._sub.Init(self._on_lowstate, 0)

        self._ms = MotionSwitcherClient()
        self._ms.SetTimeout(float(endpoint.motion_switcher_timeout_s))
        self._ms.Init()

    def _on_lowstate(self, msg: Any) -> None:
        t_rx = time.perf_counter()
        with self._rx_lock:
            if self._closed:
                return
        if not verify_hg_lowstate_crc(msg):
            with self._rx_lock:
                self._lowstate_crc_bad += 1
            return
        with self._rx_lock:
            if self._closed:
                return
            self._pending_msg = msg
            self._pending_t_rx = t_rx
            self._lowstate_received += 1

    def _drain_cdr_locked(self) -> None:
        """Drain raw CDR samples when using _DdscRawLowStateReader (caller holds _decode_lock)."""
        if self._cdr_reader is None:
            return
        with self._rx_lock:
            if self._closed:
                return
        cdr, n_good, n_bad = self._cdr_reader.drain()
        t_rx = time.perf_counter()
        if n_good or n_bad:
            with self._rx_lock:
                self._lowstate_received += n_good
                self._lowstate_crc_bad += n_bad
        if cdr is not None:
            self._latest_state = decode_hg_lowstate_cdr(cdr, t_rx_s=t_rx, button_bits=self.button_bits)
            self._latest_meta_src = cdr
            self._latest_meta_is_cdr = True

    def _sync_decoded_locked(self) -> None:
        if self._cdr_reader is not None:
            self._drain_cdr_locked()
            return
        with self._rx_lock:
            msg = self._pending_msg
            t_rx = self._pending_t_rx
            self._pending_msg = None
        if msg is not None:
            self._latest_state = decode_hg_lowstate(msg, t_rx_s=t_rx, button_bits=self.button_bits)
            self._latest_meta_src = msg
            self._latest_meta_is_cdr = False

    def latest_state(self) -> RobotState | None:
        with self._decode_lock:
            self._sync_decoded_locked()
            return self._latest_state

    def latest_meta(self) -> dict[str, Any]:
        with self._decode_lock:
            self._sync_decoded_locked()
            src = self._latest_meta_src
            if src is not None and (not self._latest_meta or self._latest_meta.get("_src") is not src):
                if self._latest_meta_is_cdr:
                    meta = decode_hg_lowstate_meta_cdr(src)
                else:
                    meta = {
                        "version": [int(v) for v in src.version],
                        "mode_pr": int(src.mode_pr),
                        "mode_machine": int(src.mode_machine),
                        "tick": int(src.tick),
                        "rpy_rad": [float(v) for v in src.imu_state.rpy],
                        "accel_m_s2": [float(v) for v in src.imu_state.accelerometer],
                    }
                meta["_src"] = src
                self._latest_meta = meta
            return {k: v for k, v in self._latest_meta.items() if k != "_src"}

    def write_command(self, cmd, *, mode_pr: int, mode_machine: int) -> bool:
        if self.read_only or self._pub is None:
            raise RuntimeError("UnitreeSdk2Transport is read-only; refusing to publish LowCmd_.")
        with self._rx_lock:
            if self._closed:
                return False
        fields = hg_lowcmd_fields(cmd, mode_pr=int(mode_pr), mode_machine=int(mode_machine))
        fill_hg_lowcmd_message(self._lowcmd_msg, fields)
        self._lowcmd_msg.crc = int(self._crc.Crc(self._lowcmd_msg))
        ok = bool(self._pub.Write(self._lowcmd_msg))
        with self._rx_lock:
            if ok:
                self._commands_sent += 1
            else:
                self._write_errors += 1
        return ok

    def check_motion_mode(self) -> tuple[int, str]:
        code, data = self._ms.CheckMode()
        name = ""
        if isinstance(data, dict):
            name = str(data.get("name", "") or "")
        return int(code), name

    def release_motion_mode(self) -> int:
        code, _ = self._ms.ReleaseMode()
        return int(code)

    def select_motion_mode(self, name: str) -> int:
        code, _ = self._ms.SelectMode(str(name))
        return int(code)

    def stats(self) -> dict[str, Any]:
        if getattr(self, "_cdr_reader", None) is not None:
            with self._decode_lock:
                self._drain_cdr_locked()
        with self._rx_lock:
            return {
                "target": self.endpoint.target,
                "domain_id": self.endpoint.domain_id,
                "interface": self.endpoint.interface,
                "address": self.endpoint.address,
                "read_only": self.read_only,
                "lowstate_received": int(self._lowstate_received),
                "lowstate_crc_bad": int(self._lowstate_crc_bad),
                "commands_sent": int(self._commands_sent),
                "write_errors": int(self._write_errors),
            }

    def close(self) -> None:
        with self._rx_lock:
            if self._closed:
                return
            self._closed = True
            self._pending_msg = None
        cdr_reader, self._cdr_reader = self._cdr_reader, None
        sub, self._sub = self._sub, None
        pub, self._pub = self._pub, None
        if cdr_reader is not None:
            try:
                cdr_reader.close()
            except Exception:
                pass
        if sub is not None:
            try:
                sub.Close()
            except Exception:
                pass
        if pub is not None:
            try:
                pub.Close()
            except Exception:
                pass
        if pub is not None:
            try:
                pub.Close()
            except Exception:
                pass
