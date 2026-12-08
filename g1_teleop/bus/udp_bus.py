"""Cross-host UDP adapter of the latest-state reference bus (opt-in Wi-Fi / LAN transport for onboard WBC deployment).

Default pipeline behaviour is untouched: `shm_seqlock` remains the default transport unless a `udp://` bus endpoint is
explicitly configured or passed on the CLI (`g1_teleop.bus.endpoint`).

Contract
--------
Input (`UdpReferencePublisher.publish`):
  - `ref`: validated `RobotReference` (`contracts.messages`; m, rad, m/s, rad/s, s; world frame W +X fwd / +Y left /
    +Z up; pelvis-frame root angular velocity; 29-DoF SDK joint order; unit quaternions `[w, x, y, z]`).
  - Stamps wire transmit time `t_tx_s = host_now_s()` (publisher host `CLOCK_MONOTONIC` s, or explicit `t_host_s` in
    deterministic tests) into the payload's `t_host_publish_s` slot, increments 64-bit `tx_seq`, and sends one atomic
    680-byte UDP datagram (`< 1500` B Wi-Fi / Ethernet MTU: never IP-fragmented). Returns the stamped copy.
Output (`UdpReferenceSubscriber.latest`):
  - `RobotReference | None`: newest accepted sample (fresh numpy arrays on every call, never torn, never queued), or
    `None` before the first valid datagram or while a competing-publisher conflict is active.
Time base & Cross-host clock mapping (`time_mode`):
  - `t_capture_s` (camera PTP device time, s) passes through untouched.
  - Because publisher and subscriber run on separate hosts with independent `CLOCK_MONOTONIC` origins and crystal skew,
    the subscriber maps `(t_tx_s, t_rx_s)` into its own `CLOCK_MONOTONIC` before writing `ref.t_host_publish_s`:
    * `"clock_mapper"` (default): sliding lower-envelope linear programming estimator (`OneWayClockMapper`, cf. Moon,
      Skelly & Towsley 1999 and `camera_rig/clock.py`, kept self-contained here so `bus` never imports `camera_rig`).
      Estimates `t_est_s = a + d_min + b * t_tx_s` and clamps `t_host_publish_s = min(t_est_s, t_rx_s)` (monotonically
      non-decreasing within a publisher epoch). Under normal jitter this preserves exact source frame spacing `dt` for
      `RateMatchedReferenceConditioner`; during a Wi-Fi stall of `D` ms (`t_rx_s - t_est_s = D`), the returned sample
      honestly carries `age >= D` ms so `G1Controller` (`watchdog.reference_stale_ms = 100 ms`) rejects stale bursts
      instead of treating delayed packets as fresh motion (`AGENTS.md`). Clamping `<= t_rx_s` guarantees `age >= 0`
      (never trips `reference_max_future_ms`).
    * `"arrival"`: stamps `ref.t_host_publish_s = t_rx_s` directly (diagnostic / synthetic tests only; hides network
      queueing stalls from `reference_stale_ms`).
    * `"same_host"`: keeps `t_tx_s` unchanged (loopback deterministic tests sharing one `CLOCK_MONOTONIC`).
Wire format (`FRAME_SIZE = 680` bytes little-endian):
   0  8s   magic `b"G1TREFUD"`
   8  u32  UDP layout version (`UDP_LAYOUT_VERSION = 1`)
  12  u32  payload layout version (`REFERENCE_LAYOUT_VERSION = 1`)
  16  u32  payload float64 count (`REFERENCE_PACKED_SIZE = 77`)
  20  u32  CRC-32 over `bus_id (16 B) + payload (616 B)`
  24  u64  `tx_seq` (strictly increasing per publisher instance, starting at 1)
  32  16s  `sender_epoch` (random 128-bit UUID per `UdpReferencePublisher` instance)
  48  16s  `bus_id` (`BLAKE2s-128` of the validated ASCII bus name)
  64  616B `pack_reference` (`77` `<f8` values)
Failure behaviour:
  - Malformed / non-finite `RobotReference` at publish -> `ValueError` (nothing sent).
  - Closed publisher or forked child -> `BusError`.
  - Pure `decode_udp_frame` raises `BusLayoutError` on bad magic / version / size / bus name and `BusError` on CRC
    mismatch. Inside `UdpReferenceSubscriber`, malformed / foreign / bad-CRC / duplicate / out-of-order datagrams are
    dropped and counted in `stats()` without raising in `latest()`, so stray UDP traffic never kills the 50 Hz robot
    policy thread.
  - Competing publishers: if >= 2 distinct `sender_epoch`s transmit on the same bus within `owner_lease_s`, the
    subscriber enters conflict mode (`stats()["in_conflict"] == True`, `n_competing_packets` incremented) and `latest()`
    returns `None` so `G1Controller` smoothly engages `LossFallback -> STANCE` rather than jumping between two senders.
    Once a single publisher remains active past `owner_lease_s`, ownership and clock mapping recover cleanly.
Verification:
  - `g1_teleop/tests/test_bus_udp.py` (wire round-trip, CRC/foreign/wrong-bus rejection, duplicate & out-of-order drop,
    sequence-gap loss stats, cross-host clock offset + 80 ppm drift + Wi-Fi stall rejection, competing-publisher safety
    lockout & recovery, loopback live socket pub/sub in both runtimes).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import logging
import math
import os
import select
import socket
import struct
import threading
import uuid
import zlib
from typing import Any, Callable

import numpy as np

from ..contracts.conventions import host_now_s
from ..contracts.messages import (
    N_JOINTS,
    REFERENCE_LAYOUT_VERSION,
    REFERENCE_PACKED_SIZE,
    REFERENCE_PACKED_SLICES,
    RobotReference,
    pack_reference,
    unpack_reference,
)
from ..contracts.roban import (
    N_ROBAN_JOINTS,
    ROBAN_REFERENCE_LAYOUT_VERSION,
    ROBAN_REFERENCE_PACKED_SIZE,
    ROBAN_REFERENCE_PACKED_SLICES,
    pack_roban_reference,
    unpack_roban_reference,
)
from .shm_seqlock import BusError, BusLayoutError, _bus_config, validate_bus_name

__all__ = [
    "DEFAULT_ROBAN_UDP_PORT",
    "DEFAULT_UDP_PORT",
    "ROBAN_UDP_FRAME_SIZE",
    "TIME_MODES",
    "UDP_FRAME_HEADER",
    "UDP_FRAME_MAGIC",
    "UDP_FRAME_SIZE",
    "UDP_LAYOUT_VERSION",
    "UDP_PAYLOAD_TYPES",
    "OneWayClockMapper",
    "OneWayClockConfig",
    "UdpReferencePublisher",
    "UdpReferenceSubscriber",
    "bus_id_bytes",
    "decode_udp_frame",
    "encode_udp_frame",
]

_log = logging.getLogger("g1_teleop.bus.udp")

UDP_FRAME_MAGIC = b"G1TREFUD"
UDP_LAYOUT_VERSION = 1
DEFAULT_UDP_PORT = 28765
DEFAULT_ROBAN_UDP_PORT = 28766
TIME_MODES = ("clock_mapper", "arrival", "same_host")

UDP_FRAME_HEADER = struct.Struct("<8sIIIIQ16s16s")  # 64 bytes
UDP_PAYLOAD_BYTES = 8 * REFERENCE_PACKED_SIZE       # 616 bytes (G1 29-DoF)
UDP_FRAME_SIZE = UDP_FRAME_HEADER.size + UDP_PAYLOAD_BYTES  # 680 bytes (G1 29-DoF)
ROBAN_UDP_PAYLOAD_BYTES = 8 * ROBAN_REFERENCE_PACKED_SIZE   # 488 bytes (Roban S17 21-DoF)
ROBAN_UDP_FRAME_SIZE = UDP_FRAME_HEADER.size + ROBAN_UDP_PAYLOAD_BYTES  # 552 bytes (Roban S17 21-DoF)
_T_HOST_SLICE = REFERENCE_PACKED_SLICES["t_host_publish_s"]


@dataclass(frozen=True)
class _UdpPayloadSpec:
    kind: str
    layout_version: int
    packed_size: int
    frame_size: int
    n_joints: int
    pack: Callable[[RobotReference], np.ndarray]
    unpack: Callable[[np.ndarray], RobotReference]
    t_host_slice: slice
    default_bus_key: str
    default_port_key: str
    default_port_fallback: int


_UDP_PAYLOAD_SPECS: dict[str, _UdpPayloadSpec] = {
    "robot": _UdpPayloadSpec(
        kind="robot",
        layout_version=REFERENCE_LAYOUT_VERSION,
        packed_size=REFERENCE_PACKED_SIZE,
        frame_size=UDP_FRAME_SIZE,
        n_joints=N_JOINTS,
        pack=pack_reference,
        unpack=unpack_reference,
        t_host_slice=REFERENCE_PACKED_SLICES["t_host_publish_s"],
        default_bus_key="default_bus_name",
        default_port_key="default_port",
        default_port_fallback=DEFAULT_UDP_PORT,
    ),
    "roban_s17": _UdpPayloadSpec(
        kind="roban_s17",
        layout_version=ROBAN_REFERENCE_LAYOUT_VERSION,
        packed_size=ROBAN_REFERENCE_PACKED_SIZE,
        frame_size=ROBAN_UDP_FRAME_SIZE,
        n_joints=N_ROBAN_JOINTS,
        pack=pack_roban_reference,
        unpack=unpack_roban_reference,
        t_host_slice=ROBAN_REFERENCE_PACKED_SLICES["t_host_publish_s"],
        default_bus_key="roban_bus_name",
        default_port_key="roban_udp_port",
        default_port_fallback=DEFAULT_ROBAN_UDP_PORT,
    ),
}
UDP_PAYLOAD_TYPES = tuple(_UDP_PAYLOAD_SPECS)


def _payload_spec(payload: str) -> _UdpPayloadSpec:
    spec = _UDP_PAYLOAD_SPECS.get(str(payload))
    if spec is None:
        raise ValueError(f"UDP payload must be one of {UDP_PAYLOAD_TYPES}, got {payload!r}")
    return spec


def bus_id_bytes(name: str) -> bytes:
    """Deterministic 16-byte tag for validated bus `name` (rejects cross-bus datagrams on a shared port)."""
    clean = validate_bus_name(name)
    return hashlib.blake2s(clean.encode("ascii"), digest_size=16).digest()


# ---- self-contained one-way clock mapper (tx monotonic -> rx monotonic) ---------------------------------------------
@dataclass(frozen=True)
class OneWayClockConfig:
    window_s: float = 30.0
    block_s: float = 0.5
    min_span_s: float = 2.0
    max_negative_residual_s: float = 0.002
    max_positive_residual_s: float = 0.25
    step_persist_s: float = 1.0
    max_drift_ppm: float = 500.0
    residual_history: int = 2048

    def __post_init__(self) -> None:
        for attr in ("window_s", "block_s", "min_span_s", "max_negative_residual_s",
                     "max_positive_residual_s", "step_persist_s", "max_drift_ppm"):
            v = float(getattr(self, attr))
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"OneWayClockConfig.{attr} must be finite and > 0")
        if self.block_s >= self.window_s or self.min_span_s >= self.window_s:
            raise ValueError("block_s and min_span_s must be < window_s")
        if int(self.residual_history) < 1:
            raise ValueError("residual_history must be >= 1")

    @classmethod
    def from_dict(cls, d: dict | None) -> "OneWayClockConfig":
        if not d:
            return cls()
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def _lower_hull_indices(x: np.ndarray, y: np.ndarray) -> list[int]:
    hull: list[int] = []
    for i in range(len(x)):
        while len(hull) >= 2:
            o, a = hull[-2], hull[-1]
            cross = (x[a] - x[o]) * (y[i] - y[o]) - (y[a] - y[o]) * (x[i] - x[o])
            if cross <= 0.0:
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


class OneWayClockMapper:
    """Lower-envelope sender -> receiver monotonic clock mapper from `(t_tx_s, t_rx_s)` pairs."""

    def __init__(self, cfg: OneWayClockConfig | None = None) -> None:
        self.cfg = cfg or OneWayClockConfig()
        self.n_updates = 0
        self.n_accepted = 0
        self.n_rejected_low = 0
        self.n_resets = 0
        self._resid: deque[float] = deque(maxlen=int(self.cfg.residual_history))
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
        taus = np.array([b[1] for b in self._blocks], dtype=np.float64)
        etas = np.array([b[2] for b in self._blocks], dtype=np.float64)
        span = float(taus[-1] - taus[0])
        if n < 2 or span < self.cfg.min_span_s:
            self._b = 1.0
            self._a = float(np.min(etas - taus))
            self._slope_estimated = False
            return
        hull = _lower_hull_indices(taus, etas)
        th, eh = taus[hull], etas[hull]
        if len(hull) < 2:
            b = 1.0
        else:
            t_mid = 0.5 * (taus[0] + taus[-1])
            idx = int(np.searchsorted(th, t_mid, side="right"))
            idx = max(1, min(len(th) - 1, idx))
            dt = float(th[idx] - th[idx - 1])
            b = float((eh[idx] - eh[idx - 1]) / dt) if dt > 1e-9 else 1.0
        max_d = 1e-6 * self.cfg.max_drift_ppm
        b = float(np.clip(b, 1.0 - max_d, 1.0 + max_d))
        self._b = b
        self._a = float(np.min(etas - b * taus))
        self._slope_estimated = True

    def update_and_map(self, t_tx_s: float, t_rx_s: float) -> float:
        """Update with `(t_tx_s, t_rx_s)` and return causal `t_mapped_s <= t_rx_s` in receiver monotonic time."""
        tx, rx = float(t_tx_s), float(t_rx_s)
        if not (math.isfinite(tx) and math.isfinite(rx)):
            return rx
        self.n_updates += 1
        if self._tx_ref is None or self._rx_ref is None or self._a is None:
            self._start(tx, rx)
            return rx

        tau = tx - self._tx_ref
        eta = rx - self._rx_ref
        if tau < self._newest_tau - self.cfg.window_s:
            self.n_resets += 1
            self._clear()
            self._start(tx, rx)
            return rx

        if self._slope_estimated:
            pred = self._a + self._b * tau
            resid = eta - pred
            kind = ("low" if resid < -self.cfg.max_negative_residual_s
                    else ("high" if resid > self.cfg.max_positive_residual_s else None))
            if kind is not None:
                if self._anomaly_kind != kind:
                    self._anomaly_kind, self._anomaly_start_tau = kind, tau
                elif tau - self._anomaly_start_tau >= self.cfg.step_persist_s:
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
        b_idx = math.floor(tau / self.cfg.block_s)
        offset_1 = eta - tau
        if not self._blocks or b_idx > self._blocks[-1][0]:
            self._blocks.append([float(b_idx), tau, eta])
        else:
            # Find matching block or insert in order
            pos = len(self._blocks) - 1
            while pos >= 0 and self._blocks[pos][0] > b_idx:
                pos -= 1
            if pos >= 0 and self._blocks[pos][0] == b_idx:
                prev_off = self._blocks[pos][2] - self._blocks[pos][1]
                if offset_1 < prev_off:
                    self._blocks[pos][1], self._blocks[pos][2] = tau, eta
            else:
                self._blocks.insert(pos + 1, [float(b_idx), tau, eta])

        cutoff = self._newest_tau - self.cfg.window_s
        while len(self._blocks) > 1 and self._blocks[0][1] < cutoff:
            self._blocks.pop(0)

        self._refit()
        self.n_accepted += 1
        assert self._a is not None
        est = self._rx_ref + self._a + self._b * tau
        excess = max(0.0, rx - est)
        self._resid.append(excess)
        return min(rx, est)

    def stats(self) -> dict[str, Any]:
        excess_ms: dict[str, float | int] = {"n": len(self._resid), "p50": 0.0, "p99": 0.0, "max": 0.0}
        if self._resid:
            arr = 1e3 * np.asarray(self._resid, dtype=np.float64)
            excess_ms = {
                "n": int(arr.size),
                "p50": round(float(np.percentile(arr, 50.0)), 3),
                "p99": round(float(np.percentile(arr, 99.0)), 3),
                "max": round(float(np.max(arr)), 3),
            }
        return {
            "valid": self._a is not None,
            "slope_estimated": self._slope_estimated,
            "drift_ppm": round(1e6 * (self._b - 1.0), 3),
            "blocks": len(self._blocks),
            "n_updates": self.n_updates,
            "n_accepted": self.n_accepted,
            "n_rejected_low": self.n_rejected_low,
            "n_resets": self.n_resets,
            "excess_delay_ms": excess_ms,
        }


# ---- wire encode / decode -------------------------------------------------------------------------------------------
def encode_udp_frame(
    packed: np.ndarray,
    *,
    bus_id: bytes,
    tx_seq: int,
    sender_epoch: bytes,
    payload: str = "robot",
) -> bytes:
    """Pack a reference float64 array (`77` for G1 `robot` -> 680 B; `61` for `roban_s17` -> 552 B) into a UDP frame."""
    spec = _payload_spec(payload)
    p = np.ascontiguousarray(packed, dtype="<f8")
    if p.shape != (spec.packed_size,):
        raise ValueError(f"packed {spec.kind!r} reference must have shape ({spec.packed_size},), got {p.shape}")
    if len(bus_id) != 16:
        raise ValueError("bus_id must be 16 bytes")
    if len(sender_epoch) != 16:
        raise ValueError("sender_epoch must be 16 bytes")
    if int(tx_seq) < 1:
        raise ValueError("tx_seq must be >= 1")
    payload_bytes = p.tobytes()
    crc = zlib.crc32(payload_bytes, zlib.crc32(bus_id)) & 0xFFFFFFFF
    header = UDP_FRAME_HEADER.pack(
        UDP_FRAME_MAGIC,
        UDP_LAYOUT_VERSION,
        spec.layout_version,
        spec.packed_size,
        crc,
        int(tx_seq),
        bytes(sender_epoch),
        bytes(bus_id),
    )
    return header + payload_bytes


def decode_udp_frame(
    frame: bytes,
    *,
    expected_bus_id: bytes | None = None,
    payload: str = "robot",
) -> tuple[np.ndarray, int, bytes, bytes]:
    """Decode a UDP wire datagram -> `(packed, tx_seq, sender_epoch, bus_id)` for `payload` (`'robot'` or `'roban_s17'`).

    Raises `BusLayoutError` on wrong magic / version / size / bus_id, and `BusError` on CRC-32 mismatch.
    """
    spec = _payload_spec(payload)
    if not isinstance(frame, (bytes, bytearray, memoryview)):
        raise BusLayoutError(f"UDP frame must be bytes-like, got {type(frame).__name__}")
    b = bytes(frame)
    if len(b) != spec.frame_size:
        raise BusLayoutError(f"UDP frame size {len(b)} != expected {spec.frame_size} bytes for payload {spec.kind!r}")
    magic, layout, pl, pc, crc, tx_seq, epoch, bid = UDP_FRAME_HEADER.unpack_from(b, 0)
    if magic != UDP_FRAME_MAGIC:
        raise BusLayoutError(f"UDP frame magic {magic!r} != {UDP_FRAME_MAGIC!r}")
    if layout != UDP_LAYOUT_VERSION:
        raise BusLayoutError(f"UDP layout version {layout} != {UDP_LAYOUT_VERSION}")
    if pl != spec.layout_version or pc != spec.packed_size:
        raise BusLayoutError(
            f"UDP payload layout {pl} / count {pc} != {spec.layout_version} / {spec.packed_size} ({spec.kind!r})"
        )
    if expected_bus_id is not None and bid != expected_bus_id:
        raise BusLayoutError("UDP frame bus_id does not match subscriber bus name")
    payload_bytes = b[UDP_FRAME_HEADER.size:]
    calc_crc = zlib.crc32(payload_bytes, zlib.crc32(bid)) & 0xFFFFFFFF
    if calc_crc != crc:
        raise BusError("UDP frame CRC-32 mismatch")
    if tx_seq < 1:
        raise BusError("UDP frame tx_seq must be >= 1")
    arr = np.frombuffer(payload_bytes, dtype="<f8").astype(np.float64, copy=True)
    return arr, int(tx_seq), bytes(epoch), bytes(bid)


def _udp_cfg() -> dict[str, Any]:
    cfg = _bus_config()
    return dict(cfg.get("udp") or {})


# ---- publisher & subscriber -----------------------------------------------------------------------------------------
class UdpReferencePublisher:
    """Single-sender UDP publisher of `RobotReference` datagrams (`'robot'` 29-DoF or `'roban_s17'` 21-DoF)."""

    def __init__(
        self,
        name: str | None = None,
        *,
        host: str = "127.0.0.1",
        port: int | None = None,
        sock: Any = None,
        sender_epoch: bytes | None = None,
        payload: str = "robot",
    ) -> None:
        cfg = _bus_config()
        ucfg = _udp_cfg()
        self._spec = _payload_spec(payload)
        self.payload = self._spec.kind
        self.name = validate_bus_name(cfg[self._spec.default_bus_key] if name is None else name)
        self._bus_id = bus_id_bytes(self.name)
        if not host or not str(host).strip():
            raise ValueError("UdpReferencePublisher requires a non-empty destination host")
        self.host = str(host).strip()
        default_port = int(ucfg.get(self._spec.default_port_key, self._spec.default_port_fallback))
        self.port = int(default_port if port is None else port)
        if not (1 <= self.port <= 65535):
            raise ValueError(f"UDP port must be in 1..65535, got {self.port}")
        self.sender_epoch = uuid.uuid4().bytes if sender_epoch is None else bytes(sender_epoch)
        if len(self.sender_epoch) != 16:
            raise ValueError("sender_epoch must be 16 bytes")
        self._owns_sock = sock is None
        if sock is None:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setblocking(False)
            self._sock = s
        else:
            self._sock = sock
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._closed = False
        self._tx_seq = 0
        self._n_send_errors = 0

    @property
    def closed(self) -> bool:
        return self._closed

    def publish(self, ref: RobotReference, *, t_host_s: float | None = None) -> RobotReference:
        ref.validate(n_joints=self._spec.n_joints)
        if self._closed:
            raise BusError(f"udp bus {self.name!r}: publisher is closed")
        if os.getpid() != self._pid:
            raise BusError(f"udp bus {self.name!r}: publisher used in a forked child; create it after forking")
        stamp = host_now_s() if t_host_s is None else float(t_host_s)
        if not math.isfinite(stamp):
            raise ValueError("t_host_s must be finite")
        packed = self._spec.pack(ref)
        packed[self._spec.t_host_slice] = stamp
        stamped = self._spec.unpack(packed)
        with self._lock:
            if self._closed:
                raise BusError(f"udp bus {self.name!r}: publisher is closed")
            next_seq = self._tx_seq + 1
            datagram = encode_udp_frame(
                packed,
                bus_id=self._bus_id,
                tx_seq=next_seq,
                sender_epoch=self.sender_epoch,
                payload=self.payload,
            )
            try:
                self._sock.sendto(datagram, (self.host, self.port))
            except BlockingIOError:
                # Non-blocking UDP send buffer momentarily full: drop oldest-style by skipping wire send,
                # still counting send_errors for diagnostics.
                self._n_send_errors += 1
                return stamped
            except OSError as exc:
                self._n_send_errors += 1
                raise BusError(f"udp bus {self.name!r} -> {self.host}:{self.port}: sendto failed: {exc}") from exc
            self._tx_seq = next_seq
        return stamped

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "transport": "udp",
                "payload": self.payload,
                "name": self.name,
                "target": f"{self.host}:{self.port}",
                "sender_epoch": self.sender_epoch.hex(),
                "packets_sent": self._tx_seq,
                "send_errors": self._n_send_errors,
                "closed": self._closed,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._owns_sock:
                try:
                    self._sock.close()
                except OSError:
                    pass

    def __enter__(self) -> "UdpReferencePublisher":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class UdpReferenceSubscriber:
    """Latest-state UDP subscriber for `RobotReference` with cross-host clock mapping and conflict lockout."""

    def __init__(
        self,
        name: str | None = None,
        *,
        bind_host: str | None = None,
        port: int | None = None,
        time_mode: str | None = None,
        owner_lease_s: float | None = None,
        recv_buf_bytes: int | None = None,
        validate: bool = True,
        background_rx: bool | None = None,
        sock: Any = None,
        now_fn: Callable[[], float] = host_now_s,
        clock_cfg: OneWayClockConfig | dict | None = None,
        payload: str = "robot",
    ) -> None:
        cfg = _bus_config()
        ucfg = _udp_cfg()
        self._spec = _payload_spec(payload)
        self.payload = self._spec.kind
        self.name = validate_bus_name(cfg[self._spec.default_bus_key] if name is None else name)
        self._bus_id = bus_id_bytes(self.name)
        self.bind_host = str(ucfg.get("bind_host", "0.0.0.0") if bind_host is None else (bind_host or "0.0.0.0"))
        default_port = int(ucfg.get(self._spec.default_port_key, self._spec.default_port_fallback))
        self.port = int(default_port if port is None else port)
        if not (0 <= self.port <= 65535):
            raise ValueError(f"UDP port must be in 0..65535, got {self.port}")
        tm = str(ucfg.get("time_mode", "clock_mapper") if time_mode is None else time_mode)
        if tm not in TIME_MODES:
            raise ValueError(f"time_mode must be one of {TIME_MODES}, got {tm!r}")
        self.time_mode = tm
        lease = float(ucfg.get("owner_lease_s", 2.0) if owner_lease_s is None else owner_lease_s)
        if not (math.isfinite(lease) and lease > 0.0):
            raise ValueError("owner_lease_s must be finite and > 0")
        self.owner_lease_s = lease
        self.validate = bool(validate)
        self._now_fn = now_fn

        if isinstance(clock_cfg, OneWayClockConfig):
            ccfg = clock_cfg
        elif isinstance(clock_cfg, dict):
            ccfg = OneWayClockConfig.from_dict(clock_cfg)
        else:
            ccfg = OneWayClockConfig.from_dict(ucfg.get("clock_mapper"))
        self._clock = OneWayClockMapper(ccfg)

        self._owns_sock = sock is None
        if sock is None:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            rbuf = int(ucfg.get("recv_buf_bytes", 65536) if recv_buf_bytes is None else recv_buf_bytes)
            if rbuf > 0:
                try:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rbuf)
                except OSError:
                    pass
            s.setblocking(False)
            try:
                s.bind((self.bind_host, self.port))
            except OSError as exc:
                s.close()
                raise BusError(f"udp bus {self.name!r}: cannot bind {self.bind_host}:{self.port}: {exc}") from exc
            self.port = int(s.getsockname()[1])
            self._sock = s
        else:
            self._sock = sock

        self._lock = threading.Lock()
        self._closed = False
        self._stop_rx = threading.Event()
        self._latest_packed: np.ndarray | None = None
        self._active_epoch: bytes | None = None
        self._epoch_last_rx: dict[bytes, float] = {}
        self._in_conflict = False
        self._last_tx_seq = 0
        self._last_mapped_t = -math.inf
        self._last_peer: tuple[str, int] | None = None

        # Telemetry counters
        self._n_datagrams = 0
        self._n_accepted = 0
        self._n_bad_layout = 0
        self._n_wrong_bus = 0
        self._n_crc_bad = 0
        self._n_invalid_ref = 0
        self._n_duplicate = 0
        self._n_out_of_order = 0
        self._n_seq_gaps = 0
        self._n_missing_seq = 0
        self._n_competing = 0
        self._n_epoch_switches = 0

        use_bg = (sock is None) if background_rx is None else bool(background_rx)
        self._rx_thread: threading.Thread | None = None
        if use_bg:
            self._rx_thread = threading.Thread(
                target=self._rx_loop, name=f"g1_udp_ref_{self.port}", daemon=True
            )
            self._rx_thread.start()

    @property
    def closed(self) -> bool:
        return self._closed

    def _ingest_datagram(self, raw: bytes, t_rx_s: float, peer: Any = None) -> None:
        """Validate and ingest one raw UDP datagram under `self._lock`."""
        self._n_datagrams += 1
        try:
            packed, tx_seq, epoch, bid = decode_udp_frame(raw, payload=self.payload)
        except BusLayoutError:
            self._n_bad_layout += 1
            return
        except BusError:
            self._n_crc_bad += 1
            return

        if bid != self._bus_id:
            self._n_wrong_bus += 1
            return

        try:
            ref = self._spec.unpack(packed)
            if self.validate:
                ref.validate(n_joints=self._spec.n_joints)
            t_tx_s = float(packed[self._spec.t_host_slice][0])
            if not math.isfinite(t_tx_s):
                raise ValueError("non-finite wire t_host_publish_s")
        except (ValueError, TypeError):
            self._n_invalid_ref += 1
            return

        # Prune expired publisher leases and check for concurrent competing publishers
        expired = [ep for ep, ts in self._epoch_last_rx.items() if (t_rx_s - ts) > self.owner_lease_s]
        for ep in expired:
            del self._epoch_last_rx[ep]
        self._epoch_last_rx[epoch] = t_rx_s
        if len(self._epoch_last_rx) > 8:
            oldest = min(self._epoch_last_rx.items(), key=lambda kv: kv[1])[0]
            if oldest != epoch:
                del self._epoch_last_rx[oldest]

        if len(self._epoch_last_rx) > 1:
            self._n_competing += 1
            if not self._in_conflict:
                self._in_conflict = True
                self._latest_packed = None
                _log.error(
                    "udp bus %r on port %d: >=2 competing publishers active (peer=%r); locking out reference updates "
                    "until a single publisher remains for %.2f s",
                    self.name, self.port, peer, self.owner_lease_s,
                )
            return

        if self._in_conflict:
            self._in_conflict = False
            _log.warning("udp bus %r on port %d: competing-publisher conflict cleared", self.name, self.port)

        if self._active_epoch != epoch:
            if self._active_epoch is not None:
                self._n_epoch_switches += 1
            self._active_epoch = epoch
            self._last_tx_seq = 0
            self._last_mapped_t = -math.inf
            self._clock.reset()

        if tx_seq == self._last_tx_seq:
            self._n_duplicate += 1
            return
        if tx_seq < self._last_tx_seq:
            self._n_out_of_order += 1
            return
        if self._last_tx_seq > 0 and tx_seq > self._last_tx_seq + 1:
            self._n_seq_gaps += 1
            self._n_missing_seq += int(tx_seq - self._last_tx_seq - 1)
        self._last_tx_seq = tx_seq

        if self.time_mode == "same_host":
            t_pub = t_tx_s
        elif self.time_mode == "arrival":
            t_pub = t_rx_s
        else:
            t_pub = self._clock.update_and_map(t_tx_s, t_rx_s)
            if self._last_mapped_t > -math.inf and t_pub < self._last_mapped_t:
                t_pub = min(t_rx_s, self._last_mapped_t)
            self._last_mapped_t = t_pub

        packed[self._spec.t_host_slice] = t_pub
        self._latest_packed = packed
        self._n_accepted += 1
        if isinstance(peer, tuple) and len(peer) >= 2:
            self._last_peer = (str(peer[0]), int(peer[1]))

    def _drain_socket_nonblocking(self, max_packets: int = 256) -> None:
        for _ in range(max_packets):
            try:
                raw, peer = self._sock.recvfrom(2048)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break
            t_rx = float(self._now_fn())
            with self._lock:
                if self._closed:
                    break
                self._ingest_datagram(raw, t_rx, peer)

    def _rx_loop(self) -> None:
        while not self._stop_rx.is_set():
            try:
                rlist, _, _ = select.select([self._sock], [], [], 0.05)
            except (OSError, ValueError):
                if self._stop_rx.is_set():
                    break
                continue
            if rlist:
                self._drain_socket_nonblocking()

    def latest(self) -> RobotReference | None:
        if self._closed:
            raise BusError(f"udp bus {self.name!r}: subscriber is closed")
        if self._rx_thread is None:
            self._drain_socket_nonblocking()
        with self._lock:
            if self._in_conflict or self._latest_packed is None:
                return None
            packed_copy = self._latest_packed.copy()
        return self._spec.unpack(packed_copy)

    def stats(self) -> dict[str, Any]:
        if self._rx_thread is None and not self._closed:
            self._drain_socket_nonblocking()
        with self._lock:
            return {
                "transport": "udp",
                "payload": self.payload,
                "name": self.name,
                "bind": f"{self.bind_host}:{self.port}",
                "time_mode": self.time_mode,
                "active_epoch": None if self._active_epoch is None else self._active_epoch.hex(),
                "last_peer": None if self._last_peer is None else f"{self._last_peer[0]}:{self._last_peer[1]}",
                "in_conflict": self._in_conflict,
                "datagrams_received": self._n_datagrams,
                "packets_accepted": self._n_accepted,
                "last_tx_seq": self._last_tx_seq,
                "seq_gaps": self._n_seq_gaps,
                "missing_packets": self._n_missing_seq,
                "duplicates": self._n_duplicate,
                "out_of_order": self._n_out_of_order,
                "bad_layout": self._n_bad_layout,
                "wrong_bus": self._n_wrong_bus,
                "crc_bad": self._n_crc_bad,
                "invalid_reference": self._n_invalid_ref,
                "competing_packets": self._n_competing,
                "epoch_switches": self._n_epoch_switches,
                "clock": self._clock.stats(),
            }

    def close(self) -> None:
        self._stop_rx.set()
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._owns_sock:
                try:
                    self._sock.close()
                except OSError:
                    pass
        if self._rx_thread is not None and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=0.25)

    def __enter__(self) -> "UdpReferenceSubscriber":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
