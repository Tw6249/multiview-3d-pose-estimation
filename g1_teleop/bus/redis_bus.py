"""Redis adapter of the latest-state reference bus (重构方案 §5.2 names Redis; the default transport is the
shared-memory seqlock in g1_teleop/bus/shm_seqlock.py). New code, not ported.

Input  (RedisReferencePublisher.publish): a RobotReference; validated, stamped with t_host_publish_s = host_now_s()
       (or the explicit t_host_s) and written with one atomic SET; returns the stamped copy as subscribers decode it.
Output (RedisReferenceSubscriber.latest): RobotReference | None with the semantics of ShmReferenceSubscriber: the
       newest complete sample received (fresh arrays), the cached one while the key is missing, None before the first.
Units / frame: unchanged RobotReference contract (m, rad, s; world W; SDK joint order; quaternions [w, x, y, z]).
Time base: t_host_publish_s is the PUBLISHER host's CLOCK_MONOTONIC (s). It is only comparable with the
       subscriber's host_now_s() on the same boot of the same host, so every frame carries the publisher's boot id
       (/proc/sys/kernel/random/boot_id) and the subscriber raises BusError for a frame from another boot, unless
       allow_cross_host=True, in which case t_host_publish_s is returned as NaN (unknown in this clock: never fresh).
       TWIST's upstream Redis payload (YanjieZe/TWIST, checked 2026-11-11, see g1_teleop/README.md) carries no
       timestamp at all, so its consumer cannot see a stalled producer; this adapter is therefore not wire-compatible
       with TWIST (wbc_deploy builds TWIST's observation from a RobotReference instead).

Wire format: key "<key_prefix>:<name>:ref" (configs/bus.json redis.key_prefix), value = FRAME_HEADER (48 bytes) +
payload (pack_reference, 77 float64 little-endian, 616 bytes):
   0  8s   magic b"G1TREFRD"
   8  u32  bus layout version (REDIS_LAYOUT_VERSION = 1)
  12  u32  payload layout version (contracts.messages.REFERENCE_LAYOUT_VERSION)
  16  u32  payload count (77)
  20  u32  CRC-32 of the payload bytes (Redis SET is atomic, so this only catches foreign writers / corruption)
  24  i64  publisher pid
  32  16s  publisher boot id (raw UUID bytes; all zero if unknown)
Single publisher: owner key "<key_prefix>:<name>:owner" = "<host>:<pid>:<random>", taken with SET NX PX owner_lease_s
and re-checked + refreshed atomically (Lua) by every publish. A second publisher raises PublisherExistsError naming
the holder. A publisher silent for longer than the lease (waiting for PTP, loading models, tracking lost) keeps the
bus if nobody took the key meanwhile: its next publish re-acquires the lease atomically and writes (counted in
info()["n_lease_reacquired"], logged as a warning because a second publisher could have started during the gap).
If another publisher holds the key at that moment, the old one raises BusError and keeps raising (`lost`) instead of
overwriting, and never takes the bus back later (no ownership flip-flop). If another publisher took the bus during
the gap and has already released it again, the silent one re-acquires it: still one writer at any instant, but
subscribers see a change of publisher (RedisReferenceSubscriber.last_publisher_pid). close() deletes the frame and
the owner key only if it still owns them. (Review fix 2026-11-12: before, a lease that expired without any
competitor made every later publish fail for good.)

Failure behaviour: redis-py missing -> ImportError with an explicit message when a publisher / subscriber is built
without an injected client (never at import of this module); connection errors and timeouts (socket_timeout_s
bounds every call, so latest() never blocks indefinitely) -> BusError; foreign / incompatible frame ->
BusLayoutError; CRC mismatch, invalid sample, frame from another boot -> BusError.
Verification: g1_teleop/tests/test_bus_redis.py with an in-memory fake client whose Lua scripts are emulated in
Python (including the re-acquire branch of LUA_PUBLISH), i.e. the Lua itself is NOT verified (no Lua interpreter and
no Redis server on this workstation); a real-server round trip runs only where redis-py and a server exist. Neither
runtime has redis-py (rechecked 2026-11-12), so that test is skipped: this adapter is untested against Redis.
"""
from __future__ import annotations

import functools
import logging
import math
import os
import socket
import struct
import sys
import uuid
import zlib
from pathlib import Path

import numpy as np

from ..contracts.conventions import host_now_s
from ..contracts.messages import (
    REFERENCE_LAYOUT_VERSION, REFERENCE_PACKED_SIZE, REFERENCE_PACKED_SLICES, RobotReference, pack_reference,
    unpack_reference,
)
from .shm_seqlock import BusError, BusLayoutError, PublisherExistsError, _bus_config, validate_bus_name

__all__ = ["FRAME_HEADER", "REDIS_FRAME_MAGIC", "REDIS_LAYOUT_VERSION", "RedisReferencePublisher",
           "RedisReferenceSubscriber", "decode_frame", "encode_frame", "host_boot_id"]

_log = logging.getLogger("g1_teleop.bus")

REDIS_FRAME_MAGIC = b"G1TREFRD"
REDIS_LAYOUT_VERSION = 1
FRAME_HEADER = struct.Struct("<8sIIIIq16s")
FRAME_SIZE = FRAME_HEADER.size + 8 * REFERENCE_PACKED_SIZE
_T_HOST_SLICE = REFERENCE_PACKED_SLICES["t_host_publish_s"]
_UNKNOWN_BOOT = bytes(16)

# KEYS[1] owner key, KEYS[2] frame key; ARGV[1] token, ARGV[2] lease ms, ARGV[3] frame.
# Returns 1: still the owner, lease refreshed, frame written. 2: the lease had expired and nobody had taken the key:
# re-acquired, frame written. 0: another publisher holds the key: nothing written. (GET of a missing key is false in
# Redis Lua.)
LUA_PUBLISH = """
local cur = redis.call('GET', KEYS[1])
if cur == ARGV[1] then
  redis.call('PEXPIRE', KEYS[1], ARGV[2])
  redis.call('SET', KEYS[2], ARGV[3])
  return 1
end
if not cur then
  redis.call('SET', KEYS[1], ARGV[1], 'PX', ARGV[2])
  redis.call('SET', KEYS[2], ARGV[3])
  return 2
end
return 0
"""
PUBLISH_OWNER, PUBLISH_REACQUIRED, PUBLISH_NOT_OWNER = 1, 2, 0
# KEYS[1] owner key, KEYS[2] frame key; ARGV[1] token
LUA_RELEASE = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  redis.call('DEL', KEYS[2])
  redis.call('DEL', KEYS[1])
  return 1
end
return 0
"""


def _import_redis():
    try:
        import redis  # noqa: PLC0415  (optional dependency, imported only when a real client is needed)
    except ImportError as e:
        raise ImportError(
            "g1_teleop.bus.redis_bus needs the 'redis' package (redis-py) to build a client, and it is not installed "
            "in this runtime (neither the vision nor the robot runtime has it, 2026-11-11). Use the shared-memory bus "
            "(g1_teleop.bus.shm_seqlock), pass an existing client=..., or provide redis-py in a separate "
            "environment; g1_teleop never installs packages into the runtimes.") from e
    return redis


def _client_error_types() -> tuple[type[BaseException], ...]:
    types: list[type[BaseException]] = [OSError]
    mod = sys.modules.get("redis")          # only if redis-py is already imported; never imported here
    err = getattr(getattr(mod, "exceptions", None), "RedisError", None)
    if isinstance(err, type) and issubclass(err, BaseException):
        types.append(err)
    return tuple(types)


@functools.lru_cache(maxsize=1)
def host_boot_id() -> bytes:
    """16 raw bytes of /proc/sys/kernel/random/boot_id (CLOCK_MONOTONIC is only comparable within one boot)."""
    try:
        return uuid.UUID(Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()).bytes
    except (OSError, ValueError):
        return _UNKNOWN_BOOT


def encode_frame(packed: np.ndarray, *, pid: int | None = None, boot_id: bytes | None = None) -> bytes:
    p = np.ascontiguousarray(packed, dtype="<f8")
    if p.shape != (REFERENCE_PACKED_SIZE,):
        raise ValueError(f"packed reference must have {REFERENCE_PACKED_SIZE} values, got {p.shape}")
    payload = p.tobytes()
    boot = host_boot_id() if boot_id is None else bytes(boot_id)
    if len(boot) != 16:
        raise ValueError("boot_id must be 16 bytes")
    head = FRAME_HEADER.pack(REDIS_FRAME_MAGIC, REDIS_LAYOUT_VERSION, REFERENCE_LAYOUT_VERSION, REFERENCE_PACKED_SIZE,
                             zlib.crc32(payload), os.getpid() if pid is None else int(pid), boot)
    return head + payload


def decode_frame(frame: bytes) -> tuple[np.ndarray, int, bytes]:
    """(packed (77,) float64, publisher pid, boot id). BusLayoutError on a foreign / incompatible frame, BusError on
    a CRC mismatch."""
    if not isinstance(frame, (bytes, bytearray, memoryview)):
        raise BusLayoutError(f"frame must be bytes, got {type(frame).__name__} (client with decode_responses=True?)")
    b = bytes(frame)
    if len(b) < FRAME_HEADER.size:
        raise BusLayoutError(f"frame of {len(b)} bytes is shorter than the {FRAME_HEADER.size}-byte header")
    magic, layout, pl, pc, crc, pid, boot = FRAME_HEADER.unpack_from(b, 0)
    if magic != REDIS_FRAME_MAGIC:
        raise BusLayoutError(f"frame magic {magic!r} != {REDIS_FRAME_MAGIC!r}: not a g1_teleop reference frame")
    if layout != REDIS_LAYOUT_VERSION:
        raise BusLayoutError(f"frame layout version {layout}, this subscriber reads {REDIS_LAYOUT_VERSION}")
    if pl != REFERENCE_LAYOUT_VERSION or pc != REFERENCE_PACKED_SIZE or len(b) != FRAME_SIZE:
        raise BusLayoutError(f"payload layout {pl} / {pc} values / {len(b)} bytes, expected "
                             f"{REFERENCE_LAYOUT_VERSION} / {REFERENCE_PACKED_SIZE} / {FRAME_SIZE}")
    payload = b[FRAME_HEADER.size:]
    if zlib.crc32(payload) != crc:
        raise BusError("frame CRC-32 mismatch: corrupted value or a foreign writer")
    return np.frombuffer(payload, dtype="<f8").astype(np.float64), int(pid), bytes(boot)


def _keys(cfg_redis: dict, key_prefix: str | None, name: str) -> tuple[str, str]:
    prefix = str(cfg_redis["key_prefix"] if key_prefix is None else key_prefix)
    return f"{prefix}:{name}:ref", f"{prefix}:{name}:owner"


def _make_client(cfg_redis: dict, host, port, db, socket_timeout_s):
    redis = _import_redis()
    timeout = float(cfg_redis["socket_timeout_s"] if socket_timeout_s is None else socket_timeout_s)
    return redis.Redis(host=str(cfg_redis["host"] if host is None else host),
                       port=int(cfg_redis["port"] if port is None else port),
                       db=int(cfg_redis["db"] if db is None else db),
                       socket_timeout=timeout, socket_connect_timeout=timeout, decode_responses=False)


def _text(v) -> str:
    return v.decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else str(v)


class RedisReferencePublisher:
    """Single writer of bus `name` on a Redis server (see the module docstring). `client` injects any object with
    redis-py's set / get / pttl / eval methods (tests); otherwise a redis.Redis is built from configs/bus.json."""

    def __init__(self, name: str | None = None, *, client=None, host: str | None = None, port: int | None = None,
                 db: int | None = None, key_prefix: str | None = None, owner_lease_s: float | None = None,
                 socket_timeout_s: float | None = None) -> None:
        cfg = _bus_config()
        rc = cfg["redis"]
        self.name = validate_bus_name(cfg["default_bus_name"] if name is None else name)
        self._client = _make_client(rc, host, port, db, socket_timeout_s) if client is None else client
        self._errors = _client_error_types()
        self.key, self.owner_key = _keys(rc, key_prefix, self.name)
        lease_s = float(rc["owner_lease_s"] if owner_lease_s is None else owner_lease_s)
        if not lease_s > 0.0:
            raise ValueError("owner_lease_s must be > 0")
        self._lease_ms = max(1, int(round(1e3 * lease_s)))
        self.token = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:12]}"
        self._pid = os.getpid()
        self._closed = False
        self._pub_count = 0
        self._n_reacquired = 0
        self._lost: str | None = None
        try:
            ok = self._client.set(self.owner_key, self.token, nx=True, px=self._lease_ms)
            holder = None if ok else self._client.get(self.owner_key)
            ttl_ms = None if ok else self._client.pttl(self.owner_key)
        except self._errors as e:
            raise BusError(f"redis bus {self.name!r}: cannot take ownership: {e}") from e
        if not ok:
            holder_s = _text(holder) if holder is not None else "unknown"
            parts = holder_s.split(":")
            holder_pid = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else None
            raise PublisherExistsError(
                f"redis bus {self.name!r} already has a publisher ({holder_s}, owner key {self.owner_key!r}, lease "
                f"expires in {ttl_ms} ms if that publisher is gone); exactly one publisher per bus name",
                holder_pid=holder_pid)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def lost(self) -> str | None:
        """Why this publisher no longer owns the bus (publish() raises for good), or None."""
        return self._lost

    def publish(self, ref: RobotReference, *, t_host_s: float | None = None) -> RobotReference:
        """Validate, stamp, write atomically; return the stamped copy. ValueError (nothing written) on an invalid
        reference or a non-finite t_host_s; BusError when closed, in a forked child, on a client error, or once
        another publisher took the bus (`lost`, permanent). An expired lease nobody took is re-acquired."""
        ref.validate()
        if self._closed:
            raise BusError(f"redis bus {self.name!r}: publisher is closed")
        if os.getpid() != self._pid:
            raise BusError(f"redis bus {self.name!r}: publisher used in a forked child; create it after forking")
        if self._lost is not None:
            raise BusError(self._lost + " (nothing written)")
        packed = pack_reference(ref)
        t = host_now_s() if t_host_s is None else float(t_host_s)
        if not math.isfinite(t):
            raise ValueError(f"t_host_s must be finite, got {t_host_s!r}")
        packed[_T_HOST_SLICE] = t
        frame = encode_frame(packed)
        try:
            reply = self._client.eval(LUA_PUBLISH, 2, self.owner_key, self.key, self.token, self._lease_ms, frame)
        except self._errors as e:
            raise BusError(f"redis bus {self.name!r}: publish failed: {e}") from e
        try:
            code = int(reply)
        except (TypeError, ValueError):
            code = -1
        if code == PUBLISH_NOT_OWNER:
            self._lost = (f"redis bus {self.name!r}: this publisher ({self.token}) no longer owns {self.owner_key!r}: "
                          "its lease expired while it was silent and another publisher took the bus. It refuses to "
                          "write from now on (no ownership flip-flop); close() it")
            _log.error("%s", self._lost)
            raise BusError(self._lost + " (nothing written)")
        if code == PUBLISH_REACQUIRED:
            self._n_reacquired += 1
            _log.warning("redis bus %r: publisher %s was silent for longer than its %d ms lease; nobody had taken the "
                         "bus, so the lease was re-acquired and the frame written (a second publisher could have "
                         "started during the gap)", self.name, self.token, self._lease_ms)
        elif code != PUBLISH_OWNER:
            raise BusError(f"redis bus {self.name!r}: unexpected reply {reply!r} from the publish script")
        self._pub_count += 1
        return unpack_reference(packed)

    def close(self) -> None:
        """Delete the frame and the owner key if this publisher still owns them. Idempotent; errors -> BusError."""
        if self._closed:
            return
        self._closed = True
        if os.getpid() != self._pid:
            return
        try:
            self._client.eval(LUA_RELEASE, 2, self.owner_key, self.key, self.token)
        except self._errors as e:
            raise BusError(f"redis bus {self.name!r}: release failed (the lease expires by itself): {e}") from e

    def info(self) -> dict:
        return {"name": self.name, "key": self.key, "owner_key": self.owner_key, "token": self.token,
                "pub_count": self._pub_count, "closed": self._closed, "lost": self._lost,
                "n_lease_reacquired": self._n_reacquired}

    def __enter__(self) -> "RedisReferencePublisher":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class RedisReferenceSubscriber:
    """Reader of bus `name` on a Redis server (see the module docstring)."""

    def __init__(self, name: str | None = None, *, client=None, host: str | None = None, port: int | None = None,
                 db: int | None = None, key_prefix: str | None = None, socket_timeout_s: float | None = None,
                 validate: bool = True, allow_cross_host: bool = False) -> None:
        cfg = _bus_config()
        rc = cfg["redis"]
        self.name = validate_bus_name(cfg["default_bus_name"] if name is None else name)
        self._client = _make_client(rc, host, port, db, socket_timeout_s) if client is None else client
        self._errors = _client_error_types()
        self.key, self.owner_key = _keys(rc, key_prefix, self.name)
        self._validate = bool(validate)
        self._allow_cross_host = bool(allow_cross_host)
        self._closed = False
        self._cache_frame: bytes | None = None
        self._cache_payload: np.ndarray | None = None
        self._cache_cross_host = False
        self.last_publisher_pid: int | None = None

    @property
    def closed(self) -> bool:
        return self._closed

    def latest(self) -> RobotReference | None:
        if self._closed:
            raise BusError(f"redis bus {self.name!r}: subscriber is closed")
        try:
            frame = self._client.get(self.key)
        except self._errors as e:
            raise BusError(f"redis bus {self.name!r}: read failed: {e}") from e
        if frame is None:
            return self._cached_copy()
        if isinstance(frame, (bytes, bytearray, memoryview)):
            frame = bytes(frame)
            if frame == self._cache_frame:
                return self._cached_copy()
        packed, pid, boot = decode_frame(frame)      # BusLayoutError for str (decode_responses=True) or foreign data
        own = host_boot_id()
        cross = boot == _UNKNOWN_BOOT or own == _UNKNOWN_BOOT or boot != own
        if cross and not self._allow_cross_host:
            raise BusError(f"redis bus {self.name!r}: frame from another boot / host (boot id {boot.hex()} vs "
                           f"{own.hex()}): its t_host_publish_s is not comparable with this host's clock; pass "
                           "allow_cross_host=True to read it with t_host_publish_s = NaN")
        try:
            ref = unpack_reference(packed)
        except ValueError as e:
            raise BusLayoutError(f"redis bus {self.name!r}: undecodable sample ({e})") from e
        if not math.isfinite(ref.t_host_publish_s):
            raise BusError(f"redis bus {self.name!r}: sample without a finite t_host_publish_s")
        if self._validate:
            try:
                ref.validate()
            except ValueError as e:
                raise BusError(f"redis bus {self.name!r}: published sample fails RobotReference.validate(): {e}") \
                    from e
        self._cache_frame = frame
        self._cache_payload = packed
        self._cache_cross_host = cross
        self.last_publisher_pid = pid
        return self._cached_copy()

    def _cached_copy(self) -> RobotReference | None:
        if self._cache_payload is None:
            return None
        ref = unpack_reference(self._cache_payload)
        if self._cache_cross_host:
            ref.t_host_publish_s = math.nan     # unknown in this host's clock: never fresh
        return ref

    def close(self) -> None:
        """Forget the client reference (an injected client is not closed). Idempotent; never deletes keys."""
        self._closed = True

    def __enter__(self) -> "RedisReferenceSubscriber":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
