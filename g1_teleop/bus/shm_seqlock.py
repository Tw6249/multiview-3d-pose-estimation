"""Ported from g1_imitation/core/r3_shared_memory_dds.py (git 97c45ce + working tree 2026-11-11), class
SeqlockReferenceBuffer, plus the single-writer fcntl lock of scripts/hik_realtime_stream.py (same revision).
Changes: the payload is the 77-float64
contracts.messages.pack_reference layout instead of q36 / dq35 / state code; two seqlock slots used as a latch instead
of one, so a writer stalled mid-write (GIL switch, preemption, crash) never makes readers wait; a CRC-32 per slot; a
header with magic number, bus / payload layout versions and a lifecycle state; segments are opened with os.open +
mmap on /dev/shm instead of multiprocessing.shared_memory, so no resource tracker owns them on either side (this
replaces the old reader-side resource_tracker.unregister, and avoids CPython 3.10 / 3.11 SharedMemory unlinking the
segment when an attach fails with OSError); the single-writer lock moved from the streaming script into the
publisher, and a stale segment of a crashed publisher is retired explicitly instead of being reused when its sequence
looked frozen for 0.3 s; the old reader watchdog (age > 35 ms) became the consumer-side helper reference_is_fresh.
The DDS / LowCmd / zlib-CRC parts of r3 are not ported (the wire CRC belongs to wbc_deploy).
Review fixes 2026-11-12: the reader accepts only the sample pub_count announces (head == 2 * pub_count), so latest()
never goes backwards; the header records the inode of the publisher's lock file, and a segment whose publisher may
still be alive is never retired (the lock file may have been removed and re-created); a publisher whose segment was
retired by another process, or is no longer at the name, raises at its next publish and marks an orphaned segment
closed; CPUs other than x86-64 are refused unless configs/bus.json accepts the CRC-only guarantee.

Payloads (NEW 2026-11-20): payload="robot" (default, everything below) carries contracts.messages.RobotReference;
payload="smpl" carries contracts.smpl.SmplReference (pack_smpl_reference, 91 float64, layout version 1001) for the
SONIC 'smpl' encoder mode, in a segment of the same header and seqlock protocol, sized for its payload. A subscriber
of one payload attached to a segment of the other raises BusLayoutError naming both; a publisher refuses other
message types (TypeError). The stale-segment rule reads the header of any payload type (pid / lock-inode checks).

Shared-memory latest-state reference bus (重构方案 §1.1, §5.2), the default bus transport. One publisher process
(retargeting, 60 Hz) overwrites one logical slot; any number of subscriber processes (wbc_deploy 50 Hz policy tick,
monitors) read the newest complete sample. Nothing is queued.

Input  (ShmReferencePublisher.publish): a RobotReference (contracts.messages). It is validated, stamped with
       t_host_publish_s = host_now_s() (or the explicit t_host_s, deterministic tests only) and written; publish
       returns the stamped copy exactly as subscribers will decode it. The input object is not modified.
Output (ShmReferenceSubscriber.latest): RobotReference | None: the newest complete sample this subscriber has
       received (fresh arrays on every call; the sample of a previous, now gone publisher is kept, with its old
       stamp, until the next publisher's first sample), None until a first sample was received. Never torn, and
       within one publisher's segment never older than a sample it already returned.
Units / frame: unchanged RobotReference contract (metres, radians, seconds; world W +X fwd / +Y left / +Z up; root
       angular velocity in the pelvis frame; joints in SDK order; quaternions [w, x, y, z]).
Time base: t_capture_s (camera PTP s) passes through untouched. t_host_publish_s is host CLOCK_MONOTONIC seconds
       (time.perf_counter on Linux), comparable between all processes of one host. The bus never decides
       staleness: the consumer computes age = host_now_s() - t_host_publish_s (reference_is_fresh; configs/bus.json
       "consumer" section). Use t_host_publish_s, not seq, to detect a new sample (seq restarts with a publisher).

Segment /dev/shm/<name>, SEGMENT_SIZE = 1360 bytes, mode 0600; lock file /dev/shm/<name>.lock (never unlinked).
Layout, native little-endian 8-byte words (word w at byte 8 w):
  w0  magic            BUS_MAGIC = b"G1TREFSL"         } frozen for every bus layout version, so any subscriber
  w1  bus layout       BUS_LAYOUT_VERSION (1)          } can say what it found and any publisher can retire any
  w2  state            1 active, 2 closed, 3 superseded} older segment
  w3  payload layout   contracts.messages.REFERENCE_LAYOUT_VERSION
  w4  payload count    REFERENCE_PACKED_SIZE (77)
  w5  segment size     1360
  w6  publisher pid
  w7  t_host_create_s  float64, host CLOCK_MONOTONIC s
  w8  pub_count        completed publishes; the newest sample is in slot (pub_count - 1) % 2
  w9  lock inode       st_ino of the lock file the publisher holds (0 = unknown; the reserved word of the first
                       version, so no layout bump: readers ignore it)
  slot i = 0, 1 at word 10 + 80 i:  +0 head seq, +1 CRC-32 of the payload bytes, +2..+78 payload (77 float64),
                                    +79 tail seq (copy of head)
Writer, sample k = pub_count + 1 into slot (k - 1) % 2, never the slot pub_count points to:
  head = tail = 2k - 1 (odd: writing); payload; crc; tail = 2k; head = 2k (even: complete); pub_count = k.
Reader: n = pub_count (0: nothing published); slot (n - 1) % 2; s1 = head; continue only if s1 == 2n (odd: being
  written; > 2n: the writer lapped this reader and reuses the slot for sample n + 2; < 2n: impossible for the single
  writer, counted as a seq anomaly); crc and payload copy; s2 = tail; accept iff s2 == s1 and crc32(copy) == crc,
  else reload pub_count and retry. A reader therefore only retries when the writer completes two publishes during
  one read (lapping); a stalled or killed writer leaves the other slot intact. The returned sample is always the one
  pub_count announced; since one thread's loads of pub_count never see it decrease, successive reads of one segment
  never go backwards, and a smaller sample number from the same segment (possible only with a second writer) is
  never delivered (counted as n_backwards).
Memory ordering: correct on x86-64 (TSO: stores become visible in program order, loads are not reordered with older
  loads, fast-string copies are ordered with respect to the surrounding accesses), with every seq word accessed as an
  aligned 8-byte numpy scalar (one mov) and each step a separate C call executed in program order by CPython. On a
  weakly ordered CPU (aarch64) the seq checks alone are not sufficient because CPython offers no fences; the CRC then
  still rejects a torn copy with probability 1 - 2^-32. Publisher and subscriber therefore refuse to start on any
  other CPU unless configs/bus.json shm.allow_weakly_ordered_cpu is true.

Failure behaviour:
  - second publisher for a name: PublisherExistsError (a RuntimeError) naming the holder pid; nothing is touched.
  - stale segment of a dead g1_teleop publisher (lock free, magic ours): marked superseded so attached subscribers
    re-attach, unlinked and replaced; ShmReferencePublisher.replaced_stale_segment describes it; a warning is logged.
    It is retired without a pid check only if it records the lock-file inode the new publisher now holds (that
    publisher released this very lock, so it is gone even if its pid was reused); otherwise only if its pid is
    provably dead.
  - lock file removed and re-created while its publisher still runs (rm /dev/shm/<name>*, systemd-logind RemoveIPC
    for processes outside a login session): holding the new lock proves nothing, so a segment whose recorded lock
    inode differs from the one now held and whose pid is alive (or of unknown liveness) is never retired:
    PublisherExistsError naming that pid, nothing touched. A false refusal is possible when a crashed publisher's
    pid was reused AND its lock file was replaced; then remove the segment by hand after checking inspect_segment.
  - a publisher whose segment was marked superseded / closed by another process, or whose segment is no longer at
    the name (removed or replaced by another process): publish() raises BusError and keeps raising (`lost`); nothing
    is written. An orphaned segment is marked closed, so its attached subscribers detach (keeping the last sample,
    stale by age) and follow whatever publisher appears at the name. A lock file removed or replaced under a live
    publisher is only a warning (logged once, info()["ownership_warning"]): the publisher still owns the bus
    because new publishers are refused by the rule above. The checks cost one 8-byte load and two os.lstat calls per
    publish (an os.stat of a /dev/shm file measured 0.55 us p50 in the robot runtime, 2026-11-12). pids are compared
    within this pid namespace only: a publisher in another pid namespace (container) is invisible to the liveness
    check, so share /dev/shm across namespaces only together with the intact lock file (the flock itself works across
    namespaces); should a live publisher's segment be retired anyway, that publisher fails loudly at its next
    publish. The same loud failure is the fallback if a removed lock file's inode number were ever reused.
  - a file at the name that is not provably a g1_teleop segment (other magic, all-zero, too small, not a regular
    file, symlink): BusError for a publisher, BusLayoutError for a subscriber; the file is never removed.
  - incompatible segment (magic, bus / payload layout version, size): BusLayoutError at subscriber construction or
    at the attach inside latest() (fails loudly instead of decoding garbage).
  - no publisher yet / publisher gone: latest() returns the cached sample or None and re-attaches by itself when a
    publisher (re)appears (closed / superseded state, or the path pointing to another inode after
    reattach_check_period_s without new samples).
  - no consistent sample within read_max_attempts (corrupted segment, pathological lapping, a second writer):
    BusError (a RuntimeError) after a few milliseconds with the default config (see configs/bus.json shm.notes for
    the measured time); never a torn sample, never an unbounded wait.
  - invalid reference (RobotReference.validate fails) or non-finite t_host_s at publish: ValueError, nothing written.
  - a publisher object used in a forked child: BusError; the child never writes, closes or unlinks the parent's bus.
  - CPU other than x86-64: BusError at construction unless shm.allow_weakly_ordered_cpu (then a warning).
  Linux only (/dev/shm, fcntl.flock). Publisher and subscriber objects are thread-safe (one internal mutex each).

Verification: g1_teleop/tests/test_bus_shm.py (round trip of every field, overwrite, None before the first publish,
single publisher incl. a removed lock file, pid reuse and retired / removed segments, stale / foreign segments, layout
mismatch, bounded retries, lapped-slot and backwards guards incl. a replay of the interleaving found in review,
re-attach, fork safety, CPU guard) and test_bus_shm_concurrency.py, run in the vision (Py3.11) and robot (Py3.10)
runtimes. Tear detection rests on lapping writers (a thread, and a separate process) that keep rewriting the very
slot readers are directed to; a mutation self-check runs the same harness with a reader stripped of the seq and CRC
checks and requires torn samples to show up, so the harness demonstrably sees tearing. The honest-publisher thread
and process stress tests exercise the latch, throughput and monotonicity: with two latch slots an honest writer
almost never touches the slot being read, and a naive reader passes them too (checked 2026-11-12), so they are not
evidence of tear detection. Nothing here has run against the robot.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import errno
import fcntl
import functools
import logging
import math
import mmap
import os
import platform
import re
import stat
import threading
import time
import uuid
import weakref
import zlib
from pathlib import Path

import numpy as np

from ..config import load_config
from ..contracts.conventions import host_now_s
from ..contracts.messages import (
    REFERENCE_LAYOUT_VERSION, REFERENCE_PACKED_SIZE, REFERENCE_PACKED_SLICES, RobotReference, pack_reference,
    unpack_reference,
)
from ..contracts.roban import (
    ROBAN_REFERENCE_LAYOUT_VERSION, ROBAN_REFERENCE_PACKED_SIZE, ROBAN_REFERENCE_PACKED_SLICES,
    pack_roban_reference, unpack_roban_reference,
)
from ..contracts.smpl import (
    SMPL_PACKED_SIZE, SMPL_PACKED_SLICES, SMPL_REFERENCE_LAYOUT_VERSION, SmplReference, pack_smpl_reference,
    unpack_smpl_reference,
)

__all__ = [
    "BUS_LAYOUT_VERSION", "BUS_MAGIC", "PAYLOADS", "SEGMENT_SIZE", "SHM_DIR", "STATE_ACTIVE", "STATE_CLOSED",
    "STATE_NAMES", "STATE_SUPERSEDED", "BusError", "BusLayoutError", "PublisherExistsError", "ShmReferencePublisher",
    "ShmReferenceSubscriber", "inspect_segment", "load_bus_config", "lock_path", "reference_age_s",
    "reference_is_fresh", "segment_path", "suggested_stale_threshold_s", "validate_bus_name",
]

_log = logging.getLogger("g1_teleop.bus")

SHM_DIR = Path("/dev/shm")   # where glibc's shm_open keeps POSIX shared memory on Linux (same names as SharedMemory)
BUS_MAGIC = int.from_bytes(b"G1TREFSL", "little")
BUS_LAYOUT_VERSION = 1

STATE_ACTIVE, STATE_CLOSED, STATE_SUPERSEDED = 1, 2, 3
STATE_NAMES = {STATE_ACTIVE: "active", STATE_CLOSED: "closed", STATE_SUPERSEDED: "superseded"}

# Word indices (8-byte words). W_MAGIC, W_BUS_LAYOUT and W_STATE never move between bus layout versions.
W_MAGIC, W_BUS_LAYOUT, W_STATE = 0, 1, 2
W_PAYLOAD_LAYOUT, W_PAYLOAD_COUNT, W_SEGMENT_SIZE, W_PID, W_T_CREATE, W_PUB_COUNT = 3, 4, 5, 6, 7, 8
W_LOCK_INO = 9
HEADER_WORDS = 10
HEADER_BYTES = 8 * HEADER_WORDS
FROZEN_PREFIX_BYTES = 8 * (W_STATE + 1)
SLOT_HEAD, SLOT_CRC, SLOT_PAYLOAD = 0, 1, 2
N_SLOTS = 2


@dataclass(frozen=True)
class _Payload:
    """One message type the bus can carry (NEW 2026-11-20: 'smpl' next to the original 'robot'). The segment geometry
    follows from packed_size; the header words W_PAYLOAD_LAYOUT / W_PAYLOAD_COUNT name the type, so a subscriber of one
    type attached to a segment of another fails with BusLayoutError."""
    kind: str
    message_type: type
    layout_version: int
    packed_size: int
    t_host_slice: slice
    pack: object
    unpack: object

    @property
    def slot_tail(self) -> int:
        return SLOT_PAYLOAD + self.packed_size

    @property
    def slot_words(self) -> int:
        return self.slot_tail + 1

    @property
    def slot_base(self) -> tuple[int, ...]:
        return tuple(HEADER_WORDS + i * self.slot_words for i in range(N_SLOTS))

    @property
    def segment_words(self) -> int:
        return HEADER_WORDS + N_SLOTS * self.slot_words

    @property
    def segment_size(self) -> int:
        return 8 * self.segment_words


PAYLOADS: dict[str, _Payload] = {
    "robot": _Payload("robot", RobotReference, REFERENCE_LAYOUT_VERSION, REFERENCE_PACKED_SIZE,
                      REFERENCE_PACKED_SLICES["t_host_publish_s"], pack_reference, unpack_reference),
    "smpl": _Payload("smpl", SmplReference, SMPL_REFERENCE_LAYOUT_VERSION, SMPL_PACKED_SIZE,
                     SMPL_PACKED_SLICES["t_host_publish_s"], pack_smpl_reference, unpack_smpl_reference),
    "roban_s17": _Payload("roban_s17", RobotReference, ROBAN_REFERENCE_LAYOUT_VERSION, ROBAN_REFERENCE_PACKED_SIZE,
                          ROBAN_REFERENCE_PACKED_SLICES["t_host_publish_s"], pack_roban_reference,
                          unpack_roban_reference),
}
_ROBOT = PAYLOADS["robot"]

# Geometry of the original RobotReference segment (kept as module constants: tests and tools use them).
SLOT_TAIL = _ROBOT.slot_tail
SLOT_WORDS = _ROBOT.slot_words
SLOT_BASE = _ROBOT.slot_base
SEGMENT_WORDS = _ROBOT.segment_words
SEGMENT_SIZE = _ROBOT.segment_size

_T_HOST_SLICE = REFERENCE_PACKED_SLICES["t_host_publish_s"]
_BUS_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_TSO_MACHINES = ("x86_64", "amd64")


def _payload(kind: str) -> _Payload:
    if kind not in PAYLOADS:
        raise ValueError(f"bus payload must be one of {tuple(PAYLOADS)}, got {kind!r}")
    return PAYLOADS[kind]


def _payload_of_layout(layout_version: int, count: int) -> _Payload | None:
    for p in PAYLOADS.values():
        if p.layout_version == layout_version and p.packed_size == count:
            return p
    return None


# ---- errors ---------------------------------------------------------------------------------------------------------
class BusError(RuntimeError):
    """Any reference-bus failure. All are RuntimeError, so a consumer may treat them as 'no usable reference'."""


class BusLayoutError(BusError):
    """The segment (or Redis frame) at this bus name is not a compatible g1_teleop reference bus: other magic,
    bus / payload layout version or size. Raised instead of decoding foreign bytes."""


class PublisherExistsError(BusError):
    """A second publisher for one bus name. holder_pid: pid recorded by the holder (None if unknown)."""

    def __init__(self, message: str, holder_pid: int | None = None) -> None:
        super().__init__(message)
        self.holder_pid = holder_pid


# ---- configuration and consumer-side helpers -------------------------------------------------------------------------
_REQUIRED_SHM_KEYS = ("segment_mode_octal", "read_max_attempts", "read_spin_attempts", "read_retry_sleep_s",
                      "reattach_check_period_s", "allow_weakly_ordered_cpu")


@functools.lru_cache(maxsize=1)
def _bus_config() -> dict:
    cfg = load_config("bus")
    shm = cfg.get("shm", {})
    missing = [k for k in _REQUIRED_SHM_KEYS if k not in shm]
    if missing:
        raise ValueError(f"configs/bus.json: shm is missing {missing}")
    if "default_bus_name" not in cfg or "suggested_stale_threshold_s" not in cfg.get("consumer", {}):
        raise ValueError("configs/bus.json needs default_bus_name and consumer.suggested_stale_threshold_s")
    validate_bus_name(cfg["default_bus_name"])
    int(str(shm["segment_mode_octal"]), 8)
    if int(shm["read_max_attempts"]) < 1 or int(shm["read_spin_attempts"]) < 0:
        raise ValueError("configs/bus.json: read_max_attempts must be >= 1 and read_spin_attempts >= 0")
    if not float(shm["read_retry_sleep_s"]) >= 0.0 or not float(shm["reattach_check_period_s"]) > 0.0:
        raise ValueError("configs/bus.json: read_retry_sleep_s must be >= 0 and reattach_check_period_s > 0")
    if not isinstance(shm["allow_weakly_ordered_cpu"], bool):
        raise ValueError("configs/bus.json: shm.allow_weakly_ordered_cpu must be true or false")
    return cfg


def load_bus_config() -> dict:
    """configs/bus.json (validated); a copy the caller may modify."""
    return copy.deepcopy(_bus_config())


def suggested_stale_threshold_s() -> float:
    """Consumer-side staleness threshold suggested in configs/bus.json (s). The bus itself never enforces it."""
    return float(_bus_config()["consumer"]["suggested_stale_threshold_s"])


def reference_age_s(ref: RobotReference, now_s: float | None = None) -> float:
    """host_now_s() (or now_s) - ref.t_host_publish_s, seconds; NaN for an unstamped reference."""
    now = host_now_s() if now_s is None else float(now_s)
    return now - float(ref.t_host_publish_s)


def reference_is_fresh(ref: RobotReference | None, max_age_s: float | None = None, *, now_s: float | None = None,
                       future_tolerance_s: float | None = None) -> bool:
    """True only for a stamped reference with -future_tolerance_s <= age <= max_age_s (defaults: configs/bus.json
    consumer section). None, NaN ages and future stamps (another clock) are never fresh, so a comparison with NaN can
    not fail open."""
    if ref is None:
        return False
    consumer = _bus_config()["consumer"]
    max_age = float(consumer["suggested_stale_threshold_s"] if max_age_s is None else max_age_s)
    tol = float(consumer.get("future_tolerance_s", 0.0) if future_tolerance_s is None else future_tolerance_s)
    age = reference_age_s(ref, now_s)
    return bool(math.isfinite(age) and -tol <= age <= max_age)


def _require_tso_cpu(cfg: dict, bus_name: str) -> None:
    """The seqlock's ordering argument holds on x86-64 (total store order) only. On any other CPU refuse (BusError)
    unless configs/bus.json shm.allow_weakly_ordered_cpu accepts the CRC-only guarantee, then warn."""
    machine = platform.machine()
    if machine.lower() in _TSO_MACHINES:
        return
    if cfg["shm"]["allow_weakly_ordered_cpu"] is True:
        _log.warning("bus %r: CPU %r is not x86-64: torn copies are caught only by the per-slot CRC-32 "
                     "(configs/bus.json shm.allow_weakly_ordered_cpu = true)", bus_name, machine)
        return
    raise BusError(f"bus {bus_name!r}: the shared-memory seqlock is only proven on x86-64 (total store order); this "
                   f"CPU is {machine!r}, where CPython issues no memory fences and only the CRC-32 would catch a torn "
                   "copy. Run publisher and subscribers on an x86-64 host, or set configs/bus.json "
                   "shm.allow_weakly_ordered_cpu = true to accept the CRC-only guarantee knowingly")


# ---- names and paths -------------------------------------------------------------------------------------------------
def validate_bus_name(name: str) -> str:
    """Bus names are [A-Za-z0-9][A-Za-z0-9_-]{0,127}: a valid POSIX shm name without dots ('<name>.lock' and
    '.<name>.*.init' are reserved for the lock and for temporary files)."""
    if not isinstance(name, str) or _BUS_NAME_RE.fullmatch(name) is None:
        raise ValueError(f"bus name must match [A-Za-z0-9][A-Za-z0-9_-]{{0,127}}, got {name!r}")
    return name


def _bus_dir(shm_dir) -> Path:
    """Absolute: the publisher re-checks its paths on every publish, so a later chdir must not change them."""
    return SHM_DIR if shm_dir is None else Path(shm_dir).absolute()


def segment_path(name: str, shm_dir: str | os.PathLike | None = None) -> Path:
    return _bus_dir(shm_dir) / validate_bus_name(name)


def lock_path(name: str, shm_dir: str | os.PathLike | None = None) -> Path:
    return _bus_dir(shm_dir) / f"{validate_bus_name(name)}.lock"


def _pid_alive(pid: int | None) -> bool | None:
    """Best-effort liveness of a pid (pids are reused, zombies count as alive, other pid namespaces are invisible)."""
    if not pid or pid <= 0:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    return True


def _read_pid(fd: int) -> int | None:
    try:
        text = os.pread(fd, 32, 0).decode("ascii", "replace").strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


# ---- single-writer lock (ported from scripts/hik_realtime_stream.py) -------------------------------------------------
class _WriterLock:
    """Exclusive non-blocking flock on <dir>/<name>.lock, held for the publisher's whole life.

    flock, not POSIX record locks (fcntl.lockf): an flock belongs to the open file description, so a second open in
    the SAME process is refused as well, and closing some other descriptor of the file does not drop it. The file
    holds the holder's pid for error messages; its inode is recorded in the segment header (W_LOCK_INO). It is never
    unlinked by g1_teleop: unlinking a lock file lets two processes lock two different inodes of the same path. If
    somebody else removes it anyway, the holder notices at its next publish and the next publisher does not trust
    its own (new) lock to retire the holder's segment.
    """

    def __init__(self, path: Path, bus_name: str) -> None:
        self.path = path
        self.pid = os.getpid()
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        except OSError as e:
            raise BusError(f"bus {bus_name!r}: cannot open the lock file {path}: {e}") from e
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = _read_pid(fd)
            os.close(fd)
            alive = _pid_alive(holder)
            state = "" if alive is None else (", alive" if alive else ", not alive: a forked child may hold the lock")
            raise PublisherExistsError(
                f"bus {bus_name!r} already has a publisher (pid {holder if holder else 'unknown'}{state}) holding "
                f"{path}; exactly one publisher per bus name: stop that publisher first", holder_pid=holder) from None
        except BaseException:
            os.close(fd)
            raise
        try:
            os.ftruncate(fd, 0)
            os.pwrite(fd, f"{self.pid}\n".encode("ascii"), 0)
        except OSError:
            pass   # the lock is held; only the pid in error messages of other publishers is missing
        try:
            st = os.fstat(fd)
        except BaseException:
            os.close(fd)
            raise
        self.ino, self.dev = int(st.st_ino), int(st.st_dev)
        self.fd = fd

    def release(self) -> None:
        fd, self.fd = self.fd, -1
        if fd < 0:
            return
        if os.getpid() == self.pid:      # never unlock from a forked child: the lock is shared with the parent
            try:
                os.ftruncate(fd, 0)
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


# ---- mappings --------------------------------------------------------------------------------------------------------
class _Mapping:
    """mmap of (a prefix of) a segment with typed views: u64 words, f64 words, the two payload slots."""

    def __init__(self, fd: int, size: int, *, writable: bool, payload: _Payload = _ROBOT) -> None:
        prot = mmap.PROT_READ | (mmap.PROT_WRITE if writable else 0)
        self.mm = mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=prot)
        words = size // 8
        self.u64 = np.frombuffer(self.mm, dtype=np.uint64, count=words)
        self.f64 = np.frombuffer(self.mm, dtype=np.float64, count=words)
        self.slots = (tuple(self.f64[b + SLOT_PAYLOAD:b + payload.slot_tail] for b in payload.slot_base)
                      if words >= payload.segment_words else ())

    def close(self) -> None:
        self.slots = ()
        self.u64 = None
        self.f64 = None
        mm, self.mm = self.mm, None
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                pass   # a view is still referenced (e.g. by a traceback); unmapped when it is collected


def _foreign(path: Path, what: str) -> str:
    return (f"{path} {what}: it is not provably a g1_teleop reference bus segment, so it is left untouched; check "
            "which program owns it (e.g. the old g1_imitation R3 buffer) and remove it by hand if it is garbage")


def _remove_leftover_init_files(shm_dir: Path, name: str) -> None:
    """Temporary files '.<name>.<pid>.<random>.init' of a publisher of this bus that died while creating its
    segment (lock held by the caller). Only files whose creator pid is provably dead are removed: with a replaced
    lock file another publisher of this name could be creating its segment right now."""
    for p in shm_dir.glob(f".{name}.*.init"):
        parts = p.name[len(name) + 2:].split(".")
        pid = int(parts[0]) if parts and parts[0].isdigit() else None
        if _pid_alive(pid) is not False:
            continue
        try:
            p.unlink()
        except FileNotFoundError:
            pass


def _retire_existing_segment(path: Path, bus_name: str, lock: _WriterLock) -> dict | None:
    """With the writer lock held: may a segment already at `path` be replaced?

    Every g1_teleop publisher holds the lock for its whole life, so normally a segment found here belongs to a
    publisher that is gone. Holding the lock proves that only if the lock file was not removed and re-created while
    that publisher runs, hence:
      - the segment records the lock-file inode of its publisher (W_LOCK_INO). If that is the inode now held, its
        publisher released this very lock: it is gone (its pid may already belong to another process). Retire.
      - otherwise (another or unknown lock inode) retire only if its publisher pid is provably dead; a live pid or
        one of unknown liveness raises PublisherExistsError and nothing is touched.
      - a segment already marked closed / superseded was given up by its publisher (it died between marking and
        unlinking it, or it was itself retired) and is retired whatever its pid.
    A segment with our magic but another bus layout version or size can not be inspected further (only the frozen
    prefix is readable) and is retired, as before. Retiring = mark superseded (attached subscribers re-attach; a live
    g1_teleop publisher raises at its next publish), unlink if the name still points to the inspected file, return a
    description. Anything not provably ours raises BusError, untouched."""
    try:
        fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    except OSError as e:
        raise BusError(f"bus {bus_name!r}: " + _foreign(path, f"exists but cannot be opened ({e})")) from e
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size < FROZEN_PREFIX_BYTES:
            raise BusError(f"bus {bus_name!r}: " + _foreign(path, f"is {st.st_size} bytes / mode {st.st_mode:o}"))
        m = _Mapping(fd, HEADER_BYTES if st.st_size >= HEADER_BYTES else FROZEN_PREFIX_BYTES, writable=True)
        try:
            u = m.u64
            magic, layout, state = int(u[W_MAGIC]), int(u[W_BUS_LAYOUT]), int(u[W_STATE])
            if magic != BUS_MAGIC:
                raise BusError(f"bus {bus_name!r}: " + _foreign(path, f"has magic {magic:#018x}"))
            info = {"path": str(path), "inode": int(st.st_ino), "size": int(st.st_size), "bus_layout_version": layout,
                    "state": STATE_NAMES.get(state, f"unknown({state})"), "publisher_pid": None,
                    "publisher_pid_alive": None, "pub_count": None, "t_host_create_s": None,
                    "publisher_lock_inode": None, "lock_inode_now": lock.ino, "retired_because": None}
            if layout == BUS_LAYOUT_VERSION and st.st_size >= HEADER_BYTES:
                # any payload type (2026-11-20): the header words are the same, so the pid / lock checks apply too
                pid, rec_lock = int(u[W_PID]), int(u[W_LOCK_INO])
                alive = _pid_alive(pid)
                info.update(publisher_pid=pid, publisher_pid_alive=alive, pub_count=int(u[W_PUB_COUNT]),
                            t_host_create_s=float(m.f64[W_T_CREATE]), publisher_lock_inode=rec_lock or None)
                if state in (STATE_CLOSED, STATE_SUPERSEDED):
                    info["retired_because"] = (f"state {STATE_NAMES[state]}: its publisher already gave it up (it "
                                               "died between marking and unlinking it)")
                elif rec_lock != 0 and rec_lock == lock.ino and int(st.st_dev) == lock.dev:
                    info["retired_because"] = "its publisher released this lock file (same inode): it is gone"
                elif alive is False:
                    info["retired_because"] = "its publisher pid is not alive"
                else:
                    raise PublisherExistsError(
                        f"bus {bus_name!r}: {path} belongs to publisher pid {pid} "
                        f"({'alive' if alive else 'liveness unknown'}), which held lock-file inode "
                        f"{rec_lock or 'unknown'}, but the lock file {lock.path} is now inode {lock.ino}: the lock "
                        "file was removed and re-created while that publisher may still run (rm /dev/shm/..., "
                        f"systemd-logind RemoveIPC). Refusing to take the bus over: stop pid {pid} first. If that pid "
                        "is an unrelated process (pid reused after a crash), remove the segment by hand after "
                        "checking g1_teleop.bus.shm_seqlock.inspect_segment", holder_pid=pid)
            else:
                info["retired_because"] = "other bus layout version or size: only the frozen prefix is readable"
            u[W_STATE] = STATE_SUPERSEDED
        finally:
            m.close()
    finally:
        os.close(fd)
    try:
        cur = os.lstat(path)
        if (int(cur.st_dev), int(cur.st_ino)) == (int(st.st_dev), int(st.st_ino)):   # only what was inspected
            os.unlink(path)
        else:
            info["retired_because"] += "; the name already points to another file, which is left untouched"
    except FileNotFoundError:
        pass
    _log.warning("bus %r: retired the stale segment of a publisher that is gone: %s", bus_name, info)
    return info


def _create_segment(path: Path, mode: int, bus_name: str, lock_ino: int, payload: _Payload = _ROBOT):
    """Create, fully initialise, then hard-link the segment into place: subscribers never see a half-initialised
    segment, and os.link refuses to replace a file that appeared meanwhile. Returns (fd, mapping, stat)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.init")
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, mode)
    m = None
    try:
        os.fchmod(fd, mode)
        size = payload.segment_size
        os.ftruncate(fd, size)
        try:
            # reserve the page now: on a full tmpfs this raises ENOSPC here instead of SIGBUS at the first store
            os.posix_fallocate(fd, 0, size)
        except OSError as e:
            if e.errno not in (errno.EOPNOTSUPP, errno.EINVAL):
                raise BusError(f"bus {bus_name!r}: cannot reserve {size} bytes in {path.parent}: {e}") from e
        m = _Mapping(fd, size, writable=True, payload=payload)
        u = m.u64
        u[W_BUS_LAYOUT] = BUS_LAYOUT_VERSION
        u[W_STATE] = STATE_ACTIVE
        u[W_PAYLOAD_LAYOUT] = payload.layout_version
        u[W_PAYLOAD_COUNT] = payload.packed_size
        u[W_SEGMENT_SIZE] = size
        u[W_PID] = os.getpid()
        m.f64[W_T_CREATE] = host_now_s()
        u[W_PUB_COUNT] = 0
        u[W_LOCK_INO] = int(lock_ino)
        u[W_MAGIC] = BUS_MAGIC          # last (belt and braces: the segment is not visible before os.link anyway)
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise BusError(f"bus {bus_name!r}: {path} was created by another program while this publisher held the "
                           "bus lock; refusing to replace it") from None
        return fd, m, os.fstat(fd)
    except BaseException:
        if m is not None:
            m.close()
        os.close(fd)
        raise
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


# ---- publisher -------------------------------------------------------------------------------------------------------
class _PublisherResources:
    """Everything a publisher must release; closed by close(), by garbage collection or at interpreter exit
    (weakref.finalize), but only in the process that created it (a forked child never touches the bus)."""

    def __init__(self, fd: int, mapping: _Mapping, st: os.stat_result, path: Path, lock: _WriterLock) -> None:
        self.fd = fd
        self.m = mapping
        self.ino = int(st.st_ino)
        self.dev = int(st.st_dev)
        self.path = path
        self.lock = lock
        self.pid = os.getpid()
        self.closed = False

    def check_ownership(self) -> tuple[str | None, str | None]:
        """(fatal, warning). fatal: this publisher no longer owns the bus (another process retired its segment, or
        the name no longer points to it). warning: its lock file was removed or replaced; it still owns the bus,
        because a new publisher refuses to retire a segment whose publisher may be alive."""
        state = int(self.m.u64[W_STATE])
        if state != STATE_ACTIVE:
            return (f"its segment was marked {STATE_NAMES.get(state, f'unknown({state})')} by another process (another "
                    "publisher retired it; its subscribers follow that publisher now)"), None
        try:
            st = os.lstat(self.path)
            here = (int(st.st_dev), int(st.st_ino)) == (self.dev, self.ino)
        except FileNotFoundError:
            here = False
        except OSError as e:
            return None, f"cannot check that {self.path} is still its segment ({e})"
        if not here:
            return (f"its segment is no longer at {self.path} (removed or replaced by another process: rm, "
                    "systemd-logind RemoveIPC): new subscribers can not find it and another publisher may create a "
                    "new segment at the name"), None
        try:
            lst = os.lstat(self.lock.path)
            lock_here = (int(lst.st_dev), int(lst.st_ino)) == (self.lock.dev, self.lock.ino)
        except FileNotFoundError:
            lock_here = False
        except OSError:
            lock_here = True     # unknown: no warning
        if not lock_here:
            return None, (f"its lock file {self.lock.path} was removed or replaced by another process (rm, "
                          "systemd-logind RemoveIPC); this publisher still owns the bus (a new publisher is refused "
                          "while this pid is alive), but restart it when convenient so the lock file is sound again")
        return None, None

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if os.getpid() != self.pid:
            return
        try:
            self.m.u64[W_STATE] = STATE_CLOSED
            try:
                st = os.lstat(self.path)
                if (int(st.st_dev), int(st.st_ino)) == (self.dev, self.ino):    # only ever unlink our own segment
                    os.unlink(self.path)
            except FileNotFoundError:
                pass
        finally:
            self.m.close()
            os.close(self.fd)
            self.lock.release()


class ShmReferencePublisher:
    """The single writer of bus `name` (default: configs/bus.json default_bus_name). See the module docstring.

    The constructor takes the bus lock (PublisherExistsError if another publisher holds it, or if a segment at the
    name may still belong to a live publisher whose lock file was removed), retires a stale segment of a dead
    publisher (replaced_stale_segment, else None) and creates a fresh segment; close() marks it closed, unlinks it and
    releases the lock. publish() raises BusError for good once another process retired this publisher's segment or
    the name no longer points to it (`lost`); a removed / replaced lock file only sets info()["ownership_warning"].
    shm_dir overrides /dev/shm (tests / non-standard mounts only).
    """

    def __init__(self, name: str | None = None, *, shm_dir: str | os.PathLike | None = None,
                 mode: int | None = None, payload: str = "robot") -> None:
        cfg = _bus_config()
        self._payload = _payload(payload)
        self.payload = self._payload.kind
        self.name = validate_bus_name(cfg["default_bus_name"] if name is None else name)
        _require_tso_cpu(cfg, self.name)
        self.shm_dir = _bus_dir(shm_dir)
        self.path = self.shm_dir / self.name
        self.lock_path = self.shm_dir / f"{self.name}.lock"
        seg_mode = int(str(cfg["shm"]["segment_mode_octal"]), 8) if mode is None else int(mode)
        if not self.shm_dir.is_dir():
            raise BusError(f"{self.shm_dir} does not exist: the shared-memory bus needs Linux POSIX shared memory")
        lock = _WriterLock(self.lock_path, self.name)
        try:
            self.replaced_stale_segment: dict | None = _retire_existing_segment(self.path, self.name, lock)
            _remove_leftover_init_files(self.shm_dir, self.name)
            fd, mapping, st = _create_segment(self.path, seg_mode, self.name, lock.ino, self._payload)
        except BaseException:
            lock.release()
            raise
        self._res = _PublisherResources(fd, mapping, st, self.path, lock)
        self._finalizer = weakref.finalize(self, self._res.close)
        self._mutex = threading.Lock()
        self._pub_count = 0
        self._lost: str | None = None
        self._ownership_warning: str | None = None

    @property
    def closed(self) -> bool:
        return self._res.closed

    @property
    def lost(self) -> str | None:
        """Why this publisher no longer owns the bus (publish() raises), or None."""
        return self._lost

    @property
    def pub_count(self) -> int:
        """Samples published by this publisher (= pub_count word of its segment)."""
        return self._pub_count

    def publish(self, ref, *, t_host_s: float | None = None):
        """Validate, stamp (host_now_s() unless t_host_s), write; return the stamped copy as subscribers decode it.
        ref: RobotReference (payload 'robot') or SmplReference (payload 'smpl'); another type raises TypeError.
        ValueError (nothing written) on an invalid reference or a non-finite t_host_s; BusError once closed, in a
        forked child, or once the bus was taken from this publisher (see `lost`)."""
        pl = self._payload
        if not isinstance(ref, pl.message_type):
            raise TypeError(f"bus {self.name!r} carries {pl.message_type.__name__} (payload {pl.kind!r}), got "
                            f"{type(ref).__name__}")
        ref.validate()
        packed = pl.pack(ref)
        with self._mutex:
            res = self._res
            if res.closed:
                raise BusError(f"bus {self.name!r}: publisher is closed")
            if os.getpid() != res.pid:
                raise BusError(f"bus {self.name!r}: publisher created by pid {res.pid} used in forked child "
                               f"{os.getpid()}; create the publisher after forking")
            if self._lost is None:
                fatal, warning = res.check_ownership()
                if warning is not None and self._ownership_warning is None:
                    self._ownership_warning = warning
                    _log.warning("bus %r: %s", self.name, warning)
                if fatal is not None:
                    self._lost = (f"bus {self.name!r}: {fatal}. This publisher refuses to write from now on; "
                                  "close() it and find out which process touched the bus before restarting")
                    if int(res.m.u64[W_STATE]) == STATE_ACTIVE:
                        res.m.u64[W_STATE] = STATE_CLOSED   # orphaned: attached subscribers detach, keep last sample
                    _log.error("%s", self._lost)
            if self._lost is not None:
                raise BusError(self._lost + " (nothing written)")
            t = host_now_s() if t_host_s is None else float(t_host_s)
            if not math.isfinite(t):
                raise ValueError(f"t_host_s must be finite, got {t_host_s!r}")
            packed[pl.t_host_slice] = t
            self._write_locked(res.m, packed)
        return pl.unpack(packed)

    def _write_locked(self, m: _Mapping, packed: np.ndarray) -> None:
        k = self._pub_count + 1
        j = (k - 1) & 1
        pl = self._payload
        base = pl.slot_base[j]
        tail = base + pl.slot_tail
        u = m.u64
        odd = 2 * k - 1
        u[base + SLOT_HEAD] = odd
        u[tail] = odd
        m.slots[j][:] = packed
        u[base + SLOT_CRC] = zlib.crc32(packed)
        u[tail] = odd + 1
        u[base + SLOT_HEAD] = odd + 1
        u[W_PUB_COUNT] = k
        self._pub_count = k

    def close(self) -> None:
        """Mark the segment closed, unlink it (only if the name still points to it), release the lock. Idempotent."""
        with self._mutex:
            self._finalizer()

    def info(self) -> dict:
        res = self._res
        return {"name": self.name, "payload": self.payload, "path": str(self.path), "lock_path": str(self.lock_path),
                "pid": res.pid,
                "segment_inode": res.ino, "lock_inode": res.lock.ino, "pub_count": self._pub_count,
                "closed": res.closed, "lost": self._lost, "ownership_warning": self._ownership_warning,
                "replaced_stale_segment": None if self.replaced_stale_segment is None
                else dict(self.replaced_stale_segment)}

    def __enter__(self) -> "ShmReferencePublisher":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return (f"ShmReferencePublisher({self.name!r}, payload={self.payload!r}, pub_count={self._pub_count}, "
                f"closed={self.closed})")


# ---- subscriber ------------------------------------------------------------------------------------------------------
class _AttachedSegment:
    def __init__(self, fd: int, mapping: _Mapping, st: os.stat_result) -> None:
        self.fd = fd
        self.m = mapping
        self.ino = int(st.st_ino)
        self.dev = int(st.st_dev)
        self.publisher_pid = int(mapping.u64[W_PID])
        self.t_host_create_s = float(mapping.f64[W_T_CREATE])

    def state(self) -> int:
        return int(self.m.u64[W_STATE])

    def pub_count(self) -> int:
        return int(self.m.u64[W_PUB_COUNT])

    def close(self) -> None:
        self.m.close()
        os.close(self.fd)


def _open_segment_for_read(path: Path, bus_name: str, payload: _Payload = _ROBOT) -> _AttachedSegment | None:
    """Read-only attach with full header validation. None if absent or on its way out (closed / superseded)."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise BusLayoutError(f"bus {bus_name!r}: {path} is a symbolic link; refusing to follow it") from e
        raise BusError(f"bus {bus_name!r}: cannot open {path}: {e} (publisher and subscriber must run as the same "
                       "user: segments are mode 0600)") from e
    m = None
    keep = False
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size < FROZEN_PREFIX_BYTES:
            raise BusLayoutError(f"bus {bus_name!r}: {path} is {st.st_size} bytes / mode {st.st_mode:o}: not a "
                                 "g1_teleop reference bus segment")
        seg_size = payload.segment_size
        m = _Mapping(fd, min(int(st.st_size), seg_size), writable=False, payload=payload)
        u = m.u64
        magic = int(u[W_MAGIC])
        if magic != BUS_MAGIC:
            raise BusLayoutError(f"bus {bus_name!r}: {path} has magic {magic:#018x}, expected {BUS_MAGIC:#018x}: not "
                                 "a g1_teleop reference bus segment (another program, or the old g1_imitation R3 "
                                 "buffer, uses this name)")
        layout = int(u[W_BUS_LAYOUT])
        if layout != BUS_LAYOUT_VERSION:
            raise BusLayoutError(f"bus {bus_name!r}: segment bus layout version {layout}, this subscriber reads "
                                 f"version {BUS_LAYOUT_VERSION}: publisher and subscriber come from different "
                                 "g1_teleop versions")
        if len(u) > W_PAYLOAD_COUNT:
            pl, pc = int(u[W_PAYLOAD_LAYOUT]), int(u[W_PAYLOAD_COUNT])
            found = _payload_of_layout(pl, pc)
            if found is not None and found.kind != payload.kind:
                raise BusLayoutError(f"bus {bus_name!r}: the segment carries payload {found.kind!r} "
                                     f"({found.message_type.__name__}), this subscriber reads {payload.kind!r} "
                                     f"({payload.message_type.__name__}): publisher and subscriber disagree on the "
                                     "reference type (vision retargeter vs robot encoder mode)")
        if st.st_size != seg_size or int(u[W_SEGMENT_SIZE]) != seg_size:
            raise BusLayoutError(f"bus {bus_name!r}: segment is {st.st_size} bytes (header says "
                                 f"{int(u[W_SEGMENT_SIZE]) if len(u) > W_SEGMENT_SIZE else '?'}), expected "
                                 f"{seg_size}")
        pl, pc = int(u[W_PAYLOAD_LAYOUT]), int(u[W_PAYLOAD_COUNT])
        if pl != payload.layout_version or pc != payload.packed_size:
            raise BusLayoutError(f"bus {bus_name!r}: payload layout version {pl} / {pc} values, this subscriber "
                                 f"decodes version {payload.layout_version} / {payload.packed_size} values "
                                 "(contracts.messages changed on one side)")
        state = int(u[W_STATE])
        if state not in STATE_NAMES:
            raise BusLayoutError(f"bus {bus_name!r}: unknown segment state {state}")
        if state != STATE_ACTIVE:
            return None
        seg = _AttachedSegment(fd, m, st)
        keep = True
        return seg
    finally:
        if not keep:
            if m is not None:
                m.close()
            os.close(fd)


class ShmReferenceSubscriber:
    """Reader of bus `name` (default: configs/bus.json default_bus_name). See the module docstring.

    The constructor attaches if the segment exists (BusLayoutError if it is incompatible) and otherwise waits
    silently: latest() keeps trying to attach. validate=True runs RobotReference.validate() on every new sample
    (BusError if a published sample is invalid). The retry / re-attach parameters default to configs/bus.json.
    close() releases the mapping and never unlinks anything.
    """

    def __init__(self, name: str | None = None, *, shm_dir: str | os.PathLike | None = None, validate: bool = True,
                 max_attempts: int | None = None, spin_attempts: int | None = None,
                 retry_sleep_s: float | None = None, reattach_check_period_s: float | None = None,
                 payload: str = "robot") -> None:
        cfg = _bus_config()
        shm = cfg["shm"]
        self._payload = _payload(payload)
        self.payload = self._payload.kind
        self.name = validate_bus_name(cfg["default_bus_name"] if name is None else name)
        _require_tso_cpu(cfg, self.name)
        self.shm_dir = _bus_dir(shm_dir)
        self.path = self.shm_dir / self.name
        self._validate = bool(validate)
        self._max_attempts = int(shm["read_max_attempts"] if max_attempts is None else max_attempts)
        self._spin_attempts = int(shm["read_spin_attempts"] if spin_attempts is None else spin_attempts)
        self._retry_sleep_s = float(shm["read_retry_sleep_s"] if retry_sleep_s is None else retry_sleep_s)
        self._reattach_period_s = float(shm["reattach_check_period_s"] if reattach_check_period_s is None
                                        else reattach_check_period_s)
        if self._max_attempts < 1 or self._spin_attempts < 0 or not self._retry_sleep_s >= 0.0 \
                or not self._reattach_period_s > 0.0:
            raise ValueError("max_attempts >= 1, spin_attempts >= 0, retry_sleep_s >= 0, reattach_check_period_s > 0")
        self._mutex = threading.Lock()
        self._seg: _AttachedSegment | None = None
        self._closed = False
        self._cache_payload: np.ndarray | None = None
        self._cache_key: tuple | None = None      # (dev, inode, t_host_create_s, sample k)
        now = host_now_s()
        self._t_last_change = now
        self._t_last_check = now
        self._stats = {"n_latest": 0, "n_new_samples": 0, "n_retries": 0, "n_crc_mismatch": 0, "n_seq_anomaly": 0,
                       "n_backwards": 0, "n_attach": 0, "n_detach": 0}
        self._attach()

    # -- public API --
    def latest(self):
        """Newest complete sample (fresh copy), the cached one if nothing newer is readable, None if none was ever
        received. BusError after read_max_attempts inconsistent reads; BusLayoutError on an incompatible segment."""
        with self._mutex:
            if self._closed:
                raise BusError(f"bus {self.name!r}: subscriber is closed")
            self._stats["n_latest"] += 1
            seg = self._seg
            if seg is not None and seg.state() != STATE_ACTIVE:
                self._absorb_final_sample(seg)       # the last sample of a closed / superseded segment still counts
                self._detach()
                seg = None
            if seg is None:
                seg = self._attach()
                if seg is None:
                    return self._cached_copy()
            k, payload = self._read(seg)
            now = host_now_s()
            if k == 0 or not self._is_newer(seg, k):
                self._check_replaced(now)
                return self._cached_copy()
            ref = self._decode(payload)
            self._cache_payload = payload
            self._cache_key = (seg.dev, seg.ino, seg.t_host_create_s, k)
            self._t_last_change = now
            self._stats["n_new_samples"] += 1
            return ref

    def close(self) -> None:
        """Drop the mapping. Never unlinks the publisher's segment. Idempotent."""
        with self._mutex:
            self._closed = True
            self._detach()

    @property
    def closed(self) -> bool:
        return self._closed

    def info(self) -> dict:
        with self._mutex:
            seg = self._seg
            attached = seg is not None and seg.m.u64 is not None
            out = {"name": self.name, "payload": self.payload, "path": str(self.path), "attached": attached,
                   "publisher_pid": seg.publisher_pid if attached else None,
                   "segment_inode": seg.ino if attached else None,
                   "segment_state": STATE_NAMES.get(seg.state()) if attached else None,
                   "pub_count": seg.pub_count() if attached else None,
                   "last_sample_number": None if self._cache_key is None else self._cache_key[-1]}
            out.update(self._stats)
            return out

    def __enter__(self) -> "ShmReferenceSubscriber":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (f"ShmReferenceSubscriber({self.name!r}, payload={self.payload!r}, attached={self._seg is not None}, "
                f"closed={self._closed})")

    # -- internals (called with the mutex held) --
    def _attach(self) -> _AttachedSegment | None:
        seg = _open_segment_for_read(self.path, self.name, self._payload)
        if seg is None:
            return None
        self._seg = seg
        self._stats["n_attach"] += 1
        now = host_now_s()
        self._t_last_change = now
        self._t_last_check = now
        return seg

    def _detach(self) -> None:
        seg, self._seg = self._seg, None
        if seg is not None:
            seg.close()
            self._stats["n_detach"] += 1

    def _is_newer(self, seg: _AttachedSegment, k: int) -> bool:
        """Is sample k of `seg` newer than the cached sample? Another segment (a new publisher) always is. Within one
        segment sample numbers only grow (one writer; the reader only accepts what pub_count announces), so a smaller
        k means a second writer or a corrupted pub_count: counted in n_backwards and never delivered."""
        key = self._cache_key
        if key is None or key[:3] != (seg.dev, seg.ino, seg.t_host_create_s):
            return True
        if k < key[3]:
            self._stats["n_backwards"] += 1
            if self._stats["n_backwards"] == 1:
                _log.warning("bus %r: pub_count went backwards (%d after %d) in the segment of pid %d: a second "
                             "writer or a corrupted segment; the older sample is not delivered", self.name, k, key[3],
                             seg.publisher_pid)
        return k > key[3]

    def _absorb_final_sample(self, seg: _AttachedSegment) -> None:
        """Cache the newest sample of a segment that is closed / superseded (its writer is gone, so the read is
        quiescent). A failing read or decode only means that final sample is not used."""
        try:
            k, payload = self._read(seg)
            if k == 0 or not self._is_newer(seg, k):
                return
            ref = self._decode(payload)
        except BusError:
            return
        del ref
        self._cache_payload = payload
        self._cache_key = (seg.dev, seg.ino, seg.t_host_create_s, k)
        self._stats["n_new_samples"] += 1

    def _check_replaced(self, now: float) -> None:
        """No new sample for reattach_check_period_s: is the name still our segment? (publisher restarted after the
        old segment was removed by hand; a normal restart is signalled through the state word instead)."""
        if now - self._t_last_change < self._reattach_period_s or now - self._t_last_check < self._reattach_period_s:
            return
        self._t_last_check = now
        seg = self._seg
        if seg is None:
            return
        try:
            st = os.stat(self.path)
            same = (int(st.st_dev), int(st.st_ino)) == (seg.dev, seg.ino)
        except FileNotFoundError:
            same = False
        except OSError:
            return
        if not same:
            self._detach()
            self._attach()

    def _read(self, seg: _AttachedSegment) -> tuple[int, np.ndarray | None]:
        """(sample number k, payload copy) of the sample pub_count announces, (0, None) if nothing was published."""
        u = seg.m.u64
        slots = seg.m.slots
        pl = self._payload
        t0 = time.perf_counter()
        n = s1 = s2 = -1
        for attempt in range(self._max_attempts):
            n = int(u[W_PUB_COUNT])
            if n == 0:
                return 0, None
            j = (n - 1) & 1
            base = pl.slot_base[j]
            s1 = int(u[base + SLOT_HEAD])
            if s1 == 2 * n:
                crc = int(u[base + SLOT_CRC])
                payload = slots[j].copy()
                s2 = int(u[base + pl.slot_tail])
                if s2 == s1:
                    if zlib.crc32(payload) == crc:
                        return n, payload
                    self._stats["n_crc_mismatch"] += 1
            elif s1 < 2 * n:
                self._stats["n_seq_anomaly"] += 1     # slot older than announced: impossible for the single writer
            # odd: being written; > 2n: lapped (the slot already holds sample n + 2 or later) -> reload pub_count
            self._stats["n_retries"] += 1
            if attempt >= self._spin_attempts:
                time.sleep(self._retry_sleep_s)
        alive = _pid_alive(seg.publisher_pid)
        raise BusError(
            f"bus {self.name!r}: no consistent sample after {self._max_attempts} attempts in "
            f"{1e3 * (time.perf_counter() - t0):.2f} ms (pub_count {n}, slot head {s1}, tail {s2}, crc mismatches "
            f"{self._stats['n_crc_mismatch']}); publisher pid {seg.publisher_pid}"
            f"{'' if alive is None else (' alive' if alive else ' not alive')}: corrupted segment or a second writer")

    def _decode(self, payload: np.ndarray):
        try:
            ref = self._payload.unpack(payload)
        except ValueError as e:
            raise BusLayoutError(f"bus {self.name!r}: undecodable sample ({e})") from e
        if not math.isfinite(ref.t_host_publish_s):
            raise BusError(f"bus {self.name!r}: sample without a finite t_host_publish_s")
        if self._validate:
            try:
                ref.validate()
            except ValueError as e:
                raise BusError(f"bus {self.name!r}: published sample fails "
                               f"{self._payload.message_type.__name__}.validate(): {e}") from e
        return ref

    def _cached_copy(self):
        return None if self._cache_payload is None else self._payload.unpack(self._cache_payload)


# ---- diagnostics -----------------------------------------------------------------------------------------------------
def inspect_segment(name: str, shm_dir: str | os.PathLike | None = None) -> dict:
    """Read-only description of bus `name` for operators and tests (never takes the lock, never writes).
    lock_file_matches_segment is False when the lock file was replaced since the segment's publisher took its lock
    (then a new publisher refuses to retire that segment while its pid is alive), None when unknown."""
    path, lpath = segment_path(name, shm_dir), lock_path(name, shm_dir)
    out: dict = {"name": name, "path": str(path), "exists": False, "lock_path": str(lpath), "lock_file_pid": None,
                 "lock_file_pid_alive": None, "lock_file_inode": None}
    try:
        lfd = os.open(lpath, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        pass
    else:
        try:
            pid = _read_pid(lfd)
            lino = int(os.fstat(lfd).st_ino)
        finally:
            os.close(lfd)
        out.update(lock_file_pid=pid, lock_file_pid_alive=_pid_alive(pid), lock_file_inode=lino)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        return out
    try:
        st = os.fstat(fd)
        out.update(exists=True, size=int(st.st_size), inode=int(st.st_ino), mode=f"{st.st_mode & 0o777:o}",
                   uid=int(st.st_uid))
        if not stat.S_ISREG(st.st_mode) or st.st_size < FROZEN_PREFIX_BYTES:
            out["compatible"] = False
            return out
        m = _Mapping(fd, min(int(st.st_size), HEADER_BYTES), writable=False)
        try:
            u = m.u64
            magic, layout, state = int(u[W_MAGIC]), int(u[W_BUS_LAYOUT]), int(u[W_STATE])
            out.update(magic_ok=magic == BUS_MAGIC, bus_layout_version=layout,
                       state=STATE_NAMES.get(state, f"unknown({state})"))
            pl = (_payload_of_layout(int(u[W_PAYLOAD_LAYOUT]), int(u[W_PAYLOAD_COUNT]))
                  if len(u) > W_PAYLOAD_COUNT else None)
            out["payload"] = None if pl is None else pl.kind
            compatible = (magic == BUS_MAGIC and layout == BUS_LAYOUT_VERSION and pl is not None
                          and st.st_size == pl.segment_size)
            out["compatible"] = bool(compatible and int(u[W_SEGMENT_SIZE]) == pl.segment_size and state in STATE_NAMES)
            if compatible:
                pid, rec_lock = int(u[W_PID]), int(u[W_LOCK_INO])
                lino = out["lock_file_inode"]
                out.update(payload_layout_version=int(u[W_PAYLOAD_LAYOUT]), payload_count=int(u[W_PAYLOAD_COUNT]),
                           publisher_pid=pid, publisher_pid_alive=_pid_alive(pid), pub_count=int(u[W_PUB_COUNT]),
                           t_host_create_s=float(m.f64[W_T_CREATE]), publisher_lock_inode=rec_lock or None,
                           lock_file_matches_segment=None if (rec_lock == 0 or lino is None) else rec_lock == lino,
                           slot_seq=[(int(np.frombuffer(os.pread(fd, 8, 8 * (b + SLOT_HEAD)), np.uint64)[0]),
                                      int(np.frombuffer(os.pread(fd, 8, 8 * (b + pl.slot_tail)), np.uint64)[0]))
                                     for b in pl.slot_base])
        finally:
            m.close()
    finally:
        os.close(fd)
    return out
