"""Helpers for the bus tests (no tests here): unique bus names with cleanup, references that encode one integer in
every element (torn-read detection), hand-made segments (foreign / stale / incompatible), and the entry points of
the multiprocessing "spawn" children (they must live in an importable module)."""
from __future__ import annotations

import math
import os
import random
import time
import uuid
import zlib

import numpy as np

from g1_teleop.bus import shm_seqlock as S
from g1_teleop.contracts.messages import (
    REFERENCE_LAYOUT_VERSION, REFERENCE_PACKED_SIZE, REFERENCE_PACKED_SLICES, REFERENCE_SOURCE_CODES,
    REFERENCE_STATUS_CODES, RobotReference, pack_reference,
)

STATUSES = tuple(REFERENCE_STATUS_CODES)
SOURCES = tuple(REFERENCE_SOURCE_CODES)
_J = np.arange(29, dtype=np.float64)
_T_HOST = REFERENCE_PACKED_SLICES["t_host_publish_s"]
DEAD_PID = 2 ** 22 + 1      # pid in hand-made "stale" segments: above Linux PID_MAX_LIMIT (2^22), never a live pid


# ---- names ------------------------------------------------------------------------------------------------------------
def unique_bus_name(tag: str = "t") -> str:
    return f"g1t_test_{tag}_{os.getpid()}_{uuid.uuid4().hex[:10]}"


def cleanup_bus(name: str) -> None:
    """Remove what a test may leave in /dev/shm (the library itself never removes lock files, by design)."""
    for p in (S.SHM_DIR / name, S.SHM_DIR / f"{name}.lock", *S.SHM_DIR.glob(f".{name}.*.init")):
        try:
            if p.is_symlink() or p.exists():
                p.unlink()
        except FileNotFoundError:
            pass


# ---- references encoding one integer in every element ------------------------------------------------------------------
def encoded_reference(k: int) -> RobotReference:
    """Every field is a deterministic function of k (bitwise reproducible), so a mix of two samples is detectable."""
    b = float(k)
    a = 1e-3 * (k % 1000)
    return RobotReference(seq=int(k), t_capture_s=b + 0.25, t_host_publish_s=math.nan,
                          root_pos_m=b + np.array([0.1, 0.2, 0.3]),
                          root_quat_wxyz=np.array([math.cos(a), 0.0, 0.0, math.sin(a)]),
                          joint_pos_rad=b + 0.01 * _J, root_lin_vel_m_s=-b - np.array([0.4, 0.5, 0.6]),
                          root_ang_vel_rad_s=2.0 * b + np.array([0.7, 0.8, 0.9]), joint_vel_rad_s=-b - 0.01 * _J,
                          status=STATUSES[k % len(STATUSES)], source=SOURCES[k % len(SOURCES)])


def encoded_t_host(k: int) -> float:
    return float(k) + 0.5


def encoded_packed(k: int) -> np.ndarray:
    p = pack_reference(encoded_reference(k))
    p[_T_HOST] = encoded_t_host(k)
    return p


_ARRAYS = ("root_pos_m", "root_quat_wxyz", "joint_pos_rad", "root_lin_vel_m_s", "root_ang_vel_rad_s", "joint_vel_rad_s")


def check_encoded(ref: RobotReference, *, check_t_host: bool = True) -> str | None:
    """None if `ref` is exactly encoded_reference(ref.seq) (and stamped encoded_t_host), else a description."""
    k = int(ref.seq)
    e = encoded_reference(k)
    bad = [n for n in _ARRAYS if not np.array_equal(getattr(ref, n), getattr(e, n))]
    if ref.t_capture_s != e.t_capture_s:
        bad.append("t_capture_s")
    if check_t_host and ref.t_host_publish_s != encoded_t_host(k):
        bad.append("t_host_publish_s")
    if (ref.status, ref.source) != (e.status, e.source):
        bad.append("status/source")
    return f"seq {k}: inconsistent {bad}" if bad else None


# ---- hand-made segments -----------------------------------------------------------------------------------------------
def make_segment_bytes(size: int = S.SEGMENT_SIZE, *, magic: int = S.BUS_MAGIC, bus_layout: int = S.BUS_LAYOUT_VERSION,
                       state: int = S.STATE_ACTIVE, payload_layout: int = REFERENCE_LAYOUT_VERSION,
                       payload_count: int = REFERENCE_PACKED_SIZE, segment_size_word: int = S.SEGMENT_SIZE,
                       pid: int = DEAD_PID, lock_ino: int = 0, sample_k: int | None = None) -> bytes:
    """Bytes of a segment as a (possibly crashed or foreign) publisher would have left it. lock_ino: lock-file inode
    the publisher held (0 = unknown, as written by the first bus version)."""
    buf = bytearray(size)
    nw = size // 8
    u = np.frombuffer(buf, dtype=np.uint64, count=nw)
    f = np.frombuffer(buf, dtype=np.float64, count=nw)
    for w, v in ((S.W_MAGIC, magic), (S.W_BUS_LAYOUT, bus_layout), (S.W_STATE, state),
                 (S.W_PAYLOAD_LAYOUT, payload_layout), (S.W_PAYLOAD_COUNT, payload_count),
                 (S.W_SEGMENT_SIZE, segment_size_word), (S.W_PID, pid), (S.W_LOCK_INO, lock_ino)):
        if w < nw:
            u[w] = v
    if sample_k is not None and nw >= S.SEGMENT_WORDS:
        p = encoded_packed(sample_k)
        b = S.SLOT_BASE[0]
        f[b + S.SLOT_PAYLOAD:b + S.SLOT_TAIL] = p
        u[b + S.SLOT_CRC] = zlib.crc32(p)
        u[b + S.SLOT_HEAD] = 2
        u[b + S.SLOT_TAIL] = 2
        u[S.W_PUB_COUNT] = 1
    out = bytes(buf)
    del u, f
    return out


def write_file(path, data: bytes, mode: int = 0o600) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


class RawSegment:
    """Read-write mapping of a live segment for corruption / hostile-writer tests (bypasses the publisher)."""

    def __init__(self, name: str) -> None:
        self.fd = os.open(S.SHM_DIR / name, os.O_RDWR | os.O_NOFOLLOW)
        self.m = S._Mapping(self.fd, S.SEGMENT_SIZE, writable=True)

    @property
    def u64(self) -> np.ndarray:
        return self.m.u64

    def latest_slot_base(self) -> int:
        n = int(self.m.u64[S.W_PUB_COUNT])
        return S.SLOT_BASE[(n - 1) & 1]

    def close(self) -> None:
        self.m.close()
        os.close(self.fd)


# ---- spawn children ---------------------------------------------------------------------------------------------------
def _percentiles_us(values_s) -> dict:
    v = np.asarray(values_s, dtype=np.float64) * 1e6
    if v.size == 0:
        return {"n": 0}
    p50, p99 = np.percentile(v, [50, 99])
    return {"n": int(v.size), "p50_us": float(p50), "p99_us": float(p99), "max_us": float(v.max())}


def child_paced_publisher(name, rate_hz, max_s, ready, stop, conn):
    """Publish encoded references at rate_hz with REAL host stamps until `stop` (or max_s); report stats."""
    pub = S.ShmReferencePublisher(name)
    period = 1.0 / float(rate_hz)
    durations = []
    k = 0
    t0 = time.perf_counter()
    nxt = t0
    ready.set()
    while not stop.is_set() and time.perf_counter() - t0 < max_s:
        k += 1
        ref = encoded_reference(k)
        a = time.perf_counter()
        pub.publish(ref)
        durations.append(time.perf_counter() - a)
        nxt += period
        delay = nxt - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            nxt = time.perf_counter()
    pub.close()
    conn.send({"pid": os.getpid(), "n_published": k, "publish": _percentiles_us(durations)})
    conn.close()


def child_flat_out_writer(name, duration_s, ready, conn):
    """Publish encoded references (explicit stamps) as fast as possible for duration_s."""
    pub = S.ShmReferencePublisher(name)
    pub.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    k = 1
    ready.set()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < duration_s:
        k += 1
        pub.publish(encoded_reference(k), t_host_s=encoded_t_host(k))
    elapsed = time.perf_counter() - t0
    pub.close()
    conn.send({"pid": os.getpid(), "n_published": k, "elapsed_s": elapsed, "rate_hz": (k - 1) / elapsed})
    conn.close()


def lapping_write(u, slot, base: int, k: int, chunk: int | None, *, announce: bool = True) -> None:
    """Write sample k into the slot at `base` following the seqlock protocol, then announce it (pub_count = k) unless
    announce=False (a writer stalled between completing the slot and storing pub_count).
    chunk: payload copied in pieces of this many values (a wider window in which the slot is half written: more
    collisions for the reader under test, and torn copies for a naive reader); None = one copy like the publisher."""
    p = encoded_packed(k)
    crc = zlib.crc32(p)
    odd = 2 * k - 1
    u[base + S.SLOT_HEAD] = odd
    u[base + S.SLOT_TAIL] = odd
    if chunk is None:
        slot[:] = p
    else:
        for c in range(0, REFERENCE_PACKED_SIZE, chunk):
            slot[c:c + chunk] = p[c:c + chunk]
    u[base + S.SLOT_CRC] = crc
    u[base + S.SLOT_TAIL] = odd + 1
    u[base + S.SLOT_HEAD] = odd + 1
    if announce:
        u[S.W_PUB_COUNT] = k


def child_raw_lapping_writer(name, duration_s, max_gap_s, chunk, ready, stop, conn):
    """Hostile writer that laps every reader on every write: samples k = n + 2, n + 4, ... all go into the slot
    pub_count points to ((n - 1) % 2, the slot readers are directed to), following the seqlock protocol and storing
    pub_count = k after each, as an honest writer does after completing two publishes during one read. Random
    busy-wait gaps in [0, max_gap_s] between writes; runs for duration_s or until `stop`."""
    raw = RawSegment(name)
    u = raw.u64
    n = int(u[S.W_PUB_COUNT])
    j = (n - 1) & 1
    base = S.SLOT_BASE[j]
    slot = raw.m.slots[j]
    rng = random.Random(1234)
    k = n
    ready.set()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < duration_s and not stop.is_set():
        k += 2
        lapping_write(u, slot, base, k, chunk)
        t_end = time.perf_counter() + rng.uniform(0.0, max_gap_s)
        while time.perf_counter() < t_end:
            pass
    elapsed = time.perf_counter() - t0
    del u, slot
    raw.close()
    n_written = (k - n) // 2
    conn.send({"pid": os.getpid(), "n_written": n_written, "elapsed_s": elapsed, "rate_hz": n_written / elapsed,
               "chunk": chunk})
    conn.close()


def child_publish_until_killed(name, ready, conn):
    """Publish encoded references (explicit stamps) flat out until SIGKILL (no close, no cleanup)."""
    pub = S.ShmReferencePublisher(name)
    k = 1
    pub.publish(encoded_reference(k), t_host_s=encoded_t_host(k))
    conn.send(os.getpid())
    ready.set()
    while True:
        k += 1
        pub.publish(encoded_reference(k), t_host_s=encoded_t_host(k))


def child_hold_publisher(name, ready, release, conn):
    """Own the bus (one sample published) until `release`, then close cleanly."""
    pub = S.ShmReferencePublisher(name)
    pub.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    conn.send(os.getpid())
    ready.set()
    release.wait(120)
    pub.close()
    conn.send("closed")
    conn.close()


def child_subscriber_read(name, close_before_exit, conn):
    """Attach, read one sample, optionally close, exit normally (interpreter shutdown runs every finaliser)."""
    sub = S.ShmReferenceSubscriber(name)
    ref = sub.latest()
    conn.send(None if ref is None else int(ref.seq))
    if close_before_exit:
        sub.close()
    conn.close()
