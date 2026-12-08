"""Shared-memory reference bus, in-process behaviour: round trip of every field, latest-state overwrite, None before
the first publish, validation at publish, exactly one publisher (also when the lock file or the segment is removed
under a live publisher, and with a reused pid), segment ownership (publisher unlinks, subscriber never), stale /
foreign / incompatible segments, bounded retries, lapped-slot and backwards guards (deterministic replays of the
interleavings found in review 2026-11-12), re-attach, fork safety, CPU guard, consumer freshness helper.
Concurrency and cross-process behaviour: test_bus_shm_concurrency.py."""
from __future__ import annotations

import logging
import math
import os
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.bus import shm_seqlock as S
from g1_teleop.bus.interfaces import ReferencePublisher, ReferenceSubscriber
from g1_teleop.bus.shm_seqlock import (
    BusError, BusLayoutError, PublisherExistsError, ShmReferencePublisher, ShmReferenceSubscriber, inspect_segment,
    reference_is_fresh,
)
from g1_teleop.config import load_config
from g1_teleop.contracts import conventions as cv
from g1_teleop.contracts.messages import REFERENCE_LAYOUT_VERSION, RobotReference

from .test_bus_helpers import (
    DEAD_PID, RawSegment, check_encoded, cleanup_bus, encoded_reference, encoded_t_host, lapping_write,
    make_segment_bytes, unique_bus_name, write_file,
)

_ARRAYS = ("root_pos_m", "root_quat_wxyz", "joint_pos_rad", "root_lin_vel_m_s", "root_ang_vel_rad_s", "joint_vel_rad_s")


@pytest.fixture
def bus_name():
    name = unique_bus_name("f")
    yield name
    cleanup_bus(name)


def _random_reference(seed: int = 0) -> RobotReference:
    rng = np.random.default_rng(seed)
    q = cv.quat_wxyz_from_rotation(Rotation.from_rotvec(rng.normal(size=3)))
    return RobotReference(seq=123456, t_capture_s=98765.4321, t_host_publish_s=math.nan,
                          root_pos_m=rng.normal(size=3), root_quat_wxyz=q, joint_pos_rad=rng.normal(size=29),
                          root_lin_vel_m_s=rng.normal(size=3), root_ang_vel_rad_s=rng.normal(size=3),
                          joint_vel_rad_s=rng.normal(size=29), status="recovering", source="gmr")


def _assert_same(a: RobotReference, b: RobotReference, *, t_host: bool = True) -> None:
    for n in _ARRAYS:
        assert np.array_equal(getattr(a, n), getattr(b, n)), n
    assert (a.seq, a.t_capture_s, a.status, a.source) == (b.seq, b.t_capture_s, b.status, b.source)
    if t_host:
        assert a.t_host_publish_s == b.t_host_publish_s


# ---- round trip / overwrite / None -----------------------------------------------------------------------------------
def test_every_field_round_trips_and_classes_satisfy_the_interface(bus_name):
    ref = _random_reference(1)
    with ShmReferencePublisher(bus_name) as pub, ShmReferenceSubscriber(bus_name) as sub:
        assert isinstance(pub, ReferencePublisher) and isinstance(sub, ReferenceSubscriber)
        stamped = pub.publish(ref, t_host_s=4242.125)
        got = sub.latest()
        assert got is not None
        _assert_same(got, stamped)
        _assert_same(got, ref, t_host=False)
        assert got.t_host_publish_s == 4242.125
        got.validate()
        # the input object is not modified and the returned copies do not alias it
        assert math.isnan(ref.t_host_publish_s)
        assert stamped is not ref and stamped.joint_pos_rad is not ref.joint_pos_rad
        # default stamp is host monotonic time taken during publish
        t0 = cv.host_now_s()
        s2 = pub.publish(ref)
        t1 = cv.host_now_s()
        assert t0 <= s2.t_host_publish_s <= t1
        assert sub.latest().t_host_publish_s == s2.t_host_publish_s


def test_latest_overwrites_and_returns_independent_copies(bus_name):
    with ShmReferencePublisher(bus_name) as pub, ShmReferenceSubscriber(bus_name) as sub:
        for k in (1, 2, 3):
            pub.publish(encoded_reference(k), t_host_s=encoded_t_host(k))
        a = sub.latest()
        assert a.seq == 3 and check_encoded(a) is None
        a.joint_pos_rad[:] = 99.0                       # caller mutates its copy
        b = sub.latest()
        assert b.seq == 3 and check_encoded(b) is None  # the bus is unaffected
        assert b.joint_pos_rad is not a.joint_pos_rad
        info = sub.info()
        assert info["pub_count"] == 3 and info["last_sample_number"] == 3 and info["n_new_samples"] == 1
        assert pub.pub_count == 3


def test_none_before_the_first_publish(bus_name):
    sub = ShmReferenceSubscriber(bus_name)        # no publisher yet: constructs, stays detached
    assert sub.latest() is None and sub.latest() is None
    assert sub.info()["attached"] is False
    with ShmReferencePublisher(bus_name) as pub:
        assert sub.latest() is None                 # attached, nothing published
        assert sub.info()["attached"] is True
        pub.publish(encoded_reference(7), t_host_s=encoded_t_host(7))
        assert sub.latest().seq == 7
    sub.close()


def test_invalid_reference_or_stamp_is_rejected_and_nothing_is_written(bus_name):
    with ShmReferencePublisher(bus_name) as pub, ShmReferenceSubscriber(bus_name) as sub:
        bad = encoded_reference(1)
        bad.root_quat_wxyz = np.array([2.0, 0.0, 0.0, 0.0])
        with pytest.raises(ValueError):
            pub.publish(bad)
        bad = encoded_reference(1)
        bad.joint_pos_rad[3] = np.nan
        with pytest.raises(ValueError):
            pub.publish(bad)
        for t in (math.nan, math.inf):
            with pytest.raises(ValueError):
                pub.publish(encoded_reference(1), t_host_s=t)
        assert sub.latest() is None and pub.pub_count == 0
        pub.publish(encoded_reference(2), t_host_s=encoded_t_host(2))
        assert sub.latest().seq == 2


def test_bus_names_are_validated():
    for bad in ("", "a/b", ".hidden", "x.lock", "with space", "a" * 129, "../etc"):
        with pytest.raises(ValueError):
            ShmReferencePublisher(bad)
        with pytest.raises(ValueError):
            ShmReferenceSubscriber(bad)


def test_config_defaults_and_segment_permissions(bus_name):
    cfg = load_config("bus")
    assert S.validate_bus_name(cfg["default_bus_name"]) == "g1_teleop_reference"
    assert S.suggested_stale_threshold_s() == cfg["consumer"]["suggested_stale_threshold_s"] == 0.1
    assert cfg["shm"]["allow_weakly_ordered_cpu"] is False      # CRC-only operation must be accepted explicitly
    with ShmReferencePublisher(bus_name):
        st = os.stat(S.segment_path(bus_name))
        assert st.st_size == S.SEGMENT_SIZE == 1360
        assert st.st_mode & 0o777 == 0o600
        assert os.stat(S.lock_path(bus_name)).st_mode & 0o777 == 0o600


# ---- single publisher / ownership ------------------------------------------------------------------------------------
def test_second_publisher_refused_while_first_lives_then_allowed(bus_name):
    first = ShmReferencePublisher(bus_name)
    first.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    ino = os.stat(S.segment_path(bus_name)).st_ino
    with pytest.raises(PublisherExistsError) as ei:
        ShmReferencePublisher(bus_name)
    assert isinstance(ei.value, RuntimeError)
    assert ei.value.holder_pid == os.getpid() and f"pid {os.getpid()}" in str(ei.value)
    # the refused publisher touched nothing
    assert os.stat(S.segment_path(bus_name)).st_ino == ino
    with ShmReferenceSubscriber(bus_name) as sub:
        assert sub.latest().seq == 1
    first.publish(encoded_reference(2), t_host_s=encoded_t_host(2))
    first.close()
    second = ShmReferencePublisher(bus_name)
    assert second.replaced_stale_segment is None      # the first one cleaned up after itself
    second.close()


def test_publisher_close_unlinks_and_subscriber_close_keeps_the_segment(bus_name):
    path = S.segment_path(bus_name)
    pub = ShmReferencePublisher(bus_name)
    pub.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    ino = os.stat(path).st_ino
    for _ in range(3):
        sub = ShmReferenceSubscriber(bus_name)
        assert sub.latest().seq == 1
        sub.close()
        sub.close()                                   # idempotent
        assert path.exists() and os.stat(path).st_ino == ino
        with pytest.raises(BusError):
            sub.latest()
    sub = ShmReferenceSubscriber(bus_name)
    del sub                                           # garbage-collected without close: still never unlinks
    assert path.exists() and os.stat(path).st_ino == ino
    seg = inspect_segment(bus_name)
    assert seg["compatible"] and seg["state"] == "active" and seg["pub_count"] == 1
    assert seg["publisher_pid"] == seg["lock_file_pid"] == os.getpid() and seg["mode"] == "600"
    assert seg["lock_file_matches_segment"] is True and seg["publisher_lock_inode"] == pub.info()["lock_inode"]
    pub.close()
    assert not path.exists()
    assert S.lock_path(bus_name).exists()             # lock files are never unlinked (by design)
    seg = inspect_segment(bus_name)
    assert seg["exists"] is False and seg["lock_file_pid"] is None   # released lock: pid cleared
    pub.close()                                       # idempotent
    with pytest.raises(BusError):
        pub.publish(encoded_reference(2))


# ---- lock file / segment removed or retired under a live publisher (review 2026-11-12) -------------------------------
def test_lock_file_removed_under_a_live_publisher_does_not_admit_a_second_one(bus_name, caplog):
    """rm of the lock file (or systemd-logind RemoveIPC) must not let a second publisher retire the live publisher's
    segment: the second one is refused, nothing is touched, the first keeps publishing (one warning)."""
    path, lpath = S.segment_path(bus_name), S.lock_path(bus_name)
    a = ShmReferencePublisher(bus_name)
    a.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    ino = os.stat(path).st_ino
    sub = ShmReferenceSubscriber(bus_name)
    assert sub.latest().seq == 1
    os.unlink(lpath)
    with pytest.raises(PublisherExistsError) as ei:
        ShmReferencePublisher(bus_name)
    assert ei.value.holder_pid == os.getpid() and "lock file" in str(ei.value)
    seg = inspect_segment(bus_name)
    assert os.stat(path).st_ino == ino and seg["state"] == "active" and seg["pub_count"] == 1   # untouched
    assert lpath.exists() and seg["lock_file_matches_segment"] is False   # the refused one left a new lock file
    with caplog.at_level(logging.WARNING, logger="g1_teleop.bus"):
        a.publish(encoded_reference(2), t_host_s=encoded_t_host(2))       # still the owner: writes, warns once
        a.publish(encoded_reference(3), t_host_s=encoded_t_host(3))
    assert a.lost is None and "lock file" in a.info()["ownership_warning"]
    assert sum("lock file" in r.getMessage() for r in caplog.records) == 1
    assert sub.latest().seq == 3
    a.close()
    assert not path.exists()
    with ShmReferencePublisher(bus_name) as b:                           # the new lock file is free now
        assert b.replaced_stale_segment is None
        b.publish(encoded_reference(4), t_host_s=encoded_t_host(4))
        assert sub.latest().seq == 4
    sub.close()


def test_segment_and_lock_file_removed_under_a_live_publisher(bus_name):
    """rm /dev/shm/<name>*: a new publisher may start (nothing is left to protect); the old one must fail loudly
    instead of writing into an orphaned segment, and its subscribers move on to the new publisher."""
    path, lpath = S.segment_path(bus_name), S.lock_path(bus_name)
    a = ShmReferencePublisher(bus_name)
    a.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    sub = ShmReferenceSubscriber(bus_name)
    assert sub.latest().seq == 1
    os.unlink(path)
    os.unlink(lpath)
    b = ShmReferencePublisher(bus_name)
    assert b.replaced_stale_segment is None
    b.publish(encoded_reference(100), t_host_s=encoded_t_host(100))
    for k in (2, 3):                                                      # refuses, and keeps refusing
        with pytest.raises(BusError, match="no longer at"):
            a.publish(encoded_reference(k), t_host_s=encoded_t_host(k))
    assert a.lost is not None and a.info()["lost"] == a.lost and not a.closed
    assert sub.latest().seq == 100      # a marked its orphaned segment closed: sub detached and found b's segment
    a.close()                           # must not unlink b's segment
    assert path.exists() and sub.latest().seq == 100
    with ShmReferenceSubscriber(bus_name) as sub2:
        assert sub2.latest().seq == 100
    b.close()
    sub.close()


def test_segment_removed_while_its_publisher_keeps_the_lock(bus_name):
    """rm of the segment only: the publisher fails loudly at its next publish; its lock still keeps a second
    publisher out until it is closed."""
    a = ShmReferencePublisher(bus_name)
    a.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    os.unlink(S.segment_path(bus_name))
    with pytest.raises(BusError, match="no longer at"):
        a.publish(encoded_reference(2), t_host_s=encoded_t_host(2))
    with pytest.raises(PublisherExistsError):
        ShmReferencePublisher(bus_name)
    a.close()
    with ShmReferencePublisher(bus_name) as b, ShmReferenceSubscriber(bus_name) as sub:
        assert b.replaced_stale_segment is None
        b.publish(encoded_reference(3), t_host_s=encoded_t_host(3))
        assert sub.latest().seq == 3


def test_publisher_whose_segment_was_retired_by_another_process_fails_loudly(bus_name):
    a = ShmReferencePublisher(bus_name)
    a.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    raw = RawSegment(bus_name)
    raw.u64[S.W_STATE] = S.STATE_SUPERSEDED            # what a publisher that retires this segment writes first
    raw.close()
    with pytest.raises(BusError, match="marked superseded"):
        a.publish(encoded_reference(2), t_host_s=encoded_t_host(2))
    assert "superseded" in a.lost
    with pytest.raises(BusError, match="marked superseded"):
        a.publish(encoded_reference(3), t_host_s=encoded_t_host(3))
    a.close()
    assert not S.segment_path(bus_name).exists()


def test_segment_of_a_possibly_live_publisher_is_never_retired(bus_name):
    """A segment whose publisher pid is alive and which does not record the lock-file inode now held (unknown, or
    another inode: the lock file was replaced) may belong to a running publisher: refused, nothing touched."""
    path, lpath = S.segment_path(bus_name), S.lock_path(bus_name)
    write_file(path, make_segment_bytes(sample_k=1, pid=os.getpid(), lock_ino=0))
    for attempt in range(2):
        data = path.read_bytes()
        with pytest.raises(PublisherExistsError) as ei:
            ShmReferencePublisher(bus_name)
        assert ei.value.holder_pid == os.getpid() and "lock file" in str(ei.value)
        assert path.read_bytes() == data                                 # untouched
        if attempt == 0:                                                 # now with a recorded, different inode
            os.unlink(path)
            write_file(path, make_segment_bytes(sample_k=1, pid=os.getpid(), lock_ino=os.stat(lpath).st_ino + 1))
    with ShmReferenceSubscriber(bus_name) as sub:                        # still readable
        assert sub.latest().seq == 1


def test_reused_pid_does_not_block_retiring_a_segment_whose_lock_was_released(bus_name):
    """Crash, then pid reuse: the segment records the inode of the lock file the new publisher now holds, so its
    publisher released that very lock (it is gone) although its pid now belongs to a live process."""
    lpath = S.lock_path(bus_name)
    write_file(lpath, b"")                                               # the lock file a crashed publisher leaves
    path = S.segment_path(bus_name)
    write_file(path, make_segment_bytes(sample_k=3, pid=os.getpid(), lock_ino=os.stat(lpath).st_ino))
    with ShmReferencePublisher(bus_name) as pub:
        info = pub.replaced_stale_segment
        assert info["publisher_pid_alive"] is True and "same inode" in info["retired_because"]
        assert info["publisher_lock_inode"] == pub.info()["lock_inode"]


@pytest.mark.parametrize("state", [S.STATE_CLOSED, S.STATE_SUPERSEDED])
def test_given_up_segment_is_retired_whatever_its_pid(bus_name, state):
    """closed / superseded: its publisher died between marking and unlinking it (or it was itself retired)."""
    write_file(S.segment_path(bus_name), make_segment_bytes(sample_k=1, state=state, pid=os.getpid()))
    with ShmReferencePublisher(bus_name) as pub:
        info = pub.replaced_stale_segment
        assert info["publisher_pid_alive"] is True and "gave it up" in info["retired_because"]


def test_subscriber_reattaches_after_a_clean_publisher_restart(bus_name):
    sub = ShmReferenceSubscriber(bus_name)
    a = ShmReferencePublisher(bus_name)
    a.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    assert sub.latest().seq == 1
    a.close()
    got = sub.latest()                                # publisher gone: last sample kept with its old stamp
    assert got.seq == 1 and got.t_host_publish_s == encoded_t_host(1)
    assert sub.info()["attached"] is False
    b = ShmReferencePublisher(bus_name)
    assert sub.latest().seq == 1                      # attached to b, nothing published there yet
    b.publish(encoded_reference(2), t_host_s=encoded_t_host(2))
    assert sub.latest().seq == 2
    assert sub.info()["n_attach"] == 2
    b.close()
    sub.close()


# ---- stale / foreign / incompatible segments -------------------------------------------------------------------------
def test_stale_segment_of_a_dead_publisher_is_retired_and_subscribers_follow(bus_name):
    path = S.segment_path(bus_name)
    write_file(path, make_segment_bytes(sample_k=5))   # what a crashed publisher leaves: active, lock free
    sub = ShmReferenceSubscriber(bus_name)
    assert sub.latest().seq == 5 and check_encoded(sub.latest()) is None
    old_ino = os.stat(path).st_ino
    pub = ShmReferencePublisher(bus_name)
    info = pub.replaced_stale_segment
    assert info is not None and info["publisher_pid"] == DEAD_PID and info["pub_count"] == 1
    assert info["state"] == "active" and info["inode"] == old_ino
    assert info["publisher_pid_alive"] is False and "not alive" in info["retired_because"]
    assert os.stat(path).st_ino != old_ino            # a fresh segment owned by the new publisher
    assert sub.latest().seq == 5                      # old segment marked superseded -> re-attached, cache kept
    assert sub.info()["segment_inode"] == os.stat(path).st_ino
    pub.publish(encoded_reference(6), t_host_s=encoded_t_host(6))
    assert sub.latest().seq == 6
    pub.close()
    sub.close()


def test_older_layout_segment_with_our_magic_is_retired(bus_name):
    path = S.segment_path(bus_name)
    write_file(path, make_segment_bytes(size=2048, bus_layout=S.BUS_LAYOUT_VERSION + 1))
    with pytest.raises(BusLayoutError, match="bus layout version"):
        ShmReferenceSubscriber(bus_name)
    with ShmReferencePublisher(bus_name) as pub:
        info = pub.replaced_stale_segment
        assert info["bus_layout_version"] == S.BUS_LAYOUT_VERSION + 1 and info["publisher_pid"] is None
        pub.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
        with ShmReferenceSubscriber(bus_name) as sub:
            assert sub.latest().seq == 1


_FOREIGN = {
    "old_g1_imitation_r3_600B": lambda: (42).to_bytes(8, "little") + bytes(592),
    "all_zero": lambda: bytes(S.SEGMENT_SIZE),
    "other_magic": lambda: make_segment_bytes(magic=int.from_bytes(b"NOTOURS!", "little")),
    "too_small": lambda: bytes(16),
    "empty": lambda: b"",
}


@pytest.mark.parametrize("kind", sorted(_FOREIGN))
def test_foreign_file_at_the_name_is_never_removed(bus_name, kind):
    path = S.segment_path(bus_name)
    data = _FOREIGN[kind]()
    write_file(path, data)
    with pytest.raises(BusLayoutError):
        ShmReferenceSubscriber(bus_name)
    with pytest.raises(BusError) as ei:
        ShmReferencePublisher(bus_name)
    assert not isinstance(ei.value, PublisherExistsError)
    assert path.read_bytes() == data                   # untouched
    # the refused publisher released the lock again
    path.unlink()
    with ShmReferencePublisher(bus_name):
        pass


def test_symlink_at_the_name_is_refused(bus_name, tmp_path):
    target = tmp_path / "target"
    target.write_bytes(make_segment_bytes(sample_k=1))
    path = S.segment_path(bus_name)
    os.symlink(target, path)
    with pytest.raises(BusLayoutError, match="symbolic link"):
        ShmReferenceSubscriber(bus_name)
    with pytest.raises(BusError):
        ShmReferencePublisher(bus_name)
    assert path.is_symlink() and target.read_bytes() == make_segment_bytes(sample_k=1)


@pytest.mark.parametrize("field,kwargs,match", [
    ("bus_layout", {"bus_layout": S.BUS_LAYOUT_VERSION + 1}, "bus layout version"),
    ("payload_layout", {"payload_layout": REFERENCE_LAYOUT_VERSION + 1}, "payload layout version"),
    ("payload_count", {"payload_count": 76}, "payload layout version"),
    ("size_word", {"segment_size_word": S.SEGMENT_SIZE + 8}, "expected 1360"),
    ("file_size", {"size": S.SEGMENT_SIZE + 8}, "expected 1360"),
    ("state", {"state": 7}, "unknown segment state"),
])
def test_layout_mismatch_fails_loudly(bus_name, field, kwargs, match):
    write_file(S.segment_path(bus_name), make_segment_bytes(sample_k=1, **kwargs))
    with pytest.raises(BusLayoutError, match=match):
        ShmReferenceSubscriber(bus_name)
    # a subscriber created before the incompatible segment appeared fails at the attach inside latest()
    os.unlink(S.segment_path(bus_name))
    sub = ShmReferenceSubscriber(bus_name)
    assert sub.latest() is None
    write_file(S.segment_path(bus_name), make_segment_bytes(sample_k=1, **kwargs))
    with pytest.raises(BusLayoutError, match=match):
        sub.latest()
    sub.close()
    assert inspect_segment(bus_name)["compatible"] is False


def test_leftover_init_files_of_a_dead_creator_are_removed(bus_name):
    dead = S.SHM_DIR / f".{bus_name}.{DEAD_PID}.deadbeef0000.init"
    live = S.SHM_DIR / f".{bus_name}.{os.getppid()}.deadbeef0001.init"    # its creator may still be creating it
    write_file(dead, bytes(S.SEGMENT_SIZE))
    write_file(live, bytes(S.SEGMENT_SIZE))
    with ShmReferencePublisher(bus_name):
        assert not dead.exists()
        assert live.exists()                                              # removed by the fixture


# ---- bounded retries -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("corruption", ["payload_byte", "head_odd", "head_tail_mismatch"])
def test_corrupted_latest_slot_raises_after_bounded_retries_and_recovers(bus_name, corruption):
    pub = ShmReferencePublisher(bus_name)
    pub.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    pub.publish(encoded_reference(2), t_host_s=encoded_t_host(2))
    sub = ShmReferenceSubscriber(bus_name)
    assert sub.latest().seq == 2
    raw = RawSegment(bus_name)
    base = raw.latest_slot_base()
    if corruption == "payload_byte":
        raw.m.f64[base + S.SLOT_PAYLOAD + 20] += 1.0        # no seq change: only the CRC can see it
    elif corruption == "head_odd":
        raw.u64[base + S.SLOT_HEAD] += 1
    else:
        raw.u64[base + S.SLOT_TAIL] += 2
    t0 = time.perf_counter()
    with pytest.raises(BusError, match="no consistent sample after"):
        sub.latest()
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0                                   # bounded (expected ~5 ms, loose for a shared CPU)
    info = sub.info()
    assert info["n_retries"] >= S.load_bus_config()["shm"]["read_max_attempts"]
    if corruption == "payload_byte":
        assert info["n_crc_mismatch"] >= 1
    raw.close()
    pub.publish(encoded_reference(3), t_host_s=encoded_t_host(3))   # goes to the other slot
    assert sub.latest().seq == 3
    pub.close()
    sub.close()


def test_writer_stalled_mid_write_does_not_block_readers(bus_name):
    """Latch property: a writer frozen half way through sample k+1 (GIL switch, preemption, SIGKILL) only touches the
    slot that pub_count does not point to, so readers keep getting sample k without a single retry."""
    pub = ShmReferencePublisher(bus_name)
    pub.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    sub = ShmReferenceSubscriber(bus_name)
    raw = RawSegment(bus_name)
    nxt = S.SLOT_BASE[1]                                    # sample 2 would go to slot 1
    raw.u64[nxt + S.SLOT_HEAD] = 3
    raw.u64[nxt + S.SLOT_TAIL] = 3
    raw.m.f64[nxt + S.SLOT_PAYLOAD:nxt + S.SLOT_TAIL] = 12345.0   # half-written garbage
    for _ in range(100):
        got = sub.latest()
        assert got.seq == 1 and check_encoded(got) is None
    assert sub.info()["n_retries"] == 0
    raw.close()
    pub.close()
    sub.close()


# ---- lapped reads and pub_count going backwards (review 2026-11-12) --------------------------------------------------
class _StaleFirstPubCount:
    """u64 view whose FIRST load of pub_count returns a stale value: a reader that loaded pub_count, was descheduled,
    and resumed after the writer had moved on. Every other load goes to the real segment."""

    def __init__(self, u, stale: int) -> None:
        self.u, self.stale = u, stale

    def __getitem__(self, i):
        if i == S.W_PUB_COUNT and self.stale is not None:
            v, self.stale = self.stale, None
            return v
        return self.u[i]


def test_lapped_reader_returns_only_announced_samples_and_never_goes_back(bus_name):
    """Deterministic replay of the interleaving found in review: (1) the reader loads pub_count = 2 and is
    descheduled; (2) the writer completes sample 3 (slot 0, pub_count = 3) and writes sample 4 into slot 1 up to
    head = tail = 8, then stalls before storing pub_count = 4; (3) the reader resumes on slot 1. The old reader
    accepted head 8 >= 2 * 2 and returned sample 4, and its next call returned the older sample 3."""
    pub = ShmReferencePublisher(bus_name)
    for k in (1, 2):
        pub.publish(encoded_reference(k), t_host_s=encoded_t_host(k))
    sub = ShmReferenceSubscriber(bus_name)
    assert sub.latest().seq == 2
    pub.publish(encoded_reference(3), t_host_s=encoded_t_host(3))                        # (2), first half
    raw = RawSegment(bus_name)
    lapping_write(raw.u64, raw.m.slots[1], S.SLOT_BASE[1], 4, None, announce=False)     # (2), sample 4 unannounced
    seg = sub._seg
    real = seg.m.u64
    seg.m.u64 = _StaleFirstPubCount(real, 2)                                             # (1)
    try:
        got = sub.latest()                                                               # (3)
    finally:
        seg.m.u64 = real
    assert got.seq == 3 and check_encoded(got) is None      # lapped -> pub_count reloaded -> announced sample 3
    info = sub.info()
    assert info["n_retries"] == 1 and info["n_seq_anomaly"] == 0 and info["n_backwards"] == 0
    assert sub.latest().seq == 3
    raw.u64[S.W_PUB_COUNT] = 4                                                           # sample 4 announced
    assert sub.latest().seq == 4 and check_encoded(sub.latest()) is None
    raw.close()
    pub.close()
    sub.close()


def test_pub_count_going_backwards_never_delivers_an_older_sample(bus_name, caplog):
    """A second writer (or corruption) sets pub_count back to a consistent older slot: not delivered, counted."""
    pub = ShmReferencePublisher(bus_name)
    for k in (1, 2, 3):
        pub.publish(encoded_reference(k), t_host_s=encoded_t_host(k))
    sub = ShmReferenceSubscriber(bus_name)
    assert sub.latest().seq == 3
    raw = RawSegment(bus_name)
    raw.u64[S.W_PUB_COUNT] = 2                     # slot 1 still holds a consistent sample 2
    with caplog.at_level(logging.WARNING, logger="g1_teleop.bus"):
        got = sub.latest()
    assert got.seq == 3 and sub.info()["n_backwards"] == 1
    assert any("went backwards" in r.getMessage() for r in caplog.records)
    raw.u64[S.W_PUB_COUNT] = 3
    raw.close()
    pub.publish(encoded_reference(4), t_host_s=encoded_t_host(4))
    assert sub.latest().seq == 4
    pub.close()
    sub.close()


# ---- re-attach after the name points to another inode ----------------------------------------------------------------
def test_subscriber_follows_a_new_segment_after_manual_removal(bus_name):
    path = S.segment_path(bus_name)
    write_file(path, make_segment_bytes(sample_k=1))       # crashed publisher's segment ...
    sub = ShmReferenceSubscriber(bus_name, reattach_check_period_s=0.05)
    assert sub.latest().seq == 1
    os.unlink(path)                                        # ... removed by hand (never marked superseded)
    pub = ShmReferencePublisher(bus_name)
    assert pub.replaced_stale_segment is None
    pub.publish(encoded_reference(2), t_host_s=encoded_t_host(2))
    t0 = time.perf_counter()
    got = sub.latest()
    while got.seq != 2 and time.perf_counter() - t0 < 5.0:
        time.sleep(0.01)
        got = sub.latest()
    assert got.seq == 2
    assert sub.info()["n_attach"] == 2
    pub.close()
    sub.close()


# ---- fork safety -----------------------------------------------------------------------------------------------------
def test_forked_child_cannot_publish_close_or_unlink(bus_name):
    path = S.segment_path(bus_name)
    pub = ShmReferencePublisher(bus_name)
    pub.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    ino = os.stat(path).st_ino
    pid = os.fork()
    if pid == 0:                                            # child: never return into pytest
        code = 1
        try:
            try:
                pub.publish(encoded_reference(2), t_host_s=encoded_t_host(2))
            except BusError:
                code = 0
            # close() runs the same guarded weakref.finalize callback that garbage collection or interpreter exit
            # would run in the child (other atexit handlers of the pytest process are deliberately not run here)
            pub.close()
            pub._finalizer()
        except BaseException:
            code = 2
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
    assert path.exists() and os.stat(path).st_ino == ino
    with pytest.raises(PublisherExistsError):              # lock still held by the parent
        ShmReferencePublisher(bus_name)
    pub.publish(encoded_reference(3), t_host_s=encoded_t_host(3))
    with ShmReferenceSubscriber(bus_name) as sub:
        assert sub.latest().seq == 3
    pub.close()


# ---- CPU guard -------------------------------------------------------------------------------------------------------
def test_cpu_guard_refuses_weakly_ordered_cpus_unless_accepted(bus_name, monkeypatch, caplog):
    monkeypatch.setattr(S.platform, "machine", lambda: "aarch64")
    for cls in (ShmReferencePublisher, ShmReferenceSubscriber):
        with pytest.raises(BusError, match="allow_weakly_ordered_cpu"):
            cls(bus_name)
    assert not S.segment_path(bus_name).exists() and not S.lock_path(bus_name).exists()   # refused up front
    cfg = S.load_bus_config()
    cfg["shm"]["allow_weakly_ordered_cpu"] = True
    monkeypatch.setattr(S, "_bus_config", lambda: cfg)
    with caplog.at_level(logging.WARNING, logger="g1_teleop.bus"):
        with ShmReferencePublisher(bus_name) as pub, ShmReferenceSubscriber(bus_name) as sub:
            pub.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
            assert sub.latest().seq == 1
    assert sum("not x86-64" in r.getMessage() for r in caplog.records) == 2


# ---- consumer freshness helper ---------------------------------------------------------------------------------------
def test_reference_is_fresh_is_nan_safe_and_rejects_future_stamps():
    ref = encoded_reference(1)
    assert reference_is_fresh(None) is False
    assert reference_is_fresh(ref, 0.1, now_s=10.0) is False           # unstamped (NaN): never fresh
    ref.t_host_publish_s = 10.0
    assert reference_is_fresh(ref, 0.1, now_s=10.05) is True
    assert reference_is_fresh(ref, 0.1, now_s=10.1000001) is False
    assert reference_is_fresh(ref, 0.1, now_s=9.9) is False             # stamped in another clock
    assert reference_is_fresh(ref, 0.1, now_s=9.9995) is True           # within future_tolerance_s (1 ms)
    assert reference_is_fresh(ref, now_s=10.09) is True                 # default threshold 0.1 s
    assert math.isclose(S.reference_age_s(ref, 10.25), 0.25)
