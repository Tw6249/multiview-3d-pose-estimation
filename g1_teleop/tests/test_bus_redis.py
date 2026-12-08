"""Redis adapter of the reference bus. redis-py is missing in both runtimes (rechecked 2026-11-12): the adapter is
exercised with an in-memory fake client whose two Lua scripts are emulated in Python (including the re-acquire branch
of LUA_PUBLISH; the Lua itself is NOT executed, no Lua interpreter is available either), and the real-server round
trip is skipped unless redis-py and a server on localhost exist."""
from __future__ import annotations

import logging
import math
import time
import uuid

import numpy as np
import pytest

from g1_teleop.bus import redis_bus as R
from g1_teleop.bus.interfaces import ReferencePublisher, ReferenceSubscriber
from g1_teleop.bus.shm_seqlock import BusError, BusLayoutError, PublisherExistsError, reference_is_fresh

from .conftest import has_module
from .test_bus_helpers import check_encoded, encoded_packed, encoded_reference, encoded_t_host


def _b(v) -> bytes:
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v)
    return str(v).encode("utf-8")


class FakeRedis:
    """The subset of redis-py the adapter uses (set nx/px, get, pttl, delete, eval of the adapter's two scripts)."""

    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}
        self.expiry: dict[str, float] = {}
        self.fail: BaseException | None = None

    def _check(self) -> None:
        if self.fail is not None:
            raise self.fail

    def _alive(self, key: str) -> bool:
        exp = self.expiry.get(key)
        if exp is not None and time.monotonic() >= exp:
            self.data.pop(key, None)
            self.expiry.pop(key, None)
        return key in self.data

    def set(self, key, value, nx=False, px=None):
        self._check()
        if nx and self._alive(key):
            return None
        self.data[key] = _b(value)
        self.expiry.pop(key, None)
        if px is not None:
            self.expiry[key] = time.monotonic() + int(px) / 1e3
        return True

    def get(self, key):
        self._check()
        return self.data[key] if self._alive(key) else None

    def pttl(self, key):
        self._check()
        if not self._alive(key):
            return -2
        exp = self.expiry.get(key)
        return -1 if exp is None else int(1e3 * (exp - time.monotonic()))

    def delete(self, *keys):
        self._check()
        n = 0
        for k in keys:
            if self._alive(k):
                n += 1
            self.data.pop(k, None)
            self.expiry.pop(k, None)
        return n

    def eval(self, script, numkeys, *args):
        self._check()
        keys, argv = args[:numkeys], args[numkeys:]
        if script == R.LUA_PUBLISH:
            owner, frame_key = keys
            token, lease_ms, frame = argv
            cur = self.get(owner)
            if cur == _b(token):                                   # still the owner: refresh, write
                self.expiry[owner] = time.monotonic() + int(lease_ms) / 1e3
                self.data[frame_key] = _b(frame)
                self.expiry.pop(frame_key, None)
                return 1
            if cur is None:                                        # lease expired, nobody took it: re-acquire, write
                self.set(owner, token, px=lease_ms)
                self.data[frame_key] = _b(frame)
                self.expiry.pop(frame_key, None)
                return 2
            return 0                                               # another publisher holds the key
        if script == R.LUA_RELEASE:
            owner, frame_key = keys
            (token,) = argv
            if self.get(owner) == _b(token):
                self.delete(frame_key, owner)
                return 1
            return 0
        raise NotImplementedError("FakeRedis only emulates the adapter's two scripts")


@pytest.fixture
def name():
    return f"g1t_test_r_{uuid.uuid4().hex[:10]}"


def test_missing_redis_gives_a_clear_import_error_only_when_a_client_is_needed(name):
    if has_module("redis"):
        pytest.skip("redis-py is installed in this runtime")
    # importing g1_teleop.bus.redis_bus (top of this file) worked without redis-py; building a client does not
    for cls in (R.RedisReferencePublisher, R.RedisReferenceSubscriber):
        with pytest.raises(ImportError, match="redis-py") as ei:
            cls(name)
        assert "shared-memory bus" in str(ei.value)


def test_round_trip_none_before_first_publish_and_overwrite(name):
    client = FakeRedis()
    sub = R.RedisReferenceSubscriber(name, client=client)
    assert sub.latest() is None
    pub = R.RedisReferencePublisher(name, client=client)
    assert isinstance(pub, ReferencePublisher) and isinstance(sub, ReferenceSubscriber)
    assert sub.latest() is None
    for k in (1, 2, 3):
        stamped = pub.publish(encoded_reference(k), t_host_s=encoded_t_host(k))
        assert check_encoded(stamped) is None
    got = sub.latest()
    assert got.seq == 3 and check_encoded(got) is None
    got.joint_pos_rad[:] = 0.0
    assert check_encoded(sub.latest()) is None                # independent copies
    assert sub.last_publisher_pid is not None
    ref = encoded_reference(4)
    s = pub.publish(ref)                                       # real host stamp
    assert math.isnan(ref.t_host_publish_s) and math.isfinite(s.t_host_publish_s)
    assert sub.latest().t_host_publish_s == s.t_host_publish_s
    assert reference_is_fresh(sub.latest(), 1.0)
    pub.close()
    assert client.get(pub.key) is None and client.get(pub.owner_key) is None
    assert sub.latest().seq == 4                              # cached after the publisher left
    with pytest.raises(BusError):
        pub.publish(encoded_reference(5))


def test_invalid_reference_or_stamp_is_rejected(name):
    client = FakeRedis()
    pub = R.RedisReferencePublisher(name, client=client)
    bad = encoded_reference(1)
    bad.root_pos_m[0] = np.inf
    with pytest.raises(ValueError):
        pub.publish(bad)
    with pytest.raises(ValueError):
        pub.publish(encoded_reference(1), t_host_s=math.nan)
    assert client.get(pub.key) is None
    pub.close()


def test_second_publisher_refused_then_allowed_after_close(name):
    client = FakeRedis()
    first = R.RedisReferencePublisher(name, client=client)
    with pytest.raises(PublisherExistsError) as ei:
        R.RedisReferencePublisher(name, client=client)
    assert first.token in str(ei.value) and ei.value.holder_pid is not None
    first.close()
    second = R.RedisReferencePublisher(name, client=client)
    second.close()


def test_lost_lease_is_detected_instead_of_overwriting(name):
    client = FakeRedis()
    old = R.RedisReferencePublisher(name, client=client, owner_lease_s=0.05)
    old.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    time.sleep(0.1)                                            # lease expires: old publisher stalled
    new = R.RedisReferencePublisher(name, client=client)
    new.publish(encoded_reference(2), t_host_s=encoded_t_host(2))
    with pytest.raises(BusError, match="no longer owns"):
        old.publish(encoded_reference(3), t_host_s=encoded_t_host(3))
    assert old.lost is not None and old.info()["lost"] == old.lost
    sub = R.RedisReferenceSubscriber(name, client=client)
    assert sub.latest().seq == 2
    new.close()
    # lost is permanent: the old publisher never takes the bus back, even once the key is free (no flip-flop)
    with pytest.raises(BusError, match="no longer owns"):
        old.publish(encoded_reference(4), t_host_s=encoded_t_host(4))
    assert client.get(old.owner_key) is None and client.get(old.key) is None
    old.close()                                                # must not touch anything it does not own


def test_silent_publisher_reacquires_an_expired_lease_nobody_took(name, caplog):
    """Review 2026-11-12: a publisher silent for longer than its lease (waiting for PTP, loading models, tracking
    lost) used to fail on every later publish although no other publisher existed."""
    client = FakeRedis()
    pub = R.RedisReferencePublisher(name, client=client, owner_lease_s=30.0)
    client.expiry[pub.owner_key] = time.monotonic() - 1e-3    # silent past its lease (emulated); nobody else around
    assert client.get(pub.owner_key) is None
    with caplog.at_level(logging.WARNING, logger="g1_teleop.bus"):
        stamped = pub.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    assert check_encoded(stamped) is None
    assert pub.lost is None and pub.info()["n_lease_reacquired"] == 1
    assert any("re-acquired" in r.getMessage() for r in caplog.records)
    assert client.get(pub.owner_key) == pub.token.encode()     # owner again, with a fresh lease
    sub = R.RedisReferenceSubscriber(name, client=client)
    assert sub.latest().seq == 1
    with pytest.raises(PublisherExistsError):                  # the re-acquired lease keeps a second publisher out
        R.RedisReferencePublisher(name, client=client)
    pub.publish(encoded_reference(2), t_host_s=encoded_t_host(2))
    assert pub.info()["n_lease_reacquired"] == 1 and sub.latest().seq == 2   # normal refresh, no re-acquire
    pub.close()
    assert client.get(pub.owner_key) is None and client.get(pub.key) is None


def test_unexpected_publish_script_reply_is_a_bus_error(name):
    client = FakeRedis()
    pub = R.RedisReferencePublisher(name, client=client)
    client.eval = lambda *a, **k: b"OK"                        # e.g. a proxy that does not run Lua
    with pytest.raises(BusError, match="unexpected reply"):
        pub.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    assert pub.info()["pub_count"] == 0 and pub.lost is None


def test_frame_checks(name):
    client = FakeRedis()
    sub = R.RedisReferenceSubscriber(name, client=client)
    key = sub.key
    good = R.encode_frame(encoded_packed(1))
    client.set(key, good)
    assert sub.latest().seq == 1
    cases = {
        "magic": (b"NOTOURS!" + good[8:], BusLayoutError),
        "layout": (good[:8] + (2).to_bytes(4, "little") + good[12:], BusLayoutError),
        "short": (good[:20], BusLayoutError),
        "truncated_payload": (good[:-8], BusLayoutError),
        "crc": (good[:-1] + bytes([good[-1] ^ 0x01]), BusError),
        "str_value": (good.decode("latin-1"), BusLayoutError),
    }
    for label, (frame, exc) in cases.items():
        client.data[key] = frame                                   # "str_value" simulates decode_responses=True
        with pytest.raises(exc):
            sub.latest()
    p = encoded_packed(2)
    p[4] = 42.0                                                    # status code 42 does not exist
    client.data[key] = R.encode_frame(p)
    with pytest.raises(BusLayoutError, match="undecodable"):
        sub.latest()
    q = encoded_packed(3)
    q[3] = math.nan                                                # unstamped sample on the wire
    client.data[key] = R.encode_frame(q)
    with pytest.raises(BusError, match="t_host_publish_s"):
        sub.latest()


def test_frames_from_another_boot_are_refused_or_read_without_a_usable_stamp(name):
    client = FakeRedis()
    other_boot = bytes(range(16))
    assert other_boot != R.host_boot_id()
    strict = R.RedisReferenceSubscriber(name, client=client)
    client.set(strict.key, R.encode_frame(encoded_packed(1), boot_id=other_boot))
    with pytest.raises(BusError, match="another boot"):
        strict.latest()
    loose = R.RedisReferenceSubscriber(name, client=client, allow_cross_host=True)
    got = loose.latest()
    assert got.seq == 1 and math.isnan(got.t_host_publish_s)
    assert reference_is_fresh(got, 1e9) is False                  # unknown time is never fresh


def test_client_errors_become_bus_errors(name):
    client = FakeRedis()
    pub = R.RedisReferencePublisher(name, client=client)
    sub = R.RedisReferenceSubscriber(name, client=client)
    client.fail = ConnectionError("server gone")
    with pytest.raises(BusError, match="publish failed"):
        pub.publish(encoded_reference(1))
    with pytest.raises(BusError, match="read failed"):
        sub.latest()
    with pytest.raises(BusError):
        R.RedisReferencePublisher(name + "x", client=client)
    client.fail = None
    pub.close()


def test_real_redis_round_trip(name):
    redis = pytest.importorskip("redis")
    client = redis.Redis(host="127.0.0.1", port=6379, socket_timeout=0.2, socket_connect_timeout=0.2)
    try:
        client.ping()
    except redis.exceptions.RedisError as e:
        pytest.skip(f"no Redis server on 127.0.0.1:6379 ({e})")
    pub = R.RedisReferencePublisher(name, client=client)
    try:
        sub = R.RedisReferenceSubscriber(name, client=client)
        assert sub.latest() is None
        pub.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
        assert check_encoded(sub.latest()) is None
        with pytest.raises(PublisherExistsError):
            R.RedisReferencePublisher(name, client=client)
    finally:
        pub.close()
