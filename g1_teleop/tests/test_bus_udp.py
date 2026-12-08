"""Tests for g1_teleop.bus.udp_bus and g1_teleop.bus.endpoint (cross-host Wi-Fi / LAN UDP reference bus)."""
from __future__ import annotations

from collections import deque
import math
import time
import uuid

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.bus.endpoint import (
    is_udp_bus_spec,
    open_reference_publisher,
    open_reference_subscriber,
    parse_bus_spec,
)
from g1_teleop.bus.interfaces import ReferencePublisher, ReferenceSubscriber
from g1_teleop.bus.shm_seqlock import BusError, BusLayoutError
from g1_teleop.bus.udp_bus import (
    UDP_FRAME_SIZE,
    UdpReferencePublisher,
    UdpReferenceSubscriber,
    bus_id_bytes,
    decode_udp_frame,
    encode_udp_frame,
)
from g1_teleop.config import load_config
from g1_teleop.contracts import conventions as cv
from g1_teleop.contracts.messages import N_JOINTS, RobotReference, RobotState, pack_reference
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.wbc_deploy.controller import G1Controller

from .test_bus_helpers import check_encoded, encoded_reference, encoded_t_host


class _FakeUdpLink:
    """Deterministic in-memory UDP datagram queue between publishers and a subscriber."""

    def __init__(self) -> None:
        self.queue: deque[tuple[bytes, tuple[str, int]]] = deque()

    def make_sender(self, src_ip: str = "192.168.1.10", src_port: int = 50000):
        link = self

        class _Sender:
            def sendto(self, data: bytes, _addr: tuple[str, int]) -> int:
                link.queue.append((bytes(data), (src_ip, src_port)))
                return len(data)

            def close(self) -> None:
                pass

        return _Sender()

    def recvfrom(self, _bufsize: int) -> tuple[bytes, tuple[str, int]]:
        if not self.queue:
            raise BlockingIOError("empty")
        return self.queue.popleft()

    def close(self) -> None:
        pass


class _DummyPolicy:
    name = "dummy_udp_test"
    control_dt_s = 0.02

    def __init__(self, spec) -> None:
        self.kp = np.full(N_JOINTS, 60.0)
        self.kd = np.full(N_JOINTS, 2.0)
        self.default_q = spec.default_stance.copy()

    def reset(self) -> None:
        pass

    def step(self, _state: RobotState, reference: RobotReference) -> np.ndarray:
        return reference.joint_pos_rad.copy()


def test_wire_encode_decode_and_corruption_guards():
    ref = encoded_reference(7)
    packed = pack_reference(ref)
    packed[3] = 123.456
    bid = bus_id_bytes("g1_teleop_reference")
    epoch = uuid.uuid4().bytes

    frame = encode_udp_frame(packed, bus_id=bid, tx_seq=42, sender_epoch=epoch)
    assert len(frame) == UDP_FRAME_SIZE == 680

    got_packed, tx_seq, got_epoch, got_bid = decode_udp_frame(frame, expected_bus_id=bid)
    assert tx_seq == 42 and got_epoch == epoch and got_bid == bid
    assert np.array_equal(got_packed, packed)

    # Wrong bus_id rejected with BusLayoutError
    with pytest.raises(BusLayoutError, match="bus_id"):
        decode_udp_frame(frame, expected_bus_id=bus_id_bytes("other_bus"))

    # Wrong magic / truncated size rejected with BusLayoutError
    with pytest.raises(BusLayoutError, match="magic"):
        decode_udp_frame(b"BADMAGIC" + frame[8:])
    with pytest.raises(BusLayoutError, match="size"):
        decode_udp_frame(frame[:-1])

    # Payload bit flip rejected by CRC-32 with BusError
    bad_crc = bytearray(frame)
    bad_crc[-1] ^= 0x01
    with pytest.raises(BusError, match="CRC-32"):
        decode_udp_frame(bytes(bad_crc), expected_bus_id=bid)


def test_subscriber_drops_corrupt_duplicate_and_out_of_order_without_raising():
    link = _FakeUdpLink()
    rx_clock = [100.0]
    pub = UdpReferencePublisher("udp_test", host="127.0.0.1", port=28765, sock=link.make_sender())
    sub = UdpReferenceSubscriber(
        "udp_test", port=28765, time_mode="same_host", background_rx=False, sock=link, now_fn=lambda: rx_clock[0]
    )
    assert isinstance(pub, ReferencePublisher) and isinstance(sub, ReferenceSubscriber)
    assert sub.latest() is None

    # Inject garbage, wrong-bus, and bad-CRC packets before and between valid packets
    link.queue.append((b"not_a_g1_frame", ("10.0.0.2", 1111)))
    other_pub = UdpReferencePublisher("other_bus", host="127.0.0.1", port=28765, sock=link.make_sender())
    other_pub.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    assert sub.latest() is None

    pub.publish(encoded_reference(1), t_host_s=encoded_t_host(1))
    pkt1 = link.queue[-1][0]
    corrupted = bytearray(pkt1)
    corrupted[-4] ^= 0xFF
    link.queue.append((bytes(corrupted), ("10.0.0.1", 50000)))

    got1 = sub.latest()
    assert got1 is not None and check_encoded(got1) is None

    # Mutating returned copy never aliases subscriber buffer
    got1.joint_pos_rad[:] = -999.0
    assert check_encoded(sub.latest()) is None

    # Send seq 2, 3, 4, then drop 2 (simulate gap), reorder 4 before 3, and duplicate 4
    pub.publish(encoded_reference(2), t_host_s=encoded_t_host(2))
    _pkt2, _ = link.queue.pop()  # lost in transit!
    pub.publish(encoded_reference(3), t_host_s=encoded_t_host(3))
    pkt3, _ = link.queue.pop()
    pub.publish(encoded_reference(4), t_host_s=encoded_t_host(4))
    pkt4, _ = link.queue.pop()

    # Deliver pkt4 first, then duplicate pkt4, then late out-of-order pkt3
    link.queue.append((pkt4, ("10.0.0.1", 50000)))
    link.queue.append((pkt4, ("10.0.0.1", 50000)))
    link.queue.append((pkt3, ("10.0.0.1", 50000)))

    got4 = sub.latest()
    assert got4 is not None and got4.seq == 4 and check_encoded(got4) is None

    st = sub.stats()
    assert st["bad_layout"] == 1
    assert st["wrong_bus"] == 1
    assert st["crc_bad"] == 1
    assert st["packets_accepted"] == 2  # tx_seq 1 and tx_seq 4
    assert st["seq_gaps"] == 1 and st["missing_packets"] == 2  # tx_seq 2 and 3 missed before 4
    assert st["duplicates"] == 1
    assert st["out_of_order"] == 1


def test_cross_host_clock_mapper_preserves_spacing_and_exposes_wifi_stalls_to_controller():
    """Verify cross-host clock offset + 80 ppm drift + jitter works seamlessly with G1Controller watchdogs."""
    link = _FakeUdpLink()
    rx_now = [1000.0]
    pub = UdpReferencePublisher("wifi_bus", host="192.168.123.161", port=28765, sock=link.make_sender())
    sub = UdpReferenceSubscriber(
        "wifi_bus", port=28765, time_mode="clock_mapper", background_rx=False, sock=link, now_fn=lambda: rx_now[0]
    )

    spec = load_robot_spec()
    ctrl_cfg = load_config("wbc_controller")
    ctrl_cfg = dict(ctrl_cfg)
    ctrl_cfg["startup"] = {**ctrl_cfg["startup"], "check_ramp_self_collision": False, "ramp_to_stance_s": 0.02, "gain_ramp_s": 0.02}
    ctrl = G1Controller(_DummyPolicy(spec), stage="dry_run", control="policy", cfg=ctrl_cfg, spec=spec, t_start_s=999.0, mode_machine_expected=5)
    for i in range(20):
        ts = 999.0 + 0.002 * (i + 1)
        ctrl.command_tick(
            RobotState(t_rx_s=ts, q=spec.default_stance.copy(), dq=np.zeros(N_JOINTS),
                       quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), gyro_body=np.zeros(3), mode_machine=5),
            ts,
        )

    rng = np.random.default_rng(42)
    tx_origin = 550_000.0      # completely different host monotonic clock (+549,000 s ahead!)
    drift = 1.0 + 80e-6        # +80 ppm crystal skew
    d_min = 0.003              # 3 ms minimum Wi-Fi one-way air time

    mapped_stamps: list[float] = []
    # Stream 360 frames at 30 Hz (12.0 s) with 0..4 ms random Wi-Fi jitter
    for k in range(360):
        dt_true = k / 30.0
        t_tx = tx_origin + dt_true
        jitter = float(rng.uniform(0.0, 0.004))
        t_rx = 1000.0 + drift * dt_true + d_min + jitter
        rx_now[0] = t_rx
        ref_in = RobotReference(
            seq=k, t_capture_s=20_000.0 + dt_true, t_host_publish_s=math.nan,
            root_pos_m=np.array([0.0, 0.0, 0.78]),
            root_quat_wxyz=cv.quat_wxyz_from_rotation(Rotation.identity()),
            joint_pos_rad=spec.default_stance.copy(),
            root_lin_vel_m_s=np.zeros(3), root_ang_vel_rad_s=np.zeros(3), joint_vel_rad_s=np.zeros(N_JOINTS),
            status="tracking", source="gmr",
        )
        pub.publish(ref_in, t_host_s=t_tx)
        got = sub.latest()
        assert got is not None
        assert got.t_host_publish_s <= t_rx  # NEVER in the future!
        mapped_stamps.append(got.t_host_publish_s)

        t_tick = t_rx + 0.002
        st = RobotState(t_rx_s=t_tick, q=spec.default_stance.copy(), dq=np.zeros(N_JOINTS),
                        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), gyro_body=np.zeros(3), mode_machine=5)
        diag = ctrl.policy_tick(st, got, t_tick)
        assert diag["ref_valid"] is True, f"frame {k} unexpectedly invalid: {diag}"

    # After slope convergence (last 60 frames), mapped inter-frame dt tracks true ~33.33 ms within < 1 ms
    dts_ms = 1e3 * np.diff(mapped_stamps[-60:])
    assert float(np.max(np.abs(dts_ms - 1000.0 / 30.0))) < 1.0
    cstats = sub.stats()["clock"]
    assert cstats["slope_estimated"] is True
    assert abs(cstats["drift_ppm"] - 80.0) < 30.0

    # Now inject a 135 ms Wi-Fi CSMA / retransmission stall (> reference_stale_ms = 100 ms):
    # G1Controller MUST reject it as 'stale' instead of accepting delayed data as fresh!
    dt_true = 360 / 30.0
    t_tx_late = tx_origin + dt_true
    t_rx_late = 1000.0 + drift * dt_true + d_min + 0.135
    rx_now[0] = t_rx_late
    pub.publish(ref_in, t_host_s=t_tx_late)
    got_late = sub.latest()
    assert got_late is not None
    t_tick_late = t_rx_late + 0.001
    st_late = RobotState(t_rx_s=t_tick_late, q=spec.default_stance.copy(), dq=np.zeros(N_JOINTS),
                         quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), gyro_body=np.zeros(3), mode_machine=5)
    diag_late = ctrl.policy_tick(st_late, got_late, t_tick_late)
    assert diag_late["ref_valid"] is False
    assert diag_late["ref_invalid"] == "stale"


def test_competing_publisher_lockout_and_recovery():
    link = _FakeUdpLink()
    rx_now = [10.0]
    pub_a = UdpReferencePublisher("shared_udp", host="127.0.0.1", port=28765, sock=link.make_sender("10.0.0.1", 40001))
    pub_b = UdpReferencePublisher("shared_udp", host="127.0.0.1", port=28765, sock=link.make_sender("10.0.0.2", 40002))
    sub = UdpReferenceSubscriber(
        "shared_udp", port=28765, owner_lease_s=1.0, time_mode="same_host",
        background_rx=False, sock=link, now_fn=lambda: rx_now[0],
    )

    pub_a.publish(encoded_reference(1), t_host_s=10.0)
    assert sub.latest().seq == 1

    # Second publisher transmits 0.2 s later (< owner_lease_s = 1.0 s) -> immediate lockout (returns None)
    rx_now[0] = 10.2
    pub_b.publish(encoded_reference(99), t_host_s=10.2)
    assert sub.latest() is None
    assert sub.stats()["in_conflict"] is True
    assert sub.stats()["competing_packets"] == 1

    # Even if A sends at 10.5 s while B's lease hasn't expired, lockout stays active
    rx_now[0] = 10.5
    pub_a.publish(encoded_reference(2), t_host_s=10.5)
    assert sub.latest() is None

    # B stops; at t = 11.3 s (> 10.2 + 1.0 s), B's lease expires -> A recovers cleanly!
    rx_now[0] = 11.3
    pub_a.publish(encoded_reference(3), t_host_s=11.3)
    rec = sub.latest()
    assert rec is not None and rec.seq == 3
    assert sub.stats()["in_conflict"] is False

    # Now A stops for > 1.0 s; B starts at t = 13.0 s -> clean epoch switch (no conflict)
    rx_now[0] = 13.0
    pub_b.publish(encoded_reference(100), t_host_s=13.0)
    rec_b = sub.latest()
    assert rec_b is not None and rec_b.seq == 100
    assert sub.stats()["epoch_switches"] == 1


def test_live_loopback_udp_socket_and_endpoint_uri_parser():
    assert is_udp_bus_spec("udp://192.168.123.161:28765") is True
    assert is_udp_bus_spec("g1_teleop_reference") is False
    assert parse_bus_spec("none").kind == "none"
    assert parse_bus_spec("default").kind == "shm"
    assert parse_bus_spec("my_shm_bus").name == "my_shm_bus"

    ep_sub = parse_bus_spec("udp://:29001/wifi_ref?time_mode=arrival", role="subscriber")
    assert (ep_sub.kind, ep_sub.host, ep_sub.port, ep_sub.name, ep_sub.time_mode) == (
        "udp", "0.0.0.0", 29001, "wifi_ref", "arrival"
    )
    with pytest.raises(ValueError, match="destination host"):
        parse_bus_spec("udp://:29001/wifi_ref", role="publisher")

    # Ephemeral port live OS socket round-trip with background receiver thread
    with open_reference_subscriber("udp://127.0.0.1:0/live_udp_test") as sub:
        assert isinstance(sub, UdpReferenceSubscriber)
        pub_uri = f"udp://127.0.0.1:{sub.port}/live_udp_test"
        with open_reference_publisher(pub_uri) as pub:
            assert isinstance(pub, UdpReferencePublisher)
            for k in range(1, 6):
                pub.publish(encoded_reference(k))
                time.sleep(0.005)
            deadline = time.perf_counter() + 1.0
            got = None
            while time.perf_counter() < deadline:
                got = sub.latest()
                if got is not None and got.seq == 5:
                    break
                time.sleep(0.005)
            assert got is not None and got.seq == 5
            assert check_encoded(got, check_t_host=False) is None
