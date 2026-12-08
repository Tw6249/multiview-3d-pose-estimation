"""Tests for Roban S17 Option A bridge: 21-DoF shm payload, HEFT wire translator, VisionProcess stream, and CycloneDDS.

Pure-NumPy contract, bus, translator, and VisionProcess tests run in BOTH runtimes (Py3.11 and Py3.10).
Real CycloneDDS 0.10.2 wire loopback + MuJoCo closed-loop tests run in the robot runtime (Py3.10 with cyclonedds).
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import pytest

from g1_teleop.assets import AssetMissing, asset_path
from g1_teleop.bus.heft_dds import (
    HEFT_SCHEMA_VERSION,
    ROBAN_S17_ROBOT_VERSION,
    HeftDdsPublisher,
    HeftDdsSubscriber,
    HeftReferenceTranslator,
    build_cyclonedds_uri,
)
from g1_teleop.bus.shm_seqlock import BusLayoutError, ShmReferencePublisher, ShmReferenceSubscriber
from g1_teleop.contracts.messages import N_JOINTS, RobotReference
from g1_teleop.contracts.roban import (
    HEFT_JOINT_DIRECTION,
    N_ROBAN_JOINTS,
    ROBAN_REFERENCE_PACKED_SIZE,
    heft_q_to_roban_sdk,
    pack_roban_reference,
    roban_reference_to_heft_q_qd,
    unpack_roban_reference,
)
from g1_teleop.retargeting.heft_csv import export_heft_deploy_csv, load_heft_deploy_csv


def _sample_roban_ref(
    seq: int = 1,
    *,
    t_capture_s: float = 0.02,
    t_host_publish_s: float = 10.0,
    status: str = "tracking",
    source: str = "keypoint_ik",
) -> RobotReference:
    q = np.linspace(-0.3, 0.3, N_ROBAN_JOINTS, dtype=np.float64)
    dq = np.linspace(-0.1, 0.1, N_ROBAN_JOINTS, dtype=np.float64)
    q_wxyz = np.array([math.cos(0.2), 0.0, 0.0, math.sin(0.2)], dtype=np.float64)
    return RobotReference(
        seq=seq,
        t_capture_s=t_capture_s,
        t_host_publish_s=t_host_publish_s,
        root_pos_m=np.array([0.1, -0.2, 0.75], dtype=np.float64),
        root_quat_wxyz=q_wxyz,
        joint_pos_rad=q,
        root_lin_vel_m_s=np.zeros(3, dtype=np.float64),
        root_ang_vel_rad_s=np.zeros(3, dtype=np.float64),
        joint_vel_rad_s=dq,
        status=status,
        source=source,
    )


def test_roban_pack_unpack_and_heft_mapping_matches_csv(tmp_path):
    ref = _sample_roban_ref(seq=7, t_capture_s=1.25, t_host_publish_s=42.5)
    packed = pack_roban_reference(ref)
    assert packed.shape == (ROBAN_REFERENCE_PACKED_SIZE,)
    back = unpack_roban_reference(packed)
    assert back.seq == ref.seq and back.status == ref.status and back.source == ref.source
    assert np.allclose(back.joint_pos_rad, ref.joint_pos_rad)
    assert np.allclose(back.joint_vel_rad_s, ref.joint_vel_rad_s)
    assert np.allclose(back.root_quat_wxyz, ref.root_quat_wxyz)

    # Wrong DoF (29-DoF G1) must fail closed
    g1_ref = RobotReference(
        seq=1, t_capture_s=0.0, t_host_publish_s=1.0,
        root_pos_m=np.array([0.0, 0.0, 0.78]), root_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        joint_pos_rad=np.zeros(N_JOINTS), root_lin_vel_m_s=np.zeros(3),
        root_ang_vel_rad_s=np.zeros(3), joint_vel_rad_s=np.zeros(N_JOINTS),
        status="tracking", source="gmr",
    )
    with pytest.raises(ValueError):
        pack_roban_reference(g1_ref)

    # HEFT mapping matches heft_csv export/load and flips waist_yaw_joint (-1.0)
    q_heft, qd_heft = roban_reference_to_heft_q_qd(ref)
    assert q_heft.shape == (21,) and qd_heft.shape == (21,)
    # In ROBAN_21 SDK order, index 12 is waist_yaw_joint -> HEFT index 0 with sign -1.0
    assert q_heft[0] == pytest.approx(-ref.joint_pos_rad[12])
    assert qd_heft[0] == pytest.approx(-ref.joint_vel_rad_s[12])
    assert HEFT_JOINT_DIRECTION[0] == -1.0
    assert np.allclose(heft_q_to_roban_sdk(q_heft), ref.joint_pos_rad)

    csv_path = tmp_path / "one.csv"
    export_heft_deploy_csv(csv_path, ref.to_q()[None, :], ref.to_dq()[None, :])
    raw_row = np.loadtxt(csv_path, delimiter="\t", skiprows=1, ndmin=2)[0]
    assert np.allclose(raw_row[7:28], q_heft, atol=1e-12)
    assert np.allclose(raw_row[28:49], qd_heft, atol=1e-12)
    q_re, dq_re = load_heft_deploy_csv(csv_path)
    assert np.allclose(q_re[0], ref.to_q(), atol=1e-12)
    assert np.allclose(dq_re[0], ref.to_dq(), atol=1e-12)


def test_roban_shm_bus_round_trip_and_layout_isolation(tmp_path):
    bus_name = f"t_roban_{os.getpid()}"
    ref = _sample_roban_ref(seq=11, t_capture_s=2.0)
    with ShmReferencePublisher(bus_name, shm_dir=tmp_path, payload="roban_s17") as pub:
        stamped = pub.publish(ref, t_host_s=100.0)
        with ShmReferenceSubscriber(bus_name, shm_dir=tmp_path, payload="roban_s17") as sub:
            got = sub.latest()
            assert got is not None and got.n_joints == 21
            assert got.seq == 11 and got.t_host_publish_s == pytest.approx(100.0)
            assert np.allclose(got.joint_pos_rad, stamped.joint_pos_rad)
        # Default 29-DoF G1 subscriber must refuse a roban_s17 segment loudly
        with pytest.raises(BusLayoutError, match="payload 'roban_s17'"):
            ShmReferenceSubscriber(bus_name, shm_dir=tmp_path, payload="robot")


def test_heft_reference_translator_safety_and_epochs():
    tr = HeftReferenceTranslator(max_age_s=0.1, future_tolerance_s=0.005)
    assert "enp8s0" in build_cyclonedds_uri("enp8s0")
    with pytest.raises(ValueError):
        build_cyclonedds_uri("")
    with pytest.raises(ValueError):
        build_cyclonedds_uri('eth0"')

    # 1. No reference -> invalid, uncalibrated
    f0 = tr.translate(None, now_host_s=10.0)
    assert f0.valid is False and f0.calibrated is False and f0.seq == 1 and f0.calibration_epoch == 0

    # 2. Calibrating reference -> invalid, uncalibrated
    f1 = tr.translate(_sample_roban_ref(seq=1, t_host_publish_s=10.0, status="calibrating"), now_host_s=10.01)
    assert f1.valid is False and f1.calibrated is False and f1.seq == 2 and f1.calibration_epoch == 0

    # 3. First tracking frame -> valid, calibrated, epoch=1
    r_ok = _sample_roban_ref(seq=2, t_capture_s=5.0, t_host_publish_s=10.02, status="tracking")
    f2 = tr.translate(r_ok, now_host_s=10.05)
    assert f2.valid is True and f2.calibrated is True and f2.seq == 3 and f2.calibration_epoch == 1
    assert f2.schema_version == HEFT_SCHEMA_VERSION and f2.robot_version == ROBAN_S17_ROBOT_VERSION
    assert f2.capture_timestamp_ms == 5000
    assert f2.q[0] == pytest.approx(-r_ok.joint_pos_rad[12])
    back_sdk = f2.to_roban_sdk_reference()
    assert np.allclose(back_sdk.joint_pos_rad, r_ok.joint_pos_rad)

    # 4. Stale reference (> 100 ms) -> fail-closed invalid with zero velocity
    f3 = tr.translate(r_ok, now_host_s=10.25)
    assert f3.valid is False and f3.seq == 4 and np.all(f3.qd == 0.0)

    # 5. Re-calibration -> epoch bumps to 2 once tracking resumes
    f4 = tr.translate(_sample_roban_ref(seq=3, t_host_publish_s=10.30, status="calibrating"), now_host_s=10.31)
    assert f4.valid is False and f4.calibrated is False
    f5 = tr.translate(_sample_roban_ref(seq=4, t_host_publish_s=10.35, status="tracking"), now_host_s=10.36)
    assert f5.valid is True and f5.calibration_epoch == 2

    # 6. Restarted publisher (t_host_publish_s moves backwards) -> epoch bumps to 3
    f6 = tr.translate(_sample_roban_ref(seq=1, t_host_publish_s=1.00, status="tracking"), now_host_s=1.01)
    assert f6.valid is True and f6.calibration_epoch == 3 and f6.seq == 7

    # 7. Explicit shutdown stop frame -> valid=False, monotonic seq
    f_stop = tr.make_invalid_frame(reason="shutdown")
    assert f_stop.valid is False and f_stop.seq == 8


def test_vision_process_roban_only_stream(tmp_path):
    pytest.importorskip("mink")
    pytest.importorskip("mujoco")
    try:
        asset_path("roban_s17_mjcf_scene_rl")
    except AssetMissing as exc:
        pytest.skip(str(exc))

    from g1_teleop.runtime.sources import SyntheticKeypointBackend, SyntheticHumanSource
    from g1_teleop.runtime.vision_process import VisionProcess, load_vision_config

    bus_name = f"t_vp_roban_{os.getpid()}"
    cfg = load_vision_config()
    cfg["roban_stream"] = {"enabled": True, "roban_only": True, "bus_name": bus_name}
    src = SyntheticHumanSource(35)
    backend = SyntheticKeypointBackend(src.truth)
    pub = ShmReferencePublisher(bus_name, shm_dir=tmp_path, payload="roban_s17")
    sub = ShmReferenceSubscriber(bus_name, shm_dir=tmp_path, payload="roban_s17")
    try:
        with VisionProcess(src, backend, publisher="default", cfg=cfg, roban_publisher=pub) as vp:
            summary = vp.run(35)
            assert vp.publisher is None and vp.roban is not None and vp.roban_only is True
            assert summary["process"]["roban_stream"]["roban_only"] is True
            got_live = sub.latest()
            assert got_live is not None and got_live.n_joints == 21
            assert got_live.source == "synthetic"
        # After VisionProcess.close(), if last frame was trackable it must have sent a final HOLD
        got_after = sub.latest()
        assert got_after is not None and not got_after.is_trackable
    finally:
        sub.close()
        pub.close()


def test_cyclonedds_heft_wire_loopback_and_mujoco_standing():
    pytest.importorskip("cyclonedds")
    try:
        asset_path("heft_roban_s17_10w_onnx")
        asset_path("roban_s17_mjcf_scene_rl")
        csv_path = asset_path("heft_roban_s17_stand_csv")
    except AssetMissing as exc:
        pytest.skip(str(exc))

    from g1_teleop.contracts.conventions import tilt_rad_from_quat_wxyz
    from g1_teleop.retargeting.heft_csv import load_heft_deploy_references
    from g1_teleop.wbc_deploy.policies.heft import HeftPolicy
    from g1_teleop.wbc_deploy.roban_sim import RobanPhysicsPlant

    domain_id = 78
    topic = f"/rt/pico/heft_ref_test_{os.getpid()}"
    refs = load_heft_deploy_references(csv_path, dt_s=0.02)[:100]  # 2.0 s stand
    tr = HeftReferenceTranslator()
    pol = HeftPolicy(preview_s=0.16)
    plant = RobanPhysicsPlant(cfg=pol.config, spec=pol.spec)
    pol.reset()
    plant.reset()
    substeps = int(round(pol.control_dt_s / plant.dt))

    with HeftDdsPublisher(domain_id=domain_id, topic=topic) as pub, HeftDdsSubscriber(domain_id=domain_id, topic=topic) as sub:
        time.sleep(0.15)
        for k, ref in enumerate(refs):
            wire_out = tr.translate(ref, now_host_s=100.0 + k * 0.02, check_freshness=False)
            pub.write(wire_out)
            wire_in = None
            for _ in range(50):
                got = sub.take(16)
                if got:
                    wire_in = got[-1]
                    break
                time.sleep(0.002)
            assert wire_in is not None, f"DDS loopback timeout at frame {k}"
            assert wire_in.seq == wire_out.seq
            assert wire_in.robot_version == ROBAN_S17_ROBOT_VERSION
            assert np.allclose(wire_in.q, wire_out.q, atol=1e-12)
            assert np.allclose(wire_in.root_quat, wire_out.root_quat, atol=1e-12)

            st = plant.read_state(k * pol.control_dt_s)
            tgt = pol.step(st, wire_in.to_roban_sdk_reference())
            plant.step_pd(tgt, pol.kp, pol.kd, n_substeps=substeps)
            assert not plant.non_foot_floor_contact()

    pos, quat = plant.root_pose()
    assert math.degrees(tilt_rad_from_quat_wxyz(quat)) < 15.0
    assert float(pos[2]) > 0.60


def test_roban_udp_bus_round_trip_and_g1_isolation():
    from g1_teleop.bus.endpoint import open_reference_publisher, open_reference_subscriber, parse_bus_spec
    from g1_teleop.bus.shm_seqlock import BusError
    from g1_teleop.bus.udp_bus import (
        DEFAULT_ROBAN_UDP_PORT,
        ROBAN_UDP_FRAME_SIZE,
        UDP_FRAME_SIZE,
        UdpReferencePublisher,
        UdpReferenceSubscriber,
        bus_id_bytes,
        decode_udp_frame,
        encode_udp_frame,
    )
    from g1_teleop.contracts.messages import pack_reference

    # Default Roban UDP port resolves to 28766 (distinct from G1 28765)
    ep = parse_bus_spec("udp://192.168.50.211", role="publisher", default_port=DEFAULT_ROBAN_UDP_PORT)
    assert ep.kind == "udp" and ep.host == "192.168.50.211" and ep.port == DEFAULT_ROBAN_UDP_PORT

    # Wire encode/decode: 552 bytes vs 680 bytes G1
    ref = _sample_roban_ref(seq=19, t_capture_s=3.5, t_host_publish_s=50.0)
    packed = pack_roban_reference(ref)
    bid = bus_id_bytes("g1_teleop_reference_roban_s17")
    frame = encode_udp_frame(packed, bus_id=bid, tx_seq=1, sender_epoch=b"\x11" * 16, payload="roban_s17")
    assert len(frame) == ROBAN_UDP_FRAME_SIZE == 552

    dec, tx_seq, epoch, got_bid = decode_udp_frame(frame, expected_bus_id=bid, payload="roban_s17")
    assert tx_seq == 1 and epoch == b"\x11" * 16 and got_bid == bid
    assert np.allclose(dec, packed)

    # Cross-payload wire isolation: G1 decoder refuses Roban 552-byte packet and vice versa
    with pytest.raises(BusLayoutError):
        decode_udp_frame(frame, expected_bus_id=bid, payload="robot")

    g1_ref = RobotReference(
        seq=1, t_capture_s=0.0, t_host_publish_s=1.0,
        root_pos_m=np.array([0.0, 0.0, 0.78]), root_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        joint_pos_rad=np.zeros(N_JOINTS), root_lin_vel_m_s=np.zeros(3),
        root_ang_vel_rad_s=np.zeros(3), joint_vel_rad_s=np.zeros(N_JOINTS),
        status="tracking", source="gmr",
    )
    g1_frame = encode_udp_frame(pack_reference(g1_ref), bus_id=bid, tx_seq=1, sender_epoch=b"\x22" * 16, payload="robot")
    assert len(g1_frame) == UDP_FRAME_SIZE == 680
    with pytest.raises(BusLayoutError):
        decode_udp_frame(g1_frame, expected_bus_id=bid, payload="roban_s17")

    # Corrupted CRC raises BusError
    bad = bytearray(frame)
    bad[-1] ^= 0x01
    with pytest.raises(BusError, match="CRC-32"):
        decode_udp_frame(bytes(bad), expected_bus_id=bid, payload="roban_s17")

    # Live loopback UDP socket via endpoint helpers
    with open_reference_subscriber(
        "udp://127.0.0.1:0/roban_udp_test?time_mode=same_host", payload="roban_s17"
    ) as sub:
        assert isinstance(sub, UdpReferenceSubscriber) and sub.payload == "roban_s17"
        with open_reference_publisher(f"udp://127.0.0.1:{sub.port}/roban_udp_test", payload="roban_s17") as pub:
            assert isinstance(pub, UdpReferencePublisher) and pub.payload == "roban_s17"
            pub.publish(ref, t_host_s=123.45)
            got = None
            for _ in range(50):
                got = sub.latest()
                if got is not None:
                    break
                time.sleep(0.005)
            assert got is not None and got.n_joints == 21
            assert got.seq == 19 and got.t_host_publish_s == pytest.approx(123.45)
            assert np.allclose(got.joint_pos_rad, ref.joint_pos_rad)
            assert sub.stats()["payload"] == "roban_s17"


def test_roban_wifi_relay_wire_interop_and_safety():
    import importlib.util
    from pathlib import Path
    from g1_teleop.bus.udp_bus import UdpReferencePublisher, bus_id_bytes, encode_udp_frame
    from g1_teleop.contracts.messages import pack_reference

    relay_path = Path(__file__).resolve().parents[2] / "scripts" / "roban_wifi_relay.py"
    spec = importlib.util.spec_from_file_location("roban_wifi_relay", relay_path)
    assert spec is not None and spec.loader is not None
    relay = importlib.util.module_from_spec(spec)
    import sys as _sys
    _sys.modules[spec.name] = relay
    spec.loader.exec_module(relay)

    # Verify status/source code tables stay pinned to contracts.messages
    from g1_teleop.contracts.messages import REFERENCE_SOURCE_CODES, REFERENCE_STATUS_CODES, VALID_TRACKING_STATUS
    assert set(relay.VALID_STATUS_CODES) == set(REFERENCE_STATUS_CODES.values())
    assert set(relay.VALID_SOURCE_CODES) == set(REFERENCE_SOURCE_CODES.values())
    assert set(relay.TRACKABLE_STATUS_CODES) == {REFERENCE_STATUS_CODES[s] for s in VALID_TRACKING_STATUS}
    assert relay.STATUS_CALIBRATING == REFERENCE_STATUS_CODES["calibrating"]
    assert relay.STATUS_NO_VALID_REF == REFERENCE_STATUS_CODES["no_valid_reference"]

    sent: list[bytes] = []

    class _CapSock:
        def sendto(self, data: bytes, _addr):
            sent.append(bytes(data))
            return len(data)

        def close(self):
            pass

    pub_a = UdpReferencePublisher(
        relay.DEFAULT_ROBAN_BUS_NAME, host="127.0.0.1", port=28766, sock=_CapSock(), payload="roban_s17"
    )
    pub_b = UdpReferencePublisher(
        relay.DEFAULT_ROBAN_BUS_NAME, host="127.0.0.1", port=28766, sock=_CapSock(), payload="roban_s17"
    )
    core = relay.RobanUdpRelayCore(max_age_s=0.10, owner_lease_s=2.0, time_mode="clock_mapper")
    ref_tr = HeftReferenceTranslator(max_age_s=0.10)

    # 1. Idle before any packet -> fail-closed invalid
    f_idle, _ = core.build_frame(now_mono_s=1000.0)
    assert f_idle.valid is False and f_idle.calibrated is False and core.last_reason == "no_reference"

    # 2. Foreign G1 680-byte frame rejected as bad_layout
    g1_ref = RobotReference(
        seq=1, t_capture_s=0.0, t_host_publish_s=1.0,
        root_pos_m=np.array([0.0, 0.0, 0.78]), root_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        joint_pos_rad=np.zeros(N_JOINTS), root_lin_vel_m_s=np.zeros(3),
        root_ang_vel_rad_s=np.zeros(3), joint_vel_rad_s=np.zeros(N_JOINTS),
        status="tracking", source="gmr",
    )
    g1_pkt = encode_udp_frame(
        pack_reference(g1_ref), bus_id=bus_id_bytes(relay.DEFAULT_ROBAN_BUS_NAME), tx_seq=1, sender_epoch=b"\x01" * 16
    )
    assert core.ingest_datagram(g1_pkt, t_rx_mono_s=1000.0) is False
    assert core.n_bad_layout == 1

    # 3. Prime cross-host clock mapper (+500 s monotonic offset, 2 ms Wi-Fi RTT) and verify bit-exact HEFT match
    tx0, rx0 = 50.0, 550.002
    last_ref = None
    for k in range(120):  # 2.4 s @ 50 Hz -> clock mapper slope estimated
        r = _sample_roban_ref(seq=k + 1, t_capture_s=10.0 + k * 0.02, t_host_publish_s=tx0 + k * 0.02)
        pub_a.publish(r, t_host_s=tx0 + k * 0.02)
        assert core.ingest_datagram(sent[-1], t_rx_mono_s=rx0 + k * 0.02, peer=("192.168.50.230", 50000)) is True
        last_ref = r

    t_now = rx0 + 119 * 0.02 + 0.005
    f_ok, age_s = core.build_frame(now_mono_s=t_now)
    expected = ref_tr.translate(last_ref, now_host_s=tx0 + 119 * 0.02 + 0.005)
    assert f_ok.valid is True and f_ok.calibrated is True and f_ok.calibration_epoch == 1
    assert 0.0 <= age_s < 0.02
    assert f_ok.robot_version == ROBAN_S17_ROBOT_VERSION and f_ok.schema_version == HEFT_SCHEMA_VERSION
    assert np.allclose(f_ok.root_pos, expected.root_pos, atol=1e-12)
    assert np.allclose(f_ok.root_quat, expected.root_quat, atol=1e-12)
    assert np.allclose(f_ok.q, expected.q, atol=1e-12)
    assert np.allclose(f_ok.qd, expected.qd, atol=1e-12)
    # Waist yaw sign flip (-1.0) verified explicitly
    assert f_ok.q[0] == pytest.approx(-last_ref.joint_pos_rad[12])

    # 4. Wi-Fi stall of 160 ms (packet arrives 160 ms late) -> mapped age > 100 ms -> fail-closed invalid!
    k_stall = 120
    r_stall = _sample_roban_ref(seq=k_stall + 1, t_capture_s=10.0 + k_stall * 0.02, t_host_publish_s=tx0 + k_stall * 0.02)
    pub_a.publish(r_stall, t_host_s=tx0 + k_stall * 0.02)
    t_rx_stall = rx0 + k_stall * 0.02 + 0.160
    assert core.ingest_datagram(sent[-1], t_rx_mono_s=t_rx_stall) is True
    f_stale, age_stale = core.build_frame(now_mono_s=t_rx_stall)
    assert f_stale.valid is False and age_stale > 0.10 and all(v == 0.0 for v in f_stale.qd)

    # 5. Competing publisher conflict -> locked out invalid until lease expires
    t_conflict = t_rx_stall + 0.02
    pub_b.publish(_sample_roban_ref(seq=1, t_host_publish_s=1.0), t_host_s=1.0)
    assert core.ingest_datagram(sent[-1], t_rx_mono_s=t_conflict, peer=("192.168.50.231", 50001)) is False
    f_conf, _ = core.build_frame(now_mono_s=t_conflict + 0.01)
    assert f_conf.valid is False and core.last_reason == "conflict"

    # 6. After lease expires (> 2.0 s) and only pub_b transmits, relay recovers with incremented calibration_epoch
    t_rec = t_conflict + 2.5
    pub_b.publish(_sample_roban_ref(seq=2, t_host_publish_s=3.5), t_host_s=3.5)
    assert core.ingest_datagram(sent[-1], t_rx_mono_s=t_rec, peer=("192.168.50.231", 50001)) is True
    f_rec, _ = core.build_frame(now_mono_s=t_rec + 0.005)
    assert f_rec.valid is True and f_rec.calibration_epoch >= 2

    # 7. Explicit shutdown stop packet (status="no_valid_reference") -> immediately valid=False
    pub_b.publish(_sample_roban_ref(seq=3, t_host_publish_s=3.52, status="no_valid_reference"), t_host_s=3.52)
    assert core.ingest_datagram(sent[-1], t_rx_mono_s=t_rec + 0.02) is True
    f_stop, _ = core.build_frame(now_mono_s=t_rec + 0.025)
    assert f_stop.valid is False and all(v == 0.0 for v in f_stop.qd)

    # 8. Arm-tracking mode helpers: limits match robot_roban_s17_21dof.json, clamping enforces margin, topics resolve
    from g1_teleop.contracts.robot_spec import load_robot_spec
    rb_spec = load_robot_spec("robot_roban_s17_21dof")
    assert np.allclose(relay.ARM_LIMITS_LOWER, rb_spec.lower[13:21], atol=1e-6)
    assert np.allclose(relay.ARM_LIMITS_UPPER, rb_spec.upper[13:21], atol=1e-6)
    q_phys = [0.0] * 13 + [-0.2, 0.2, 0.1, -0.5, -0.2, -0.2, -0.1, -0.5]
    q_in_range = relay.extract_safe_arm_q(q_phys, margin_rad=0.05)
    assert len(q_in_range) == 8 and np.allclose(q_in_range, q_phys[13:21], atol=1e-12)
    q_extreme = [0.0] * 13 + [10.0, -10.0, 10.0, 10.0, -10.0, 10.0, -10.0, -10.0]
    q_clamped = relay.extract_safe_arm_q(q_extreme, margin_rad=0.05)
    for i, v in enumerate(q_clamped):
        assert relay.ARM_LIMITS_LOWER[i] + 0.05 - 1e-12 <= v <= relay.ARM_LIMITS_UPPER[i] - 0.05 + 1e-12
    p_args = relay.build_parser().parse_args(["--mode", "arm"])
    assert relay._resolve_topic(p_args) == "/rt/arm_trajectory"
    p_heft = relay.build_parser().parse_args(["--mode", "heft"])
    assert relay._resolve_topic(p_heft) == "/rt/pico/heft_reference"


def test_roban_wifi_relay_heft_slew_guard_agile_and_post_blackout() -> None:
    """Fix 1 regression (Dec 7 fall): HEFT relay slew guard stays transparent to agile continuous motion,
    caps post-blackout root/joint discontinuities using nominal 20 ms tick (never elapsed gap), catches up
    rapidly, keeps continuous clamping agile, and resets cleanly across calibration/sender epochs."""
    from g1_teleop.bus.udp_bus import bus_id_bytes, encode_udp_frame

    relay = _load_relay_module("roban_wifi_relay_heft_slew_unit")
    bid = bus_id_bytes(relay.DEFAULT_ROBAN_BUS_NAME)
    ep1 = b"\x33" * 16
    ep2 = b"\x44" * 16
    core = relay.RobanUdpRelayCore(max_age_s=0.10, time_mode="same_host", rate_hz=50.0, enable_slew_guard=True)

    tx_seq = 0

    def send_and_step(
        t_s: float,
        *,
        yaw_deg: float = 0.0,
        pos_xyz: tuple[float, float, float] = (0.0, 0.0, 0.75),
        q_sdk: np.ndarray | None = None,
        qd_sdk: np.ndarray | None = None,
        status: str = "tracking",
        ep: bytes = ep1,
    ):
        nonlocal tx_seq
        tx_seq += 1
        q = np.zeros(N_ROBAN_JOINTS, dtype=np.float64) if q_sdk is None else np.asarray(q_sdk, dtype=np.float64)
        qd = np.zeros(N_ROBAN_JOINTS, dtype=np.float64) if qd_sdk is None else np.asarray(qd_sdk, dtype=np.float64)
        yr = math.radians(yaw_deg)
        ref = RobotReference(
            seq=tx_seq,
            t_capture_s=t_s,
            t_host_publish_s=t_s,
            root_pos_m=np.array(pos_xyz, dtype=np.float64),
            root_quat_wxyz=np.array([math.cos(yr / 2.0), 0.0, 0.0, math.sin(yr / 2.0)], dtype=np.float64),
            joint_pos_rad=q,
            root_lin_vel_m_s=np.zeros(3, dtype=np.float64),
            root_ang_vel_rad_s=np.zeros(3, dtype=np.float64),
            joint_vel_rad_s=qd,
            status=status,
            source="keypoint_ik",
        )
        pkt = encode_udp_frame(pack_roban_reference(ref), bus_id=bid, tx_seq=tx_seq, sender_epoch=ep, payload="roban_s17")
        assert core.ingest_datagram(pkt, t_rx_mono_s=t_s + 0.002) is True
        frame, _ = core.build_frame(now_mono_s=t_s + 0.005)
        return frame

    def q_ang_deg(qa, qb) -> float:
        dot = abs(sum(float(a) * float(b) for a, b in zip(qa, qb)))
        return math.degrees(2.0 * math.acos(min(1.0, max(-1.0, dot))))

    # 1. Agile continuous turning (200 deg/s = 3.49 rad/s < 5.5 rad/s) + 1.0 m/s pos + 1.0 rad/s joint -> bit-exact!
    t = 10.0
    prev_f = None
    q_last = np.zeros(N_ROBAN_JOINTS, dtype=np.float64)
    for k in range(25):
        t = 10.0 + k * 0.02
        q_k = np.zeros(N_ROBAN_JOINTS, dtype=np.float64)
        q_k[2] = 4.0 * (k * 0.02) * 0.25  # 1.0 rad/s -> well under 8.0 rad/s
        qd_k = np.zeros(N_ROBAN_JOINTS, dtype=np.float64)
        qd_k[2] = 1.0
        f = send_and_step(t, yaw_deg=155.0 - 200.0 * (k * 0.02), pos_xyz=(1.0 * (k * 0.02), 0.0, 0.75), q_sdk=q_k, qd_sdk=qd_k)
        assert f.valid is True and core.last_slew_active is False
        # Unclamped qd passes through bit-exact (HEFT leg_l3 is SDK index 2 -> HEFT index 3, direction +1)
        assert f.qd[3] == pytest.approx(1.0, abs=1e-12)
        prev_f = f
        q_last = q_k
    assert core.n_slew_clamped == 0

    # 2. Continuous agile spike (400 deg/s single step, no blackout) clamps at continuous 5.5 rad/s (6.30 deg),
    #    NOT dropping into the slower 4.2 rad/s resume ramp.
    t += 0.02
    f_spike = send_and_step(t, yaw_deg=155.0 - 200.0 * (24 * 0.02) - 8.0, pos_xyz=(0.48, 0.0, 0.75), q_sdk=q_last)
    assert f_spike.valid is True and core.last_slew_active is True
    step_cont = q_ang_deg(prev_f.root_quat, f_spike.root_quat)
    assert step_cont == pytest.approx(math.degrees(relay.DEFAULT_HEFT_MAX_ROOT_ROT_RAD_S * 0.02), abs=0.15)
    # Catch up on next tick cleanly
    t += 0.02
    f_hold = send_and_step(t, yaw_deg=155.0 - 200.0 * (24 * 0.02) - 8.0, pos_xyz=(0.48, 0.0, 0.75), q_sdk=q_last)
    assert f_hold.valid is True and core.last_slew_active is False

    # 3. Reproduce Dec 7 blackout: 17 invalid frames (340 ms), then resume with -57.2 deg yaw + 0.40 rad joint + 0.30 m pos jump!
    yaw_before = 155.0 - 200.0 * (24 * 0.02) - 8.0
    for _ in range(17):
        t += 0.02
        f_inv = send_and_step(t, yaw_deg=yaw_before, pos_xyz=(0.48, 0.0, 0.75), q_sdk=q_last, status="no_valid_reference")
        assert f_inv.valid is False

    q_jump = q_last.copy()
    q_jump[2] += 0.40  # +22.9 deg jump on leg_l3
    yaw_target = yaw_before - 57.2
    pos_target = (0.78, 0.0, 0.75)

    t += 0.02
    f_res0 = send_and_step(t, yaw_deg=yaw_target, pos_xyz=pos_target, q_sdk=q_jump)
    assert f_res0.valid is True and core.last_slew_active is True and core.last_reason == "ok"
    # MUST cap at nominal 20 ms tick (~4.81 deg), NEVER 0.34 s * 4.2 rad/s (~82 deg)!
    first_rot = q_ang_deg(f_hold.root_quat, f_res0.root_quat)
    assert first_rot == pytest.approx(math.degrees(relay.DEFAULT_HEFT_RESUME_ROOT_ROT_RAD_S * 0.02), abs=0.05)
    first_pos = math.dist(f_hold.root_pos, f_res0.root_pos)
    assert first_pos == pytest.approx(relay.DEFAULT_HEFT_RESUME_ROOT_POS_M_S * 0.02, abs=1e-6)
    first_dq = max(abs(a - b) for a, b in zip(f_res0.q, f_hold.q))
    assert first_dq == pytest.approx(relay.DEFAULT_HEFT_RESUME_JOINT_VEL_RAD_S * 0.02, abs=1e-6)
    assert max(abs(v) for v in f_res0.qd) <= relay.DEFAULT_HEFT_RESUME_JOINT_VEL_RAD_S + 1e-6

    # Converges bit-exact to target within 15 ticks (~0.30 s) and exits resume ramp cleanly
    f_cur = f_res0
    for _ in range(15):
        t += 0.02
        f_cur = send_and_step(t, yaw_deg=yaw_target, pos_xyz=pos_target, q_sdk=q_jump)
    yr_t = math.radians(yaw_target)
    q_t = [math.cos(yr_t / 2.0), 0.0, 0.0, math.sin(yr_t / 2.0)]
    assert q_ang_deg(f_cur.root_quat, q_t) < 1e-4
    assert math.dist(f_cur.root_pos, pos_target) < 1e-6
    assert core.last_slew_active is False

    # 4. Re-calibration & sender epoch switch (after owner_lease_s) reset slew state cleanly (immediate snap to new initial pose)
    slew_before = core.n_slew_clamped
    t += 0.02
    f_cal = send_and_step(t, yaw_deg=0.0, status="calibrating")
    assert f_cal.valid is False and f_cal.calibrated is False
    t += 0.02
    f_new_ep = send_and_step(t, yaw_deg=-90.0, pos_xyz=(0.0, 0.0, 0.75))
    assert f_new_ep.valid is True and f_new_ep.calibration_epoch == 2 and core.last_slew_active is False
    assert core.n_slew_clamped == slew_before

    tx_seq = 0
    t += 2.5  # > owner_lease_s (2.0 s) so ep2 takes over cleanly without conflict
    f_sw = send_and_step(t, yaw_deg=90.0, pos_xyz=(0.0, 0.0, 0.75), ep=ep2)
    assert f_sw.valid is True and f_sw.calibration_epoch == 3 and core.last_slew_active is False
    assert core.n_slew_clamped == slew_before

    # 5. CLI parser exposes all HEFT slew guard flags
    p = relay.build_parser().parse_args([
        "--mode", "heft",
        "--heft-max-rot-rad-s", "6.0",
        "--heft-resume-rot-rad-s", "4.5",
        "--heft-max-pos-m-s", "2.8",
        "--heft-resume-pos-m-s", "2.2",
        "--heft-max-joint-vel-rad-s", "8.5",
        "--heft-resume-joint-vel-rad-s", "7.0",
    ])
    assert p.heft_max_rot_rad_s == pytest.approx(6.0)
    assert p.heft_resume_rot_rad_s == pytest.approx(4.5)
    assert p.heft_max_pos_m_s == pytest.approx(2.8)
    assert p.heft_resume_pos_m_s == pytest.approx(2.2)
    assert p.heft_max_joint_vel_rad_s == pytest.approx(8.5)
    assert p.heft_resume_joint_vel_rad_s == pytest.approx(7.0)


def test_run_roban_heft_bridge_udp_stand_test_loopback():
    try:
        asset_path("heft_roban_s17_stand_csv")
    except AssetMissing as exc:
        pytest.skip(str(exc))

    from g1_teleop.bus.udp_bus import UdpReferenceSubscriber
    from g1_teleop.tools import run_roban_heft_bridge as bridge

    with UdpReferenceSubscriber(
        "roban_bridge_cli_test", bind_host="127.0.0.1", port=0, time_mode="same_host", payload="roban_s17"
    ) as sub:
        rc = bridge.main([
            "--stand-test",
            "--udp-to", f"127.0.0.1:{sub.port}",
            "--udp-bus-name", "roban_bridge_cli_test",
            "--rate-hz", "50",
            "--duration-s", "0.25",
            "--print-hz", "0",
        ])
        assert rc == 0
        time.sleep(0.03)
        st = sub.stats()
        assert st["packets_accepted"] >= 5
        # Final shutdown packets must leave the latest sample non-trackable (fail-closed)
        last = sub.latest()
        assert last is not None and last.n_joints == 21 and not last.is_trackable


def test_vision_process_roban_only_udp_endpoint():
    pytest.importorskip("mink")
    pytest.importorskip("mujoco")
    try:
        asset_path("roban_s17_mjcf_scene_rl")
    except AssetMissing as exc:
        pytest.skip(str(exc))

    from g1_teleop.bus.endpoint import open_reference_subscriber
    from g1_teleop.runtime.sources import SyntheticKeypointBackend, SyntheticHumanSource
    from g1_teleop.runtime.vision_process import VisionProcess, load_vision_config

    cfg = load_vision_config()
    cfg["roban_stream"] = {"enabled": True, "roban_only": True, "bus_name": "roban_vp_udp_test"}
    src = SyntheticHumanSource(30)
    backend = SyntheticKeypointBackend(src.truth)
    with open_reference_subscriber(
        "udp://127.0.0.1:0/roban_vp_udp_test?time_mode=same_host", payload="roban_s17"
    ) as sub:
        assert sub is not None
        pub_uri = f"udp://127.0.0.1:{sub.port}/roban_vp_udp_test"
        with VisionProcess(src, backend, publisher="default", cfg=cfg, roban_publisher=pub_uri) as vp:
            vp.run(30)
            time.sleep(0.03)
            got = sub.latest()
            assert got is not None and got.n_joints == 21
            assert got.source == "synthetic"
        time.sleep(0.03)
        # Close must emit a final non-trackable HOLD over UDP too
        got_after = sub.latest()
        assert got_after is not None and not got_after.is_trackable


def test_roban_interactive_controller_heft_and_arm_state_machine() -> None:
    """RobanInteractiveController enforces STANDBY safety, refuses `e` without valid stream, gates arm DDS
    publishing to ENGAGING/TRACK, supports pause (`x`) + re-engage (`e`), and guarantees safe restore on `d`/`q`."""
    import importlib.util
    from pathlib import Path
    import sys

    relay_path = Path(__file__).resolve().parents[2] / "scripts" / "roban_wifi_relay.py"
    spec = importlib.util.spec_from_file_location("roban_wifi_relay_interactive", relay_path)
    assert spec is not None and spec.loader is not None
    relay = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = relay
    spec.loader.exec_module(relay)

    # 1. HEFT whole-body mode
    rpc_calls: list[str] = []
    emitted: list[str] = []

    def fake_rpc(cmd: str) -> tuple[bool, str]:
        rpc_calls.append(cmd)
        return True, f"OK: {cmd}"

    ctrl = relay.RobanInteractiveController(
        mode="heft",
        dry_run=False,
        min_valid_ticks=10,
        rpc_fn=fake_rpc,
        emit_fn=emitted.append,
        async_rpc=False,
    )
    assert ctrl.phase == "STANDBY"
    assert not ctrl.allow_arm_publish

    # `e` refused when frame invalid or valid streak too short
    assert ctrl.handle_command("e", frame_valid=False, consec_valid=0, reason="no_reference") is False
    assert ctrl.phase == "STANDBY" and rpc_calls == []
    assert ctrl.handle_command("e", frame_valid=True, consec_valid=5, reason="ok") is False
    assert ctrl.phase == "STANDBY" and rpc_calls == []

    # `e` accepted once valid streak >= min_valid_ticks
    assert ctrl.handle_command("e", frame_valid=True, consec_valid=10, reason="ok") is False
    assert ctrl.phase == "TRACK" and rpc_calls == ["switch heft_pico"]

    # `s` queries status (`list`) without leaving TRACK
    assert ctrl.handle_command("s", frame_valid=True, consec_valid=20, reason="ok") is False
    assert ctrl.phase == "TRACK" and rpc_calls[-1] == "list"

    # `x` pauses back to amp (STANDBY)
    assert ctrl.handle_command("x", frame_valid=True, consec_valid=25, reason="ok") is False
    assert ctrl.phase == "STANDBY" and rpc_calls[-1] == "switch amp"

    # Re-engage with `e` works again after pausing
    assert ctrl.handle_command("e", frame_valid=True, consec_valid=30, reason="ok") is False
    assert ctrl.phase == "TRACK" and rpc_calls[-1] == "switch heft_pico"

    # `d` stops cleanly and shutdown_restore restores `switch amp`
    assert ctrl.handle_command("d", frame_valid=True, consec_valid=35, reason="ok") is True
    assert ctrl.phase == "SAFE_STOP"
    ok, _ = ctrl.shutdown_restore()
    assert ok and rpc_calls[-1] == "switch amp"

    # 2. ARM mode gates /rt/arm_trajectory publishing to ENGAGING/TRACK only
    arm_rpc: list[str] = []
    arm_ctrl = relay.RobanInteractiveController(
        mode="arm",
        dry_run=False,
        min_valid_ticks=5,
        rpc_fn=lambda c: (arm_rpc.append(c) or True, "ok"),
        emit_fn=lambda _m: None,
        async_rpc=False,
    )
    assert not arm_ctrl.allow_arm_publish
    assert arm_ctrl.handle_command("e", frame_valid=True, consec_valid=5, reason="ok") is False
    assert arm_ctrl.phase == "TRACK" and arm_ctrl.allow_arm_publish and arm_rpc == ["mode arm external"]
    assert arm_ctrl.handle_command("x", frame_valid=True, consec_valid=10, reason="ok") is False
    assert arm_ctrl.phase == "STANDBY" and not arm_ctrl.allow_arm_publish and arm_rpc[-1] == "mode arm auto"
    assert arm_ctrl.handle_command("q", frame_valid=True, consec_valid=10, reason="ok") is True
    arm_ctrl.shutdown_restore()
    assert arm_rpc[-1] == "mode arm auto"

    # 3. CLI rejects --interactive together with --auto-activate
    with pytest.raises(SystemExit) as exc:
        relay.main(["--interactive", "--auto-activate", "--dry-run"])
    assert exc.value.code == 2


def test_roban_wifi_relay_runtime_state_and_start_runtime_guards(monkeypatch, capsys) -> None:
    """format_runtime_state / evaluate_start_runtime and --runtime-state / --start-runtime CLI enforce fail-closed
    lifecycle guards matching Lejulab_ARM data_types.h."""
    import importlib.util
    import json
    from pathlib import Path
    import sys
    from types import SimpleNamespace

    relay_path = Path(__file__).resolve().parents[2] / "scripts" / "roban_wifi_relay.py"
    spec = importlib.util.spec_from_file_location("roban_wifi_relay_runtime_rpc", relay_path)
    assert spec is not None and spec.loader is not None
    relay = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = relay
    spec.loader.exec_module(relay)

    # 1. format_runtime_state: unreachable vs WaitingForStart vs Running+controller
    st_unreach = relay.format_runtime_state(None)
    assert st_unreach["reachable"] is False and st_unreach["hardware_name"] == "Unreachable"

    rt_wait = SimpleNamespace(data_ready=True, hardware_state=2, lifecycle_state=1)
    st_wait = relay.format_runtime_state(rt_wait)
    assert st_wait["reachable"] is True
    assert st_wait["hardware_name"] == "ReadyOk"
    assert st_wait["lifecycle_name"] == "WaitingForStart"

    rt_run = SimpleNamespace(data_ready=True, hardware_state=2, lifecycle_state=2)
    ctrl_amp = SimpleNamespace(
        current_controller="amp",
        arm_mode=1,
        head_mode=1,
        waist_mode=1,
        controller_transitioning=False,
        available_controllers=["amp", "heft_pico"],
    )
    st_run = relay.format_runtime_state(rt_run, ctrl_amp)
    assert st_run["lifecycle_name"] == "Running"
    assert st_run["current_controller"] == "amp"
    assert st_run["arm_mode_name"] == "Auto"
    assert st_run["available_controllers"] == ["amp", "heft_pico"]

    # 2. evaluate_start_runtime guards
    called = []
    # Unreachable -> fail closed, trigger not called
    r0 = relay.evaluate_start_runtime(st_unreach, lambda: called.append(1))
    assert r0["ok"] is False and called == []

    # WaitingForReady -> fail closed
    st_init = relay.format_runtime_state(SimpleNamespace(data_ready=False, hardware_state=1, lifecycle_state=0))
    r1 = relay.evaluate_start_runtime(st_init, lambda: called.append(1))
    assert r1["ok"] is False and "WaitingForStart" in r1["message"] and called == []

    # Hardware Error even in WaitingForStart -> fail closed
    st_err = relay.format_runtime_state(SimpleNamespace(data_ready=True, hardware_state=3, lifecycle_state=1))
    r2 = relay.evaluate_start_runtime(st_err, lambda: called.append(1))
    assert r2["ok"] is False and "Error" in r2["message"] and called == []

    # Already Running -> idempotent ok, trigger NOT called
    r3 = relay.evaluate_start_runtime(st_run, lambda: called.append(1))
    assert r3["ok"] is True and r3["already_running"] is True and called == []

    # WaitingForStart + ReadyOk -> calls trigger once and forwards success/message
    r4 = relay.evaluate_start_runtime(
        st_wait, lambda: (called.append("start") or SimpleNamespace(success=True, message="started"))
    )
    assert r4["ok"] is True and r4["already_running"] is False and called == ["start"]

    # WaitingForStart + RPC timeout -> fail closed
    r5 = relay.evaluate_start_runtime(st_wait, lambda: None)
    assert r5["ok"] is False and "timed out" in r5["message"]

    # 3. CLI flags emit valid JSON and exit codes
    monkeypatch.setattr(relay, "query_runtime_state", lambda **kw: st_run)
    assert relay.main(["--runtime-state"]) == 0
    assert json.loads(capsys.readouterr().out)["current_controller"] == "amp"

    monkeypatch.setattr(relay, "call_start_runtime", lambda **kw: {"ok": True, "already_running": False, "message": "ok"})
    assert relay.main(["--start-runtime"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    monkeypatch.setattr(relay, "call_start_runtime", lambda **kw: {"ok": False, "already_running": False, "message": "no"})
    assert relay.main(["--start-runtime"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # 4. _build_rpc_cyclonedds_uri disables SharedMemory while preserving Interfaces & Discovery
    sample_xml = (
        "<CycloneDDS><Domain Id=\"any\">"
        "<SharedMemory><Enable>true</Enable><LogLevel>error</LogLevel></SharedMemory>"
        "<General><Interfaces><NetworkInterface address=\"192.168.26.1\" multicast=\"default\"/></Interfaces></General>"
        "<Discovery><MaxAutoParticipantIndex>99</MaxAutoParticipantIndex></Discovery>"
        "</Domain></CycloneDDS>"
    )
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cyclonedds_shm.xml"
        p.write_text(sample_xml, encoding="utf-8")
        out_xml = relay._build_rpc_cyclonedds_uri(p)
        assert "<SharedMemory><Enable>false</Enable></SharedMemory>" in out_xml
        assert "192.168.26.1" in out_xml and "MaxAutoParticipantIndex>99" in out_xml
        fallback_xml = relay._build_rpc_cyclonedds_uri(Path(td) / "missing.xml")
        assert "<SharedMemory><Enable>false</Enable></SharedMemory>" in fallback_xml


def test_roban_wifi_relay_cyclonedds_rpc_round_trip() -> None:
    """Verify `_load_rpc_types()` + `_dds_rpc_call()` CDR serialization & GUID matching over real CycloneDDS."""
    pytest.importorskip("cyclonedds")
    import importlib.util
    from pathlib import Path
    import sys
    import threading

    relay_path = Path(__file__).resolve().parents[2] / "scripts" / "roban_wifi_relay.py"
    spec = importlib.util.spec_from_file_location("roban_wifi_relay_dds_rpc_test", relay_path)
    assert spec is not None and spec.loader is not None
    relay = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = relay
    spec.loader.exec_module(relay)

    rpc = relay._load_rpc_types()
    domain_id = 79
    svc_rt = f"TestControllerService/GetRuntimeState_{os.getpid()}"
    svc_st = f"TestControllerService/StartRuntime_{os.getpid()}"
    dp_srv = rpc["DomainParticipant"](domain_id)
    dp_cli = rpc["DomainParticipant"](domain_id)
    req_qos = rpc["Qos"](
        rpc["Policy"].Reliability.Reliable(0),
        rpc["Policy"].Durability.TransientLocal,
        rpc["Policy"].History.KeepLast(100),
    )
    rep_qos = rpc["Qos"](
        rpc["Policy"].Reliability.Reliable(0),
        rpc["Policy"].Durability.Volatile,
        rpc["Policy"].History.KeepLast(100),
    )
    rt_req_topic = rpc["Topic"](dp_srv, f"rq/{svc_rt}/Request", rpc["GetRuntimeStateRequest"], qos=req_qos)
    rt_rep_topic = rpc["Topic"](dp_srv, f"rr/{svc_rt}/Reply", rpc["GetRuntimeStateReply"], qos=rep_qos)
    rt_reader = rpc["DataReader"](rpc["Subscriber"](dp_srv), rt_req_topic, qos=req_qos)
    rt_writer = rpc["DataWriter"](rpc["Publisher"](dp_srv), rt_rep_topic, qos=rep_qos)

    st_req_topic = rpc["Topic"](dp_srv, f"rq/{svc_st}/Request", rpc["TriggerRequest"], qos=req_qos)
    st_rep_topic = rpc["Topic"](dp_srv, f"rr/{svc_st}/Reply", rpc["TriggerReply"], qos=rep_qos)
    st_reader = rpc["DataReader"](rpc["Subscriber"](dp_srv), st_req_topic, qos=req_qos)
    st_writer = rpc["DataWriter"](rpc["Publisher"](dp_srv), st_rep_topic, qos=rep_qos)

    stop_ev = threading.Event()

    def _replier() -> None:
        while not stop_ev.is_set():
            for req in rt_reader.take(8):
                if isinstance(req, rpc["GetRuntimeStateRequest"]):
                    rep = rpc["GetRuntimeStateReply"](
                        header=rpc["ReplyHeader"](related_request_id=req.header.request_id),
                        data_ready=True,
                        hardware_state=2,
                        lifecycle_state=1,
                    )
                    rt_writer.write(rep)
            for req in st_reader.take(8):
                if isinstance(req, rpc["TriggerRequest"]):
                    rep = rpc["TriggerReply"](
                        header=rpc["ReplyHeader"](related_request_id=req.header.request_id),
                        success=True,
                        message="runtime started",
                    )
                    st_writer.write(rep)
            time.sleep(0.01)

    th = threading.Thread(target=_replier, daemon=True)
    th.start()
    try:
        reply_rt = relay._dds_rpc_call(
            dp_cli,
            rpc,
            svc_rt,
            rpc["GetRuntimeStateRequest"],
            rpc["GetRuntimeStateReply"],
            timeout_s=2.0,
            settle_s=0.3,
        )
        reply_st = relay._dds_rpc_call(
            dp_cli,
            rpc,
            svc_st,
            rpc["TriggerRequest"],
            rpc["TriggerReply"],
            timeout_s=2.0,
            settle_s=0.3,
        )
    finally:
        stop_ev.set()
        th.join(timeout=1.0)

    assert reply_rt is not None
    st = relay.format_runtime_state(reply_rt)
    assert st["reachable"] is True and st["lifecycle_name"] == "WaitingForStart" and st["hardware_name"] == "ReadyOk"
    assert reply_st is not None and reply_st.success is True and reply_st.message == "runtime started"


def _load_relay_module(mod_name: str = "roban_wifi_relay_decoupled_test"):
    import importlib.util
    from pathlib import Path
    import sys

    relay_path = Path(__file__).resolve().parents[2] / "scripts" / "roban_wifi_relay.py"
    spec = importlib.util.spec_from_file_location(mod_name, relay_path)
    assert spec is not None and spec.loader is not None
    relay = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = relay
    spec.loader.exec_module(relay)
    return relay


def _make_heft_frame(
    relay,
    *,
    seq: int = 1,
    epoch: int = 1,
    valid: bool = True,
    xy: tuple[float, float] = (0.0, 0.0),
    yaw_rad: float = 0.0,
    q_arm: list[float] | None = None,
):
    q = [0.0] * 21
    if q_arm is not None:
        q[13:21] = list(q_arm)
    return relay.HeftOutFrame(
        header_sec=100,
        header_nanosec=0,
        schema_version=1,
        robot_version="roban_s17",
        seq=seq,
        calibration_epoch=epoch,
        capture_timestamp_ms=seq * 20,
        valid=valid,
        calibrated=True,
        root_pos=[float(xy[0]), float(xy[1]), 0.75],
        root_quat=[math.cos(yaw_rad / 2.0), 0.0, 0.0, math.sin(yaw_rad / 2.0)],
        q=q,
        qd=[0.0] * 21,
    )


def test_roban_decoupled_velocity_tracker_kinematics_heading_and_fail_closed() -> None:
    """DecoupledVelocityTracker converts human root motion to AMP /rt/cmd_vel with body-frame projection,
    proportional scaling/clamping, closed-loop IMU heading alignment, and strict fail-closed dropout guards."""
    relay = _load_relay_module("roban_wifi_relay_decoupled_unit")

    # 1. Body-frame forward projection when human faces -Y (yaw = -90 deg) and moves in -Y at 0.40 m/s
    cfg = relay.DecoupledVelConfig(
        heading_mode="auto",
        vel_ema_tau_s=0.05,
        yaw_ema_tau_s=0.05,
        deadband_vx_m_s=0.05,
        deadband_vy_m_s=0.10,
        max_fwd_m_s=0.55,
        max_bwd_m_s=0.35,
        max_lat_m_s=0.30,
        max_yaw_rad_s=0.80,
        amp_linear_x_direct=True,
        amp_linear_y_scale=0.4,
        amp_angular_z_scale=1.2,
    )
    tr = relay.DecoupledVelocityTracker(cfg)
    human_yaw = -math.pi / 2.0
    robot_yaw = 0.4  # Arbitrary initial robot yaw
    rq = (math.cos(robot_yaw / 2.0), 0.0, 0.0, math.sin(robot_yaw / 2.0))
    cmd = None
    for k in range(30):
        t = k * 0.02
        # Walking in human forward (-Y world) at 0.40 m/s
        f = _make_heft_frame(relay, seq=k + 1, xy=(0.0, -0.40 * t), yaw_rad=human_yaw)
        cmd = tr.update(f, t_capture_s=t, imu_quat_wxyz=rq, imu_age_s=0.01)
    assert cmd is not None and cmd.reason == "ok" and cmd.heading_source == "imu"
    # Forward speed ~ (0.40 - 0.05 deadband) = 0.35 m/s; direct wire_x == vx_m_s; zero lateral; zero yaw turn
    assert 0.30 < cmd.vx_m_s < 0.37 and cmd.wire_x == pytest.approx(cmd.vx_m_s)
    assert cmd.vy_m_s == 0.0 and cmd.wire_y == 0.0
    assert cmd.wz_rad_s == 0.0 and cmd.wire_z == 0.0

    # 2. Pure left strafe when human faces -Y (left is +X world) -> positive vy, wire_y = vy / 0.4
    tr.reset()
    for k in range(30):
        t = k * 0.02
        f = _make_heft_frame(relay, seq=k + 1, xy=(0.30 * t, 0.0), yaw_rad=human_yaw)
        cmd = tr.update(f, t_capture_s=t, imu_quat_wxyz=rq, imu_age_s=0.01)
    assert cmd.vx_m_s == 0.0 and 0.16 < cmd.vy_m_s < 0.22
    assert cmd.wire_y == pytest.approx(cmd.vy_m_s / 0.4, abs=1e-9)

    # 3. Backward walk clamped at -max_bwd_m_s = -0.35 (protects AMP forward_direct=true from -1.0 backward)
    tr.reset()
    for k in range(40):
        t = k * 0.02
        f = _make_heft_frame(relay, seq=k + 1, xy=(-1.0 * t, 0.0), yaw_rad=0.0)
        cmd = tr.update(f, t_capture_s=t, imu_quat_wxyz=rq, imu_age_s=0.01)
    assert cmd.vx_m_s == pytest.approx(-0.35) and cmd.wire_x == pytest.approx(-0.35)

    # 4. Closed-loop IMU heading convergence across +-pi wrap: human turns +60 deg CCW, robot follows with zero drift
    tr.reset()
    h0 = math.radians(150.0)
    r_yaw = math.radians(-160.0)
    for k in range(250):
        t = k * 0.02
        h_yaw = relay._wrap_pi(h0 + math.radians(60.0) * min(1.0, t / 0.4))
        f = _make_heft_frame(relay, seq=k + 1, xy=(0.0, 0.0), yaw_rad=h_yaw)
        rq_cur = (math.cos(r_yaw / 2.0), 0.0, 0.0, math.sin(r_yaw / 2.0))
        cmd = tr.update(f, t_capture_s=t, imu_quat_wxyz=rq_cur, imu_age_s=0.01)
        if k == 10:
            assert cmd.wz_rad_s > 0.0 and cmd.wire_z == pytest.approx(cmd.wz_rad_s / 1.2, abs=1e-9)
        r_yaw = relay._wrap_pi(r_yaw + cmd.wz_rad_s * 0.02)
    # Robot turned ~+60 deg CCW from -160 deg -> ~+140 deg (within deadband 8 deg + wire deadzone) and settled to wz == 0
    final_delta = math.degrees(relay._wrap_pi(r_yaw - math.radians(-160.0)))
    assert abs(final_delta - 60.0) <= cfg.yaw_deadband_deg + 1.0
    assert cmd.wz_rad_s == 0.0

    # 5. Stale IMU fallback: 'auto' falls back to filtered 'rate'; 'imu_closed_loop' fails closed wz=0
    f_turn0 = _make_heft_frame(relay, seq=1, yaw_rad=0.0)
    tr_auto = relay.DecoupledVelocityTracker(cfg)
    tr_auto.update(f_turn0, t_capture_s=0.0, imu_quat_wxyz=rq, imu_age_s=1.0)  # stale > 0.5 s
    for k in range(1, 25):
        f_t = _make_heft_frame(relay, seq=k + 1, yaw_rad=0.6 * (k * 0.02))
        cmd_fb = tr_auto.update(f_t, t_capture_s=k * 0.02, imu_quat_wxyz=rq, imu_age_s=1.0)
    assert cmd_fb.heading_source == "rate" and cmd_fb.wz_rad_s > 0.2

    tr_strict = relay.DecoupledVelocityTracker(relay.DecoupledVelConfig(heading_mode="imu_closed_loop"))
    tr_strict.update(f_turn0, t_capture_s=0.0, imu_quat_wxyz=None, imu_age_s=math.inf)
    cmd_strict = tr_strict.update(_make_heft_frame(relay, seq=2, yaw_rad=0.2), t_capture_s=0.02, imu_quat_wxyz=None)
    assert cmd_strict.heading_source == "imu_missing" and cmd_strict.wz_rad_s == 0.0

    # 6. Fail-closed on invalid frame + zero recovery spike after large teleport during dropout
    cmd_inv = tr_auto.update(_make_heft_frame(relay, seq=30, valid=False, xy=(5.0, 5.0)), t_capture_s=1.0)
    assert (cmd_inv.wire_x, cmd_inv.wire_y, cmd_inv.wire_z) == (0.0, 0.0, 0.0)
    cmd_rec = tr_auto.update(_make_heft_frame(relay, seq=31, valid=True, xy=(5.0, 5.0)), t_capture_s=1.02)
    assert (cmd_rec.wire_x, cmd_rec.wire_y, cmd_rec.wire_z) == (0.0, 0.0, 0.0) and cmd_rec.reason == "seed"

    # 7. Degenerate (90 deg pitch) human quaternion -> fail-closed zero
    f_vert = relay.HeftOutFrame(
        header_sec=0, header_nanosec=0, schema_version=1, robot_version="roban_s17",
        seq=40, calibration_epoch=1, capture_timestamp_ms=800, valid=True, calibrated=True,
        root_pos=[0.0, 0.0, 0.75], root_quat=[math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0],
        q=[0.0] * 21, qd=[0.0] * 21,
    )
    cmd_vert = tr_auto.update(f_vert, t_capture_s=1.04)
    assert cmd_vert.reason == "degenerate_human_yaw" and (cmd_vert.wire_x, cmd_vert.wire_y, cmd_vert.wire_z) == (0.0, 0.0, 0.0)

    # 8. AMP mutual-exclusion guard suppresses small lateral sway when walking forward
    tr_mx = relay.DecoupledVelocityTracker(cfg)
    for k in range(30):
        t = k * 0.02
        f = _make_heft_frame(relay, seq=k + 1, xy=(0.45 * t, 0.22 * t), yaw_rad=0.0)
        cmd_mx = tr_mx.update(f, t_capture_s=t, imu_quat_wxyz=rq, imu_age_s=0.01)
    assert cmd_mx.vx_m_s > 0.30 and cmd_mx.vy_m_s == 0.0 and cmd_mx.wire_y == 0.0

    # 9. Interactive state machine & CLI parser for decoupled mode
    dec_rpc: list[str] = []
    dec_ctrl = relay.RobanInteractiveController(
        mode="decoupled",
        dry_run=False,
        min_valid_ticks=5,
        rpc_fn=lambda c: (dec_rpc.append(c) or True, "ok"),
        emit_fn=lambda _m: None,
        async_rpc=False,
    )
    assert dec_ctrl.activate_cmd == "mode arm external" and dec_ctrl.restore_cmd == "mode arm auto"
    assert not dec_ctrl.allow_arm_publish and not dec_ctrl.allow_vel_publish and dec_ctrl.engage_generation == 0
    assert dec_ctrl.handle_command("e", frame_valid=True, consec_valid=5, reason="ok") is False
    assert dec_ctrl.phase == "TRACK" and dec_ctrl.allow_arm_publish and dec_ctrl.allow_vel_publish
    assert dec_ctrl.engage_generation == 1 and dec_rpc == ["mode arm external"]
    assert dec_ctrl.handle_command("x", frame_valid=True, consec_valid=10, reason="ok") is False
    assert dec_ctrl.phase == "STANDBY" and not dec_ctrl.allow_vel_publish and dec_rpc[-1] == "mode arm auto"
    assert dec_ctrl.handle_command("e", frame_valid=True, consec_valid=10, reason="ok") is False
    assert dec_ctrl.engage_generation == 2
    assert dec_ctrl.handle_command("d", frame_valid=True, consec_valid=10, reason="ok") is True
    dec_ctrl.shutdown_restore()
    assert dec_rpc[-1] == "mode arm auto"

    p_dec = relay.build_parser().parse_args(["--mode", "decoupled", "--vel-max-fwd", "0.45", "--heading-mode", "yaw_rate"])
    assert relay._resolve_topic(p_dec) == "/rt/arm_trajectory"
    dcfg_cli = relay._build_decoupled_cfg(p_dec)
    assert dcfg_cli.max_fwd_m_s == pytest.approx(0.45) and dcfg_cli.heading_mode == "yaw_rate"


def test_roban_decoupled_unwrapped_heading_no_180_reversal() -> None:
    """Dec 4 post-mortem regression: fast 260 deg CW human spin (faster than robot max_yaw) must NOT flip sign
    across +-180 deg and slam full reverse; robot keeps turning CW smoothly until aligned."""
    relay = _load_relay_module("roban_wifi_relay_decoupled_unwrap")
    cfg = relay.DecoupledVelConfig(heading_mode="auto", max_yaw_rad_s=0.80, yaw_deadband_deg=8.0)
    tr = relay.DecoupledVelocityTracker(cfg)
    h_yaw = math.radians(105.0)
    r_yaw = math.radians(-60.0)
    dt = 0.02
    wzs: list[float] = []
    for k in range(700):
        t = k * dt
        # Fast CW turn (-260 deg over 1.5 s -> ~173 deg/s, >3x faster than robot)
        h_cur = relay._wrap_pi(h_yaw - math.radians(260.0) * min(1.0, t / 1.5))
        f = _make_heft_frame(relay, seq=k + 1, xy=(0.0, 0.0), yaw_rad=h_cur)
        rq = (math.cos(r_yaw / 2.0), 0.0, 0.0, math.sin(r_yaw / 2.0))
        cmd = tr.update(f, t_capture_s=t, imu_quat_wxyz=rq, imu_age_s=0.01)
        wzs.append(cmd.wz_rad_s)
        # Robot tracks at realistic ~0.55 * cmd.wz_rad_s so lag crosses >180 deg!
        r_yaw = relay._wrap_pi(r_yaw + 0.55 * cmd.wz_rad_s * dt)
    # Must NEVER command positive CCW reversal while chasing a CW turn!
    assert max(wzs) <= 0.0 + 1e-9, f"unexpected CCW reversal: max wz={max(wzs)}"
    assert min(wzs) == pytest.approx(-0.80)
    # Must converge to within deadband at target (-60 - 260 = -320 == +40 deg)
    final_err = math.degrees(relay._wrap_pi(math.radians(-60.0 - 260.0) - r_yaw))
    assert abs(final_err) <= cfg.yaw_deadband_deg + 1.5
    assert abs(wzs[-1]) < 0.02

    # Complete >360 deg spin folds cleanly without sign reversal or extra full-lap unwinding
    tr2 = relay.DecoupledVelocityTracker(cfg)
    r2 = 0.0
    for k in range(120):
        t = k * dt
        h2 = relay._wrap_pi(-math.radians(380.0) * min(1.0, t / 1.0))  # fast full 380 deg CW spin
        f = _make_heft_frame(relay, seq=k + 1, xy=(0.0, 0.0), yaw_rad=h2)
        cmd2 = tr2.update(f, t_capture_s=t, imu_quat_wxyz=(math.cos(r2 / 2.0), 0.0, 0.0, math.sin(r2 / 2.0)), imu_age_s=0.01)
        assert cmd2.wz_rad_s <= 0.0 + 1e-9
    assert abs(cmd2.yaw_err_deg) < 40.0  # folded from -380 deg to ~-20 deg instead of winding a full extra lap


def test_roban_decoupled_cyclonedds_loopback() -> None:
    """Verify real CycloneDDS pub/sub loopback for @final VelocityCmd, BestEffort @final ImuData,
    and JointTrajectoryPoint (empty v/acc) in decoupled relay mode."""
    pytest.importorskip("cyclonedds")
    relay = _load_relay_module("roban_wifi_relay_decoupled_dds")

    dds = relay._load_dds_types()
    domain_id = 80
    pid = os.getpid()
    arm_topic = f"/rt/test_arm_traj_{pid}"
    vel_topic = f"/rt/test_cmd_vel_{pid}"
    imu_topic = f"/rt/test_imu_state_{pid}"

    dp = dds["DomainParticipant"](domain_id)
    arm_writer = dds["DataWriter"](dp, dds["Topic"](dp, arm_topic, dds["JointTrajectoryPoint"]))
    arm_reader = dds["DataReader"](dp, dds["Topic"](dp, arm_topic, dds["JointTrajectoryPoint"]))
    vel_writer = dds["DataWriter"](dp, dds["Topic"](dp, vel_topic, dds["VelocityCmd"]))
    vel_reader = dds["DataReader"](dp, dds["Topic"](dp, vel_topic, dds["VelocityCmd"]))
    be_qos = dds["Qos"](dds["Policy"].Reliability.BestEffort, dds["Policy"].History.KeepLast(8))
    imu_writer = dds["DataWriter"](dp, dds["Topic"](dp, imu_topic, dds["ImuData"]), qos=be_qos)
    imu_reader = dds["DataReader"](dp, dds["Topic"](dp, imu_topic, dds["ImuData"]), qos=be_qos)

    time.sleep(0.15)
    imu_writer.write(
        dds["ImuData"](
            header_sec=10,
            header_nanosec=20,
            gyro=[0.0, 0.0, 0.1],
            acc=[0.0, 0.0, 9.81],
            free_acc=[0.0, 0.0, 0.0],
            quat=[math.cos(0.3), 0.0, 0.0, math.sin(0.3)],
        )
    )
    arm_q = [-0.2, 0.15, 0.05, -0.4, -0.2, -0.15, -0.05, -0.4]
    arm_writer.write(dds["JointTrajectoryPoint"](header_sec=10, header_nanosec=20, q=arm_q, v=[], acc=[]))
    vel_writer.write(dds["VelocityCmd"](header_sec=10, header_nanosec=20, linear_x=0.35, linear_y=-0.25, angular_z=0.5))

    got_imu = got_arm = got_vel = None
    for _ in range(50):
        for s in imu_reader.take(8):
            if isinstance(s, dds["ImuData"]):
                got_imu = s
        for s in arm_reader.take(8):
            if isinstance(s, dds["JointTrajectoryPoint"]):
                got_arm = s
        for s in vel_reader.take(8):
            if isinstance(s, dds["VelocityCmd"]):
                got_vel = s
        if got_imu and got_arm and got_vel:
            break
        time.sleep(0.01)

    assert got_imu is not None and np.allclose(got_imu.quat, [math.cos(0.3), 0.0, 0.0, math.sin(0.3)], atol=1e-12)
    assert got_arm is not None and np.allclose(got_arm.q, arm_q, atol=1e-12) and list(got_arm.v) == [] and list(got_arm.acc) == []
    assert got_vel is not None
    assert got_vel.linear_x == pytest.approx(0.35)
    assert got_vel.linear_y == pytest.approx(-0.25)
    assert got_vel.angular_z == pytest.approx(0.5)

    # Full end-to-end UDP -> roban_wifi_relay.py (--mode decoupled) -> CycloneDDS loopback + zero-vel shutdown
    import socket
    import subprocess
    import sys
    from pathlib import Path
    from g1_teleop.bus.udp_bus import UdpReferencePublisher

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe_sock:
        probe_sock.bind(("127.0.0.1", 0))
        udp_port = probe_sock.getsockname()[1]

    relay_path = Path(__file__).resolve().parents[2] / "scripts" / "roban_wifi_relay.py"
    arm_t2 = f"/rt/test_e2e_arm_{pid}"
    vel_t2 = f"/rt/test_e2e_vel_{pid}"
    imu_t2 = f"/rt/test_e2e_imu_{pid}"
    arm_r2 = dds["DataReader"](dp, dds["Topic"](dp, arm_t2, dds["JointTrajectoryPoint"]))
    vel_r2 = dds["DataReader"](dp, dds["Topic"](dp, vel_t2, dds["VelocityCmd"]))
    imu_w2 = dds["DataWriter"](dp, dds["Topic"](dp, imu_t2, dds["ImuData"]), qos=be_qos)

    proc = subprocess.Popen(
        [
            sys.executable,
            str(relay_path),
            "--mode", "decoupled",
            "--bind", "127.0.0.1",
            "--port", str(udp_port),
            "--domain-id", str(domain_id),
            "--topic", arm_t2,
            "--vel-topic", vel_t2,
            "--imu-topic", imu_t2,
            "--time-mode", "same_host",
            "--vel-ema-tau-s", "0.05",
            "--duration-s", "0.9",
            "--print-hz", "0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    arm_samples: list = []
    vel_samples: list = []
    try:
        time.sleep(0.20)
        with UdpReferencePublisher(
            relay.DEFAULT_ROBAN_BUS_NAME, host="127.0.0.1", port=udp_port, payload="roban_s17"
        ) as udp_pub:
            t_start = time.monotonic()
            for k in range(25):
                t_now = time.monotonic()
                dt_k = k * 0.02
                q_sdk = np.zeros(N_ROBAN_JOINTS, dtype=np.float64)
                q_sdk[13:21] = arm_q
                ref = RobotReference(
                    seq=k + 1,
                    t_capture_s=10.0 + dt_k,
                    t_host_publish_s=t_now,
                    root_pos_m=np.array([0.40 * dt_k, 0.0, 0.75], dtype=np.float64),
                    root_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    joint_pos_rad=q_sdk,
                    root_lin_vel_m_s=np.array([0.40, 0.0, 0.0], dtype=np.float64),
                    root_ang_vel_rad_s=np.zeros(3, dtype=np.float64),
                    joint_vel_rad_s=np.zeros(N_ROBAN_JOINTS, dtype=np.float64),
                    status="tracking",
                    source="keypoint_ik",
                )
                udp_pub.publish(ref, t_host_s=t_now)
                imu_w2.write(
                    dds["ImuData"](
                        header_sec=10,
                        header_nanosec=k,
                        gyro=[0.0, 0.0, 0.0],
                        acc=[0.0, 0.0, 9.81],
                        free_acc=[0.0, 0.0, 0.0],
                        quat=[1.0, 0.0, 0.0, 0.0],
                    )
                )
                for s in arm_r2.take(16):
                    if isinstance(s, dds["JointTrajectoryPoint"]):
                        arm_samples.append(s)
                for s in vel_r2.take(16):
                    if isinstance(s, dds["VelocityCmd"]):
                        vel_samples.append(s)
                target_t = t_start + (k + 1) * 0.02
                if target_t > time.monotonic():
                    time.sleep(target_t - time.monotonic())
        out, err = proc.communicate(timeout=5.0)
        assert proc.returncode == 0, f"relay failed: {out}\n{err}"
        for s in arm_r2.take(64):
            if isinstance(s, dds["JointTrajectoryPoint"]):
                arm_samples.append(s)
        for s in vel_r2.take(64):
            if isinstance(s, dds["VelocityCmd"]):
                vel_samples.append(s)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()

    assert len(arm_samples) >= 5
    assert np.allclose(arm_samples[-1].q, arm_q, atol=1e-6)
    assert list(arm_samples[-1].v) == [] and list(arm_samples[-1].acc) == []
    assert len(vel_samples) >= 5
    assert max(s.linear_x for s in vel_samples) > 0.20
    # Final shutdown stop frames must command exact zero velocity
    assert vel_samples[-1].linear_x == 0.0 and vel_samples[-1].linear_y == 0.0 and vel_samples[-1].angular_z == 0.0
