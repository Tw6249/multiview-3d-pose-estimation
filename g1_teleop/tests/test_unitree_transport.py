"""Tests for g1_teleop.wbc_deploy.unitree_transport: pure CRC / decode / NIC / XML checks in both runtimes, plus live
unitree_sdk2py LowState_ CRC parity and CycloneDDS loopback pub/sub in outputs/g1_robot/runtime."""
from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.messages import MotorCommand, N_JOINTS
from g1_teleop.wbc_deploy.lowcmd import N_MOTOR_IDL
from g1_teleop.wbc_deploy.unitree_transport import (
    HG_LOWSTATE_SIZE,
    check_network_interface,
    cyclonedds_config_xml,
    decode_hg_lowstate,
    hg_lowstate_crc,
    interface_ipv4_addresses,
    interface_is_up,
    resolve_dds_endpoint,
    verify_hg_lowstate_crc,
)


@dataclass
class _FakeIMU:
    quaternion: list = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    gyroscope: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    accelerometer: list = field(default_factory=lambda: [0.0, 0.0, 9.81])
    rpy: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    temperature: int = 30


@dataclass
class _FakeMotor:
    mode: int = 1
    q: float = 0.0
    dq: float = 0.0
    ddq: float = 0.0
    tau_est: float = 0.0
    temperature: list = field(default_factory=lambda: [30, 32])
    vol: float = 48.0
    sensor: list = field(default_factory=lambda: [0, 0])
    motorstate: int = 0
    reserve: list = field(default_factory=lambda: [0, 0, 0, 0])


@dataclass
class _FakeLowState:
    version: list = field(default_factory=lambda: [1, 2])
    mode_pr: int = 0
    mode_machine: int = 5
    tick: int = 100
    imu_state: _FakeIMU = field(default_factory=_FakeIMU)
    motor_state: list = field(default_factory=lambda: [_FakeMotor() for _ in range(N_MOTOR_IDL)])
    wireless_remote: list = field(default_factory=lambda: [0] * 40)
    reserve: list = field(default_factory=lambda: [0, 0, 0, 0])
    crc: int = 0


def test_config_endpoints_and_cyclonedds_xml():
    real_cfg = load_config("real_robot")
    rob = resolve_dds_endpoint(real_cfg, "robot")
    sim = resolve_dds_endpoint(real_cfg, "sim")
    assert (rob.domain_id, rob.interface, rob.address) == (0, "enp131s0", "192.168.123.99")
    assert rob.verify_network is True
    assert (sim.domain_id, sim.interface, sim.address) == (1, "lo", "127.0.0.1")
    assert sim.verify_network is False
    with pytest.raises(ValueError, match="Unknown DDS target"):
        resolve_dds_endpoint(real_cfg, "mars")

    xml = cyclonedds_config_xml("enp131s0", "192.168.123.99")
    assert '<NetworkInterface name="enp131s0" address="192.168.123.99"' in xml
    xml_no_addr = cyclonedds_config_xml("lo", None)
    assert '<NetworkInterface name="lo" priority=' in xml_no_addr


def test_loopback_interface_checks():
    assert interface_is_up("lo") is True
    ips = interface_ipv4_addresses("lo")
    assert "127.0.0.1" in ips
    check_network_interface("lo", "127.0.0.1")
    with pytest.raises(RuntimeError, match="does not exist"):
        check_network_interface("nonexistent_nic_xyz99", None)
    with pytest.raises(RuntimeError, match="does not have address"):
        check_network_interface("lo", "192.0.2.123")


def test_hg_lowstate_crc_and_decode():
    assert HG_LOWSTATE_SIZE == 2092
    ctrl_cfg = load_config("wbc_controller")
    bits = ctrl_cfg["remote"]["button_bits"]

    msg = _FakeLowState()
    msg.motor_state[3].q = np.float32(0.42)
    msg.motor_state[3].dq = np.float32(-0.15)
    msg.motor_state[3].tau_est = np.float32(12.5)
    msg.motor_state[3].temperature = [35, 48]
    msg.motor_state[7].motorstate = 4
    # Press L2 (bit 5) and B (bit 9): raw uint16 = (1<<5) | (1<<9) = 0x0220 -> bytes 2..3 = [0x20, 0x02]
    msg.wireless_remote[2] = 0x20
    msg.wireless_remote[3] = 0x02
    msg.crc = hg_lowstate_crc(msg)
    assert verify_hg_lowstate_crc(msg) is True

    # Flip 1 bit -> CRC check rejects
    msg.crc ^= 0x80000000
    assert verify_hg_lowstate_crc(msg) is False

    state = decode_hg_lowstate(msg, t_rx_s=12.34, button_bits=bits)
    assert state.t_rx_s == pytest.approx(12.34)
    assert state.mode_machine == 5 and state.tick == 100
    assert state.q[3] == pytest.approx(0.42, abs=1e-6)
    assert state.dq[3] == pytest.approx(-0.15, abs=1e-6)
    assert state.tau_est[3] == pytest.approx(12.5, abs=1e-6)
    assert state.motor_temp_c[3] == pytest.approx(48.0)
    assert state.motor_error[7] == pytest.approx(4.0)
    assert state.buttons == frozenset({"L2", "B"})


def test_lowstate_crc_parity_with_unitree_sdk2py():
    pytest.importorskip("unitree_sdk2py")
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.utils.crc import CRC

    crc_sdk = CRC()
    rng = np.random.default_rng(2026)
    for _ in range(15):
        st = unitree_hg_msg_dds__LowState_()
        st.version = [int(rng.integers(0, 100)), int(rng.integers(0, 100))]
        st.mode_pr = int(rng.integers(0, 4))
        st.mode_machine = int(rng.integers(0, 10))
        st.tick = int(rng.integers(0, 1000000))
        st.imu_state.quaternion = [float(x) for x in rng.normal(size=4).astype(np.float32)]
        st.imu_state.gyroscope = [float(x) for x in rng.normal(size=3).astype(np.float32)]
        st.imu_state.accelerometer = [float(x) for x in rng.normal(size=3).astype(np.float32)]
        st.imu_state.rpy = [float(x) for x in rng.normal(size=3).astype(np.float32)]
        st.imu_state.temperature = int(rng.integers(-10, 80))
        for i in range(N_MOTOR_IDL):
            m = st.motor_state[i]
            m.mode = int(rng.integers(0, 2))
            m.q = float(rng.normal())
            m.dq = float(rng.normal())
            m.ddq = float(rng.normal())
            m.tau_est = float(rng.normal())
            m.temperature = [int(rng.integers(20, 70)), int(rng.integers(20, 70))]
            m.vol = float(rng.uniform(40.0, 52.0))
            m.motorstate = int(rng.integers(0, 8))
        st.wireless_remote = [int(x) for x in rng.integers(0, 256, size=40)]
        assert hg_lowstate_crc(st) == int(crc_sdk.Crc(st))


def test_unitree_transport_loopback_pubsub():
    pytest.importorskip("unitree_sdk2py")
    from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    from g1_teleop.wbc_deploy.unitree_transport import UnitreeSdk2Transport

    real_cfg = load_config("real_robot")
    ctrl_cfg = load_config("wbc_controller")
    ep = resolve_dds_endpoint(real_cfg, "sim", domain_id=1, interface="lo", address="127.0.0.1")

    transport = UnitreeSdk2Transport(ep, button_bits=ctrl_cfg["remote"]["button_bits"], read_only=False)
    crc_sdk = CRC()
    received_cmds = []
    cmd_sub = ChannelSubscriber(ep.lowcmd_topic, LowCmd_)
    cmd_sub.Init(lambda msg: received_cmds.append(msg), 8)
    state_pub = ChannelPublisher(ep.lowstate_topic, LowState_)
    state_pub.Init()

    try:
        # 1. Publish bad-CRC LowState first -> must be rejected & counted
        bad = unitree_hg_msg_dds__LowState_()
        bad.mode_machine = 5
        bad.crc = 0xDEADBEEF
        state_pub.Write(bad)
        time.sleep(0.05)

        # 2. Publish valid-CRC LowState -> decoded cleanly
        good = unitree_hg_msg_dds__LowState_()
        good.mode_machine = 5
        good.tick = 777
        good.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
        good.motor_state[3].q = 0.41
        good.crc = int(crc_sdk.Crc(good))

        deadline = time.monotonic() + 2.0
        while transport.latest_state() is None and time.monotonic() < deadline:
            state_pub.Write(good)
            time.sleep(0.02)

        st = transport.latest_state()
        assert st is not None
        assert st.mode_machine == 5 and st.tick == 777
        assert st.q[3] == pytest.approx(0.41, abs=1e-5)
        assert transport.stats()["lowstate_crc_bad"] >= 1

        # 3. Publish MotorCommand -> received LowCmd_ passes SDK CRC
        cmd = MotorCommand(
            q=np.linspace(-0.2, 0.2, N_JOINTS),
            dq=np.zeros(N_JOINTS),
            kp=np.full(N_JOINTS, 40.0),
            kd=np.full(N_JOINTS, 2.0),
            tau=np.zeros(N_JOINTS),
            phase="STANCE",
        )
        deadline = time.monotonic() + 2.0
        while not received_cmds and time.monotonic() < deadline:
            assert transport.write_command(cmd, mode_pr=0, mode_machine=5) is True
            time.sleep(0.02)
        assert received_cmds, "did not receive loopback LowCmd_"
        got = received_cmds[-1]
        assert int(got.crc) == int(crc_sdk.Crc(got))
        assert got.mode_machine == 5
        assert got.motor_cmd[0].mode == 1
        assert got.motor_cmd[29].mode == 0
    finally:
        cmd_sub.Close()
        state_pub.Close()
        transport.close()


def test_unitree_transport_coalesces_lowstate_without_dropping_bad_crc():
    """Rapid LowState bursts must count every good/bad CRC immediately while lazily decoding only the newest frame."""
    import threading
    from g1_teleop.wbc_deploy.unitree_transport import UnitreeSdk2Transport

    ctrl_cfg = load_config("wbc_controller")
    ep = resolve_dds_endpoint(load_config("real_robot"), "sim", domain_id=1, interface="lo", address="127.0.0.1")
    t = UnitreeSdk2Transport.__new__(UnitreeSdk2Transport)
    t.endpoint = ep
    t.button_bits = tuple(ctrl_cfg["remote"]["button_bits"])
    t.read_only = True
    t._rx_lock = threading.Lock()
    t._decode_lock = threading.Lock()
    t._closed = False
    t._cdr_reader = None
    t._pending_msg = None
    t._pending_t_rx = 0.0
    t._latest_state = None
    t._latest_meta_src = None
    t._latest_meta_is_cdr = False
    t._latest_meta = {}
    t._lowstate_received = 0
    t._lowstate_crc_bad = 0
    t._commands_sent = 0
    t._write_errors = 0

    m1 = _FakeLowState(tick=10)
    m1.crc = hg_lowstate_crc(m1)
    bad = _FakeLowState(tick=11)
    bad.crc = hg_lowstate_crc(bad) ^ 0x1
    m2 = _FakeLowState(tick=12)
    m2.motor_state[2].q = np.float32(0.33)
    m2.crc = hg_lowstate_crc(m2)

    t._on_lowstate(m1)
    t._on_lowstate(bad)
    t._on_lowstate(m2)
    assert t.stats()["lowstate_received"] == 2
    assert t.stats()["lowstate_crc_bad"] == 1
    # Still undecoded before first latest_state()/latest_meta() call; once read, returns m2
    st = t.latest_state()
    assert st is not None and st.tick == 12
    assert st.q[2] == pytest.approx(0.33, abs=1e-5)
    assert t.latest_meta()["tick"] == 12


def test_hg_lowstate_cdr_crc_and_decode_parity():
    pytest.importorskip("unitree_sdk2py")
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.utils.crc import CRC
    from g1_teleop.wbc_deploy.unitree_transport import (
        decode_hg_lowstate_cdr,
        decode_hg_lowstate_meta_cdr,
        verify_hg_lowstate_cdr_crc,
    )

    bits = load_config("wbc_controller")["remote"]["button_bits"]
    st = unitree_hg_msg_dds__LowState_()
    st.version = [1, 7]
    st.mode_pr = 1
    st.mode_machine = 5
    st.tick = 4242
    st.imu_state.quaternion = [1.0, 0.01, -0.02, 0.03]
    st.imu_state.gyroscope = [0.1, -0.2, 0.3]
    st.imu_state.accelerometer = [0.0, 0.0, 9.81]
    st.imu_state.rpy = [0.01, 0.02, 0.03]
    st.motor_state[0].q = -0.11
    st.motor_state[0].motorstate = 3
    st.motor_state[5].q = 0.25
    st.motor_state[5].dq = -0.5
    st.motor_state[5].tau_est = 3.5
    st.motor_state[5].temperature = [38, 49]
    st.motor_state[9].motorstate = 2
    st.motor_state[28].q = 0.77
    st.motor_state[28].motorstate = 5
    st.motor_state[28].temperature = [41, 44]
    st.wireless_remote[2] = 0x20
    st.wireless_remote[3] = 0x02
    st.crc = int(CRC().Crc(st))

    cdr = st.serialize()
    assert verify_hg_lowstate_cdr_crc(cdr) is True
    bad_cdr = cdr[:-1] + bytes([cdr[-1] ^ 0xFF])
    assert verify_hg_lowstate_cdr_crc(bad_cdr) is False

    dec = decode_hg_lowstate_cdr(cdr, t_rx_s=9.87, button_bits=bits)
    ref = decode_hg_lowstate(st, t_rx_s=9.87, button_bits=bits)
    assert np.allclose(dec.q, ref.q, atol=1e-6)
    assert np.allclose(dec.dq, ref.dq, atol=1e-6)
    assert np.allclose(dec.tau_est, ref.tau_est, atol=1e-6)
    assert np.array_equal(dec.motor_temp_c, ref.motor_temp_c)
    assert np.array_equal(dec.motor_error, ref.motor_error)
    assert np.allclose(dec.quat_wxyz, ref.quat_wxyz, atol=1e-6)
    assert np.allclose(dec.gyro_body, ref.gyro_body, atol=1e-6)
    assert (dec.mode_machine, dec.tick, dec.buttons) == (ref.mode_machine, ref.tick, ref.buttons)
    meta = decode_hg_lowstate_meta_cdr(cdr)
    assert meta["version"] == [1, 7] and meta["mode_pr"] == 1 and meta["tick"] == 4242
