"""Ported from tests/test_r5_g1_lowlevel.py (test_crc_table_matches_sdk_bitwise_reference_and_layout,
test_remote_buttons_bit_order) (git 97c45ce + working tree 2026-11-11). Changes: imports from
g1_teleop.wbc_deploy.lowcmd (assertions unchanged); NEW: published CRC-32/MPEG-2 check value, frozen vectors
cross-checked against unitree_sdk2py, live SDK CRC parity in the robot runtime (the old code checked parity only at
transport start-up), MotorCommand -> 35-slot field filling.

wbc_core: unitree_hg LowCmd_ words and CRC, remote button bits."""
from __future__ import annotations

import struct

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.messages import MotorCommand
from g1_teleop.wbc_deploy.lowcmd import (
    CRC32_MPEG2_CHECK, HG_LOWCMD_CRC_WORDS, HG_LOWCMD_SIZE, N_MOTOR_IDL, crc32_mpeg2_bytes, fill_hg_lowcmd_message,
    hg_lowcmd_crc, hg_lowcmd_fields, hg_lowcmd_words, parse_remote_buttons, unitree_crc32, unitree_crc32_reference)

CFG = load_config("wbc_controller")


def _cmd(q=None, kp=50.0, kd=2.0) -> MotorCommand:
    z = np.zeros(29)
    return MotorCommand(q=z if q is None else np.asarray(q, float), dq=z, kp=np.full(29, kp), kd=np.full(29, kd),
                        tau=z, phase="STANCE")


def test_crc_table_matches_sdk_bitwise_reference_and_layout():
    rng = np.random.default_rng(0)
    for n in (1, 7, 250):
        words = [int(w) for w in rng.integers(0, 2**32, n, dtype=np.uint64)]
        assert unitree_crc32(words) == unitree_crc32_reference(words)
    z = np.zeros(35)
    words = hg_lowcmd_words(0, 5, [1] * 35, z, z, z, z, z)
    assert HG_LOWCMD_SIZE == 1004 and len(words) == 250 == HG_LOWCMD_CRC_WORDS     # crc word excluded
    assert words[0] == 5 << 8                                                      # mode_pr, mode_machine, 2 pad bytes


def test_crc32_mpeg2_published_check_value_and_word_order():
    assert crc32_mpeg2_bytes(b"123456789") == CRC32_MPEG2_CHECK == 0x0376E6E7     # CRC catalogue check value
    words = [0x31323334, 0x35363738]                                               # b"12345678" as MSB-first words
    assert unitree_crc32(words) == crc32_mpeg2_bytes(b"12345678") == unitree_crc32_reference(words)
    # Chunked updates with non-default initial CRC must stay bit-exact against single-pass reference
    assert crc32_mpeg2_bytes(b"", 0x12345678) == 0x12345678
    c1 = crc32_mpeg2_bytes(b"1234")
    assert crc32_mpeg2_bytes(b"56789", c1) == CRC32_MPEG2_CHECK


def test_frozen_vectors_verified_against_unitree_sdk2py():
    # values computed 2026-11-11 by this module AND by unitree_sdk2py CRC().Crc (crc_amd64.so) in the robot runtime
    assert hg_lowcmd_crc(**hg_lowcmd_fields(_cmd(kp=0.0, kd=0.0), mode_pr=0, mode_machine=5)) == 0x058980D1
    assert hg_lowcmd_crc(**hg_lowcmd_fields(_cmd(q=np.linspace(-1, 1, 29)), mode_pr=0, mode_machine=5)) == 0x4A623468


def test_fields_fill_29_motors_and_leave_the_spare_slots_off():
    q = np.linspace(-1.0, 1.0, 29)
    f = hg_lowcmd_fields(_cmd(q=q, kp=40.0, kd=1.5), mode_pr=0, mode_machine=5)
    assert f["motor_mode"] == [1] * 29 + [0] * 6
    assert np.allclose(f["q"][:29], q) and np.all(np.array(f["q"][29:]) == 0.0)
    assert np.all(np.array(f["kp"][29:]) == 0.0) and f["kd"][0] == 1.5
    words = hg_lowcmd_words(**f)
    raw = struct.pack(f"<{len(words)}I", *words)
    q0 = struct.unpack_from("<f", raw, 4 + 4)[0]                 # motor 0: mode byte + 3 pad, then q (float32)
    assert q0 == np.float32(q[0])
    f2 = dict(f, kp=list(f["kp"]))
    f2["kp"][3] += 1.0
    assert hg_lowcmd_crc(**f2) != hg_lowcmd_crc(**f)
    with pytest.raises(ValueError):
        hg_lowcmd_words(0, 5, [1] * 34, *([np.zeros(35)] * 5))
    bad = MotorCommand(q=np.zeros(28), dq=np.zeros(29), kp=np.zeros(29), kd=np.zeros(29), tau=np.zeros(29), phase="X")
    with pytest.raises(ValueError):
        hg_lowcmd_fields(bad, mode_pr=0, mode_machine=5)


def test_remote_buttons_bit_order():
    bits = CFG["remote"]["button_bits"]
    raw = [0] * 40
    raw[2] = 1 << bits.index("L2")
    raw[3] = 1 << (bits.index("B") - 8)
    assert parse_remote_buttons(raw, bits) == {"L2", "B"}
    assert parse_remote_buttons(None, bits) == frozenset() and parse_remote_buttons([0, 0, 1], bits) == frozenset()


@pytest.mark.robot
def test_crc_parity_with_unitree_sdk2py():
    """Pure computation with the SDK's CRC (ctypes crc_amd64.so); nothing is initialised or published on DDS."""
    pytest.importorskip("unitree_sdk2py")
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.utils.crc import CRC

    rng = np.random.default_rng(7)
    crc = CRC()
    for k in range(20):
        cmd = MotorCommand(q=rng.normal(size=29), dq=rng.normal(size=29), kp=rng.uniform(0, 100, 29),
                           kd=rng.uniform(0, 5, 29), tau=rng.normal(size=29), phase="TRACK")
        fields = hg_lowcmd_fields(cmd, mode_pr=int(k % 2), mode_machine=5)
        msg = unitree_hg_msg_dds__LowCmd_()
        fill_hg_lowcmd_message(msg, fields)
        assert int(crc.Crc(msg)) == hg_lowcmd_crc(**fields)
    assert len(unitree_hg_msg_dds__LowCmd_().motor_cmd) == N_MOTOR_IDL
