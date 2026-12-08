"""Ported from g1_imitation/core/r5_g1_lowlevel.py (unitree_hg LowCmd_ wire format, CRC, remote buttons) and the
motor-slot filling of g1_imitation/core/r5_unitree_sdk2_transport.py (UnitreeSdk2Transport.write) (git 97c45ce +
working tree 2026-11-11). Changes: byte-level CRC-32/MPEG-2 exposed (crc32_mpeg2_bytes) so the published check value
can be tested; NEW hg_lowcmd_fields (contracts MotorCommand -> 35-slot arrays) and fill_hg_lowcmd_message (duck-typed
fill of an unitree_sdk2py unitree_hg LowCmd_, no SDK import here). Numerics unchanged.

unitree_hg LowCmd_ wire format and checksum. The G1 uses 35 motor slots: 0..28 = the 29 body joints in SDK order
(contracts.robot_spec), 29..34 unused (mode 0, all zero).
Input   contracts.messages.MotorCommand (q rad, dq rad/s, tau N m, kp N m/rad, kd N m s/rad; SDK order), mode_pr,
        mode_machine (echo of LowState_.mode_machine).
Output  hg_lowcmd_words: the 250 little-endian 32-bit words the CRC covers; hg_lowcmd_crc: the CRC (unsigned int).
Layout  unitree_sdk2py/utils/crc.py (__packFmtHGLowCmd = "<2B2x" + "B3x5fI" * 35 + "5I", 1004 bytes, little-endian,
        4-byte aligned, floats as float32); CRC over every word except the trailing crc word, each word MSB first =
        CRC-32/MPEG-2 (poly 0x04C11DB7, init 0xFFFFFFFF, no reflection, no final xor).
Remote  LowState_.wireless_remote bytes 2..3 (little-endian 16 bits), bit order configs/wbc_controller.json ::
        remote.button_bits (the unitree_mujoco key map; to be checked on the real remote in dry_run).
Time base: none (pure encoding).
Failure behaviour: wrong array lengths raise ValueError; struct.error for values that do not fit the field types.
Verification: g1_teleop/tests/test_wbc_core_lowcmd.py: table CRC == bit-serial port of the SDK's _crc_py; published
        CRC-32/MPEG-2 check value 0x0376E6E7; the old layout vectors; parity with unitree_sdk2py CRC().Crc
        (ctypes crc_amd64.so) in the robot runtime (pure computation, nothing is published).
"""
from __future__ import annotations

import struct
import zlib

import numpy as np

N_MOTOR = 29
N_MOTOR_IDL = 35
HG_LOWCMD_FORMAT = "<2B2x" + "B3x5fI" * N_MOTOR_IDL + "5I"
HG_LOWCMD_SIZE = struct.calcsize(HG_LOWCMD_FORMAT)          # 1004
HG_LOWCMD_CRC_WORDS = HG_LOWCMD_SIZE // 4 - 1               # 250
CRC32_MPEG2_CHECK = 0x0376E6E7                              # CRC-32/MPEG-2 of b"123456789" (CRC catalogue)
_POLY = 0x04C11DB7


_BITREV8 = bytes(int(f"{b:08b}"[::-1], 2) for b in range(256))


def _bitrev32(val: int) -> int:
    return (
        (_BITREV8[val & 0xFF] << 24)
        | (_BITREV8[(val >> 8) & 0xFF] << 16)
        | (_BITREV8[(val >> 16) & 0xFF] << 8)
        | _BITREV8[(val >> 24) & 0xFF]
    )


def unitree_crc32_reference(words: list[int]) -> int:
    """Bit-serial port of unitree_sdk2py CRC._crc_py (kept as the test oracle)."""
    crc = 0xFFFFFFFF
    for current in words:
        bit = 1 << 31
        for _ in range(32):
            crc = (((crc << 1) & 0xFFFFFFFF) ^ _POLY) if crc & 0x80000000 else ((crc << 1) & 0xFFFFFFFF)
            if current & bit:
                crc ^= _POLY
            bit >>= 1
    return crc


def crc32_mpeg2_bytes(data: bytes, crc: int = 0xFFFFFFFF) -> int:
    """Hardware-accelerated CRC-32/MPEG-2 over a byte string (MSB first, no final xor)."""
    # Bit-reversing both input bytes and the register maps non-reflected 0x04C11DB7 to zlib's IEEE CRC-32 HW path.
    raw = bytes(data) if isinstance(data, (bytearray, memoryview)) else data
    c = int(crc) & 0xFFFFFFFF
    if not raw:
        return c
    init_ref = (~_bitrev32(c)) & 0xFFFFFFFF
    out = zlib.crc32(raw.translate(_BITREV8), init_ref)
    return _bitrev32((~out) & 0xFFFFFFFF)


def unitree_crc32(words) -> int:
    """CRC-32/MPEG-2 over each 32-bit word, MSB first (equivalent to unitree_crc32_reference)."""
    return crc32_mpeg2_bytes(struct.pack(f">{len(words)}I", *words))


def _vec(x, n: int, name: str) -> list:
    a = list(x)
    if len(a) != n:
        raise ValueError(f"{name} must have {n} entries, got {len(a)}")
    return a


def hg_lowcmd_words(mode_pr: int, mode_machine: int, motor_mode, q, dq, tau, kp, kd,
                    motor_reserve=None, reserve=(0, 0, 0, 0), crc: int = 0) -> list[int]:
    """Pack a 35-slot unitree_hg LowCmd_ (arrays of length 35) and return the 32-bit words the CRC covers."""
    n = N_MOTOR_IDL
    motor_reserve = [0] * n if motor_reserve is None else motor_reserve
    cols = [_vec(motor_mode, n, "motor_mode"), _vec(q, n, "q"), _vec(dq, n, "dq"), _vec(tau, n, "tau"),
            _vec(kp, n, "kp"), _vec(kd, n, "kd"), _vec(motor_reserve, n, "motor_reserve")]
    vals: list = [int(mode_pr), int(mode_machine)]
    for i in range(n):
        vals += [int(cols[0][i]), float(cols[1][i]), float(cols[2][i]), float(cols[3][i]), float(cols[4][i]),
                 float(cols[5][i]), int(cols[6][i])]
    vals += [int(r) for r in _vec(reserve, 4, "reserve")] + [int(crc)]
    raw = struct.pack(HG_LOWCMD_FORMAT, *vals)
    return list(struct.unpack(f"<{len(raw) // 4 - 1}I", raw[:-4]))


def hg_lowcmd_crc(**fields) -> int:
    return unitree_crc32(hg_lowcmd_words(**fields))


def hg_lowcmd_fields(cmd, *, mode_pr: int, mode_machine: int) -> dict:
    """Keyword arguments of hg_lowcmd_words / hg_lowcmd_crc for a 29-motor MotorCommand: slots 0..28 mode 1 with the
    command values, slots 29..34 mode 0 and zeros (as g1_imitation's transport wrote them)."""
    fields = {"mode_pr": int(mode_pr), "mode_machine": int(mode_machine),
              "motor_mode": [1] * N_MOTOR + [0] * (N_MOTOR_IDL - N_MOTOR)}
    for key in ("q", "dq", "tau", "kp", "kd"):
        v = np.asarray(getattr(cmd, key), dtype=np.float64)
        if v.shape != (N_MOTOR,):
            raise ValueError(f"MotorCommand.{key} must have shape ({N_MOTOR},)")
        fields[key] = [float(x) for x in v] + [0.0] * (N_MOTOR_IDL - N_MOTOR)
    return fields


def fill_hg_lowcmd_message(msg, fields: dict) -> None:
    """Write `fields` (hg_lowcmd_fields output) into an unitree_hg LowCmd_ object (unitree_sdk2py IDL, duck-typed:
    msg.mode_pr, msg.mode_machine, msg.motor_cmd[i].mode/q/dq/tau/kp/kd). The crc field is left to the caller."""
    msg.mode_pr = int(fields["mode_pr"])
    msg.mode_machine = int(fields["mode_machine"])
    for i in range(N_MOTOR_IDL):
        m = msg.motor_cmd[i]
        m.mode = int(fields["motor_mode"][i])
        m.q, m.dq, m.tau = float(fields["q"][i]), float(fields["dq"][i]), float(fields["tau"][i])
        m.kp, m.kd = float(fields["kp"][i]), float(fields["kd"][i])


def parse_remote_buttons(wireless_remote, bit_names) -> frozenset:
    """Buttons pressed in LowState_.wireless_remote (bytes 2..3, bit order `bit_names`)."""
    if wireless_remote is None or len(wireless_remote) < 4:
        return frozenset()
    bits = int(wireless_remote[2]) | (int(wireless_remote[3]) << 8)
    return frozenset(name for i, name in enumerate(bit_names) if bits >> i & 1)
