"""Hardware code paths of camera_rig.capture / hik_sdk exercised against a FAKE SDK (ctypes structs carrying the
vendor field names, fake camera methods). Checks the frame copy (ctypes memmove), corrupt-frame detection, tick
conversion, typed node accessors and the Action scheduler (device-time grid, lead, ACK sampling). This is NOT a
hardware test: real SDK behaviour (timing, error codes, thread safety) is only verified on the rig."""
from __future__ import annotations

import ctypes
from ctypes import POINTER, c_bool, c_char, c_char_p, c_float, c_int, c_int64, c_uint, c_ubyte, c_ushort
import threading
from types import SimpleNamespace

import numpy as np

from g1_teleop.camera_rig import hik_sdk
from g1_teleop.camera_rig.capture import ActionConfig, ActionTrigger, HikCamera, action_fire_ticks
from g1_teleop.contracts.conventions import host_now_s

NODATA = 0x80000007
BAYER = 17301513


class _Info(ctypes.Structure):
    _fields_ = [("nWidth", c_ushort), ("nHeight", c_ushort), ("enPixelType", c_int), ("nFrameNum", c_uint),
                ("nDevTimeStampHigh", c_uint), ("nDevTimeStampLow", c_uint), ("nFrameLen", c_uint),
                ("nLostPacket", c_uint)]


class _Frame(ctypes.Structure):
    _fields_ = [("pBufAddr", POINTER(c_ubyte)), ("stFrameInfo", _Info)]


class _IntEx(ctypes.Structure):
    _fields_ = [("nCurValue", c_int64), ("nMax", c_int64), ("nMin", c_int64), ("nInc", c_int64)]


class _Float(ctypes.Structure):
    _fields_ = [("fCurValue", c_float), ("fMax", c_float), ("fMin", c_float)]


class _Enum(ctypes.Structure):
    _fields_ = [("nCurValue", c_uint)]


class _EnumEntry(ctypes.Structure):
    _fields_ = [("nValue", c_uint), ("chSymbolic", c_char * 64)]


class _String(ctypes.Structure):
    _fields_ = [("chCurValue", c_char * 256)]


class _ActInfo(ctypes.Structure):
    _fields_ = [("nDeviceKey", c_uint), ("nGroupKey", c_uint), ("nGroupMask", c_uint), ("bActionTimeEnable", c_uint),
                ("nActionTime", c_int64), ("pBroadcastAddress", c_char_p), ("nTimeOut", c_uint),
                ("bSpecialNetEnable", c_uint), ("nSpecialNetIP", c_uint)]


class _ActResult(ctypes.Structure):
    _fields_ = [("strDeviceAddress", c_ubyte * 16), ("nStatus", c_int)]


class _ActResultList(ctypes.Structure):
    _fields_ = [("nNumResults", c_uint), ("pResults", POINTER(_ActResult))]


def _fake_sdk(**extra) -> SimpleNamespace:
    return SimpleNamespace(MV_FRAME_OUT=_Frame, MV_E_NODATA=NODATA, PixelType_Gvsp_BayerRG8=BAYER,
                           PixelType_Gvsp_Mono8=17301505, PixelType_Gvsp_BGR8_Packed=35127317,
                           MVCC_INTVALUE_EX=_IntEx, MVCC_FLOATVALUE=_Float, MVCC_ENUMVALUE=_Enum,
                           MVCC_ENUMENTRY=_EnumEntry, MVCC_STRINGVALUE=_String, MV_ACTION_CMD_INFO=_ActInfo,
                           MV_ACTION_CMD_RESULT_LIST=_ActResultList, **extra)


class _GrabCam:
    """Delivers a scripted frame list, then NODATA forever (and stops the loop)."""

    def __init__(self, frames, stop):
        self.frames, self.stop, self.freed, self._bufs = list(frames), stop, 0, []

    def MV_CC_GetImageBuffer(self, frame, timeout_ms):
        if not self.frames:
            self.stop.set()
            return NODATA
        data, w, h, ptype, fnum, ticks, lost = self.frames.pop(0)
        buf = (c_ubyte * len(data)).from_buffer_copy(data)
        self._bufs.append(buf)
        frame.pBufAddr = ctypes.cast(buf, POINTER(c_ubyte))
        i = frame.stFrameInfo
        i.nWidth, i.nHeight, i.enPixelType, i.nFrameNum = w, h, ptype, fnum
        i.nDevTimeStampHigh, i.nDevTimeStampLow = ticks >> 32, ticks & 0xFFFFFFFF
        i.nFrameLen, i.nLostPacket = len(data), lost
        return 0

    def MV_CC_FreeImageBuffer(self, frame):
        self.freed += 1
        return 0


def _bare_camera(sdk, cam, serial="DBX") -> HikCamera:
    c = HikCamera.__new__(HikCamera)            # skip __init__ (it would open a device)
    c._h, c.sdk, c.cam, c.serial = hik_sdk, sdk, cam, serial
    c.stats = {"frames": 0, "grab_timeouts": 0, "grab_errors": 0, "lost_packet_frames": 0,
               "bad_size_or_format": 0, "last_error": None}
    return c


def test_grab_loop_copies_frames_and_flags_corrupt_ones():
    H, W = 4, 6
    rng = np.random.default_rng(0)
    good = [rng.integers(0, 256, H * W, dtype=np.uint8).tobytes() for _ in range(3)]
    t0 = 1_762_000_000_000_000_000                               # ns ticks beyond 2**32
    script = [(good[0], W, H, BAYER, 10, t0, 0),
              (good[1], W, H, BAYER, 11, t0 + 16_666_667, 2),       # lost packets
              (good[2][:-1], W, H, BAYER, 12, t0 + 33_333_333, 0),  # short frame
              (good[2], W, H, 17301505, 13, t0 + 50_000_000, 0),    # wrong pixel type
              (good[2], W, H, BAYER, 14, t0 + 66_666_667, 0)]
    stop = threading.Event()
    cam = _bare_camera(_fake_sdk(), _GrabCam(script, stop))
    recs = []
    cam.grab_loop(recs.append, stop, pixel_format="BayerRG8", image_shape=(H, W), tick_hz=1e9, timeout_ms=1)
    assert [r.frame_num for r in recs] == [10, 11, 12, 13, 14] and cam.cam.freed == 5
    assert recs[0].image.tobytes() == good[0] and recs[4].image.tobytes() == good[2]
    assert [r.image is None for r in recs] == [False, True, True, True, False]
    assert recs[1].lost_packets == 2 and recs[0].dev_timestamp_ticks == t0
    assert recs[4].dev_timestamp_s == (t0 + 66_666_667) / 1e9 and all(r.host_rx_s > 0 for r in recs)
    s = cam.stats
    assert (s["frames"], s["lost_packet_frames"], s["bad_size_or_format"], s["grab_timeouts"]) == (5, 1, 2, 1)
    assert recs[0].image.flags.writeable and recs[0].image.shape == (H, W)


class _NodeCam:
    def __init__(self):
        self.values = {"Width": (812, 1624), "GevTimestampValue": (0, 0)}
        self.floats = {"ExposureTime": 6000.0}
        self.calls = []

    def MV_CC_GetIntValueEx(self, key, v):
        if key not in self.values:
            return 0x80000106
        v.nCurValue, v.nMax = self.values[key]
        return 0

    def MV_CC_SetIntValueEx(self, key, value):
        self.calls.append(("set_int", key, value))
        return 0

    def MV_CC_GetFloatValue(self, key, v):
        v.fCurValue, v.fMin, v.fMax = self.floats.get(key, 0.0), 6.0, 1e7
        return 0 if key in self.floats else 0x80000106

    def MV_CC_GetEnumValue(self, key, v):
        v.nCurValue = 3
        return 0

    def MV_CC_GetEnumEntrySymbolic(self, key, e):
        e.chSymbolic = b"Slave" if e.nValue == 3 else b"?"
        return 0

    def MV_CC_GetBoolValue(self, key, v):
        v.value = True
        return 0

    def MV_CC_SetCommandValue(self, key):
        self.calls.append(("command", key))
        self.values["GevTimestampValue"] = (123456789, 0)
        return 0


def test_node_access_accessors_and_latch():
    cam = _NodeCam()
    n = hik_sdk.NodeAccess(_fake_sdk(), cam, "DBX")
    assert n.get_int("Width") == 812 and n.get_int_max("Width") == 1624
    assert n.get_float("ExposureTime") == 6000.0 and n.get_enum_symbol("GevIEEE1588Status") == "Slave"
    assert n.get_bool("GevIEEE1588") is True
    assert n.try_get("int", "NoSuchNode") is None and n.try_get("float_range", "ExposureTime")["max"] == 1e7
    n.set_int("GevSCPD", 1500)
    assert ("set_int", "GevSCPD", 1500) in cam.calls
    try:
        n.get_int("NoSuchNode")
    except hik_sdk.MvsError as e:
        assert e.code == 0x80000106 and "DBX" in str(e)
    else:
        raise AssertionError("missing node must raise")
    ticks, h0, h1 = n.latch_timestamp()
    assert ticks == 123456789 and h0 <= h1 and ("command", "GevTimestampControlLatch") in cam.calls


class _DeviceClock:
    """Fake PTP clock: ticks = offset + (host - h_base) * (1 + drift) * 1e9."""

    def __init__(self, drift_ppm=300.0):
        self.h_base, self.offset, self.rate = host_now_s(), 1_762_000_000_000_000_000, 1.0 + drift_ppm * 1e-6

    def ticks_at(self, h):
        return self.offset + int(round((h - self.h_base) * self.rate * 1e9))

    def host_at(self, ticks):
        return self.h_base + (ticks - self.offset) / 1e9 / self.rate


def test_action_trigger_schedules_on_the_device_grid_with_the_configured_lead():
    clock = _DeviceClock()
    issued = []

    class _Nodes:
        def latch_timestamp(self):
            h0 = host_now_s()
            t = clock.ticks_at(h0 + 1e-4)
            return t, h0, h0 + 2e-4

    class _MvCamera:
        @staticmethod
        def MV_GIGE_IssueActionCommand(info, results):
            issued.append((int(info.nActionTime), host_now_s(), int(info.nTimeOut)))
            if info.nTimeOut:
                arr = (_ActResult * 4)()
                for a in arr:
                    a.nStatus = 0
                results._keep = arr
                results.nNumResults, results.pResults = 4, ctypes.cast(arr, POINTER(_ActResult))
            return 0

    ref = SimpleNamespace(nodes=_Nodes())
    cfg = ActionConfig(ack_first_n=3, ack_every_n=0, relatch_period_s=0.05)
    trig = ActionTrigger(_fake_sdk(MvCamera=_MvCamera), ref, tick_hz=1e9, fps=60.0, cfg=cfg,
                         broadcast_ip="192.168.100.255", host_nic_ip="192.168.100.1")
    start = trig.prepare()
    stop = threading.Event()
    th = threading.Thread(target=trig.run, args=(stop,))
    th.start()
    threading.Event().wait(0.3 + 0.6)          # start delay 0.3 s + about 36 triggers
    stop.set()
    th.join(5.0)
    assert not th.is_alive() and len(issued) >= 20
    st = trig.stats
    assert st["issued"] == len(issued) and st["issue_errors"] == 0
    ks = [round((t - start) * 60 / 1e9) for t, _, _ in issued]
    assert all(t == action_fire_ticks(start, k, 1e9, 60.0) for (t, _, _), k in zip(issued, ks))   # on the grid
    assert ks == sorted(set(ks))
    margins = np.array([clock.host_at(t) - h for t, h, _ in issued])                # true lead when issued
    assert np.all(margins > 0.0)                                                     # never for a past time
    # never earlier than the half-period lead (sleep overshoot on a loaded host only shortens it)
    assert np.all(margins <= 1 / 120 + 5e-4) and float(np.median(margins)) > cfg.min_lead_s
    assert [to for _, _, to in issued[:4]] == [4, 4, 4, 0]                           # ACKs on the first 3 only
    assert st["ack_status_counts"] == {"success": 12} and st["relatches"] >= 5
    assert st["skipped_late"] + st["issued"] == st["triggers_scheduled"]
