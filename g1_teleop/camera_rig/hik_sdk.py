"""Ported from g1_imitation/core/r1_hik_capture.py (load_hik_mvs_sdk) and scripts/hik_sync_capture_test.py /
scripts/hik_camera_check.py (check, text, enum_symbol, get_int / get_float / get_bool, get_max, latch_timestamp,
enumerate_devices, ip_text) (git 97c45ce + working tree 2026-11-11). Changes: lazy loading only (nothing touches the
SDK at import time); the vendor Python wrapper is loaded by file location into sys.modules instead of editing the
interpreter's module search path; the SDK root comes from G1T_MVS_SDK_ROOT / MVCAM_SDK_PATH / MVCAM_COMMON_RUNENV or
the vendor default prefix in configs/camera_rig.json (no Windows paths, no LD_LIBRARY_PATH edits, which cannot take
effect after process start); enumeration copies the device-info structs out of SDK memory and is GigE only; typed node
accessors with "try" variants for the settings report; the latch returns the host times around it; the SDK names and
struct fields used here are listed (REQUIRED_*) so a test can check them against the installed wrapper without
loading the library.

Hikrobot MVS SDK access through the ctypes wrapper shipped with the SDK (Samples/64/Python/MvImport).

Input:   the installed MVS SDK; configs/camera_rig.json "sdk" block (environment variable names, vendor default root).
Output:  load_mvs_sdk() -> namespace with every public name of the wrapper modules (MvCamera, MV_FRAME_OUT, ...);
         NodeAccess: typed GenICam node get/set on one opened camera; enumerate_gige_devices(); text / IP helpers.
Units:   as the GenICam nodes (ExposureTime us, Gain dB, timestamps in ticks of GevTimestampTickFrequency Hz).
Time base: latch_timestamp() returns (device ticks, host_before_s, host_after_s), host = host_now_s (CLOCK_MONOTONIC).
Failure: MvsSdkUnavailable if the wrapper cannot be found or loaded (message lists every path tried); MvsError (with the
         SDK status code) when a required call fails; try_* accessors return None instead (settings report only).
Hardware: importing this module never loads the SDK; load_mvs_sdk() loads libMvCameraControl.so but opens no device;
         enumeration (MV_CC_EnumDevices) broadcasts GVCP discovery on every host interface. Only the hardware tools
         call these functions; tests check the symbol lists statically (ast) against the installed wrapper.
Verified: g1_teleop/tests/test_camera_capture.py (lazy import in a fresh interpreter, loader path resolution and the
         sys.modules loading order against a fake wrapper, REQUIRED_* names against /opt/MVS sources via ast).
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
from pathlib import Path
import socket
import struct
import sys
import threading
import time
from types import SimpleNamespace

from ..contracts.conventions import host_now_s

SDK_MODULES = ("MvErrorDefine_const", "PixelType_header", "CameraParams_const", "CameraParams_header",
               "MvCameraControl_class")       # dependency order of the vendor wrapper's top-level imports
IMPORT_SUBDIRS = ("Samples/64/Python/MvImport", "Samples/Python/MvImport")
LIB_SUBDIR = "lib"

# Every vendor name / method / struct field this package uses (checked statically by the tests).
REQUIRED_SDK_SYMBOLS: dict[str, tuple[str, ...]] = {
    "MvCameraControl_class": ("MvCamera",),
    "CameraParams_const": ("MV_GIGE_DEVICE", "MV_ACCESS_Exclusive"),
    "CameraParams_header": ("MV_CC_DEVICE_INFO_LIST", "MV_CC_DEVICE_INFO", "MV_FRAME_OUT", "MVCC_INTVALUE_EX",
                            "MVCC_FLOATVALUE", "MVCC_ENUMVALUE", "MVCC_ENUMENTRY", "MVCC_STRINGVALUE",
                            "MV_ACTION_CMD_INFO", "MV_ACTION_CMD_RESULT_LIST"),
    "MvErrorDefine_const": ("MV_OK", "MV_E_NODATA"),
    "PixelType_header": ("PixelType_Gvsp_BayerRG8", "PixelType_Gvsp_Mono8", "PixelType_Gvsp_BGR8_Packed"),
}
REQUIRED_CAMERA_METHODS: tuple[str, ...] = (
    "MV_CC_Initialize", "MV_CC_Finalize", "MV_CC_GetSDKVersion", "MV_CC_EnumDevices", "MV_CC_CreateHandle",
    "MV_CC_DestroyHandle", "MV_CC_OpenDevice", "MV_CC_CloseDevice", "MV_CC_StartGrabbing", "MV_CC_StopGrabbing",
    "MV_CC_GetImageBuffer", "MV_CC_FreeImageBuffer", "MV_CC_GetIntValueEx", "MV_CC_SetIntValueEx",
    "MV_CC_GetFloatValue", "MV_CC_SetFloatValue", "MV_CC_GetBoolValue", "MV_CC_SetBoolValue", "MV_CC_GetEnumValue",
    "MV_CC_GetEnumEntrySymbolic", "MV_CC_SetEnumValueByString", "MV_CC_GetStringValue", "MV_CC_SetCommandValue",
    "MV_CC_GetOptimalPacketSize", "MV_CC_SetImageNodeNum", "MV_GIGE_IssueActionCommand",
)
REQUIRED_STRUCT_FIELDS: dict[str, tuple[str, ...]] = {
    "_MV_FRAME_OUT_": ("pBufAddr", "stFrameInfo"),
    "_MV_FRAME_OUT_INFO_EX_": ("nWidth", "nHeight", "enPixelType", "nFrameNum", "nDevTimeStampHigh",
                               "nDevTimeStampLow", "nFrameLen", "nLostPacket"),
    "_MV_GIGE_DEVICE_INFO_": ("nCurrentIp", "nCurrentSubNetMask", "chModelName", "chSerialNumber", "nNetExport"),
    "_MV_CC_DEVICE_INFO_": ("nTLayerType", "SpecialInfo"),
    "N19_MV_CC_DEVICE_INFO_3DOT_0E": ("stGigEInfo",),
    "_MV_CC_DEVICE_INFO_LIST_": ("nDeviceNum", "pDeviceInfo"),
    "_MV_ACTION_CMD_INFO_T": ("nDeviceKey", "nGroupKey", "nGroupMask", "bActionTimeEnable", "nActionTime",
                              "pBroadcastAddress", "nTimeOut", "bSpecialNetEnable", "nSpecialNetIP"),
    "_MV_ACTION_CMD_RESULT_T": ("strDeviceAddress", "nStatus"),
    "_MV_ACTION_CMD_RESULT_LIST_T": ("nNumResults", "pResults"),
    "_MVCC_INTVALUE_EX_T": ("nCurValue", "nMax", "nMin", "nInc"),
    "_MVCC_FLOATVALUE_T": ("fCurValue", "fMax", "fMin"),
    "_MVCC_ENUMVALUE_T": ("nCurValue",),
    "_MVCC_ENUMENTRY_T": ("nValue", "chSymbolic"),
    "_MVCC_STRINGVALUE_T": ("chCurValue",),
}
PIXEL_TYPE_SYMBOL = {"BayerRG8": "PixelType_Gvsp_BayerRG8", "Mono8": "PixelType_Gvsp_Mono8",
                     "BGR8": "PixelType_Gvsp_BGR8_Packed"}
# GigE Vision action acknowledge status codes (MV_ACTION_CMD_RESULT.nStatus, CameraParams_header.py comments)
ACTION_STATUS = {0x0000: "success", 0x8001: "not_supported", 0x8013: "not_synchronized_to_master_clock",
                 0x8015: "queue_or_packet_overflow", 0x8016: "scheduled_time_already_past"}

_LOAD_LOCK = threading.Lock()
_SDK: SimpleNamespace | None = None


class MvsSdkUnavailable(RuntimeError):
    """The MVS Python wrapper or its library could not be found / loaded."""


class MvsError(RuntimeError):
    def __init__(self, what: str, code: int):
        self.code = int(code) & 0xFFFFFFFF
        super().__init__(f"{what} failed 0x{self.code:08x}")


# ---- loading ---------------------------------------------------------------------------------------------------------
def candidate_sdk_roots(sdk_cfg: dict | None = None, env: dict | None = None) -> list[Path]:
    """SDK roots in priority order. G1T_MVS_SDK_ROOT (if set) is the ONLY candidate (explicit override)."""
    env = os.environ if env is None else env
    cfg = sdk_cfg or {}
    override = env.get(cfg.get("override_env_var", "G1T_MVS_SDK_ROOT"))
    if override:
        return [Path(override)]
    roots: list[Path] = []
    for var in cfg.get("root_env_vars", ("MVCAM_SDK_PATH",)):
        if env.get(var):
            roots.append(Path(env[var]))
    runenv = env.get(cfg.get("runenv_env_var", "MVCAM_COMMON_RUNENV"))
    if runenv:
        roots.append(Path(runenv).parent)          # MVCAM_COMMON_RUNENV = <root>/lib
    if cfg.get("default_root"):
        roots.append(Path(cfg["default_root"]))
    out: list[Path] = []
    for r in roots:
        if r not in out:
            out.append(r)
    return out


def resolve_mvs_import_dir(sdk_cfg: dict | None = None, env: dict | None = None) -> tuple[Path, Path]:
    """(MvImport directory, library run-environment directory <root>/lib). MvsSdkUnavailable lists what was tried."""
    tried = []
    for root in candidate_sdk_roots(sdk_cfg, env):
        for sub in IMPORT_SUBDIRS:
            d = root / sub
            tried.append(str(d))
            if all((d / f"{m}.py").is_file() for m in SDK_MODULES):
                return d, root / LIB_SUBDIR
    raise MvsSdkUnavailable("Hikrobot MVS Python wrapper not found; tried: " + (", ".join(tried) or "nothing "
                            "(set MVCAM_SDK_PATH or G1T_MVS_SDK_ROOT, or configs/camera_rig.json sdk.default_root)"))


def load_mvs_sdk(sdk_cfg: dict | None = None, env: dict | None = None) -> SimpleNamespace:
    """Load the vendor wrapper once per process and return a namespace of its public names (cached).

    Sets MVCAM_COMMON_RUNENV=<root>/lib in os.environ when it is unset, or always with an explicit G1T_MVS_SDK_ROOT
    (so the override also selects that SDK's library)."""
    global _SDK
    with _LOAD_LOCK:
        if _SDK is not None:
            return _SDK
        import_dir, runenv = resolve_mvs_import_dir(sdk_cfg, env)
        cfg = sdk_cfg or {}
        var = cfg.get("runenv_env_var", "MVCAM_COMMON_RUNENV")
        override = (os.environ if env is None else env).get(cfg.get("override_env_var", "G1T_MVS_SDK_ROOT"))
        # the vendor wrapper builds the library path from os.getenv(var) at import time (the real environment)
        if override or not os.environ.get(var):
            os.environ[var] = str(runenv)
        environ = os.environ
        ns: dict = {"import_dir": str(import_dir)}
        loaded: list[str] = []
        try:
            for name in SDK_MODULES:
                mod = sys.modules.get(name)
                if mod is None:
                    spec = importlib.util.spec_from_file_location(name, import_dir / f"{name}.py")
                    if spec is None or spec.loader is None:
                        raise MvsSdkUnavailable(f"cannot load {import_dir / name}.py")
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[name] = mod             # the wrapper's own `from <module> import *` finds it here
                    loaded.append(name)
                    spec.loader.exec_module(mod)
                elif Path(getattr(mod, "__file__", "")).resolve().parent != import_dir.resolve():
                    raise MvsSdkUnavailable(f"module {name} already imported from {getattr(mod, '__file__', '?')}")
                ns.update({k: v for k, v in vars(mod).items() if not k.startswith("_")})
        except MvsSdkUnavailable:
            for name in loaded:
                sys.modules.pop(name, None)
            raise
        except Exception as e:                         # OSError from LoadLibrary, missing symbols, ...
            for name in loaded:
                sys.modules.pop(name, None)
            ld = os.environ.get("LD_LIBRARY_PATH", "")
            raise MvsSdkUnavailable(f"loading the MVS wrapper from {import_dir} failed: {e!r} ({var}="
                                    f"{environ.get(var)!r}; LD_LIBRARY_PATH contains {runenv}/64: "
                                    f"{str(runenv / '64') in ld.split(os.pathsep)})") from e
        _SDK = SimpleNamespace(**ns)
        return _SDK


def sdk_loaded() -> bool:
    return _SDK is not None


# ---- small helpers ---------------------------------------------------------------------------------------------------
def check(ret: int, what: str) -> None:
    if int(ret) != 0:
        raise MvsError(what, ret)


def c_text(arr) -> str:
    """NUL-terminated byte array (c_ubyte * n or c_char * n) -> str (GBK, as the vendor samples)."""
    raw = bytes(arr) if isinstance(arr, (bytes, bytearray)) else memoryview(arr).tobytes()
    return raw.split(b"\x00", 1)[0].decode("gbk", errors="replace")


def ip_from_u32(value: int) -> str:
    return socket.inet_ntoa(struct.pack(">I", int(value) & 0xFFFFFFFF))


def u32_from_ip(text: str) -> int:
    return struct.unpack(">I", socket.inet_aton(text))[0]


def broadcast_address(ip: str, netmask: str) -> str:
    """Directed broadcast of the camera subnet (Action commands are broadcast to the cameras' subnet)."""
    i, m = u32_from_ip(ip), u32_from_ip(netmask)
    return ip_from_u32((i & m) | (~m & 0xFFFFFFFF))


def enumerate_gige_devices(sdk: SimpleNamespace, *, retries: int = 20, wait_s: float = 0.5) -> list:
    """GigE devices visible to the SDK (copies of MV_CC_DEVICE_INFO). Broadcasts GVCP discovery on every interface."""
    for _ in range(max(1, int(retries))):
        devs = sdk.MV_CC_DEVICE_INFO_LIST()
        check(sdk.MvCamera.MV_CC_EnumDevices(sdk.MV_GIGE_DEVICE, devs), "MV_CC_EnumDevices")
        if devs.nDeviceNum:
            out = []
            for i in range(int(devs.nDeviceNum)):
                info = sdk.MV_CC_DEVICE_INFO()
                ctypes.memmove(ctypes.byref(info), devs.pDeviceInfo[i], ctypes.sizeof(info))
                out.append(info)
            return out
        time.sleep(wait_s)
    return []


def gige_identity(info) -> dict:
    g = info.SpecialInfo.stGigEInfo
    return {"serial": c_text(g.chSerialNumber), "model": c_text(g.chModelName), "ip": ip_from_u32(g.nCurrentIp),
            "netmask": ip_from_u32(g.nCurrentSubNetMask), "host_nic_ip": ip_from_u32(g.nNetExport)}


class NodeAccess:
    """Typed GenICam node access on one opened MvCamera. set_* / get_* raise MvsError; try_* return None.
    Every node access of one camera is serialised by a per-camera lock (the Action thread latches camera 0 while the
    main thread may poll PTP status); the grab thread's stream calls (GetImageBuffer) do not take it."""

    def __init__(self, sdk: SimpleNamespace, cam, label: str):
        self.sdk, self.cam, self.label = sdk, cam, label
        self._lock = threading.RLock()

    def _check(self, ret: int, what: str) -> None:
        check(ret, f"{self.label} {what}")

    def get_int_ex(self, key: str):
        v = self.sdk.MVCC_INTVALUE_EX()
        with self._lock:
            self._check(self.cam.MV_CC_GetIntValueEx(key, v), f"get {key}")
        return v

    def get_int(self, key: str) -> int:
        return int(self.get_int_ex(key).nCurValue)

    def get_int_max(self, key: str) -> int:
        return int(self.get_int_ex(key).nMax)

    def set_int(self, key: str, value: int) -> None:
        with self._lock:
            self._check(self.cam.MV_CC_SetIntValueEx(key, int(value)), f"set {key}={value}")

    def get_float_value(self, key: str):
        v = self.sdk.MVCC_FLOATVALUE()
        with self._lock:
            self._check(self.cam.MV_CC_GetFloatValue(key, v), f"get {key}")
        return v

    def get_float(self, key: str) -> float:
        return float(self.get_float_value(key).fCurValue)

    def set_float(self, key: str, value: float) -> None:
        with self._lock:
            self._check(self.cam.MV_CC_SetFloatValue(key, float(value)), f"set {key}={value}")

    def get_bool(self, key: str) -> bool:
        v = ctypes.c_bool(False)
        with self._lock:
            self._check(self.cam.MV_CC_GetBoolValue(key, v), f"get {key}")
        return bool(v.value)

    def set_bool(self, key: str, value: bool) -> None:
        with self._lock:
            self._check(self.cam.MV_CC_SetBoolValue(key, bool(value)), f"set {key}={value}")

    def get_enum_symbol(self, key: str) -> str:
        v = self.sdk.MVCC_ENUMVALUE()
        entry = self.sdk.MVCC_ENUMENTRY()
        with self._lock:
            self._check(self.cam.MV_CC_GetEnumValue(key, v), f"get {key}")
            entry.nValue = v.nCurValue
            self._check(self.cam.MV_CC_GetEnumEntrySymbolic(key, entry), f"symbol of {key}")
        return c_text(entry.chSymbolic)

    def set_enum(self, key: str, symbol: str) -> None:
        with self._lock:
            self._check(self.cam.MV_CC_SetEnumValueByString(key, symbol), f"set {key}={symbol}")

    def get_string(self, key: str) -> str:
        v = self.sdk.MVCC_STRINGVALUE()
        with self._lock:
            self._check(self.cam.MV_CC_GetStringValue(key, v), f"get {key}")
        return c_text(v.chCurValue)

    def command(self, key: str) -> None:
        with self._lock:
            self._check(self.cam.MV_CC_SetCommandValue(key), f"command {key}")

    def try_get(self, kind: str, key: str):
        """kind in int / float / bool / enum / string / float_range; None if the node is missing or unreadable."""
        try:
            if kind == "float_range":
                v = self.get_float_value(key)
                return {"cur": float(v.fCurValue), "min": float(v.fMin), "max": float(v.fMax)}
            return {"int": self.get_int, "float": self.get_float, "bool": self.get_bool,
                    "enum": self.get_enum_symbol, "string": self.get_string}[kind](key)
        except MvsError:
            return None

    def latch_timestamp(self) -> tuple[int, float, float]:
        """(device ticks, host_before_s, host_after_s): the latch happened while GevTimestampControlLatch was in flight
        (the value is read afterwards, outside the host window)."""
        with self._lock:
            h0 = host_now_s()
            self.command("GevTimestampControlLatch")
            h1 = host_now_s()
            return self.get_int("GevTimestampValue"), h0, h1
