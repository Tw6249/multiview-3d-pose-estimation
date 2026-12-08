"""3B 2D keypoint backend (重构方案 §3.2, §3.4): the 3A pipeline (detector, crops, decode, policies) with the RTMW pose
network on TensorRT 10.9 through ONNX Runtime's TensorRT execution provider. New file (no port). Name "3B_trt".

Input / output contract: identical to 3A (perception_3d.backend_ort.OrtRtmwBackend, which this class subclasses):
  FrameBundle + RigCalibration + prior Skeleton3D -> Keypoints2D (uvc in original distorted pixels, confidence 0 for
  unseen / out-of-image points, boxes_xyxy, stage_ms). Units, frames and time base as 3A. Only the pose stage differs;
  the YOLOX detector stays on the 3A CUDA EP path (the on_loss policy makes it rare).
TensorRT: libraries from asset trt10_libs (tensorrt-cu12-libs 10.9.0.34 wheel installed beside the vision runtime;
  outputs/g1_teleop/envs/trt10, the runtime itself is not modified). They are loaded by full path with RTLD_GLOBAL
  before the first TensorRT EP session, so ONNX Runtime's libonnxruntime_providers_tensorrt.so resolves them by
  soname. RTX 5090 = sm_120 needs TensorRT >= 10.8 (checked at load: getInferLibVersion()).
Precision: configs/perception_2d.json trt.precision. "fp16" = TensorRT fp16 kernels for the whole network built from
  the fp32 static-reshape graph. The SimCC-head-in-fp32 mixed precision proposed in 重构方案 §3.2 is NOT implemented
  (the ORT TensorRT EP has no per-layer precision control); fp16 was accepted on measurement instead (see Verified).
  "fp32" = TensorRT fp32 kernels.
Engine cache: outputs/<trt.cache_dir>/<model sha256[:12]>_trt<major.minor.patch>_sm<cc>_<precision>_b<batch>_o<level>/.
  The key covers model bytes, TensorRT version, GPU architecture, precision, static batch and builder level, so an
  engine is never reused for another model, TensorRT or GPU. First build: about 3 min (fp16) / 35 s (fp32), RTX 5090.
Failure: BackendUnavailable (RuntimeError) with the exact missing requirement when the libraries are missing or too old,
  onnxruntime lists no TensorrtExecutionProvider, CUDA is unavailable, or the pose session did not get the TensorRT EP
  as its first provider (no silent fallback to the CUDA / CPU EP).
Verified 2026-11-12 (vision runtime, RTX 5090, GPU otherwise idle): ORT profiling shows the whole RTMW graph in one
  TensorRT kernel (no CUDA / CPU EP nodes). Batch-4 pose network alone: TensorRT fp16 p50 1.13 / p99 1.17 ms, fp32
  3.52 / 3.56 ms (300 runs), vs 3A ORT CUDA fp16 2.03 ms p50 inside the backend. Same 8 MAMMA person crops (216 points
  with confidence >= 0.3 in both) vs the fp32 CPU reference: TensorRT fp16 median 0.0 / p90 0.5 / max 1.5 crop px,
  81.5 % identical bins, |d conf| median 0.0006; TensorRT fp32 max 0.5 crop px; 3A ORT fp16 max 1.0 crop px.
  Whole backend on our rig (15 calibration-session frames x 20 repeats, 812x620 BayerRG8, on_loss policy, detector in
  1 of 300 bundles; tools/bench_perception.py --backend 3A|3B, JSON outputs/g1_teleop/perc_2d/bench/rig_3?_20261112.json):
  pose stage p50 1.24 (3B) vs 2.04 ms (3A), total p50 3.23 / p99 3.59 ms (3B) vs 3.79 / 4.13 ms (3A); every_frame
  total p50 11.13 (3B) vs 12.05 ms (3A): the YOLOX detector (~8 ms for 4 views) dominates when it runs.
  3B vs 3A on the same rig frames, each with its own closed crop loop (diagnostic DLT prior): 1570 2D points with
  confidence >= 0.3 in both, |d| median 0.78 / p90 1.86 px, max 123 px (single outliers where the two closed loops
  cropped differently); 360 diagnostic-DLT 3D points, |d| median 2.55 / p90 5.20 / max 45.9 mm. 重构方案 §3.4 asks for a
  3A/3B 3D difference < 5 mm: met by the median, NOT by the p90 or the max (reported, threshold not changed).
  Tests: g1_teleop/tests/test_perc_2d_trt_probe.py (probe, requirement message, engine-cache key) and
  test_perc_2d_trt_backend.py (contract, whole graph on TensorRT, accuracy on real crops, 2D/3D agreement with 3A).
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys

from ..assets import AssetMissing, asset_entry, asset_path, output_dir, sha256_file
from .backend_ort import (BackendUnavailable, OrtRtmwBackend, OrtRtmwPoseRunner, cuda_driver_status,
                          ensure_model, import_onnxruntime)

BACKEND_NAME = "3B_trt"
TRT_SONAMES = ("libnvinfer.so.10", "libnvinfer_plugin.so.10", "libnvonnxparser.so.10")
MIN_TRT_FOR_SM120 = (10, 8)
REQUIREMENT = ("TensorRT >= 10.8 (Blackwell sm_120 support; CUDA >= 12.8) providing libnvinfer.so.10, "
               "libnvinfer_plugin.so.10 and libnvonnxparser.so.10 (asset trt10_libs: tensorrt-cu12-libs 10.9 wheel "
               "under outputs/g1_teleop/envs/trt10), plus onnxruntime-gpu listing TensorrtExecutionProvider")
PRECISIONS = ("fp16", "fp32")

_LOADED: dict = {}


def _compute_capability() -> tuple[int, int] | None:
    ok, _, _ = cuda_driver_status()
    if not ok:
        return None
    try:
        cuda = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        dev = ctypes.c_int(0)
        if cuda.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return None
        major, minor = ctypes.c_int(0), ctypes.c_int(0)
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, _MINOR = 76
        if cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, dev) != 0 or \
                cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev) != 0:
            return None
        return int(major.value), int(minor.value)
    except OSError:
        return None


def _libs_dir(asset: str) -> Path | None:
    try:
        return asset_path(asset)
    except (AssetMissing, KeyError):
        return None


def load_tensorrt_libraries(asset: str = "trt10_libs") -> tuple[int, int, int]:
    """dlopen the TensorRT libraries of `asset` with RTLD_GLOBAL (once per process; ORT's TensorRT provider library then
    finds them by soname). Returns the TensorRT version (major, minor, patch). BackendUnavailable when missing / old.
    The CUDA runtime of the pip nvidia-* packages is loaded first (import_onnxruntime -> ort.preload_dlls)."""
    if "version" in _LOADED:
        return _LOADED["version"]
    import_onnxruntime()
    d = _libs_dir(asset)
    if d is None:
        raise BackendUnavailable(f"3B_trt unavailable: asset {asset!r} not found. Requirement: {REQUIREMENT}")
    handles = {}
    for so in TRT_SONAMES:
        try:
            handles[so] = ctypes.CDLL(str(d / so), mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:
            raise BackendUnavailable(f"3B_trt unavailable: cannot load {d / so}: {exc}. Requirement: {REQUIREMENT}") \
                from exc
    v = int(handles["libnvinfer.so.10"].getInferLibVersion())   # e.g. 100900 = 10.9.0
    version = (v // 10000, (v // 100) % 100, v % 100)
    if version[:2] < MIN_TRT_FOR_SM120:
        raise BackendUnavailable(f"3B_trt unavailable: TensorRT {version} < {MIN_TRT_FOR_SM120}. Requirement: "
                                 f"{REQUIREMENT}")
    _LOADED.update(version=version, handles=handles, dir=str(d))
    return version


def probe_tensorrt(asset: str = "trt10_libs") -> dict:
    """What this machine offers for 3B. Never raises; each failed check stores its error text."""
    out: dict = {"requirement": REQUIREMENT}
    ok, count, name = cuda_driver_status()
    out["cuda_driver"] = {"ready": ok, "devices": count, "device0": name}
    cc = _compute_capability()
    out["compute_capability"] = None if cc is None else f"{cc[0]}.{cc[1]}"
    try:
        import onnxruntime as ort
        provs = list(ort.get_available_providers())
        out["onnxruntime"] = {"version": ort.__version__, "providers": provs,
                              "tensorrt_ep_listed": "TensorrtExecutionProvider" in provs}
    except Exception as exc:  # noqa: BLE001 - probe records, never raises
        out["onnxruntime"] = {"error": repr(exc), "tensorrt_ep_listed": False}
    d = _libs_dir(asset)
    out["libs_asset"] = {"name": asset, "found": d is not None}
    libs = {}
    for so in TRT_SONAMES:
        if d is None:
            libs[so] = f"not loadable: asset {asset!r} missing"
            continue
        try:
            ctypes.CDLL(str(d / so), mode=ctypes.RTLD_GLOBAL)
            libs[so] = "loaded"
        except OSError as exc:
            libs[so] = f"not loadable: {exc}"
    out["tensorrt_libraries"] = libs
    out["tensorrt_libraries_loadable"] = all(v == "loaded" for v in libs.values())
    out["tensorrt_version"] = None
    out["tensorrt_version_ok"] = None
    if out["tensorrt_libraries_loadable"]:
        try:
            v = int(ctypes.CDLL(str(d / "libnvinfer.so.10")).getInferLibVersion())
            ver = (v // 10000, (v // 100) % 100, v % 100)
            out["tensorrt_version"] = ".".join(str(x) for x in ver)
            out["tensorrt_version_ok"] = ver[:2] >= MIN_TRT_FOR_SM120
        except (OSError, AttributeError) as exc:
            out["tensorrt_version"] = f"unknown: {exc!r}"
    out["usable"] = bool(out["onnxruntime"].get("tensorrt_ep_listed") and out["tensorrt_libraries_loadable"]
                         and out["tensorrt_version_ok"] is not False and ok)
    return out


def engine_cache_dir(model_path: Path, trt_version, cc, precision: str, batch: int, level: int, cache_dir: str) -> Path:
    """Engine-cache directory whose name is the full validity key (see module docstring)."""
    if precision not in PRECISIONS:
        raise ValueError(f"trt.precision must be one of {PRECISIONS}, got {precision!r}")
    key = (f"{sha256_file(model_path)[:12]}_trt{'.'.join(str(x) for x in trt_version)}_sm{cc[0]}{cc[1]}_"
           f"{precision}_b{int(batch)}_o{int(level)}")
    return output_dir(*Path(cache_dir).parts, key)


class TrtRtmwBackend(OrtRtmwBackend):
    """3B backend (see module docstring). Same constructor as 3A; `device` must resolve to CUDA."""

    name = BACKEND_NAME
    expected_pose_provider = "TensorrtExecutionProvider"

    def __init__(self, config: dict | None = None, *, device: str | None = None, pose_model: str | None = None,
                 policy=None, detector=None, pose_runner=None) -> None:
        if device == "cpu":
            raise BackendUnavailable("3B_trt needs CUDA (TensorRT); device 'cpu' is the 3A backend's job")
        from .backend_ort import load_perception_2d_config
        config = load_perception_2d_config() if config is None else config
        probe = probe_tensorrt(config.get("trt", {}).get("libs_asset", "trt10_libs"))
        if detector is None or pose_runner is None:
            missing = []
            if not probe["cuda_driver"]["ready"]:
                missing.append(f"CUDA driver not ready ({probe['cuda_driver']['device0']})")
            if not probe["onnxruntime"].get("tensorrt_ep_listed"):
                missing.append("onnxruntime does not list TensorrtExecutionProvider")
            if not probe["tensorrt_libraries_loadable"]:
                bad = [so for so, v in probe["tensorrt_libraries"].items() if v != "loaded"]
                missing.append(f"TensorRT libraries not loadable: {', '.join(bad)}")
            if probe["tensorrt_version_ok"] is False:
                missing.append(f"TensorRT {probe['tensorrt_version']} < "
                               f"{MIN_TRT_FOR_SM120[0]}.{MIN_TRT_FOR_SM120[1]}")
            if missing:
                raise BackendUnavailable(f"3B_trt unavailable: {'; '.join(missing)}. Requirement: {REQUIREMENT}")
        self.probe = probe
        super().__init__(config, device=device or "cuda", pose_model=pose_model, policy=policy, detector=detector,
                         pose_runner=pose_runner)
        if detector is None and not self.use_cuda:
            raise BackendUnavailable("3B_trt needs the CUDA device; it resolved to CPU")

    def _build_pose_runner(self, pm: str, so, pose_prov, cuda_graph: bool):
        """TensorRT EP pose session built from the fp32 static-reshape graph (trt.pose_model); `pm` (the 3A fp16 /
        fp32 ONNX choice) is not used: TensorRT precision comes from trt.precision."""
        del pm, pose_prov, cuda_graph
        tcfg = self.cfg["trt"]
        precision = str(tcfg["precision"])
        if precision not in PRECISIONS:
            raise ValueError(f"trt.precision must be one of {PRECISIONS}, got {precision!r}")
        trt_version = load_tensorrt_libraries(tcfg["libs_asset"])
        cc = _compute_capability()
        if cc is None:
            raise BackendUnavailable("3B_trt: cannot read the GPU compute capability")
        ort = import_onnxruntime()
        pose_path = ensure_model(self.cfg["models"][tcfg["pose_model"]])
        batch = int(self.cfg["runtime"]["static_batch"])
        level = int(tcfg["builder_optimization_level"])
        cache = engine_cache_dir(pose_path, trt_version, cc, precision, batch, level, tcfg["cache_dir"])
        inp = ort.InferenceSession(str(pose_path), providers=["CPUExecutionProvider"]).get_inputs()[0].name
        w, h = self.input_wh
        shape = f"{inp}:{batch}x3x{h}x{w}"
        opts = {"trt_fp16_enable": precision == "fp16", "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(cache), "trt_timing_cache_enable": True,
                "trt_timing_cache_path": str(cache), "trt_builder_optimization_level": level,
                "trt_profile_min_shapes": shape, "trt_profile_max_shapes": shape, "trt_profile_opt_shapes": shape,
                "trt_cuda_graph_enable": bool(tcfg.get("cuda_graph", False))}
        providers = [("TensorrtExecutionProvider", opts), "CUDAExecutionProvider", "CPUExecutionProvider"]
        runner = OrtRtmwPoseRunner(pose_path, so, providers, cuda=True, cuda_graph=True, static_batch=batch,
                                   pose_cfg=self.pose_cfg)
        self.trt_info = {"tensorrt_version": ".".join(str(x) for x in trt_version), "compute_capability": f"{cc[0]}.{cc[1]}",
                         "precision": precision, "static_batch": batch, "builder_optimization_level": level,
                         "engine_cache": str(cache), "model_asset": tcfg["pose_model"],
                         "model_sha256": asset_entry(self.cfg["models"][tcfg["pose_model"]]).get("sha256")}
        return runner, pose_path

    @property
    def engine_files(self) -> list[str]:
        d = self.trt_info.get("engine_cache") if hasattr(self, "trt_info") else None
        return sorted(os.listdir(d)) if d and os.path.isdir(d) else []
