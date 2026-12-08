"""GPU inference runtime for whole-body policies (ONNX Runtime CUDA / TensorRT EPs + Jetson native TensorRT).

Input:   backend name 'cpu' | 'cuda' | 'tensorrt';
         - Workstation (x86_64): ONNX Runtime CUDA / TensorRT EP using pip CUDA 12.9 / cuDNN 9.10 wheels and asset
           `trt10_libs` (TensorRT >= 10.8 for RTX 50 Blackwell sm_120).
         - Jetson Orin (aarch64): system CUDA 12.6 / cuDNN 9 / TensorRT >= 10.0 libraries and, when ONNX Runtime lacks
           TensorrtExecutionProvider, native Python `tensorrt` (`>= 10.0`) + `libcudart.so` FP32 engines.
         Engine cache directory: `outputs/g1_teleop/trt_cache/<name>`.
Output:  ONNX Runtime provider lists (or `NativeTrtRunner`), `check_session_providers`, `load_native_trt_runtime`.
Failure: never a silent CPU fallback (ONNX Runtime falls back to CPU when a provider library cannot load):
         GpuRuntimeUnavailable is raised instead, so run_robot exits before any motor is powered.
Verification: g1_teleop/tests/test_sonic_policy.py (fail-closed provider checks, aarch64 system-lib fallback &
         native TensorRT mock tests, plus live GPU parity tests when CUDA / TensorRT is available).
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
from pathlib import Path
import platform
import sys
import sysconfig
import threading
import weakref

import numpy as np

BACKENDS = ("cpu", "cuda", "tensorrt")
TRT_SONAMES = ("libnvinfer.so.10", "libnvinfer_plugin.so.10", "libnvonnxparser.so.10")
TRT_MIN_VERSION = (10, 8)            # Blackwell sm_120 (RTX 50) needs TensorRT >= 10.8
JETSON_TRT_MIN_VERSION = (10, 0)     # Jetson Orin sm_87 (JetPack 6) ships TensorRT 10.3.0
PRIMARY_PROVIDER = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider",
                    "tensorrt": "TensorrtExecutionProvider"}
_JETSON_CUDA_LIB_DIRS = (
    Path("/usr/local/cuda/targets/aarch64-linux/lib"),
    Path("/usr/local/cuda/lib64"),
    Path("/usr/lib/aarch64-linux-gnu"),
)
_JETSON_TRT_LIB_DIRS = (
    Path("/usr/lib/aarch64-linux-gnu"),
    Path("/usr/local/tensorrt/lib"),
)
_CUDA_DEV_ATTR_CC_MAJOR = 75
_CUDA_DEV_ATTR_CC_MINOR = 76
_CUDA_MEMCPY_H2D = 1
_CUDA_MEMCPY_D2H = 2
_STATE: dict = {}


class GpuRuntimeUnavailable(RuntimeError):
    """Requested GPU backend cannot run in this runtime (missing package, library, driver or provider)."""


def _ort():
    import onnxruntime as ort    # lazy: heavy
    return ort


def _is_aarch64() -> bool:
    return platform.machine().lower() in ("aarch64", "arm64")


def _min_trt_version() -> tuple[int, int]:
    return JETSON_TRT_MIN_VERSION if _is_aarch64() else TRT_MIN_VERSION


def _load_cdll_candidates(candidates: list[str | Path]) -> tuple[ctypes.CDLL, str] | None:
    for cand in candidates:
        try:
            lib = ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
            return lib, str(cand)
        except OSError:
            continue
    return None


def _preload_cuda_for_ort(ort) -> None:
    """Preload CUDA/cuDNN shared libraries for ONNX Runtime (pip nvidia-* wheels on x86_64, system libs on Jetson)."""
    if "cuda" in _STATE:
        return
    try:
        ort.preload_dlls(cuda=True, cudnn=True)
        _STATE["cuda"] = "pip"
        return
    except Exception as pip_exc:  # noqa: BLE001
        if not _is_aarch64():
            raise GpuRuntimeUnavailable(f"CUDA/cuDNN preload failed: {pip_exc!r}") from pip_exc
        cudart = _load_cdll_candidates(
            [str(d / "libcudart.so.12") for d in _JETSON_CUDA_LIB_DIRS] + ["libcudart.so.12", "libcudart.so"]
        )
        cudnn = _load_cdll_candidates(
            [str(d / "libcudnn.so.9") for d in _JETSON_CUDA_LIB_DIRS] + ["libcudnn.so.9", "libcudnn.so.8", "libcudnn.so"]
        )
        if cudart is None or cudnn is None:
            raise GpuRuntimeUnavailable(
                f"CUDA/cuDNN preload failed (pip preload: {pip_exc!r}; system cudart={bool(cudart)}, cudnn={bool(cudnn)})"
            ) from pip_exc
        _STATE["cuda"] = f"system:{cudart[1]}"
        _STATE["cuda_handles"] = (cudart[0], cudnn[0])


def _find_trt_libdir() -> Path:
    """Locate TensorRT 10 shared libraries: `trt10_libs` asset first, then Jetson system dirs on aarch64."""
    from ...assets import AssetMissing, asset_path

    asset_err: Exception | None = None
    try:
        libdir = Path(asset_path("trt10_libs"))
        if all((libdir / so).exists() for so in TRT_SONAMES):
            return libdir
    except (AssetMissing, KeyError) as exc:
        asset_err = exc

    if _is_aarch64():
        for d in _JETSON_TRT_LIB_DIRS:
            if d.is_dir() and all((d / so).exists() for so in TRT_SONAMES):
                return d

    msg = f"asset trt10_libs missing: {asset_err}" if asset_err else "trt10_libs incomplete"
    raise GpuRuntimeUnavailable(msg)


def _load_trt_shared_libs() -> tuple[int, int, int]:
    """Load TensorRT 10 C libraries (`TRT_SONAMES`) and verify version >= platform minimum."""
    if "trt_version" in _STATE:
        return _STATE["trt_version"]
    libdir = _find_trt_libdir()
    handles = {}
    for so in TRT_SONAMES:
        try:
            handles[so] = ctypes.CDLL(str(libdir / so), mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:
            raise GpuRuntimeUnavailable(f"cannot dlopen {libdir / so}: {exc}") from exc
    v = int(handles["libnvinfer.so.10"].getInferLibVersion())   # e.g. 100900 = 10.9.0, 100300 = 10.3.0
    ver = (v // 10000, (v // 100) % 100, v % 100)
    min_ver = _min_trt_version()
    if ver[:2] < min_ver:
        raise GpuRuntimeUnavailable(f"TensorRT {ver} < required {min_ver}")
    _STATE["trt_version"] = ver
    _STATE["trt_handles"] = handles           # keep loaded for process lifetime
    return ver


def load_gpu_runtime(backend: str) -> dict:
    """Preload CUDA / cuDNN (and TensorRT for 'tensorrt') for ONNX Runtime providers; fails closed if missing."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown inference backend {backend!r}; expected one of {BACKENDS}")
    if backend == "cpu":
        return {"backend": "cpu"}
    ort = _ort()
    avail = ort.get_available_providers()
    if PRIMARY_PROVIDER[backend] not in avail:
        raise GpuRuntimeUnavailable(
            f"{PRIMARY_PROVIDER[backend]} not in onnxruntime {ort.__version__} providers {avail}; "
            "use outputs/g1_robot/runtime_gpu (scripts/setup_g1_robot_gpu_env.sh)")
    _preload_cuda_for_ort(ort)
    out = {"backend": backend, "onnxruntime": ort.__version__}
    if backend == "tensorrt":
        ver = _load_trt_shared_libs()
        out["tensorrt"] = ".".join(str(x) for x in ver)
    return out


def _import_tensorrt_module():
    """Import Python `tensorrt`, falling back on JetPack aarch64 Python 3.10 to system `dist-packages/tensorrt`."""
    try:
        import tensorrt as trt
        return trt
    except ImportError as exc:
        if _is_aarch64() and sys.version_info[:2] == (3, 10):
            dist_dir = Path("/usr/lib/python3.10/dist-packages")
            if (dist_dir / "tensorrt" / "__init__.py").is_file():
                # Temporarily append system dist-packages at the tail ONLY during this import so venv numpy/scipy win.
                s_dir = str(dist_dir)
                added = s_dir not in sys.path
                if added:
                    sys.path.append(s_dir)
                try:
                    import tensorrt as trt  # type: ignore[import-not-found]
                    return trt
                except ImportError:
                    pass
                finally:
                    if added and s_dir in sys.path:
                        sys.path.remove(s_dir)
        raise GpuRuntimeUnavailable(f"Python 'tensorrt' package unavailable: {exc}") from exc


def _find_cudart_library() -> ctypes.CDLL:
    """Load `libcudart.so.12` / `libcudart.so` from active process maps, venv nvidia wheels, or system CUDA."""
    if "cudart" in _STATE:
        return _STATE["cudart"]

    candidates: list[str | Path] = []
    try:
        for line in Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore").splitlines():
            if "libcudart" in line:
                for tok in line.split():
                    if ".so" in tok:
                        candidates.append(tok)
    except OSError:
        pass

    pure_or_plat = Path(sysconfig.get_path("platlib"))
    nv_cudart_dir = pure_or_plat / "nvidia" / "cuda_runtime" / "lib"
    if nv_cudart_dir.is_dir():
        candidates.extend(sorted(nv_cudart_dir.glob("libcudart.so*")))

    for d in (*_JETSON_CUDA_LIB_DIRS, Path("/usr/local/cuda/lib64")):
        if d.is_dir():
            candidates.extend(sorted(d.glob("libcudart.so*")))
    candidates.extend(("libcudart.so.12", "libcudart.so"))

    loaded = _load_cdll_candidates(candidates)
    if loaded is None:
        raise GpuRuntimeUnavailable("libcudart.so.12 not found in environment or system CUDA paths")
    lib = loaded[0]
    lib.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.cudaGetDeviceCount.restype = ctypes.c_int
    lib.cudaSetDevice.argtypes = [ctypes.c_int]
    lib.cudaSetDevice.restype = ctypes.c_int
    lib.cudaDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    lib.cudaDeviceGetAttribute.restype = ctypes.c_int
    lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cudaStreamCreate.restype = ctypes.c_int
    lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaStreamSynchronize.restype = ctypes.c_int
    lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaStreamDestroy.restype = ctypes.c_int
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int
    lib.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.cudaMemcpyAsync.restype = ctypes.c_int
    lib.cudaGetErrorString.argtypes = [ctypes.c_int]
    lib.cudaGetErrorString.restype = ctypes.c_char_p
    _STATE["cudart"] = lib
    return lib


def _cuda_check(rt: ctypes.CDLL, rc: int, op: str) -> None:
    if int(rc) != 0:
        msg = rt.cudaGetErrorString(int(rc))
        detail = msg.decode("utf-8", errors="replace") if msg else f"code {rc}"
        raise GpuRuntimeUnavailable(f"CUDA {op} failed: {detail} (rc={rc})")


def load_native_trt_runtime(device_id: int = 0) -> dict:
    """Verify native Python TensorRT + CUDA runtime + active GPU device; returns metadata or fails closed."""
    trt = _import_tensorrt_module()
    parts = [int(x) for x in str(trt.__version__).split(".")[:3] if x.isdigit()]
    ver = tuple((parts + [0, 0, 0])[:3])
    min_ver = _min_trt_version()
    if ver[:2] < min_ver:
        raise GpuRuntimeUnavailable(f"TensorRT {ver} < required {min_ver}")

    rt = _find_cudart_library()
    cnt = ctypes.c_int(0)
    _cuda_check(rt, rt.cudaGetDeviceCount(ctypes.byref(cnt)), "cudaGetDeviceCount")
    if int(cnt.value) <= int(device_id):
        raise GpuRuntimeUnavailable(f"Requested CUDA device {device_id} unavailable (count={cnt.value})")
    _cuda_check(rt, rt.cudaSetDevice(int(device_id)), f"cudaSetDevice({device_id})")
    maj, minor = ctypes.c_int(0), ctypes.c_int(0)
    _cuda_check(rt, rt.cudaDeviceGetAttribute(ctypes.byref(maj), _CUDA_DEV_ATTR_CC_MAJOR, int(device_id)),
                "cudaDeviceGetAttribute(CC_MAJOR)")
    _cuda_check(rt, rt.cudaDeviceGetAttribute(ctypes.byref(minor), _CUDA_DEV_ATTR_CC_MINOR, int(device_id)),
                "cudaDeviceGetAttribute(CC_MINOR)")
    return {
        "backend": "tensorrt",
        "provider": "native_trt",
        "tensorrt": str(trt.__version__),
        "compute_capability": f"sm_{int(maj.value)}{int(minor.value)}",
        "device_id": int(device_id),
    }


def _release_cuda_resources(rt: ctypes.CDLL, dev_ptrs: list[ctypes.c_void_p], stream: ctypes.c_void_p | None) -> None:
    for ptr in dev_ptrs:
        if ptr and ptr.value:
            try:
                rt.cudaFree(ptr)
            except Exception:  # noqa: BLE001
                pass
    if stream is not None and stream.value:
        try:
            rt.cudaStreamDestroy(stream)
        except Exception:  # noqa: BLE001
            pass


class NativeTrtRunner:
    """Cached FP32 TensorRT 10.x ONNX runner backed by native `tensorrt` + `libcudart` (no ONNX Runtime TRT EP)."""

    def __init__(
        self,
        onnx_path: Path,
        sha256_hex: str,
        cache_dir: Path,
        *,
        expected_input_shape: tuple[int, ...],
        expected_output_shape: tuple[int, ...],
        device_id: int = 0,
        workspace_bytes: int = 512 << 20,
    ) -> None:
        info = load_native_trt_runtime(device_id=device_id)
        trt = _import_tensorrt_module()
        rt = _find_cudart_library()

        self.runtime_info = info
        self._trt = trt
        self._rt = rt
        self._device_id = int(device_id)
        self._lock = threading.Lock()
        self._bound_tids: set[int] = {threading.get_ident()}
        self._logger = trt.Logger(trt.Logger.WARNING)

        trt_tag = str(info["tensorrt"]).replace(" ", "_")
        sm_cc = str(info["compute_capability"])
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.engine_path = cache_dir / f"{onnx_path.stem}_{sha256_hex[:12]}_trt{trt_tag}_{sm_cc}_fp32.engine"

        engine_bytes = self._load_or_build_engine_bytes(
            onnx_path, self.engine_path, workspace_bytes=int(workspace_bytes),
        )
        self._trt_runtime = trt.Runtime(self._logger)
        self._engine = self._trt_runtime.deserialize_cuda_engine(engine_bytes)
        if self._engine is None:
            raise GpuRuntimeUnavailable(f"Failed to deserialize TensorRT engine {self.engine_path}")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise GpuRuntimeUnavailable(f"Failed to create TensorRT execution context for {self.engine_path}")

        in_names: list[str] = []
        out_names: list[str] = []
        for idx in range(int(self._engine.num_io_tensors)):
            tname = str(self._engine.get_tensor_name(idx))
            mode = self._engine.get_tensor_mode(tname)
            if mode == trt.TensorIOMode.INPUT:
                in_names.append(tname)
            elif mode == trt.TensorIOMode.OUTPUT:
                out_names.append(tname)
        if len(in_names) != 1 or len(out_names) != 1:
            raise ValueError(f"Expected 1 input and 1 output in {onnx_path.name}, got {in_names} / {out_names}")

        self.input_name = in_names[0]
        self.output_name = out_names[0]
        in_shape = tuple(int(d) for d in self._engine.get_tensor_shape(self.input_name))
        out_shape = tuple(int(d) for d in self._engine.get_tensor_shape(self.output_name))
        if in_shape != tuple(expected_input_shape):
            raise ValueError(f"Unexpected TRT input shape {in_shape} in {onnx_path.name}, expected {expected_input_shape}")
        if out_shape != tuple(expected_output_shape):
            raise ValueError(
                f"Unexpected TRT output shape {out_shape} in {onnx_path.name}, expected {expected_output_shape}"
            )
        if np.dtype(trt.nptype(self._engine.get_tensor_dtype(self.input_name))) != np.dtype(np.float32):
            raise ValueError(f"Expected float32 input in {onnx_path.name}")
        if np.dtype(trt.nptype(self._engine.get_tensor_dtype(self.output_name))) != np.dtype(np.float32):
            raise ValueError(f"Expected float32 output in {onnx_path.name}")

        self._h_in = np.zeros(in_shape, dtype=np.float32)
        self._h_out = np.zeros(out_shape, dtype=np.float32)
        self._dev_in = ctypes.c_void_p(0)
        self._dev_out = ctypes.c_void_p(0)
        self._stream = ctypes.c_void_p(0)
        self._dev_ptrs: list[ctypes.c_void_p] = []

        try:
            _cuda_check(rt, rt.cudaStreamCreate(ctypes.byref(self._stream)), "cudaStreamCreate")
            _cuda_check(rt, rt.cudaMalloc(ctypes.byref(self._dev_in), self._h_in.nbytes), "cudaMalloc(input)")
            self._dev_ptrs.append(self._dev_in)
            _cuda_check(rt, rt.cudaMalloc(ctypes.byref(self._dev_out), self._h_out.nbytes), "cudaMalloc(output)")
            self._dev_ptrs.append(self._dev_out)
        except Exception:
            _release_cuda_resources(rt, self._dev_ptrs, self._stream)
            self._dev_ptrs.clear()
            self._stream = ctypes.c_void_p(0)
            raise

        self._context.set_tensor_address(self.input_name, int(self._dev_in.value))
        self._context.set_tensor_address(self.output_name, int(self._dev_out.value))
        self._finalizer = weakref.finalize(self, _release_cuda_resources, rt, list(self._dev_ptrs), self._stream)

    def _load_or_build_engine_bytes(self, onnx_path: Path, engine_path: Path, *, workspace_bytes: int) -> bytes:
        if engine_path.is_file() and engine_path.stat().st_size > 0:
            return engine_path.read_bytes()

        trt = self._trt
        builder = trt.Builder(self._logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, self._logger)
        if not parser.parse_from_file(str(onnx_path)):
            errs = "; ".join(str(parser.get_error(i)) for i in range(int(parser.num_errors)))
            raise GpuRuntimeUnavailable(f"TensorRT OnnxParser failed on {onnx_path}: {errs}")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_bytes))
        # Strict IEEE-754 FP32: avoid FP16 / INT8 / TF32 precision drift relative to CPU ONNX reference.
        for flag_name in ("FP16", "INT8", "TF32"):
            flag = getattr(trt.BuilderFlag, flag_name, None)
            if flag is not None:
                config.clear_flag(flag)

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise GpuRuntimeUnavailable(f"TensorRT failed to build FP32 engine for {onnx_path}")
        raw = bytes(serialized)
        tmp = engine_path.with_suffix(f".engine.tmp.{os.getpid()}")
        tmp.write_bytes(raw)
        os.replace(tmp, engine_path)
        return raw

    def run(self, x: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=np.float32)
        if arr.shape != self._h_in.shape:
            raise ValueError(f"Expected input shape {self._h_in.shape}, got {arr.shape}")
        with self._lock:
            tid = threading.get_ident()
            if tid not in self._bound_tids:
                _cuda_check(self._rt, self._rt.cudaSetDevice(self._device_id), f"cudaSetDevice({self._device_id})")
                self._bound_tids.add(tid)
            np.copyto(self._h_in, arr)
            _cuda_check(
                self._rt,
                self._rt.cudaMemcpyAsync(
                    self._dev_in, ctypes.c_void_p(self._h_in.ctypes.data),
                    self._h_in.nbytes, _CUDA_MEMCPY_H2D, self._stream,
                ),
                "cudaMemcpyAsync(H2D)",
            )
            if not self._context.execute_async_v3(int(self._stream.value)):
                raise GpuRuntimeUnavailable(f"TensorRT execute_async_v3 failed on {self.engine_path.name}")
            _cuda_check(
                self._rt,
                self._rt.cudaMemcpyAsync(
                    ctypes.c_void_p(self._h_out.ctypes.data), self._dev_out,
                    self._h_out.nbytes, _CUDA_MEMCPY_D2H, self._stream,
                ),
                "cudaMemcpyAsync(D2H)",
            )
            _cuda_check(self._rt, self._rt.cudaStreamSynchronize(self._stream), "cudaStreamSynchronize")
            return self._h_out.copy()

    def close(self) -> None:
        if getattr(self, "_finalizer", None) is not None and self._finalizer.alive:
            self._finalizer()


def providers_for(backend: str, *, engine_cache_dir: Path | None = None, device_id: int = 0) -> list:
    """ONNX Runtime provider list for `backend` (fp32 only: TensorRT fp16 changes the policy's numerics)."""
    if backend == "cpu":
        return ["CPUExecutionProvider"]
    cuda = ("CUDAExecutionProvider", {"device_id": int(device_id)})
    if backend == "cuda":
        return [cuda]
    if engine_cache_dir is None:
        raise ValueError("tensorrt backend needs engine_cache_dir")
    Path(engine_cache_dir).mkdir(parents=True, exist_ok=True)
    trt = ("TensorrtExecutionProvider", {
        "device_id": int(device_id),
        "trt_fp16_enable": False,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(engine_cache_dir),
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(engine_cache_dir),
    })
    return [trt, cuda]


def check_session_providers(session, backend: str, what: str) -> None:
    """Raise GpuRuntimeUnavailable if `session` does not run on the requested provider (ORT's silent CPU fallback)."""
    got = list(session.get_providers())
    if not got or got[0] != PRIMARY_PROVIDER[backend]:
        raise GpuRuntimeUnavailable(f"{what}: requested {PRIMARY_PROVIDER[backend]} but session providers are {got}")


def probe_gpu_runtime() -> dict:
    """Which backends load in this runtime (used by scripts/setup_g1_robot_gpu_env.sh and onboard Jetson setup)."""
    res = {}
    for b in BACKENDS:
        try:
            res[b] = {"ok": True, **load_gpu_runtime(b)}
        except Exception as exc:  # noqa: BLE001
            res[b] = {"ok": False, "error": str(exc)}
    try:
        res["tensorrt_native"] = {"ok": True, **load_native_trt_runtime()}
    except Exception as exc:  # noqa: BLE001
        res["tensorrt_native"] = {"ok": False, "error": str(exc)}
    return res
