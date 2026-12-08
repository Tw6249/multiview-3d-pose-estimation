"""Ported from g1_imitation/core/s1_vision_tracker.py (RTMW27VisionTracker, compute_aspect_aligned_bbox_cs,
crop_and_resize_affine, _suppress_person_boxes, _ensure_opset12_rtmw_onnx, _ensure_cpu_nms_yolox_onnx,
is_cuda_driver_ready) and scripts/hik_realtime_stream.py (how the live loop drove it) (git 97c45ce + working tree
2026-11-11). Changes: contracts I/O (FrameBundle / RigCalibration / Skeleton3D -> Keypoints2D); Bayer conversion
corrected (perception_3d/debayer.py); explicit detection policies (perception_3d/detection_policy.py); prior crops are
reprojected WITH lens distortion; invalid cameras and views without a person get confidence 0 and NaN pixels instead
of a guessed central crop; CUDA is never silently replaced by CPU when "cuda" is requested; model derivations fail
loudly and are pinned by sha256 (configs/assets_perc_2d.json) instead of silently falling back to the source model;
CUDA-graph batch = number of cameras (old: 6, two padded rows); input normalisation by per-channel lookup table
(bit-identical, 0.35 vs 2.96 ms); prior outlier test split into a horizontal radius and a vertical half-height (the old
3D radius dropped the feet whenever the arms were raised); guarded re-acquisition after a loss (old: largest box per
view, which switched person in multi-person scenes); all parameters in configs/perception_2d.json.

3A 2D keypoint backend (重构方案 §3.1, §3.2): YOLOX-tiny person detection + RTMW-m 133-point SimCC pose network on
ONNX Runtime (CUDA EP, CUDA graph, fp16) -> golden-27 keypoints. Name "3A_ort", implements
perception_3d.interfaces.Keypoint2DBackend.

Input:   contracts FrameBundle (BayerRG8, BGR8 or Mono8; camera order = bundle.camera_serials), RigCalibration
         containing those serials at the bundle's image size, optional prior Skeleton3D (previous 3D result, world W,
         metres, capture time) used ONLY to place crops; no prior point is copied into the output.
Output:  contracts Keypoints2D: uvc (N, 27, 3) = [u, v, confidence] in pixels of the ORIGINAL distorted image of
         each camera; boxes_xyxy (N, 4) = the aspect-aligned crop region fed to RTMW (NaN where no crop ran);
         stage_ms {debayer, detect, crop, pose, decode, total} wall times in ms (host perf_counter).
         backend.last_info holds per-bundle diagnostics (policy reasons, detector views, retries, providers).
Units / frames / time: pixels (OpenCV convention, pixel centres at integers, valid region [0, W) x [0, H));
         confidence in [0, 1] (clipped SimCC score 0.5 (max_x + max_y), not a probability); the prior is compared
         to the bundle by capture time t_capture_s (camera PTP seconds); stage times are host monotonic.
Failure: invalid camera -> confidence 0, u = v = NaN, no detector / pose run. Point outside the image (minus
         image_border_margin_px) or with raw score <= confidence_floor -> confidence 0 (u, v kept). Non-finite network
         output -> confidence 0, u = v = NaN, counted in last_info["nonfinite_points"]. No person found and no
         usable prior box, or a re-acquisition candidate too far from the last known box -> confidence 0
         (on_no_detection = zero_confidence; never another person by default). Image size not matching the rig, unknown
         serial or pixel format -> ValueError. CUDA requested but unavailable -> BackendUnavailable. Derived model
         bytes differing from the manifest -> AssetHashMismatch (never used silently).
Verification: g1_teleop/tests/test_perc_2d_backend.py (contract validation on synthetic images, golden-27 slicing,
         out-of-image and invalid-camera rules, detection policies with a mock detector counting calls, CUDA finite
         outputs, fp16 vs fp32 agreement on a real MAMMA person crop); timing in perception_3d/bench.py.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

from ..assets import AssetHashMismatch, AssetMissing, asset_entry, asset_path, sha256_file
from ..config import REPO_ROOT, load_config
from ..contracts.camera import CameraCalibration, RigCalibration
from ..contracts.keypoints import GOLDEN_27_INDICES, GOLDEN_27_NAMES, NUM_KEYPOINTS, TRUNK, indices
from ..contracts.messages import FrameBundle, Keypoints2D, Skeleton3D
from .debayer import to_bgr8
from .detection_policy import DetectionPolicy, PolicyConfig, PriorAssessment, assess_prior

BACKEND_NAME = "3A_ort"
CONFIG_NAME = "perception_2d"
GOLDEN_IDX = np.asarray(GOLDEN_27_INDICES, dtype=np.int64)
STAGES = ("debayer", "detect", "crop", "pose", "decode", "total")
_TRUNK_IDX = indices(TRUNK)


class BackendUnavailable(RuntimeError):
    """A requested backend / device cannot run here; the message states the exact missing requirement."""


def load_perception_2d_config() -> dict:
    return load_config(CONFIG_NAME)


def apply_overrides(cfg: dict, assignments) -> dict:
    """Copy of `cfg` with "section.key=<json value>" assignments applied (tools' --set; experiments only).
    Unknown sections / keys raise KeyError so a typo never silently runs the default."""
    import copy
    import json
    out = copy.deepcopy(cfg)
    for a in assignments or ():
        path, _, raw = a.partition("=")
        keys = path.split(".")
        if not raw or len(keys) < 2:
            raise ValueError(f"override {a!r} must look like section.key=value")
        node = out
        for k in keys[:-1]:
            node = node[k]
        if keys[-1] not in node:
            raise KeyError(f"override {a!r}: {path} is not a key of configs/perception_2d.json")
        try:
            node[keys[-1]] = json.loads(raw)
        except json.JSONDecodeError:
            node[keys[-1]] = raw
    return out


# ---- CUDA / ONNX Runtime discovery -------------------------------------------------------------------------------------
def cuda_driver_status() -> tuple[bool, int, str]:
    """(ready, device_count, device name or reason) via the CUDA driver API (cuInit); safe without an NVIDIA driver."""
    if sys.platform.startswith("linux") and not Path("/dev/nvidiactl").exists():
        return False, 0, "/dev/nvidiactl missing (NVIDIA kernel driver not loaded)"
    lib_name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
    try:
        cuda = ctypes.CDLL(lib_name)
        if cuda.cuInit(0) != 0:
            return False, 0, f"{lib_name} cuInit(0) failed"
        count = ctypes.c_int(0)
        if cuda.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value <= 0:
            return False, 0, "cuDeviceGetCount returned 0 devices"
        name_buf = ctypes.create_string_buffer(256)
        dev = ctypes.c_int(0)
        cuda.cuDeviceGet(ctypes.byref(dev), 0)
        cuda.cuDeviceGetName(name_buf, 256, dev.value)
        return True, int(count.value), name_buf.value.decode("utf-8", errors="replace")
    except OSError as exc:
        return False, 0, str(exc)


_ORT_PRELOADED = False


def import_onnxruntime(preload_cuda: bool = True):
    """onnxruntime, with the pip CUDA / cuDNN libraries preloaded (ort.preload_dlls) when a CUDA driver is present."""
    global _ORT_PRELOADED
    import onnxruntime as ort   # lazy: heavy, and absent from some runtimes
    if preload_cuda and not _ORT_PRELOADED and hasattr(ort, "preload_dlls") and cuda_driver_status()[0]:
        try:
            ort.preload_dlls(cuda=True, cudnn=True)
        except Exception:   # noqa: BLE001 - a failed preload makes the session fall back to CPU, which the backend
            pass            # constructor turns into BackendUnavailable when CUDA was resolved (never silent)
        _ORT_PRELOADED = True
    return ort


def cuda_ep_available() -> tuple[bool, str]:
    try:
        ort = import_onnxruntime()
    except ImportError as exc:
        return False, f"onnxruntime not importable: {exc}"
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return False, f"onnxruntime {ort.__version__} lists no CUDAExecutionProvider ({ort.get_available_providers()})"
    ok, _, why = cuda_driver_status()
    return (True, why) if ok else (False, why)


# ---- derived models (pinned by sha256 in configs/assets_perc_2d.json) ------------------------------------------------
_RTMW_DROP_NODES = ("Shape_338", "Constant_339", "Constant_340", "Slice_341", "Constant_342", "Concat_343",
                    "Shape_360", "Slice_361", "Concat_362")
_RTMW_RESHAPES = ("Reshape_344", "Reshape_363")


def derive_rtmw_static_reshape(src: Path, dst: Path) -> None:
    """Old _ensure_opset12_rtmw_onnx: opset >= 12 and the two dynamic Shape->Slice->Concat shape subgraphs feeding
    Reshape_344 / Reshape_363 replaced by the constant [0, 0, -1] (same semantics: keep dims 0 and 1, flatten the
    rest), so every node runs on the CUDA EP and the session can be captured as one CUDA graph. Raises instead of
    returning the source model when the graph is not the expected one (the old code fell back silently)."""
    import onnx
    from onnx import numpy_helper
    model = onnx.load(str(src))
    names = {n.name for n in model.graph.node}
    missing = [n for n in _RTMW_DROP_NODES + _RTMW_RESHAPES if n not in names]
    if missing:
        raise ValueError(f"{src.name}: unexpected RTMW graph, nodes {missing} not found")
    if model.opset_import and model.opset_import[0].version < 12:
        model.opset_import[0].version = 12
    const_name = "const_reshape_0_0_m1"
    if not any(init.name == const_name for init in model.graph.initializer):
        model.graph.initializer.append(numpy_helper.from_array(np.array([0, 0, -1], dtype=np.int64), name=const_name))
    keep = []
    for node in model.graph.node:
        if node.name in _RTMW_DROP_NODES:
            continue
        if node.name in _RTMW_RESHAPES and len(node.input) >= 2:
            node.input[1] = const_name
        keep.append(node)
    del model.graph.node[:]
    model.graph.node.extend(keep)
    onnx.checker.check_model(model)
    _atomic_onnx_save(model, dst)


def derive_yolox_prenms(src: Path, dst: Path) -> None:
    """Old _ensure_cpu_nms_yolox_onnx: cut the graph before its single NonMaxSuppression; outputs = NMS inputs
    (boxes (1, A, 4) xyxy in network-input pixels, scores (1, 80, A)); NMS runs on the host (cv2.dnn.NMSBoxes)."""
    import onnx
    import onnx.utils
    model = onnx.load(str(src))
    nms = [n for n in model.graph.node if n.op_type == "NonMaxSuppression"]
    if len(nms) != 1:
        raise ValueError(f"{src.name}: expected exactly one NonMaxSuppression node, found {len(nms)}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp{os.getpid()}")
    onnx.utils.extract_model(str(src), str(tmp), [v.name for v in model.graph.input], list(nms[0].input[:2]))
    os.replace(tmp, dst)


def _atomic_onnx_save(model, dst: Path) -> None:
    import onnx
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp{os.getpid()}")
    onnx.save(model, str(tmp))
    os.replace(tmp, dst)


_DERIVATIONS = {"rtmw_static_reshape": derive_rtmw_static_reshape, "yolox_prenms": derive_yolox_prenms}


def ensure_model(name: str) -> Path:
    """Path of model asset `name`; a derived asset (manifest keys derived_from + derivation) is (re)built from its
    source asset when missing. Wrong bytes -> AssetHashMismatch; missing source or no `onnx` package -> AssetMissing."""
    try:
        return asset_path(name)
    except AssetMissing:
        entry = asset_entry(name)
        if "derived_from" not in entry:
            raise
    src = asset_path(entry["derived_from"])          # verifies the source sha256
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise AssetMissing(f"asset {name!r} must be derived from {entry['derived_from']!r}, needs the onnx "
                           f"package ({exc})") from exc
    dst = REPO_ROOT / entry["path"]
    _DERIVATIONS[entry["derivation"]](src, dst)
    return asset_path(name)


# ---- crop geometry (identical to the old tracker / rtmlib top-down affine) -------------------------------------------
def aspect_aligned_box_cs(box_xyxy, expansion: float, input_wh: tuple[int, int], min_size_px: float = 16.0):
    """[x1, y1, x2, y2] -> (center (2,), scale (2,) = crop size in image pixels with the network aspect ratio,
    expanded box (4,)). Old compute_aspect_aligned_bbox_cs."""
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    w = max(min_size_px, (x2 - x1) * expansion)
    h = max(min_size_px, (y2 - y1) * expansion)
    aspect = float(input_wh[0]) / float(input_wh[1])
    if w > aspect * h:
        h = w / aspect
    elif w < aspect * h:
        w = h * aspect
    return (np.array([cx, cy]), np.array([w, h]),
            np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]))


def crop_affine(img: np.ndarray, center: np.ndarray, scale: np.ndarray, input_wh: tuple[int, int]) -> np.ndarray:
    """Affine crop of (center, scale) into (H_in, W_in, 3) (old crop_and_resize_affine; zero border)."""
    import cv2
    w_in, h_in = int(input_wh[0]), int(input_wh[1])
    cx, cy = float(center[0]), float(center[1])
    sw, sh = float(scale[0]), float(scale[1])
    src = np.array([[cx, cy], [cx, cy - 0.5 * sh], [cx - 0.5 * sw, cy]], dtype=np.float32)
    dst = np.array([[w_in * 0.5, h_in * 0.5], [w_in * 0.5, 0.0], [0.0, h_in * 0.5]], dtype=np.float32)
    return cv2.warpAffine(img, cv2.getAffineTransform(src, dst), (w_in, h_in), flags=cv2.INTER_LINEAR)


def decode_simcc(simcc_x: np.ndarray, simcc_y: np.ndarray, centers: np.ndarray, scales: np.ndarray,
                 input_wh: tuple[int, int], split_ratio: float):
    """Golden-27 SimCC decode (old infer_batch_from_bboxes / rtmlib get_simcc_maximum): slice the 27 golden points
    of the 133, argmax per axis, score = 0.5 (max_x + max_y), map crop bins back to image pixels.
    simcc_x (B, 133, Wx), simcc_y (B, 133, Wy) -> u, v, raw_score each (B, 27) float64."""
    sx = np.asarray(simcc_x)[:, GOLDEN_IDX, :]
    sy = np.asarray(simcc_y)[:, GOLDEN_IDX, :]
    xl = np.argmax(sx, axis=2)
    yl = np.argmax(sy, axis=2)
    xv = np.take_along_axis(sx, xl[..., None], axis=2)[..., 0].astype(np.float64)
    yv = np.take_along_axis(sy, yl[..., None], axis=2)[..., 0].astype(np.float64)
    raw = 0.5 * (xv + yv)
    w_in, h_in = float(input_wh[0]), float(input_wh[1])
    c = np.asarray(centers, dtype=np.float64)
    s = np.asarray(scales, dtype=np.float64)
    u = (xl / split_ratio) / w_in * s[:, 0:1] + (c[:, 0:1] - 0.5 * s[:, 0:1])
    v = (yl / split_ratio) / h_in * s[:, 1:2] + (c[:, 1:2] - 0.5 * s[:, 1:2])
    return u, v, raw


def confidence_rules(u: np.ndarray, v: np.ndarray, raw: np.ndarray, image_wh: tuple[int, int],
                     floor: float, margin_px: float) -> np.ndarray:
    """Confidence of one view (27,): clip(raw, 0, 1); 0 if raw <= floor, non-finite, or (u, v) outside
    [margin, W - margin) x [margin, H - margin)."""
    w, h = float(image_wh[0]), float(image_wh[1])
    conf = np.clip(np.where(np.isfinite(raw), raw, 0.0), 0.0, 1.0)
    bad = ~np.isfinite(raw) | (raw <= floor) | ~np.isfinite(u) | ~np.isfinite(v)
    m = max(0.0, float(margin_px))
    with np.errstate(invalid="ignore"):
        oob = (u < m) | (u >= w - m) | (v < m) | (v >= h - m)
    conf[bad | oob] = 0.0
    return conf


# ---- detector ---------------------------------------------------------------------------------------------------------
def suppress_person_boxes(boxes: np.ndarray, scores: np.ndarray, score_threshold: float, iou_threshold: float,
                          max_output: int) -> tuple[np.ndarray, np.ndarray]:
    """Person boxes above score_threshold after NMS (old _suppress_person_boxes)."""
    import cv2
    b = np.asarray(boxes, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    ok = (s > score_threshold) & np.isfinite(s) & np.all(np.isfinite(b), axis=1)
    b, s = b[ok], s[ok]
    if len(b) == 0:
        return np.empty((0, 4)), np.empty((0,))
    xywh = b.copy()
    xywh[:, 2:] -= xywh[:, :2]
    ids = cv2.dnn.NMSBoxes(xywh.tolist(), s.tolist(), float(score_threshold), float(iou_threshold))
    if len(ids) == 0:
        return np.empty((0, 4)), np.empty((0,))
    ids = np.asarray(ids, dtype=np.int64).ravel()[:max_output]
    return b[ids].copy(), s[ids].copy()


class OrtYoloxDetector:
    """YOLOX-tiny (pre-NMS graph) on one BGR image -> person boxes (M, 4) [x1, y1, x2, y2] px and scores (M,)."""

    def __init__(self, model_path: Path, session_options, providers, cfg: dict) -> None:
        ort = import_onnxruntime()
        self.session = ort.InferenceSession(str(model_path), sess_options=session_options, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.input_wh = (int(cfg["input_wh"][0]), int(cfg["input_wh"][1]))
        self.pad_value = int(cfg["pad_value"])
        self.person_class = int(cfg["person_class"])
        self.score_threshold = float(cfg["score_threshold"])
        self.nms_iou = float(cfg["nms_iou_threshold"])
        self.max_candidates = int(cfg["max_candidates"])
        self.calls = 0

    @property
    def providers(self) -> list[str]:
        return self.session.get_providers()

    def warmup(self, runs: int = 3) -> None:
        dummy = np.zeros((1, 3, self.input_wh[1], self.input_wh[0]), dtype=np.float32)
        for _ in range(runs):
            self.session.run(None, {self.input_name: dummy})

    def detect(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import cv2
        self.calls += 1
        h, w = img_bgr.shape[:2]
        in_w, in_h = self.input_wh
        ratio = min(in_h / float(h), in_w / float(w))
        new_w, new_h = int(w * ratio), int(h * ratio)
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if (new_w, new_h) == (in_w, in_h):
            padded = resized
        else:
            padded = np.full((in_h, in_w, 3), self.pad_value, dtype=np.uint8)
            padded[:new_h, :new_w] = resized
        inp = np.ascontiguousarray(padded.transpose(2, 0, 1))[None].astype(np.float32)
        boxes, scores = self.session.run(None, {self.input_name: inp})
        return suppress_person_boxes(np.asarray(boxes[0], dtype=np.float64) / ratio,
                                     np.asarray(scores[0, self.person_class], dtype=np.float64),
                                     self.score_threshold, self.nms_iou, self.max_candidates)


def select_person_box(cands: np.ndarray, scores: np.ndarray, ref_box: np.ndarray | None):
    """Old _detect_bboxes_per_camera choice: one candidate -> it; several -> nearest centre to the reprojected prior
    box if given, else largest area x score; none -> the prior box if given, else None. Returns (box | None, how)."""
    if len(cands) == 1:
        return np.asarray(cands[0], dtype=np.float64), "single"
    if len(cands) >= 2:
        if ref_box is not None:
            ref_c = 0.5 * (ref_box[:2] + ref_box[2:4])
            d = np.linalg.norm(0.5 * (cands[:, :2] + cands[:, 2:4]) - ref_c[None, :], axis=1)
            return np.asarray(cands[int(np.argmin(d))], dtype=np.float64), "nearest_prior"
        area = np.maximum(cands[:, 2] - cands[:, 0], 1.0) * np.maximum(cands[:, 3] - cands[:, 1], 1.0)
        return np.asarray(cands[int(np.argmax(area * scores))], dtype=np.float64), "largest"
    if ref_box is not None:
        return np.asarray(ref_box, dtype=np.float64), "prior_fallback"
    return None, "none"


# ---- pose network -----------------------------------------------------------------------------------------------------
class OrtRtmwPoseRunner:
    """RTMW on ONNX Runtime. preprocess(crops (B, H, W, 3) uint8) -> network input; run(x) -> (simcc_x, simcc_y)
    float32 (B, 133, Wx / Wy). CUDA path: static-batch IOBinding + CUDA graph (old design, batch = static_batch)."""

    def __init__(self, model_path: Path, session_options, providers, *, cuda: bool, cuda_graph: bool,
                 static_batch: int, pose_cfg: dict) -> None:
        ort = import_onnxruntime()
        self.ort = ort
        self.session = ort.InferenceSession(str(model_path), sess_options=session_options, providers=providers)
        meta = self.session.get_inputs()[0]
        self.input_name = meta.name
        self.is_fp16 = "float16" in meta.type
        self.dtype = np.float16 if self.is_fp16 else np.float32
        self.input_wh = (int(pose_cfg["input_wh"][0]), int(pose_cfg["input_wh"][1]))
        self.split_ratio = float(pose_cfg["simcc_split_ratio"])
        self.n_model_kp = int(pose_cfg["num_model_keypoints"])
        self.channel_order = str(pose_cfg["channel_order"])
        if self.channel_order not in ("bgr", "rgb"):
            raise ValueError(f"pose.channel_order must be 'bgr' or 'rgb', got {self.channel_order!r}")
        # (x - mean) / std per network input channel, tabulated for every uint8 value in fp32 then cast to the
        # model dtype: bit-identical to the old per-pixel float32 arithmetic; 0.35 vs 2.96 ms for four 256x192 crops
        # (measured 2026-11-11, vision runtime).
        mean = np.asarray(pose_cfg["mean"], dtype=np.float32).reshape(3, 1)
        std = np.asarray(pose_cfg["std"], dtype=np.float32).reshape(3, 1)
        self.lut = ((np.arange(256, dtype=np.float32)[None, :] - mean) / std).astype(self.dtype)
        # network channel ch reads image channel src_channel[ch] (image = BGR)
        self.src_channel = (2, 1, 0) if self.channel_order == "rgb" else (0, 1, 2)
        self.static_batch = int(static_batch)
        self.graph = None
        on_cuda = cuda and "CUDAExecutionProvider" in self.session.get_providers()
        if on_cuda and cuda_graph:
            w, h = self.input_wh
            wx, wy = int(round(w * self.split_ratio)), int(round(h * self.split_ratio))
            host = np.zeros((self.static_batch, 3, h, w), dtype=self.dtype)
            x_dev = ort.OrtValue.ortvalue_from_numpy(host, "cuda", 0)
            ox = ort.OrtValue.ortvalue_from_shape_and_type((self.static_batch, self.n_model_kp, wx), np.float32, "cuda", 0)
            oy = ort.OrtValue.ortvalue_from_shape_and_type((self.static_batch, self.n_model_kp, wy), np.float32, "cuda", 0)
            binding = self.session.io_binding()
            binding.bind_ortvalue_input(self.input_name, x_dev)
            binding.bind_ortvalue_output("simcc_x", ox)
            binding.bind_ortvalue_output("simcc_y", oy)
            self.graph = {"host": host, "x": x_dev, "binding": binding}

    @property
    def providers(self) -> list[str]:
        return self.session.get_providers()

    def set_channel_order(self, order: str) -> None:
        """Switch the channel order fed to the network ("bgr" | "rgb"); for fixed-crop A/B experiments."""
        if order not in ("bgr", "rgb"):
            raise ValueError(f"channel order must be 'bgr' or 'rgb', got {order!r}")
        self.channel_order = order
        self.src_channel = (2, 1, 0) if order == "rgb" else (0, 1, 2)

    @property
    def max_batch(self) -> int | None:
        """Largest batch per run() call (the CUDA-graph static batch), None = unlimited."""
        return self.static_batch if self.graph is not None else None

    def warmup(self, runs: int) -> None:
        w, h = self.input_wh
        b = self.static_batch if self.graph is not None else max(1, self.static_batch)
        x = np.zeros((b, 3, h, w), dtype=self.dtype)
        for _ in range(max(1, runs)):
            self.run(x)

    def preprocess(self, crops: np.ndarray) -> np.ndarray:
        """(B, H, W, 3) uint8 BGR crops -> (B, 3, H, W) normalised network input in the model dtype. On the CUDA-graph
        path the result is written straight into the host staging buffer of the IOBinding (no extra copy in run())."""
        c = np.asarray(crops)
        if c.dtype != np.uint8 or c.ndim != 4 or c.shape[3] != 3:
            raise ValueError(f"crops must be (B, H, W, 3) uint8, got {c.shape} {c.dtype}")
        b = c.shape[0]
        src = c.transpose(0, 3, 1, 2)
        if self.graph is not None and b <= self.static_batch:
            out = self.graph["host"][:b]
        else:
            out = np.empty(src.shape, dtype=self.dtype)
        for ch in range(3):
            np.take(self.lut[ch], src[:, self.src_channel[ch]], out=out[:, ch])
        return out

    def run(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b = x.shape[0]
        if self.graph is not None and b <= self.static_batch:
            g = self.graph
            if not np.shares_memory(x, g["host"]):
                g["host"][:b] = x
            if b < self.static_batch:
                g["host"][b:] = 0
            g["x"].update_inplace(g["host"])
            self.session.run_with_iobinding(g["binding"])
            g["binding"].synchronize_outputs()
            sx, sy = g["binding"].copy_outputs_to_cpu()
            return sx[:b], sy[:b]
        if self.graph is not None:
            raise ValueError(f"batch {b} exceeds the CUDA-graph static batch {self.static_batch} "
                             "(runtime.static_batch in configs/perception_2d.json)")
        sx, sy = self.session.run(None, {self.input_name: x})
        return sx, sy


# ---- prior crop placement ---------------------------------------------------------------------------------------------
class PriorCropPredictor:
    """Person boxes from the prior Skeleton3D (old _predict_track_bboxes_per_camera / _reproject_3d_bbox / the
    hold of transiently missing joints in update_3d_state), projected with the full OpenCV distortion model.

    update(prior): fold the prior into the held state (bounded hold) and estimate the trunk velocity from the
    previous prior (capture times). predict(t_capture_s, cams, image_wh) -> boxes (N, 4) (NaN where the prior gives
    no box) and n_in_image (N,) = predicted points inside each image."""

    def __init__(self, cfg: dict) -> None:
        radii = cfg["radii_m"]
        self.radii = np.array([float(radii.get(n, radii["default"])) for n in GOLDEN_27_NAMES])
        self.outlier_radius_xy = float(cfg["outlier_radius_xy_m"])
        self.outlier_half_height = float(cfg["outlier_half_height_m"])
        self.outlier_rule = str(cfg.get("outlier_rule", "xy_and_height"))
        if self.outlier_rule not in ("xy_and_height", "legacy_3d_radius"):
            raise ValueError(f"prior.outlier_rule {self.outlier_rule!r} not supported")
        self.min_outlier_pts = int(cfg["min_points_for_outlier_test"])
        self.min_box = float(cfg["min_box_size_px"])
        self.z_min = float(cfg["z_min_m"])
        self.velocity_mode = str(cfg["velocity"])
        if self.velocity_mode not in ("trunk_difference", "none"):
            raise ValueError(f"prior.velocity must be 'trunk_difference' or 'none', got {self.velocity_mode!r}")
        self.max_speed = float(cfg["max_speed_m_s"])
        self.hold_max_s = float(cfg["hold_max_s"])
        self.reset()

    def reset(self) -> None:
        self.pts = np.full((NUM_KEYPOINTS, 3), np.nan)
        self.t_pts = np.full(NUM_KEYPOINTS, np.nan)
        self.t_prior = math.nan
        self.vel = np.zeros(3)
        self._prev_valid_pts: np.ndarray | None = None

    def update(self, prior: Skeleton3D) -> None:
        t = float(prior.t_capture_s)
        if math.isfinite(self.t_prior) and t == self.t_prior:
            return                                            # same prior seen again (retry / repeated call)
        p = np.asarray(prior.points_m, dtype=np.float64)
        valid = np.asarray(prior.valid, dtype=bool) & np.all(np.isfinite(p), axis=1)
        if self.velocity_mode == "trunk_difference" and self._prev_valid_pts is not None and \
                math.isfinite(self.t_prior) and 0.0 < t - self.t_prior <= self.hold_max_s:
            dt = t - self.t_prior
            both = valid[_TRUNK_IDX] & np.all(np.isfinite(self._prev_valid_pts[_TRUNK_IDX]), axis=1)
            if np.any(both):
                d = p[_TRUNK_IDX][both] - self._prev_valid_pts[_TRUNK_IDX][both]
                self.vel = np.clip(np.mean(d, axis=0) / dt, -self.max_speed, self.max_speed)
            else:
                self.vel = np.zeros(3)
        else:
            self.vel = np.zeros(3)
        self.pts[valid] = p[valid]
        self.t_pts[valid] = t
        expired = ~valid & (~np.isfinite(self.t_pts) | (t - self.t_pts > self.hold_max_s))
        self.pts[expired] = np.nan
        self.t_pts[expired] = np.nan
        prev = np.full_like(p, np.nan)
        prev[valid] = p[valid]
        self._prev_valid_pts = prev
        self.t_prior = t

    def predicted_points(self, t_capture_s: float, extrapolate: bool = True) -> np.ndarray:
        dt = float(t_capture_s) - self.t_prior
        dt = dt if (extrapolate and math.isfinite(dt) and dt > 0.0) else 0.0
        return self.pts + self.vel[None, :] * dt

    def age_s(self, t_capture_s: float) -> float:
        """Capture-time age of the last usable prior folded in (inf if none)."""
        return float(t_capture_s) - self.t_prior if math.isfinite(self.t_prior) else math.inf

    def predict(self, t_capture_s: float, cams: list[CameraCalibration], *,
                extrapolate: bool = True) -> tuple[np.ndarray, np.ndarray]:
        import cv2
        n = len(cams)
        boxes = np.full((n, 4), np.nan)
        n_in = np.zeros(n, dtype=np.int64)
        X = self.predicted_points(t_capture_s, extrapolate)
        ok = np.all(np.isfinite(X), axis=1)
        pts, rad = X[ok], self.radii[ok]
        if pts.shape[0] >= self.min_outlier_pts:
            # horizontal radius + vertical half-height around the median (world +Z up). The old single 3D radius of
            # 1.05 m rejected both ankles and all foot points once the arms were raised (MAMMA 120-frame replay
            # 2026-11-11: all feet triangulated in 57/120 frames with the old rule, 109/120 with this one).
            med = np.median(pts, axis=0)
            if self.outlier_rule == "legacy_3d_radius":          # old rule, kept for A/B replays only
                inl = np.linalg.norm(pts - med[None, :], axis=1) <= self.outlier_radius_xy
            else:
                inl = (np.linalg.norm(pts[:, :2] - med[None, :2], axis=1) <= self.outlier_radius_xy) & \
                      (np.abs(pts[:, 2] - med[2]) <= self.outlier_half_height)
            if int(np.sum(inl)) >= self.min_outlier_pts:
                pts, rad = pts[inl], rad[inl]
        if pts.shape[0] == 0:
            return boxes, n_in
        for i, cam in enumerate(cams):
            w, h = cam.image_size_wh
            xc = pts @ cam.R_w2c.T + cam.t_w2c[None, :]
            front = xc[:, 2] > self.z_min
            if not np.any(front):
                continue
            rvec, _ = cv2.Rodrigues(cam.R_w2c)
            uv, _ = cv2.projectPoints(pts[front].reshape(-1, 1, 3), rvec, cam.t_w2c.reshape(3, 1), cam.K, cam.dist)
            uv = uv.reshape(-1, 2)
            z = xc[front, 2]
            u, v = uv[:, 0], uv[:, 1]
            rx = cam.K[0, 0] * rad[front] / z
            ry = cam.K[1, 1] * rad[front] / z
            inside = (u >= 0.0) & (u < float(w)) & (v >= 0.0) & (v < float(h))
            n_in[i] = int(np.sum(inside))
            if n_in[i] >= 3:                                   # old: only in-FOV joints shape the visible box
                u, v, rx, ry = u[inside], v[inside], rx[inside], ry[inside]
            x1 = float(np.clip(np.min(u - rx), 0.0, w - 2.0))
            y1 = float(np.clip(np.min(v - ry), 0.0, h - 2.0))
            x2 = float(np.clip(np.max(u + rx), x1 + self.min_box, w - 1.0))
            y2 = float(np.clip(np.max(v + ry), y1 + self.min_box, h - 1.0))
            boxes[i] = (x1, y1, x2, y2)
        return boxes, n_in


# ---- the backend ------------------------------------------------------------------------------------------------------
@dataclass
class _ViewWork:
    box: np.ndarray | None = None       # person box (pre-expansion), image pixels
    how: str = ""


class OrtRtmwBackend:
    """3A backend (see module docstring). Constructor arguments override configs/perception_2d.json; `detector` and
    `pose_runner` may be injected (tests use counting mocks; no model or GPU is touched then)."""

    name = BACKEND_NAME

    def __init__(self, config: dict | None = None, *, device: str | None = None, pose_model: str | None = None,
                 policy: str | DetectionPolicy | None = None, detector=None, pose_runner=None) -> None:
        cfg = load_perception_2d_config() if config is None else config
        self.cfg = cfg
        rt = cfg["runtime"]
        self.pose_cfg = cfg["pose"]
        self.det_cfg = cfg["detector"]
        self.bayer_mode = cfg["input"]["bayer_mode"]
        if isinstance(policy, DetectionPolicy):
            self.policy = policy
        else:
            self.policy = DetectionPolicy(PolicyConfig.from_dict(cfg["detection_policy"], policy))
        self.prior_predictor = PriorCropPredictor(cfg["prior"])
        self.input_wh = (int(self.pose_cfg["input_wh"][0]), int(self.pose_cfg["input_wh"][1]))
        self.reacquire_max_age_s = float(self.det_cfg.get("reacquire_max_age_s", 0.0))
        self.reacquire_max_dist_box = float(self.det_cfg.get("reacquire_max_dist_box", 1.0))
        self.on_no_detection = str(self.det_cfg["on_no_detection"])
        if self.on_no_detection not in ("zero_confidence", "default_box"):
            raise ValueError(f"detector.on_no_detection {self.on_no_detection!r} not supported")
        self.device = device or rt["device"]
        self.last_info: dict = {}
        if detector is not None and pose_runner is not None:
            self.use_cuda = False
            self.detector, self.pose_runner = detector, pose_runner
            self.model_paths: dict[str, str] = {}
            return
        self.use_cuda = self._resolve_device(self.device)
        pm = pose_model or rt["pose_model"]
        if pm == "auto":
            pm = "fp16" if self.use_cuda else "fp32"
        if pm not in ("fp16", "fp32"):
            raise ValueError(f"pose_model must be auto, fp16 or fp32, got {pm!r}")
        if pm == "fp16" and not self.use_cuda:
            raise ValueError("the fp16 RTMW model is for the CUDA EP; use pose_model fp32 on CPU")
        self.pose_model = pm
        ort = import_onnxruntime()
        so = ort.SessionOptions()
        cpu_threads = int(rt.get("cpu_intra_op_threads", 0)) or max(1, min(12, (os.cpu_count() or 4) // 2))
        so.intra_op_num_threads = 1 if self.use_cuda else cpu_threads
        so.inter_op_num_threads = 1
        if self.use_cuda:
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        algo = str(rt.get("cudnn_conv_algo_search", "HEURISTIC"))
        cuda_graph = bool(rt.get("cuda_graph", True)) and self.use_cuda
        if self.use_cuda:
            pose_prov = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": algo,
                                                    "enable_cuda_graph": "1" if cuda_graph else "0"}),
                         "CPUExecutionProvider"]
            det_prov = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": algo}), "CPUExecutionProvider"]
        else:
            pose_prov = det_prov = ["CPUExecutionProvider"]
        models = cfg["models"]
        det_path = ensure_model(models["detector"])
        if pose_runner is None:
            pose_runner, pose_path = self._build_pose_runner(pm, so, pose_prov, cuda_graph)
        else:
            pose_path = ensure_model(models["pose_fp16" if pm == "fp16" else "pose_fp32"])
        self.model_paths = {"pose": str(pose_path.relative_to(REPO_ROOT)), "detector": str(det_path.relative_to(REPO_ROOT))}
        self.pose_runner = pose_runner
        self.detector = detector or OrtYoloxDetector(det_path, so, det_prov, self.det_cfg)
        if self.use_cuda:
            for label, prov, want in (("pose", self.pose_runner.providers, self.expected_pose_provider),
                                      ("detector", self.detector.providers, "CUDAExecutionProvider")):
                if prov[0] != want:
                    raise BackendUnavailable(f"{label} session did not get the {want} (providers {prov})")
        warm = int(rt.get("warmup_runs", 10))
        if hasattr(self.detector, "warmup"):
            self.detector.warmup(3)
        if hasattr(self.pose_runner, "warmup"):
            self.pose_runner.warmup(warm)
        self.detector.calls = 0

    expected_pose_provider = "CUDAExecutionProvider"   # first provider the pose session must get on the CUDA path

    def _build_pose_runner(self, pm: str, so, pose_prov, cuda_graph: bool):
        """(runner, model path) of the pose network; 3A = ONNX Runtime CUDA / CPU EP. Overridden by 3B (TensorRT)."""
        pose_path = ensure_model(self.cfg["models"]["pose_fp16" if pm == "fp16" else "pose_fp32"])
        runner = OrtRtmwPoseRunner(pose_path, so, pose_prov, cuda=self.use_cuda, cuda_graph=cuda_graph,
                                   static_batch=int(self.cfg["runtime"]["static_batch"]), pose_cfg=self.pose_cfg)
        return runner, pose_path

    @staticmethod
    def _resolve_device(device: str) -> bool:
        if device not in ("auto", "cuda", "cpu"):
            raise ValueError(f"device must be auto, cuda or cpu, got {device!r}")
        if device == "cpu":
            return False
        ok, why = cuda_ep_available()
        if device == "cuda" and not ok:
            raise BackendUnavailable(f"CUDA requested but unavailable: {why}")
        return ok

    @property
    def providers(self) -> dict:
        out = {}
        for label, obj in (("pose", self.pose_runner), ("detector", self.detector)):
            out[label] = list(getattr(obj, "providers", ["mock"]))
        return out

    def reset(self) -> None:
        self.policy.reset()
        self.prior_predictor.reset()
        self.last_info = {}

    # -- main entry --------------------------------------------------------------------------------------------------
    def infer(self, bundle: FrameBundle, rig: RigCalibration, prior: Skeleton3D | None) -> Keypoints2D:
        t0 = time.perf_counter()
        st = {k: 0.0 for k in STAGES}
        calls0 = int(getattr(self.detector, "calls", 0))
        n = bundle.n_cams
        valid = np.asarray(bundle.valid_cam_mask, dtype=bool).copy()
        try:
            cams = [rig.camera(s) for s in bundle.camera_serials]
        except KeyError as exc:
            raise ValueError(f"camera {exc} of the bundle is not in the rig calibration {rig.serials}") from None
        images = np.asarray(bundle.images)
        if images.shape[0] != n:
            raise ValueError(f"bundle has {images.shape[0]} images for {n} cameras")
        for i, cam in enumerate(cams):
            hw = images[i].shape[:2]
            if (hw[1], hw[0]) != tuple(cam.image_size_wh):
                raise ValueError(f"{cam.serial}: image {hw[1]}x{hw[0]} does not match the calibration "
                                 f"{cam.image_size_wh[0]}x{cam.image_size_wh[1]} (rescale the rig first)")
        # 1. pixel format -> BGR8 (valid views only)
        t = time.perf_counter()
        bgr: list[np.ndarray | None] = [to_bgr8(images[i], bundle.pixel_format, self.bayer_mode) if valid[i] else None
                                        for i in range(n)]
        st["debayer"] = _ms(t)
        # 2. prior -> boxes
        t = time.perf_counter()
        pa = assess_prior(prior, bundle.t_capture_s, self.policy.cfg)
        prior_boxes = np.full((n, 4), np.nan)
        n_in = np.zeros(n, dtype=np.int64)
        if pa.usable:
            self.prior_predictor.update(prior)
            prior_boxes, n_in = self.prior_predictor.predict(bundle.t_capture_s, cams)
        box_ok = valid & np.all(np.isfinite(prior_boxes), axis=1) & (n_in >= self.policy.cfg.min_in_image_points)
        reacq = None
        if not pa.usable and 0.0 <= self.prior_predictor.age_s(bundle.t_capture_s) <= self.reacquire_max_age_s:
            rb, rn = self.prior_predictor.predict(bundle.t_capture_s, cams, extrapolate=False)
            reacq = (rb, valid & np.all(np.isfinite(rb), axis=1) & (rn >= self.policy.cfg.min_in_image_points))
        st["crop"] += _ms(t)
        plan = self.policy.plan(valid, pa, box_ok)
        work = [_ViewWork() for _ in range(n)]
        for i in range(n):
            if valid[i] and not plan.detect[i] and np.all(np.isfinite(prior_boxes[i])):
                work[i] = _ViewWork(prior_boxes[i].copy(), "prior")
        # 3. detector where planned
        self._detect_views(plan.detect, bgr, prior_boxes, box_ok, plan.prior_for_selection, work, st, reacq=reacq)
        # 4. crop + pose + decode
        uvc, crop_boxes, n_nonfinite = self._pose_views(bgr, cams, work, st)
        retry = self.policy.retry(plan, uvc[:, :, 2], valid)
        rerun = np.zeros(n, dtype=bool)
        if np.any(retry):
            sub = [_ViewWork() for _ in range(n)]
            # same-bundle re-run: detector boxes only (a miss keeps the first result instead of re-cropping the prior)
            self._detect_views(retry, bgr, prior_boxes, box_ok, False, sub, st, allow_prior_fallback=False)
            rerun = np.array([sub[i].box is not None for i in range(n)])
            if np.any(rerun):
                uvc_r, boxes_r, nf_r = self._pose_views(bgr, cams, sub, st)
                uvc[rerun] = uvc_r[rerun]
                crop_boxes[rerun] = boxes_r[rerun]
                n_nonfinite += nf_r
                for i in np.flatnonzero(rerun):
                    work[i] = _ViewWork(sub[i].box, "retry:" + sub[i].how)
        self.policy.observe(uvc[:, :, 2], valid)
        st["total"] = _ms(t0)
        self.last_info = {
            "policy": self.policy.mode, "pass_index": plan.pass_index, "prior": pa.reason, "prior_age_s": pa.age_s,
            "detect_views": [int(i) for i in np.flatnonzero(plan.detect)],
            "retry_views": [int(i) for i in np.flatnonzero(retry)],
            "rerun_views": [int(i) for i in np.flatnonzero(rerun)],
            "reasons": list(plan.reasons), "crop_source": [w.how for w in work],
            "reacquire_age_s": (self.prior_predictor.age_s(bundle.t_capture_s) if reacq is not None else None),
            "person_boxes": np.array([w.box if w.box is not None else np.full(4, np.nan) for w in work]),
            "prior_boxes": prior_boxes, "prior_in_image_points": n_in, "nonfinite_points": int(n_nonfinite),
            "detector_calls": int(getattr(self.detector, "calls", 0)) - calls0,
            "detector_calls_total": int(getattr(self.detector, "calls", 0)),
        }
        return Keypoints2D(seq=int(bundle.seq), t_capture_s=float(bundle.t_capture_s), uvc=uvc,
                           camera_serials=tuple(bundle.camera_serials), backend=self.name, boxes_xyxy=crop_boxes,
                           stage_ms=st)

    # -- steps -------------------------------------------------------------------------------------------------------
    def _detect_views(self, which: np.ndarray, bgr, prior_boxes, box_ok, use_prior, work, st, *,
                      allow_prior_fallback: bool = True, reacq=None) -> None:
        """Detector on the views in `which`; box choice per select_person_box. A miss falls back to the prior box
        (old TRACK behaviour) when that box is usable; otherwise on_no_detection decides (zero_confidence: no crop;
        default_box: the old fixed central box).

        Re-acquisition (new): when the prior is unusable but the last usable prior is at most
        detector.reacquire_max_age_s old (`reacq` = its boxes without extrapolation), the candidate nearest to that
        box is taken if its centre lies within reacquire_max_dist_box x the box size; otherwise the view gets no crop
        (confidence 0) instead of another person. The old code took the largest box per view, which switched three of
        four MAMMA views to the other person after a one-frame loss and never recovered (120-frame replay 2026-11-11:
        68/120 frames LOST without re-acquisition, 26/120 with it, every loss recovered)."""
        t = time.perf_counter()
        for i in np.flatnonzero(which):
            img = bgr[i]
            if img is None:
                continue
            cands, scores = self.detector.detect(img)
            cands = np.asarray(cands, dtype=np.float64).reshape(-1, 4)
            scores = np.asarray(scores, dtype=np.float64).ravel()
            ref = prior_boxes[i] if (use_prior and box_ok[i]) else None
            if ref is None and reacq is not None and reacq[1][i] and len(cands) > 0:
                rbox = reacq[0][i]
                centres = 0.5 * (cands[:, :2] + cands[:, 2:4])
                d = np.linalg.norm(centres - 0.5 * (rbox[:2] + rbox[2:4])[None, :], axis=1)
                j = int(np.argmin(d))
                size = max(rbox[2] - rbox[0], rbox[3] - rbox[1])
                if d[j] <= self.reacquire_max_dist_box * size:
                    work[i] = _ViewWork(cands[j].copy(), "detector:reacquired")
                else:
                    work[i] = _ViewWork(None, "detector:reacquire_rejected")
                continue
            if ref is None and len(cands) == 0 and box_ok[i] and allow_prior_fallback:
                ref = prior_boxes[i]
            box, how = select_person_box(cands, scores, ref)
            if box is None and self.on_no_detection == "default_box" and allow_prior_fallback:
                h, w = img.shape[:2]
                f = self.det_cfg["legacy_default_box_frac"]
                box, how = np.array([w * f[0], h * f[1], w * f[2], h * f[3]], dtype=np.float64), "default_box"
            work[i] = _ViewWork(box, "detector:" + how)
        st["detect"] += _ms(t)

    def _pose_views(self, bgr, cams, work, st):
        n = len(work)
        uvc = np.zeros((n, NUM_KEYPOINTS, 3))
        uvc[:, :, :2] = np.nan
        crop_boxes = np.full((n, 4), np.nan)
        rows_all = [i for i in range(n) if work[i].box is not None and bgr[i] is not None]
        if not rows_all:
            return uvc, crop_boxes, 0
        mb = getattr(self.pose_runner, "max_batch", None) or len(rows_all)
        nonfinite = 0
        for start in range(0, len(rows_all), mb):
            nonfinite += self._pose_chunk(bgr, cams, work, rows_all[start:start + mb], uvc, crop_boxes, st)
        return uvc, crop_boxes, nonfinite

    def _pose_chunk(self, bgr, cams, work, rows, uvc, crop_boxes, st) -> int:
        t = time.perf_counter()
        exp = float(self.pose_cfg["crop_expansion"])
        min_px = float(self.pose_cfg["min_crop_size_px"])
        w_in, h_in = self.input_wh
        centers = np.zeros((len(rows), 2))
        scales = np.zeros((len(rows), 2))
        crops = np.empty((len(rows), h_in, w_in, 3), dtype=np.uint8)
        for k, i in enumerate(rows):
            c, s, eb = aspect_aligned_box_cs(work[i].box, exp, self.input_wh, min_px)
            centers[k], scales[k], crop_boxes[i] = c, s, eb
            crops[k] = crop_affine(bgr[i], c, s, self.input_wh)
        x = self.pose_runner.preprocess(crops)
        st["crop"] += _ms(t)
        t = time.perf_counter()
        sx, sy = self.pose_runner.run(x)
        st["pose"] += _ms(t)
        t = time.perf_counter()
        u, v, raw = decode_simcc(sx, sy, centers, scales, self.input_wh, float(self.pose_cfg["simcc_split_ratio"]))
        nonfinite = 0
        for k, i in enumerate(rows):
            bad = ~np.isfinite(raw[k])
            nonfinite += int(np.sum(bad))
            conf = confidence_rules(u[k], v[k], raw[k], cams[i].image_size_wh,
                                    float(self.pose_cfg["confidence_floor"]),
                                    float(self.pose_cfg["image_border_margin_px"]))
            uvc[i, :, 0] = np.where(bad, np.nan, u[k])
            uvc[i, :, 1] = np.where(bad, np.nan, v[k])
            uvc[i, :, 2] = conf
        st["decode"] += _ms(t)
        return nonfinite

    def keypoints_from_boxes(self, images_bgr, image_sizes_wh, boxes) -> tuple[np.ndarray, np.ndarray, dict]:
        """Crop + pose + decode on GIVEN person boxes (no detector, no policy, no prior): images_bgr list of
        (H, W, 3) uint8 BGR or None, image_sizes_wh list of (W, H), boxes list of [x1, y1, x2, y2] or None.
        Returns (uvc (N, 27, 3), crop boxes (N, 4), stage_ms). Same confidence rules as infer(). Used for fixed-box
        A/B comparisons (model precision, channel order) and by the replay tool's calibration check."""
        n = len(images_bgr)
        if len(boxes) != n or len(image_sizes_wh) != n:
            raise ValueError("images_bgr, image_sizes_wh and boxes must have the same length")
        st = {k: 0.0 for k in STAGES}
        t0 = time.perf_counter()
        work = [_ViewWork(None if b is None else np.asarray(b, dtype=np.float64), "given") for b in boxes]
        cams = [_SizeOnly(tuple(int(x) for x in wh)) for wh in image_sizes_wh]
        uvc, crop_boxes, _ = self._pose_views(list(images_bgr), cams, work, st)
        st["total"] = _ms(t0)
        return uvc, crop_boxes, st


@dataclass(frozen=True)
class _SizeOnly:
    image_size_wh: tuple[int, int]


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def scaled_rig(rig: RigCalibration, factor: float) -> RigCalibration:
    """Rig for images resized by `factor` (contracts CameraCalibration.scaled per camera)."""
    return RigCalibration(tuple(c.scaled(factor) for c in rig.cameras), rig.source, dict(rig.metadata))


def manifest_sha256(name: str) -> str | None:
    return asset_entry(name).get("sha256")


__all__ = [
    "BACKEND_NAME", "BackendUnavailable", "OrtRtmwBackend", "OrtRtmwPoseRunner", "OrtYoloxDetector",
    "PriorCropPredictor", "aspect_aligned_box_cs", "confidence_rules", "crop_affine", "cuda_driver_status",
    "cuda_ep_available", "decode_simcc", "derive_rtmw_static_reshape", "derive_yolox_prenms", "ensure_model",
    "import_onnxruntime", "load_perception_2d_config", "scaled_rig", "select_person_box", "suppress_person_boxes",
    "sha256_file", "AssetHashMismatch", "AssetMissing", "PriorAssessment",
]
