"""perc_2d: 3B TensorRT backend (perception_3d/backend_trt.py) on the GPU: contract, provider placement, accuracy on
real person crops vs the fp32 CPU reference and vs 3A, and 2D/3D agreement with 3A on a recorded rig image set.
Skips without CUDA / TensorRT. Thresholds fixed before the first run (2026-11-12): the 3A fp16 rule for crops (median
<= 1.0, p90 <= 3.0 crop px, |d conf| median <= 0.02); 重构方案 §3.4 3D gate: deviation from 3A < 5 mm (median)."""
from __future__ import annotations

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from g1_teleop.assets import output_dir  # noqa: E402
from g1_teleop.contracts.camera import load_rig_calibration_json  # noqa: E402
from g1_teleop.perception_3d import bench  # noqa: E402
from g1_teleop.perception_3d.backend_ort import OrtRtmwBackend  # noqa: E402
from g1_teleop.perception_3d.backend_trt import TrtRtmwBackend, probe_tensorrt  # noqa: E402
from g1_teleop.perception_3d.interfaces import Keypoint2DBackend  # noqa: E402

from .conftest import require_asset  # noqa: E402

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def trt_backend():
    for name in ("rtmw_m_fp32_onnx", "yolox_tiny_onnx", "trt10_libs"):
        require_asset(name)
    if not probe_tensorrt()["usable"]:
        pytest.skip(f"TensorRT not usable here: {probe_tensorrt()}")
    return TrtRtmwBackend()


@pytest.fixture(scope="module")
def ort_backend():
    return OrtRtmwBackend(device="cuda", pose_model="fp16")


def test_contract_and_whole_graph_on_tensorrt(trt_backend):
    be = trt_backend
    assert isinstance(be, Keypoint2DBackend) and be.name == "3B_trt"
    assert be.providers["pose"][0] == "TensorrtExecutionProvider"
    assert be.providers["detector"][0] == "CUDAExecutionProvider"
    assert be.trt_info["tensorrt_version"].startswith("10.") and be.trt_info["compute_capability"] == "12.0"
    assert any(f.endswith(".engine") for f in be.engine_files)
    rig = bench.synthetic_rig()
    for b in bench.synthetic_bundles(rig, 3):
        k2d = be.infer(b, rig, bench.skeleton_message(bench.standing_skeleton_m(), b.t_capture_s))
        k2d.validate()
        assert k2d.backend == "3B_trt" and k2d.uvc.shape == (4, 27, 3)


def _mamma_crops(be):
    root = require_asset("mamma_raw")
    imgs = []
    for n in ("A001", "B001", "C001", "D001"):
        cap = cv2.VideoCapture(str(root / f"{n}.mp4"))
        ok, img = cap.read()
        cap.release()
        assert ok
        imgs.append(img)
    crops = []
    for i, img in enumerate(imgs):
        boxes, scores = be.detector.detect(img)
        for j in np.argsort(-scores)[:2]:
            crops.append((i, boxes[j]))
    return imgs, crops


def test_accuracy_on_real_person_crops(trt_backend, ort_backend):
    imgs, crops = _mamma_crops(ort_backend)
    assert len(crops) >= 4
    h, w = imgs[0].shape[:2]
    ims, boxes = [imgs[i] for i, _ in crops], [b for _, b in crops]
    ref, cb, _ = OrtRtmwBackend(device="cpu", pose_model="fp32").keypoints_from_boxes(ims, [(w, h)] * len(ims), boxes)
    crop_px = (cb[:, 2] - cb[:, 0]) / 192.0
    report = {"frame": "MAMMA frame 0, 3840x2160", "crops": len(crops), "reference": "fp32 CPU EP",
              "trt": trt_backend.trt_info}
    for label, be in (("3B_trt", trt_backend), ("3A_ort_fp16", ort_backend)):
        uvc, _, _ = be.keypoints_from_boxes(ims, [(w, h)] * len(ims), boxes)
        ok = (uvc[..., 2] >= 0.3) & (ref[..., 2] >= 0.3)
        d = np.linalg.norm(uvc[..., :2] - ref[..., :2], axis=-1) / crop_px[:, None]
        dc = np.abs(uvc[..., 2] - ref[..., 2])
        report[label] = {"points": int(ok.sum()), "d_crop_px": {"median": float(np.median(d[ok])),
                         "p90": float(np.percentile(d[ok], 90)), "max": float(d[ok].max())},
                         "identical_bins_fraction": float(np.mean(d[ok] < 1e-6)),
                         "d_conf": {"median": float(np.median(dc[ok])), "max": float(dc[ok].max())}}
    (output_dir("perc_2d", "tests") / "trt_vs_fp32.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    r = report["3B_trt"]
    assert r["points"] >= 50
    assert r["d_crop_px"]["median"] <= 1.0 and r["d_crop_px"]["p90"] <= 3.0 and r["d_conf"]["median"] <= 0.02


def test_2d_and_3d_agreement_with_3a_on_recorded_rig_images(trt_backend, ort_backend):
    """Calibration-session images of our rig (a person holding the board), resized to the bin2 rig, BayerRG8; the same
    closed crop loop (diagnostic DLT prior) for both backends. 3D = diagnostic DLT of each backend's 2D output."""
    session = require_asset("calib_session_20261110")
    rig = load_rig_calibration_json(require_asset("calib_rig_bin2_20261110"))
    bundles = bench.image_dir_bundles(session / "extrinsics", rig, pixel_format="BayerRG8", input_rb_swapped=True,
                                      max_frames=15)
    d2, d3, n2, n3 = [], [], 0, 0
    for be in (trt_backend, ort_backend):
        be.reset()
    prior_t = prior_o = None
    for b in bundles:
        kt = trt_backend.infer(b, rig, prior_t)
        ko = ort_backend.infer(b, rig, prior_o)
        prior_t, prior_o = bench.diagnostic_dlt_skeleton(kt, rig), bench.diagnostic_dlt_skeleton(ko, rig)
        ok = (kt.uvc[..., 2] >= 0.3) & (ko.uvc[..., 2] >= 0.3)
        n2 += int(ok.sum())
        d2.extend(np.linalg.norm(kt.uvc[..., :2] - ko.uvc[..., :2], axis=-1)[ok].tolist())
        both = prior_t.valid & prior_o.valid
        n3 += int(both.sum())
        d3.extend((np.linalg.norm(prior_t.points_m - prior_o.points_m, axis=1)[both] * 1e3).tolist())
    rep = {"bundles": len(bundles), "points_2d": n2, "d2_px": {"median": float(np.median(d2)),
           "p90": float(np.percentile(d2, 90)), "max": float(np.max(d2))}, "points_3d": n3,
           "d3_mm": {"median": float(np.median(d3)), "p90": float(np.percentile(d3, 90)), "max": float(np.max(d3))}}
    (output_dir("perc_2d", "tests") / "trt_vs_3a_rig.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    assert n2 >= 100 and n3 >= 50, rep
    assert rep["d3_mm"]["median"] < 5.0, rep
