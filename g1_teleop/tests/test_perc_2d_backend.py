"""perc_2d: 3A ONNX Runtime backend (perception_3d/backend_ort.py).

Model-free tests use a counting mock detector and a mock pose runner; model tests need the vision runtime and the
model assets (missing -> skip, wrong sha256 -> fail); CUDA tests skip without the CUDA EP. The fp16 vs fp32 test writes
its measured pixel differences to outputs/g1_teleop/perc_2d/tests/fp16_vs_fp32.json and prints them.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from g1_teleop.assets import output_dir  # noqa: E402
from g1_teleop.contracts.keypoints import GOLDEN_27_INDICES, KP, NUM_KEYPOINTS  # noqa: E402
from g1_teleop.contracts.messages import FrameBundle  # noqa: E402
from g1_teleop.perception_3d import bench  # noqa: E402
from g1_teleop.perception_3d.backend_ort import (  # noqa: E402
    BackendUnavailable, OrtRtmwBackend, PriorCropPredictor, aspect_aligned_box_cs, confidence_rules, decode_simcc,
    load_perception_2d_config, select_person_box,
)
from g1_teleop.perception_3d.interfaces import Keypoint2DBackend  # noqa: E402

from .conftest import cuda_available, has_module, require_asset  # noqa: E402

W_IN, H_IN, SPLIT = 192, 256, 2.0


# ---- mocks ------------------------------------------------------------------------------------------------------------
class CountingDetector:
    """One person box per image (centre half of the image, or the given boxes); counts calls."""

    def __init__(self, boxes=None, score=0.9):
        self.calls = 0
        self.boxes = boxes
        self.score = score

    def detect(self, img):
        self.calls += 1
        if self.boxes is not None:
            b = np.asarray(self.boxes, dtype=np.float64).reshape(-1, 4)
            return b, np.full(len(b), self.score)
        h, w = img.shape[:2]
        return np.array([[0.3 * w, 0.15 * h, 0.7 * w, 0.95 * h]]), np.array([self.score])


class CentrePoseRunner:
    """Every keypoint at the crop centre with SimCC score `score` (decode then lands on the crop centre)."""
    input_wh = (W_IN, H_IN)
    max_batch = None

    def __init__(self, score=0.9):
        self.score = score
        self.batches = []

    def preprocess(self, crops):
        assert crops.dtype == np.uint8 and crops.shape[1:] == (H_IN, W_IN, 3)
        return crops

    def run(self, x):
        b = x.shape[0]
        self.batches.append(b)
        sx = np.zeros((b, 133, int(W_IN * SPLIT)), np.float32)
        sy = np.zeros((b, 133, int(H_IN * SPLIT)), np.float32)
        sx[:, :, W_IN] = self.score       # bin W_IN -> crop x = W_IN / 2 (centre)
        sy[:, :, H_IN] = self.score
        return sx, sy


def _mock_backend(policy: str, score=0.9, boxes=None) -> OrtRtmwBackend:
    return OrtRtmwBackend(policy=policy, detector=CountingDetector(boxes), pose_runner=CentrePoseRunner(score))


def _bundles(rig, n, fps=60.0, pixel_format="BGR8"):
    return bench.synthetic_bundles(rig, n, pixel_format=pixel_format, fps=fps, n_unique=2)


def _prior(t, state="OK", n_valid=27):
    pts = bench.standing_skeleton_m()
    sk = bench.skeleton_message(pts, t)
    if n_valid < 27:
        sk.points_m[n_valid:] = np.nan
        sk.valid[n_valid:] = False
        sk.n_views[n_valid:] = 0
        sk.reproj_px[n_valid:] = np.nan
    sk.tracking_state = state
    return sk


# ---- pure geometry / decode -------------------------------------------------------------------------------------------
def test_golden27_slicing_equals_contract_indices():
    b = 2
    sx = np.zeros((b, 133, 384), np.float32)
    sy = np.zeros((b, 133, 512), np.float32)
    for k in range(133):                       # model keypoint k peaks at x-bin k, y-bin 2k, score encodes k
        sx[:, k, k] = 0.5 + k / 1000.0
        sy[:, k, 2 * k] = 0.5 + k / 1000.0
    centers = np.array([[W_IN / 2, H_IN / 2]] * b)
    scales = np.array([[W_IN, H_IN]] * b, dtype=np.float64)      # identity crop: image px == crop px
    u, v, raw = decode_simcc(sx, sy, centers, scales, (W_IN, H_IN), SPLIT)
    idx = np.asarray(GOLDEN_27_INDICES)
    assert u.shape == (b, NUM_KEYPOINTS)
    assert np.allclose(u, idx / SPLIT) and np.allclose(v, 2 * idx / SPLIT)
    assert np.allclose(raw, 0.5 + idx / 1000.0)
    assert list(idx[23:]) == [96, 108, 117, 129]


def test_decode_inverts_the_crop_affine():
    box = np.array([300.0, 120.0, 520.0, 560.0])
    c, s, _ = aspect_aligned_box_cs(box, 1.25, (W_IN, H_IN))
    assert math.isclose(s[0] / s[1], W_IN / H_IN)
    img = np.zeros((620, 812, 3), np.uint8)
    target = (410.0, 333.0)
    cv2.circle(img, (int(target[0]), int(target[1])), 3, (255, 255, 255), -1)
    from g1_teleop.perception_3d.backend_ort import crop_affine
    crop = crop_affine(img, c, s, (W_IN, H_IN))
    ys, xs = np.nonzero(crop[..., 0] > 128)
    sx = np.zeros((1, 133, 384), np.float32)
    sy = np.zeros((1, 133, 512), np.float32)
    sx[0, :, int(round(xs.mean() * SPLIT))] = 1.0
    sy[0, :, int(round(ys.mean() * SPLIT))] = 1.0
    u, v, _ = decode_simcc(sx, sy, c[None], s[None], (W_IN, H_IN), SPLIT)
    px_per_crop_px = s[0] / W_IN
    assert abs(u[0, 0] - target[0]) <= px_per_crop_px and abs(v[0, 0] - target[1]) <= px_per_crop_px


def test_confidence_rules_out_of_image_floor_and_nonfinite():
    u = np.array([-1.0, 0.0, 811.9, 812.0, 400.0, 400.0, 400.0, np.nan])
    v = np.array([10.0, 10.0, 10.0, 10.0, 619.9, 620.0, 10.0, 10.0])
    raw = np.array([0.9, 0.9, 1.4, 0.9, 0.7, 0.9, 0.0, 0.9])
    c = confidence_rules(u, v, raw, (812, 620), floor=0.0, margin_px=0.0)
    assert list(c) == [0.0, 0.9, 1.0, 0.0, 0.7, 0.0, 0.0, 0.0]
    c2 = confidence_rules(u, v, np.where(np.arange(8) == 1, np.nan, raw), (812, 620), floor=0.0, margin_px=0.0)
    assert c2[1] == 0.0


def test_select_person_box_rules():
    cands = np.array([[0, 0, 10, 10], [100, 100, 300, 400.0]])
    scores = np.array([0.9, 0.5])
    assert select_person_box(cands, scores, None)[1] == "largest"
    box, how = select_person_box(cands, scores, np.array([0, 0, 12, 12.0]))
    assert how == "nearest_prior" and box[2] == 10
    box, how = select_person_box(np.empty((0, 4)), np.empty(0), np.array([1, 2, 3, 4.0]))
    assert how == "prior_fallback" and list(box) == [1, 2, 3, 4]
    assert select_person_box(np.empty((0, 4)), np.empty(0), None) == (None, "none")


def test_prior_boxes_use_distortion_and_keep_feet_with_raised_arms():
    rig = bench.synthetic_rig()
    pred = PriorCropPredictor(load_perception_2d_config()["prior"])
    pts = bench.standing_skeleton_m()
    raised = pts.copy()
    for side in ("left", "right"):          # hands straight up: the old 1.05 m 3D median rule dropped the feet
        raised[KP[f"{side}_elbow"], 2] = 1.75
        raised[KP[f"{side}_wrist"], 2] = 2.05
        raised[KP[f"{side}_index_mcp"], 2] = 2.15
        raised[KP[f"{side}_pinky_mcp"], 2] = 2.15
    for p in (pts, raised):
        pred.reset()
        pred.update(bench.skeleton_message(p, 1.0))
        boxes, n_in = pred.predict(1.0, list(rig.cameras))
        assert np.all(n_in == 27)
        for cam, box in zip(rig.cameras, boxes):
            rvec, _ = cv2.Rodrigues(cam.R_w2c)
            uv = cv2.projectPoints(p.reshape(-1, 1, 3), rvec, cam.t_w2c, cam.K, cam.dist)[0].reshape(-1, 2)
            assert np.all(uv[:, 0] > box[0]) and np.all(uv[:, 0] < box[2])
            assert np.all(uv[:, 1] > box[1]) and np.all(uv[:, 1] < box[3]), (cam.serial, box, uv[:, 1].max())


def test_prior_velocity_and_bounded_hold():
    pred = PriorCropPredictor(load_perception_2d_config()["prior"])
    p0 = bench.standing_skeleton_m()
    pred.update(bench.skeleton_message(p0, 1.0))
    p1 = p0 + np.array([0.02, 0.0, 0.0])                       # 1.2 m/s forward at 60 Hz
    sk1 = bench.skeleton_message(p1, 1.0 + 1 / 60)
    sk1.points_m[KP["left_wrist"]] = np.nan                    # transiently missing
    sk1.valid[KP["left_wrist"]] = False
    pred.update(sk1)
    assert np.allclose(pred.vel, [1.2, 0.0, 0.0], atol=1e-9)
    assert np.allclose(pred.pts[KP["left_wrist"]], p0[KP["left_wrist"]])     # held
    pred.update(bench.skeleton_message(np.where(np.arange(27)[:, None] == KP["left_wrist"], np.nan, p1), 2.0))
    assert np.all(np.isnan(pred.pts[KP["left_wrist"]]))                     # hold expired after 0.5 s
    assert np.allclose(pred.predicted_points(2.0 + 0.1)[0], pred.pts[0])   # vel reset after the long gap


# ---- backend with mocks: contract, invalid camera, policies counting detector calls -----------------------------------
def test_mock_backend_contract_and_invalid_camera():
    rig = bench.synthetic_rig()
    be = _mock_backend("on_loss")
    assert isinstance(be, Keypoint2DBackend) and be.name == "3A_ort"
    b = _bundles(rig, 1, pixel_format="BayerRG8")[0]
    b.valid_cam_mask[1] = False
    b.dev_timestamps_s[1] = np.nan
    k2d = be.infer(b, rig, None)
    k2d.validate()
    assert be.detector.calls == 3                                  # never on the invalid view
    assert np.all(k2d.uvc[1, :, 2] == 0.0) and np.all(np.isnan(k2d.uvc[1, :, :2]))
    assert np.all(np.isnan(k2d.boxes_xyxy[1])) and np.all(np.isfinite(k2d.boxes_xyxy[[0, 2, 3]]))
    assert np.allclose(k2d.uvc[[0, 2, 3], :, 2], 0.9)
    assert set(k2d.stage_ms) >= {"debayer", "detect", "crop", "pose", "decode", "total"}
    with pytest.raises(ValueError):                                # rig image size must match the bundle
        be.infer(b, bench.synthetic_rig(size_wh=(1624, 1240)), None)


def test_on_loss_calls_detector_only_when_prior_unusable():
    rig = bench.synthetic_rig()
    be = _mock_backend("on_loss")
    bs = _bundles(rig, 40)
    calls = []
    for k, b in enumerate(bs):
        before = be.detector.calls
        if k < 10:
            prior = _prior(b.t_capture_s - 1 / 60)                     # usable
        elif k < 13:
            prior = _prior(b.t_capture_s - 1 / 60, state="LOST")       # lost
        elif k < 16:
            prior = _prior(b.t_capture_s - 1 / 60, n_valid=10)         # too few points
        elif k < 18:
            prior = None                                               # absent
        elif k < 20:
            prior = _prior(b.t_capture_s - 1.0)                        # stale
        else:
            prior = _prior(b.t_capture_s - 1 / 60)
        be.infer(b, rig, prior).validate()
        calls.append(be.detector.calls - before)
    assert calls[0] == 4                                   # first bundle: no previous 2D result yet
    assert calls[1:10] == [0] * 9                          # usable prior + confident result: no detector
    assert calls[10:20] == [4] * 10                        # LOST / too few points / absent / stale
    assert calls[20:] == [0] * 20                          # back to prior crops


def test_on_loss_redetects_a_view_after_low_confidence():
    rig = bench.synthetic_rig()
    be = _mock_backend("on_loss", score=0.9)
    bs = _bundles(rig, 4)
    be.infer(bs[0], rig, _prior(bs[0].t_capture_s - 0.016))
    be.pose_runner.score = 0.1                                  # every view loses its person
    be.infer(bs[1], rig, _prior(bs[1].t_capture_s - 0.016))
    assert be.last_info["detector_calls"] == 0
    before = be.detector.calls
    be.pose_runner.score = 0.9
    be.infer(bs[2], rig, _prior(bs[2].t_capture_s - 0.016))
    assert be.detector.calls - before == 4 and set(be.last_info["reasons"]) == {"low_mean_confidence"}


def test_every_frame_and_every_n_detector_counts():
    rig = bench.synthetic_rig()
    be = _mock_backend("every_frame")
    for b in _bundles(rig, 5):
        be.infer(b, rig, _prior(b.t_capture_s - 1 / 60))
    assert be.detector.calls == 20
    be = _mock_backend("every_n")
    per = []
    for b in _bundles(rig, 31):
        before = be.detector.calls
        be.infer(b, rig, _prior(b.t_capture_s - 1 / 60))
        per.append(be.detector.calls - before)
    assert [k for k, c in enumerate(per) if c] == [0, 15, 30] and max(per) == 4
    be = _mock_backend("every_n", score=0.2)               # weak result -> same-bundle detector re-run (old loop)
    bs = _bundles(rig, 3)
    be.infer(bs[0], rig, _prior(bs[0].t_capture_s - 1 / 60))
    be.infer(bs[1], rig, _prior(bs[1].t_capture_s - 1 / 60))
    assert be.last_info["retry_views"] == [0, 1, 2, 3] and be.last_info["rerun_views"] == [0, 1, 2, 3]
    assert be.last_info["detector_calls"] == 4 and be.pose_runner.batches[-2:] == [4, 4]


def test_no_detection_without_prior_gives_zero_confidence_or_legacy_box():
    rig = bench.synthetic_rig()
    be = OrtRtmwBackend(policy="every_frame", detector=CountingDetector(boxes=np.empty((0, 4))),
                        pose_runner=CentrePoseRunner())
    b = _bundles(rig, 1)[0]
    k2d = be.infer(b, rig, None)
    assert np.all(k2d.uvc[..., 2] == 0.0) and be.pose_runner.batches == []
    cfg = load_perception_2d_config()
    cfg["detector"] = {**cfg["detector"], "on_no_detection": "default_box"}
    be = OrtRtmwBackend(cfg, policy="every_frame", detector=CountingDetector(boxes=np.empty((0, 4))),
                        pose_runner=CentrePoseRunner())
    k2d = be.infer(b, rig, None)
    assert be.last_info["crop_source"] == ["detector:default_box"] * 4 and np.all(k2d.uvc[..., 2] > 0)


# ---- real models -------------------------------------------------------------------------------------------------------
def _require_models():
    if not has_module("onnxruntime") or not has_module("onnx"):
        pytest.skip("needs onnxruntime and onnx (vision runtime)")
    for name in ("rtmw_m_fp16_onnx", "rtmw_m_fp32_onnx", "yolox_tiny_onnx"):
        require_asset(name)


@pytest.fixture(scope="module")
def real_backend():
    _require_models()
    return OrtRtmwBackend()          # CUDA when available, CPU fp32 otherwise


@pytest.fixture(scope="module")
def mamma_frame0():
    root = require_asset("mamma_raw")
    if not has_module("yaml"):
        pytest.skip("needs pyyaml (vision runtime)")
    from g1_teleop.tools.replay_mamma_2d import CAMS, mamma_rig, load_mamma_yaml
    imgs = []
    for n in CAMS:
        cap = cv2.VideoCapture(str(root / f"{n}.mp4"))
        ok, img = cap.read()
        cap.release()
        assert ok
        imgs.append(img)
    rig = mamma_rig(load_mamma_yaml(root / "calibration.yaml"), ("wxyz", "c2w", "centre"),
                    (imgs[0].shape[1], imgs[0].shape[0]))
    return imgs, rig


def test_real_backend_on_synthetic_images_validates(real_backend):
    rig = bench.synthetic_rig()
    for pf in ("BayerRG8", "BGR8", "Mono8"):
        b = _bundles(rig, 1, pixel_format=pf)[0]
        b.valid_cam_mask[2] = False
        b.dev_timestamps_s[2] = np.nan
        k2d = real_backend.infer(b, rig, _prior(b.t_capture_s - 1 / 60))
        k2d.validate()
        assert np.all(k2d.uvc[2, :, 2] == 0.0) and np.all(np.isnan(k2d.uvc[2, :, :2]))
        assert real_backend.last_info["nonfinite_points"] == 0
    real_backend.reset()


def test_real_backend_zeroes_points_outside_the_image(real_backend, mamma_frame0):
    imgs, rig = mamma_frame0
    h, w = imgs[0].shape[:2]
    boxes, scores = real_backend.detector.detect(imgs[0])
    assert len(boxes) >= 1
    box = boxes[int(np.argmax(scores))].copy()
    shift = (box[3] - box[1]) * 0.6
    shifted = box + np.array([0.0, h - box[3] + shift, 0.0, h - box[3] + shift])    # person half below the image
    uvc, _, _ = real_backend.keypoints_from_boxes([imgs[0], imgs[0]], [(w, h)] * 2, [box, shifted])
    oob = (uvc[1, :, 0] < 0) | (uvc[1, :, 0] >= w) | (uvc[1, :, 1] < 0) | (uvc[1, :, 1] >= h)
    assert oob.sum() >= 3, "expected decoded points below the image"
    assert np.all(uvc[1, oob, 2] == 0.0)
    inside = ~((uvc[0, :, 0] < 0) | (uvc[0, :, 0] >= w) | (uvc[0, :, 1] < 0) | (uvc[0, :, 1] >= h))
    assert np.all(inside) and np.mean(uvc[0, :, 2]) > 0.5


@pytest.mark.gpu
def test_cuda_backend_finite_outputs_on_real_frames(mamma_frame0):
    _require_models()
    if not cuda_available():
        pytest.skip("CUDA EP not available")
    imgs, rig = mamma_frame0
    be = OrtRtmwBackend(device="cuda")
    assert be.providers["pose"][0] == "CUDAExecutionProvider" and be.pose_model == "fp16"
    b = FrameBundle(seq=0, t_capture_s=0.0, t_host_rx_s=0.0, images=np.stack(imgs), pixel_format="BGR8",
                    valid_cam_mask=np.ones(4, bool), dev_timestamps_s=np.zeros(4), camera_serials=rig.serials,
                    exposure_us=1.0)
    k2d = be.infer(b, rig, None)
    k2d.validate()
    assert np.all(np.isfinite(k2d.uvc)) and be.last_info["nonfinite_points"] == 0
    assert np.all(k2d.uvc[..., 2].mean(axis=1) > 0.5)                 # a person was found in every view
    assert all(np.isfinite(v) and v >= 0.0 for v in k2d.stage_ms.values())


def test_cuda_strict_device_raises_when_unavailable(monkeypatch):
    import g1_teleop.perception_3d.backend_ort as bo
    monkeypatch.setattr(bo, "cuda_ep_available", lambda: (False, "no driver (test)"))
    with pytest.raises(BackendUnavailable, match="no driver"):
        OrtRtmwBackend(device="cuda")


def _person_crops(be, imgs, max_people=2):
    out = []
    for i, img in enumerate(imgs):
        boxes, scores = be.detector.detect(img)
        for j in np.argsort(-scores)[:max_people]:
            out.append((i, boxes[j]))
    return out


@pytest.mark.gpu
def test_fp16_vs_fp32_on_real_person_crops(mamma_frame0):
    """Same crops of real people (MAMMA frame 0, 4 views x up to 2 people); fp16 on CUDA vs fp32 on CPU (reference)
    and fp32 on CUDA. Thresholds fixed before the first run: median |d| <= 1.0 and p90 <= 3.0 crop pixels for points
    with confidence >= 0.3 in both, median |d confidence| <= 0.02."""
    _require_models()
    if not cuda_available():
        pytest.skip("CUDA EP not available")
    imgs, _ = mamma_frame0
    h, w = imgs[0].shape[:2]
    be16 = OrtRtmwBackend(device="cuda", pose_model="fp16")
    be32c = OrtRtmwBackend(device="cuda", pose_model="fp32")
    be32 = OrtRtmwBackend(device="cpu", pose_model="fp32")
    crops = _person_crops(be16, imgs)
    assert len(crops) >= 4
    ims = [imgs[i] for i, _ in crops]
    boxes = [b for _, b in crops]
    res = {}
    for label, be in (("fp16_cuda", be16), ("fp32_cuda", be32c), ("fp32_cpu", be32)):
        uvc, cb, _ = be.keypoints_from_boxes(ims, [(w, h)] * len(ims), boxes)
        res[label] = (uvc, cb)
    ref, cb = res["fp32_cpu"]
    crop_px = (cb[:, 2] - cb[:, 0]) / 192.0                              # image px per crop px, per crop
    report = {"frame": "MAMMA frame 0, 3840x2160", "crops": len(crops), "reference": "fp32 CPU EP"}
    for label in ("fp16_cuda", "fp32_cuda"):
        uvc = res[label][0]
        ok = (uvc[..., 2] >= 0.3) & (ref[..., 2] >= 0.3)
        d_img = np.linalg.norm(uvc[..., :2] - ref[..., :2], axis=-1)
        d_crop = d_img / crop_px[:, None]
        dc = np.abs(uvc[..., 2] - ref[..., 2])
        report[label] = {
            "points": int(ok.sum()),
            "d_crop_px": {"median": float(np.median(d_crop[ok])), "p90": float(np.percentile(d_crop[ok], 90)),
                          "max": float(d_crop[ok].max())},
            "d_image_px": {"median": float(np.median(d_img[ok])), "p90": float(np.percentile(d_img[ok], 90)),
                           "max": float(d_img[ok].max())},
            "identical_bins_fraction": float(np.mean(d_img[ok] < 1e-6)),
            "d_conf": {"median": float(np.median(dc[ok])), "max": float(dc[ok].max())},
        }
    out = output_dir("perc_2d", "tests") / "fp16_vs_fp32.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))
    r16 = report["fp16_cuda"]
    assert r16["points"] >= 50
    assert r16["d_crop_px"]["median"] <= 1.0 and r16["d_crop_px"]["p90"] <= 3.0
    assert r16["d_conf"]["median"] <= 0.02


# ---- re-acquisition after a loss, legacy outlier rule, config overrides -------------------------------------------------
class ScriptedDetector:
    """Returns per_view[i] for the i-th view of each bundle (the backend calls views in increasing order)."""

    def __init__(self, per_view):
        self.per_view = per_view
        self.calls = 0

    def detect(self, img):
        out = self.per_view[self.calls % len(self.per_view)]
        self.calls += 1
        return out


def _target_and_decoy_boxes(rig, shift_px=250.0):
    pred = PriorCropPredictor(load_perception_2d_config()["prior"])
    pred.update(bench.skeleton_message(bench.standing_skeleton_m(), 0.0))
    boxes, _ = pred.predict(0.0, list(rig.cameras))
    per_view = []
    for b in boxes:
        target = b + np.array([4.0, 4.0, -4.0, -4.0])
        c = 0.5 * (b[:2] + b[2:]) + np.array([shift_px, 0.0])
        half = 0.65 * (b[2:] - b[:2])                       # decoy: 1.3x larger -> "largest" would pick it
        decoy = np.r_[c - half, c + half]
        per_view.append((np.stack([target, decoy]), np.array([0.8, 0.8])))
    return boxes, per_view


def test_reacquisition_keeps_the_person_after_a_short_loss_and_rejects_far_candidates():
    rig = bench.synthetic_rig()
    boxes, per_view = _target_and_decoy_boxes(rig)
    bs = _bundles(rig, 6)
    be = OrtRtmwBackend(policy="on_loss", detector=ScriptedDetector(per_view), pose_runner=CentrePoseRunner())
    be.infer(bs[0], rig, _prior(bs[0].t_capture_s - 1 / 60))
    assert be.last_info["crop_source"] == ["detector:nearest_prior"] * 4
    be.infer(bs[1], rig, _prior(bs[1].t_capture_s - 1 / 60, state="LOST"))          # one-frame loss
    assert be.last_info["crop_source"] == ["detector:reacquired"] * 4
    assert np.allclose(be.last_info["person_boxes"], [pv[0][0] for pv in per_view])    # target, not the decoy
    # without re-acquisition (old rule) the larger decoy wins
    cfg = load_perception_2d_config()
    cfg["detector"] = {**cfg["detector"], "reacquire_max_age_s": 0.0}
    old = OrtRtmwBackend(cfg, policy="on_loss", detector=ScriptedDetector(per_view), pose_runner=CentrePoseRunner())
    old.infer(bs[0], rig, _prior(bs[0].t_capture_s - 1 / 60))
    old.infer(bs[1], rig, _prior(bs[1].t_capture_s - 1 / 60, state="LOST"))
    assert old.last_info["crop_source"] == ["detector:largest"] * 4
    # target gone, decoy beyond reacquire_max_dist_box x box size: confidence 0 instead of another person
    cfg = load_perception_2d_config()
    cfg["detector"] = {**cfg["detector"], "reacquire_max_dist_box": 0.5}
    only_decoy = [(pv[0][1:], pv[1][1:]) for pv in per_view]
    be2 = OrtRtmwBackend(cfg, policy="on_loss", detector=ScriptedDetector(per_view), pose_runner=CentrePoseRunner())
    be2.infer(bs[0], rig, _prior(bs[0].t_capture_s - 1 / 60))
    be2.detector = ScriptedDetector(only_decoy)
    k2d = be2.infer(bs[1], rig, _prior(bs[1].t_capture_s - 1 / 60, state="LOST"))
    assert be2.last_info["crop_source"] == ["detector:reacquire_rejected"] * 4
    assert np.all(k2d.uvc[..., 2] == 0.0)
    # last usable prior older than reacquire_max_age_s (1 s): old largest-box rule again
    late = bench.synthetic_bundles(rig, 1, pixel_format="BGR8")[0]
    late.t_capture_s = bs[0].t_capture_s + 2.0
    be2.infer(late, rig, None)
    assert be2.last_info["reacquire_age_s"] is None
    assert be2.last_info["crop_source"] == ["detector:single"] * 4


def test_legacy_outlier_rule_drops_the_feet_with_raised_arms():
    cfg = load_perception_2d_config()["prior"]
    legacy = PriorCropPredictor({**cfg, "outlier_rule": "legacy_3d_radius"})
    new = PriorCropPredictor(cfg)
    pts = bench.standing_skeleton_m()
    for side in ("left", "right"):
        for j, z in (("elbow", 1.75), ("wrist", 2.05), ("index_mcp", 2.15), ("pinky_mcp", 2.15)):
            pts[KP[f"{side}_{j}"], 2] = z
    rig = bench.synthetic_rig()
    lowest_foot_v = []
    for pred in (legacy, new):
        pred.update(bench.skeleton_message(pts, 1.0))
        boxes, _ = pred.predict(1.0, list(rig.cameras))
        lowest_foot_v.append(boxes[:, 3])
    cam = rig.cameras[0]
    rvec, _ = cv2.Rodrigues(cam.R_w2c)
    feet_v = cv2.projectPoints(pts[15:23].reshape(-1, 1, 3), rvec, cam.t_w2c, cam.K, cam.dist)[0][:, 0, 1]
    assert lowest_foot_v[0][0] < feet_v.max() < lowest_foot_v[1][0]       # legacy box ends above the feet


def test_config_overrides():
    from g1_teleop.perception_3d.backend_ort import apply_overrides
    base = load_perception_2d_config()
    cfg = apply_overrides(base, ['pose.channel_order="rgb"', "detector.reacquire_max_age_s=0", "runtime.device=cpu"])
    assert cfg["pose"]["channel_order"] == "rgb" and cfg["detector"]["reacquire_max_age_s"] == 0
    assert cfg["runtime"]["device"] == "cpu" and base["pose"]["channel_order"] == "bgr"
    with pytest.raises(KeyError):
        apply_overrides(base, ["pose.chanel_order=rgb"])
    with pytest.raises(ValueError):
        apply_overrides(base, ["pose=1"])
