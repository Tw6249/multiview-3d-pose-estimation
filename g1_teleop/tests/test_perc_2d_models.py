"""perc_2d: derived models (configs/assets_perc_2d.json) are reproducible bit for bit and numerically equivalent to
their source models (CPU EP, so no GPU is needed)."""
from __future__ import annotations

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
cv2 = pytest.importorskip("cv2")

from g1_teleop.assets import asset_entry, sha256_file  # noqa: E402
from g1_teleop.perception_3d.backend_ort import (  # noqa: E402
    derive_rtmw_static_reshape, derive_yolox_prenms, ensure_model, suppress_person_boxes,
)

from .conftest import require_asset  # noqa: E402

DERIVED = {
    "perc2d_rtmw_m_fp16_static_reshape": derive_rtmw_static_reshape,
    "perc2d_rtmw_m_fp32_static_reshape": derive_rtmw_static_reshape,
    "perc2d_yolox_tiny_prenms": derive_yolox_prenms,
}


def _cpu_session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("name", sorted(DERIVED))
def test_derived_model_matches_manifest_and_rebuilds_identically(name, tmp_path):
    entry = asset_entry(name)
    src = require_asset(entry["derived_from"])
    path = ensure_model(name)                       # builds it if missing; AssetHashMismatch fails the test
    assert sha256_file(path) == entry["sha256"]
    dst = tmp_path / "rebuilt.onnx"
    DERIVED[name](src, dst)
    assert sha256_file(dst) == entry["sha256"], "derivation is not deterministic"


def test_static_reshape_fp32_model_is_numerically_identical():
    src = require_asset("rtmw_m_fp32_onnx")
    derived = ensure_model("perc2d_rtmw_m_fp32_static_reshape")
    x = np.random.default_rng(0).normal(size=(2, 3, 256, 192)).astype(np.float32)
    a = _cpu_session(src).run(None, {"input": x})
    b = _cpu_session(derived).run(None, {"input": x})
    for ya, yb in zip(a, b):
        assert ya.shape == yb.shape == ((2, 133, 384) if ya.shape[2] == 384 else (2, 133, 512))
        assert float(np.max(np.abs(ya - yb))) <= 1e-5
    m = onnx.load(str(derived))
    assert m.opset_import[0].version == 12
    assert not {n.name for n in m.graph.node} & {"Shape_338", "Shape_360", "Concat_343", "Concat_362"}


def test_prenms_yolox_plus_host_nms_equals_the_original_graph():
    root = require_asset("mamma_raw")
    src = require_asset("yolox_tiny_onnx")
    derived = ensure_model("perc2d_yolox_tiny_prenms")
    cap = cv2.VideoCapture(str(root / "A001.mp4"))
    ok, img = cap.read()
    cap.release()
    assert ok
    h, w = img.shape[:2]
    ratio = min(416 / h, 416 / w)
    pad = np.full((416, 416, 3), 114, np.uint8)
    pad[:int(h * ratio), :int(w * ratio)] = cv2.resize(img, (int(w * ratio), int(h * ratio)))
    x = np.ascontiguousarray(pad.transpose(2, 0, 1))[None].astype(np.float32)
    dets, labels = _cpu_session(src).run(None, {"input": x})
    keep = (labels[0] == 0) & (dets[0, :, 4] > 0.30)
    ref = dets[0, keep]
    boxes, scores = _cpu_session(derived).run(None, {"input": x})
    got_b, got_s = suppress_person_boxes(boxes[0], scores[0, 0], 0.30, 0.65, 200)
    assert len(ref) >= 2 and len(got_b) == len(ref)          # two people in MAMMA frame 0 (plus bystanders)
    order_ref = np.argsort(-ref[:, 4])
    order_got = np.argsort(-got_s)
    assert np.allclose(ref[order_ref, :4], got_b[order_got], atol=1e-3)
    assert np.allclose(ref[order_ref, 4], got_s[order_got], atol=1e-6)
