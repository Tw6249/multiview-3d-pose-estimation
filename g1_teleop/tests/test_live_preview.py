"""runtime/live_preview.py: the operator JPEG is written from a background thread, offer() is rate-limited and cheap,
close() removes the file, a rendering error stops the preview without raising into the caller; and run_vision
--live-preview on the synthetic source finishes with the preview written and removed."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from g1_teleop.config import REPO_ROOT, load_config
from g1_teleop.contracts.keypoints import NUM_KEYPOINTS

cv2 = pytest.importorskip("cv2")


def _frame(seq: int, n_cams: int = 4, hw=(240, 320)):
    imgs = np.full((n_cams, *hw), 90, dtype=np.uint8)
    imgs.setflags(write=False)
    bundle = SimpleNamespace(n_cams=n_cams, images=imgs, pixel_format="Mono8", valid_cam_mask=np.ones(n_cams, bool),
                             camera_serials=[f"cam{i}" for i in range(n_cams)])
    uvc = np.zeros((n_cams, NUM_KEYPOINTS, 3))
    uvc[..., 0], uvc[..., 1], uvc[..., 2] = 100.0, 120.0, 0.9
    k2d = SimpleNamespace(uvc=uvc, boxes_xyxy=None)
    pts = np.random.default_rng(seq).normal([0.0, 0.0, 1.0], 0.3, size=(NUM_KEYPOINTS, 3))
    sk = SimpleNamespace(points_m=pts, valid=np.ones(NUM_KEYPOINTS, bool), seq=seq, t_capture_s=seq / 30.0,
                         tracking_state="OK")
    pub = SimpleNamespace(status="tracking",
                          to_q36=lambda: np.r_[0.0, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0, np.zeros(29)])
    return bundle, k2d, sk, pub, {"perception": 12.0, "total": 15.0}


def _wait(pred, timeout=5.0):
    t_end = time.time() + timeout
    while time.time() < t_end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_writes_jpeg_rate_limits_and_removes_on_close(tmp_path):
    from g1_teleop.runtime.live_preview import LivePreview
    path = tmp_path / "live.jpg"
    lp = LivePreview(path, load_config("vision_process")["video"], max_hz=5.0, title="t")
    try:
        assert lp.offer(*_frame(1)) is True
        assert lp.offer(*_frame(2)) is False                       # within 1 / max_hz of the first
        assert _wait(lambda: path.exists())
        img = cv2.imread(str(path))
        assert img is not None and img.shape[0] > 100 and img.shape[1] > 300
        t0 = time.perf_counter()
        for k in range(300):
            lp.offer(*_frame(3 + k))
        per_call_ms = (time.perf_counter() - t0) / 300 * 1e3
        assert per_call_ms < 0.5, per_call_ms                      # building _frame() dominates; offer() is cheap
        assert lp.n_errors == 0
    finally:
        lp.close()
    assert not path.exists() and not path.with_name(path.name + ".tmp").exists()
    s = lp.stats()
    assert s["written"] >= 1 and s["errors"] == 0 and s["accepted"] <= s["offered"]


def test_render_error_stops_preview_without_raising(tmp_path):
    from g1_teleop.runtime.live_preview import LivePreview
    path = tmp_path / "live.jpg"
    lp = LivePreview(path, load_config("vision_process")["video"], max_hz=100.0)
    bundle, k2d, sk, pub, st = _frame(1)
    try:
        assert lp.offer(SimpleNamespace(), k2d, sk, pub, st) is True     # bundle without images: render fails
        assert _wait(lambda: lp.n_errors == 1)
        time.sleep(0.05)
        assert lp.offer(bundle, k2d, sk, pub, st) is False             # stopped: later frames are refused
        assert not path.exists()
    finally:
        lp.close()


def test_cli_synthetic_run_with_live_preview(tmp_path):
    pytest.importorskip("mink")
    jpg = tmp_path / "launcher" / "vision_live.jpg"
    env = dict(os.environ, G1_TELEOP_OUTPUT_ROOT=str(tmp_path), OPENBLAS_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-m", "g1_teleop.tools.run_vision", "--source", "synthetic", "--frames", "60",
                        "--bus", "none", "--retargeter", "keypoint_ik", "--run-name", "live_smoke",
                        "--live-preview", str(jpg), "--live-preview-hz", "30"],
                       cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    s = json.loads((tmp_path / "vision" / "live_smoke" / "summary.json").read_text(encoding="utf-8"))
    assert s["n_frames"] == 60
    assert s["live_preview"]["written"] >= 1 and s["live_preview"]["errors"] == 0
    assert not jpg.exists()                                          # a finished run leaves no picture that looks live
