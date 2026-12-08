"""perc_2d: timing harness and its diagnostic helpers (perception_3d/bench.py), with mocks (no model, no GPU)."""
from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from g1_teleop.contracts.messages import Keypoints2D  # noqa: E402
from g1_teleop.perception_3d import bench  # noqa: E402
from g1_teleop.perception_3d.backend_ort import OrtRtmwBackend  # noqa: E402

from .test_perc_2d_backend import CentrePoseRunner, CountingDetector  # noqa: E402


def _project(rig, pts):
    uvc = np.zeros((len(rig.cameras), 27, 3))
    for i, cam in enumerate(rig.cameras):
        rvec, _ = cv2.Rodrigues(cam.R_w2c)
        uv = cv2.projectPoints(pts.reshape(-1, 1, 3), rvec, cam.t_w2c, cam.K, cam.dist)[0].reshape(-1, 2)
        uvc[i, :, :2] = uv
        uvc[i, :, 2] = 0.9
    return uvc


def test_diagnostic_dlt_recovers_projected_points_with_distortion():
    rig = bench.synthetic_rig()
    pts = bench.standing_skeleton_m(0.2, -0.1, 0.5)
    uvc = _project(rig, pts)
    uvc[1, 5, 2] = 0.0                                     # one view drops a point: 3 views remain
    uvc[:, 26, 2] = 0.0                                    # nobody sees the right pinky MCP
    sk = bench.diagnostic_dlt_skeleton(Keypoints2D(3, 0.05, uvc, rig.serials, "test"), rig)
    sk.validate()
    assert sk.tracking_state == "OK" and sk.n_views[5] == 3 and not sk.valid[26]
    assert np.all(np.isnan(sk.points_m[26]))
    assert np.nanmax(np.abs(sk.points_m[:26] - pts[:26])) < 1e-4
    assert np.nanmax(sk.reproj_px) < 1e-2


def test_image_dir_layouts_and_bundles(tmp_path):
    rig = bench.synthetic_rig(n_cams=2, size_wh=(64, 48))
    img = np.zeros((48, 64, 3), np.uint8)
    img[..., 2] = 200                                     # red
    for f in ("0000", "0001"):
        (tmp_path / "a" / f).mkdir(parents=True)
        for s in rig.serials:
            cv2.imwrite(str(tmp_path / "a" / f / f"{s}.png"), img)
    (tmp_path / "a" / "0002").mkdir()                    # incomplete frame is skipped
    cv2.imwrite(str(tmp_path / "a" / "0002" / f"{rig.serials[0]}.png"), img)
    for s in rig.serials:
        (tmp_path / "b" / s).mkdir(parents=True)
        cv2.imwrite(str(tmp_path / "b" / s / "frame7.png"), img)
    assert [k for k, _ in bench.image_dir_frames(tmp_path / "a", rig.serials)] == ["0000", "0001"]
    assert [k for k, _ in bench.image_dir_frames(tmp_path / "b", rig.serials)] == ["frame7"]
    bs = bench.image_dir_bundles(tmp_path / "a", rig, pixel_format="BayerRG8", repeat=3)
    assert len(bs) == 6 and bs[0].images.shape == (2, 48, 64) and bs[-1].t_capture_s > bs[0].t_capture_s
    for b in bs:
        b.validate()
    from g1_teleop.perception_3d.debayer import bayer_rg8_to_bgr8
    assert tuple(bayer_rg8_to_bgr8(bs[0].images[0])[24, 32]) == (0, 0, 200)        # red survives the round trip
    sw = bench.image_dir_bundles(tmp_path / "a", rig, pixel_format="BGR8", input_rb_swapped=True)
    assert tuple(sw[0].images[0][24, 32]) == (200, 0, 0)
    with pytest.raises(ValueError):                       # no frame has all three serials of this rig
        bench.image_dir_bundles(tmp_path / "b", bench.synthetic_rig(n_cams=3, size_wh=(64, 48)))


def test_bench_policies_report_structure_with_mocks():
    rig = bench.synthetic_rig()
    be = OrtRtmwBackend(policy="on_loss", detector=CountingDetector(), pose_runner=CentrePoseRunner())
    bundles = bench.synthetic_bundles(rig, 25, pixel_format="BayerRG8", n_unique=2)
    fixed = bench.skeleton_message(bench.standing_skeleton_m(), 0.0)
    rep = bench.bench_policies(be, bundles, rig, prior_source="fixed", fixed_prior=fixed)
    assert set(rep["policies"]) == {"every_frame", "every_n", "on_loss"}
    for name, r in rep["policies"].items():
        assert r["n_bundles"] == 25
        for st in bench.STAGE_KEYS:
            assert r["stage_ms"][st]["n"] == 25 and r["stage_ms"][st]["p50"] >= 0.0
    assert rep["policies"]["every_frame"]["detector_calls_per_bundle_mean"] == 4.0
    assert rep["policies"]["every_n"]["bundles_with_detector"] == 2           # passes 0 and 15
    assert rep["policies"]["on_loss"]["bundles_with_detector"] == 1           # first bundle only
    assert be.policy.mode == "on_loss"                                         # restored
    rep_dlt = bench.run_policy(be, bundles[:5], rig, prior_source="dlt")
    assert rep_dlt["n_bundles"] == 5 and rep_dlt["diagnostic_dlt_ms"]["n"] == 5
    with pytest.raises(ValueError):
        bench.run_policy(be, [], rig)


def test_raw_recording_replays_through_the_harness(tmp_path):
    recorder = pytest.importorskip("g1_teleop.camera_rig.recorder")
    rig = bench.synthetic_rig(size_wh=(64, 48))
    src = bench.synthetic_bundles(rig, 5, pixel_format="BayerRG8", n_unique=2)
    rec = recorder.RawRecorder(tmp_path / "rec", camera_serials=rig.serials, pixel_format="BayerRG8",
                               image_shape=(48, 64), fps=60.0, exposure_us=5000.0, calibration_asset="calib_rig_bin2")
    for b in src:
        assert rec.submit(b)
    rec.close()
    got = bench.raw_replay_bundles(tmp_path / "rec", max_frames=4, start=1)
    assert [b.seq for b in got] == [1, 2, 3, 4]
    assert all(np.array_equal(g.images, s.images) for g, s in zip(got, src[1:5]))
    assert bench.raw_replay_calibration_asset(tmp_path / "rec") == "calib_rig_bin2"
    be = OrtRtmwBackend(policy="on_loss", detector=CountingDetector(), pose_runner=CentrePoseRunner())
    r = bench.run_policy(be, got, rig, prior_source="none", warmup=1)       # read-only replay arrays are accepted
    assert r["n_bundles"] == 4 and r["stage_ms"]["total"]["n"] == 4
