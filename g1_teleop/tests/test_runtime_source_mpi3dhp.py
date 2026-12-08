"""runtime/source_mpi3dhp.py: Skeletool calibration parser, world convention against the dataset's own ground truth,
FrameBundles, frame-exact seek, decoder flush frames at the end of the file. Needs the local MPI-INF-3DHP sequence
(asset mpi3dhp_seq2, never published) and cv2 (vision runtime); skipped otherwise."""
from __future__ import annotations

import numpy as np
import pytest

from g1_teleop.runtime.source_mpi3dhp import (A_W_FROM_DATASET, GT_JOINTS, MPI3DHP_FPS, Mpi3dhpVideoSource,
                                              load_ground_truth, mpi3dhp_rig, parse_skeletool_calibration)

from .conftest import has_module, require_asset


def test_parser_reads_a_skeletool_file_and_rejects_others(tmp_path):
    p = tmp_path / "camera.calibration"
    p.write_text("Skeletool Camera Calibration File V1.0\nname          3\n  sensor      10 10\n  size        2048 2048\n"
                 "  animated    0\n  intrinsic   1500 0 1000 0 0 1400 900 0 0 0 1 0 0 0 0 1 \n"
                 "  extrinsic   1 0 0 100 0 -1 0 1500 0 0 -1 3000 0 0 0 1 \n  radial      0\n", encoding="utf-8")
    c = parse_skeletool_calibration(p)[3]
    assert c["K"][0, 0] == 1500 and c["K"][1, 2] == 900 and c["size_wh"] == (2048, 2048) and c["radial"] == 0.0
    assert np.allclose(c["t_mm"], [100, 1500, 3000]) and np.allclose(c["R"], np.diag([1.0, -1.0, -1.0]))
    rig = mpi3dhp_rig({3: c, 5: c}, (3, 5), (1024, 1024))
    cam = rig.cameras[0]
    assert cam.serial == "cam3" and cam.K[0, 0] == 750 and np.allclose(cam.t_w2c, [0.1, 1.5, 3.0])
    # dataset +Y (up) is W +Z: a point 1 m above the dataset origin
    assert np.allclose(cam.R_w2c @ np.array([0.0, 0.0, 1.0]), c["R"] @ np.array([0.0, 1.0, 0.0]))
    assert np.allclose(A_W_FROM_DATASET @ np.array([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0])
    assert np.isclose(np.linalg.det(A_W_FROM_DATASET), 1.0)
    with pytest.raises(ValueError):
        mpi3dhp_rig({3: {**c, "radial": 0.1}, 5: c}, (3, 5), (1024, 1024))
    with pytest.raises(ValueError):
        mpi3dhp_rig({3: c, 5: c}, (3, 5), (1024, 512))
    bad = tmp_path / "x.calibration"
    bad.write_text("something else\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_skeletool_calibration(bad)


@pytest.fixture(scope="module")
def root():
    if not has_module("cv2"):
        pytest.skip("cv2 not available (vision runtime only)")
    return require_asset("mpi3dhp_seq2")


def test_world_is_z_up_metres_and_the_rig_reprojects_the_ground_truth(root):
    """Measured 2026-11-12 (data/Seq2): the ground truth projected through the rig at 1024 reproduces annot2 / 2 within
    0.01 px (median); toes at z = 5-10 mm, pelvis at 0.91 m while standing."""
    from scipy.io import loadmat
    gt = load_ground_truth(root)
    gi = {n: i for i, n in enumerate(GT_JOINTS)}
    P = gt["points_w"]
    assert P.shape[1:] == (28, 3) and gt["fps"] == MPI3DHP_FPS
    assert abs(float(np.median(P[:, gi["left_toe"], 2]))) < 0.03 and abs(float(np.median(P[:, gi["right_toe"], 2]))) < 0.03
    assert 0.8 < float(np.median(P[:100, gi["pelvis"], 2])) < 1.0
    assert float(np.median(P[:100, gi["head_top"], 2] - P[:100, gi["pelvis"], 2])) > 0.5
    src = Mpi3dhpVideoSource(root=root, decode_wh=(1024, 1024))
    annot2 = loadmat(str(root / "annot.mat"))["annot2"]
    for cam, c in zip(src.rig.cameras, src.cam_ids):
        x = P[::50] @ cam.R_w2c.T + cam.t_w2c
        uv = x @ cam.K.T
        uv = uv[..., :2] / uv[..., 2:3]
        ref = np.asarray(annot2[c, 0]).reshape(-1, 28, 2)[::50] * 0.5
        assert float(np.median(np.linalg.norm(uv - ref, axis=-1))) < 0.05, cam.serial
    src.close()


def test_bundles_validate_seek_is_exact_and_the_file_end_is_read(root):
    seq = Mpi3dhpVideoSource(root=root, decode_wh=(512, 512), start=0, max_frames=8)
    assert seq.serials == tuple(f"cam{c}" for c in seq.cam_ids) and seq.fps == 25.0
    frames = list(seq)
    for k, b in enumerate(frames):
        b.validate()
        assert b.seq == k and b.t_capture_s == pytest.approx(k / 25.0) and b.images.shape == (len(seq.cam_ids), 512, 512, 3)
        assert b.camera_serials == seq.serials
    seek = list(Mpi3dhpVideoSource(root=root, decode_wh=(512, 512), start=5, max_frames=2))
    assert [b.seq for b in seek] == [5, 6]
    assert np.array_equal(seek[0].images, frames[5].images) and np.array_equal(seek[1].images, frames[6].images)
    tail = Mpi3dhpVideoSource(root=root, decode_wh=(512, 512), start=seq.n_available - 3)
    last = list(tail)                       # the decoder flush frames (timestamp 0) are delivered, not an error
    assert [b.seq for b in last] == [seq.n_available - 3, seq.n_available - 2, seq.n_available - 1]
    for b in last:
        b.validate()
    with pytest.raises(ValueError):
        Mpi3dhpVideoSource(root=root, cameras=(0, 1))          # camera 1 has no video in this folder
    with pytest.raises(ValueError):
        Mpi3dhpVideoSource(root=root, start=10 ** 6)
