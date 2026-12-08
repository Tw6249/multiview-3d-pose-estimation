"""camera_rig.calibration on synthetic data with known geometry.

Rendered boards (pinhole + radtan distortion, anti-aliased texture warp): the canonical corner order picks the same
physical corner after a 180-degree rotation, both detectors find sub-pixel corners, the binning-offset estimator
separates 2x2 block binning from decimation. Projected boards (cv2.projectPoints + Gaussian pixel noise): intrinsics,
bundle adjustment from perturbed poses, floor alignment and both world definitions, derived binned rigs.
Ported from tests/test_calibrate_hik_cameras.py (git 97c45ce + working tree 2026-11-11). Changes: 11x8 board of the
real rig, rendering with perspective and distortion instead of a fronto-parallel bitmap, the same physical corner is
checked against the true projection, new tests for every step and option of the new module.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from scipy.spatial.transform import Rotation  # noqa: E402

from g1_teleop.camera_rig import calibration as C  # noqa: E402
from g1_teleop.contracts.camera import load_rig_calibration_json  # noqa: E402

PATTERN, SQUARE, THICK = (11, 8), 0.045, 0.003
SIZE = (812, 620)
K0 = np.array([[690.0, 0.0, 398.4], [0.0, 689.5, 322.6], [0.0, 0.0, 1.0]])
DIST0 = np.array([-0.115, 0.068, 0.0002, -0.00013, 0.0])


# ---- geometry helpers -----------------------------------------------------------------------------------------------
def look_at(centre, target):
    """(R_w2c, t_w2c) of a zero-roll OpenCV camera at `centre` looking at `target` (world +Z up)."""
    centre = np.asarray(centre, float)
    z = np.asarray(target, float) - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    R = np.vstack([x, np.cross(z, x), z])
    return R, -R @ centre


def make_rig(azimuths_deg=(35, 125, 215, 305), radius=2.6, height=1.35, target=(0.0, 0.0, 0.8), K=K0, dist=DIST0):
    cams = {}
    for k, az in enumerate(np.radians(azimuths_deg)):
        c = np.array([radius * math.cos(az), radius * math.sin(az), height])
        R, t = look_at(c, target)
        cams[f"CAM{k}"] = dict(K=np.array(K, float), dist=np.array(dist, float), R=R, t=t, centre=c)
    return cams


def project(cam, X):
    uv, _ = cv2.projectPoints(np.asarray(X, float), cv2.Rodrigues(cam["R"])[0], cam["t"], cam["K"], cam["dist"])
    return uv.reshape(-1, 2)


def board_world(R_wb, t_wb, pattern=PATTERN, square=SQUARE):
    return (R_wb @ C.board_points(pattern, square).T).T + t_wb


def observe(cams, R_wb, t_wb, rng, noise_px, size=SIZE, pattern=PATTERN, square=SQUARE, margin=5):
    """{serial: noisy corners} of the cameras that see the board's front and all its corners."""
    X = board_world(R_wb, t_wb, pattern, square)
    obs = {}
    for s, cam in cams.items():
        if R_wb[:, 2] @ (cam["centre"] - X.mean(axis=0)) >= 0:       # board z points away from the camera
            continue
        if np.any((X @ cam["R"].T + cam["t"])[:, 2] <= 0.1):
            continue
        uv = project(cam, X)
        if (uv > margin).all() and (uv[:, 0] < size[0] - margin).all() and (uv[:, 1] < size[1] - margin).all():
            obs[s] = uv + rng.normal(0.0, noise_px, uv.shape)
    return obs


def random_board_pose(cams, rng, pattern=PATTERN, square=SQUARE):
    """Board near the middle of the rig, facing one camera (board z towards the scene, away from that camera)."""
    serials = sorted(cams)
    centre = np.r_[rng.uniform(-0.6, 0.6, 2), rng.uniform(0.5, 1.4)]
    viewer = cams[serials[rng.integers(len(serials))]]["centre"]
    z = -(viewer - centre) / np.linalg.norm(viewer - centre)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    R_wb = Rotation.from_rotvec(rng.normal(0.0, 0.3, 3)).as_matrix() @ np.c_[x, np.cross(z, x), z]
    t_wb = centre - R_wb @ C.board_points(pattern, square).mean(axis=0)
    return R_wb, t_wb


FLOOR_R = np.c_[[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]   # board x = world X, board z = down (front up)


def synthetic_bundles(cams, rng, n=70, noise_px=0.12, floor_offsets=((0.0, 0.0),), size=SIZE):
    """Bundles of projected corners; floor boards: corner 0 at (dx, dy, thickness), columns along world +X."""
    serials = tuple(sorted(cams))
    bundles = []
    while len(bundles) < n:
        obs = observe(cams, *random_board_pose(cams, rng), rng, noise_px, size)
        if obs:
            bundles.append(C.Bundle(name=f"extrinsics/{len(bundles):04d}", phase="extrinsics", serials=serials,
                                    image_size_wh=size, pattern=PATTERN, obs=obs))
    for k, (dx, dy) in enumerate(floor_offsets):
        obs = observe(cams, FLOOR_R, np.array([dx, dy, THICK]), rng, noise_px, size)
        bundles.append(C.Bundle(name=f"floor/{k:04d}", phase="floor", serials=serials, image_size_wh=size,
                                pattern=PATTERN, obs=obs))
    return bundles


# ---- rendering helpers ----------------------------------------------------------------------------------------------
def board_texture(pattern=PATTERN, square=SQUARE, px=40, margin_squares=1.0, dark=25, light=230):
    """Checkerboard texture and A (3x3): texture pixel centre (x, y, 1) -> board-frame (X, Y, 1) metres.
    Square (a, b), a = 0..cols, b = 0..rows, spans X in [(a-1) s, a s]; dark iff a + b is even, so the inner square
    at corner 0 (a = b = 1) is dark, the convention of canonical_order."""
    cols, rows = pattern
    lo = -(1.0 + margin_squares) * square
    n_x = int(round((cols + 1 + 2 * margin_squares) * px))
    n_y = int(round((rows + 1 + 2 * margin_squares) * px))
    d = square / px
    xs = lo + (np.arange(n_x) + 0.5) * d
    ys = lo + (np.arange(n_y) + 0.5) * d
    a = np.floor(xs / square).astype(int) + 1
    b = np.floor(ys / square).astype(int) + 1
    inside = (a[None, :] >= 0) & (a[None, :] <= cols) & (b[:, None] >= 0) & (b[:, None] <= rows)
    tex = np.where(inside & ((a[None, :] + b[:, None]) % 2 == 0), dark, light).astype(np.uint8)
    A = np.array([[d, 0.0, lo + 0.5 * d], [0.0, d, lo + 0.5 * d], [0.0, 0.0, 1.0]])
    return tex, A


def distortion_maps(K, dist, size):
    """For every pixel of the distorted image: where to sample the pinhole image (remap maps)."""
    w, h = size
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    pts = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
    und = cv2.undistortPointsIter(pts, K, dist, None, K, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-10))
    und = und.reshape(h, w, 2).astype(np.float32)
    return und[..., 0].copy(), und[..., 1].copy()


def render_view(K, dist_maps, R_cb, t_cb, size, tex, A, background=128, blur_sigma=0.7, ss=2):
    """Board image seen by a camera: T_cam_board = (R_cb, t_cb). Pinhole render supersampled ss x ss (pixel-centre
    exact), then distortion through dist_maps (None = no distortion), then a mild blur."""
    w, h = size
    S = np.array([[ss, 0.0, 0.5 * ss - 0.5], [0.0, ss, 0.5 * ss - 0.5], [0.0, 0.0, 1.0]])   # px -> supersampled px
    H = S @ K @ np.c_[R_cb[:, 0], R_cb[:, 1], t_cb] @ A
    big = cv2.warpPerspective(tex, H, (w * ss, h * ss), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=background)
    img = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    if dist_maps is not None:
        img = cv2.remap(img, dist_maps[0], dist_maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=background)
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    return img


def frontal_pose(distance=1.2, roll_deg=0.0, tilt_deg=(0.0, 0.0), pattern=PATTERN, square=SQUARE):
    """T_cam_board of a board centred on the optical axis, rolled about its normal by roll_deg."""
    R = Rotation.from_euler("xyz", [tilt_deg[0], tilt_deg[1], roll_deg], degrees=True).as_matrix()
    centre = C.board_points(pattern, square).mean(axis=0)
    t = np.array([0.0, 0.0, distance]) - R @ centre
    return R, t


# ---- tests: corners -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["classic", "sb"])
def test_corner_order_fixes_the_180_degree_ambiguity(method):
    """Detected corner 0 is the same PHYSICAL corner however the board is rolled (incl. 180 deg) and when the image
    itself is rotated by 180 degrees. A wrong order would move corners by >= one square (~25 px here), so 1 px
    separates order errors from detector noise (accuracy is tested separately)."""
    tex, A = board_texture()
    maps = distortion_maps(K0, DIST0, SIZE)
    obj = C.board_points(PATTERN, SQUARE)
    raw_first = []
    for roll in (0.0, 180.0, 30.0, 200.0, -150.0):
        R, t = frontal_pose(distance=1.25, roll_deg=roll, tilt_deg=(12.0, -9.0))
        img = render_view(K0, maps, R, t, SIZE, tex, A)
        corners, how = C.detect_corners(img, PATTERN, method=method, fast_check=False)
        assert corners is not None and how == method, (method, roll)
        truth = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K0, DIST0)[0].reshape(-1, 2)
        assert np.linalg.norm(corners - truth, axis=1).max() < 1.0, (method, roll)
        raw_first.append(corners[0])
        flipped = np.ascontiguousarray(img[::-1, ::-1])
        c2, _ = C.detect_corners(flipped, PATTERN, method=method, fast_check=False)
        h, w = img.shape
        assert np.linalg.norm(c2 - np.c_[w - 1 - corners[:, 0], h - 1 - corners[:, 1]], axis=1).max() < 1.0
    # the board rolled by 180 degrees puts physical corner 0 on the other side of the image: the order follows it
    assert np.linalg.norm(raw_first[0] - raw_first[1]) > 100.0


@pytest.mark.parametrize("method, max_rms_px", [("classic", 0.06), ("sb", 0.2)])
def test_corner_accuracy_on_rendered_boards(method, max_rms_px):
    """Sub-pixel accuracy against the true projection on 12 random rendered views (perspective, distortion,
    0.7 px blur). Measured 2026-11-11 (OpenCV 4.11): classic + cornerSubPix 0.032 px RMS (max 0.10);
    findChessboardCornersSB with NORMALIZE_IMAGE (the old capture tool's flags) 0.117 px RMS (max 0.47; with
    CALIB_CB_ACCURACY 0.107). Synthetic images: a statement about the detectors' arithmetic, not about the real
    camera images."""
    tex, A = board_texture()
    maps = distortion_maps(K0, DIST0, SIZE)
    obj = C.board_points(PATTERN, SQUARE)
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(12):
        R, t = frontal_pose(distance=rng.uniform(1.0, 2.0), roll_deg=rng.uniform(-180, 180),
                            tilt_deg=tuple(rng.uniform(-25, 25, 2)))
        img = render_view(K0, maps, R, t, SIZE, tex, A)
        corners, _ = C.detect_corners(img, PATTERN, method=method, fast_check=False)
        assert corners is not None
        truth = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K0, DIST0)[0].reshape(-1, 2)
        errs.append(np.linalg.norm(corners - truth, axis=1))
    rms = float(np.sqrt(np.mean(np.concatenate(errs) ** 2)))
    assert rms < max_rms_px, rms


def test_upscaled_floor_detection_maps_back_with_the_pixel_centre_convention():
    """A small, far, tilted board (~9 px squares) that the classic detector with FAST_CHECK finds only on the 2x
    upscale: the corners mapped back with (x + 0.5) / 2 - 0.5 are unbiased (measured mean bias <= 0.02 px over 37
    such renders, 2026-11-11); the old x / 2 mapping adds +0.25 px in u and v."""
    tex, A = board_texture()
    R, t = frontal_pose(distance=3.5, roll_deg=8.0, tilt_deg=(30.0, 0.0))
    img = render_view(K0, None, R, t, SIZE, tex, A, blur_sigma=0.8)
    obj = C.board_points(PATTERN, SQUARE)
    truth = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K0, np.zeros(5))[0].reshape(-1, 2)
    direct, how_direct = C.detect_corners(img, PATTERN, method="classic", fast_check=True, allow_upscale=False)
    assert direct is None and how_direct == "none"            # the case the upscale path exists for
    up, how = C.detect_corners(img, PATTERN, method="classic", fast_check=True, allow_upscale=True)
    assert up is not None and how == "classic_upscaled"
    bias = (up - truth).mean(axis=0)
    assert np.all(np.abs(bias) < 0.05), bias
    assert np.sqrt(np.mean(np.sum((up - truth) ** 2, axis=1))) < 0.15


def test_symmetric_board_and_inconsistent_bundles_are_rejected():
    with pytest.raises(ValueError, match="symmetric"):
        C.check_bundles([], C.Board((8, 6), SQUARE))
    with pytest.raises(ValueError, match="symmetric"):
        C.check_bundles([], C.Board((9, 9), SQUARE))
    a = C.Bundle("extrinsics/0000", "extrinsics", ("A", "B"), SIZE, PATTERN, {})
    b = C.Bundle("extrinsics/0001", "extrinsics", ("A", "C"), SIZE, PATTERN, {})
    with pytest.raises(ValueError, match="differ"):
        C.check_bundles([a, b], C.Board(PATTERN, SQUARE))


# ---- tests: calibration steps ---------------------------------------------------------------------------------------
def intrinsic_views(cam, rng, n, noise_px, size=SIZE):
    """Intrinsics-phase views of one camera: the board at 0.8-1.8 m, anywhere in the image, tilted up to ~35 deg."""
    obj = C.board_points(PATTERN, SQUARE)
    Kinv = np.linalg.inv(cam["K"])
    out = []
    while len(out) < n:
        px = np.array([rng.uniform(0.15, 0.85) * size[0], rng.uniform(0.15, 0.85) * size[1], 1.0])
        ray = Kinv @ px
        ray /= np.linalg.norm(ray)
        z = ray                                                   # board normal pointing away from the camera
        x = np.cross([0.0, 1.0, 0.0], z)
        x /= np.linalg.norm(x)
        R = Rotation.from_rotvec(rng.normal(0.0, 0.35, 3)).as_matrix() @ np.c_[x, np.cross(z, x), z]
        t = rng.uniform(0.8, 1.8) * ray - R @ obj.mean(axis=0)
        Xc = obj @ R.T + t
        uv = cv2.projectPoints(Xc, np.zeros(3), np.zeros(3), cam["K"], cam["dist"])[0].reshape(-1, 2)
        if (Xc[:, 2] > 0.2).all() and (uv > 5).all() and (uv[:, 0] < size[0] - 5).all() and (uv[:, 1] < size[1] - 5).all():
            out.append(uv + rng.normal(0.0, noise_px, uv.shape))
    return out


def test_intrinsics_recovered_from_projected_views():
    """Recovered within 4 of the reported standard deviations (cv2.calibrateCameraExtended), and the data constrain
    the parameters (sigma(f) < 0.3 %, sigma(c) < 2 px)."""
    rng = np.random.default_rng(11)
    cams = make_rig()
    serials = sorted(cams)
    bundles = []
    for s in serials:
        for uv in intrinsic_views(cams[s], rng, 25, 0.12):
            bundles.append(C.Bundle(f"intrinsics/{len(bundles):04d}", "intrinsics", tuple(serials), SIZE, PATTERN,
                                    {s: uv}))
    intr = C.calibrate_intrinsics(bundles, serials, SIZE, C.Board(PATTERN, SQUARE, THICK))
    truth = dict(fx=K0[0, 0], fy=K0[1, 1], cx=K0[0, 2], cy=K0[1, 2], k1=DIST0[0], k2=DIST0[1], p1=DIST0[2],
                 p2=DIST0[3])
    for s in serials:
        got = intr[s]
        est = dict(fx=got.K[0, 0], fy=got.K[1, 1], cx=got.K[0, 2], cy=got.K[1, 2], k1=got.dist[0], k2=got.dist[1],
                   p1=got.dist[2], p2=got.dist[3])
        assert got.views >= 8 and len(got.view_rmse_px) == got.views
        assert got.std["fx"] / K0[0, 0] < 0.003 and got.std["cx"] < 2.0 and got.std["cy"] < 2.0, got.std
        for k, v in truth.items():
            assert abs(est[k] - v) < 4.0 * got.std[k], (s, k, est[k], v, got.std[k])
        assert got.dist[4] == 0.0                                      # k3 fixed, as the old tool
        assert got.rmse_px < 0.2                                       # noise 0.12 px per axis -> 0.17 px RMS (2-D)


def test_bundle_adjustment_reduces_error_on_perturbed_poses():
    rng = np.random.default_rng(5)
    cams = make_rig()
    serials = sorted(cams)
    board = C.Board(PATTERN, SQUARE, THICK)
    bundles = synthetic_bundles(cams, rng, n=40, noise_px=0.1)
    intr = {s: C.Intrinsics(cams[s]["K"], cams[s]["dist"], float("nan"), 0) for s in serials}
    ref = serials[0]
    T_w = {s: np.r_[np.c_[cams[s]["R"], cams[s]["t"]], [[0, 0, 0, 1]]] for s in serials}
    T_true = {s: T_w[s] @ np.linalg.inv(T_w[ref]) for s in serials}                  # camera-from-reference
    pnp = C.per_view_pnp(bundles, serials, board, intr)
    T_pert = {}
    for s in serials:
        T = T_true[s].copy()
        if s != ref:
            T[:3, :3] = Rotation.from_rotvec(rng.normal(0, math.radians(1.0), 3)).as_matrix() @ T[:3, :3]
            T[:3, 3] += rng.normal(0.0, 0.03, 3)
        T_pert[s] = T
    board_init, kept, _, views = C.init_board_poses(bundles, serials, board, intr, T_pert, pnp, flip_check_max_px=1e9)
    ba = C.bundle_adjust(kept, serials, board, intr, T_pert, board_init, max_nfev=None)
    assert ba.initial_rmse_px > 5.0 * ba.final_rmse_px
    assert ba.final_rmse_px < 0.2                                                   # ~ noise level (0.14 px RMS)
    assert ba.status > 0, ba.message
    for s in serials:
        c_got = -ba.T_c_ref[s][:3, :3].T @ ba.T_c_ref[s][:3, 3]
        c_true = -T_true[s][:3, :3].T @ T_true[s][:3, 3]
        assert np.linalg.norm(c_got - c_true) < 0.003, (s, c_got, c_true)
        ang = np.degrees(Rotation.from_matrix(ba.T_c_ref[s][:3, :3] @ T_true[s][:3, :3].T).magnitude())
        assert ang < 0.05, (s, ang)


def _true_centres_in(world_R, world_o, cams):
    return {s: world_R @ (c["centre"] - world_o) for s, c in cams.items()}


def test_full_pipeline_floor_alignment_and_old_world_definition():
    rng = np.random.default_rng(3)
    cams = make_rig()
    bundles = synthetic_bundles(cams, rng, n=70, noise_px=0.12, floor_offsets=((0.0, 0.0), (0.35, -0.2)))
    assert len(bundles[-2].obs) >= 2
    rig, rep = C.calibrate_session(bundles, C.Board(PATTERN, SQUARE, THICK))
    assert rep["failures"] == []
    # 0.12 px noise at f = 690 px and ~2.7 m is ~0.5 mm per ray: corner heights scatter by a few tenths of a mm
    assert rep["floor_check"]["z_abs_err_mm_median"] < 0.5
    assert rep["floor_check"]["z_abs_err_mm_max"] < 2.0
    assert rep["floor_check"]["bundles_triangulated"] == 2
    assert rep["floor_check"]["square_len_err_mm_median"] < 0.5
    assert rep["world"]["definition"] == "board_corner" and rep["world"]["reference_floor_bundle"] == "floor/0000"
    for s, c in cams.items():                      # world = truth: floor board 0 corner 0 at the origin, columns +X
        got = np.array(rig["cameras"][s]["camera_centre_w"])
        assert np.linalg.norm(got - c["centre"]) < 0.01, (s, got, c["centre"])
        assert rig["cameras"][s]["reprojection_rmse_px"] < 0.3
    # floor corners at z = thickness in the calibrated world (independent triangulation already checked); the
    # world's floor plane passes through the floor boards
    assert abs(rep["world"]["plane_rms_mm"]) < 0.5
    # the gates and the 重构方案 metric are reported
    names = {g["gate"] for g in rep["gates"]["results"]}
    assert names == {"camera_bundle_rmse_px", "floor_z_abs_err_mm_max", "mean_view_rmse_px"}
    assert rep["gates"]["mean_view_rmse_px"] < 1.5
    assert rep["recapture"]["worst_views"] and "views" in rep and rep["bundle_adjustment"]["status_text"]


@pytest.mark.parametrize("mode", ["yaw", "displacement"])
def test_world_board_centre_forward(mode):
    rng = np.random.default_rng(7)
    cams = make_rig()
    phi = math.radians(35.0)
    shift = 0.45 * np.array([math.cos(phi), math.sin(phi)])
    bundles = synthetic_bundles(cams, rng, n=70, noise_px=0.12, floor_offsets=((0.0, 0.0), tuple(shift)))
    if mode == "yaw":
        opts = dict(world="board_centre_forward", forward_yaw_deg=35.0)
    else:
        opts = dict(world="board_centre_forward", forward_bundle="floor/0001")
    rig, rep = C.calibrate_session(bundles, C.Board(PATTERN, SQUARE, THICK), opts)
    assert rep["failures"] == []
    # truth: origin = board 0 grid centre on the floor; +X = (cos 35, sin 35, 0) (FLOOR_R columns = world +X)
    grid_c = board_world(FLOOR_R, np.array([0.0, 0.0, THICK])).mean(axis=0)
    origin = np.array([grid_c[0], grid_c[1], 0.0])
    x = np.array([math.cos(phi), math.sin(phi), 0.0])
    Rw = np.vstack([x, np.cross([0.0, 0.0, 1.0], x), [0.0, 0.0, 1.0]])
    for s, want in _true_centres_in(Rw, origin, cams).items():
        got = np.array(rig["cameras"][s]["camera_centre_w"])
        assert np.linalg.norm(got - want) < 0.012, (mode, s, got, want)
    assert abs(rep["world"]["forward_yaw_vs_board_columns_deg"] - 35.0) < 0.5
    if mode == "displacement":
        assert abs(rep["world"]["forward_displacement_m"] - 0.45) < 0.005
    assert rep["floor_check"]["z_abs_err_mm_max"] < 1.0


def test_world_forward_requires_a_direction_and_a_real_displacement():
    rng = np.random.default_rng(7)
    cams = make_rig()
    bundles = synthetic_bundles(cams, rng, n=60, noise_px=0.12, floor_offsets=((0.0, 0.0), (0.05, 0.0)))
    board = C.Board(PATTERN, SQUARE, THICK)
    with pytest.raises(ValueError, match="forward"):
        C.calibrate_session(bundles, board, dict(world="board_centre_forward"))
    with pytest.raises(ValueError, match="moved the board only"):
        C.calibrate_session(bundles, board, dict(world="board_centre_forward", forward_bundle="floor/0001"))


def test_no_floor_bundle_and_unlinked_camera_raise():
    rng = np.random.default_rng(2)
    cams = make_rig()
    board = C.Board(PATTERN, SQUARE, THICK)
    bundles = synthetic_bundles(cams, rng, n=60, noise_px=0.12, floor_offsets=())
    with pytest.raises(ValueError, match="no floor bundle"):
        C.calibrate_session(bundles, board)
    lonely = [C.Bundle(b.name, b.phase, b.serials, b.image_size_wh, b.pattern,
                       {s: c for s, c in b.obs.items() if s != "CAM3"}) for b in bundles]
    lonely = [b for b in lonely if b.obs]
    while sum("CAM3" in b.obs for b in lonely) < 10:              # CAM3 sees the board, but always alone
        obs = observe(cams, *random_board_pose(cams, rng), rng, 0.12)
        if "CAM3" in obs:
            lonely.append(C.Bundle(f"intrinsics/{len(lonely):04d}", "intrinsics", lonely[0].serials, SIZE, PATTERN,
                                   {"CAM3": obs["CAM3"]}))
    with pytest.raises(ValueError, match="never see the board together"):
        C.calibrate_session(lonely, board)


def test_gate_failure_is_reported_not_raised():
    rng = np.random.default_rng(3)
    cams = make_rig()
    bundles = synthetic_bundles(cams, rng, n=70, noise_px=0.12)
    rig, rep = C.calibrate_session(bundles, C.Board(PATTERN, SQUARE, THICK),
                                   gates=dict(max_camera_bundle_rmse_px=0.01))
    assert len(rep["failures"]) == 4 and all("bundle RMSE" in f for f in rep["failures"])
    assert rep["recapture"]["cameras"]                       # every camera is listed with the failed gate


# ---- tests: outputs and binning -------------------------------------------------------------------------------------
def _small_rig_dict():
    rng = np.random.default_rng(3)
    cams = make_rig()
    rig, _ = C.calibrate_session(synthetic_bundles(cams, rng, n=70, noise_px=0.12), C.Board(PATTERN, SQUARE, THICK))
    return rig, cams


def test_write_rig_json_roundtrip_and_derived_binned_projection(tmp_path):
    rig, _ = _small_rig_dict()
    # synthetic SIZE is already "binned"-sized; pretend it is a 2x larger full-resolution rig for the arithmetic
    full = json.loads(json.dumps(rig))
    for cam in full["cameras"].values():
        K = np.array(cam["K"])
        K[:2] *= 2.0
        cam["K"] = K.tolist()
        cam["image_size_wh"] = [SIZE[0] * 2, SIZE[1] * 2]
        cam["P"] = (K @ np.c_[np.array(cam["R_w2c"]), np.array(cam["t_w2c"])]).tolist()
    p_full = C.write_rig_json(tmp_path / "full.json", full)
    rig_full = load_rig_calibration_json(p_full)
    X = np.array([[0.1, -0.2, 0.0], [0.4, 0.3, 1.2], [-0.3, 0.1, 1.8]])
    for conv in ("scale", "pixel_centre"):
        b = C.derive_binned(full, 2, conv)
        rig_b = load_rig_calibration_json(C.write_rig_json(tmp_path / f"bin_{conv}.json", b))
        assert b["binning"]["principal_point_convention"] == conv and b["binning"]["verified"] is False
        for cf, cb in zip(rig_full.cameras, rig_b.cameras):
            assert cb.image_size_wh == (SIZE[0], SIZE[1])
            uf = cv2.projectPoints(X, cv2.Rodrigues(cf.R_w2c)[0], cf.t_w2c, cf.K, cf.dist)[0].reshape(-1, 2)
            ub = cv2.projectPoints(X, cv2.Rodrigues(cb.R_w2c)[0], cb.t_w2c, cb.K, cb.dist)[0].reshape(-1, 2)
            want = uf / 2.0 if conv == "scale" else (uf + 0.5) / 2.0 - 0.5
            assert np.allclose(ub, want, atol=1e-9)
            assert np.allclose(cb.centre_w, cf.centre_w)
            raw_f = full["cameras"][cf.serial]
            assert np.isclose(b["cameras"][cb.serial]["reprojection_rmse_px"], raw_f["reprojection_rmse_px"] / 2)
    with pytest.raises(ValueError):
        C.derive_binned(full, 2, "nearest")
    bad = json.loads(json.dumps(full))
    next(iter(bad["cameras"].values()))["P"][0][0] += 1.0                       # stale P is refused by the contract
    with pytest.raises(ValueError):
        C.write_rig_json(tmp_path / "bad.json", bad)
    assert not (tmp_path / "bad.json").exists() and not (tmp_path / "bad.json.tmp").exists()


@pytest.mark.parametrize("binning, expected", [("block_mean", "pixel_centre"), ("decimate", "scale")])
def test_binning_offset_estimator_on_rendered_images(binning, expected):
    """A static board rendered at 1624x1240, binned 2x2 by block averaging or decimated: the estimator returns the
    convention that matches the binning physics (method check only; it says nothing about the real camera)."""
    tex, A = board_texture(px=60)
    K = np.array([[1380.0, 0.0, 797.0], [0.0, 1380.0, 645.0], [0.0, 0.0, 1.0]])
    full_size = (1624, 1240)
    R, t = frontal_pose(distance=1.3, roll_deg=12.0, tilt_deg=(15.0, -10.0))
    full = render_view(K, None, R, t, full_size, tex, A, blur_sigma=1.2, ss=2)
    if binning == "block_mean":
        binned = full.reshape(620, 2, 812, 2).astype(np.float64).mean(axis=(1, 3)).round().astype(np.uint8)
    else:
        binned = np.ascontiguousarray(full[::2, ::2])
    cf, _ = C.detect_corners(full, PATTERN, method="classic", fast_check=False)
    cb, _ = C.detect_corners(binned, PATTERN, method="classic", fast_check=False)
    res = C.estimate_binning_offset(cf, cb, factor=2)
    assert res["matches"] == [expected], res
    assert all(abs(f["scale"] - 0.5) < 2e-4 for f in res["affine_fit"])


def test_binning_sensitivity_is_the_quarter_pixel_in_metres():
    rig, cams = _small_rig_dict()
    full = json.loads(json.dumps(rig))
    for cam in full["cameras"].values():
        K = np.array(cam["K"])
        K[:2] *= 2.0
        cam["K"] = K.tolist()
        cam["image_size_wh"] = [SIZE[0] * 2, SIZE[1] * 2]
        cam["P"] = (K @ np.c_[np.array(cam["R_w2c"]), np.array(cam["t_w2c"])]).tolist()
    X = board_world(FLOOR_R, np.array([0.0, 0.0, THICK]))
    obs = {}
    for s in sorted(cams)[:3]:
        c = full["cameras"][s]
        obs[s] = cv2.projectPoints(X, cv2.Rodrigues(np.array(c["R_w2c"]))[0], np.array(c["t_w2c"]),
                                   np.array(c["K"]), np.array(c["dist_coeffs"]))[0].reshape(-1, 2)
    res = C.binning_sensitivity(full, obs, 2)
    sh = res["shift_if_rig_uses_scale_mm"]
    # 0.25 binned px at ~690 px focal length and ~3 m: about 1 mm; never zero, never centimetres
    assert 0.2 < sh["mean_3d"] < 3.0, sh
    assert res["principal_point_difference_px"] == -0.25


def test_floor_screen_rejects_carried_boards():
    """calib_20261116: boards saved while carried (tilted / lifted) must not define the floor plane."""
    from scipy.spatial.transform import Rotation as Rot
    board = C.Board((11, 8), 0.045, 0.003)

    def T(rot_deg=(0, 0, 0), t=(0, 0, 0)):
        M = np.eye(4)
        M[:3, :3] = Rot.from_euler("xyz", rot_deg, degrees=True).as_matrix()
        M[:3, 3] = t
        return M
    poses = [T(t=(0, 0, 0)), T((0, 0, 30), (1.0, 0.5, 0.002)), T((0.4, 0, 0), (-0.5, 1, -0.001)),
             T((80, 0, 0), (0.2, 0.3, 0.6)),          # carried, nearly vertical
             T((0, 0, 0), (0.3, 0.3, 0.5))]           # held flat but 0.5 m above the floor
    r = C.screen_floor_boards(poses, board)
    assert [x["ok"] for x in r] == [True, True, True, False, False]
    assert r[3]["tilt_deg"] > 70 and r[4]["offset_m"] > 0.4


def _small_board_scene(seed=0, square_px=16.0, tilt=0.65):
    """1624x1240 carpet-like noise + a bright window + one small foreshortened printed board (white margin), about the
    size camera 143 saw on calib_20261116 floor/0014 (227 x 114 px)."""
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(70, 18, (1240, 1624)), 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    img[0:300, 900:1500] = 245                                        # window
    cols, rows = 11, 8
    sq = 40
    W, H = (cols + 3) * sq, (rows + 3) * sq                             # 1 extra square + white margin
    tex = np.full((H, W), 235, np.uint8)
    for j in range(rows + 1):
        for i in range(cols + 1):
            if (i + j) % 2 == 0:
                tex[int((j + 1) * sq):int((j + 2) * sq), int((i + 1) * sq):int((i + 2) * sq)] = 25
    s = square_px / sq
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    x0, y0 = 600.0, 800.0
    dst = np.float32([[x0, y0], [x0 + W * s, y0 - 20], [x0 + W * s + 40, y0 - 20 + H * s * tilt],
                      [x0 + 30, y0 + H * s * tilt]])
    Hm = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(tex, Hm, (1624, 1240), flags=cv2.INTER_AREA, borderValue=0)
    mask = cv2.warpPerspective(np.full((H, W), 255, np.uint8), Hm, (1624, 1240), borderValue=0)
    img = np.where(mask > 0, warped, img).astype(np.uint8)
    inner = np.float32([[(i + 2) * sq, (j + 2) * sq] for j in range(rows) for i in range(cols)]).reshape(-1, 1, 2)
    truth = cv2.perspectiveTransform(inner, Hm).reshape(-1, 2).astype(np.float64)
    return img, truth


def test_robust_roi_path_agrees_with_the_full_image_detection():
    """The crop-and-upscale path of method "robust" must give the full-image corners (refined on the original image):
    on calib_20261116 extrinsics the two agree to 0.003 px. (Boards so small / blurred that only the crop path finds
    them are less accurate: about 2 px on a synthetic 10 px-square board with blur 1.5 and 2.1 px median floor-view
    RMSE on the real session vs 1.7 px for classic detections; those views are marked how = "classic_roi".)"""
    img, truth = _small_board_scene()
    full, how = C.detect_corners(img, (11, 8), method="classic", fast_check=False)
    assert full is not None
    boxes = C._board_candidates(img, (11, 8))
    assert boxes, "the board region was not proposed"
    roi = next(r for r in (C._detect_in_roi(img, (11, 8), b) for b in boxes) if r is not None)
    roi = C.canonical_order(img, roi.astype(np.float32), (11, 8)).astype(np.float64)
    # 0.2 px, not 0: for squares this small the crop path refines with a smaller window (never spanning two corners)
    # than the full-image path's fixed 11 x 11; measured 0.12 px here, 0.003 px on the real session's larger boards.
    assert np.linalg.norm(roi - full, axis=1).max() < 0.2
    assert C.detect_corners(np.full((1240, 1624), 80, np.uint8), (11, 8), method="robust")[0] is None
