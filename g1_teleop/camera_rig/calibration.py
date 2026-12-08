"""Ported from scripts/calibrate_hik_cameras.py (git 97c45ce + working tree 2026-11-11). Changes: split into
importable steps (load_session, detect_corners, calibrate_intrinsics, per_view_pnp, chain_extrinsics,
init_board_poses, bundle_adjust, align_floor, floor_check, quality_checks, recapture_advice, write_rig_json,
derive_binned) driven by calibrate_session; the numerical path of the old tool is kept (detector flags, 11x11
sub-pixel window, CALIB_FIX_K3, iterative PnP, greedy chaining, 180-degree flip resolution with the 3.5 px rule, Huber
BA, floor plane, independent floor triangulation), so the old tool's settings reproduce its 2026-11-10 files
(tests/test_calib_regression.py). FIXED: corners found on the 2x upscaled floor image were mapped back with x / 2; the
cv2.resize pixel-centre convention needs (x + 0.5) / 2 - 0.5 (the old value is 0.25 px too large in u and v; used by
floor/0000 DB3104131 of the 2026-11-10 session). Gates are the documented 0.8 px / 3 mm (the old code defaults were
1.5 px / 8 mm, looser than its own docstring). ADDED: detector options (no FAST_CHECK; findChessboardCornersSB first
as in the old CAPTURE tool -- the old calibration tool's docstring said SB but its code used only the classic
detector); the 重构方案 world definition (board centre, operator facing direction); the 重构方案 mean-view-RMSE
metric; per-view errors, multi-view-only camera RMSE, image coverage and a re-capture list; BA convergence status in
words; derive_binned with an explicit principal-point convention and RMSE converted to binned pixels;
estimate_binning_offset (measures that convention from one static board seen at both binnings); compare_rigs.

Multi-camera checkerboard calibration with floor alignment (重构方案 §2.2) -- offline tooling of camera_rig.

Input:   bundles of synchronised views of one planar checkerboard. load_session(<session>) reads
         <session>/{intrinsics,extrinsics,floor}/<bundle>/<serial>.png + meta.json (written by
         g1_teleop.tools.calib_capture or the old scripts/hik_calib_capture.py; other phase directories are ignored).
         Board: pattern = (cols, rows) INNER corners, one odd and one even count (see canonical_order), square_m = the
         measured edge length (m), thickness_m = board thickness (m); floor bundles show the board lying on the floor.
Output:  calibrate_session -> (rig, report). rig = exactly the dict contracts.camera.load_rig_calibration_json reads:
         cameras{serial: serial, image_size_wh, K, dist_coeffs (k1 k2 p1 p2 k3), R_w2c, t_w2c, P = K [R | t] (for
         undistorted pixels), camera_centre_w, intrinsic_rmse_px, reprojection_rmse_px} plus metadata (world
         definition, board, detector). report = detections, per-camera and per-view errors, BA summary, floor check,
         gates (report["failures"]) and re-capture advice. derive_binned maps a rig to binned frames.
Units / frames: metres, radians; pixels of the stored images with the OpenCV convention (centre of pixel (0, 0) at
         (0.0, 0.0)). Board frame: corner 0 at the origin, +x along the `cols` corners, +y along the rows, z = x cross y.
         World W: right-handed, +Z = floor normal pointing towards the cameras, floor at z = 0 (board top at
         z = thickness), metres.
           world "board_corner" (default; the old tool's definition, kept so old and new rigs stay comparable):
               origin = corner 0 of the FIRST floor bundle's board, moved down by the thickness along the floor normal;
               +X = column direction (+x) of that board projected onto the floor plane.
           world "board_centre_forward" (重构方案 §2.2, contracts.conventions):
               origin = centre of the first floor board's corner grid projected onto the fitted floor plane (z = 0);
               +X = operator facing direction: the board column direction rotated by forward_yaw_deg about +Z
               (counter-clockwise seen from above), or the floor-plane displacement from the first floor board to a
               second floor capture `forward_bundle` (the board slid along the facing direction by >= 0.2 m).
           +Y = Z x X in both definitions.
Method:  1 detect_corners: classic findChessboardCorners (adaptive threshold + normalise [+ fast check]) + cornerSubPix
           (11x11 window, 50 iterations, 1e-3), floor views also on a 2x cubic upscale -- the old calibration tool --,
           or findChessboardCornersSB first (the old capture tool); then canonical_order.
         2 calibrate_intrinsics: cv2.calibrateCamera per camera over all its views (all phases), 5 distortion terms with
           k3 fixed at 0 unless free_k3.
         3 per_view_pnp + chain_extrinsics: pairwise relative poses, chained greedily from the reference camera (first
           serial) along the pair with the most shared bundles. mode "floor_preferred" (library default = the old
           tool: rotation mean / translation median, floor bundles only when a pair has any) or "robust_all"
           (configs/calibration.json since 2026-11-16: all shared bundles, medoid rotation, inliers within 5 deg,
           then mean / median of the inliers). Why: "floor_preferred" initialised 143->131 from ONE floor bundle
           and 150->143 from 11 floor bundles out of 73 (a flat board ~4 m away at ~30 deg looks ~80 px tall: the
           worst-conditioned PnP); the 150 extrinsics views then started 4.5-8 px off, were dropped by the corner-order
           check below and the rig failed (floor Z error 383 mm on calib_20261116, while those views are mutually
           consistent to 0.1-0.5 deg).
         4 init_board_poses: per bundle, the PnP board pose (both corner orders tried except for floor bundles) that best
           explains all its views; a view is reordered when its reversed order fits better; a view of a multi-camera,
           non-floor bundle whose initial error is >= flip_check_max_px (3.5 px) is dropped (floor views and
           single-view bundles are always kept).
         5 bundle_adjust: camera poses (reference fixed at identity) and board poses, intrinsics fixed, Huber loss
           (1 px), scipy least_squares trf with a sparse Jacobian, max_nfev 200 (the old limit; status 0 = stopped at the
           limit, reported in words).
         6 align_floor: plane through all floor-board corners (SVD), normal towards the cameras, world axes as above.
         7 floor_check: floor corners triangulated (DLT on undistorted rays) from the final cameras only, independent of
           the BA board poses: |z - thickness| (gate) and adjacent-corner distance vs the square size (reported).
         8 quality_checks (gates) and recapture_advice (worst / dropped views, weak camera links, image coverage).
Gates:   old tool (unchanged): per-camera bundle RMSE < 0.8 px, floor |z - thickness| max < 3 mm.
         重构方案 §2.2: mean over the kept views of the per-view RMSE < 1.5 px.
         RMSE everywhere = sqrt(mean(du^2 + dv^2)) over corners (the cv2.calibrateCamera convention). The per-camera
         bundle RMSE includes single-view bundles, whose board pose is fitted to that camera alone; the multi-view-only
         RMSE is reported next to it.
Failure: ValueError for a symmetric board, inconsistent bundles (serials / image size / pattern), a camera with fewer
         than min_views board views, a camera never linked to the others, no floor bundle, or no floor bundle seen by
         two cameras. A failed gate does NOT raise: it is listed in report["failures"] and the rig must not be used
         (tools/calibrate_rig.py then writes the report only). Unreadable images count as "not detected" and are
         listed in the report.
Verification: g1_teleop/tests/test_calib_synthetic.py (rendered boards: 180-degree ordering, binning offsets, an
         end-to-end session through the CLI; projected boards: intrinsics, BA on perturbed poses, floor alignment, both
         world definitions) and g1_teleop/tests/test_calib_regression.py (slow: the 2026-11-10 session vs the old files).
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

PHASES = ("intrinsics", "extrinsics", "floor")
DETECTORS = ("classic", "sb", "sb_then_classic", "robust")
WORLD_DEFINITIONS = ("board_corner", "board_centre_forward")
OLD_WORLD_TEXT = "right-handed, Z up, metres; X = floor board column direction; origin = floor board corner 0"
# principal point of a binned image (factor f); "scale" is what the old bin2 file used.
BINNING_CONVENTIONS = {"scale": "c_b = c / f", "pixel_centre": "c_b = (c + 0.5) / f - 0.5"}
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
SUBPIX_HALF_WINDOW = (5, 5)
LEAST_SQUARES_STATUS = {
    -1: "improper input parameters", 0: "stopped at max_nfev (not converged)", 1: "converged (gtol)",
    2: "converged (ftol)", 3: "converged (xtol)", 4: "converged (ftol and xtol)"}


# ---- board ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Board:
    pattern: tuple[int, int]     # inner corners (cols, rows)
    square_m: float              # measured edge length, metres
    thickness_m: float = 0.0     # board thickness (floor bundles: top surface at z = thickness)

    def __post_init__(self):
        cols, rows = (int(v) for v in self.pattern)
        if cols < 2 or rows < 2:
            raise ValueError(f"pattern {self.pattern}: need >= 2 inner corners per side")
        if not (math.isfinite(self.square_m) and self.square_m > 0.0):
            raise ValueError("square_m must be positive")
        if not (math.isfinite(self.thickness_m) and self.thickness_m >= 0.0):
            raise ValueError("thickness_m must be >= 0")
        object.__setattr__(self, "pattern", (cols, rows))

    @property
    def n_corners(self) -> int:
        return self.pattern[0] * self.pattern[1]

    @property
    def symmetric(self) -> bool:
        """True when a 180-degree rotation maps the board's square colours onto themselves (ordering ambiguous)."""
        cols, rows = self.pattern
        return (cols + rows) % 2 == 0 or cols == rows

    def object_points(self) -> np.ndarray:
        return board_points(self.pattern, self.square_m)


def board_points(pattern, square_m) -> np.ndarray:
    """(cols*rows, 3) corner coordinates in the board frame, row by row (OpenCV order), z = 0."""
    cols, rows = pattern
    grid = np.stack(np.meshgrid(np.arange(cols), np.arange(rows)), -1).reshape(-1, 2)
    return np.c_[grid * square_m, np.zeros(len(grid))].astype(np.float64)


def to_T(rvec, tvec) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(np.ravel(rvec)).as_matrix()
    T[:3, 3] = np.ravel(tvec)
    return T


def _f32(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32)


def _rms(a: np.ndarray) -> float:
    """sqrt(mean(du^2 + dv^2)) of an (N, 2) difference (cv2.calibrateCamera convention)."""
    return float(np.sqrt(np.mean(np.sum(np.asarray(a, dtype=np.float64) ** 2, axis=1))))


# ---- 1. corners -----------------------------------------------------------------------------------------------------
def canonical_order(gray: np.ndarray, corners: np.ndarray, pattern) -> np.ndarray:
    """Reverse the corner order if the inner square at corner 0 is the brighter one (180-degree ambiguity).

    For a board with one odd and one even inner-corner count a 180-degree rotation exchanges the colours of the squares
    at the two ends of the corner list, so "the square between corners 0, 1, cols, cols+1 is dark" picks one order."""
    cols, _ = pattern
    c = np.asarray(corners).reshape(-1, 2)

    def square_mean(i, j):
        quad = np.array([c[j * cols + i], c[j * cols + i + 1], c[(j + 1) * cols + i + 1], c[(j + 1) * cols + i]])
        centre = quad.mean(axis=0)
        poly = (centre + 0.5 * (quad - centre)).astype(np.int32)
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, poly, 1)
        return float(gray[mask > 0].mean()) if mask.any() else np.nan

    return c[::-1].copy() if square_mean(0, 0) > square_mean(1, 0) else c


ROI_MAX_UPSCALED_PX = 1600      # robust: longest side of an upscaled crop (time bound; boards that need more are big)


def _hole_clusters(cents: np.ndarray, need: int) -> list[np.ndarray]:
    """Groups of hole centroids linked by gaps <= 2.5 x the median nearest-neighbour gap (a printed grid of squares is
    one dense group; carpet texture holes are sparse). Groups with >= need members, largest first."""
    n = len(cents)
    d = np.linalg.norm(cents[:, None] - cents[None], axis=2)
    np.fill_diagonal(d, np.inf)
    link = d <= 2.5 * float(np.median(d.min(axis=1)))
    label = -np.ones(n, dtype=int)
    groups = []
    for i in range(n):
        if label[i] >= 0:
            continue
        stack, members = [i], []
        label[i] = len(groups)
        while stack:
            k = stack.pop()
            members.append(k)
            for j in np.nonzero(link[k] & (label < 0))[0]:
                label[j] = len(groups)
                stack.append(j)
        groups.append(np.array(members))
    return sorted((g for g in groups if len(g) >= need), key=len, reverse=True)


def _board_candidates(gray: np.ndarray, pattern, max_candidates: int = 4) -> list[tuple[int, int, int, int]]:
    """Bounding boxes (x0, y0, x1, y1) of the dark squares of a possible board: holes (dark blobs) inside locally bright
    regions (adaptive threshold against the surrounding mean, so windows / white walls elsewhere do not matter),
    grouped by spacing (_hole_clusters) so a board touching a bright floor patch still gets a tight box. Box = the
    group's extent plus one square gap. Most squares first."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    block = max(31, (min(gray.shape) // 8) | 1)
    bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, -8)
    contours, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    hier = hier[0]
    need = max(12, (pattern[0] + 1) * (pattern[1] + 1) // 6)       # a sixth of the squares (blurred ones merge)
    boxes = []
    for i, c in enumerate(contours):
        if hier[i][3] != -1 or cv2.contourArea(c) < 300:            # outer contours only
            continue
        cents, j = [], hier[i][2]
        while j != -1:
            a = cv2.contourArea(contours[j])
            if a >= 3:
                x, y, w, h = cv2.boundingRect(contours[j])
                cents.append((x + w / 2.0, y + h / 2.0))
            j = hier[j][0]
        if len(cents) < need:
            continue
        cents = np.asarray(cents)
        for g in _hole_clusters(cents, need)[:2]:
            pts = cents[g]
            d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
            np.fill_diagonal(d, np.inf)
            gap = float(np.median(d.min(axis=1)))
            x0, y0 = pts.min(axis=0) - 1.5 * gap
            x1, y1 = pts.max(axis=0) + 1.5 * gap
            boxes.append((len(g), (int(max(0, x0)), int(max(0, y0)), int(min(gray.shape[1], x1)),
                                   int(min(gray.shape[0], y1)))))
    boxes.sort(key=lambda t: -t[0])
    return [bx for _, bx in boxes[:max_candidates]]


def _detect_in_roi(gray: np.ndarray, pattern, box) -> np.ndarray | None:
    """Classic detection (ADAPTIVE_THRESH only: NORMALIZE_IMAGE made the crops of calib_20261116 fail) in a crop
    upscaled x2 / x3 / x4; corners mapped back with the pixel-centre convention of cv2.resize."""
    x0, y0, x1, y1 = box
    m = int(0.15 * max(x1 - x0, y1 - y0)) + 4
    x0, y0 = max(0, x0 - m), max(0, y0 - m)
    x1, y1 = min(gray.shape[1], x1 + m), min(gray.shape[0], y1 + m)
    crop = gray[y0:y1, x0:x1]
    for scale in (2.0, 3.0, 4.0):
        if max(crop.shape) * scale > ROI_MAX_UPSCALED_PX:      # large regions: the full-image pass covers them
            break
        up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        ok, corners = cv2.findChessboardCorners(up, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH)
        if ok:
            # back to original pixels, then sub-pixel refinement ON THE ORIGINAL image: refining in the upscaled crop
            # left the corners 1.2 px (median) from the full-image detection on calib_20261116; refined here they
            # agree to 0.003 px. Window shrunk with the square size so it never spans two corners.
            pts = ((corners.reshape(-1, 2).astype(np.float64) + 0.5) / scale - 0.5 + np.array([x0, y0]))
            grid = pts.reshape(pattern[1], pattern[0], 2)
            step = min(float(np.median(np.linalg.norm(np.diff(grid, axis=1), axis=2))),
                       float(np.median(np.linalg.norm(np.diff(grid, axis=0), axis=2))))
            hw = int(np.clip(np.floor(0.4 * step), 2, SUBPIX_HALF_WINDOW[0]))
            pts = cv2.cornerSubPix(gray, pts.astype(np.float32).reshape(-1, 1, 2), (hw, hw), (-1, -1), SUBPIX_CRITERIA)
            return pts.reshape(-1, 2).astype(np.float64)
    return None


def detect_corners(gray: np.ndarray, pattern, *, method: str = "classic", fast_check: bool = True,
                   allow_upscale: bool = False) -> tuple[np.ndarray | None, str]:
    """Inner corners of a `pattern` = (cols, rows) checkerboard in a uint8 grey image.

    Returns ((cols*rows, 2) float64 pixel corners in canonical order, how) or (None, "none"); how is "sb", "classic"
    or "classic_upscaled". method "classic" = the old calibration tool (with fast_check=True and allow_upscale for
    floor views); "sb_then_classic" = the old capture tool (findChessboardCornersSB with NORMALIZE_IMAGE, then the
    classic detector; it used fast_check=False). "robust" (NEW 2026-11-16): classic with fast_check on the full image,
    then classic (ADAPTIVE_THRESH only) in x2-x4 upscaled crops of board-like regions (how "classic_roi"). calib_20261116
    floor/0014: camera 127 saw the board clearly but CALIB_CB_FAST_CHECK rejected it; camera 143 saw it at ~8 x 5 px
    per square and neither the full image nor its 2x upscale was detected, a 3x crop was. `fast_check` and
    `allow_upscale` are ignored by "robust"."""
    if method not in DETECTORS:
        raise ValueError(f"unknown detector {method!r}; expected one of {DETECTORS}")
    if gray is None or gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("detect_corners needs a 2-D uint8 grey image")
    pattern = (int(pattern[0]), int(pattern[1]))
    if method == "robust":
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
        ok, corners = cv2.findChessboardCorners(gray, pattern, flags=flags)
        if ok:
            corners = cv2.cornerSubPix(gray, corners, SUBPIX_HALF_WINDOW, (-1, -1), SUBPIX_CRITERIA)
            return canonical_order(gray, corners, pattern).astype(np.float64), "classic"
        for box in _board_candidates(gray, pattern):
            corners = _detect_in_roi(gray, pattern, box)
            if corners is not None:
                return canonical_order(gray, corners.astype(np.float32), pattern).astype(np.float64), "classic_roi"
        return None, "none"
    if method in ("sb", "sb_then_classic"):
        ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            return canonical_order(gray, corners, pattern).astype(np.float64), "sb"
        if method == "sb":
            return None, "none"
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast_check:
        flags |= cv2.CALIB_CB_FAST_CHECK
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags=flags)
    if ok:
        corners = cv2.cornerSubPix(gray, corners, SUBPIX_HALF_WINDOW, (-1, -1), SUBPIX_CRITERIA)
        return canonical_order(gray, corners, pattern).astype(np.float64), "classic"
    if not allow_upscale:
        return None, "none"
    up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    ok, corners = cv2.findChessboardCorners(up, pattern, flags=flags)
    if ok:
        corners = cv2.cornerSubPix(up, corners, SUBPIX_HALF_WINDOW, (-1, -1), SUBPIX_CRITERIA)
        corners = (corners.astype(np.float64) + 0.5) / 2.0 - 0.5     # cv2.resize: up pixel x <-> (x + 0.5) / 2 - 0.5
        return canonical_order(gray, corners, pattern).astype(np.float64), "classic_upscaled"
    return None, "none"


@dataclass
class Bundle:
    """One synchronised capture: per-camera corners of the board (cameras that did not see it are absent)."""
    name: str                                   # "<phase>/<bundle directory>"
    phase: str                                  # intrinsics | extrinsics | floor
    serials: tuple[str, ...]
    image_size_wh: tuple[int, int]
    pattern: tuple[int, int]
    obs: dict[str, np.ndarray]                  # serial -> (N, 2) float64 pixels, canonical order
    how: dict[str, str] = field(default_factory=dict)    # serial -> detector path ("none" = not found)
    meta: dict = field(default_factory=dict)


def load_session(session_dir, *, method: str = "classic", fast_check: bool = True, floor_upscale: bool = True,
                 workers: int = 8, phases=PHASES) -> list[Bundle]:
    """Read and detect every <phase>/<bundle>/meta.json of a session, in sorted path order (the old tool's order)."""
    session_dir = Path(session_dir)
    meta_files = sorted(session_dir.glob("*/*/meta.json"))
    if not meta_files:
        raise ValueError(f"no bundles under {session_dir}")

    def _load_one(meta_file: Path):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("phase") not in phases:
            return None
        pattern = tuple(int(v) for v in meta["pattern"])
        obs, how = {}, {}
        for s in meta["serials"]:
            path = meta_file.parent / f"{s}.png"
            gray = (cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
                    if path.exists() else None)
            if gray is None:
                how[s] = "unreadable"
                continue
            corners, how[s] = detect_corners(gray, pattern, method=method, fast_check=fast_check,
                                             allow_upscale=floor_upscale and meta["phase"] == "floor")
            if corners is not None:
                obs[s] = corners
        return Bundle(name=f"{meta['phase']}/{meta_file.parent.name}", phase=meta["phase"],
                      serials=tuple(meta["serials"]), image_size_wh=tuple(int(v) for v in meta["image_size_wh"]),
                      pattern=pattern, obs=obs, how=how, meta=meta)

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        bundles = [b for b in pool.map(_load_one, meta_files) if b is not None]
    if not bundles:
        raise ValueError(f"no bundles of phases {tuple(phases)} under {session_dir}")
    return bundles


def check_bundles(bundles: list[Bundle], board: Board) -> tuple[list[str], tuple[int, int]]:
    """Serials (the first bundle's order) and image size; ValueError when bundles disagree or the board is wrong."""
    if board.symmetric:
        raise ValueError(f"board {board.pattern[0]}x{board.pattern[1]} is symmetric; need one odd and one even "
                         f"inner-corner count")
    if not bundles:
        raise ValueError("no bundles")
    serials, size = list(bundles[0].serials), tuple(bundles[0].image_size_wh)
    for b in bundles:
        if list(b.serials) != serials or tuple(b.image_size_wh) != size:
            raise ValueError(f"{b.name}: serials / image size differ from {bundles[0].name}")
        if tuple(b.pattern) != tuple(board.pattern):
            raise ValueError(f"{b.name}: pattern {b.pattern} != board {board.pattern}")
        for s, c in b.obs.items():
            if s not in serials or np.asarray(c).shape != (board.n_corners, 2):
                raise ValueError(f"{b.name}/{s}: unexpected camera or corner array")
    return serials, size


# ---- 2. intrinsics --------------------------------------------------------------------------------------------------
@dataclass
class Intrinsics:
    K: np.ndarray            # (3, 3)
    dist: np.ndarray         # (5,) k1 k2 p1 p2 k3
    rmse_px: float           # cv2.calibrateCamera RMS over all its views
    views: int
    std: dict = field(default_factory=dict)            # 1-sigma of fx fy cx cy (px) and k1 k2 p1 p2 k3
    view_rmse_px: list = field(default_factory=list)   # [(bundle name, RMSE px)] of the intrinsic fit
    phases: str = "all"                                # bundle phases that entered the fit


INTRINSIC_STD_NAMES = ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3")


def calibrate_intrinsics(bundles: list[Bundle], serials, image_size_wh, board: Board, *, free_k3: bool = False,
                         min_views: int = 8, phases=None) -> dict[str, Intrinsics]:
    """cv2.calibrateCameraExtended (same K, distortion and RMS as cv2.calibrateCamera, checked on the 2026-11-10
    session, plus the parameter standard deviations and per-view errors). phases = bundle phases whose views enter
    (None = all, the old tool). NEW 2026-11-16: the config uses ["intrinsics", "extrinsics"]: on calib_20261116 the
    floor views (far, ~30 deg grazing, ~2 px RMSE each) roughly doubled camera 131's intrinsic RMSE once the robust
    detector found 20 more of them."""
    obj = _f32(board.object_points())
    flags = 0 if free_k3 else cv2.CALIB_FIX_K3
    out = {}
    for s in serials:
        use = [b for b in bundles if phases is None or b.phase in phases]
        used = "all" if phases is None else "+".join(phases)
        if phases is not None and sum(s in b.obs for b in use) < min_views:     # too few: fall back, reported
            use, used = bundles, f"all (only {sum(s in b.obs for b in use)} views in {'+'.join(phases)})"
        names = [b.name for b in use if s in b.obs]
        img_pts = [_f32(b.obs[s]) for b in use if s in b.obs]
        if len(img_pts) < min_views:
            raise ValueError(f"{s}: only {len(img_pts)} board views, need >= {min_views}")
        rms, K, d, _, _, std_i, _, per_view = cv2.calibrateCameraExtended(
            [obj] * len(img_pts), img_pts, tuple(int(v) for v in image_size_wh), None, None, flags=flags)
        std_i = np.asarray(std_i, dtype=np.float64).ravel()
        out[s] = Intrinsics(K=np.asarray(K, dtype=np.float64), dist=np.asarray(d, dtype=np.float64).ravel()[:5],
                            rmse_px=float(rms), views=len(img_pts),
                            std={n: float(v) for n, v in zip(INTRINSIC_STD_NAMES, std_i)},
                            view_rmse_px=[(n, float(e)) for n, e in zip(names, np.asarray(per_view).ravel())],
                            phases=used)
    return out


# ---- 3. extrinsic initialisation ------------------------------------------------------------------------------------
def per_view_pnp(bundles: list[Bundle], serials, board: Board, intr: dict[str, Intrinsics]) -> dict:
    """{(bundle index, serial): T_cam_board (4x4)} from iterative PnP with the fixed intrinsics."""
    obj = board.object_points()
    pnp = {}
    for bi, b in enumerate(bundles):
        for s in serials:
            if s not in b.obs:
                continue
            ok, rv, tv = cv2.solvePnP(obj, _f32(b.obs[s]), intr[s].K, intr[s].dist, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                pnp[bi, s] = to_T(rv, tv)
    return pnp


CHAIN_INLIER_DEG = 5.0


def robust_relative_pose(Ts: list, *, inlier_deg: float = CHAIN_INLIER_DEG) -> tuple[np.ndarray, int]:
    """(4x4 relative pose, number of inliers) from per-bundle estimates: medoid of the rotations (smallest median
    angle to the others), inliers within inlier_deg of it (a reversed corner order gives a ~180 deg outlier, a poorly
    conditioned PnP a few degrees), rotation mean and translation median of the inliers."""
    R = Rotation.from_matrix([T[:3, :3] for T in Ts])
    n = len(Ts)
    ang = np.array([(R[i].inv() * R).magnitude() for i in range(n)]) if n > 1 else np.zeros((1, 1))
    med = int(np.argmin(np.median(ang, axis=1)))
    inl = [j for j in range(n) if ang[med, j] <= math.radians(inlier_deg)]
    rel = np.eye(4)
    rel[:3, :3] = Rotation.from_matrix([Ts[j][:3, :3] for j in inl]).mean().as_matrix()
    rel[:3, 3] = np.median([Ts[j][:3, 3] for j in inl], axis=0)
    return rel, len(inl)


CHAIN_INIT_MODES = ("floor_preferred", "robust_all")


def chain_extrinsics(bundles: list[Bundle], serials, pnp: dict, *, ref: str | None = None,
                     mode: str = "floor_preferred"):
    """Initial T_cam_ref for every camera (ref = first serial unless given).

    Returns (T_c_ref {serial: 4x4}, shared_views {"a-b": n} for a < b, chain [(camera, from camera, n, floor)]).
    ValueError when a camera never sees the board together with an already placed camera."""
    ref = serials[0] if ref is None else ref
    T_c_ref = {ref: np.eye(4)}
    pair = defaultdict(list)
    for bi in range(len(bundles)):
        seen = [s for s in serials if (bi, s) in pnp]
        for a in seen:
            for b in seen:
                if a != b:
                    pair[a, b].append((bi, pnp[bi, a] @ np.linalg.inv(pnp[bi, b])))
    chain = []
    while len(T_c_ref) < len(serials):
        best = max(((a, b) for (a, b) in pair if b in T_c_ref and a not in T_c_ref),
                   key=lambda k: len(pair[k]), default=None)
        if best is None:
            missing = [s for s in serials if s not in T_c_ref]
            raise ValueError(f"cameras {missing} never see the board together with calibrated cameras")
        a, b = best
        if mode == "robust_all":
            rel, n_used = robust_relative_pose([T for _, T in pair[a, b]])
        elif mode == "floor_preferred":                            # the old tool (tests/test_calib_regression.py)
            floor_Ts = [T for bi, T in pair[a, b] if bundles[bi].phase == "floor"]
            Ts = floor_Ts if floor_Ts else [T for _, T in pair[a, b]]
            rel = np.eye(4)
            rel[:3, :3] = Rotation.from_matrix([T[:3, :3] for T in Ts]).mean().as_matrix()
            rel[:3, 3] = np.median([T[:3, 3] for T in Ts], axis=0)
            n_used = len(Ts)
        else:
            raise ValueError(f"unknown chain init mode {mode!r}; expected one of {CHAIN_INIT_MODES}")
        T_c_ref[a] = rel @ T_c_ref[b]
        n_floor = sum(bundles[bi].phase == "floor" for bi, _ in pair[a, b])
        chain.append(dict(camera=a, via=b, shared_bundles=len(pair[a, b]), used=n_used, floor_bundles=n_floor,
                          floor_only=bool(n_floor) and n_floor == len(pair[a, b])))
    shared = {f"{a}-{b}": len(v) for (a, b), v in pair.items() if a < b}
    return T_c_ref, shared, chain


def _project(obj, T_c_b, K, dist) -> np.ndarray:
    rv, _ = cv2.Rodrigues(T_c_b[:3, :3])
    proj, _ = cv2.projectPoints(obj, rv, T_c_b[:3, 3], K, dist)
    return proj.reshape(-1, 2)


def init_board_poses(bundles: list[Bundle], serials, board: Board, intr: dict[str, Intrinsics], T_c_ref: dict,
                     pnp: dict, *, flip_check_max_px: float = 3.5):
    """Board pose per bundle in the reference frame, corner-order fixes and the observations kept for the BA.

    Returns (board_init {bundle index: T_ref_board}, kept [(bundle index, serial, (N, 2) corners)], obs_fixed
    {(bundle index, serial): corners in the order consistent with the board pose}, views [dict per detection])."""
    obj = board.object_points()
    obs = {(bi, s): b.obs[s] for bi, b in enumerate(bundles) for s in b.obs}
    used = sorted({bi for bi, _ in pnp})
    board_init, kept, views = {}, [], []
    for bi in used:
        b = bundles[bi]
        best_B, best_err = None, float("inf")
        for s in serials:
            if (bi, s) not in pnp:
                continue
            cands = (obs[bi, s],) if b.phase == "floor" else (obs[bi, s], obs[bi, s][::-1].copy())
            for cand in cands:
                ok, rv, tv = cv2.solvePnP(obj, _f32(cand), intr[s].K, intr[s].dist, flags=cv2.SOLVEPNP_ITERATIVE)
                if not ok:
                    continue
                B = np.linalg.inv(T_c_ref[s]) @ to_T(rv, tv)
                errs = []
                for s2 in serials:
                    if s2 not in b.obs:
                        continue
                    proj = _project(obj, T_c_ref[s2] @ B, intr[s2].K, intr[s2].dist)
                    p2 = obs[bi, s2]
                    errs.append(min(_rms(proj - p2), _rms(proj - p2[::-1])))
                if np.mean(errs) < best_err:
                    best_err, best_B = float(np.mean(errs)), B
        if best_B is None:
            raise ValueError(f"{b.name}: no PnP solution for any view")
        board_init[bi] = best_B
        for s in serials:
            if s not in b.obs:
                continue
            proj = _project(obj, T_c_ref[s] @ best_B, intr[s].K, intr[s].dist)
            p_raw = obs[bi, s]
            e_norm, e_flip = _rms(proj - p_raw), _rms(proj - p_raw[::-1])
            flipped = e_flip < e_norm
            if flipped:
                p_raw = p_raw[::-1].copy()
                obs[bi, s] = p_raw
                e_norm = e_flip
            keep = b.phase == "floor" or len(b.obs) == 1 or e_norm < flip_check_max_px
            views.append(dict(bundle=b.name, phase=b.phase, serial=s, n_detected=len(b.obs), how=b.how.get(s, ""),
                              init_rmse_px=float(e_norm), flipped=bool(flipped), kept=bool(keep), bi=bi))
            if keep:
                kept.append((bi, s, p_raw))
    return board_init, kept, obs, views


# ---- 5. bundle adjustment -------------------------------------------------------------------------------------------
@dataclass
class BundleAdjustment:
    T_c_ref: dict            # serial -> 4x4 camera-from-reference transform
    board_poses: dict        # bundle index -> 4x4 reference-from-board transform
    residual_px: np.ndarray  # (n_observations, n_corners) final residual norms (px)
    initial_rmse_px: float
    final_rmse_px: float
    status: int
    nfev: int
    message: str
    seconds: float


def bundle_adjust(observations, serials, board: Board, intr: dict[str, Intrinsics], T_c_ref: dict, board_init: dict,
                  *, ref: str | None = None, loss: str = "huber", f_scale_px: float = 1.0,
                  max_nfev: int | None = 200) -> BundleAdjustment:
    """Joint refinement of camera poses (ref fixed) and board poses; intrinsics fixed. observations =
    [(bundle index, serial, (N, 2) corners)], every bundle index must have a pose in board_init."""
    t0 = time.perf_counter()
    ref = serials[0] if ref is None else ref
    obj = board.object_points()
    used = sorted({bi for bi, _, _ in observations})
    cam_idx = {s: i for i, s in enumerate([s for s in serials if s != ref])}
    bnd_idx = {bi: i for i, bi in enumerate(used)}
    n_cam = 6 * len(cam_idx)
    x0 = np.zeros(n_cam + 6 * len(used))
    for s, i in cam_idx.items():
        x0[6 * i:6 * i + 3] = Rotation.from_matrix(T_c_ref[s][:3, :3]).as_rotvec()
        x0[6 * i + 3:6 * i + 6] = T_c_ref[s][:3, 3]
    for bi, i in bnd_idx.items():
        x0[n_cam + 6 * i:n_cam + 6 * i + 3] = Rotation.from_matrix(board_init[bi][:3, :3]).as_rotvec()
        x0[n_cam + 6 * i + 3:n_cam + 6 * i + 6] = board_init[bi][:3, 3]
    n_pts = len(obj)
    meas = np.concatenate([np.asarray(p, dtype=np.float64) for _, _, p in observations])
    obs_cam = np.repeat([cam_idx.get(s, -1) for _, s, _ in observations], n_pts)
    obs_bnd = np.repeat([bnd_idx[bi] for bi, _, _ in observations], n_pts)
    obs_serial = np.repeat([list(serials).index(s) for _, s, _ in observations], n_pts)
    Ks = np.stack([intr[s].K for s in serials])[obs_serial]
    Ds = np.stack([intr[s].dist for s in serials])[obs_serial]
    X_board = np.tile(obj, (len(observations), 1))

    def project(x):
        cams = x[:n_cam].reshape(-1, 6)
        bnds = x[n_cam:].reshape(-1, 6)
        Xr = Rotation.from_rotvec(bnds[obs_bnd, :3]).apply(X_board) + bnds[obs_bnd, 3:]
        is_ref = obs_cam < 0
        rv = np.where(is_ref[:, None], 0.0, cams[np.maximum(obs_cam, 0), :3])
        tv = np.where(is_ref[:, None], 0.0, cams[np.maximum(obs_cam, 0), 3:])
        Xc = Rotation.from_rotvec(rv).apply(Xr) + tv
        xn, yn = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
        r2 = xn * xn + yn * yn
        k1, k2, p1, p2, k3 = Ds.T
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        xd = xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
        yd = yn * radial + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
        u = Ks[:, 0, 0] * xd + Ks[:, 0, 1] * yd + Ks[:, 0, 2]
        v = Ks[:, 1, 1] * yd + Ks[:, 1, 2]
        return np.c_[u, v]

    def residual(x):
        return (project(x) - meas).ravel()

    sparsity = lil_matrix((2 * len(meas), len(x0)), dtype=np.uint8)
    rows = np.arange(len(meas))
    has = obs_cam >= 0
    for k in range(6):
        for r in (2 * rows, 2 * rows + 1):
            sparsity[r[has], 6 * obs_cam[has] + k] = 1
            sparsity[r, n_cam + 6 * obs_bnd + k] = 1
    init_rmse = float(np.sqrt(np.mean(residual(x0).reshape(-1, 2) ** 2) * 2))
    sol = least_squares(residual, x0, jac_sparsity=sparsity, loss=loss, f_scale=f_scale_px, x_scale="jac",
                        method="trf", max_nfev=max_nfev)
    err = np.linalg.norm(sol.fun.reshape(-1, 2), axis=1)
    T_new = {s: T.copy() for s, T in T_c_ref.items()}
    for s, i in cam_idx.items():
        T_new[s] = to_T(sol.x[6 * i:6 * i + 3], sol.x[6 * i + 3:6 * i + 6])
    boards = {bi: to_T(sol.x[n_cam + 6 * i:n_cam + 6 * i + 3], sol.x[n_cam + 6 * i + 3:n_cam + 6 * i + 6])
              for bi, i in bnd_idx.items()}
    return BundleAdjustment(T_c_ref=T_new, board_poses=boards, residual_px=err.reshape(len(observations), n_pts),
                            initial_rmse_px=init_rmse, final_rmse_px=float(np.sqrt(np.mean(err ** 2))),
                            status=int(sol.status), nfev=int(sol.nfev),
                            message=LEAST_SQUARES_STATUS.get(int(sol.status), str(sol.message)),
                            seconds=time.perf_counter() - t0)


# ---- 6. floor / world frame -----------------------------------------------------------------------------------------
FLOOR_MAX_TILT_DEG = 3.0
FLOOR_MAX_OFFSET_M = 0.05


def screen_floor_boards(floor_poses: list[np.ndarray], board: Board, *, max_tilt_deg: float = FLOOR_MAX_TILT_DEG,
                        max_offset_m: float = FLOOR_MAX_OFFSET_M) -> list[dict]:
    """Which floor-phase boards actually lie on one common floor plane. Reference = the medoid board (smallest median
    normal angle to the others); a board is rejected when its normal is more than max_tilt_deg from the reference
    normal or its centre is more than max_offset_m from the reference board's plane. Returns per board
    {index, tilt_deg, offset_m, ok}. Reason (NEW 2026-11-16): calib_20261116 floor/0006-0009 were saved while the
    operator carried the board (tilted 40-87 deg, 0.46-0.79 m above the floor) and pulled the fitted floor plane to a
    381 mm corner error. The thresholds are engineering choices (a flat board on a flat floor: < 1 deg / a few mm)."""
    obj = board.object_points()
    normals = np.array([T[:3, 2] for T in floor_poses])
    centres = np.array([T[:3, :3] @ obj.mean(axis=0) + T[:3, 3] for T in floor_poses])
    ang = np.degrees(np.arccos(np.clip(np.abs(normals @ normals.T), -1.0, 1.0)))
    ref = int(np.argmin(np.median(ang, axis=1)))
    out = []
    for k in range(len(floor_poses)):
        off = float(abs(normals[ref] @ (centres[k] - centres[ref])))
        out.append(dict(index=k, tilt_deg=float(ang[ref, k]), offset_m=off,
                        ok=bool(ang[ref, k] <= max_tilt_deg and off <= max_offset_m)))
    return out


def align_floor(floor_poses: list[np.ndarray], board: Board, cam_centres: np.ndarray, *,
                definition: str = "board_corner", forward_yaw_deg: float | None = None,
                forward_index: int | None = None, min_forward_displacement_m: float = 0.2):
    """World alignment from floor-board poses (T_ref_board, first = the reference floor board) in the frame of
    `cam_centres` ((n, 3) camera centres, used to orient the normal). Returns (R_align, t_align, info) with
    X_world = R_align X_ref + t_align."""
    if definition not in WORLD_DEFINITIONS:
        raise ValueError(f"unknown world definition {definition!r}; expected one of {WORLD_DEFINITIONS}")
    if not floor_poses:
        raise ValueError("no floor bundle: capture the board lying flat on the floor (phase floor)")
    obj = board.object_points()
    per_board = [(T[:3, :3] @ obj.T).T + T[:3, 3] for T in floor_poses]
    pts = np.concatenate(per_board)
    centre = pts.mean(axis=0)
    normal = np.linalg.svd(pts - centre)[2][-1]
    if np.median((np.asarray(cam_centres) - centre) @ normal) < 0:
        normal = -normal
    first = floor_poses[0]
    col_dir = first[:3, 0] - (first[:3, 0] @ normal) * normal
    col_dir /= np.linalg.norm(col_dir)
    info = dict(definition=definition, plane_rms_mm=float(np.sqrt(np.mean(((pts - centre) @ normal) ** 2)) * 1e3),
                per_board_offset_mm=[float(np.mean((p - centre) @ normal) * 1e3) for p in per_board],
                floor_boards=len(floor_poses))
    if definition == "board_corner":
        x_axis = col_dir
        origin = first[:3, 3] - board.thickness_m * normal
        info["text"] = OLD_WORLD_TEXT
    else:
        floor_d = float(normal @ centre) - board.thickness_m          # floor plane: normal . X = floor_d
        grid_centre = first[:3, :3] @ obj.mean(axis=0) + first[:3, 3]
        origin = grid_centre - (float(normal @ grid_centre) - floor_d) * normal
        if forward_index is not None:
            if not 0 < forward_index < len(floor_poses):
                raise ValueError("forward_index must point to a second floor board")
            other = floor_poses[forward_index]
            d = (other[:3, :3] @ obj.mean(axis=0) + other[:3, 3]) - grid_centre
            d -= (d @ normal) * normal
            if np.linalg.norm(d) < min_forward_displacement_m:
                raise ValueError(f"forward capture moved the board only {np.linalg.norm(d):.3f} m along the floor "
                                 f"(need >= {min_forward_displacement_m} m)")
            x_axis = d / np.linalg.norm(d)
            info["forward_source"] = "floor displacement"
            info["forward_displacement_m"] = float(np.linalg.norm(d))
            info["forward_yaw_vs_board_columns_deg"] = float(np.degrees(np.arctan2(
                np.cross(col_dir, x_axis) @ normal, col_dir @ x_axis)))
        elif forward_yaw_deg is not None:
            a = math.radians(float(forward_yaw_deg))
            x_axis = math.cos(a) * col_dir + math.sin(a) * np.cross(normal, col_dir)
            info["forward_source"] = "yaw from board columns"
            info["forward_yaw_vs_board_columns_deg"] = float(forward_yaw_deg)
        else:
            raise ValueError("world 'board_centre_forward' needs forward_yaw_deg or a forward floor bundle")
        x_axis /= np.linalg.norm(x_axis)
        info["text"] = ("right-handed, Z up (floor normal), metres; origin = first floor board centre on the floor; "
                        "X = operator facing direction (" + info["forward_source"] + ")")
    R_align = np.vstack([x_axis, np.cross(normal, x_axis), normal])
    t_align = -R_align @ origin
    return R_align, t_align, info


def apply_alignment(T_c_ref: dict, R_align: np.ndarray, t_align: np.ndarray) -> dict:
    """{serial: (R_w2c, t_w2c)} for X_world = R_align X_ref + t_align."""
    out = {}
    for s, T in T_c_ref.items():
        R = T[:3, :3] @ R_align.T
        out[s] = (R, T[:3, 3] - R @ t_align)
    return out


def triangulate_dlt(rays) -> np.ndarray:
    """rays = [(3x4 [R | t], (N, 2) undistorted normalised coords)] -> (N, 3) world points (linear DLT)."""
    n = len(rays[0][1])
    X = np.empty((n, 3))
    for j in range(n):
        A = np.concatenate([[u * P[2] - P[0], v * P[2] - P[1]] for P, uv in rays for u, v in [uv[j]]])
        h = np.linalg.svd(A)[2][-1]
        X[j] = h[:3] / h[3]
    return X


def floor_check(floor_obs: list[dict], cams: dict, intr: dict[str, Intrinsics], board: Board, serials,
                names: list[str] | None = None) -> dict:
    """Independent check: floor corners triangulated from the final cameras (not from the BA board poses).
    floor_obs = [{serial: corners}] per floor bundle; cams = {serial: (R_w2c, t_w2c)}. per_bundle (NEW 2026-11-16):
    max |z - thickness| per triangulated bundle and the cameras used, so the operator knows which board to re-take."""
    z_err, edge_err, used, per_bundle = [], [], 0, []
    for k, obs in enumerate(floor_obs):
        views = [s for s in serials if s in obs]
        if len(views) < 2:
            continue
        used += 1
        rays = []
        for s in views:
            und = cv2.undistortPoints(_f32(obs[s]).reshape(-1, 1, 2), intr[s].K, intr[s].dist).reshape(-1, 2)
            rays.append((np.c_[cams[s][0], cams[s][1]], und))
        X = triangulate_dlt(rays)
        z_err.extend(np.abs(X[:, 2] - board.thickness_m) * 1e3)
        per_bundle.append(dict(bundle=names[k] if names else str(k), cameras=views,
                               z_abs_err_mm_max=float(np.max(np.abs(X[:, 2] - board.thickness_m)) * 1e3)))
        grid = X.reshape(board.pattern[1], board.pattern[0], 3)
        edges = np.r_[np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel(),
                      np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel()]
        edge_err.extend(np.abs(edges - board.square_m) * 1e3)
    if not z_err:
        raise ValueError("no floor bundle is seen by two cameras; floor check impossible")
    return dict(bundles=len(floor_obs), bundles_triangulated=used, corners=len(z_err), per_bundle=per_bundle,
                z_abs_err_mm_max=float(np.max(z_err)), z_abs_err_mm_median=float(np.median(z_err)),
                square_len_err_mm_median=float(np.median(edge_err)), square_len_err_mm_max=float(np.max(edge_err)))


# ---- 8. gates and re-capture advice ---------------------------------------------------------------------------------
DEFAULT_GATES = {"max_camera_bundle_rmse_px": 0.8, "max_floor_z_err_mm": 3.0, "max_mean_view_rmse_px": 1.5}
DEFAULT_RECAPTURE = {"view_rmse_px": 1.0, "view_rmse_vs_median": 3.0, "min_shared_views": 5,
                     "min_image_coverage": 0.6, "coverage_grid": [8, 6], "max_listed": 15}


def quality_checks(cameras: dict, views: list[dict], floor: dict, gates: dict | None = None) -> dict:
    """Gates. cameras = report["cameras"], views = report["views"], floor = report["floor_check"]."""
    g = dict(DEFAULT_GATES, **(gates or {}))
    results, failures = [], []
    for s, r in cameras.items():
        ok = r["bundle_rmse_px"] < g["max_camera_bundle_rmse_px"]
        results.append(dict(gate="camera_bundle_rmse_px", camera=s, value=r["bundle_rmse_px"],
                            limit=g["max_camera_bundle_rmse_px"], passed=ok, source="old tool"))
        if not ok:
            failures.append(f"{s} bundle RMSE {r['bundle_rmse_px']:.3f} px")
    ok = floor["z_abs_err_mm_max"] < g["max_floor_z_err_mm"]
    results.append(dict(gate="floor_z_abs_err_mm_max", value=floor["z_abs_err_mm_max"],
                        limit=g["max_floor_z_err_mm"], passed=ok, source="old tool"))
    if not ok:
        failures.append(f"floor Z error {floor['z_abs_err_mm_max']:.2f} mm")
    kept = [v["final_rmse_px"] for v in views if v["kept"]]
    mean_view = float(np.mean(kept)) if kept else float("nan")
    ok = bool(kept) and mean_view < g["max_mean_view_rmse_px"]
    results.append(dict(gate="mean_view_rmse_px", value=mean_view, limit=g["max_mean_view_rmse_px"], passed=ok,
                        source="重构方案 §2.2"))
    if not ok:
        failures.append(f"mean view RMSE {mean_view:.3f} px")
    return dict(results=results, failures=failures, mean_view_rmse_px=mean_view)


def image_coverage(points: list[np.ndarray], image_size_wh, grid=(8, 6)) -> tuple[float, list[str]]:
    """Fraction of grid cells of the image that contain at least one detected corner, and the occupancy map
    (one string per grid row, '#' = covered, '.' = empty)."""
    w, h = image_size_wh
    nx, ny = int(grid[0]), int(grid[1])
    occ = np.zeros((ny, nx), dtype=bool)
    for p in points:
        p = np.asarray(p).reshape(-1, 2)
        ix = np.clip((p[:, 0] / w * nx).astype(int), 0, nx - 1)
        iy = np.clip((p[:, 1] / h * ny).astype(int), 0, ny - 1)
        occ[iy, ix] = True
    return float(occ.mean()), ["".join("#" if c else "." for c in row) for row in occ]


def recapture_advice(report: dict, serials, cfg: dict | None = None) -> dict:
    """What to capture again (重构方案 §2.2: locate abnormal views and ask for re-capture). Advisory, not a gate."""
    c = dict(DEFAULT_RECAPTURE, **(cfg or {}))
    kept = [v for v in report["views"] if v["kept"]]
    med = float(np.median([v["final_rmse_px"] for v in kept])) if kept else float("nan")
    limit = max(float(c["view_rmse_px"]), float(c["view_rmse_vs_median"]) * med) if kept else float("nan")
    worst = sorted(kept, key=lambda v: -v["final_rmse_px"])[: int(c["max_listed"])]
    flagged = [dict(bundle=v["bundle"], serial=v["serial"], final_rmse_px=round(v["final_rmse_px"], 3),
                    final_max_px=round(v["final_max_px"], 3), n_detected=v["n_detected"])
               for v in kept if v["final_rmse_px"] > limit]
    dropped = [dict(bundle=v["bundle"], serial=v["serial"], init_rmse_px=round(v["init_rmse_px"], 2))
               for v in report["views"] if not v["kept"]]
    weak_pairs = []
    for i, a in enumerate(serials):
        for b in serials[i + 1:]:
            n = report["shared_views"].get(f"{a}-{b}", report["shared_views"].get(f"{b}-{a}", 0))
            if n < int(c["min_shared_views"]):
                weak_pairs.append(dict(pair=f"{a}-{b}", shared_bundles=n))
    cams = {}
    for s in serials:
        r = report["cameras"][s]
        reasons = []
        if r["image_coverage"] < float(c["min_image_coverage"]):
            reasons.append(f"board corners cover only {r['image_coverage']:.0%} of the image grid "
                           f"(move the board into the empty cells for the intrinsics)")
        for gate in report["gates"]["results"]:
            if gate.get("camera") == s and not gate["passed"]:
                reasons.append(f"{gate['gate']} {gate['value']:.3f} >= {gate['limit']}")
        if r["multiview_observations"] == 0:
            reasons.append("never seen in a multi-camera bundle")
        if reasons:
            cams[s] = reasons
    floor_single = [b for b, n in report["floor_views"].items() if n < 2]
    return dict(view_rmse_limit_px=limit, median_view_rmse_px=med,
                worst_views=[dict(bundle=v["bundle"], serial=v["serial"], final_rmse_px=round(v["final_rmse_px"], 3),
                                  final_max_px=round(v["final_max_px"], 3)) for v in worst],
                flagged_views=flagged, dropped_views=dropped, weak_camera_pairs=weak_pairs, cameras=cams,
                floor_bundles_seen_by_one_camera=floor_single)


# ---- top level ------------------------------------------------------------------------------------------------------
DEFAULT_OPTIONS = {
    "free_k3": False, "min_views": 8, "intrinsic_phases": None, "chain_init": "floor_preferred",
    "flip_check_max_px": 3.5,
    "ba_loss": "huber", "ba_f_scale_px": 1.0, "ba_max_nfev": 200,
    "world": "board_corner", "forward_yaw_deg": None, "forward_bundle": None, "floor_bundle": None,
    "min_forward_displacement_m": 0.2, "binning_factor": 2,
}


def calibrate_session(bundles: list[Bundle], board: Board, options: dict | None = None, gates: dict | None = None,
                      recapture: dict | None = None) -> tuple[dict, dict]:
    """Whole pipeline (steps 2-8) on detected bundles. Returns (rig, report); see the module docstring."""
    o = dict(DEFAULT_OPTIONS, **(options or {}))
    t0 = time.perf_counter()
    serials, image_size = check_bundles(bundles, board)
    report: dict = dict(pattern=list(board.pattern), square_m=board.square_m, board_thickness_m=board.thickness_m,
                        image_size_wh=list(image_size), serials=list(serials), cameras={})
    intr = calibrate_intrinsics(bundles, serials, image_size, board, free_k3=o["free_k3"], min_views=o["min_views"],
                                phases=o["intrinsic_phases"])
    for s in serials:
        worst = sorted(intr[s].view_rmse_px, key=lambda v: -v[1])[:3]
        report["cameras"][s] = dict(views=intr[s].views, intrinsic_phases=intr[s].phases,
                                    intrinsic_rmse_px=intr[s].rmse_px,
                                    intrinsic_std=intr[s].std,
                                    intrinsic_worst_views=[dict(bundle=n, rmse_px=round(e, 3)) for n, e in worst])
    pnp = per_view_pnp(bundles, serials, board, intr)
    T_c_ref, shared, chain = chain_extrinsics(bundles, serials, pnp, mode=o["chain_init"])
    report["shared_views"] = shared
    report["chain"] = chain
    board_init, kept, obs_fixed, views = init_board_poses(bundles, serials, board, intr, T_c_ref, pnp,
                                                          flip_check_max_px=o["flip_check_max_px"])
    ba = bundle_adjust(kept, serials, board, intr, T_c_ref, board_init, loss=o["ba_loss"],
                       f_scale_px=o["ba_f_scale_px"], max_nfev=o["ba_max_nfev"])
    report["bundle_adjustment"] = dict(observations=len(kept), initial_rmse_px=ba.initial_rmse_px,
                                       final_rmse_px=ba.final_rmse_px, status=ba.status, status_text=ba.message,
                                       nfev=ba.nfev, max_nfev=o["ba_max_nfev"], loss=o["ba_loss"],
                                       f_scale_px=o["ba_f_scale_px"], seconds=round(ba.seconds, 2))
    # per-view and per-camera errors
    per_view = {(bi, s): ba.residual_px[k] for k, (bi, s, _) in enumerate(kept)}
    kept_per_bundle = defaultdict(int)
    for bi, _, _ in kept:
        kept_per_bundle[bi] += 1
    for v in views:
        e = per_view.get((v["bi"], v["serial"]))
        v["final_rmse_px"] = float(np.sqrt(np.mean(e ** 2))) if e is not None else float("nan")
        v["final_max_px"] = float(np.max(e)) if e is not None else float("nan")
        v["multiview"] = kept_per_bundle.get(v["bi"], 0) >= 2
    for s in serials:
        e = np.concatenate([per_view[bi, s2] for bi, s2, _ in kept if s2 == s]) if any(
            s2 == s for _, s2, _ in kept) else np.array([np.nan])
        mv = [per_view[bi, s2] for bi, s2, _ in kept if s2 == s and kept_per_bundle[bi] >= 2]
        mv_e = np.concatenate(mv) if mv else np.array([np.nan])
        cov, occ = image_coverage([b.obs[s] for b in bundles if s in b.obs], image_size,
                                  dict(DEFAULT_RECAPTURE, **(recapture or {}))["coverage_grid"])
        report["cameras"][s].update(
            bundle_rmse_px=float(np.sqrt(np.mean(e ** 2))), bundle_p99_px=float(np.percentile(e, 99)),
            multiview_rmse_px=float(np.sqrt(np.mean(mv_e ** 2))), multiview_observations=len(mv),
            ba_observations=sum(1 for _, s2, _ in kept if s2 == s), image_coverage=cov, image_coverage_map=occ)
    report["views"] = [{k: v[k] for k in ("bundle", "phase", "serial", "n_detected", "how", "init_rmse_px",
                                          "flipped", "kept", "multiview", "final_rmse_px", "final_max_px")}
                       for v in views]
    # floor and world frame
    floor_ids = [bi for bi in sorted(ba.board_poses) if bundles[bi].phase == "floor"]
    if len(floor_ids) >= 2:                               # boards not lying on the common floor are excluded, reported
        screen = screen_floor_boards([ba.board_poses[bi] for bi in floor_ids], board)
        report["floor_screen"] = [dict(bundle=bundles[floor_ids[r["index"]]].name, tilt_deg=round(r["tilt_deg"], 2),
                                       offset_mm=round(1e3 * r["offset_m"], 1), used=r["ok"]) for r in screen]
        floor_ids = [floor_ids[r["index"]] for r in screen if r["ok"]]
    if o["floor_bundle"] is not None:
        names = [bundles[bi].name for bi in floor_ids]
        if o["floor_bundle"] not in names:
            raise ValueError(f"floor bundle {o['floor_bundle']!r} not among the usable floor bundles {names}")
        k = names.index(o["floor_bundle"])
        floor_ids = [floor_ids[k]] + floor_ids[:k] + floor_ids[k + 1:]
    if not floor_ids:
        raise ValueError("no floor bundle: capture the board lying flat on the floor (phase floor)")
    forward_index = None
    if o["world"] == "board_centre_forward" and o["forward_bundle"] is not None:
        names = [bundles[bi].name for bi in floor_ids]
        if o["forward_bundle"] not in names:
            raise ValueError(f"forward bundle {o['forward_bundle']!r} not among the usable floor bundles {names}")
        forward_index = names.index(o["forward_bundle"])
    centres_ref = np.array([-ba.T_c_ref[s][:3, :3].T @ ba.T_c_ref[s][:3, 3] for s in serials])
    R_align, t_align, world = align_floor([ba.board_poses[bi] for bi in floor_ids], board, centres_ref,
                                          definition=o["world"], forward_yaw_deg=o["forward_yaw_deg"],
                                          forward_index=forward_index,
                                          min_forward_displacement_m=o["min_forward_displacement_m"])
    world["reference_floor_bundle"] = bundles[floor_ids[0]].name
    if forward_index is not None:
        world["forward_bundle"] = bundles[floor_ids[forward_index]].name
    report["world"] = world
    cams = apply_alignment(ba.T_c_ref, R_align, t_align)
    floor_obs = [{s: obs_fixed[bi, s] for s in serials if (bi, s) in obs_fixed} for bi in floor_ids]
    report["floor_views"] = {bundles[bi].name: len(fo) for bi, fo in zip(floor_ids, floor_obs)}
    report["floor_check"] = floor_check(floor_obs, cams, intr, board, serials,
                                        names=[bundles[bi].name for bi in floor_ids])
    report["gates"] = quality_checks(report["cameras"], report["views"], report["floor_check"], gates)
    report["failures"] = report["gates"]["failures"]
    report["recapture"] = recapture_advice(report, serials, recapture)
    report["detections"] = {b.name: sorted(b.obs) for b in bundles}
    report["detector_paths"] = {b.name: dict(b.how) for b in bundles}
    report["seconds_calibrate"] = round(time.perf_counter() - t0, 2)

    out_cams = {}
    for s in serials:
        R, t = cams[s]
        K, d = intr[s].K, intr[s].dist
        out_cams[s] = dict(serial=s, image_size_wh=list(image_size), K=K.tolist(), dist_coeffs=d.tolist(),
                           R_w2c=R.tolist(), t_w2c=t.tolist(), P=(K @ np.c_[R, t]).tolist(),
                           camera_centre_w=(-R.T @ t).tolist(), intrinsic_rmse_px=report["cameras"][s]["intrinsic_rmse_px"],
                           reprojection_rmse_px=report["cameras"][s]["bundle_rmse_px"])
    rig = dict(schema_version=1, calibration_timestamp_utc=datetime.now(timezone.utc).isoformat(), world=world["text"],
               world_definition={k: v for k, v in world.items() if k != "text"}, pattern=list(board.pattern),
               square_m=board.square_m, board_thickness_m=board.thickness_m,
               floor_z_max_abs_err_mm=report["floor_check"]["z_abs_err_mm_max"],
               mean_view_rmse_px=report["gates"]["mean_view_rmse_px"], cameras=out_cams)
    f = int(o["binning_factor"] or 1)
    if f > 1 and len(floor_obs[0]) >= 2 and all(v % f == 0 for v in image_size):
        report["binning_sensitivity"] = binning_sensitivity(rig, floor_obs[0], f)
    return rig, report


# ---- outputs --------------------------------------------------------------------------------------------------------
def write_rig_json(path, rig: dict) -> Path:
    """Write atomically and read back through contracts.camera.load_rig_calibration_json (raises if invalid)."""
    from ..contracts.camera import load_rig_calibration_json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(rig, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        load_rig_calibration_json(tmp)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)
    return path


def binned_coordinate(c, factor: int, convention: str):
    """Full-resolution pixel coordinate(s) -> binned pixel coordinate(s) (OpenCV pixel-centre coordinates);
    the same map gives the binned principal point. Works on floats and numpy arrays."""
    if convention == "scale":
        return c / factor
    if convention == "pixel_centre":
        return (c + 0.5) / factor - 0.5
    raise ValueError(f"unknown binning convention {convention!r}; expected one of {tuple(BINNING_CONVENTIONS)}")


def derive_binned(rig: dict, factor: int = 2, convention: str = "scale", *, verified: bool = False,
                  note: str = "") -> dict:
    """Rig for frames binned by `factor` (same cameras, same pose): fx, fy, skew / factor; principal point by
    `convention` ("scale": c / f, what the old physical_cameras_bin2_812x620.json used; "pixel_centre":
    (c + 0.5) / f - 0.5, a binned pixel = the mean of an f x f block); distortion (normalised coordinates), R, t
    unchanged; P recomputed; RMSE fields divided by the factor (pixels of the binned image -- the old bin2 file kept
    the full-resolution values)."""
    if int(factor) != factor or factor < 1:
        raise ValueError("factor must be a positive integer")
    factor = int(factor)
    if convention not in BINNING_CONVENTIONS:
        raise ValueError(f"unknown binning convention {convention!r}; expected one of {tuple(BINNING_CONVENTIONS)}")
    out = json.loads(json.dumps(rig))
    src_size = None
    for cam in out["cameras"].values():
        w, h = (int(v) for v in cam["image_size_wh"])
        if w % factor or h % factor:
            raise ValueError(f"{cam['serial']}: image size {w}x{h} not divisible by {factor}")
        src_size = [w, h]
        K = np.array(cam["K"], dtype=np.float64)
        Kb = K.copy()
        Kb[0, 0] = K[0, 0] / factor
        Kb[0, 1] = K[0, 1] / factor
        Kb[1, 1] = K[1, 1] / factor
        Kb[0, 2] = binned_coordinate(K[0, 2], factor, convention)
        Kb[1, 2] = binned_coordinate(K[1, 2], factor, convention)
        cam["image_size_wh"] = [w // factor, h // factor]
        cam["K"] = Kb.tolist()
        cam["P"] = (Kb @ np.column_stack([np.array(cam["R_w2c"]), np.array(cam["t_w2c"])])).tolist()
        for key in ("intrinsic_rmse_px", "reprojection_rmse_px"):
            if key in cam:
                cam[key] = float(cam[key]) / factor
    out["binning"] = dict(factor=factor, principal_point_convention=convention,
                          formula=BINNING_CONVENTIONS[convention], verified=bool(verified),
                          source_image_size_wh=src_size, rmse_fields="divided by the factor (binned pixels)",
                          note=note)
    return out


def binning_sensitivity(rig_full: dict, floor_obs: dict, factor: int = 2) -> dict:
    """What the choice of binning convention costs in metres: corners of one floor bundle (full-resolution pixels,
    >= 2 cameras, consistent corner order) are converted to binned pixels under the hypothesis that the camera bins
    f x f blocks ("pixel_centre") and triangulated with the binned rig of each convention. The "scale" rig then
    displaces the points by the returned amounts (with the opposite hypothesis the sign flips)."""
    if len(floor_obs) < 2:
        raise ValueError("binning_sensitivity needs a floor bundle seen by >= 2 cameras")
    pts = {}
    for conv in BINNING_CONVENTIONS:
        rig_b = derive_binned(rig_full, factor, conv)
        rays = []
        for s, uv in floor_obs.items():
            cam = rig_b["cameras"][s]
            uv_b = binned_coordinate(np.asarray(uv, dtype=np.float64), factor, "pixel_centre")
            und = cv2.undistortPoints(uv_b.reshape(-1, 1, 2), np.array(cam["K"]),
                                      np.array(cam["dist_coeffs"])).reshape(-1, 2)
            rays.append((np.c_[np.array(cam["R_w2c"]), np.array(cam["t_w2c"])], und))
        pts[conv] = triangulate_dlt(rays)
    d = pts["scale"] - pts["pixel_centre"]
    n = np.linalg.norm(d, axis=1)
    return dict(assumed_camera_binning=f"pixel_centre ({factor}x{factor} block mean)", factor=factor,
                principal_point_difference_px=binned_coordinate(0.0, factor, "pixel_centre"),
                cameras=sorted(floor_obs), corners=int(len(d)),
                shift_if_rig_uses_scale_mm=dict(mean_3d=float(n.mean() * 1e3), max_3d=float(n.max() * 1e3),
                                                mean_z=float(d[:, 2].mean() * 1e3),
                                                max_abs_z=float(np.abs(d[:, 2]).max() * 1e3)))


def estimate_binning_offset(corners_full, corners_binned, factor: int = 2, tol_px: float = 0.06) -> dict:
    """Measure the principal-point convention of binning from the SAME static board detected in a full-resolution
    frame and in a binned frame of the same, unmoved camera (corners in the same canonical order, several frames may
    be stacked). Model: u_b = u_full / f + o; o = 0 for "scale", 0.5 / f - 0.5 for "pixel_centre" (-0.25 for f = 2).
    Returns the mean offset per axis (binned px), its standard error, a free affine fit (scale should be 1 / f) and
    the conventions within tol_px on both axes ("matches", empty = neither)."""
    a = np.asarray(corners_full, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(corners_binned, dtype=np.float64).reshape(-1, 2)
    if a.shape != b.shape or a.shape[0] < 4:
        raise ValueError("need the same >= 4 corners in both images")
    d = b - a / factor
    off = d.mean(axis=0)
    se = d.std(axis=0, ddof=1) / math.sqrt(len(d))
    fit = []
    for k in range(2):
        A = np.c_[a[:, k], np.ones(len(a))]
        (scale, icpt), *_ = np.linalg.lstsq(A, b[:, k], rcond=None)
        fit.append(dict(scale=float(scale), intercept_px=float(icpt)))
    expected = {"scale": 0.0, "pixel_centre": 0.5 / factor - 0.5}
    matches = [name for name, o in expected.items() if np.all(np.abs(off - o) <= tol_px)]
    return dict(n_corners=int(len(d)), factor=factor, offset_px=off.tolist(), offset_se_px=se.tolist(),
                residual_rms_px=float(np.sqrt(np.mean(np.sum((d - off) ** 2, axis=1)))), affine_fit=fit,
                expected_offset_px=expected, tol_px=tol_px, matches=matches)


def measure_binning_pair(pair_dir, pattern, *, factor: int = 2, method: str = "classic", fast_check: bool = False,
                         tol_px: float = 0.06, max_jitter_px: float = 0.1) -> dict:
    """Binned principal-point convention from one binning_pair capture (tools/calib_capture.py --phase
    binning_pair: <serial>_b1_<k>.png and <serial>_b<factor>_<k>.png of a static board + meta.json). Per camera the
    corners of every frame are detected, averaged per binning (frame-to-frame jitter above max_jitter_px = something
    moved: no conclusion) and compared with estimate_binning_offset. conclusion = the one convention every camera
    matches, else None (then nothing is decided)."""
    pair_dir = Path(pair_dir)
    meta = json.loads((pair_dir / "meta.json").read_text(encoding="utf-8"))
    cams, matched = {}, []
    for s in meta["serials"]:
        per_bin, jitter = {}, {}
        for b in (1, factor):
            cs = []
            for k in range(len(meta["frames"].get(f"b{b}", []))):
                p = pair_dir / f"{s}_b{b}_{k}.png"
                gray = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE) if p.exists() else None
                if gray is not None:
                    c, _ = detect_corners(gray, pattern, method=method, fast_check=fast_check)
                    if c is not None:
                        cs.append(c)
            per_bin[b] = np.mean(cs, axis=0) if cs else None
            jitter[f"b{b}"] = float(np.max(np.std(cs, axis=0))) if len(cs) > 1 else float("nan")
            jitter[f"frames_b{b}"] = len(cs)
        if per_bin[1] is None or per_bin[factor] is None:
            cams[s] = dict(error="board not detected at both binnings", **jitter)
            continue
        est = estimate_binning_offset(per_bin[1], per_bin[factor], factor, tol_px)
        est.update(jitter)
        moved = any(np.isfinite(v) and v > max_jitter_px for k, v in jitter.items() if not k.startswith("frames"))
        if moved:
            est["error"] = f"corners moved between frames (> {max_jitter_px} px): static board required"
            est["matches"] = []
        cams[s] = est
        matched.append(set(est["matches"]))
    common = set.intersection(*matched) if matched and len(matched) == len(meta["serials"]) else set()
    return dict(pair=pair_dir.name, factor=factor, cameras=cams,
                conclusion=next(iter(common)) if len(common) == 1 else None)


def compare_rigs(new: dict, old: dict) -> dict:
    """Per-camera differences between two rig dicts (same serials): K relative differences, camera-centre distance
    (m), rotation angle (deg), distortion difference, RMSE fields."""
    out = {}
    for s in sorted(set(new["cameras"]) & set(old["cameras"])):
        a, b = new["cameras"][s], old["cameras"][s]
        Ka, Kb = np.array(a["K"]), np.array(b["K"])
        Ra, Rb = np.array(a["R_w2c"]), np.array(b["R_w2c"])
        ca = -Ra.T @ np.array(a["t_w2c"])
        cb = -Rb.T @ np.array(b["t_w2c"])
        rel = {k: float((Ka[i, j] - Kb[i, j]) / Kb[i, j]) for k, (i, j) in
               (("fx", (0, 0)), ("fy", (1, 1)), ("cx", (0, 2)), ("cy", (1, 2)))}
        cos = (np.trace(Ra @ Rb.T) - 1.0) / 2.0
        out[s] = dict(K_rel_diff=rel, K_rel_diff_max=max(abs(v) for v in rel.values()),
                      principal_point_diff_px=[float(Ka[0, 2] - Kb[0, 2]), float(Ka[1, 2] - Kb[1, 2])],
                      centre_diff_m=float(np.linalg.norm(ca - cb)), centre_new_m=ca.tolist(), centre_old_m=cb.tolist(),
                      rotation_diff_deg=float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))),
                      dist_diff=(np.array(a["dist_coeffs"]) - np.array(b["dist_coeffs"])).tolist(),
                      image_size_equal=list(a["image_size_wh"]) == list(b["image_size_wh"]),
                      intrinsic_rmse_px=[a.get("intrinsic_rmse_px"), b.get("intrinsic_rmse_px")],
                      reprojection_rmse_px=[a.get("reprojection_rmse_px"), b.get("reprojection_rmse_px")])
    return out
