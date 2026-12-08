"""Ported from scripts/hik_calib_capture.py (git 97c45ce + working tree 2026-11-11). Changes: acquisition through
g1_teleop.camera_rig.capture (HikRig: PTP + scheduled Action trigger, bundle assembly with the 100 us skew gate,
camera list / gains from configs/camera_rig.json) instead of the tool's own grab threads; Bayer conversion corrected
(perception_3d.debayer "rggb"; the old tool used COLOR_BAYER_RG2BGR, which exchanges red and blue -- geometry is
unaffected); the save decision is a pure class (BundleSelector) and the writer a pure function, both tested; the live
detector is the calibration's configured detector (the old tool used findChessboardCornersSB then classic, which found
boards the calibration's classic detector then missed); the undefined FAST constant of the old --pattern guess is
fixed; an existing bundle directory is never overwritten (numbering continues); new phase binning_pair (one static
board at binning 1 and 2, to measure the binned principal-point convention); --replay feeds a recorded session through
the same selector and writer (offline dry run, no cameras); meta.json gains tool, bayer_mode, seq, t_capture_s and the
capture settings; defaults in configs/calibration.json "capture".

Synchronised checkerboard capture for camera_rig.calibration (重构方案 §2.2). HARDWARE TOOL: it opens the cameras;
it was written without hardware access and has NOT been run on the rig.

  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.calib_capture --phase intrinsics|extrinsics|floor
      [--session NAME] [--pattern 11x8] [--binning 1] [--fps 10] [--exposure-us 5000] [--min-views N]
      [--min-interval-s 0.5] [--min-move-px 15] [--max-bundles 400] [--out-root data/calib_capture] [--no-window]
  ... --phase binning_pair --pattern 11x8 [--frames 5]      static board (e.g. on the floor), then nothing may move
  ... --replay data/calib_capture/<old session> --phase extrinsics --out-root <dir>   (offline, no cameras)

Phases: intrinsics (one camera at a time, board tilted over its whole image), extrinsics (board in the middle, seen by
        >= 2 cameras), floor (board flat on the floor, still; several positions; a second position slid along the
        operator's facing direction gives the 重构方案 +X axis: calibrate_rig --world board_centre_forward
        --forward-bundle floor/<id>), binning_pair (static board seen at binning 1 then binning 2).
Input:  the 4 cameras of configs/camera_rig.json (HikRig, PTP + Action, complete bundles only), or --replay.
Output: <out-root>/<session>/<phase>/<bundle:04d>/<serial>.png (BGR8, lossless) + meta.json:
          serials, dev_timestamps_s (PTP s), exposure_us (per camera), image_size_wh, binning, pattern, phase,
          detected (per camera), seq, t_capture_s, tool, bayer_mode, capture (trigger mode, fps, gains).
        binning_pair: <serial>_b1_<k>.png and <serial>_b2_<k>.png, k < --frames, + meta.json (per-frame device
        timestamps and image sizes); the measured convention is printed (camera_rig.calibration.measure_binning_pair)
        and calibrate_rig picks it up from the session.
Saving: a bundle is written when at least min_views cameras see the whole board, at least min_interval_s after the
        previous save, the board moved more than min_move_px (median corner shift) in some view, and the device
        timestamps of the bundle agree within max_spread_us. Window keys: q = stop, s = save this bundle now (>= 1 view).
Guidance: about once per second (and on every save) a "[提示] ..." line in Chinese: cameras that see the whole board,
        why the last bundle was not saved and what to do, saved counts vs. the suggested counts (SUGGESTED, advisory;
        intrinsics counted per camera, including earlier runs of the same session); a closing line names the next
        step. --live-jpg writes the corner mosaic for the console's live view (display only, removed at exit).
        Ctrl-C / SIGINT ends the phase normally (summary printed).
Units:  seconds (PTP device time, host monotonic time), microseconds (exposure), pixels.
Failure: camera / SDK / PTP errors from camera_rig.capture propagate (the rig is closed); an existing bundle directory
        or binning_pair directory is never overwritten (FileExistsError); a bundle with invalid views is never saved.
Verified: g1_teleop/tests/test_calib_capture.py (selector rules, writer format read back by load_session, replay of a
        rendered session; the hardware path only under @pytest.mark.hardware, not run).
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
import time
from typing import Callable, Iterator

import cv2
import numpy as np

from g1_teleop.camera_rig import calibration as C
from g1_teleop.config import REPO_ROOT, load_config
from g1_teleop.contracts.messages import FrameBundle

TOOL = "g1_teleop.tools.calib_capture"
PHASES = ("intrinsics", "extrinsics", "floor", "binning_pair")
EXPOSURE_PRESETS_US = {ord("1"): 5000.0, ord("2"): 7000.0, ord("3"): 12000.0, ord("4"): 20000.0}
DEFAULT_1GBE_SCPD_TICKS = 7500
DEFAULT_1GBE_MAX_FPS = 8.0
_FONT_BOLD_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)
_FONT_REG_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)
_DASHBOARD_FONTS: dict | None = None


# ---- pure parts (tested) --------------------------------------------------------------------------------------------
def pair_key(a: str, b: str) -> str:
    """Camera pair key 'serialA-serialB' (sorted)."""
    return "-".join(sorted((str(a), str(b))))


@dataclass
class BundleSelector:
    """The old tool's save rule + (NEW 2026-11-16) a pair quota. corners: {serial: (N, 2) or None}; dev_ts: {serial:
    device time s}. With pair_target > 0 a bundle seen by exactly two cameras is only saved while that pair has fewer
    than pair_target saved bundles (pair_counts, earlier runs of the session included); bundles seen by >= 3 cameras
    are always eligible. Reason: the 2026-11-16 session saved 25 bundles of the pair 143-150 and 19 of 127-131 but the
    two groups were linked by one usable bundle only, and the rig calibration failed (floor Z error 590 mm)."""
    min_views: int
    min_interval_s: float = 0.5
    min_move_px: float = 15.0
    max_spread_s: float = 1e-3
    pair_target: int = 0
    pair_counts: dict = field(default_factory=dict)
    still_s: float = 0.0             # > 0: the board must have been still this long in every seeing view (floor)
    still_px: float = 1.5            # median corner motion between consecutive frames that still counts as still
    last_corners: dict = field(default_factory=dict)
    last_save_s: float = -float("inf")
    _prev: dict = field(default_factory=dict)
    _still_since: float | None = None

    def _update_stillness(self, corners: dict, now_s: float) -> float:
        """Seconds the seen board has been still (same views, median corner step <= still_px); 0 on any change."""
        seen = {s for s, c in corners.items() if c is not None}
        still = bool(seen) and seen == set(self._prev) and all(
            float(np.median(np.linalg.norm(np.asarray(corners[s]) - self._prev[s], axis=1))) <= self.still_px
            for s in seen)
        self._prev = {s: np.asarray(corners[s], dtype=np.float64) for s in seen}
        if not still:
            self._still_since = now_s
        return now_s - self._still_since if self._still_since is not None else 0.0

    def decide(self, corners: dict, dev_ts: dict, now_s: float, force: bool = False) -> tuple[bool, str]:
        seen = [s for s, c in corners.items() if c is not None]
        still_for = self._update_stillness(corners, now_s) if self.still_s > 0 else 0.0
        ts = [float(t) for t in dev_ts.values()]
        if not ts or not np.all(np.isfinite(ts)):
            return False, "invalid device timestamps"
        if max(ts) - min(ts) >= self.max_spread_s:
            return False, f"timestamp spread {(max(ts) - min(ts)) * 1e6:.0f} us"
        if force:
            return (True, "forced") if seen else (False, "forced save needs >= 1 view")
        if len(seen) < self.min_views:
            return False, f"{len(seen)} views < {self.min_views}"
        if now_s - self.last_save_s < self.min_interval_s:
            return False, "too soon"
        if self.still_s > 0 and still_for < self.still_s:
            return False, f"board not still ({still_for:.1f} s < {self.still_s:.1f} s)"
        if self.pair_target > 0 and len(seen) == 2:
            key = pair_key(*seen)
            if self.pair_counts.get(key, 0) >= self.pair_target:
                return False, f"pair {key} already covered"
        moved = any(s not in self.last_corners
                    or float(np.median(np.linalg.norm(corners[s] - self.last_corners[s], axis=1))) > self.min_move_px
                    for s in seen)
        return (True, "new board position") if moved else (False, "board did not move")

    def commit(self, corners: dict, now_s: float) -> None:
        seen = sorted(s for s, c in corners.items() if c is not None)
        for s in seen:
            self.last_corners[s] = np.asarray(corners[s], dtype=np.float64)
        for i, a in enumerate(seen):
            for b in seen[i + 1:]:
                self.pair_counts[pair_key(a, b)] = self.pair_counts.get(pair_key(a, b), 0) + 1
        self.last_save_s = now_s


def next_bundle_id(phase_dir: Path) -> int:
    ids = [int(p.name) for p in phase_dir.glob("[0-9][0-9][0-9][0-9]") if p.is_dir()] if phase_dir.exists() else []
    return max(ids) + 1 if ids else 0


def write_bundle(phase_dir: Path, bundle_id: int, images: dict, meta: dict) -> Path:
    """<phase_dir>/<bundle_id:04d>/<serial>.png (lossless) + meta.json; never overwrites an existing bundle."""
    bdir = Path(phase_dir) / f"{bundle_id:04d}"
    bdir.mkdir(parents=True, exist_ok=False)
    for s in meta["serials"]:
        ok, buf = cv2.imencode(".png", images[s])
        if not ok:
            raise RuntimeError(f"PNG encoding failed for {s}")
        buf.tofile(str(bdir / f"{s}.png"))
    (bdir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return bdir


def bundle_meta(fb: FrameBundle, *, phase: str, pattern, binning: int, detected: dict, bayer_mode: str,
                capture: dict) -> dict:
    """meta.json in the old format (+ new fields). Only complete bundles are saved, so every view is valid."""
    h, w = fb.images.shape[1:3]
    return dict(serials=list(fb.camera_serials), dev_timestamps_s=[float(t) for t in fb.dev_timestamps_s],
                exposure_us=[float(fb.exposure_us)] * fb.n_cams, image_size_wh=[int(w), int(h)], binning=int(binning),
                pattern=[int(pattern[0]), int(pattern[1])], phase=phase,
                detected=[bool(detected.get(s, False)) for s in fb.camera_serials],
                seq=int(fb.seq), t_capture_s=float(fb.t_capture_s), tool=TOOL, bayer_mode=bayer_mode, capture=capture)


def to_bgr_views(fb: FrameBundle, bayer_mode: str) -> dict:
    """{serial: (H, W, 3) BGR} of the valid views (perception_3d.debayer owns the Bayer conversion)."""
    from g1_teleop.perception_3d.debayer import to_bgr8
    return {s: to_bgr8(fb.images[i], fb.pixel_format, bayer_mode)
            for i, s in enumerate(fb.camera_serials) if bool(fb.valid_cam_mask[i])}


def guess_pattern(gray: np.ndarray):
    """Inner-corner size of a visible checkerboard, largest first (the old tool's search; its FAST flag was undefined)."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    for cols in range(12, 3, -1):
        for rows in range(cols, 2, -1):
            for size in ((cols, rows), (rows, cols)):
                if cv2.findChessboardCorners(gray, size, flags=flags)[0]:
                    return size
    return None


# ---- operator guidance (pure, tested) -------------------------------------------------------------------------------
# Printed as "[提示] ..." lines: the console (scripts/g1_launcher.py) shows the last one next to the calibration status.
# Suggested counts are operator guidance, not gates; the gates are in calibrate_rig (configs/calibration.json).
PHASE_GUIDE = {
    "intrinsics": ("内参：一次只对一台相机，把棋盘举在离镜头 0.5–1.5 m 处，依次放到画面四角、四边和中心，"
                   "每个位置再左右/上下倾斜 20–40°。手只拿白边，棋盘四周离画面边缘留一些余量。"
                   "每到一个新位置停稳约半秒就会自动保存（两张至少隔 0.5 s）。"),
    "extrinsics": ("外参：只需采 4 组相邻相机对（闭环即可，完全不用采对角相机）。"
                   "站在场地中间，把棋盘朝向目标两台相邻相机的中间方向、微向上倾 20–35°，"
                   "每对换 4 个不同位置/倾斜角度，停稳半秒自动保存（共约 16 组）。"),
    "floor": ("地面：把棋盘平放在场地中央（操作员站立区），人离开画面，静止 1 秒自动保存；"
              "再挪到旁边 1 个新位置存第 2 组即可（建议 ≥2 组）。尽量让场地两侧相机都能看到。"
              "第一张所在位置就是世界原点。"),
    "binning_pair": "Binning 配对：棋盘静止放在地面，采集期间任何东西都不能动。",
}
SUGGESTED = {k: int(v) for k, v in load_config("calibration")["capture"]["suggested"].items()}  # intrinsics: per camera
PAIR_TARGET = {k: int(v) for k, v in load_config("calibration")["capture"].get("pair_target", {}).items()}
RING_PAIRS = [tuple(str(x) for x in p) for p in load_config("calibration")["capture"].get("ring_pairs", []) if len(p) == 2]

_WHY_CN = (
    ("invalid device timestamps", "相机时间戳无效（检查 PTP 同步）"),
    ("timestamp spread", "四台相机曝光不同步，本组丢弃（检查 PTP / 网络）"),
    ("forced save needs", "手动保存需要至少 1 台相机看到完整棋盘"),
    ("views <", None),
    ("too soon", "刚保存过，稍等"),
    ("board did not move", "棋盘位置和上一张一样，请换一个位置或角度"),
    ("pair ", None),
    ("board not still", None),                       # phase-specific text: _STILL_CN
    ("new board position", "已保存"),
    ("forced", "已手动保存"),
)


_STILL_CN = {
    "floor": "板子还在动：放平在地上、人离开，保持不动 1 秒后才会保存",
    "intrinsics": "板子还在动：在这个位置停稳约半秒就会保存",
    "extrinsics": "板子还在动：在这个位置停稳约半秒就会保存",
}


def why_cn(why: str, *, n_seen: int, min_views: int, phase: str) -> str:
    """Chinese, actionable version of BundleSelector.decide's reason."""
    if why.startswith("board not still"):
        return _STILL_CN.get(phase, "板子还在动：停稳后才会保存")
    if why.startswith("pair ") and why.endswith("already covered"):
        a, b = why.split()[1].split("-")
        return (f"{a[-3:]} 和 {b[-3:]} 的同框画面已经够了，不再保存：转向「还缺同框」的相机对，"
                "或让第 3 台相机也看到（板面朝斜上方）")
    for key, txt in _WHY_CN:
        if why.startswith(key) or (key == "views <" and key in why):
            if txt is not None:
                return txt
            if n_seen == 0:
                return ("没有相机看到完整棋盘：整块棋盘都要在画面内，避免反光/过暗/过远"
                        + ("，平放时可让相机俯视角大一些" if phase == "floor" else ""))
            return f"只有 {n_seen} 台相机看到完整棋盘，至少需要 {min_views} 台：把棋盘移到相机视野的重叠区"
    return why


def _ring_pair_keys(serials: list[str], ring_pairs=None) -> list[str]:
    """Reachable adjacent perimeter pairs for a ring of >= 4 cameras (excludes opposite diagonal pairs)."""
    s_sorted = sorted(serials)
    s_set = set(s_sorted)
    rp = RING_PAIRS if ring_pairs is None else ring_pairs
    matched = [pair_key(a, b) for a, b in rp if a in s_set and b in s_set and a != b]
    if matched and len(matched) >= len(s_sorted):
        return list(dict.fromkeys(matched))
    if len(s_sorted) >= 4:
        return [pair_key(s_sorted[i], s_sorted[(i + 1) % len(s_sorted)]) for i in range(len(s_sorted))]
    return [pair_key(a, b) for i, a in enumerate(s_sorted) for b in s_sorted[i + 1:]]


def pair_status(serials, pair_counts: dict, target: int, *, ring_pairs=None) -> dict:
    """Coverage of the camera pairs for the rig graph. strong pair = >= target shared bundles. ready = every camera has
    >= 2 strong partners (with 4 cameras: at least a closed loop, so losing one link does not split the rig).
    todo = prefers reachable adjacent ring pairs over physically-opposite diagonal pairs, then highest count."""
    serials = sorted(serials)
    rkeys = _ring_pair_keys(serials, ring_pairs=ring_pairs)
    rset = set(rkeys)
    strong = {s: [t for t in serials if t != s and pair_counts.get(pair_key(s, t), 0) >= target] for s in serials}
    todo = []
    for s in serials:
        if len(strong[s]) >= 2:
            continue
        cand = sorted(
            (t for t in serials if t != s and t not in strong[s]),
            key=lambda t: (0 if pair_key(s, t) in rset else 1, -pair_counts.get(pair_key(s, t), 0), t),
        )
        for t in cand[: 2 - len(strong[s])]:
            k = pair_key(s, t)
            if k not in [x[0] for x in todo]:
                todo.append((k, pair_counts.get(k, 0)))
    return {"ready": bool(serials) and all(len(v) >= 2 for v in strong.values()), "strong": strong, "todo": todo,
            "target": target, "ring_pairs": rkeys}


def _pair_cn(key: str) -> str:
    a, b = key.split("-")
    return f"{a[-3:]}-{b[-3:]}"


def progress_tip(*, phase: str, seen: list, serials: list, why: str, min_views: int, saved_total: int,
                 per_camera: dict, pair_counts: dict | None = None) -> str:
    """One "[提示]" line: what the cameras see now, what was saved, what to do next."""
    short = {s: s[-3:] for s in serials}
    see = "、".join(short[s] for s in seen) if seen else "无"
    parts = [f"看到棋盘 {len(seen)}/{len(serials)} 台（{see}）", why_cn(why, n_seen=len(seen), min_views=min_views,
                                                                  phase=phase)]
    target = SUGGESTED.get(phase)
    if phase == "intrinsics":
        counts = " ".join(f"{short[s]}:{per_camera.get(s, 0)}" for s in serials)
        parts.append(f"每台已存 {counts}（建议每台 ≥{target}）")
        low = [short[s] for s in serials if per_camera.get(s, 0) < (target or 0)]
        parts.append(f"接下来对准 {low[0]}" if low else "每台都够了，可以停止并进入外参")
    elif phase == "extrinsics" and PAIR_TARGET.get("extrinsics"):
        ps = pair_status(serials, pair_counts or {}, PAIR_TARGET["extrinsics"])
        parts.append(f"已存 {saved_total} 组")
        if ps["ready"]:
            parts.append("每台相机都和 ≥2 台有足够同框，外参够了，可以停止并进入地面")
        else:
            parts.append("还缺同框：" + "，".join(f"{_pair_cn(k)} {n}/{ps['target']}" for k, n in ps["todo"])
                         + f" → 把棋盘转到 {_pair_cn(ps['todo'][0][0]).replace('-', ' 和 ')} 中间，板面朝斜上方")
    elif target:
        parts.append(f"已存 {saved_total} 组（建议 ≥{target}）")
        if saved_total >= target:
            parts.append("数量够了，可以停止并进入下一阶段" if phase == "extrinsics" else "数量够了，可以停止并求解标定")
    return " · ".join(parts)


def detect_corners_live(gray: np.ndarray, pattern, *, method: str = "robust", fast_check: bool = True,
                        allow_upscale: bool = False,
                        hint_box: tuple[int, int, int, int] | None = None) -> tuple[np.ndarray | None, str]:
    """Low-latency checkerboard corner detector for live capture (~7x faster than serial full-first robust).

    For method == "robust": searches candidate board ROIs (starting with previous-frame `hint_box` when available)
    at 1.0x first (~5-10 ms), then a 0.75x (~1220 px) full-image FAST_CHECK pass to rescue boards missed by
    `_board_candidates`, then 2.0x / 3.0x (and 4.0x when allow_upscale=True for distant/oblique extrinsics and
    floor boards) on compact crops; sub-pixel cornerSubPix is always refined on the original full-resolution `gray`.
    For all other methods, delegates directly to camera_rig.calibration.detect_corners.
    """
    if method != "robust":
        return C.detect_corners(gray, pattern, method=method, fast_check=fast_check, allow_upscale=allow_upscale)
    if gray is None or gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("detect_corners_live needs a 2-D uint8 grey image")
    pattern = (int(pattern[0]), int(pattern[1]))
    cands = C._board_candidates(gray, pattern, max_candidates=4)
    if hint_box is not None:
        cands = [hint_box] + [b for b in cands if b != hint_box]
    crops = []
    for x0, y0, x1, y1 in cands:
        m = int(0.15 * max(x1 - x0, y1 - y0)) + 4
        cx0, cy0 = max(0, x0 - m), max(0, y0 - m)
        cx1, cy1 = min(gray.shape[1], x1 + m), min(gray.shape[0], y1 + m)
        if cx1 > cx0 + 8 and cy1 > cy0 + 8:
            crops.append((cx0, cy0, gray[cy0:cy1, cx0:cx1]))

    def _refine_and_order(pts_xy: np.ndarray) -> np.ndarray:
        grid = pts_xy.reshape(pattern[1], pattern[0], 2)
        step = min(float(np.median(np.linalg.norm(np.diff(grid, axis=1), axis=2))),
                   float(np.median(np.linalg.norm(np.diff(grid, axis=0), axis=2))))
        hw = int(np.clip(np.floor(0.4 * step), 2, C.SUBPIX_HALF_WINDOW[0]))
        pts = cv2.cornerSubPix(gray, pts_xy.astype(np.float32).reshape(-1, 1, 2), (hw, hw), (-1, -1), C.SUBPIX_CRITERIA)
        return C.canonical_order(gray, pts.astype(np.float32), pattern).astype(np.float64)

    for cx0, cy0, crop in crops:
        ok, c = cv2.findChessboardCorners(crop, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH)
        if ok:
            return _refine_and_order(c.reshape(-1, 2).astype(np.float64) + np.array([cx0, cy0])), "roi_1x"

    # Pass 2: full-image fast fallback (~0.75x = 1220px on 1624x1240; rescues boards missed by _board_candidates)
    full_sc = min(1.0, 1220.0 / float(max(gray.shape)))
    probe = gray if full_sc >= 0.99 else cv2.resize(gray, None, fx=full_sc, fy=full_sc, interpolation=cv2.INTER_AREA)
    ok, c = cv2.findChessboardCorners(
        probe, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    if ok:
        pts = c.reshape(-1, 2).astype(np.float64)
        if full_sc < 0.99:
            pts = (pts + 0.5) / full_sc - 0.5
        return _refine_and_order(pts), "full_fast"

    # Pass 3: upscaled compact ROIs for distant / oblique boards (2x/3x/4x when allow_upscale else 2x/3x)
    scale_caps = ((2.0, 1200), (3.0, 1100), (4.0, 1000)) if allow_upscale else ((2.0, 1100), (3.0, 1000))
    for sc, max_up in scale_caps:
        for cx0, cy0, crop in crops:
            if max(crop.shape) * sc > max_up:
                continue
            up = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
            ok, c = cv2.findChessboardCorners(up, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH)
            if ok:
                pts = (c.reshape(-1, 2).astype(np.float64) + 0.5) / sc - 0.5 + np.array([cx0, cy0])
                return _refine_and_order(pts), f"roi_{sc:.0f}x"

    return None, "none"


def detect_nic_link_mbps(iface: str | None) -> int | None:
    """Read Linux link speed (Mb/s) from /sys/class/net/<iface>/speed; None if unavailable or unknown."""
    if not iface:
        return None
    try:
        val = int(Path(f"/sys/class/net/{iface}/speed").read_text(encoding="utf-8").strip())
        return val if val > 0 else None
    except (OSError, ValueError):
        return None


def choose_1gbe_capture_pacing(*, binning: int, fps: float, link_mbps: int | None,
                               scpd_ticks: int | None) -> tuple[float, int | None]:
    """Return (effective_fps, uniform_scpd_ticks_or_None) so 4x binning=1 cameras do not overflow a 1 GbE host port.

    Explicit scpd_ticks always wins. When binning == 1 on a <=1000 Mb/s host NIC, caps fps to 8 Hz and applies
    uniform GevSCPD = 7500 ticks (~60 us/pkt -> ~195 Mb/s per camera); on 10 GbE or binning 2, leaves defaults intact.
    """
    if scpd_ticks is not None:
        return float(fps), int(scpd_ticks)
    if int(binning) == 1 and link_mbps is not None and 0 < int(link_mbps) <= 1000:
        return min(float(fps), DEFAULT_1GBE_MAX_FPS), DEFAULT_1GBE_SCPD_TICKS
    return float(fps), None


def link_reused_intrinsics(out_dir: Path, source_session: Path) -> Path:
    """Symlink <out_dir>/intrinsics -> <source_session>/intrinsics when camera intrinsics have not changed."""
    src_intr = Path(source_session).resolve() / "intrinsics"
    if not src_intr.is_dir():
        raise FileNotFoundError(f"reuse-intrinsics source has no intrinsics directory: {src_intr}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "intrinsics"
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and dst.resolve() == src_intr:
            return dst
        raise FileExistsError(f"refusing to overwrite existing intrinsics at {dst}")
    try:
        rel = os.path.relpath(src_intr, out_dir.resolve())
        dst.symlink_to(rel)
    except ValueError:
        dst.symlink_to(src_intr)
    return dst


def _get_dashboard_fonts() -> dict | None:
    """Lazy-load Pillow CJK fonts; returns None when Pillow or CJK fonts are unavailable (falls back to OpenCV)."""
    global _DASHBOARD_FONTS
    if _DASHBOARD_FONTS is not None:
        return _DASHBOARD_FONTS or None
    try:
        from PIL import ImageFont
    except ImportError:
        _DASHBOARD_FONTS = {}
        return None
    bold_p = next((p for p in _FONT_BOLD_CANDIDATES if Path(p).is_file()), None)
    reg_p = next((p for p in _FONT_REG_CANDIDATES if Path(p).is_file()), None) or bold_p
    if bold_p is None or reg_p is None:
        _DASHBOARD_FONTS = {}
        return None
    _DASHBOARD_FONTS = {
        "title": ImageFont.truetype(bold_p, 26),
        "big_num": ImageFont.truetype(bold_p, 38),
        "section": ImageFont.truetype(bold_p, 19),
        "body_b": ImageFont.truetype(bold_p, 17),
        "body": ImageFont.truetype(reg_p, 16),
        "small": ImageFont.truetype(reg_p, 14),
        "pill": ImageFont.truetype(bold_p, 22),
    }
    return _DASHBOARD_FONTS


def _wrap_cjk(text: str, font, max_w: int, draw) -> list[str]:
    lines: list[str] = []
    cur = ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        test = cur + ch
        if draw.textlength(test, font=font) > max_w and cur:
            lines.append(cur)
            cur = ch
        else:
            cur = test
    if cur:
        lines.append(cur)
    return lines


def render_dashboard_panel(*, height: int, width: int, phase: str, session: str, serials: list[str], seen: list[str],
                           saved_total: int, disp_fps: float, cur_exp_us: float, why: str, min_views: int,
                           still_frac: float, per_camera: dict, pair_counts: dict, pair_target: int,
                           recent_saves, flash_saved: bool, saved_label: str) -> np.ndarray:
    """Right-hand live progress/counter panel (BGR uint8); uses Pillow + CJK font with OpenCV fallback."""
    fonts = _get_dashboard_fonts()
    if fonts is None:
        panel = np.full((height, width, 3), (33, 26, 22), dtype=np.uint8)
        cv2.putText(panel, f"{phase.upper()} | {session}", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 220, 120), 2)
        cv2.putText(panel, f"saved={saved_total}  fps={disp_fps:.1f}  exp={cur_exp_us/1000:.0f}ms",
                    (16, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 230, 240), 1)
        cv2.putText(panel, f"seen={len(seen)}/{len(serials)}: {','.join(s[-3:] for s in seen) or 'none'}",
                    (16, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 245, 140), 1)
        cv2.putText(panel, why[:46], (16, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 1)
        return panel

    from PIL import Image, ImageDraw
    bg, card, border = (22, 26, 33), (33, 39, 49), (54, 63, 78)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    pad, y = 20, 18
    phase_cn = {"intrinsics": "内参采集", "extrinsics": "外参采集", "floor": "地面采集"}.get(phase, phase)

    # Header card
    draw.rounded_rectangle([pad, y, width - pad, y + 112], radius=12, fill=card, outline=border, width=1)
    draw.text((pad + 16, y + 12), f"{phase_cn} · {phase.upper()}", font=fonts["title"], fill=(110, 215, 255))
    draw.text((pad + 16, y + 48), f"会话：{session}", font=fonts["small"], fill=(165, 178, 198))
    draw.text((pad + 16, y + 74), f"帧率 {disp_fps:.1f} fps   |   曝光 {cur_exp_us / 1000:.0f} ms",
              font=fonts["body"], fill=(210, 222, 238))
    cnt_txt = f"{saved_total}"
    draw.text((width - pad - 20 - draw.textlength(cnt_txt, font=fonts["big_num"]), y + 14),
              cnt_txt, font=fonts["big_num"], fill=(80, 245, 145))
    lbl_txt = "已存组数"
    draw.text((width - pad - 20 - draw.textlength(lbl_txt, font=fonts["small"]), y + 66),
              lbl_txt, font=fonts["small"], fill=(160, 175, 195))
    y += 126

    # Live detection pills + stillness bar
    draw.rounded_rectangle([pad, y, width - pad, y + 146], radius=12, fill=card, outline=border, width=1)
    draw.text((pad + 16, y + 10), f"实时识别：{len(seen)} / {len(serials)} 台相机看到完整棋盘",
              font=fonts["section"], fill=(235, 240, 248))
    pill_y, gap = y + 44, 10
    n_pills = max(1, min(4, len(serials)))
    pill_w = (width - 2 * pad - 32 - (n_pills - 1) * gap) // n_pills
    seen_set = set(seen)
    for i, s in enumerate(serials[:4]):
        px0 = pad + 16 + i * (pill_w + gap)
        ok = s in seen_set
        draw.rounded_rectangle([px0, pill_y, px0 + pill_w, pill_y + 44], radius=8,
                               fill=(28, 155, 78) if ok else (48, 55, 68),
                               outline=(95, 255, 155) if ok else (75, 84, 100), width=2 if ok else 1)
        sid = s[-3:]
        draw.text((px0 + (pill_w - draw.textlength(sid, font=fonts["pill"])) / 2, pill_y + 7),
                  sid, font=fonts["pill"], fill=(255, 255, 255) if ok else (145, 155, 170))

    bar_x0, bar_x1, bar_y0, bar_y1 = pad + 16, width - pad - 16, y + 102, y + 130
    if flash_saved:
        draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=7, fill=(24, 168, 82))
        draw.text((bar_x0 + 12, bar_y0 + 3), f"✓ {saved_label}", font=fonts["body_b"], fill=(255, 255, 255))
    else:
        draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=7, fill=(42, 49, 60), outline=border, width=1)
        if still_frac > 0.0:
            fw = int((bar_x1 - bar_x0) * min(1.0, max(0.0, still_frac)))
            if fw > 6:
                draw.rounded_rectangle([bar_x0, bar_y0, bar_x0 + fw, bar_y1], radius=7, fill=(45, 165, 225))
            st_txt, st_col = f"保持不动，即将自动保存 ({int(min(100, still_frac * 100))}%)", (255, 255, 255)
        elif why == "board did not move":
            st_txt, st_col = "已存过该位置，请换新位置或角度", (255, 210, 90)
        elif why.startswith("pair ") and why.endswith("already covered"):
            st_txt, st_col = "该对已满，请转向下方未满相机对", (255, 185, 90)
        elif len(seen) == 0:
            st_txt, st_col = "未检测到棋盘（请将棋盘移入画面）", (165, 178, 198)
        elif len(seen) < min_views:
            st_txt, st_col = f"仅 {len(seen)} 台看到，需 ≥{min_views} 台同框", (255, 185, 90)
        else:
            st_txt, st_col = "等待停稳自动保存…", (210, 225, 240)
        draw.text((bar_x0 + 10, bar_y0 + 3), st_txt, font=fonts["body"], fill=st_col)
    y += 160

    # Phase-specific progress card
    if phase == "extrinsics":
        ps = pair_status(serials, pair_counts, pair_target or 4)
        todo_keys = [k for k, _ in ps["todo"]]
        next_key = todo_keys[0] if todo_keys else None
        s_sorted = sorted(serials)
        ring_keys = ps.get("ring_pairs") or [pair_key(a, b) for i, a in enumerate(s_sorted) for b in s_sorted[i + 1:]]
        diag_keys = [pair_key(a, b) for i, a in enumerate(s_sorted) for b in s_sorted[i + 1:] if pair_key(a, b) not in ring_keys]
        extra_h = 28 if diag_keys else 0
        card_h = 54 + len(ring_keys) * 38 + extra_h + 14
        draw.rounded_rectangle([pad, y, width - pad, y + card_h], radius=12, fill=card,
                               outline=(45, 190, 100) if ps["ready"] else border, width=2 if ps["ready"] else 1)
        hdr = "相邻相机对进度（✓ 已闭环达标！）" if ps["ready"] else f"相邻相机对进度（每对满 {ps['target']} 组即可闭环）"
        draw.text((pad + 16, y + 12), hdr, font=fonts["section"], fill=(95, 250, 150) if ps["ready"] else (235, 240, 248))
        ry, tgt = y + 48, max(1, ps["target"])
        for k in ring_keys:
            n = int(pair_counts.get(k, 0))
            done = n >= tgt
            is_next = (not ps["ready"]) and (k == next_key)
            a, b = k.split("-")
            lbl_col = (95, 250, 150) if done else ((255, 215, 85) if is_next else (200, 210, 225))
            draw.text((pad + 16, ry + 2), f"{a[-3:]} ↔ {b[-3:]}", font=fonts["body_b"], fill=lbl_col)
            bx0, bx1 = pad + 130, width - pad - 115
            draw.rounded_rectangle([bx0, ry + 5, bx1, ry + 24], radius=6, fill=(45, 52, 65))
            if n > 0:
                fw = max(10, int((bx1 - bx0) * min(1.0, n / float(tgt))))
                bcol = (40, 195, 105) if done else ((240, 175, 45) if is_next else (75, 145, 220))
                draw.rounded_rectangle([bx0, ry + 5, bx0 + fw, ry + 24], radius=6, fill=bcol)
            tag = f"{n}/{tgt} ✓" if done else (f"{n}/{tgt} ★" if is_next else f"{n}/{tgt}")
            draw.text((bx1 + 12, ry + 2), tag, font=fonts["body_b"], fill=lbl_col)
            ry += 38
        if diag_keys:
            diag_txt = "对角 " + " / ".join(f"{_pair_cn(k)}({int(pair_counts.get(k, 0))})" for k in diag_keys) + " 无需专门采"
            draw.text((pad + 16, ry + 4), diag_txt, font=fonts["small"], fill=(135, 148, 168))
        y += card_h + 14
        if ps["ready"]:
            guide = "4 组相邻外参已闭环达标！按窗口中的 q 键退出，进入下一步「地面标定」（仅需 2 组）。"
        elif next_key:
            p_cn = _pair_cn(next_key).replace("-", " 和 ")
            guide = f"下一步：把棋盘举到 {p_cn} 之间，微向上倾 20–35°，停稳半秒自动保存（无需管对角相机）。"
        else:
            guide = PHASE_GUIDE["extrinsics"]
    elif phase == "floor":
        tgt = SUGGESTED.get("floor", 2)
        ready = saved_total >= tgt
        card_h = 128
        draw.rounded_rectangle([pad, y, width - pad, y + card_h], radius=12, fill=card,
                               outline=(45, 190, 100) if ready else border, width=2 if ready else 1)
        draw.text((pad + 16, y + 12), f"地面采集进度（建议 ≥ {tgt} 组）", font=fonts["section"],
                  fill=(95, 250, 150) if ready else (235, 240, 248))
        bx0, bx1 = pad + 16, width - pad - 90
        draw.rounded_rectangle([bx0, y + 52, bx1, y + 76], radius=7, fill=(45, 52, 65))
        if saved_total > 0:
            fw = max(12, int((bx1 - bx0) * min(1.0, saved_total / float(max(1, tgt)))))
            draw.rounded_rectangle([bx0, y + 52, bx0 + fw, y + 76], radius=7,
                                   fill=(40, 195, 105) if ready else (75, 155, 235))
        draw.text((bx1 + 12, y + 51), f"{saved_total}/{tgt}", font=fonts["body_b"], fill=(240, 245, 250))
        left_ok = any(s.endswith(("127", "131")) for s in seen)
        right_ok = any(s.endswith(("143", "150")) for s in seen)
        side_txt = "两侧同时可见 ✓" if (left_ok and right_ok) else "尽量让两侧相机同时看到（127/131 + 143/150）"
        draw.text((pad + 16, y + 90), side_txt, font=fonts["body"],
                  fill=(95, 250, 150) if (left_ok and right_ok) else (255, 200, 95))
        y += card_h + 14
        guide = (f"地面采集已够 {tgt} 组！按 q 退出即可求解标定。" if ready
                 else f"把棋盘平放在场地中央，人走出画面保持静止自动保存；第 1 组为世界原点，再挪动 {max(1, tgt - 1)} 个位置存满 {tgt} 组即可。")
    else:
        tgt = SUGGESTED.get("intrinsics", 20)
        card_h = 54 + len(serials) * 38 + 14
        draw.rounded_rectangle([pad, y, width - pad, y + card_h], radius=12, fill=card, outline=border, width=1)
        draw.text((pad + 16, y + 12), f"单机内参进度（每台建议 ≥ {tgt} 组）", font=fonts["section"], fill=(235, 240, 248))
        ry = y + 48
        for s in serials:
            n = int(per_camera.get(s, 0))
            done = n >= tgt
            col = (95, 250, 150) if done else (210, 220, 235)
            draw.text((pad + 16, ry + 2), s[-3:], font=fonts["body_b"], fill=col)
            bx0, bx1 = pad + 80, width - pad - 95
            draw.rounded_rectangle([bx0, ry + 5, bx1, ry + 24], radius=6, fill=(45, 52, 65))
            if n > 0:
                fw = max(10, int((bx1 - bx0) * min(1.0, n / float(max(1, tgt)))))
                draw.rounded_rectangle([bx0, ry + 5, bx0 + fw, ry + 24], radius=6,
                                       fill=(40, 195, 105) if done else (75, 155, 235))
            draw.text((bx1 + 12, ry + 2), f"{n}/{tgt}", font=fonts["body_b"], fill=col)
            ry += 38
        y += card_h + 14
        guide = "一次对准一台相机，依次举到四角、四边、中心并倾斜 20–40°，停稳自动保存。"

    # Guidance card
    guide_lines = _wrap_cjk(guide, fonts["body_b"], width - 2 * pad - 32, draw)
    g_h = 44 + len(guide_lines) * 26 + 10
    draw.rounded_rectangle([pad, y, width - pad, y + g_h], radius=12, fill=(32, 48, 66), outline=(75, 145, 220), width=1)
    draw.text((pad + 16, y + 10), "操作建议", font=fonts["section"], fill=(130, 210, 255))
    gy = y + 40
    for ln in guide_lines:
        draw.text((pad + 16, gy), ln, font=fonts["body_b"], fill=(242, 247, 255))
        gy += 26
    y += g_h + 14

    # Recent saves card
    footer_h = 74
    rec_h = max(72, height - footer_h - 14 - y)
    draw.rounded_rectangle([pad, y, width - pad, y + rec_h], radius=12, fill=card, outline=border, width=1)
    draw.text((pad + 16, y + 10), "最近保存记录", font=fonts["section"], fill=(210, 220, 235))
    ly = y + 40
    if not recent_saves:
        draw.text((pad + 16, ly), "本次尚未保存新组（历史组数已计入上方）", font=fonts["small"], fill=(140, 152, 170))
    else:
        for item in list(recent_saves):
            if ly + 22 > y + rec_h - 8:
                break
            draw.text((pad + 16, ly), item, font=fonts["small"], fill=(170, 240, 195))
            ly += 24

    # Shortcut footer
    fy = height - footer_h
    draw.rounded_rectangle([pad, fy, width - pad, height - 14], radius=10, fill=(28, 33, 42), outline=border, width=1)
    draw.text((pad + 14, fy + 8), "快捷键：1/2/3/4 切曝光 (5 / 7 / 12 / 20 ms)", font=fonts["small"], fill=(185, 198, 215))
    draw.text((pad + 14, fy + 32), "        s 手动强制保存    ·    q / ESC 退出当前阶段", font=fonts["small"], fill=(185, 198, 215))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def render_unified_sheet(*, views: dict, corners: dict, means: dict, pattern, panel_bgr: np.ndarray,
                         flash_saved: bool = False, saved_label: str = "") -> np.ndarray:
    """Single-window layout: 2x2 camera mosaic with corner overlays on the left + Chinese progress dashboard on the right."""
    tile_w, tile_h = 580, 444
    tiles = []
    for s, im in views.items():
        ok = corners.get(s) is not None
        tile = cv2.resize(im, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        if ok:
            pts = corners[s].copy()
            pts[:, 0] *= tile_w / float(im.shape[1])
            pts[:, 1] *= tile_h / float(im.shape[0])
            cv2.drawChessboardCorners(tile, pattern, pts.reshape(-1, 1, 2).astype(np.float32), True)
        cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (40, 235, 95) if ok else (55, 60, 75), 6 if ok else 2)
        cv2.rectangle(tile, (0, 0), (tile_w, 34), (18, 22, 28), -1)
        m_val = means.get(s, 0.0)
        cv2.putText(tile, f"{s[-3:]} ({s})  |  {'BOARD OK' if ok else 'no board'}  |  L={m_val:.0f}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (95, 255, 130) if ok else (175, 185, 200), 2, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        tiles = [np.zeros((tile_h, tile_w, 3), dtype=np.uint8)] * 4
    elif len(tiles) % 2:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)])
    if flash_saved:
        cv2.rectangle(grid, (0, 0), (grid.shape[1] - 1, grid.shape[0] - 1), (60, 255, 120), 12)
        cx = grid.shape[1] // 2
        cv2.rectangle(grid, (cx - 210, 18), (cx + 210, 74), (20, 165, 75), -1)
        cv2.putText(grid, saved_label, (cx - 185, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (255, 255, 255), 3, cv2.LINE_AA)
    if panel_bgr.shape[0] != grid.shape[0]:
        panel_bgr = cv2.resize(panel_bgr, (panel_bgr.shape[1], grid.shape[0]), interpolation=cv2.INTER_AREA)
    return np.hstack([grid, panel_bgr])


def render_sheet(views: dict, corners: dict, pattern, footer: str) -> np.ndarray:
    """2-column mosaic of the views with the detected corners and a status footer (display only)."""
    tiles = []
    for s, im in views.items():
        tile = im.copy()
        ok = corners.get(s) is not None
        if ok:
            cv2.drawChessboardCorners(tile, pattern, corners[s].reshape(-1, 1, 2).astype(np.float32), True)
        tile = cv2.resize(tile, (406, 310))
        cv2.rectangle(tile, (0, 0), (405, 309), (0, 200, 0) if ok else (0, 0, 220), 4)
        cv2.putText(tile, f"{s} {'BOARD' if ok else 'no board'}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if ok else (0, 0, 255), 2)
        tiles.append(tile)
    tiles += [np.zeros_like(tiles[0])] * (len(tiles) % 2)
    sheet = np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)])
    bar = np.zeros((36, sheet.shape[1], 3), np.uint8)
    cv2.putText(bar, footer, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
    return np.vstack([sheet, bar])


def write_jpg_atomic(path: Path, img: np.ndarray) -> None:
    path = Path(path)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if ok:
        tmp = path.with_name(path.name + ".tmp")
        buf.tofile(str(tmp))
        os.replace(tmp, path)


# ---- sources --------------------------------------------------------------------------------------------------------
def replay_bundles(session_dir: Path, phase: str) -> Iterator[FrameBundle]:
    """FrameBundles (BGR8) from a recorded session phase, in bundle order (offline dry run of the tool)."""
    for k, meta_file in enumerate(sorted((Path(session_dir) / phase).glob("*/meta.json"))):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        imgs = [cv2.imdecode(np.fromfile(str(meta_file.parent / f"{s}.png"), np.uint8), cv2.IMREAD_COLOR)
                for s in meta["serials"]]
        ts = np.array(meta["dev_timestamps_s"], dtype=np.float64)
        fb = FrameBundle(seq=k, t_capture_s=float(ts.mean()), t_host_rx_s=float(k), images=np.stack(imgs),
                         pixel_format="BGR8", valid_cam_mask=np.ones(len(imgs), dtype=bool), dev_timestamps_s=ts,
                         camera_serials=tuple(meta["serials"]), exposure_us=float(meta["exposure_us"][0]))
        fb.validate()
        yield fb


class HardwareSource:
    """Complete FrameBundles from the rig (camera_rig.capture.HikRig, PTP + Action). HARDWARE: opens the cameras."""

    def __init__(self, *, binning: int, fps: float, exposure_us: float, timeout_s: float = 2.0,
                 scpd_ticks: int | None = None, log=print):
        from g1_teleop.camera_rig.capture import HikRig, LatestBundleQueue, load_capture_config
        rig_cfg_raw = load_config("camera_rig")
        iface = (rig_cfg_raw.get("host_nic") or {}).get("name")
        link_mbps = detect_nic_link_mbps(iface)
        eff_fps, self._uniform_scpd_ticks = choose_1gbe_capture_pacing(
            binning=binning, fps=fps, link_mbps=link_mbps, scpd_ticks=scpd_ticks)
        self._link_mbps = link_mbps
        self._iface = iface
        self._log = log
        self.cfg = load_capture_config("camera_rig", trigger_mode="ptp_action", fps=eff_fps, binning=binning,
                                       exposure_us=exposure_us)
        self._rig = HikRig(self.cfg)
        self._queue = LatestBundleQueue(maxlen=2)
        self.timeout_s = timeout_s
        self.current_exposure_us = float(exposure_us)

    def capture_settings(self) -> dict:
        out = dict(trigger_mode=self.cfg.trigger_mode, fps=self.cfg.fps, binning=self.cfg.binning,
                   exposure_us=self.current_exposure_us, gains_db=self.cfg.gains_db, max_skew_s=self.cfg.max_skew_s)
        if self._uniform_scpd_ticks is not None:
            out["uniform_scpd_ticks"] = int(self._uniform_scpd_ticks)
        return out

    def set_exposure_us(self, exposure_us: float) -> float:
        """Update ExposureTime on all open cameras while grabbing; returns the applied exposure (us)."""
        val = float(exposure_us)
        for cam in self._rig.cams:
            cam.nodes.set_float("ExposureTime", val)
        self.current_exposure_us = val
        return val

    def __enter__(self) -> "HardwareSource":
        self._rig.open()
        if self._uniform_scpd_ticks is not None:
            for cam in self._rig.cams:
                cam.nodes.set_int("GevSCPD", int(self._uniform_scpd_ticks))
            self._log(f"[提示] 网卡 {self._iface or '?'} 速率 {self._link_mbps or '?'} Mb/s："
                      f"已启用发包限速 GevSCPD={self._uniform_scpd_ticks}（{self.cfg.fps:g} fps，防千兆口丢包）")
        self._rig.start(sinks=[self._queue])
        return self

    def __exit__(self, *exc) -> None:
        try:
            self._rig.stop()
        finally:
            self._queue.close()
            self._rig.close()

    def report(self) -> dict:
        return self._rig.report()

    def __iter__(self) -> Iterator[FrameBundle]:
        while True:
            fb = self._queue.get(timeout=self.timeout_s)
            if fb is None:
                errs = self._rig.thread_errors
                if errs:
                    raise RuntimeError(f"capture stopped: {errs}")
                continue
            yield fb


# ---- loops ----------------------------------------------------------------------------------------------------------
def run_phase(source, *, out_dir: Path, phase: str, pattern, binning: int, selector: BundleSelector,
              detection: dict, bayer_mode: str, capture: dict, max_bundles: int, window: bool,
              log=print, live_jpg: Path | None = None, live_hz: float = 5.0, tip_period_s: float = 1.0,
              clock=time.perf_counter, set_exposure_fn: Callable[[float], float] | None = None,
              exposure_us: float | None = None) -> dict:
    """Detect, decide and save bundles of one phase until max_bundles, the source ends, q/ESC/close or Ctrl-C.
    Uses 4-thread parallel ROI-first corner detection (for method=='robust'), renders a unified video + Chinese
    progress dashboard in one window (and to live_jpg), and supports 1/2/3/4 exposure presets when set_exposure_fn
    is provided. Every tip_period_s (and on each save) one "[提示] ..." line is logged."""
    phase_dir = out_dir / phase
    saved = next_bundle_id(phase_dir)
    first = saved
    seen_bundles = 0
    per_camera = session_view_counts(phase_dir)       # earlier runs of the same session count too
    for k, n in session_pair_counts(phase_dir).items():
        selector.pair_counts[k] = max(selector.pair_counts.get(k, 0), n)
    session_name = Path(out_dir).name
    title = f"G1 标定采集 [{phase}] — {session_name}"
    last_tip_s = last_live_s = last_save_flash_s = -float("inf")
    last_saved_label = ""
    recent_saves: deque[str] = deque(maxlen=6)
    fps_t0: float | None = None
    fps_n = 0
    disp_fps = 0.0
    cur_exp_us = float(exposure_us) if exposure_us is not None else float(capture.get("exposure_us", 0.0))
    window_created = False
    allow_upscale = bool(detection["floor_upscale"]) and phase in ("extrinsics", "floor")
    det_method = str(detection["method"])
    det_fast_check = bool(detection["fast_check"])
    last_hint: dict[str, tuple[float, tuple[int, int, int, int]]] = {}
    pool = ThreadPoolExecutor(max_workers=4)

    def _detect_one(item):
        s, im, now_t = item
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        hint = last_hint.get(s)
        hint_box = hint[1] if (hint is not None and now_t - hint[0] <= 1.0) else None
        pts, _ = detect_corners_live(gray, pattern, method=det_method, fast_check=det_fast_check,
                                     allow_upscale=allow_upscale, hint_box=hint_box)
        return s, pts, float(gray.mean()), gray.shape

    log(f"[提示] {PHASE_GUIDE.get(phase, phase)}")
    try:
        for fb in source:
            if saved - first >= max_bundles:
                log(f"[提示] 已达到本次上限 {max_bundles} 组，自动停止")
                break
            seen_bundles += 1
            if not np.all(fb.valid_cam_mask):
                continue
            if cur_exp_us <= 0.0:
                cur_exp_us = float(fb.exposure_us)
            views = to_bgr_views(fb, bayer_mode)
            t_det = clock()
            items = [(s, im, t_det) for s, im in views.items()]
            if len(items) > 1:
                results = list(pool.map(_detect_one, items))
            else:
                results = [_detect_one(it) for it in items]
            corners = {s: pts for s, pts, _, _ in results}
            means = {s: mv for s, _, mv, _ in results}
            for s, pts, _, shape in results:
                if pts is not None:
                    h_im, w_im = shape
                    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
                    x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
                    pad_b = max(24, int(0.25 * max(x1 - x0, y1 - y0)))
                    last_hint[s] = (t_det, (max(0, int(x0) - pad_b), max(0, int(y0) - pad_b),
                                            min(w_im, int(x1) + pad_b), min(h_im, int(y1) + pad_b)))
            key = (cv2.waitKey(1) & 0xFF) if window else -1
            if window and set_exposure_fn is not None and key in EXPOSURE_PRESETS_US:
                try:
                    cur_exp_us = float(set_exposure_fn(EXPOSURE_PRESETS_US[key]))
                    log(f"[曝光] 已切换曝光至 {cur_exp_us:.0f} us")
                except Exception as exc:
                    log(f"[曝光] 切换失败：{exc}")
            now = clock()
            if fps_t0 is None:
                fps_t0 = now
            fps_n += 1
            if now - fps_t0 >= 1.0:
                disp_fps = fps_n / max(1e-6, now - fps_t0)
                fps_n = 0
                fps_t0 = now
            ts = {s: float(t) for s, t in zip(fb.camera_serials, fb.dev_timestamps_s)}
            save, why = selector.decide(corners, ts, now, force=key == ord("s"))
            seen = [s for s, c in corners.items() if c is not None]
            still_frac = 0.0
            if (selector.still_s > 0 and selector._still_since is not None
                    and len(seen) >= selector.min_views and why.startswith("board not still")):
                still_frac = max(0.0, min(1.0, (now - selector._still_since) / selector.still_s))
            if save:
                meta = bundle_meta(fb, phase=phase, pattern=pattern, binning=binning,
                                   detected={s: c is not None for s, c in corners.items()}, bayer_mode=bayer_mode,
                                   capture=capture)
                if cur_exp_us > 0.0:
                    meta["exposure_us"] = [cur_exp_us] * fb.n_cams
                write_bundle(phase_dir, saved, views, meta)
                selector.commit(corners, now)
                saved += 1
                for s in fb.camera_serials:
                    per_camera[s] = per_camera.get(s, 0) + int(s in seen)
                last_save_flash_s = now
                cams_str = "+".join(s[-3:] for s in seen)
                last_saved_label = f"SAVED #{saved - 1:04d} ({cams_str})"
                recent_saves.appendleft(f"#{saved - 1:04d}  [{time.strftime('%H:%M:%S')}]  同框：{cams_str}")
                log(f"saved {phase}/{saved - 1:04d}: board in {seen}")
            saved_total = next_bundle_id(phase_dir)
            if save or now - last_tip_s >= tip_period_s:
                last_tip_s = now
                log("[提示] " + progress_tip(phase=phase, seen=seen, serials=list(fb.camera_serials), why=why,
                                             min_views=selector.min_views,
                                             saved_total=saved_total, per_camera=per_camera,
                                             pair_counts=selector.pair_counts))
            want_live = live_jpg is not None and now - last_live_s >= 1.0 / live_hz
            if window or want_live:
                flash = (now - last_save_flash_s) < 0.75
                panel = render_dashboard_panel(
                    height=888, width=520, phase=phase, session=session_name,
                    serials=list(fb.camera_serials), seen=seen, saved_total=saved_total,
                    disp_fps=disp_fps, cur_exp_us=cur_exp_us, why=why, min_views=selector.min_views,
                    still_frac=still_frac, per_camera=per_camera, pair_counts=selector.pair_counts,
                    pair_target=selector.pair_target or 8, recent_saves=recent_saves,
                    flash_saved=flash, saved_label=last_saved_label)
                sheet = render_unified_sheet(
                    views=views, corners=corners, means=means, pattern=pattern,
                    panel_bgr=panel, flash_saved=flash, saved_label=last_saved_label)
                if want_live:
                    last_live_s = now
                    write_jpg_atomic(live_jpg, sheet)
                if window:
                    if not window_created:
                        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(title, min(1680, sheet.shape[1]), min(920, sheet.shape[0]))
                        window_created = True
                    cv2.imshow(title, sheet)
                    if key in (ord("q"), 27):
                        break
                    if seen_bundles > 3 and cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                        break
    except KeyboardInterrupt:
        pass                                           # console "停止" sends SIGINT: finish with the summary
    finally:
        pool.shutdown(wait=False)
        if live_jpg is not None:
            Path(live_jpg).unlink(missing_ok=True)
    total = next_bundle_id(phase_dir)
    log(f"[提示] 本次保存 {saved - first} 组，{phase} 累计 {total} 组。"
        f"{next_step_cn(phase, total, per_camera, selector.pair_counts)}")
    return dict(phase=phase, saved=saved - first, first_id=first, bundles_seen=seen_bundles, out=str(phase_dir),
                total=total, per_camera_views=per_camera)


def session_pair_counts(phase_dir: Path) -> dict:
    """{pair_key: saved bundles of this phase in which both cameras saw the whole board} (from meta.json)."""
    out: dict = {}
    for mf in sorted(Path(phase_dir).glob("*/meta.json")):
        try:
            m = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        seen = sorted(s for s, d in zip(m.get("serials", []), m.get("detected", [])) if d)
        for i, a in enumerate(seen):
            for b in seen[i + 1:]:
                out[pair_key(a, b)] = out.get(pair_key(a, b), 0) + 1
    return out


def session_view_counts(phase_dir: Path) -> dict:
    """{serial: number of saved bundles of this phase in which the camera saw the whole board} (from meta.json)."""
    out: dict = {}
    for mf in sorted(Path(phase_dir).glob("*/meta.json")):
        try:
            m = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for s, d in zip(m.get("serials", []), m.get("detected", [])):
            out[s] = out.get(s, 0) + int(bool(d))
    return out


def next_step_cn(phase: str, total: int, per_camera: dict, pair_counts: dict | None = None) -> str:
    target = SUGGESTED.get(phase, 0)
    if phase == "extrinsics" and PAIR_TARGET.get("extrinsics"):
        if not per_camera:
            return "还没有保存任何外参画面。"
        ps = pair_status(list(per_camera), pair_counts or {}, PAIR_TARGET["extrinsics"])
        if not ps["ready"]:
            return ("还不够：缺同框 " + "，".join(f"{_pair_cn(k)} {n}/{ps['target']}" for k, n in ps["todo"])
                    + "。同一会话名再开始一次会接着采。")
        return "下一步：选择「地面」阶段，会话名不变。"
    if phase == "intrinsics":
        low = sorted(s for s, n in per_camera.items() if n < target)
        if not per_camera or low:
            return f"还不够：{'、'.join(low) if low else '所有相机'} 少于 {target} 张，同一会话名再开始一次会接着采。"
        return "下一步：选择「外参」阶段，会话名不变。"
    if total < target:
        return f"还不够（建议 ≥{target}），同一会话名再开始一次会接着采。"
    if phase == "extrinsics":
        return "下一步：选择「地面」阶段，会话名不变。"
    if phase == "floor":
        return "下一步：用尺子量格子边长和板厚，填好后点「求解标定」。"
    return ""


def capture_binning_pair(*, out_dir: Path, pattern, frames: int, fps: float, exposure_us: float,
                         detection: dict, bayer_mode: str, log=print) -> Path:
    """HARDWARE: `frames` complete bundles at binning 1, then at binning 2, of a board that must not move."""
    phase_dir = out_dir / "binning_pair"
    pdir = phase_dir / f"{next_bundle_id(phase_dir):04d}"
    pdir.mkdir(parents=True, exist_ok=False)
    meta = dict(phase="binning_pair", pattern=list(pattern), tool=TOOL, bayer_mode=bayer_mode, frames={})
    for binning in (1, 2):
        rows = []
        with HardwareSource(binning=binning, fps=fps, exposure_us=exposure_us) as src:
            for fb in src:
                if not np.all(fb.valid_cam_mask):
                    continue
                views = to_bgr_views(fb, bayer_mode)
                k = len(rows)
                for s, im in views.items():
                    ok, buf = cv2.imencode(".png", im)
                    if not ok:
                        raise RuntimeError("PNG encoding failed")
                    buf.tofile(str(pdir / f"{s}_b{binning}_{k}.png"))
                h, w = fb.images.shape[1:3]
                rows.append(dict(seq=int(fb.seq), dev_timestamps_s=[float(t) for t in fb.dev_timestamps_s],
                                 image_size_wh=[int(w), int(h)], exposure_us=float(fb.exposure_us)))
                meta["serials"] = list(fb.camera_serials)
                if len(rows) >= frames:
                    break
            meta[f"capture_b{binning}"] = src.capture_settings()
        meta["frames"][f"b{binning}"] = rows
        log(f"binning {binning}: {len(rows)} frames saved")
    (pdir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return pdir


def main(argv=None) -> int:
    cfg = load_config("calibration")
    cap, det = cfg["capture"], cfg["detection"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=PHASES, default="intrinsics")
    ap.add_argument("--pattern", help="inner corners COLSxROWS (default: configs/calibration.json board)")
    ap.add_argument("--guess-pattern", action="store_true", help="print the visible board size and exit (hardware)")
    ap.add_argument("--session", default=time.strftime("calib_%Y%m%d"))
    ap.add_argument("--out-root", type=Path, default=REPO_ROOT / "data" / "calib_capture")
    ap.add_argument("--binning", type=int, choices=(1, 2), default=int(cap["binning"]))
    ap.add_argument("--fps", type=float, default=float(cap["fps"]))
    ap.add_argument("--exposure-us", type=float)
    ap.add_argument("--still-s", type=float, help="override stillness time (s) before auto-save")
    ap.add_argument("--scpd-ticks", type=int, help="override uniform GevSCPD ticks (default: auto 7500 on 1GbE bin1)")
    ap.add_argument("--reuse-intrinsics", help="existing session name or path whose intrinsics/ will be symlinked")
    ap.add_argument("--min-views", type=int)
    ap.add_argument("--min-interval-s", type=float, default=float(cap["min_interval_s"]))
    ap.add_argument("--min-move-px", type=float, default=float(cap["min_move_px"]))
    ap.add_argument("--max-bundles", type=int, default=int(cap["max_bundles"]))
    ap.add_argument("--frames", type=int, default=int(cap["binning_pair_frames"]), help="binning_pair frames per binning")
    ap.add_argument("--replay", type=Path, help="recorded session to replay instead of the cameras (offline)")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--live-jpg", type=Path, help="also write the corner mosaic to this JPEG (console live view; "
                                                   "display only, removed at exit)")
    args = ap.parse_args(argv)

    pattern = (tuple(int(x) for x in args.pattern.lower().split("x")) if args.pattern
               else tuple(int(v) for v in cfg["board"]["pattern"]))
    if C.Board(pattern, 1.0).symmetric:
        ap.error(f"board {pattern} is symmetric (need one odd and one even inner-corner count)")
    out_dir = Path(args.out_root) / args.session
    if args.reuse_intrinsics:
        src_sess = Path(args.reuse_intrinsics)
        if not src_sess.is_dir():
            src_sess = Path(args.out_root) / args.reuse_intrinsics
        linked = link_reused_intrinsics(out_dir, src_sess)
        print(f"[提示] 已复用内参目录：{linked} -> {src_sess / 'intrinsics'}", flush=True)
    exposure = args.exposure_us or float(cap["exposure_us"][args.phase])
    bayer_mode = cap["bayer_mode"]

    if args.guess_pattern:
        with HardwareSource(binning=args.binning, fps=args.fps, exposure_us=exposure,
                            scpd_ticks=args.scpd_ticks) as src:
            for fb in src:
                for s, im in to_bgr_views(fb, bayer_mode).items():
                    size = guess_pattern(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
                    if size:
                        print(f"{s}: checkerboard inner corners {size[0]}x{size[1]} (use --pattern {size[0]}x{size[1]})")
                        return 0
        return 1

    if args.phase == "binning_pair":
        if args.replay is not None:
            ap.error("binning_pair needs the cameras (no replay)")
        print(f"[提示] {PHASE_GUIDE['binning_pair']} 正在打开相机…", flush=True)
        pdir = capture_binning_pair(out_dir=out_dir, pattern=pattern, frames=args.frames, fps=args.fps,
                                    exposure_us=exposure, detection=det, bayer_mode=bayer_mode)
        res = C.measure_binning_pair(pdir, pattern, method=det["method"], fast_check=bool(det["fast_check"]))
        print(json.dumps(res, indent=1))
        return 0

    still_s = float(args.still_s) if args.still_s is not None else float(cap.get("still_s", {}).get(args.phase, 0.0))
    selector = BundleSelector(min_views=args.min_views or int(cap["min_views"][args.phase]),
                              min_interval_s=args.min_interval_s, min_move_px=args.min_move_px,
                              max_spread_s=float(cap["max_spread_us"]) * 1e-6,
                              pair_target=int(cap.get("pair_target", {}).get(args.phase, 0)),
                              still_s=still_s)
    if args.replay is not None:
        src = replay_bundles(args.replay, args.phase)
        res = run_phase(src, out_dir=out_dir, phase=args.phase, pattern=pattern, binning=args.binning,
                        selector=selector, detection=det, bayer_mode="none (replayed BGR images)",
                        capture=dict(source="replay", session=Path(args.replay).name),
                        max_bundles=args.max_bundles, window=not args.no_window, live_jpg=args.live_jpg)
    else:
        print(f"[提示] 正在打开 4 台相机（{args.phase}，曝光 {exposure:.0f} us，停稳 {still_s:g} s）…", flush=True)
        with HardwareSource(binning=args.binning, fps=args.fps, exposure_us=exposure,
                            scpd_ticks=args.scpd_ticks, log=lambda m: print(m, flush=True)) as src:
            try:
                res = run_phase(src, out_dir=out_dir, phase=args.phase, pattern=pattern, binning=args.binning,
                                selector=selector, detection=det, bayer_mode=bayer_mode,
                                capture=src.capture_settings(), max_bundles=args.max_bundles,
                                window=not args.no_window, live_jpg=args.live_jpg,
                                log=lambda m: print(m, flush=True),
                                set_exposure_fn=src.set_exposure_us, exposure_us=src.current_exposure_us)
            finally:
                if not args.no_window:
                    cv2.destroyAllWindows()
            res["rig_report"] = src.report()
    print(json.dumps({k: v for k, v in res.items() if k != "rig_report"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
