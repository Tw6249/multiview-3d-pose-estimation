"""Ported from scripts/local_cpu_offline.py (camera_projection, the paired MP4 decoding and its decoder-timestamp check,
the default target pixel) (git 97c45ce + working tree 2026-11-11). Changes: the quaternion / translation convention of
calibration.yaml is DETERMINED by reprojection over 8 hypotheses instead of assumed (result: wxyz, camera-to-world,
translation = camera centre, i.e. what the old code assumed); 4K by default instead of 1280x720; contracts
RigCalibration / FrameBundle; the 2D backend replaces S1 + S1b; no IK / physics.

Replay the public MAMMA four-view example through the 3A 2D backend (offline, simulation-free, no 3D truth).

  python -m g1_teleop.tools.replay_mamma_2d --frames 120                  # 4K, on_loss policy
  python -m g1_teleop.tools.replay_mamma_2d --frames 120 --compare-color  # + fixed-crop channel-order comparison

Input:   asset mamma_raw (A001..D001.mp4, 3840x2160 @ 30 Hz, calibration.yaml: pinhole intrinsics at 3840x2160, zero
         distortion, translation + rotation_quaternion). Frames are paired by index; decoder timestamps are checked
         against k / 30 s (exposure synchronisation is a dataset assumption, not measured).
Output:  outputs/g1_teleop/perc_2d/mamma/: keypoints_<policy>.npz (uvc (T, 4, 27, 3) original 4K pixels, crop boxes,
         person boxes, stage_ms, policy reasons, decoder times, diagnostic DLT points / reprojection errors),
         summary_<policy>.json (calibration-convention table, timing percentiles, detector usage, reprojection
         statistics, optional colour comparison), overlay_<policy>_<frame>.jpg.
         LICENSE: MAMMA is non-commercial local research only; nothing written here may be published.
Units / frames / time: pixels of the decoded frames; world = dataset frame (metres, Z up per the dataset
         description); capture time = k / 30 s (nominal).
Failure: missing asset -> AssetMissing; a non-30 Hz video, unequal lengths or decoder times off by > 2 ms ->
         ValueError; if no convention reprojects clearly better than all others (factor 3 on the median error) the
         tool stops (exit 2) instead of guessing.
Verification: the convention table itself (8 hypotheses, best association per hypothesis); the diagnostic DLT
         reprojection error of every frame; overlays for visual checks. Two people interact in this clip: the
         backend is single-person, the target is chosen once (--target, default = the old local_cpu_offline target)
         and then followed through the crop prior only; switches are possible and are visible in the npz / overlays.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time

import numpy as np

from ..assets import asset_path, output_dir
from ..contracts.camera import CameraCalibration, RigCalibration
from ..contracts.keypoints import NUM_KEYPOINTS
from ..contracts.messages import FrameBundle, Keypoints2D
from ..eval.metrics import latency_summary
from ..perception_3d import bench
from ..perception_3d.backend_ort import OrtRtmwBackend, apply_overrides, load_perception_2d_config

CAMS = ("A001", "B001", "C001", "D001")
FPS = 30.0
BODY = np.arange(5, 17)        # shoulders .. ankles (golden-27 indices 5..16)
HYPOTHESES = [(o, d, tr) for o in ("wxyz", "xyzw") for d in ("c2w", "w2c") for tr in ("centre", "t_w2c")]
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (15, 19), (15, 17), (17, 18), (16, 22), (16, 20), (20, 21),
         (9, 23), (9, 24), (23, 24), (10, 25), (10, 26), (25, 26)]


def load_mamma_yaml(path) -> dict:
    import yaml   # vision runtime only
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["cameras"]


def mamma_camera(name: str, c: dict, hyp: tuple[str, str, str], decode_wh: tuple[int, int]) -> CameraCalibration:
    from scipy.spatial.transform import Rotation
    order, direction, trans = hyp
    fx, fy, cx, cy = (float(v) for v in c["intrinsics"])
    sw, sh = (float(v) for v in c["resolution"])
    w, h = decode_wh
    if not math.isclose(w / sw, h / sh, rel_tol=1e-6):
        raise ValueError("decode size must keep the calibration aspect ratio")
    s = w / sw
    K = np.array([[fx * s, 0.0, cx * s], [0.0, fy * s, cy * s], [0.0, 0.0, 1.0]])
    q = np.asarray(c["rotation_quaternion"], dtype=np.float64)
    if not math.isclose(float(np.linalg.norm(q)), 1.0, abs_tol=1e-5):
        raise ValueError(f"{name}: non-unit calibration quaternion")
    R = Rotation.from_quat(q[[1, 2, 3, 0]] if order == "wxyz" else q).as_matrix()
    R_w2c = R.T if direction == "c2w" else R
    t = np.asarray(c["translation"], dtype=np.float64)
    t_w2c = -R_w2c @ t if trans == "centre" else t
    dist = np.asarray(c["distortion_coeffs"], dtype=np.float64).ravel()
    return CameraCalibration(name, (int(w), int(h)), K, dist, R_w2c, t_w2c)


def mamma_rig(cams_yaml: dict, hyp, decode_wh) -> RigCalibration:
    rig = RigCalibration(tuple(mamma_camera(n, cams_yaml[n], hyp, decode_wh) for n in CAMS),
                         source="mamma_raw/calibration.yaml", metadata={"hypothesis": list(hyp)})
    rig.validate()
    return rig


class Decoder:
    def __init__(self, root, scale: float) -> None:
        import cv2
        self.cv2 = cv2
        self.caps = [cv2.VideoCapture(str(root / f"{n}.mp4")) for n in CAMS]
        self.meta = {}
        for n, cap in zip(CAMS, self.caps):
            if not cap.isOpened() or not math.isclose(cap.get(cv2.CAP_PROP_FPS), FPS, abs_tol=0.01):
                raise ValueError(f"{n}: cannot open or not 30 Hz")
            self.meta[n] = {k: cap.get(getattr(cv2, f"CAP_PROP_{k.upper()}")) for k in
                            ("frame_width", "frame_height", "fps", "frame_count")}
        sizes = {(m["frame_width"], m["frame_height"]) for m in self.meta.values()}
        if len(sizes) != 1:
            raise ValueError(f"views differ in size: {sizes}")
        w, h = sizes.pop()
        self.wh = (int(round(w * scale)), int(round(h * scale)))
        self.scale = scale

    def read(self, k: int) -> tuple[list[np.ndarray], list[float]]:
        imgs, pts = [], []
        for n, cap in zip(CAMS, self.caps):
            ok, img = cap.read()
            if not ok:
                raise RuntimeError(f"{n}: decode failed at frame {k}")
            pts.append(cap.get(self.cv2.CAP_PROP_POS_MSEC) / 1000.0)
            if self.scale != 1.0:
                img = self.cv2.resize(img, self.wh, interpolation=self.cv2.INTER_AREA)
            imgs.append(img)
        if not np.allclose(pts, k / FPS, atol=0.002):
            raise ValueError(f"decoder times {pts} at frame {k} differ from {k / FPS:.4f} s")
        return imgs, pts

    def close(self) -> None:
        for cap in self.caps:
            cap.release()


def candidates_with_keypoints(backend: OrtRtmwBackend, imgs, wh, max_per_view: int = 3):
    """Per view: detector boxes (best `max_per_view` by score) and their 2D keypoints (fixed-box pose)."""
    out = []
    for img in imgs:
        boxes, scores = backend.detector.detect(img)
        order = np.argsort(-np.asarray(scores))[:max_per_view]
        boxes = np.asarray(boxes)[order]
        if len(boxes) == 0:
            out.append((np.empty((0, 4)), np.empty((0, NUM_KEYPOINTS, 3))))
            continue
        uvc, _, _ = backend.keypoints_from_boxes([img] * len(boxes), [wh] * len(boxes), list(boxes))
        out.append((boxes, uvc))
    return out


def association_error(rig: RigCalibration, uvc_views: list[np.ndarray], min_conf: float = 0.5) -> tuple[float, int]:
    """Median reprojection error (px) of the body joints triangulated from one keypoint set per view."""
    P = rig.P
    errs, n_joints = [], 0
    for j in BODY:
        use = [i for i, u in enumerate(uvc_views) if u[j, 2] >= min_conf]
        if len(use) < 2:
            continue
        uv = np.array([bench.undistort_uv(uvc_views[i][j:j + 1, :2], rig.cameras[i])[0] for i in use])
        X, _ = bench.dlt_point(P[use], uv)
        if X is None:
            errs.extend([1e6] * len(use))
            continue
        proj = np.einsum("vij,j->vi", P[use], np.r_[X, 1.0])
        if np.any(proj[:, 2] <= 0):
            errs.extend([1e6] * len(use))
            continue
        errs.extend(np.linalg.norm(proj[:, :2] / proj[:, 2:3] - uv, axis=1).tolist())
        n_joints += 1
    return (float(np.median(errs)) if n_joints >= 8 else math.inf), n_joints


def best_association(rig, cands, fixed_view: int | None = None, fixed_idx: int | None = None):
    """(error, joints, combo) minimising association_error over one candidate per view (views without candidates are
    skipped; at least 3 views)."""
    ranges = []
    for i, (boxes, _) in enumerate(cands):
        if fixed_view is not None and i == fixed_view:
            ranges.append([fixed_idx])
        else:
            ranges.append(list(range(len(boxes))) or [None])
    best = (math.inf, 0, None)
    for combo in itertools.product(*ranges):
        if sum(c is not None for c in combo) < 3:
            continue
        views = [cands[i][1][c] if c is not None else np.zeros((NUM_KEYPOINTS, 3)) for i, c in enumerate(combo)]
        e, nj = association_error(rig, views)
        if e < best[0]:
            best = (e, nj, combo)
    return best


def draw_overlay(imgs, k2d: Keypoints2D, title: str, path) -> None:
    import cv2
    tiles = []
    for i, img in enumerate(imgs):
        vis = img.copy()
        uvc = k2d.uvc[i]
        th = max(2, int(round(img.shape[1] / 640)))
        for a, b in EDGES:
            if uvc[a, 2] >= 0.3 and uvc[b, 2] >= 0.3:
                cv2.line(vis, tuple(int(x) for x in uvc[a, :2]), tuple(int(x) for x in uvc[b, :2]), (0, 255, 255), th)
        for j in range(NUM_KEYPOINTS):
            if uvc[j, 2] >= 0.3:
                cv2.circle(vis, tuple(int(x) for x in uvc[j, :2]), 2 * th, (0, 0, 255), -1)
        if k2d.boxes_xyxy is not None and np.all(np.isfinite(k2d.boxes_xyxy[i])):
            x1, y1, x2, y2 = (int(v) for v in k2d.boxes_xyxy[i])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 160, 0), th)
        cv2.putText(vis, f"{CAMS[i]} {title}", (20, 20 + 30 * th), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * th, (0, 0, 255), th)
        tiles.append(cv2.resize(vis, (960, 540), interpolation=cv2.INTER_AREA))
    sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--scale", type=float, default=1.0, help="decode scale (1.0 = 4K as recorded)")
    ap.add_argument("--policy", choices=("every_frame", "every_n", "on_loss"), default=None)
    ap.add_argument("--target", nargs=3, default=["A001", "1320", "1320"], metavar=("CAM", "U", "V"),
                    help="person to follow, pixel at scale 1.0 (default = old local_cpu_offline target 440,440 at "
                         "1280x720, times 3)")
    ap.add_argument("--check-frames", type=int, nargs="+", default=[0, 30, 60], help="frames for the convention test")
    ap.add_argument("--overlay-frames", type=int, nargs="+", default=None)
    ap.add_argument("--tag", default="", help="suffix of the output file names (A/B runs)")
    ap.add_argument("--compare-color", action="store_true",
                    help="also run every frame's crops with channel order rgb (fixed boxes) and compare")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override configs/perception_2d.json for this run (JSON value), e.g. pose.channel_order=\"rgb\"")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default=None)
    ap.add_argument("--pose-model", choices=("auto", "fp16", "fp32"), default=None)
    args = ap.parse_args(argv)
    root = asset_path("mamma_raw")
    out_dir = output_dir("perc_2d", "mamma")
    cams_yaml = load_mamma_yaml(root / "calibration.yaml")
    cfg = apply_overrides(load_perception_2d_config(), args.set)
    backend = OrtRtmwBackend(cfg, device=args.device, pose_model=args.pose_model, policy=args.policy)
    policy = backend.policy.mode
    dec = Decoder(root, args.scale)
    wh = dec.wh
    n_frames = min(args.frames, int(min(m["frame_count"] for m in dec.meta.values())))

    # ---- 1. calibration convention by reprojection (frames in check_frames, decoded in order) --------------------
    rigs = {h: mamma_rig(cams_yaml, h, wh) for h in HYPOTHESES}
    check = sorted(set(f for f in args.check_frames if f < n_frames))
    conv_rows = {"/".join(h): [] for h in HYPOTHESES}
    cand0 = None
    for k in range(max(check) + 1):
        imgs, _ = dec.read(k)
        if k not in check:
            continue
        cands = candidates_with_keypoints(backend, imgs, wh)
        if k == 0:
            cand0 = cands
        for h in HYPOTHESES:
            e, nj, combo = best_association(rigs[h], cands)
            conv_rows["/".join(h)].append({"frame": k, "median_reproj_px": e, "joints": nj,
                                           "combo": None if combo is None else [c if c is None else int(c)
                                                                                for c in combo]})
    conv = {h: float(np.median([r["median_reproj_px"] for r in rows])) for h, rows in conv_rows.items()}
    ranked = sorted(conv.items(), key=lambda kv: kv[1])
    print("calibration convention (median over check frames of the best-association median reprojection, px):")
    for h, e in ranked:
        print(f"  {h:22s} {e:10.2f}")
    best_h, best_e = ranked[0]
    second_e = ranked[1][1]
    decided = math.isfinite(best_e) and (not math.isfinite(second_e) or second_e >= 3.0 * best_e)
    summary = {"work_package": "perc_2d", "kind": "offline replay of public MAMMA example (no 3D ground truth)",
               "license": "MAMMA: non-commercial local research only; do not publish any output",
               "argv": sys.argv if argv is None else list(argv), "decode_wh": list(wh), "frames": n_frames,
               "policy": policy, "providers": backend.providers, "pose_model": getattr(backend, "pose_model", None),
               "channel_order": backend.pose_cfg["channel_order"], "decoder_meta": dec.meta,
               "config_overrides": args.set,
               "calibration_convention": {"table_px": conv, "per_frame": conv_rows, "chosen": best_h,
                                          "decided": decided, "rule": "best <= second / 3"}}
    if not decided:
        (out_dir / f"summary_{policy}{args.tag}.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print("convention NOT determined (no hypothesis 3x better than the rest); stopping", file=sys.stderr)
        dec.close()
        return 2
    hyp = tuple(best_h.split("/"))
    rig = rigs[hyp]

    # ---- 2. initial target: candidate of the target view containing / nearest to the target pixel ---------------
    tcam = CAMS.index(args.target[0])
    tu, tv = float(args.target[1]) * args.scale, float(args.target[2]) * args.scale
    boxes_t = cand0[tcam][0]
    if len(boxes_t) == 0:
        raise RuntimeError(f"no person detected in {args.target[0]} at frame 0")
    centres = 0.5 * (boxes_t[:, :2] + boxes_t[:, 2:4])
    inside = (boxes_t[:, 0] <= tu) & (tu <= boxes_t[:, 2]) & (boxes_t[:, 1] <= tv) & (tv <= boxes_t[:, 3])
    d = np.linalg.norm(centres - [tu, tv], axis=1) + np.where(inside, 0.0, 1e6)
    tidx = int(np.argmin(d))
    e0, nj0, combo0 = best_association(rig, cand0, fixed_view=tcam, fixed_idx=tidx)
    uvc0 = np.zeros((len(CAMS), NUM_KEYPOINTS, 3))
    for i, c in enumerate(combo0):
        if c is not None:
            uvc0[i] = cand0[i][1][c]
    prior = bench.diagnostic_dlt_skeleton(Keypoints2D(0, 0.0, uvc0, CAMS, "association"), rig)
    summary["initial_association"] = {"target_view": args.target[0], "candidate": tidx, "combo": list(combo0),
                                      "median_reproj_px": e0, "joints": nj0, "prior_state": prior.tracking_state,
                                      "prior_valid_points": int(prior.valid.sum())}
    print(f"initial association {combo0}: {e0:.2f} px over {nj0} joints, prior {prior.tracking_state} "
          f"{int(prior.valid.sum())}/27 points")

    # ---- 3. replay (restart decoding at frame 0) ----------------------------------------------------------------
    dec.close()
    dec = Decoder(root, args.scale)
    overlay_frames = set(args.overlay_frames if args.overlay_frames is not None else
                         [0, n_frames // 2, n_frames - 1])
    T, N = n_frames, len(CAMS)
    rec = {"uvc": np.zeros((T, N, NUM_KEYPOINTS, 3)), "crop_boxes": np.full((T, N, 4), np.nan),
           "person_boxes": np.full((T, N, 4), np.nan), "decoder_t_s": np.zeros((T, N)),
           "dlt_points_m": np.full((T, NUM_KEYPOINTS, 3), np.nan), "dlt_reproj_px": np.full((T, NUM_KEYPOINTS), np.nan),
           "dlt_n_views": np.zeros((T, NUM_KEYPOINTS), dtype=np.int64), "detector_calls": np.zeros(T, dtype=np.int64)}
    stages = {k: [] for k in bench.STAGE_KEYS}
    reasons, sources, states = [], [], []
    color = {"bgr_mean_conf_body": [], "rgb_mean_conf_body": [], "bgr_dlt_median_px": [], "rgb_dlt_median_px": [],
             "uv_diff_px": []} if args.compare_color else None
    t_wall = time.perf_counter()
    for k in range(T):
        imgs, pts = dec.read(k)
        b = FrameBundle(seq=k, t_capture_s=k / FPS, t_host_rx_s=k / FPS, images=np.stack(imgs), pixel_format="BGR8",
                        valid_cam_mask=np.ones(N, dtype=bool), dev_timestamps_s=np.asarray(pts), camera_serials=CAMS,
                        exposure_us=1.0)
        k2d = backend.infer(b, rig, prior)
        k2d.validate()
        info = backend.last_info
        sk = bench.diagnostic_dlt_skeleton(k2d, rig)
        rec["uvc"][k], rec["crop_boxes"][k], rec["person_boxes"][k] = k2d.uvc, k2d.boxes_xyxy, info["person_boxes"]
        rec["decoder_t_s"][k] = pts
        rec["dlt_points_m"][k], rec["dlt_reproj_px"][k], rec["dlt_n_views"][k] = sk.points_m, sk.reproj_px, sk.n_views
        rec["detector_calls"][k] = info["detector_calls"]
        for s in bench.STAGE_KEYS:
            stages[s].append(k2d.stage_ms[s])
        reasons.append(info["reasons"])
        sources.append(info["crop_source"])
        states.append(sk.tracking_state)
        if color is not None:
            boxes = [None if not np.all(np.isfinite(pb)) else pb for pb in info["person_boxes"]]
            backend.pose_runner.set_channel_order("rgb")
            try:
                uvc_rgb, _, _ = backend.keypoints_from_boxes(imgs, [wh] * N, boxes)
            finally:
                backend.pose_runner.set_channel_order(backend.pose_cfg["channel_order"])
            sk_rgb = bench.diagnostic_dlt_skeleton(Keypoints2D(k, k / FPS, uvc_rgb, CAMS, "rgb"), rig)
            ran = np.array([bb is not None for bb in boxes])
            color["bgr_mean_conf_body"].append(float(k2d.uvc[ran][:, BODY, 2].mean()) if ran.any() else math.nan)
            color["rgb_mean_conf_body"].append(float(uvc_rgb[ran][:, BODY, 2].mean()) if ran.any() else math.nan)
            both = np.isfinite(sk.reproj_px[BODY]) & np.isfinite(sk_rgb.reproj_px[BODY])
            color["bgr_dlt_median_px"].append(float(np.median(sk.reproj_px[BODY][both])) if both.any() else math.nan)
            color["rgb_dlt_median_px"].append(float(np.median(sk_rgb.reproj_px[BODY][both])) if both.any() else math.nan)
            ok = (k2d.uvc[:, :, 2] >= 0.3) & (uvc_rgb[:, :, 2] >= 0.3)
            color["uv_diff_px"].extend(np.linalg.norm(k2d.uvc[ok][:, :2] - uvc_rgb[ok][:, :2], axis=1).tolist())
        if k in overlay_frames:
            draw_overlay(imgs, k2d, f"f{k} {policy} {sk.tracking_state}", out_dir / f"overlay_{policy}{args.tag}_{k:04d}.jpg")
        prior = sk
        if (k + 1) % 30 == 0:
            print(f"frame {k + 1}/{T}: total {k2d.stage_ms['total']:.1f} ms, detector calls {info['detector_calls']}, "
                  f"DLT {sk.tracking_state} {int(sk.valid.sum())}/27", flush=True)
    wall = time.perf_counter() - t_wall
    dec.close()
    body_err = rec["dlt_reproj_px"][:, BODY]
    summary.update({
        "replay_wall_s_including_decode": wall,
        "stage_ms": {k: latency_summary(v) for k, v in stages.items()},
        "detector_calls_total": int(rec["detector_calls"].sum()),
        "frames_with_detector": int(np.count_nonzero(rec["detector_calls"])),
        "dlt_tracking_state_counts": {s: states.count(s) for s in sorted(set(states))},
        "dlt_body_reproj_px": latency_summary(body_err[np.isfinite(body_err)].tolist()),
        "dlt_body_points_per_frame_mean": float(np.isfinite(body_err).sum(axis=1).mean()),
        "mean_conf_per_view": rec["uvc"][..., 2].mean(axis=(0, 2)).tolist(),
    })
    if color is not None:
        cb, cr = np.asarray(color["bgr_dlt_median_px"]), np.asarray(color["rgb_dlt_median_px"])
        ok = np.isfinite(cb) & np.isfinite(cr)
        summary["color_order_comparison"] = {
            "method": "same frames, same person boxes; only the channel order fed to RTMW differs; error = median "
                      "diagnostic-DLT reprojection over body joints valid in both",
            "frames": int(ok.sum()),
            "bgr_mean_conf_body": float(np.nanmean(color["bgr_mean_conf_body"])),
            "rgb_mean_conf_body": float(np.nanmean(color["rgb_mean_conf_body"])),
            "bgr_dlt_median_px_mean": float(cb[ok].mean()) if ok.any() else math.nan,
            "rgb_dlt_median_px_mean": float(cr[ok].mean()) if ok.any() else math.nan,
            "frames_rgb_lower_error": int(np.sum(cr[ok] < cb[ok])),
            "frames_bgr_lower_error": int(np.sum(cb[ok] < cr[ok])),
            "uv_diff_px": latency_summary(color["uv_diff_px"]),
        }
    np.savez_compressed(out_dir / f"keypoints_{policy}{args.tag}.npz", **rec, t_capture_s=np.arange(T) / FPS,
                        reasons=np.array(reasons, dtype=object), crop_source=np.array(sources, dtype=object),
                        dlt_state=np.array(states), camera_serials=np.array(CAMS),
                        P=rig.P, K=rig.K, hypothesis=np.array(hyp))
    (out_dir / f"summary_{policy}{args.tag}.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("stage_ms", "detector_calls_total", "frames_with_detector",
                                              "dlt_tracking_state_counts", "dlt_body_reproj_px")}, indent=1))
    if color is not None:
        print(json.dumps(summary["color_order_comparison"], indent=1))
    print("OUT", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
