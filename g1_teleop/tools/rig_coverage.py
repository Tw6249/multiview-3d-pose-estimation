"""Coverage of the calibrated camera rig + per-camera re-aim suggestions (for 重构方案 §2.1: whole body visible in >= 3
cameras over the operator area).

  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.rig_coverage [--calib-asset calib_rig_bin2 | --calib FILE]
      [--target X Y] [--frame-log-asset live_frames_dqzero] [--step 0.05]

Uses the operator positions of a recorded live frame log (mid-hip xy of tracking frames) to show where people actually
stood. Writes coverage.json and coverage.png under outputs/g1_teleop/coverage/. Occlusion is not modelled (upper bound).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from g1_teleop.assets import AssetMissing, asset_path, output_dir
from g1_teleop.camera_rig.coverage import DEFAULT_HEIGHTS_M, aim_suggestions, coverage_map, reaimed_rig
from g1_teleop.contracts.camera import load_rig_calibration_json
from g1_teleop.contracts.keypoints import KP


def operator_positions(asset: str, max_frames: int | None = None) -> np.ndarray:
    from g1_teleop.eval.datasets import iter_live_frame_log
    out = []
    for fr in iter_live_frame_log(asset, stop=max_frames):
        if fr.logged_status != "tracking":
            continue
        p = fr.skeleton.points_m
        hips = p[[KP["left_hip"], KP["right_hip"]]]
        if np.all(np.isfinite(hips)):
            out.append(hips.mean(axis=0)[:2])
    return np.array(out).reshape(-1, 2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib-asset", default="calib_rig_bin2")
    ap.add_argument("--calib", type=Path, default=None, help="rig JSON file (overrides --calib-asset)")
    ap.add_argument("--target", type=float, nargs=2, default=None, help="operator standing point x y (m)")
    ap.add_argument("--frame-log-asset", default="live_frames_dqzero")
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--margin-px", type=float, default=10.0)
    ap.add_argument("--what-if-heights", type=float, nargs="*", default=[1.8, 2.2, 2.5],
                    help="mount heights (m) for the geometric re-aim what-if")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    path = args.calib if args.calib is not None else asset_path(args.calib_asset)
    rig = load_rig_calibration_json(path)
    centres = np.array([c.centre_w for c in rig.cameras])
    try:
        ops = operator_positions(args.frame_log_asset)
    except AssetMissing:
        ops = np.zeros((0, 2))
    if args.target is not None:
        target = np.array(args.target, dtype=np.float64)
        target_src = "command line"
    elif ops.shape[0]:
        target = np.median(ops, axis=0)
        target_src = f"median operator mid-hip of {ops.shape[0]} tracking frames ({args.frame_log_asset})"
    else:
        target = centres[:, :2].mean(axis=0)
        target_src = "centroid of the camera positions"
    lo = np.minimum(centres[:, :2].min(axis=0), target) - 1.0
    hi = np.maximum(centres[:, :2].max(axis=0), target) + 1.0
    cmap = coverage_map(rig, (lo[0], hi[0]), (lo[1], hi[1]), args.step, DEFAULT_HEIGHTS_M, args.margin_px)
    rig_centroid = centres[:, :2].mean(axis=0)
    sugg = aim_suggestions(rig, tuple(target), DEFAULT_HEIGHTS_M, args.margin_px)

    report = {
        "calibration": str(path), "heights_m": list(DEFAULT_HEIGHTS_M), "margin_px": args.margin_px,
        "occlusion_modelled": False,
        "cameras": [{"serial": c.serial, "centre_w_m": [round(float(v), 3) for v in c.centre_w]} for c in rig.cameras],
        "target_xy_m": [round(float(v), 3) for v in target], "target_source": target_src,
        "full_body_cameras_at_target": cmap.count_at(*target),
        "rig_centroid_xy_m": [round(float(v), 3) for v in rig_centroid],
        "full_body_cameras_at_rig_centroid": cmap.count_at(*rig_centroid),
        "area_m2_full_body_ge": {str(n): round(cmap.area_with_at_least(n), 2) for n in (1, 2, 3, 4)},
        "operator_positions": ({"n": int(ops.shape[0]), "p5_xy": np.percentile(ops, 5, axis=0).round(3).tolist(),
                                "p50_xy": np.percentile(ops, 50, axis=0).round(3).tolist(),
                                "p95_xy": np.percentile(ops, 95, axis=0).round(3).tolist(),
                                "full_body_cameras_p50": float(np.median([cmap.count_at(*p) for p in ops]))}
                               if ops.shape[0] else None),
        "per_height_cameras_at_target": {f"{h:.2f}": int(cmap.per_height[k][np.argmin(np.abs(cmap.ys - target[1])),
                                                                             np.argmin(np.abs(cmap.xs - target[0]))])
                                         for k, h in enumerate(DEFAULT_HEIGHTS_M)},
        "aim_suggestions": [s.__dict__ for s in sugg],
    }
    # what-if: same camera xy, re-aimed at the target, at the current height and at higher mounts (geometry only)
    what_if = []
    for h in [None] + list(args.what_if_heights):
        alt = reaimed_rig(rig, tuple(target), h, DEFAULT_HEIGHTS_M)
        cm2 = coverage_map(alt, (lo[0], hi[0]), (lo[1], hi[1]), args.step, DEFAULT_HEIGHTS_M, args.margin_px)
        tilts = []
        for cam in alt.cameras:
            axis = cam.R_w2c[2]                     # optical axis in world
            tilts.append(round(float(np.degrees(np.arcsin(-axis[2]))), 1))   # + = looking down
        what_if.append({"height_m": "current" if h is None else h,
                        "area_m2_full_body_ge": {str(n): round(cm2.area_with_at_least(n), 2) for n in (2, 3, 4)},
                        "full_body_cameras_at_target": cm2.count_at(*target),
                        "camera_down_tilt_deg": tilts})
    report["what_if_reaim"] = what_if
    out = output_dir("coverage")
    (out / "coverage.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for w in what_if:
        print(f"what-if re-aim, mount height {w['height_m']}: area >=2/3/4 cams "
              f"{w['area_m2_full_body_ge']} m^2, at target {w['full_body_cameras_at_target']}, "
              f"down-tilt per camera {w['camera_down_tilt_deg']} deg")

    print(f"calibration: {path}")
    print(f"target {target.round(2)} ({target_src}): full-body cameras = {report['full_body_cameras_at_target']}; "
          f"per height {report['per_height_cameras_at_target']}")
    print(f"rig centroid {rig_centroid.round(2)}: full-body cameras = {report['full_body_cameras_at_rig_centroid']}")
    print("area (m^2) seen whole-body by >= n cameras:", report["area_m2_full_body_ge"])
    for s in sugg:
        print(f"  {s.serial}: sees column now={s.sees_now} (feet row {s.feet_v_now_px:.0f}, head row "
              f"{s.head_v_now_px:.0f}); tilt down {s.tilt_down_deg:+.1f} deg, pan right {s.pan_right_deg:+.1f} deg; "
              f"span {s.span_deg:.1f} of vfov {s.vfov_deg:.1f} deg; fits after = {s.fits_after}")

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.pcolormesh(cmap.xs, cmap.ys, cmap.full_body, cmap="viridis", vmin=0, vmax=len(rig.cameras),
                           shading="nearest")
        fig.colorbar(im, ax=ax, label="cameras seeing the whole body (feet 0.02 m to head 1.85 m)")
        ax.contour(cmap.xs, cmap.ys, cmap.full_body, levels=[2.5], colors="w", linewidths=1.0)
        ax.scatter(centres[:, 0], centres[:, 1], marker="^", c="r", s=60, label="cameras")
        for c in rig.cameras:
            ax.annotate(c.serial[-3:], c.centre_w[:2], color="r", fontsize=8, xytext=(4, 4), textcoords="offset points")
        if ops.shape[0]:
            ax.scatter(ops[::20, 0], ops[::20, 1], s=2, c="orange", alpha=0.5, label="operator (live log)")
        ax.scatter([target[0]], [target[1]], marker="x", c="w", s=80, label="target")
        ax.set_aspect("equal")
        ax.set_xlabel("x (m, forward)")
        ax.set_ylabel("y (m, left)")
        ax.set_title("whole-body coverage; white line = 3 cameras")
        ax.legend(loc="upper right", fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "coverage.png", dpi=120)
    print(f"wrote {out / 'coverage.json'}" + ("" if args.no_plot else f" and {out / 'coverage.png'}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
