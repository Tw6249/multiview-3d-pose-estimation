"""Offline multi-camera checkerboard calibration with floor alignment (重构方案 §2.2): session directory -> rig JSON
(full resolution and derived 2x2 binning) + report, then the whole-body coverage summary of the new rig.

  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.calibrate_rig --session data/calib_capture/<session>
      [--session-asset calib_session_20261110] [--name NAME] [--square-mm 45] [--board-thickness-mm 3]
      [--detector classic|sb|sb_then_classic] [--no-fast-check] [--ba-max-nfev N | --ba-converge]
      [--world board_corner|board_centre_forward [--forward-yaw-deg D | --forward-bundle floor/0001]]
      [--binning-convention scale|pixel_centre] [--compare-asset calib_rig_full | --compare FILE]
      [--target X Y] [--workers N]

Input:   a calibration session (<phase>/<bundle>/<serial>.png + meta.json, phases intrinsics / extrinsics / floor;
         g1_teleop.tools.calib_capture writes it). Board, detector, BA, world-frame, gate and binning settings come
         from configs/calibration.json; the command line overrides them. The square edge (mm) must be MEASURED: it
         is the scale of the whole rig.
Output:  outputs/g1_teleop/calibration/<name>/ (G1_TELEOP_OUTPUT_ROOT overrides outputs/g1_teleop; writing into the
         old outputs/calibration/ is refused):
           calibration_report.json            always: settings, detections, per-camera / per-view errors, BA, floor
                                              check, gates, re-capture advice, binning sensitivity, comparison
           physical_cameras.json              full-resolution rig (contracts.camera format), only if every gate passes
           physical_cameras_bin2_<w>x<h>.json derived binned rig (principal-point convention from the config, marked
                                              "verified": false until measured with calib_capture --phase binning_pair)
           coverage.json                      whole-body coverage of the binned rig (camera_rig.coverage)
         Prints the gates, the re-capture list and the coverage summary: per floor cell the number of cameras that
         see the whole body column (feet 0.02 m, pelvis 0.9 m, head 1.85 m; occlusion not modelled), the area seen
         by >= n cameras and the count at the target (default: the world origin).
Units:   metres, millimetres where the key says so, pixels of the session images (binned rig: binned pixels).
Failure: exit code 1 if a gate fails (report written, rigs not written); pipeline ValueErrors (too few views, a camera
         not linked to the others, no floor bundle) propagate with their message; exit code 2 for bad arguments.
Verified: g1_teleop/tests/test_calib_synthetic.py::test_cli_end_to_end_on_rendered_session (rendered synthetic
         session, known rig) and the 2026-11-10 session (tests/test_calib_regression.py uses the same library calls).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from g1_teleop.assets import OUTPUT_ROOT, asset_path
from g1_teleop.camera_rig import calibration as C
from g1_teleop.camera_rig.coverage import DEFAULT_HEIGHTS_M, coverage_map
from g1_teleop.config import REPO_ROOT, load_config
from g1_teleop.contracts.camera import load_rig_calibration_json

OLD_OUTPUT_DIR = REPO_ROOT / "outputs" / "calibration"


def calibration_output_dir(name: str) -> Path:
    """outputs/g1_teleop/calibration/<name> (root overridable with G1_TELEOP_OUTPUT_ROOT, as assets.output_dir).
    Checked BEFORE anything is created: ValueError for a bad name or a path inside the old outputs/calibration/."""
    if not name or "/" in name or "\\" in name or name.startswith(".") or name in ("..",):
        raise ValueError(f"bad output name {name!r}")
    root = Path(os.environ.get("G1_TELEOP_OUTPUT_ROOT", OUTPUT_ROOT))
    out = (root / "calibration" / name).resolve()
    old = OLD_OUTPUT_DIR.resolve()
    if out == old or old in out.parents:
        raise ValueError(f"refusing to write into the old calibration directory {_rel(OLD_OUTPUT_DIR)}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _rel(p: Path) -> str:
    """Repository-relative path when possible (reports carry no machine paths)."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return p.name


def coverage_summary(rig_path: Path, target_xy, cfg: dict) -> dict:
    rig = load_rig_calibration_json(rig_path)
    centres = np.array([c.centre_w for c in rig.cameras])
    target = np.asarray(target_xy, dtype=np.float64)
    lo = np.minimum(centres[:, :2].min(axis=0), target) - 1.0
    hi = np.maximum(centres[:, :2].max(axis=0), target) + 1.0
    heights = tuple(cfg.get("heights_m", DEFAULT_HEIGHTS_M))
    cmap = coverage_map(rig, (lo[0], hi[0]), (lo[1], hi[1]), float(cfg.get("step_m", 0.05)), heights,
                        float(cfg.get("margin_px", 10.0)))
    centroid = centres[:, :2].mean(axis=0)
    iy = int(np.argmin(np.abs(cmap.ys - target[1])))
    ix = int(np.argmin(np.abs(cmap.xs - target[0])))
    return {
        "rig": _rel(rig_path), "heights_m": list(heights), "margin_px": float(cfg.get("margin_px", 10.0)),
        "step_m": float(cfg.get("step_m", 0.05)), "occlusion_modelled": False,
        "cameras": {c.serial: [round(float(v), 3) for v in c.centre_w] for c in rig.cameras},
        "target_xy_m": target.round(3).tolist(), "full_body_cameras_at_target": cmap.count_at(*target),
        "per_height_cameras_at_target": {f"{h:.2f}": int(cmap.per_height[k][iy, ix]) for k, h in enumerate(heights)},
        "per_camera_sees_target_column": {s: bool(cmap.per_camera_full[k][iy, ix]) for k, s in enumerate(cmap.serials)},
        "rig_centroid_xy_m": centroid.round(3).tolist(),
        "full_body_cameras_at_rig_centroid": cmap.count_at(*centroid),
        "area_m2_full_body_ge": {str(n): round(cmap.area_with_at_least(n), 2) for n in range(1, len(rig.cameras) + 1)},
    }


def main(argv=None) -> int:
    cfg = load_config("calibration")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--session", type=Path, help="session directory (<phase>/<bundle>/<serial>.png + meta.json)")
    src.add_argument("--session-asset", help="asset name of a session (configs/assets*.json), e.g. calib_session_20261110")
    ap.add_argument("--name", help="output folder name under outputs/g1_teleop/calibration (default: session name)")
    ap.add_argument("--square-mm", type=float, help="MEASURED square edge, mm (default: configs/calibration.json)")
    ap.add_argument("--board-thickness-mm", type=float)
    ap.add_argument("--detector", choices=C.DETECTORS)
    ap.add_argument("--no-fast-check", action="store_true", help="classic detector without CALIB_CB_FAST_CHECK")
    ap.add_argument("--no-floor-upscale", action="store_true")
    ap.add_argument("--free-k3", action="store_true")
    ap.add_argument("--min-views", type=int)
    ba = ap.add_mutually_exclusive_group()
    ba.add_argument("--ba-max-nfev", type=int)
    ba.add_argument("--ba-converge", action="store_true", help="no evaluation limit (scipy default 100 x parameters)")
    ap.add_argument("--world", choices=C.WORLD_DEFINITIONS)
    ap.add_argument("--forward-yaw-deg", type=float, help="board_centre_forward: facing direction vs board columns")
    ap.add_argument("--forward-bundle", help="board_centre_forward: floor bundle with the board slid forward")
    ap.add_argument("--floor-bundle", help="floor bundle that defines the origin (default: the first usable one)")
    ap.add_argument("--binning-convention", choices=tuple(C.BINNING_CONVENTIONS))
    cmp_ = ap.add_mutually_exclusive_group()
    cmp_.add_argument("--compare-asset", help="compare with a previous full-resolution rig asset, e.g. calib_rig_full")
    cmp_.add_argument("--compare", type=Path, help="compare with a previous full-resolution rig JSON")
    ap.add_argument("--target", type=float, nargs=2, help="coverage target x y in metres (default: config)")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args(argv)

    session = asset_path(args.session_asset) if args.session_asset else args.session
    session = Path(session)
    if not session.is_dir():
        ap.error(f"session directory not found: {session}")
    try:
        out = calibration_output_dir(args.name or session.name)
    except ValueError as e:
        ap.error(str(e))

    det = dict(cfg["detection"])
    if args.detector:
        det["method"] = args.detector
    if args.no_fast_check:
        det["fast_check"] = False
    if args.no_floor_upscale:
        det["floor_upscale"] = False
    if args.workers:
        det["workers"] = args.workers
    t0 = time.perf_counter()
    bundles = C.load_session(session, method=det["method"], fast_check=bool(det["fast_check"]),
                             floor_upscale=bool(det["floor_upscale"]), workers=int(det["workers"]))
    t_detect = time.perf_counter() - t0
    pattern = tuple(bundles[0].pattern)
    b_cfg = cfg["board"]
    if pattern != tuple(b_cfg["pattern"]) and args.square_mm is None:
        ap.error(f"session board {pattern} differs from configs/calibration.json {tuple(b_cfg['pattern'])}: "
                 f"pass the measured --square-mm (and --board-thickness-mm)")
    square_mm = args.square_mm if args.square_mm is not None else float(b_cfg["square_mm"])
    thick_mm = args.board_thickness_mm if args.board_thickness_mm is not None else float(b_cfg["thickness_mm"])
    board = C.Board(pattern, square_mm * 1e-3, thick_mm * 1e-3)

    w_cfg = cfg["world"]
    opts = dict(free_k3=bool(args.free_k3 or cfg["intrinsics"]["free_k3"]),
                min_views=int(args.min_views or cfg["intrinsics"]["min_views"]),
                intrinsic_phases=cfg["intrinsics"].get("phases"),
                flip_check_max_px=float(cfg["extrinsics"]["flip_check_max_px"]),
                chain_init=cfg["extrinsics"].get("chain_init", "floor_preferred"),
                ba_loss=cfg["bundle_adjustment"]["loss"], ba_f_scale_px=float(cfg["bundle_adjustment"]["f_scale_px"]),
                ba_max_nfev=(None if args.ba_converge else (args.ba_max_nfev or cfg["bundle_adjustment"]["max_nfev"])),
                world=args.world or w_cfg["definition"],
                forward_yaw_deg=args.forward_yaw_deg if args.forward_yaw_deg is not None else w_cfg["forward_yaw_deg"],
                forward_bundle=args.forward_bundle or w_cfg["forward_bundle"],
                floor_bundle=args.floor_bundle or w_cfg["floor_bundle"],
                min_forward_displacement_m=float(w_cfg["min_forward_displacement_m"]),
                binning_factor=int(cfg["binning"]["factor"]))
    rig, report = C.calibrate_session(bundles, board, opts, cfg["gates"], cfg["recapture"])
    report["session"] = _rel(session)
    report["settings"] = dict(detection=det, options=opts, gates=cfg["gates"], board_square_mm=square_mm,
                              board_thickness_mm=thick_mm)
    report["seconds_detect"] = round(t_detect, 2)
    rig["session"] = _rel(session)
    rig["detector"] = dict(method=det["method"], fast_check=bool(det["fast_check"]),
                           floor_upscale=bool(det["floor_upscale"]))

    bin_cfg = cfg["binning"]
    factor = int(bin_cfg["factor"])
    convention = args.binning_convention or bin_cfg["principal_point_convention"]
    verified = bool(bin_cfg.get("verified", False)) and args.binning_convention is None
    note = bin_cfg.get("note", "")
    pairs = sorted(p.parent for p in session.glob("binning_pair/*/meta.json"))
    if pairs:
        meas = [C.measure_binning_pair(p, pattern, factor=factor, method=det["method"],
                                       fast_check=bool(det["fast_check"])) for p in pairs]
        concl = {m["conclusion"] for m in meas}
        report["binning_measurement"] = dict(pairs=meas, conclusion=concl.pop() if len(concl) == 1 else None)
        measured = report["binning_measurement"]["conclusion"]
        if measured is not None and args.binning_convention is None:
            convention, verified = measured, True
            note = f"measured from {len(pairs)} binning_pair capture(s) of this session"
        elif measured is not None and measured != convention:
            print(f"WARNING: --binning-convention {convention} contradicts the measured {measured}")
    report["binning_used"] = dict(factor=factor, convention=convention, verified=verified)

    compare_path = asset_path(args.compare_asset) if args.compare_asset else args.compare
    if compare_path is not None:
        report["comparison"] = dict(against=_rel(compare_path), cameras=C.compare_rigs(
            rig, json.loads(Path(compare_path).read_text(encoding="utf-8"))))

    report_path = out / "calibration_report.json"
    report_path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"session {_rel(session)}: {len(bundles)} bundles, {sum(len(b.obs) for b in bundles)} board views "
          f"(detector {det['method']}, fast_check {det['fast_check']}), detection {t_detect:.1f} s, "
          f"calibration {report['seconds_calibrate']:.1f} s")
    bad = report["bundle_adjustment"]
    print(f"bundle adjustment: {bad['observations']} views, RMSE {bad['initial_rmse_px']:.3f} -> "
          f"{bad['final_rmse_px']:.3f} px, {bad['status_text']} ({bad['nfev']} evaluations)")
    for s, r in report["cameras"].items():
        print(f"  {s}: {r['views']} views, intrinsic RMSE {r['intrinsic_rmse_px']:.3f} px, bundle RMSE "
              f"{r['bundle_rmse_px']:.3f} px (multi-view only {r['multiview_rmse_px']:.3f} px), image coverage "
              f"{r['image_coverage']:.0%}")
    fc = report["floor_check"]
    for fs in report.get("floor_screen") or []:
        if not fs["used"]:
            print(f"floor board {fs['bundle']} EXCLUDED: not on the common floor plane (tilt {fs['tilt_deg']:.1f} deg, "
                  f"offset {fs['offset_mm']:.0f} mm; board carried or not lying flat?)")
    for pb in sorted(fc.get("per_bundle") or [], key=lambda x: -x["z_abs_err_mm_max"]):
        print(f"  floor {pb['bundle']}: max |z| error {pb['z_abs_err_mm_max']:.1f} mm, cameras "
              f"{', '.join(c[-3:] for c in pb['cameras'])}")
    print(f"floor: {fc['bundles_triangulated']}/{fc['bundles']} floor bundles triangulated, |z - thickness| max "
          f"{fc['z_abs_err_mm_max']:.2f} mm (median {fc['z_abs_err_mm_median']:.2f}), square length error median "
          f"{fc['square_len_err_mm_median']:.2f} mm (max {fc['square_len_err_mm_max']:.2f})")
    for g in report["gates"]["results"]:
        print(f"  gate {g['gate']}{' ' + g['camera'] if 'camera' in g else ''}: {g['value']:.3f} < {g['limit']} "
              f"-> {'pass' if g['passed'] else 'FAIL'} ({g['source']})")
    rc = report["recapture"]
    print(f"re-capture advice: {len(rc['flagged_views'])} views above {rc['view_rmse_limit_px']:.2f} px, "
          f"{len(rc['dropped_views'])} views dropped by the corner-order check, weak camera pairs "
          f"{[p['pair'] + ':' + str(p['shared_bundles']) for p in rc['weak_camera_pairs']]}, floor bundles seen by one "
          f"camera {rc['floor_bundles_seen_by_one_camera']}")
    for v in rc["worst_views"][:5]:
        print(f"  worst view {v['bundle']} {v['serial']}: RMSE {v['final_rmse_px']:.3f} px, max {v['final_max_px']:.3f}")
    for s, reasons in rc["cameras"].items():
        print(f"  camera {s}: " + "; ".join(reasons))
    if "comparison" in report:
        for s, d in report["comparison"]["cameras"].items():
            print(f"  vs {report['comparison']['against']} {s}: centre moved {d['centre_diff_m'] * 1e3:.1f} mm, "
                  f"rotation {d['rotation_diff_deg']:.3f} deg, K max rel diff {d['K_rel_diff_max']:.2e}")
    if report["failures"]:
        print("calibration REJECTED: " + "; ".join(report["failures"]) + f"; report {_rel(report_path)}")
        return 1

    full_path = C.write_rig_json(out / "physical_cameras.json", rig)
    w, h = (int(v) for v in rig["cameras"][next(iter(rig["cameras"]))]["image_size_wh"])
    written = [full_path]
    binned_path = None
    if factor > 1 and w % factor == 0 and h % factor == 0:
        binned = C.derive_binned(rig, factor, convention, verified=verified, note=note)
        binned_path = C.write_rig_json(out / f"physical_cameras_bin{factor}_{w // factor}x{h // factor}.json", binned)
        written.append(binned_path)
    if "binning_sensitivity" in report:
        sh = report["binning_sensitivity"]["shift_if_rig_uses_scale_mm"]
        print(f"binning convention {convention!r} (verified {verified}): if the camera bins "
              f"2x2 blocks, the 'scale' rig shifts floor points by {sh['mean_3d']:.2f} mm on average "
              f"(max {sh['max_3d']:.2f}, z max {sh['max_abs_z']:.2f})")

    cov_cfg = cfg["coverage"]
    target = args.target if args.target is not None else cov_cfg["target_xy_m"]
    cov = coverage_summary(binned_path or full_path, target, cov_cfg)
    (out / "coverage.json").write_text(json.dumps(cov, indent=1), encoding="utf-8")
    print(f"whole-body coverage ({_rel(binned_path or full_path)}; feet {cov['heights_m'][0]} m .. head "
          f"{cov['heights_m'][-1]} m, margin {cov['margin_px']} px, occlusion not modelled):")
    print(f"  at target {cov['target_xy_m']}: {cov['full_body_cameras_at_target']} cameras see the whole body; per "
          f"height {cov['per_height_cameras_at_target']}; per camera {cov['per_camera_sees_target_column']}")
    print(f"  at rig centroid {cov['rig_centroid_xy_m']}: {cov['full_body_cameras_at_rig_centroid']} cameras")
    print(f"  area (m^2) seen whole-body by >= n cameras: {cov['area_m2_full_body_ge']}")
    report["outputs"] = [_rel(p) for p in written] + [_rel(out / "coverage.json")]
    report["coverage"] = cov
    report_path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote " + ", ".join(_rel(p) for p in written + [out / "coverage.json", report_path]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
