"""Benchmark the 2D keypoint backend per stage and per detection policy (重构方案 §3.4). New file (no port).

  python -m g1_teleop.tools.bench_perception                        # synthetic texture, rig calib_rig_bin2
  python -m g1_teleop.tools.bench_perception --source image-dir --dir data/calib_capture/calib_20261110/extrinsics \
      --rig calib_rig_bin2 --input-rb-swapped --pixel-format BayerRG8 --repeat 20

Input:   synthetic bundles (random texture; crops placed by a fixed synthetic standing skeleton, prior "fixed"),
         a directory of per-camera images (prior "dlt": diagnostic DLT of the previous output), or a
         camera_rig.recorder raw recording (--source raw-replay; rig = the calibration asset its meta.json names).
Output:  JSON outputs/g1_teleop/perc_2d/bench/<name>.json: per policy, per stage p50 / p95 / p99 / max (ms), detector
         views per bundle, re-run counts, providers, model sha256, GPU utilisation before / after (shared-GPU label),
         command line. Printed summary table.
Units / time: milliseconds of host wall time (perf_counter) inside backend.infer; capture times are synthetic.
Failure: missing assets / CUDA -> the exception is printed and the exit code is non-zero; no partial JSON is written.
Verification: g1_teleop/tests/test_perc_2d_bench.py (harness with mocks and a recorded raw directory); result
         JSONs of 2026-11-11 under outputs/g1_teleop/perc_2d/bench/ (local, not committed). Timing on a GPU shared
         with other agents is indicative only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from ..assets import asset_entry, asset_path, output_dir
from ..contracts.camera import load_rig_calibration_json
from ..perception_3d import bench
from ..perception_3d.backend_ort import OrtRtmwBackend, apply_overrides, load_perception_2d_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=("synthetic", "image-dir", "raw-replay"), default="synthetic")
    ap.add_argument("--dir", default=None, help="image directory (image-dir) or recording (raw-replay)")
    ap.add_argument("--rig", default=None, help="asset name of the rig calibration JSON (default: calib_rig_bin2, or "
                    "the calibration asset named in a raw recording's meta.json)")
    ap.add_argument("--pixel-format", choices=("BayerRG8", "BGR8", "Mono8"), default="BayerRG8")
    ap.add_argument("--n", type=int, default=300, help="bundles per policy (synthetic)")
    ap.add_argument("--max-frames", type=int, default=None, help="image-dir / raw-replay: first N frames")
    ap.add_argument("--repeat", type=int, default=1, help="image-dir: repeat each frame (static person)")
    ap.add_argument("--input-rb-swapped", action="store_true",
                    help="image-dir: files written by the old live code with R and B exchanged")
    ap.add_argument("--policies", nargs="+", default=["every_frame", "every_n", "on_loss"])
    ap.add_argument("--prior", choices=("auto", "dlt", "fixed", "none"), default="auto",
                    help="auto = fixed for synthetic, dlt otherwise")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override configs/perception_2d.json for this run (JSON value), e.g. pose.channel_order=\"rgb\"")
    ap.add_argument("--backend", choices=("3A", "3B"), default="3A",
                    help="3A = ONNX Runtime CUDA / CPU EP; 3B = TensorRT EP pose network (perception_3d/backend_trt.py)")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default=None)
    ap.add_argument("--pose-model", choices=("auto", "fp16", "fp32"), default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--name", default=None, help="output JSON name (default: source + timestamp)")
    args = ap.parse_args(argv)

    if args.rig is None:
        args.rig = (bench.raw_replay_calibration_asset(args.dir) if args.source == "raw-replay" and args.dir else
                    None) or "calib_rig_bin2"
    rig = load_rig_calibration_json(asset_path(args.rig))
    cfg = apply_overrides(load_perception_2d_config(), args.set)
    if args.source == "synthetic":
        bundles = bench.synthetic_bundles(rig, args.n, pixel_format=args.pixel_format, fps=args.fps)
    elif args.source == "image-dir":
        if not args.dir:
            ap.error("--dir is required for --source image-dir")
        bundles = bench.image_dir_bundles(args.dir, rig, pixel_format=args.pixel_format, fps=args.fps,
                                          input_rb_swapped=args.input_rb_swapped, max_frames=args.max_frames,
                                          repeat=args.repeat)
    else:
        if not args.dir:
            ap.error("--dir is required for --source raw-replay")
        bundles = bench.raw_replay_bundles(args.dir, args.max_frames)
        rig = rig.subset(bundles[0].camera_serials)
    prior_source = args.prior if args.prior != "auto" else ("fixed" if args.source == "synthetic" else "dlt")
    fixed = bench.skeleton_message(bench.standing_skeleton_m(), 0.0) if prior_source == "fixed" else None

    t0 = time.perf_counter()
    if args.backend == "3B":
        from ..perception_3d.backend_trt import TrtRtmwBackend
        backend = TrtRtmwBackend(cfg, device=args.device, pose_model=args.pose_model)
    else:
        backend = OrtRtmwBackend(cfg, device=args.device, pose_model=args.pose_model)
    init_s = time.perf_counter() - t0
    res = bench.bench_policies(backend, bundles, rig, tuple(args.policies), prior_source=prior_source,
                               fixed_prior=fixed)
    models = {k: {"asset": v, "sha256": asset_entry(v).get("sha256")} for k, v in cfg["models"].items()}
    report = {
        "work_package": "perc_2d", "kind": "timing benchmark (indicative: GPU shared with other processes)",
        "argv": sys.argv if argv is None else list(argv), "source": args.source, "dir": args.dir, "rig": args.rig,
        "image_size_wh": list(rig.cameras[0].image_size_wh), "n_cameras": len(rig.cameras),
        "pixel_format": args.pixel_format, "n_bundles": len(bundles), "prior_source": prior_source,
        "backend": backend.name, "providers": backend.providers, "pose_model": getattr(backend, "pose_model", None),
        "model_paths": backend.model_paths, "models": models, "init_s": init_s,
        "bayer_mode": cfg["input"]["bayer_mode"], "channel_order": cfg["pose"]["channel_order"],
        "config_overrides": args.set, "trt": getattr(backend, "trt_info", None), **res,
    }
    name = args.name or f"{args.source}_{time.strftime('%Y%m%d_%H%M%S')}"
    out = output_dir("perc_2d", "bench") / f"{name}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"{'policy':12s} {'stage':8s} {'p50':>7s} {'p95':>7s} {'p99':>7s} {'max':>7s}   (ms)")
    for pol, r in res["policies"].items():
        for st in bench.STAGE_KEYS:
            s = r["stage_ms"][st]
            print(f"{pol:12s} {st:8s} {s['p50']:7.2f} {s['p95']:7.2f} {s['p99']:7.2f} {s['max']:7.2f}")
        print(f"{pol:12s} detector calls/bundle {r['detector_calls_per_bundle_mean']:.2f}, bundles with detector "
              f"{r['bundles_with_detector']}/{r['n_bundles']}, re-runs {r['bundles_with_rerun']}")
    print("GPU before", res["gpu_before"], "after", res["gpu_after"])
    print("REPORT", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
