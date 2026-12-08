"""Vision process CLI (重构方案 §1.3): FrameBundle source -> 2D backend 3A / 3B -> Skeleton3D -> retargeter (GMR default,
keypoint_ik baseline; 重构方案 §4.2) -> RobotReference -> reference bus + per-stage log. New file.

  # MAMMA, GMR published, keypoint_ik on the same Skeleton3D stream as comparison (never published):
  ... -m g1_teleop.tools.run_vision --source mamma --backend 3A --retargeter gmr --compare-retargeter keypoint_ik \
      --bus g1t_vision_mamma --run-name mamma_3a_gmr --video --bus-check

  # MAMMA replay (vision runtime), all frames, 3A, references on a private bus, composite video:
  OPENBLAS_NUM_THREADS=1 outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.run_vision \
      --source mamma --backend 3A --bus g1t_vision_demo --run-name mamma_3a --video [--bus-check]
  # raw recording of our rig (camera_rig.recorder format), calibration from its meta.json:
  ... -m g1_teleop.tools.run_vision --source raw --dir outputs/g1_teleop/recordings/<ts> --backend 3A
  # live rig (HARDWARE; refused unless G1T_HARDWARE=1 is set by the operator):
  G1T_HARDWARE=1 ... -m g1_teleop.tools.run_vision --source live --backend 3A --frames 3600
  # 3A vs 3B Skeleton3D agreement of two runs on the same frames:
  ... -m g1_teleop.tools.run_vision --compare RUN_DIR_A RUN_DIR_B
  # cross-runtime bus check of a finished run (vision runtime publishes, robot runtime subscribes):
  ... -m g1_teleop.tools.run_vision --bus-replay RUN_DIR --rate-hz 30 --poll-hz 50
  # subscriber side (any runtime; started by --bus-check / --bus-replay in the ROBOT runtime):
  outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.run_vision --record-bus NAME --out FILE.npz --poll-hz 500

Input    --source mamma (asset mamma_raw; --scale / --decode-wh, --target CAM U V at 4K), raw (--dir, --calibration),
         live (hardware), synthetic (TESTS / SMOKE ONLY: simulated 2D of a synthetic human; published source
         "synthetic"). --backend 3A | 3B. --frames N (default: all), --start K. --bus NAME | none (default
         configs/bus.json default_bus_name). configs/vision_process.json (+ --no-validate, --policy, --filter-mode).
Output   outputs/g1_teleop/vision/<run>/: log.npz (per frame: uvc per camera, Skeleton3D points / valid / n_views /
         reprojection, tracking state, gate decisions, retarget status, published q36 / dq35 / packed reference,
         stage times), summary.json (analyse_log: stage p50 / p99 / max, 30 Hz budget, state / status fractions,
         calibration, reprojection, bone-length CV, jitter, identity-switch indicators, validate overhead, decode
         timing), video.mp4 + robot_preview.mp4 with --video, a continuously replaced operator JPEG with
         --live-preview (runtime/live_preview.py; display only, removed at exit), bus_check_*.json / subscriber_*.npz with --bus-check or
         --bus-replay, compare_*.json with --compare. Exit 0 on a completed run.
         LICENCE: MAMMA outputs (video, overlays) are local non-commercial research only; never publish them.
Units / time: see runtime/vision_process.py (metres, radians, seconds; capture time = video / camera time; host time
         = CLOCK_MONOTONIC).
Failure  exceptions propagate (non-zero exit) and nothing partial is reported as a result: a crashed run writes no
         summary. --source live without G1T_HARDWARE=1 exits 2 before touching any camera.
Verification g1_teleop/tests/test_runtime_vision_cli.py (synthetic smoke run end to end, record-bus mode in the robot
         runtime); the MAMMA runs of the vision work package (outputs/g1_teleop/vision/).
Replay / simulation only: kinematic references, no dynamics, no robot.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                     # noqa: E402
import json                                                         # noqa: E402
import signal                                                       # noqa: E402
import subprocess                                                   # noqa: E402
import sys                                                          # noqa: E402
import time                                                         # noqa: E402
from pathlib import Path                                            # noqa: E402

import numpy as np                                                  # noqa: E402

from ..assets import output_dir                                     # noqa: E402
from ..config import REPO_ROOT, load_config                         # noqa: E402

PKG = "vision"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m g1_teleop.tools.run_vision",
                                 description="g1_teleop vision process: images -> robot references (replay / live)")
    ap.add_argument("--source", choices=("mamma", "mpi3dhp", "raw", "live", "synthetic"), default=None)
    ap.add_argument("--fps", type=float, default=None, help="live: override capture fps (default: configs/camera_rig.json)")
    ap.add_argument("--cams", type=int, nargs="+", default=None,
                    help="mpi3dhp: camera ids (default: every video present in the sequence folder)")
    ap.add_argument("--backend", choices=("3A", "3B"), default=None, help="default: configs/vision_process.json")
    ap.add_argument("--route", default=None,
                    choices=("default", "r1", "r2", "r3", "gmr_mhe", "lowlat", "smooth", "roban", "roban_s17"),
                    help="human-friendly preset: default=GMR, r1/gmr_mhe=Route 1 GMR-MHE, "
                         "r2/lowlat=Route 2 SMPL-v2 neutral (smpl-only), r3/smooth=Route 3 SMPL-v2 fitted (smpl-only), "
                         "roban/roban_s17=Roban S17 21-DoF keypoint_ik (roban-only, for Option A CycloneDDS bridge)")
    ap.add_argument("--retargeter", choices=("gmr", "gmr_mhe", "keypoint_ik"), default=None,
                    help="published retargeter (default: configs/vision_process.json, gmr; 'gmr_mhe' = Route 1 "
                         "anisotropic 2-view leg MHE + Pelvis 6D MHE); no silent fallback")
    ap.add_argument("--compare-retargeter", action="append", default=None, choices=("gmr", "gmr_mhe", "keypoint_ik"),
                    help="also run this retargeter on the same Skeleton3D stream (logged, never published)")
    ap.add_argument("--smpl-stream", action="store_true",
                    help="also run SMPL-IK after the main publish and publish SmplReference on configs/bus.json "
                         "smpl_bus_name (for run_robot --encoder-mode smpl); default configs/vision_process.json "
                         "smpl_stream.enabled")
    ap.add_argument("--smpl-only", action="store_true",
                    help="skip GMR retargeter & main robot bus and publish ONLY SmplReference (saves ~4-6 ms/frame "
                         "for Routes 2 & 3; implies --smpl-stream)")
    ap.add_argument("--smpl-retargeter", choices=("smpl_ik", "smpl_ik_v2"), default=None,
                    help="SMPL stream retargeter: 'smpl_ik' (baseline) or 'smpl_ik_v2' (anisotropic 2-view legs + "
                         "Pelvis 6D MHE, Routes 2 & 3); implies --smpl-stream")
    ap.add_argument("--smpl-shape", choices=("fitted_beta", "neutral_beta"), default=None,
                    help="SMPL output_shape_mode: 'neutral_beta' (Route 2 lowlat 0.06 s) or 'fitted_beta' "
                         "(Route 3 steady v1.1 0.18 s); implies --smpl-stream")
    ap.add_argument("--roban-s17", action="store_true",
                    help="also run Roban S17 21-DoF keypoint_ik and publish on configs/bus.json roban_bus_name "
                         "(payload 'roban_s17', for tools/run_roban_heft_bridge Option A CycloneDDS bridge)")
    ap.add_argument("--roban-only", action="store_true",
                    help="skip GMR retargeter & main G1 bus and publish ONLY Roban S17 21-DoF (implies --roban-s17)")
    ap.add_argument("--frames", type=int, default=None, help="process at most N bundles (default: all)")
    ap.add_argument("--start", type=int, default=0, help="first frame / bundle index of the source")
    ap.add_argument("--bus", default=None, help="bus name, or 'none' for no bus (default: configs/bus.json)")
    ap.add_argument("--no-cpu-isolation", action="store_true",
                    help="do not move this process off the robot runner's cores (configs/wbc_controller.json "
                         "rates.cpu_affinity); by default they are avoided whenever references go to a bus")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--video", action="store_true", help="write the composite video (local only)")
    ap.add_argument("--live-preview", default=None, metavar="JPG",
                    help="operator display: keep JPG updated with camera mosaic + 2D keypoints + Skeleton3D "
                         "(background thread, after the publish; removed at exit)")
    ap.add_argument("--live-preview-hz", type=float, default=None,
                    help="max update rate of --live-preview (default configs/vision_process.json video.live_preview_hz)")
    ap.add_argument("--scale", type=float, default=None, help="mamma: decode scale of the 4K videos")
    ap.add_argument("--decode-wh", type=int, nargs=2, default=None, metavar=("W", "H"), help="mamma: decode size")
    ap.add_argument("--target", nargs=3, default=None, metavar=("CAM", "U", "V"),
                    help="mamma: person to follow (pixel at 3840x2160); default configs/vision_process.json")
    ap.add_argument("--dir", default=None, help="raw: recording directory")
    ap.add_argument("--calibration", default=None, help="raw: calibration asset (default: the one in meta.json)")
    ap.add_argument("--no-validate", action="store_true", help="skip contract validate() in the process (timing)")
    ap.add_argument("--policy", choices=("every_frame", "every_n", "on_loss"), default=None)
    ap.add_argument("--filter-mode", choices=("one_euro", "kalman_3x3", "none"), default=None)
    ap.add_argument("--one-euro-beta", type=float, default=None,
                    help="A/B only: override configs/perception_3d.json one_euro.beta_s_per_m for this run")
    ap.add_argument("--one-euro-min-cutoff", type=float, default=None,
                    help="A/B only: override one_euro.min_cutoff_hz for this run")
    ap.add_argument("--bus-check", action="store_true",
                    help="record the run's bus with a subscriber in the robot runtime and analyse it")
    ap.add_argument("--subscriber-python", default=None, help="interpreter of the subscriber (repo-relative)")
    ap.add_argument("--poll-hz", type=float, default=None)
    ap.add_argument("--compare", nargs=2, default=None, metavar=("RUN_A", "RUN_B"),
                    help="compare the Skeleton3D / references of two finished runs (directories)")
    ap.add_argument("--bus-replay", default=None, metavar="RUN_DIR",
                    help="re-publish a finished run's references at --rate-hz; subscriber in the robot runtime")
    ap.add_argument("--rate-hz", type=float, default=None)
    ap.add_argument("--record-bus", default=None, metavar="NAME", help="subscriber mode (robot or vision runtime)")
    ap.add_argument("--out", default=None, help="record-bus: output .npz")
    ap.add_argument("--timeout-s", type=float, default=None)
    ap.add_argument("--start-timeout-s", type=float, default=120.0)
    return ap


def _resolve_interpreter(path: str | None, cfg: dict) -> Path:
    p = Path(path or cfg["bus_check"]["subscriber_python"])
    return p if p.is_absolute() else REPO_ROOT / p


def start_subscriber(bus: str, out_npz: Path, *, python: Path, poll_hz: float, timeout_s: float,
                     start_timeout_s: float = 120.0) -> subprocess.Popen:
    """Spawn `python -m g1_teleop.tools.run_vision --record-bus` and wait until it printed READY (subscriber built)."""
    env = dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [str(python), "-m", "g1_teleop.tools.run_vision", "--record-bus", bus, "--out", str(out_npz),
           "--poll-hz", str(poll_hz), "--timeout-s", str(timeout_s), "--start-timeout-s", str(start_timeout_s)]
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    t0 = time.monotonic()
    while True:
        line = proc.stdout.readline()
        if line.strip() == "READY":
            return proc
        if line == "" and proc.poll() is not None:
            raise RuntimeError(f"subscriber exited before READY: {proc.stderr.read()[-2000:]}")
        if time.monotonic() - t0 > 180.0:
            proc.kill()
            raise RuntimeError("subscriber did not become ready within 180 s")


def finish_subscriber(proc: subprocess.Popen, timeout_s: float) -> dict:
    out, err = proc.communicate(timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"subscriber failed (exit {proc.returncode}): {err[-2000:]}")
    last = [ln for ln in out.splitlines() if ln.startswith("{")]
    return json.loads(last[-1]) if last else {}


def load_recording(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ---- modes ------------------------------------------------------------------------------------------------------------
def mode_record_bus(args) -> int:
    from ..runtime.vision_process import record_bus
    if not args.out:
        raise SystemExit("--record-bus needs --out FILE.npz")
    cfg = load_config("vision_process")["bus_check"]
    meta = record_bus(args.record_bus, args.out, poll_hz=float(args.poll_hz or cfg["live_poll_hz"]),
                      timeout_s=float(args.timeout_s or cfg["timeout_s"]), start_timeout_s=float(args.start_timeout_s),
                      on_ready=lambda: print("READY", flush=True))
    print(json.dumps(meta, default=str), flush=True)
    return 0


def mode_compare(args) -> int:
    from ..runtime.vision_process import compare_runs, load_log, write_json
    a, b = Path(args.compare[0]), Path(args.compare[1])
    res = compare_runs(load_log(a / "log.npz"), load_log(b / "log.npz"), labels=(a.name, b.name))
    res["label"] = "agreement of two replay runs on the same frames, each with its own closed crop loop (not accuracy)"
    out = write_json(a / f"compare_{a.name}_vs_{b.name}.json", res)
    brief = {k: res.get(k) for k in ("common_frames", "tracking_state_agreement", "published_status_agreement")}
    brief["valid_in_both_mm"] = res.get("point_distance_mm_valid_in_both", {}).get("all")
    brief["fresh_in_both_mm"] = res.get("point_distance_mm_fresh_in_both", {}).get("all")
    print(json.dumps(brief, indent=1, default=str))
    print("written:", out)
    return 0


def mode_bus_replay(args) -> int:
    from ..runtime.vision_process import analyse_bus_recording, load_log, replay_references_on_bus, write_json
    cfg = load_config("vision_process")
    run_dir = Path(args.bus_replay)
    log = load_log(run_dir / "log.npz")
    rate = float(args.rate_hz or cfg["bus_check"]["replay_rate_hz"])
    poll = float(args.poll_hz or cfg["bus_check"]["replay_poll_hz"])
    bus = args.bus if args.bus not in (None, "none") else f"g1t_vision_replay_{os.getpid()}"
    npz = run_dir / f"subscriber_replay_{int(rate)}hz_poll{int(poll)}hz.npz"
    python = _resolve_interpreter(args.subscriber_python, cfg)
    proc = start_subscriber(bus, npz, python=python, poll_hz=poll, timeout_s=float(cfg["bus_check"]["timeout_s"]))
    try:
        pub = replay_references_on_bus(log["packed_pub"], bus, rate_hz=rate)
    except BaseException:
        proc.kill()
        raise
    sub_meta = finish_subscriber(proc, timeout_s=120.0)
    res = analyse_bus_recording(pub["packed"], pub["done_s"], load_recording(npz), consumer_period_s=1.0 / poll)
    res.update(mode="replay of the run's published references", run=run_dir.name, bus=bus, publish_rate_hz=rate,
               poll_hz=poll, publisher_runtime=sys.version.split()[0], subscriber=sub_meta,
               late_publish_ticks=pub["late_ticks"])
    out = write_json(run_dir / f"bus_check_replay_{int(rate)}hz_poll{int(poll)}hz.json", res)
    _print_bus(res)
    print("written:", out)
    _cleanup_lock(bus)
    return 0 if res["verdict"] == "PASS" else 1


def _print_bus(res: dict) -> None:
    keys = ("verdict", "published_samples", "received_distinct_samples", "bit_exact_matches", "payload_mismatches",
            "unknown_stamps", "bus_errors", "received_in_publish_order", "no_read_before_publish", "missed_samples",
            "missed_explained_by_overwrite", "n_missed_unexplained", "missed_superseded_before_first_poll")
    brief = {k: res.get(k) for k in keys}
    brief["age_at_poll_ms"] = res.get("age_at_poll_ms")
    brief["first_observation_latency_ms"] = res.get("first_observation_latency_ms")
    print(json.dumps(brief, indent=1, default=str))


def _cleanup_lock(bus: str) -> None:
    """Remove this run's bus lock file (/dev/shm/<bus>.lock: the bus never unlinks it, by design) once its publisher
    is closed. Only a private bus name created by this tool is touched."""
    from ..bus.endpoint import is_udp_bus_spec
    if is_udp_bus_spec(bus) or "://" in str(bus):
        return
    from ..bus.shm_seqlock import inspect_segment, lock_path, segment_path
    try:
        if segment_path(bus).exists():
            return                                     # a segment still exists: leave everything alone
        lp = lock_path(bus)
        if lp.exists() and inspect_segment(bus).get("exists") is not True:
            lp.unlink()
    except (OSError, ValueError, KeyError):
        pass


def _make_source(args, cfg: dict):
    from ..runtime import sources as S
    if args.source == "mamma":
        dwh = tuple(args.decode_wh) if args.decode_wh else None
        return S.MammaVideoSource(decode_wh=dwh, scale=args.scale, start=args.start, max_frames=args.frames)
    if args.source == "mpi3dhp":
        from ..runtime.source_mpi3dhp import Mpi3dhpVideoSource
        dwh = tuple(args.decode_wh) if args.decode_wh else None
        return Mpi3dhpVideoSource(root=args.dir, cameras=args.cams, decode_wh=dwh, start=args.start,
                                  max_frames=args.frames)
    if args.source == "raw":
        if not args.dir:
            raise SystemExit("--source raw needs --dir RECORDING")
        stop = None if args.frames is None else args.start + int(args.frames)
        return S.RawRecordingSource(args.dir, calibration_asset=args.calibration, start=args.start, stop=stop)
    if args.source == "live":
        if os.environ.get("G1T_HARDWARE") != "1":
            print("--source live touches the cameras: set G1T_HARDWARE=1 (operator decision)", file=sys.stderr)
            raise SystemExit(2)
        if args.fps is not None:
            from ..camera_rig.capture import load_capture_config
            return S.LiveCameraSource(load_capture_config(fps=float(args.fps)))
        return S.LiveCameraSource()
    if args.source == "synthetic":
        n = int(args.frames) if args.frames else 90
        return S.SyntheticHumanSource(n)
    raise SystemExit("--source is required (mamma | mpi3dhp | raw | live | synthetic)")


def mode_run(args) -> int:
    from ..runtime import sources as S
    from ..runtime.vision_process import (VisionProcess, analyse_bus_recording, make_backend, render_run_video,
                                          write_json)
    from ..contracts.messages import REFERENCE_PACKED_SIZE
    cfg = load_config("vision_process")
    if args.no_validate:
        cfg["validate"] = False
    if args.policy:
        cfg["detection_policy"] = args.policy
    if args.filter_mode:
        cfg["filter_mode"] = args.filter_mode
    oe = {k: v for k, v in (("beta_s_per_m", args.one_euro_beta), ("min_cutoff_hz", args.one_euro_min_cutoff))
          if v is not None}
    if oe:
        cfg["one_euro_overrides"] = oe
    backend_kind = args.backend or cfg["backend"]
    if args.route:
        rkey = args.route
        if rkey in ("r1", "gmr_mhe"):
            cfg["retargeter"] = "gmr_mhe"
        elif rkey in ("r2", "lowlat"):
            scfg = cfg.setdefault("smpl_stream", {})
            scfg.update({"enabled": True, "smpl_only": True, "retargeter": "smpl_ik_v2",
                         "output_shape_mode": "neutral_beta"})
        elif rkey in ("r3", "smooth"):
            scfg = cfg.setdefault("smpl_stream", {})
            scfg.update({"enabled": True, "smpl_only": True, "retargeter": "smpl_ik_v2",
                         "output_shape_mode": "fitted_beta"})
        elif rkey in ("roban", "roban_s17"):
            rcfg = cfg.setdefault("roban_stream", {})
            rcfg.update({"enabled": True, "roban_only": True})
        else:
            cfg["retargeter"] = "gmr"
    if args.retargeter:
        cfg["retargeter"] = args.retargeter
    if args.compare_retargeter is not None:
        cfg["compare_retargeters"] = [r for r in args.compare_retargeter if r != cfg["retargeter"]]
    if args.smpl_stream or args.smpl_only or args.smpl_retargeter or args.smpl_shape:
        scfg = cfg.setdefault("smpl_stream", {})
        scfg["enabled"] = True
        if args.smpl_only:
            scfg["smpl_only"] = True
        if args.smpl_retargeter:
            scfg["retargeter"] = args.smpl_retargeter
        if args.smpl_shape:
            scfg["output_shape_mode"] = args.smpl_shape
    if args.roban_s17 or args.roban_only:
        rcfg = cfg.setdefault("roban_stream", {})
        rcfg["enabled"] = True
        if args.roban_only:
            rcfg["roban_only"] = True
    src = _make_source(args, cfg)
    bus = args.bus if args.bus is not None else ((cfg.get("bus") or {}).get("name") or "default")
    publisher = None if bus == "none" else bus
    roban_publisher = (
        bus if (bool((cfg.get("roban_stream") or {}).get("roban_only")) and args.bus not in (None, "default", "none"))
        else "default"
    )
    t0 = time.perf_counter()
    initial_prior, assoc = None, None
    if args.source == "synthetic":
        backend = S.SyntheticKeypointBackend(src.truth)
        backend_kind = "synthetic_2d"
    else:
        backend = make_backend(backend_kind, policy=cfg.get("detection_policy"), device=cfg.get("device"))
    t_backend = time.perf_counter() - t0
    if args.source == "mamma":
        target = (args.target[0], float(args.target[1]), float(args.target[2])) if args.target else None
        initial_prior, assoc = src.initial_target_prior(backend, target)
        print(f"initial target association: {assoc['combo']} median {assoc['median_reproj_px']:.2f} px over "
              f"{assoc['joints']} joints, prior {assoc['prior_tracking_state']} {assoc['prior_valid_points']}/27",
              flush=True)
    name = args.run_name or f"{src.name}_{backend_kind}_{cfg['retargeter']}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = output_dir(PKG, name)
    sub_proc, sub_npz = None, None
    if args.bus_check:
        from ..bus.endpoint import is_udp_bus_spec
        if publisher is None or publisher == "default" or is_udp_bus_spec(publisher):
            raise SystemExit("--bus-check needs an explicit private shared-memory --bus NAME")
        sub_npz = run_dir / "subscriber_live.npz"
        sub_proc = start_subscriber(publisher, sub_npz, python=_resolve_interpreter(args.subscriber_python, cfg),
                                    poll_hz=float(args.poll_hz or cfg["bus_check"]["live_poll_hz"]),
                                    timeout_s=float(cfg["bus_check"]["timeout_s"]))
    vp, live = None, None
    run_exc: Exception | None = None
    if args.live_preview:
        from ..runtime.live_preview import LivePreview
        live = LivePreview(args.live_preview, cfg["video"], title=name,
                           max_hz=float(args.live_preview_hz or cfg["video"].get("live_preview_hz", 10.0)))
    try:
        vp = VisionProcess(src, backend, publisher=publisher, cfg=cfg, initial_prior=initial_prior,
                           capture_video=args.video, live_preview=live, roban_publisher=roban_publisher)
        vp.init_s["backend_constructor_in_tool"] = t_backend
        print(f"run {name}: source {src.name}, backend {backend_kind}, retargeter {vp.retargeter_name} (compare "
              f"{vp.compare_names}), bus {publisher}, frames {getattr(src, 'n_frames', None)}"
              + (f", SMPL stream on bus {vp.smpl_bus_name}" if vp.smpl is not None else "")
              + (f", Roban S17 stream on bus {vp.roban_bus_name}" if vp.roban is not None else ""), flush=True)
        try:
            vp.run(args.frames)
        except KeyboardInterrupt:
            # console 停止 / Ctrl-C ends a live run normally: the frames so far are summarised and written (before
            # 2026-11-15 every live run died here without log.npz, so no live run could be inspected afterwards)
            # a second 停止 click arrived 1 s later on 2026-11-16 00:30 and killed the writer mid-file (log.npz with 6
            # of ~50 arrays, no summary): further SIGINTs are ignored until the outputs are written
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            print("[run_vision] stopped by operator (SIGINT): writing the run log "
                  "[提示] 正在写入运行记录，请等待程序自行退出（再按停止也不会中断写入）", flush=True)
        except Exception as exc:
            # Camera dropout / runtime failure (e.g. "no camera bundle for 5.0 s"): still flush partial log.npz &
            # summary.json whenever frames were already captured, then re-raise so the exit status stays non-zero.
            if vp.n_frames > 0:
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                run_exc = exc
                print(f"[run_vision] runtime error after {vp.n_frames} frames ({type(exc).__name__}: {exc}): "
                      "writing partial run log before exiting", file=sys.stderr, flush=True)
            else:
                raise
    except BaseException:
        if live is not None:
            live.close()
        if sub_proc is not None:
            sub_proc.kill()
        if vp is not None:
            vp.close()
        else:
            src.close()
        if args.source == "live" and hasattr(src, "stats"):
            try:
                print(f"[run_vision] live capture stats: {json.dumps(src.stats(), default=str)}",
                      file=sys.stderr, flush=True)
            except Exception:
                pass
        raise
    vp.close()
    summary = vp.summary()
    summary["argv"] = list(sys.argv)
    if run_exc is not None:
        summary["runtime_error"] = {"type": type(run_exc).__name__, "message": str(run_exc)}
    if live is not None:
        live.close()
        summary["live_preview"] = live.stats()
    summary["initial_target_association"] = assoc
    summary["run_name"] = name
    if args.video and run_exc is None:
        model = getattr(vp.retargeter, "model", None)
        info = render_run_video(vp.log_arrays(), vp.video_tiles, run_dir / "video.mp4", model=model,
                                fps=float(src.fps), vcfg=cfg["video"],
                                run_label=f"{src.name} {backend_kind} {vp.retargeter_name}")
        summary["video"] = info
        print(f"video: {info['path']} ({info['frames']} frames)", flush=True)
    if sub_proc is not None:
        if run_exc is not None:
            sub_proc.kill()
        else:
            sub_meta = finish_subscriber(sub_proc, timeout_s=120.0)
            log = vp.log_arrays()
            packed = log["packed_pub"]
            done = log["t_host_done_s"]
            if vp.close_hold is not None:
                packed = np.vstack([packed, np.asarray(vp.close_hold["packed"]).reshape(1, REFERENCE_PACKED_SIZE)])
                done = np.append(done, vp.close_hold["t_host_done_s"])
            res = analyse_bus_recording(packed, done, load_recording(sub_npz))
            res.update(mode="live: the vision process published while a robot-runtime subscriber polled", bus=publisher,
                       subscriber=sub_meta, publisher_runtime=sys.version.split()[0])
            write_json(run_dir / "bus_check_live.json", res)
            summary["bus_check_live"] = {k: res[k] for k in ("verdict", "published_samples", "received_distinct_samples",
                                                              "missed_samples", "n_missed_unexplained", "bus_errors",
                                                              "age_at_poll_ms", "first_observation_latency_ms")}
            _print_bus(res)
    vp.write_outputs(run_dir, summary)
    if publisher not in (None, "default"):
        _cleanup_lock(publisher)
    _print_summary(summary)
    print("written:", run_dir)
    if run_exc is not None:
        if args.source == "live" and hasattr(src, "stats"):
            try:
                print(f"[run_vision] live capture stats: {json.dumps(src.stats(), default=str)}",
                      file=sys.stderr, flush=True)
            except Exception:
                pass
        raise run_exc
    return 0


def _print_summary(s: dict) -> None:
    st = s.get("stage_ms", {})
    rts = s.get("retargeters") or {}
    brief = {"frames": s.get("n_frames"), "retargeter": s.get("retargeter"),
             "jitter_all_joints_rad": {n: (rts.get(n, {}).get("jitter") or {}).get("all_joints") for n in
                                       [rts.get("main_published")] + list(rts.get("compare_never_published", []))
                                       if n},
             "joint_jumps": {n: rts.get(n, {}).get("joint_jumps") for n in
                             [rts.get("main_published")] + list(rts.get("compare_never_published", [])) if n},
             "tracking_state": {k: round(v["fraction"], 3) for k, v in s.get("tracking_state", {}).items()},
             "retarget_status": {k: round(v["fraction"], 3) for k, v in s.get("retarget_status", {}).items()},
             "published_status": {k: round(v["fraction"], 3) for k, v in s.get("published_status", {}).items()},
             "stage_p50_p99_max_ms": {k: [round(st[k][q], 2) for q in ("p50", "p99", "max")] for k in
                                      ("2d", "triangulation", "filter", "gate", "retarget", "publish",
                                       "perception_retarget", "total") if k in st},
             "calibration_retargeter": (s.get("calibration") or {}).get("retargeter", {}).get("first_completion"),
             "calibration_gate": (s.get("calibration") or {}).get("perception_gate", {}).get("first_completion"),
             "lost_published_tracking_frames": s.get("lost_published_tracking_frames")}
    if s.get("roban_stream"):
        rs = s["roban_stream"]
        pts = rs.get("published_tracking_share")
        brief["roban_stream"] = {
            "published_tracking_share": round(float(pts), 3) if isinstance(pts, (int, float)) and np.isfinite(pts) else pts,
            "joint_jumps_deg": rs.get("joint_jumps_deg"),
            "held_shares_on_tracking": rs.get("held_shares_on_tracking"),
        }
    print(json.dumps(brief, indent=1, default=str))


def avoid_robot_cpus(robot_cpus, *, task_dir: Path = Path("/proc/self/task")) -> list[int] | None:
    """Move every thread of this process off `robot_cpus` (the 500 Hz robot runner's dedicated cores).

    Input: CPU ids reserved for Process 2. Output: sorted allowed CPU list, or None when nothing was changed
    (no sched_setaffinity, empty reservation, or the reservation would leave no CPU). Threads already running
    (e.g. BLAS/ORT pools created at import) are moved too, later threads inherit the mask. 2026-11-16: the
    g1_imitation stream did this; the g1_teleop port had lost it and the vision threads could run on the robot
    cores (real SONIC runs: LowState age up to 22 ms -> lowstate_stale)."""
    if not robot_cpus or not hasattr(os, "sched_setaffinity"):
        return None
    allowed = set(os.sched_getaffinity(0)) - {int(c) for c in robot_cpus}
    if not allowed:
        return None
    tids = [0]
    try:
        tids = [int(t.name) for t in task_dir.iterdir()]
    except OSError:
        pass
    for tid in tids:
        try:
            os.sched_setaffinity(tid, allowed)
        except OSError:
            pass
    return sorted(os.sched_getaffinity(0))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    publishes = not args.record_bus and not args.compare and str(args.bus).lower() != "none"
    if publishes and not args.no_cpu_isolation:
        robot_cpus = load_config("wbc_controller")["rates"].get("cpu_affinity")
        applied = avoid_robot_cpus(robot_cpus)
        if applied is not None:
            print(f"[run_vision] CPU isolation: avoiding robot runner cores {list(robot_cpus)}; "
                  f"allowed {applied}", flush=True)
    if args.record_bus:
        return mode_record_bus(args)
    if args.compare:
        return mode_compare(args)
    if args.bus_replay:
        return mode_bus_replay(args)
    return mode_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
