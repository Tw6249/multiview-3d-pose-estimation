"""TWIST TorchScript checkpoint -> ONNX, with a TorchScript / onnxruntime agreement check (重构方案 §5.1, package twist).

Input    manifest asset twist_general_tracker_pt (configs/assets_twist.json): YanjieZe/TWIST@42d8c134
         assets/twist_general_motion_tracker.pt. Its zip layout is inspected first; only a TorchScript archive
         (code/ + constants.pkl) is loaded, with torch.jit.load. A pickle checkpoint is refused (torch.load of pickles
         from a third-party repository would execute arbitrary code).
Output   outputs/g1_teleop/twist/models/ (generated, git-ignored):
           twist_general_motion_tracker.onnx  opset 17, input "obs" (batch, 1155) float32 -> "actions" (batch, 23) float32
           twist_onnx_golden_io.npz           test vectors: inputs and TorchScript outputs (tests/test_twist_onnx.py)
           twist_normalizer.npz               the archive's observation normaliser (mean, std, count), analysis only
           structured_obs.npz                 observations built by the g1_teleop adapter, used for verification
           export_report.json                 versions, sha256s, agreement statistics, near-constant inputs
         With --write-manifest the onnx / golden sha256s are written into configs/assets_twist.json.
Units, frames, time base: the network maps the TWIST observation (wbc_deploy/policies/twist.py) to raw actions
  (dimensionless; joint target = default + 0.5 clip(raw, -10, 10) rad). It is a pure function (no time base).
Failure behaviour: exit code 2 if the checkpoint hash differs from the manifest, the archive is not TorchScript, the ONNX
  checker fails, an output is non-finite, or max |TorchScript - ORT| >= tolerance (1e-5) on any verification input;
  exit code 3 if the export venv is missing (run setup-env).
Verification set: >= 1000 random in-distribution inputs (mean + std * z, z ~ N(0, 1) clipped at +-4, i.e. in the
  normaliser's own coordinates), the adapter-built structured observations (default stand from a zero history, smooth
  random joint / IMU / reference trajectories with rolled histories and stub actions), zeros, ones (the trace input),
  the normaliser mean; every input at batch 1 (deployment shape) and the random set again at batch 2 / 7 / 64.
Process isolation: the torch part runs in the uv venv outputs/g1_teleop/envs/torch_export (Python 3.11, CPU torch) as
  `python -I <this file> --worker ...` with cwd = the output directory and a minimal environment (no PYTHONPATH), so
  nothing from the clone or from g1_teleop is importable there. The orchestrator part runs in the vision or robot runtime.
Usage (repository root):
  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.twist_export_onnx setup-env
  outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.twist_export_onnx export [--n-random 2000] [--write-manifest]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ONNX_NAME = "twist_general_motion_tracker.onnx"
GOLDEN_NAME = "twist_onnx_golden_io.npz"
NORMALIZER_NAME = "twist_normalizer.npz"
STRUCTURED_NAME = "structured_obs.npz"
REPORT_NAME = "export_report.json"
EXIT_FAIL = 2
EXIT_NO_ENV = 3


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def archive_kind(path: Path) -> str:
    """'torchscript' | 'pickle' | 'not_zip' | 'unknown' from the zip member names only (nothing is unpickled)."""
    if not zipfile.is_zipfile(path):
        return "not_zip"
    names = zipfile.ZipFile(path).namelist()
    has_code = any("/code/" in n or n.startswith("code/") for n in names)
    has_consts = any(n.endswith("constants.pkl") for n in names)
    has_data = any(n.endswith("data.pkl") for n in names)
    if has_code and has_consts:
        return "torchscript"
    if has_data:
        return "pickle"
    return "unknown"


# ======================================================================================================================
# worker: runs inside the torch export venv with `python -I`; stdlib + numpy + torch + onnx + onnxruntime only
# ======================================================================================================================
def _describe_index(i: int, single: int = 105, n_act: int = 23) -> str:
    slot, j = divmod(i, single)
    where = "current" if slot == 0 else f"history[{slot - 1}]"
    m = 8 + n_act
    if j < 1:
        term = "ref_root_height"
    elif j < 4:
        term = ("ref_roll", "ref_pitch", "ref_yaw")[j - 1]
    elif j < 7:
        term = f"ref_root_lin_vel_root[{j - 4}]"
    elif j < 8:
        term = "ref_root_yaw_rate"
    elif j < m:
        term = f"ref_joint_pos[{j - 8}]"
    elif j < m + 3:
        term = f"base_ang_vel[{j - m}]"
    elif j < m + 5:
        term = ("base_roll", "base_pitch")[j - m - 3]
    elif j < m + 5 + n_act:
        term = f"dof_pos_minus_default[{j - m - 5}]"
    elif j < m + 5 + 2 * n_act:
        term = f"dof_vel[{j - m - 5 - n_act}]"
    else:
        term = f"last_action[{j - m - 5 - 2 * n_act}]"
    return f"{where}:{term}"


def _worker(argv: list[str]) -> int:
    import platform

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    ap = argparse.ArgumentParser(prog="twist_export_onnx --worker")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt-sha256", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--structured", default=None)
    ap.add_argument("--n-random", type=int, default=2000)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=20261111)
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"tool": "g1_teleop/tools/twist_export_onnx.py", "ok": False, "failures": []}

    def fail(msg: str) -> int:
        report["failures"].append(msg)
        (out / REPORT_NAME).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[twist-export] FAIL: {msg}", file=sys.stderr)
        return EXIT_FAIL

    ckpt = Path(args.ckpt)
    digest = _sha256(ckpt)
    report["checkpoint"] = {"path_name": ckpt.name, "sha256": digest, "bytes": ckpt.stat().st_size}
    if digest != args.ckpt_sha256:
        return fail(f"checkpoint sha256 {digest} != manifest {args.ckpt_sha256}")
    kind = archive_kind(ckpt)
    report["checkpoint"]["format"] = kind
    if kind != "torchscript":
        return fail(f"checkpoint is not a TorchScript archive ({kind}); refusing to unpickle it")

    torch.set_num_threads(1)
    model = torch.jit.load(str(ckpt), map_location="cpu")
    model.eval()
    report["versions"] = {"python": platform.python_version(), "torch": torch.__version__, "onnx": onnx.__version__,
                          "onnxruntime": ort.__version__, "numpy": np.__version__}

    # ---- normaliser (part of the TorchScript graph; copied out for analysis) ---------------------------------------
    norm = model.normalizer
    mean = norm._mean.detach().cpu().numpy()
    std = norm._std.detach().cpu().numpy()
    count = norm._count.detach().cpu().numpy()
    consts: dict = {}
    try:
        _code, const_map = model.code_with_constants
        for k, v in const_map.const_mapping.items():
            consts[k] = float(v) if hasattr(v, "numel") and v.numel() == 1 else repr(v)
    except Exception as e:   # informational only
        consts = {"error": repr(e)}
    obs_dim = int(mean.shape[-1])
    report["normalizer"] = {"obs_dim": obs_dim, "count": count.tolist(), "constants": consts,
                            "std_min": float(std.min()), "std_max": float(std.max())}
    np.savez(out / NORMALIZER_NAME, mean=mean, std=std, count=count)
    small = np.flatnonzero(std < 1e-3)
    report["normalizer"]["near_constant_inputs"] = {
        "threshold_std": 1e-3, "count": int(small.size),
        "current_frame": [f"{i}:{_describe_index(int(i))} mean={float(mean[i]):.4g} std={float(std[i]):.3g}"
                          for i in small if i < 105]}
    report["normalizer"]["current_frame_stats"] = {
        _describe_index(i): {"mean": float(mean[i]), "std": float(std[i])} for i in list(range(0, 8)) + [31, 34, 35]}

    # ---- reference forward pass, export --------------------------------------------------------------------------
    example = torch.from_numpy(mean.astype(np.float32))[None, :]
    with torch.no_grad():
        y0 = model(example)
    n_act = int(y0.shape[-1])
    report["io"] = {"obs_dim": obs_dim, "action_dim": n_act, "input_name": "obs", "output_name": "actions"}
    onnx_path = out / ONNX_NAME
    t0 = time.perf_counter()
    torch.onnx.export(model, (example,), str(onnx_path), input_names=["obs"], output_names=["actions"],
                      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}}, opset_version=args.opset,
                      do_constant_folding=True)
    report["export_s"] = time.perf_counter() - t0
    proto = onnx.load(str(onnx_path))
    try:
        onnx.checker.check_model(proto)
    except Exception as e:
        return fail(f"onnx checker: {e!r}")
    report["onnx"] = {"file": ONNX_NAME, "sha256": _sha256(onnx_path), "bytes": onnx_path.stat().st_size,
                      "ir_version": int(proto.ir_version),
                      "opset": {imp.domain or "ai.onnx": int(imp.version) for imp in proto.opset_import},
                      "ops": sorted({n.op_type for n in proto.graph.node}),
                      "inputs": [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
                                 for i in proto.graph.input],
                      "outputs": [(o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim])
                                  for o in proto.graph.output]}

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    def run_torch(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))).numpy()

    def run_ort(x: np.ndarray) -> np.ndarray:
        return sess.run(["actions"], {"obs": np.ascontiguousarray(x, dtype=np.float32)})[0]

    # ---- verification inputs --------------------------------------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    z = np.clip(rng.standard_normal((args.n_random, obs_dim)), -4.0, 4.0)
    sets: dict[str, np.ndarray] = {"random_in_distribution": (mean[None, :] + std[None, :] * z).astype(np.float32)}
    if args.structured:
        sets["structured_adapter"] = np.load(args.structured)["obs"].astype(np.float32)
    sets["special"] = np.stack([np.zeros(obs_dim), np.ones(obs_dim), mean]).astype(np.float32)

    stats: dict = {}
    outputs_torch: dict[str, np.ndarray] = {}
    overall_max = 0.0
    all_finite = True
    for label, xs in sets.items():
        if xs.ndim != 2 or xs.shape[1] != obs_dim:
            return fail(f"{label}: inputs have shape {xs.shape}")
        yt = np.concatenate([run_torch(xs[i:i + 1]) for i in range(xs.shape[0])])
        yo = np.concatenate([run_ort(xs[i:i + 1]) for i in range(xs.shape[0])])
        finite = bool(np.all(np.isfinite(yt)) and np.all(np.isfinite(yo)))
        all_finite &= finite
        d = np.abs(yt.astype(np.float64) - yo.astype(np.float64))
        rel = d / np.maximum(1.0, np.abs(yt.astype(np.float64)))
        stats[label] = {"n": int(xs.shape[0]), "batch": 1, "finite": finite, "max_abs_diff": float(d.max()),
                        "p99_abs_diff": float(np.percentile(d, 99)), "max_rel_diff": float(rel.max()),
                        "max_abs_output": float(np.abs(yt).max())}
        overall_max = max(overall_max, float(d.max()))
        outputs_torch[label] = yt
    xr = sets["random_in_distribution"]
    for b in (2, 7, 64):
        nb = (xr.shape[0] // b) * b
        yt_b = np.concatenate([run_torch(xr[i:i + b]) for i in range(0, nb, b)])
        yo_b = np.concatenate([run_ort(xr[i:i + b]) for i in range(0, nb, b)])
        d = np.abs(yt_b.astype(np.float64) - yo_b.astype(np.float64))
        d_single = np.abs(yt_b.astype(np.float64) - outputs_torch["random_in_distribution"][:nb].astype(np.float64))
        stats[f"random_batch{b}"] = {"n": int(nb), "batch": b, "max_abs_diff": float(d.max()),
                                     "torch_batched_vs_single_max_abs": float(d_single.max())}
        overall_max = max(overall_max, float(d.max()))
        all_finite &= bool(np.all(np.isfinite(yt_b)) and np.all(np.isfinite(yo_b)))
    report["agreement"] = {"tolerance_max_abs": args.tol, "max_abs_diff": overall_max, "sets": stats,
                           "n_inputs_batch1": int(sum(v.shape[0] for v in sets.values()))}

    # ---- latency (informational; machine shared with other jobs) ---------------------------------------------------
    x1 = xr[:1]
    for _ in range(50):
        run_ort(x1)
    lat = []
    for i in range(1000):
        t1 = time.perf_counter()
        run_ort(xr[i % xr.shape[0]:i % xr.shape[0] + 1])
        lat.append((time.perf_counter() - t1) * 1e3)
    lat_a = np.array(lat)
    report["ort_latency_ms_batch1"] = {"n": int(lat_a.size), "p50": float(np.percentile(lat_a, 50)),
                                       "p99": float(np.percentile(lat_a, 99)), "max": float(lat_a.max()),
                                       "conditions": "1 intra-op thread, CPUExecutionProvider, torch export venv, "
                                                     "shared machine"}

    # ---- golden test vectors -------------------------------------------------------------------------------------
    pick = []
    labels = []
    for label, n_take in (("special", 3), ("structured_adapter", 32), ("random_in_distribution", 29)):
        if label not in sets:
            continue
        idx = np.linspace(0, sets[label].shape[0] - 1, num=min(n_take, sets[label].shape[0])).round().astype(int)
        pick.append((label, np.unique(idx)))
    g_obs = np.concatenate([sets[lab][ix] for lab, ix in pick]).astype(np.float32)
    g_act = np.concatenate([outputs_torch[lab][ix] for lab, ix in pick]).astype(np.float32)
    for lab, ix in pick:
        labels += [f"{lab}[{int(i)}]" for i in ix]
    np.savez(out / GOLDEN_NAME, obs=g_obs, actions_torch=g_act, labels=np.array(labels))
    report["golden"] = {"file": GOLDEN_NAME, "sha256": _sha256(out / GOLDEN_NAME), "n": int(g_obs.shape[0])}

    report["ok"] = bool(all_finite and overall_max < args.tol)
    if not all_finite:
        report["failures"].append("non-finite output")
    if overall_max >= args.tol:
        report["failures"].append(f"max |torch - ort| = {overall_max:.3g} >= {args.tol:g}")
    report["wall_s"] = time.perf_counter() - t_start
    (out / REPORT_NAME).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "max_abs_diff": overall_max, "onnx_sha256": report["onnx"]["sha256"],
                      "golden_sha256": report["golden"]["sha256"]}))
    return 0 if report["ok"] else EXIT_FAIL


# ======================================================================================================================
# orchestrator: runs in the vision or robot runtime (g1_teleop importable)
# ======================================================================================================================
def _venv_dir() -> Path:
    from ..assets import OUTPUT_ROOT
    return Path(os.environ.get("G1_TELEOP_OUTPUT_ROOT", OUTPUT_ROOT)) / "envs" / "torch_export"


def _run(cmd: list[str], **kw) -> None:
    print("[twist-export] $ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def setup_env(uv: str | None = None, recreate: bool = False) -> Path:
    """Create the isolated export venv with uv (Python 3.11, CPU torch, numpy, onnx, onnxruntime) and freeze it."""
    from ..config import load_config

    env_cfg = load_config("wbc_twist")["export_env"]
    uv_bin = uv or shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    venv = _venv_dir()
    py = venv / "bin" / "python"
    if py.exists() and not recreate:
        print(f"[twist-export] venv exists: {venv}")
    else:
        venv.parent.mkdir(parents=True, exist_ok=True)
        _run([uv_bin, "venv", "--clear", "--python", env_cfg["python_request"], str(venv)])
    _run([uv_bin, "pip", "install", "--python", str(py), "--index-url", env_cfg["package_index_url"],
          *env_cfg["packages"]])
    _run([uv_bin, "pip", "install", "--python", str(py), "--index-url", env_cfg["torch_index_url"],
          env_cfg["torch_requirement"]])
    freeze = subprocess.run([uv_bin, "pip", "freeze", "--python", str(py)], check=True, capture_output=True, text=True)
    (venv.parent / "torch_export.freeze.txt").write_text(freeze.stdout, encoding="utf-8")
    print(freeze.stdout)
    return py


def structured_observations(seed: int = 7, n_sequences: int = 20, steps_per_sequence: int = 30) -> tuple:
    """Observations produced by TwistPolicy itself (stub network) over physically plausible synthetic sequences:
    the default stand from a zero history, then smooth random joint / IMU / reference trajectories."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from ..contracts.conventions import quat_wxyz_from_rotation
    from ..contracts.messages import RobotReference, RobotState
    from ..wbc_deploy.policies.twist import TwistPolicy, default_reference

    rng = np.random.default_rng(seed)
    zero_stub = lambda obs: np.zeros((1, 23), dtype=np.float32)       # noqa: E731
    pol = TwistPolicy(infer=zero_stub)
    spec = pol.spec
    obs_list, labels = [], []
    ref0 = default_reference()
    st0 = RobotState(t_rx_s=0.0, q=pol.default_q.copy(), dq=np.zeros(29), quat_wxyz=np.array([1.0, 0, 0, 0]),
                     gyro_body=np.zeros(3))
    for k in range(20):
        obs_list.append(pol.observation(st0, ref0))
        labels.append(f"default_stand[{k}]")
        pol.step(st0, ref0)
    lo, hi = spec.lower + 0.05, spec.upper - 0.05
    for s in range(n_sequences):
        act_scale = float(rng.uniform(0.05, 1.5))
        pol = TwistPolicy(infer=lambda obs, a=act_scale: rng.normal(0.0, a, size=(1, 23)).astype(np.float32))
        amp_q = rng.uniform(0.0, 0.35, 29)
        w_q = rng.uniform(0.5, 6.0, 29)
        ph_q = rng.uniform(0, 2 * np.pi, 29)
        base_ref_q = np.clip(pol.default_q + rng.normal(0, 0.3, 29), lo, hi)
        yaw0 = float(rng.uniform(-np.pi, np.pi))
        tilt_amp = rng.uniform(0.0, 0.2, 2)
        h_ref = float(rng.uniform(0.45, 0.85))
        v_ref = rng.uniform(-1.0, 1.0, 3) * np.array([1.0, 1.0, 0.3])
        for k in range(steps_per_sequence):
            t = 0.02 * k
            q = np.clip(pol.default_q + amp_q * np.sin(w_q * t + ph_q), lo, hi)
            dq = amp_q * w_q * np.cos(w_q * t + ph_q)
            rp = tilt_amp * np.sin(np.array([1.3, 0.9]) * t)
            quat = quat_wxyz_from_rotation(Rotation.from_euler("ZYX", [yaw0 + 0.3 * t, rp[1], rp[0]]))
            gyro = np.concatenate([tilt_amp * np.array([1.3, 0.9]) * np.cos(np.array([1.3, 0.9]) * t), [0.3]])
            st = RobotState(t_rx_s=t, q=q, dq=dq, quat_wxyz=quat, gyro_body=gyro)
            ref_q = np.clip(base_ref_q + 0.5 * amp_q * np.sin(w_q * t), lo, hi)
            ref_quat = quat_wxyz_from_rotation(Rotation.from_euler("ZYX", [yaw0 + 0.2 * t, 0.5 * rp[1], 0.5 * rp[0]]))
            ref = RobotReference(seq=k, t_capture_s=t, t_host_publish_s=float("nan"),
                                 root_pos_m=np.array([0.1 * t, 0.0, h_ref + 0.05 * np.sin(2 * t)]),
                                 root_quat_wxyz=ref_quat, joint_pos_rad=ref_q, root_lin_vel_m_s=v_ref,
                                 root_ang_vel_rad_s=np.array([0.0, 0.0, 0.2]), joint_vel_rad_s=np.zeros(29),
                                 status="tracking", source="synthetic")
            obs_list.append(pol.observation(st, ref))
            labels.append(f"sequence{s}[{k}]")
            pol.step(st, ref)
    return np.stack(obs_list).astype(np.float32), np.array(labels)


def _write_manifest(report: dict, out: Path) -> Path:
    from ..assets import load_manifest
    from ..config import CONFIG_DIR, REPO_ROOT

    frag = CONFIG_DIR / "assets_twist.json"
    data = json.loads(frag.read_text(encoding="utf-8"))
    rel = out.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    v = report["versions"]
    data["assets"]["twist_general_tracker_onnx"] = {
        "path": f"{rel}/{ONNX_NAME}", "sha256": report["onnx"]["sha256"], "kind": "file",
        "provenance": (f"exported by g1_teleop/tools/twist_export_onnx.py from twist_general_tracker_pt with torch "
                       f"{v['torch']}, onnx {v['onnx']}, opset {report['onnx']['opset'].get('ai.onnx')}; "
                       f"max |TorchScript - onnxruntime {v['onnxruntime']}| = {report['agreement']['max_abs_diff']:.3g} "
                       f"over {report['agreement']['n_inputs_batch1']} batch-1 inputs"),
        "license": "MIT (TWIST repository LICENSE)"}
    data["assets"]["twist_onnx_golden_io"] = {
        "path": f"{rel}/{GOLDEN_NAME}", "sha256": report["golden"]["sha256"], "kind": "file",
        "provenance": f"{report['golden']['n']} inputs with their TorchScript outputs (torch {v['torch']}), written by "
                      "twist_export_onnx.py together with twist_general_tracker_onnx",
        "license": "MIT (derived from the TWIST checkpoint)"}
    frag.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    load_manifest.cache_clear()
    return frag


def export(n_random: int = 2000, write_manifest: bool = False, tol: float | None = None) -> int:
    import numpy as np

    from ..assets import asset_entry, asset_path, output_dir
    from ..config import load_config

    cfg = load_config("wbc_twist")
    env_cfg = cfg["export_env"]
    if n_random < int(env_cfg["n_random_min"]):
        raise ValueError(f"n_random must be >= {env_cfg['n_random_min']}")
    tol = float(env_cfg["tolerance_max_abs"]) if tol is None else float(tol)
    ckpt = asset_path(cfg["assets"]["checkpoint"])                 # sha256-checked against the manifest
    ckpt_sha = asset_entry(cfg["assets"]["checkpoint"])["sha256"]
    out = output_dir("twist", "models")
    py = _venv_dir() / "bin" / "python"
    if not py.exists():
        print(f"[twist-export] export venv missing ({py}); run: python -m g1_teleop.tools.twist_export_onnx setup-env",
              file=sys.stderr)
        return EXIT_NO_ENV
    obs, labels = structured_observations()
    np.savez(out / STRUCTURED_NAME, obs=obs, labels=labels)
    cmd = [str(py), "-I", str(Path(__file__).resolve()), "--worker", "--ckpt", str(ckpt), "--ckpt-sha256", ckpt_sha,
           "--out", str(out), "--structured", str(out / STRUCTURED_NAME), "--n-random", str(n_random),
           "--opset", str(int(cfg["network"]["onnx_opset"])), "--tol", repr(tol)]
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", str(out)),
           "LANG": "C.UTF-8", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    print("[twist-export] $ " + " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=str(out), env=env).returncode
    report = json.loads((out / REPORT_NAME).read_text(encoding="utf-8"))
    if rc != 0 or not report.get("ok"):
        print(f"[twist-export] worker failed (rc={rc}): {report.get('failures')}", file=sys.stderr)
        return EXIT_FAIL
    print(json.dumps({"onnx": report["onnx"], "agreement_max_abs": report["agreement"]["max_abs_diff"],
                      "golden": report["golden"], "versions": report["versions"]}, indent=2))
    if write_manifest:
        print(f"[twist-export] manifest updated: {_write_manifest(report, out)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--worker" in argv:
        return _worker(argv)
    ap = argparse.ArgumentParser(prog="python -m g1_teleop.tools.twist_export_onnx", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup-env", help="create outputs/g1_teleop/envs/torch_export with uv")
    s.add_argument("--uv", default=None)
    s.add_argument("--recreate", action="store_true")
    e = sub.add_parser("export", help="export ONNX and verify against TorchScript")
    e.add_argument("--n-random", type=int, default=2000)
    e.add_argument("--write-manifest", action="store_true", help="write the sha256s into configs/assets_twist.json")
    a = ap.parse_args(argv)
    if a.cmd == "setup-env":
        setup_env(a.uv, a.recreate)
        return 0
    return export(a.n_random, a.write_manifest)


if __name__ == "__main__":
    sys.exit(main())
