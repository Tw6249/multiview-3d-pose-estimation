"""Offline feasibility of the pose-alignment gate on recorded references. New in g1_teleop; no g1_imitation source.

Question: with the 重构方案 §5.3 default (max |q_ref - q_meas| < 0.25 rad on all 29 joints, held 1.0 s), how often
would the operator references recorded on 2026-11-11 let the operator engage, and which joints block it?
Input   replay reference assets (g1_teleop.eval.datasets.load_replay_refs: per segment t (N,) s vision time and q36
        (N, 36) = [root xyz, root wxyz, 29 joints SDK order]); configs/wbc_controller.json (pose_alignment default,
        alignment_feasibility alternatives and context stances, reference_conditioning, loss_fallback,
        watchdog.reference_stale_ms); the robot spec default_stance (= the controller stance).
Method  per segment a tick grid at alignment_feasibility.tick_hz (50 Hz policy ticks) from the first to the last
        sample; zero-order hold of the newest sample with t_i <= tick (what the bus delivers); a tick is fresh when
        that sample is at most reference_stale_ms old. Conditioning "raw": the held sample joints, trackable = fresh.
        Conditioning "controller": the controller's ReferenceConditioner (control "policy": EMA 0.06 s) and
        LossFallback, trackable = fresh and fallback "tracking" (what G1Controller feeds its gate). The measured robot
        joints are ASSUMED equal to the stance (q_meas = stance): the real robot under a policy stands with its own
        error, which is not modelled. The gate rule is wbc_deploy.alignment.evaluate_series (tested equal to the
        controller's PoseAlignmentGate).
Output  JSON (default outputs/g1_teleop/wbc_core/alignment_feasibility.json) and a printed table. Per asset x
        conditioning x stance x alternative: pass_fraction = share of ticks with a full hold window at which the gate
        reports passed ("fraction of 1 s windows that would pass"); condition_fraction (instantaneous); per-joint
        blocking fractions (any blocker / sole blocker, over trackable ticks); first pass time per segment;
        percentiles of the worst included deviation. Per asset x conditioning x stance: per-group-only pass
        fractions at the default threshold and per-joint signed deviation percentiles (q_ref - q_meas).
        Stance "diag_segment_median" is a NON-CAUSAL diagnostic, not a controller option: q_meas = the segment's
        median reference, i.e. the constant offset between the retargeted standing pose and the stance removed.
Units   rad, s; joint space. Time base: the recordings' vision time (PTP-derived s), used for spacing and ages only.
Failure behaviour: a missing asset exits with code 2 and the reason; a wrong sha256 raises AssetHashMismatch.
Verification: g1_teleop/tests/test_wbc_core_feasibility.py (synthetic segments with known answers; a run on the
        recorded assets when present). Offline replay of recorded references: no robot, no policy, no physics.

Usage: python -m g1_teleop.tools.alignment_feasibility [--assets A ...] [--conditioning raw controller]
       [--stances controller g1_imitation_common_default_q] [--out PATH] [--quiet]
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

from ..assets import AssetMissing, asset_entry, output_dir
from ..config import load_config
from ..contracts.robot_spec import RobotSpec, load_robot_spec
from ..wbc_deploy.alignment import AlignmentConfig, evaluate_series
from ..wbc_deploy.reference_guard import LossFallback, ReferenceConditioner

CONDITIONINGS = ("raw", "controller")
DIAG_SEGMENT_MEDIAN = "diag_segment_median"


def merged_alignment(base: dict, overrides: dict) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in base.items()}
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = list(v) if isinstance(v, list) else v
    return out


def tick_series(t: np.ndarray, q36: np.ndarray, *, tick_hz: float, stale_s: float, conditioning: str,
                cfg: dict, stance: np.ndarray, stance_height_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ticks (K,), q_ref joints (K, 29), trackable (K,)) of one segment as the controller's gate would see them."""
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0.0):
        raise ValueError("segment times must be 1-D, strictly increasing, at least 2 samples")
    ticks = t[0] + np.arange(int(math.floor((t[-1] - t[0]) * tick_hz + 1e-9)) + 1) / tick_hz
    idx = np.searchsorted(t, ticks, side="right") - 1
    fresh = (ticks - t[idx]) <= stale_s + 1e-12
    if conditioning == "raw":
        return ticks, np.asarray(q36, np.float64)[idx, 7:], fresh
    if conditioning != "controller":
        raise ValueError(f"conditioning {conditioning!r} not in {CONDITIONINGS}")
    conditioner = ReferenceConditioner.from_config(cfg.get("reference_conditioning", {}), "policy")
    fallback = LossFallback(cfg["loss_fallback"], stance, stance_height_m)
    stance36 = np.r_[0.0, 0.0, stance_height_m, 1.0, 0.0, 0.0, 0.0, stance]
    dq0 = np.zeros(6 + stance.size)
    out = np.empty((ticks.size, stance.size))
    trk = np.zeros(ticks.size, dtype=bool)
    for k, tk in enumerate(ticks):
        valid = bool(fresh[k])
        if valid:
            q_in = np.array(q36[idx[k]], dtype=np.float64)
            q_in[3:7] /= np.linalg.norm(q_in[3:7])
        else:
            q_in = stance36
        q_in = conditioner.apply(q_in, float(t[idx[k]]) if valid else float(tk), float(tk), valid)
        q_live, _, status = fallback.step(q_in, dq0, float(tk), valid)
        out[k] = q_live[7:]
        trk[k] = valid and status == "tracking"
    return ticks, out, trk


def evaluate_alternative(acfg: AlignmentConfig, segments: dict, q_meas: dict,
                         groups: dict | None = None) -> dict:
    """segments: {seg: (ticks, q_ref (K, n), trackable (K,))}; q_meas: {seg: (n,) assumed measured joints}."""
    names = acfg.joint_names
    inc = acfg.included
    group_digest = {}
    for g, members in (groups or {}).items():
        thr = sorted({float(acfg.thresholds_rad[names.index(m)]) for m in members if inc[names.index(m)]})
        group_digest[g] = thr if thr else "excluded"
    n_full = n_pass = n_cond = n_ticks = n_trk = 0
    any_block = np.zeros(len(names))
    sole_block = np.zeros(len(names))
    worst: list[np.ndarray] = []
    first_pass: dict[str, float | None] = {}
    for seg, (ticks, q_ref, trk) in segments.items():
        res = evaluate_series(acfg, ticks, q_ref, q_meas[seg], trk)
        full = (ticks - ticks[0]) >= acfg.hold_s - 1e-9
        n_full += int(full.sum())
        n_pass += int((res["passed"] & full).sum())
        n_cond += int(res["condition"].sum())
        n_ticks += int(ticks.size)
        n_trk += int(trk.sum())
        dev = res["deviations"][trk]
        blocking = np.where(np.isfinite(dev), dev, np.inf) >= acfg.thresholds_rad
        blocking[:, ~inc] = False
        any_block += blocking.sum(axis=0)
        sole = blocking.sum(axis=1) == 1
        sole_block += blocking[sole].sum(axis=0)
        if dev.shape[0]:
            worst.append(np.max(np.where(np.isfinite(dev[:, inc]), dev[:, inc], np.inf), axis=1))
        first_pass[seg] = (round(float(ticks[int(np.argmax(res["passed"]))] - ticks[0]), 3)
                           if res["passed"].any() else None)
    w = np.concatenate(worst) if worst else np.zeros(0)
    w = w[np.isfinite(w)]
    order = np.argsort(-any_block, kind="stable")
    denom = max(n_trk, 1)
    return {
        "pass_fraction": round(n_pass / n_full, 4) if n_full else None,
        "condition_fraction": round(n_cond / max(n_ticks, 1), 4),
        "ticks": n_ticks, "ticks_full_window": n_full, "ticks_trackable": n_trk,
        "first_pass_s": first_pass,
        "worst_dev_rad_p5_p50_p95": [round(float(v), 3) for v in np.percentile(w, [5, 50, 95])] if w.size else None,
        "blocking_fraction": {names[i]: round(float(any_block[i] / denom), 4) for i in order if any_block[i] > 0},
        "sole_blocker_fraction": {names[i]: round(float(sole_block[i] / denom), 4)
                                  for i in np.argsort(-sole_block, kind="stable") if sole_block[i] > 0},
        "config": {"hold_s": acfg.hold_s, "thresholds_rad_by_group": group_digest},
    }


def joint_deviation_table(spec: RobotSpec, segments: dict, q_meas: dict) -> dict:
    devs = [q_ref[trk] - q_meas[seg] for seg, (_, q_ref, trk) in segments.items()]
    d = np.concatenate(devs) if devs else np.zeros((0, spec.n))
    out = {}
    for i, name in enumerate(spec.joint_names):
        col = d[:, i]
        col = col[np.isfinite(col)]
        if col.size == 0:
            out[name] = None
            continue
        p5, p50, p95 = np.percentile(col, [5, 50, 95])
        out[name] = {"signed_p5_p50_p95_rad": [round(float(p5), 3), round(float(p50), 3), round(float(p95), 3)],
                     "abs_ge_0.25_fraction": round(float(np.mean(np.abs(col) >= 0.25)), 4)}
    return out


def run(*, assets, conditionings, stances, cfg: dict | None = None, spec: RobotSpec | None = None,
        loader=None) -> dict:
    cfg = load_config("wbc_controller") if cfg is None else cfg
    spec = load_robot_spec(cfg.get("robot_spec", "robot_g1_29dof")) if spec is None else spec
    if loader is None:
        from ..eval.datasets import load_replay_refs as loader
    fz = cfg["alignment_feasibility"]
    tick_hz = float(fz.get("tick_hz", 50.0))
    stale_s = 1e-3 * float(cfg["watchdog"]["reference_stale_ms"])
    base = cfg["pose_alignment"]
    stance_table: dict = {"controller": np.asarray(spec.default_stance, np.float64)}
    for name, entry in fz.get("extra_stances", {}).items():
        stance_table[name] = np.asarray(entry["values"], np.float64)
    stance_table[DIAG_SEGMENT_MEDIAN] = None
    alternatives = fz["alternatives"]
    group_only = [{"name": f"only_{g}", "overrides": {"exclude_groups": [o for o in spec.groups if o != g]}}
                  for g in spec.groups]
    height = float(cfg["stance"]["height_m"])
    results: dict = {}
    for asset in assets:
        data = loader(asset)
        try:
            sha = asset_entry(asset).get("sha256")
        except KeyError:                                # synthetic data from an injected loader (tests)
            sha = None
        res_a: dict = {"sha256": sha, "segments": {
            seg: {"n": int(t.size), "duration_s": round(float(t[-1] - t[0]), 2),
                  "max_gap_s": round(float(np.max(np.diff(t))), 4)} for seg, (t, _) in data.items()}}
        for cond in conditionings:
            for st_name in stances:
                if st_name not in stance_table:
                    raise ValueError(f"unknown stance {st_name!r}; known: {sorted(stance_table)}")
                stance = stance_table[st_name]
                # the fallback's stance only matters when the reference is invalid (then the gate is closed anyway)
                fb_stance = stance if stance is not None else stance_table["controller"]
                segments = {seg: tick_series(t, q, tick_hz=tick_hz, stale_s=stale_s, conditioning=cond, cfg=cfg,
                                             stance=fb_stance, stance_height_m=height)
                            for seg, (t, q) in data.items()}
                if stance is None:      # diagnostic: compare with the segment's own median reference (non-causal)
                    q_meas = {seg: np.median(q_ref[trk], axis=0) if trk.any() else fb_stance
                              for seg, (_, q_ref, trk) in segments.items()}
                else:
                    q_meas = {seg: stance for seg in segments}
                block = {"alternatives": {}, "group_only_default_threshold": {}}
                if stance is None:
                    block["note"] = ("NON-CAUSAL DIAGNOSTIC, not a controller option: q_meas = per-segment median "
                                     "of the reference joints, i.e. the constant offset between the retargeted "
                                     "standing pose and the robot stance removed (upper bound of what an operator "
                                     "calibration upstream could give)")
                for alt in alternatives:
                    acfg = AlignmentConfig.from_dict(merged_alignment(base, alt.get("overrides", {})), spec)
                    block["alternatives"][alt["name"]] = evaluate_alternative(acfg, segments, q_meas, spec.groups)
                for alt in group_only:
                    acfg = AlignmentConfig.from_dict(merged_alignment(base, alt["overrides"]), spec)
                    r = evaluate_alternative(acfg, segments, q_meas, spec.groups)
                    block["group_only_default_threshold"][alt["name"]] = {
                        "pass_fraction": r["pass_fraction"], "condition_fraction": r["condition_fraction"]}
                block["joint_deviation_vs_q_meas"] = joint_deviation_table(spec, segments, q_meas)
                if stance is not None:
                    block["q_meas_rad"] = [round(float(v), 4) for v in stance]
                res_a[f"{cond}/{st_name}"] = block
        results[asset] = res_a
    return {
        "tool": "g1_teleop.tools.alignment_feasibility",
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(), "numpy": np.__version__,
        "conditions": {
            "tick_hz": tick_hz, "reference_stale_s": stale_s, "q_meas": "assumed equal to the stance (not measured)",
            "pose_alignment_default": {k: v for k, v in base.items() if k not in ("source", "notes")},
            "controller_conditioning": ReferenceConditioner.from_config(cfg.get("reference_conditioning", {}),
                                                                        "policy").describe(),
            "loss_fallback": {k: v for k, v in cfg["loss_fallback"].items() if k != "notes"},
            "kind": "offline replay of recorded references; no robot, no policy, no physics",
        },
        "results": results,
    }


def _print_table(report: dict) -> None:
    for asset, res_a in report["results"].items():
        print(f"== {asset}  segments: " + ", ".join(f"{k} {v['duration_s']} s" for k, v in res_a["segments"].items()))
        for key, block in res_a.items():
            if key in ("sha256", "segments"):
                continue
            print(f"  -- {key}")
            for name, r in block["alternatives"].items():
                top = ", ".join(f"{j.replace('_joint', '')} {v:.2f}" for j, v in list(r["blocking_fraction"].items())[:4])
                pf = "n/a" if r["pass_fraction"] is None else f"{100 * r['pass_fraction']:6.2f} %"
                w = r["worst_dev_rad_p5_p50_p95"]
                print(f"     {name:22s} pass {pf}  cond {100 * r['condition_fraction']:6.2f} %  "
                      f"worst p5/p50 {w[0] if w else 'n/a'}/{w[1] if w else 'n/a'}  blockers: {top}")
            go = block["group_only_default_threshold"]
            print("     group-only @default: " + ", ".join(
                f"{k[5:]} {100 * (v['pass_fraction'] or 0):.1f}%" for k, v in go.items()))


def main(argv=None) -> int:
    cfg = load_config("wbc_controller")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", nargs="+", default=list(cfg["alignment_feasibility"]["assets"]))
    ap.add_argument("--conditioning", nargs="+", choices=CONDITIONINGS, default=list(CONDITIONINGS))
    ap.add_argument("--stances", nargs="+",
                    default=["controller", *cfg["alignment_feasibility"].get("extra_stances", {}).keys(),
                             DIAG_SEGMENT_MEDIAN])
    ap.add_argument("--out", default=None, help="JSON path (default outputs/g1_teleop/wbc_core/...)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    try:
        report = run(assets=args.assets, conditionings=args.conditioning, stances=args.stances, cfg=cfg)
    except AssetMissing as e:
        print(f"asset missing: {e}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else output_dir("wbc_core") / "alignment_feasibility.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    if not args.quiet:
        _print_table(report)
        print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
