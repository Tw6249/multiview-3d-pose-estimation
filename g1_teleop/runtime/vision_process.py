"""Vision process of 重构方案 §1.3 (Perception Worker + Retargeting Worker in ONE process). New file: the old wiring
lived inline in scripts/hik_realtime_stream.py (vision_ik_worker); nothing is imported from g1_imitation.

    FrameBundle source --> Perception3DPipeline (2D backend 3A | 3B, triangulation, temporal filter, plausibility gate)
    --Skeleton3D--> retargeter (GMR default, keypoint_ik baseline; 重构方案 §4.2) --RobotReference--> status veto -->
    reference bus (ShmReferencePublisher) + per-stage log; optional comparison retargeters on the same Skeleton3D

VisionProcess(source, backend="3A" | "3B" | Keypoint2DBackend, publisher=bus name | "default" | publisher object |
              None, cfg=configs/vision_process.json, *, retargeter=None | "gmr" | "keypoint_ik" | Retargeter,
              compare=None | [names or Retargeters], initial_prior=None)
  retargeter None = configs/vision_process.json "retargeter" (default "gmr"), built by make_retargeter: a GMR that
  cannot be imported / constructed raises RetargeterUnavailable (never a silent keypoint_ik fallback). compare None =
  "compare_retargeters" of the config.
  step(bundle=None) -> FrameResult | None (None when the source is exhausted); run(max_frames=None) -> summary dict;
  log_arrays() -> dict; write_outputs(run_dir) -> run_dir; close().
Input    FrameBundles of a runtime.sources BundleSource (or any iterable of FrameBundles with a RigCalibration `rig`
         attribute and a nominal `fps`); bundles and rig must agree (serials, image size; ValueError otherwise).
Per frame
  1. FrameBundle.validate()                                                                  (cfg validate)
  2. Perception3DPipeline.process(bundle): the 2D backend receives the PREVIOUS Skeleton3D of this process as its crop
     prior (pipeline.last_skeleton; for the first bundle an optional initial_prior such as the MAMMA target
     association); the hand-off is logged per frame (prior_seq, prior_kind).
  3. Keypoints2D.validate(), Skeleton3D.validate()                                           (cfg validate)
  4. retargeter.step(skeleton) on EVERY frame (its operator calibration, holds and dq stay causal).
  5. Status veto (published_status): a reference the retargeter marks trackable is published as such only if the
     skeleton is not LOST, the perception gate accepted the frame in its tracking phase and the not-OK streak is below
     publish_veto.degraded_streak_frames (重构方案 §5.3). Otherwise a HOLD is published: the last published pose, zero
     velocities, status "calibrating" (perception gate still calibrating) or "no_valid_reference". A calibrating /
     no_valid_reference reference of the retargeter is published unchanged. A LOST or rejected frame therefore always
     reaches the bus with a non-tracking status.
  6. RobotReference.validate() (cfg validate) and exactly ONE publish per frame. If the 2D backend is a simulation stub
     (attribute simulated = True) the published source is "synthetic", never "gmr" / "keypoint_ik".
  7. After the publish (outside the in-path timing): every comparison retargeter steps on the SAME Skeleton3D; its
     reference, raw status and status after the step-5 rule are logged (cmp_<name>_*), never published.
Output   FrameResult per frame (skeleton, retargeter reference, published reference, veto reason, stage times in ms);
         write_outputs(): <run_dir>/log.npz (LOG_FIELDS) + summary.json (analyse_log) under outputs/g1_teleop/vision/;
         render_run_video(): composite mp4 (camera tiles + 2D keypoints, Skeleton3D, kinematic G1 preview).
Units / frames / time: metres, radians, seconds; world W of the rig calibration (+X fwd / +Y left / +Z up, floor
         z = 0); quaternions [w, x, y, z]; joints in SDK order. Perception and retargeting run on t_capture_s (camera /
         video time, strictly increasing). Stage times are host perf_counter wall times (ms). t_host_* are
         contracts.conventions.host_now_s (CLOCK_MONOTONIC) seconds; receive-to-publish = t_host_publish_s -
         bundle.t_host_rx_s, reported only when the source's host_rx_kind is on this clock.
Failure  contract violations (ValueError), retargeter errors (RuntimeError), backend errors (BackendUnavailable) and bus
         errors propagate: the run is invalid and nothing is hidden. close() publishes one final HOLD
         ("no_valid_reference") if the last published reference was trackable, so a consumer sees the stop at its next
         tick instead of after its stale timeout, then closes an owned publisher (segment closed and unlinked) and the
         source.
Verification g1_teleop/tests/test_runtime_vision_process.py (simulated 2D backend on a synthetic rig and human, mock
         retargeters: valid references, monotonic capture time, prior hand-off, one publish per frame, LOST frames
         non-tracking on a real shm bus, gate-calibrating / gate-rejected vetoes, compare stream on the same Skeleton3D,
         no silent GMR fallback, logs), test_runtime_vision_sources.py, test_runtime_vision_cli.py (CLI smoke run and
         the cross-runtime bus check with a robot-runtime subscriber); MAMMA replays with 3A / 3B through
         tools/run_vision.py (outputs/g1_teleop/vision/<run>/). The not-OK streak veto has no dedicated test.
Runtime  VisionProcess needs the vision runtime (cv2, onnxruntime, numba, mink; imported lazily). The analysis, bus
         recording and comparison functions need numpy / scipy / bus only and also run in the robot runtime.
SMPL stream (NEW 2026-11-20, optional, cfg smpl_stream.enabled / smpl_stream=True; off by default): after the main
         publish (so the GMR stream is never delayed) retargeting/smpl_ik.SmplIkRetargeter steps on the SAME Skeleton3D;
         its SmplReference goes through the same status veto (published_status; a vetoed frame repeats the last
         published SMPL pose, smpl_hold_reference) and is published on its own bus (configs/bus.json smpl_bus_name,
         payload 'smpl') for a robot process running SONIC encoder_mode 'smpl' (run_robot --encoder-mode smpl). Logged
         as smpl_* fields (controller vector contracts.smpl.smpl_reference_to_vector, statuses, veto, step time,
         publish time); close() also sends a final SMPL hold. The SMPL retargeter adds ~4.5 ms p50 / ~7.4 ms p95 per
         frame on this host (reports/2026-11-19-smpl-ik-sonic-eval.md) to a frame whose total was p95 12.4 ms in the
         2026-11-18 sessions: close to the 20 ms period at 50 Hz (frame overruns are possible; not measured live).
Replay / simulation only: a kinematic reference, not a dynamics or real-robot result.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
import json
import os
import math
from pathlib import Path
import time

import numpy as np

from ..assets import output_dir
from ..config import load_config
from ..contracts.conventions import host_now_s, yaw_from_quat_wxyz
from ..contracts.keypoints import ARMS, FACE, FEET, HANDS, KP, LEGS, NUM_KEYPOINTS, TRUNK, indices
from ..contracts.messages import (
    N_JOINTS, REFERENCE_PACKED_SIZE, REFERENCE_STATUS_CODES, VALID_TRACKING_STATUS, RobotReference, Skeleton3D,
    pack_reference,
)
from ..contracts.smpl import SMPL_VECTOR_SIZE, SmplReference, smpl_reference_to_vector
from ..eval import metrics as M

CONFIG_NAME = "vision_process"
LABEL = ("REPLAY / SIMULATION through the g1_teleop vision process: kinematic reference only (no dynamics, no "
         "controller, no robot); not a real-robot result")
STAGE_KEYS = ("source_wait", "validate_bundle", "perception", "2d", "2d_debayer", "2d_detect", "2d_crop", "2d_pose",
              "2d_decode", "undistort", "triangulation", "filter", "gate", "validate_perception", "retarget",
              "validate_reference", "publish", "validate", "perception_retarget", "total", "receive_to_publish", "log")
_PIPE_KEYS = {"2d": "backend", "2d_debayer": "2d_debayer", "2d_detect": "2d_detect", "2d_crop": "2d_crop",
              "2d_pose": "2d_pose", "2d_decode": "2d_decode", "undistort": "undistort", "triangulation": "triangulate",
              "filter": "filter", "gate": "gate"}
BODY_GROUPS = {"trunk": TRUNK, "legs": LEGS, "arms": ARMS, "feet": FEET, "hands": HANDS, "face": FACE}
BONES = {"hip_width": ("left_hip", "right_hip"), "shoulder_width": ("left_shoulder", "right_shoulder"),
         "left_thigh": ("left_hip", "left_knee"), "right_thigh": ("right_hip", "right_knee"),
         "left_shank": ("left_knee", "left_ankle"), "right_shank": ("right_knee", "right_ankle"),
         "left_upper_arm": ("left_shoulder", "left_elbow"), "right_upper_arm": ("right_shoulder", "right_elbow"),
         "left_forearm": ("left_elbow", "left_wrist"), "right_forearm": ("right_elbow", "right_wrist")}
SKELETON_EDGES = (("nose", "left_eye"), ("nose", "right_eye"), ("left_eye", "left_ear"), ("right_eye", "right_ear"),
                  ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
                  ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
                  ("right_shoulder", "right_hip"), ("left_hip", "right_hip"), ("left_hip", "left_knee"),
                  ("left_knee", "left_ankle"), ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
                  ("left_ankle", "left_heel"), ("left_heel", "left_big_toe"), ("left_big_toe", "left_small_toe"),
                  ("left_ankle", "left_big_toe"), ("right_ankle", "right_heel"), ("right_heel", "right_big_toe"),
                  ("right_big_toe", "right_small_toe"), ("right_ankle", "right_big_toe"),
                  ("left_wrist", "left_index_mcp"), ("left_wrist", "left_pinky_mcp"),
                  ("left_index_mcp", "left_pinky_mcp"), ("right_wrist", "right_index_mcp"),
                  ("right_wrist", "right_pinky_mcp"), ("right_index_mcp", "right_pinky_mcp"))


def load_vision_config() -> dict:
    cfg = load_config(CONFIG_NAME)
    rt = cfg.get("retargeter")
    if rt not in RETARGETERS:
        raise ValueError(f"vision_process.json retargeter must be one of {RETARGETERS}, got {rt!r}")
    for name in cfg.get("compare_retargeters") or []:
        if name not in RETARGETERS or name == rt:
            raise ValueError(f"compare_retargeters entries must be other retargeters of {RETARGETERS}, got {name!r}")
    return cfg


RETARGETERS = ("gmr", "gmr_mhe", "keypoint_ik")
SMPL_RETARGETERS = ("smpl_ik", "smpl_ik_v2")
SMPL_SHAPE_MODES = ("fitted_beta", "neutral_beta")


class _NullRetargeter:
    """Zero-cost placeholder retargeter used only when `smpl_only=True` (skips GMR/Mink/MuJoCo to save 4-6 ms/frame)."""
    name = "none"

    def __init__(self) -> None:
        self.last_diagnostics = None
        self._q = np.zeros(7 + N_JOINTS, dtype=np.float64)
        self._q[2] = 0.78
        self._q[3] = 1.0
        self._dq = np.zeros(6 + N_JOINTS, dtype=np.float64)

    def reset(self) -> None:
        pass

    def step(self, sk: Skeleton3D) -> RobotReference:
        return RobotReference.from_q36_dq35(
            self._q, self._dq, seq=int(sk.seq), t_capture_s=float(sk.t_capture_s),
            status="no_valid_reference", source="keypoint_ik",
        )


class RetargeterUnavailable(RuntimeError):
    """The requested retargeter cannot be imported or constructed; the message names the reason. Never answered by
    substituting another retargeter (GMR never falls back to keypoint_ik silently)."""


def make_retargeter(name: str):
    """Retargeter by name with its own default configuration:
      - 'gmr'         (retargeting/gmr_backend.GmrRetargeter, default mainline of 重构方案 §4.2)
      - 'gmr_mhe'     (retargeting/gmr_mhe.GmrMheRetargeter, Route 1 anisotropic 2-view leg MHE + Pelvis 6D MHE)
      - 'keypoint_ik' (retargeting/keypoint_ik.KeypointIKRetargeter, comparison baseline)
    RetargeterUnavailable on any import / construction failure; ValueError for an unknown name."""
    if name == "gmr":
        try:
            from ..retargeting.gmr_backend import GmrRetargeter
        except Exception as e:                       # noqa: BLE001 - reported with its reason, never substituted
            raise RetargeterUnavailable(f"gmr: cannot import g1_teleop.retargeting.gmr_backend: {e!r}") from e
        try:
            return GmrRetargeter()
        except Exception as e:                       # noqa: BLE001
            raise RetargeterUnavailable(f"gmr: GmrRetargeter() failed: {e!r}") from e
    if name == "gmr_mhe":
        try:
            from ..retargeting.gmr_mhe import GmrMheRetargeter
        except Exception as e:                       # noqa: BLE001
            raise RetargeterUnavailable(f"gmr_mhe: cannot import g1_teleop.retargeting.gmr_mhe: {e!r}") from e
        try:
            return GmrMheRetargeter()
        except Exception as e:                       # noqa: BLE001
            raise RetargeterUnavailable(f"gmr_mhe: GmrMheRetargeter() failed: {e!r}") from e
    if name == "keypoint_ik":
        try:
            from ..retargeting.keypoint_ik import KeypointIKRetargeter
        except Exception as e:                       # noqa: BLE001
            raise RetargeterUnavailable(f"keypoint_ik: cannot import g1_teleop.retargeting.keypoint_ik: {e!r}") from e
        try:
            return KeypointIKRetargeter()
        except Exception as e:                       # noqa: BLE001
            raise RetargeterUnavailable(f"keypoint_ik: KeypointIKRetargeter() failed: {e!r}") from e
    raise ValueError(f"unknown retargeter {name!r} (expected one of {RETARGETERS})")


def _ms(t0: float) -> float:
    return (host_now_s() - t0) * 1e3


# ---- status veto ------------------------------------------------------------------------------------------------------
def published_status(rt_status: str, tracking_state: str, gate, streak_frames: int | None) -> tuple[str | None, str | None]:
    """(override status or None, reason) for the reference of one frame (see the module docstring, step 5).

    rt_status: status of the retargeter's reference; tracking_state: Skeleton3D.tracking_state; gate: the perception
    gate's GateResult of this frame (phase, accepted, reasons, consecutive_not_ok) or None if unknown; streak_frames:
    publish_veto.degraded_streak_frames (None disables the streak rule). None means: publish the retargeter's reference
    unchanged. Never returns a trackable status."""
    if rt_status not in VALID_TRACKING_STATUS:
        return None, None
    if tracking_state == "LOST":
        return "no_valid_reference", "skeleton_lost"
    if gate is None:
        return "no_valid_reference", "no_perception_gate_result"
    if gate.phase == "calibrating":
        return "calibrating", "perception_gate_calibrating"
    if not gate.accepted:
        return "no_valid_reference", "perception_gate_rejected:" + "+".join(gate.reasons)
    if streak_frames is not None and int(gate.consecutive_not_ok) >= int(streak_frames):
        return "no_valid_reference", f"not_ok_streak>={int(streak_frames)}"
    return None, None


def hold_reference(ref: RobotReference, last_published: RobotReference | None, status: str) -> RobotReference:
    """HOLD of `ref`'s frame: pose of the last published reference (of `ref` itself if none), zero velocities."""
    if status in VALID_TRACKING_STATUS:
        raise ValueError("a hold is never trackable")
    base = last_published if last_published is not None else ref
    return RobotReference(seq=int(ref.seq), t_capture_s=float(ref.t_capture_s), t_host_publish_s=math.nan,
                          root_pos_m=np.array(base.root_pos_m, dtype=np.float64),
                          root_quat_wxyz=np.array(base.root_quat_wxyz, dtype=np.float64),
                          joint_pos_rad=np.array(base.joint_pos_rad, dtype=np.float64),
                          root_lin_vel_m_s=np.zeros(3), root_ang_vel_rad_s=np.zeros(3),
                          joint_vel_rad_s=np.zeros(base.n_joints, dtype=np.float64), status=status, source=ref.source)


def smpl_hold_reference(ref: SmplReference, last_published: SmplReference | None, status: str) -> SmplReference:
    """HOLD of an SMPL frame: pose of the last published SMPL reference (of `ref` itself if none), status `status`."""
    if status in VALID_TRACKING_STATUS:
        raise ValueError("a hold is never trackable")
    base = last_published if last_published is not None else ref
    return SmplReference(seq=int(ref.seq), t_capture_s=float(ref.t_capture_s), t_host_publish_s=math.nan,
                         root_pos_m=np.array(base.root_pos_m, dtype=np.float64),
                         root_quat_wxyz=np.array(base.root_quat_wxyz, dtype=np.float64),
                         joints_local_m=np.array(base.joints_local_m, dtype=np.float64),
                         wrist_q6_rad=np.array(base.wrist_q6_rad, dtype=np.float64), status=status, source=ref.source)


def make_smpl_retargeter(name: str = "smpl_ik", *, output_shape_mode: str | None = None):
    """Build SMPL retargeter: 'smpl_ik' (baseline) or 'smpl_ik_v2' (anisotropic 2-view legs + Pelvis 6D MHE),
    with optional output_shape_mode ('fitted_beta' | 'neutral_beta'). RetargeterUnavailable on failure."""
    if name not in SMPL_RETARGETERS:
        raise ValueError(f"unknown smpl retargeter {name!r} (expected one of {SMPL_RETARGETERS})")
    if output_shape_mode is not None and output_shape_mode not in SMPL_SHAPE_MODES:
        raise ValueError(f"unknown output_shape_mode {output_shape_mode!r} (expected one of {SMPL_SHAPE_MODES})")
    if name == "smpl_ik":
        try:
            from ..retargeting.smpl_ik import SmplIkRetargeter, resolve_smpl_ik_config
        except Exception as e:                           # noqa: BLE001
            raise RetargeterUnavailable(f"smpl_ik: cannot import g1_teleop.retargeting.smpl_ik: {e!r}") from e
        try:
            if output_shape_mode is not None:
                cfg = resolve_smpl_ik_config()
                cfg["output_shape_mode"] = str(output_shape_mode)
                return SmplIkRetargeter(cfg)
            return SmplIkRetargeter()
        except Exception as e:                           # noqa: BLE001
            raise RetargeterUnavailable(f"smpl_ik: SmplIkRetargeter() failed: {e!r}") from e
    try:
        from ..retargeting.smpl_ik_v2 import SmplIkV2Retargeter
    except Exception as e:                               # noqa: BLE001
        raise RetargeterUnavailable(f"smpl_ik_v2: cannot import g1_teleop.retargeting.smpl_ik_v2: {e!r}") from e
    try:
        return SmplIkV2Retargeter(output_shape_mode=output_shape_mode)
    except Exception as e:                               # noqa: BLE001
        raise RetargeterUnavailable(f"smpl_ik_v2: SmplIkV2Retargeter() failed: {e!r}") from e


def make_roban_retargeter(cfg_name: str = "retarget_keypoint_ik_roban_s17"):
    """Build Leju Roban S17 21-DoF KeypointIKRetargeter; raises RetargeterUnavailable on failure."""
    try:
        from ..retargeting.keypoint_ik import KeypointIKRetargeter
    except Exception as e:                               # noqa: BLE001
        raise RetargeterUnavailable(f"roban_s17: cannot import KeypointIKRetargeter: {e!r}") from e
    try:
        return KeypointIKRetargeter(cfg_name)
    except Exception as e:                               # noqa: BLE001
        raise RetargeterUnavailable(f"roban_s17: KeypointIKRetargeter({cfg_name!r}) failed: {e!r}") from e


def _with_source(ref: RobotReference, source: str) -> RobotReference:
    if ref.source == source:
        return ref
    return RobotReference(seq=ref.seq, t_capture_s=ref.t_capture_s, t_host_publish_s=ref.t_host_publish_s,
                          root_pos_m=ref.root_pos_m, root_quat_wxyz=ref.root_quat_wxyz, joint_pos_rad=ref.joint_pos_rad,
                          root_lin_vel_m_s=ref.root_lin_vel_m_s, root_ang_vel_rad_s=ref.root_ang_vel_rad_s,
                          joint_vel_rad_s=ref.joint_vel_rad_s, status=ref.status, source=source)


# ---- 2D backend tap: seeds the first prior, records the prior hand-off ------------------------------------------------
class BackendTap:
    """Keypoint2DBackend wrapper used by VisionProcess. infer() passes the pipeline's prior through unchanged except
    that the FIRST call after set_seed() receives the seed instead of None (initial target, e.g. MAMMA association).
    Records per call: last_prior_seq (-1: none), last_prior_kind ("previous" | "seed" | "none").
    Note: a seed carries the first bundle's capture time, so for the second bundle the 3A / 3B crop predictor treats
    the first Skeleton3D (same capture time) as the prior it has already seen and keeps the seed's points for that one
    bundle (backend_ort.PriorCropPredictor.update same-time rule); both describe the same instant."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self._seed: Skeleton3D | None = None
        self.last_prior_seq = -1
        self.last_prior_kind = "none"
        self.calls = 0

    @property
    def name(self) -> str:
        return str(getattr(self.inner, "name", "unknown"))

    def set_seed(self, prior: Skeleton3D | None) -> None:
        self._seed = prior

    def reset(self) -> None:
        self._seed = None
        self.inner.reset()

    def infer(self, bundle, rig, prior):
        kind = "previous" if prior is not None else "none"
        if prior is None and self._seed is not None:
            prior, kind = self._seed, "seed"
        self._seed = None
        self.last_prior_seq = -1 if prior is None else int(prior.seq)
        self.last_prior_kind = kind
        self.calls += 1
        return self.inner.infer(bundle, rig, prior)

    def __getattr__(self, item):            # last_info, providers, model_paths, trt_info, pose_model, ...
        if item == "inner":
            raise AttributeError(item)
        return getattr(self.inner, item)


def make_backend(kind: str, *, policy: str | None = None, device: str | None = None, config: dict | None = None):
    """2D backend by name: "3A" (OrtRtmwBackend) or "3B" (TrtRtmwBackend). BackendUnavailable when it cannot run."""
    if kind == "3A":
        from ..perception_3d.backend_ort import OrtRtmwBackend
        return OrtRtmwBackend(config, device=device, policy=policy)
    if kind == "3B":
        from ..perception_3d.backend_trt import TrtRtmwBackend
        return TrtRtmwBackend(config, device=None if device in (None, "auto") else device, policy=policy)
    raise ValueError(f"backend must be '3A' or '3B' (or a Keypoint2DBackend object), got {kind!r}")


@dataclass
class FrameResult:
    seq: int
    t_capture_s: float
    skeleton: Skeleton3D
    retargeted: RobotReference           # the retargeter's output
    published: RobotReference            # what went to the bus (t_host_publish_s stamped; NaN without a bus)
    veto: str | None                     # reason the retargeter's reference was replaced by a hold, or None
    stage_ms: dict[str, float] = field(default_factory=dict)


# ---- the process ------------------------------------------------------------------------------------------------------
class VisionProcess:
    """Perception + retargeting + publishing in one process (see the module docstring)."""

    def __init__(self, source, backend="3A", publisher="default", cfg: dict | None = None, *, retargeter=None,
                 compare=None, initial_prior: Skeleton3D | None = None, perception_cfg: dict | None = None,
                 capture_video: bool = False, live_preview=None, smpl_stream=None,
                 smpl_publisher="default", roban_stream=None, roban_publisher="default") -> None:
        import copy
        from ..perception_3d import triangulation as tri_mod
        from ..perception_3d.pipeline import Perception3DPipeline, load_perception_config
        self.cfg = copy.deepcopy(load_vision_config() if cfg is None else cfg)
        c = self.cfg
        self.source = source
        rig = getattr(source, "rig", None)
        if rig is None:
            raise ValueError("the source must expose its RigCalibration as .rig")
        rig.validate()
        self.rig = rig
        self.fps = float(getattr(source, "fps", math.nan))
        self.validate = bool(c["validate"])
        streak = (c.get("publish_veto") or {}).get("degraded_streak_frames")
        self.streak_frames = None if streak is None else int(streak)
        if self.streak_frames is not None and self.streak_frames < 1:
            raise ValueError("publish_veto.degraded_streak_frames must be >= 1 or null")
        t0 = time.perf_counter()
        if isinstance(backend, str):
            inner = make_backend(backend, policy=c.get("detection_policy"), device=c.get("device"))
            self.backend_label = backend
        else:
            if not hasattr(backend, "infer") or not hasattr(backend, "reset"):
                raise ValueError("backend must be '3A', '3B' or a Keypoint2DBackend")
            inner = backend
            self.backend_label = str(getattr(backend, "name", type(backend).__name__))
        self.init_s = {"backend": time.perf_counter() - t0}
        self.backend = inner
        self.tap = BackendTap(inner)
        self.simulated_2d = bool(getattr(inner, "simulated", False))
        pcfg = copy.deepcopy(load_perception_config() if perception_cfg is None else perception_cfg)
        if c.get("filter_mode") is not None:
            pcfg["temporal_filter"]["mode"] = str(c["filter_mode"])
        if c.get("one_euro_overrides"):                    # A/B runs only (tools/run_vision.py --one-euro-beta ...)
            unknown = set(c["one_euro_overrides"]) - set(pcfg["temporal_filter"]["one_euro"])
            if unknown:
                raise ValueError(f"unknown one_euro keys {sorted(unknown)}")
            pcfg["temporal_filter"]["one_euro"].update({k: float(v) for k, v in c["one_euro_overrides"].items()})
        pcfg["pipeline"]["validate_inputs"] = False       # validated (and timed) by this process when cfg validate
        self.perception_cfg = pcfg
        self.pipeline = Perception3DPipeline(self.tap, rig, pcfg)
        self.init_s["triangulation_warmup"] = tri_mod.warmup()
        scfg = c.get("smpl_stream") or {}
        want_smpl = bool(scfg.get("enabled", False)) if smpl_stream is None else smpl_stream is not False
        self.smpl_only = bool(scfg.get("smpl_only", False))
        if self.smpl_only and not want_smpl:
            raise ValueError("smpl_stream.smpl_only=true requires smpl_stream enabled")
        rcfg = c.get("roban_stream") or {}
        want_roban = bool(rcfg.get("enabled", False)) if roban_stream is None else roban_stream is not False
        self.roban_only = bool(rcfg.get("roban_only", False))
        if self.roban_only and not want_roban:
            raise ValueError("roban_stream.roban_only=true requires roban_stream enabled")
        if self.smpl_only and self.roban_only:
            raise ValueError("smpl_only and roban_only cannot both be true")
        skip_main = self.smpl_only or self.roban_only
        t0 = time.perf_counter()
        if skip_main and retargeter is None:
            retargeter = _NullRetargeter()
        elif retargeter is None or isinstance(retargeter, str):
            retargeter = make_retargeter(str(c["retargeter"]) if retargeter is None else retargeter)
            self.init_s["retarget_warmup"] = _warm_retargeter(retargeter)
        elif not (hasattr(retargeter, "step") and hasattr(retargeter, "reset")):
            raise ValueError("retargeter must be a name of RETARGETERS or a retargeting.interfaces.Retargeter")
        self.retargeter = retargeter
        self.retargeter_name = str(getattr(retargeter, "name", type(retargeter).__name__))
        self.init_s["retargeter"] = time.perf_counter() - t0
        # comparison retargeters: same Skeleton3D stream, stepped after the publish, logged, never published
        self.compare = []
        for r in (c.get("compare_retargeters") or []) if compare is None else compare:
            if isinstance(r, str):
                r = make_retargeter(r)
                _warm_retargeter(r)
            elif not hasattr(r, "step"):
                raise ValueError("compare entries must be retargeter names or Retargeter objects")
            self.compare.append(r)
        self.compare_names = [str(getattr(r, "name", type(r).__name__)) for r in self.compare]
        if len(set([self.retargeter_name] + self.compare_names)) != 1 + len(self.compare_names):
            raise ValueError(f"retargeter names must be unique: {[self.retargeter_name] + self.compare_names}")
        self._cmp_log: dict[str, dict[str, list]] = {n: {"q36": [], "rt_status": [], "pub_status": [], "veto": [],
                                                         "reasons": [], "held": [], "step_ms": []}
                                                     for n in self.compare_names}
        want_bus = publisher is not None
        self.owns_publisher = False
        self.publisher = None
        self.bus_name: str | None = None
        if not skip_main:
            if isinstance(publisher, str):
                from ..bus.endpoint import open_reference_publisher
                default_bus = (c.get("bus") or {}).get("name")
                self.publisher = open_reference_publisher(publisher, default_name=default_bus)
                self.owns_publisher = self.publisher is not None
                self.bus_name = None if self.publisher is None else getattr(self.publisher, "name", None)
            elif publisher is not None:
                if not hasattr(publisher, "publish"):
                    raise ValueError("publisher must be a bus name, 'default', None or an object with publish()")
                self.publisher = publisher
                self.bus_name = getattr(publisher, "name", None)
        # optional SMPL stream (module docstring): smpl_stream None = cfg smpl_stream.enabled, True / False, or an
        # SmplIkRetargeter-like object; smpl_publisher "default" = configs/bus.json smpl_bus_name when a bus is requested
        # (no bus -> no SMPL bus), None = no SMPL bus, or an object with publish()
        self.smpl = None
        self.smpl_publisher = None
        self.owns_smpl_publisher = False
        self.smpl_bus_name: str | None = None
        if want_smpl:
            t0 = time.perf_counter()
            if smpl_stream is None or smpl_stream is True:
                smpl_rt_name = str(scfg.get("retargeter") or "smpl_ik")
                smpl_shape = scfg.get("output_shape_mode")
                self.smpl = make_smpl_retargeter(smpl_rt_name, output_shape_mode=smpl_shape)
            else:
                self.smpl = smpl_stream
            if not (hasattr(self.smpl, "step") and hasattr(self.smpl, "reset")):
                raise ValueError("smpl_stream must be True / False / None or an SmplIkRetargeter-like object")
            self.init_s["smpl_retargeter"] = time.perf_counter() - t0
            if isinstance(smpl_publisher, str):
                if want_bus and (self.publisher is not None or self.smpl_only):
                    from ..bus.endpoint import open_reference_publisher
                    from ..bus.shm_seqlock import load_bus_config
                    name = scfg.get("bus_name") or load_bus_config()["smpl_bus_name"]
                    self.smpl_publisher = open_reference_publisher(
                        name if smpl_publisher == "default" else smpl_publisher, default_name=name, payload="smpl")
                    self.owns_smpl_publisher = self.smpl_publisher is not None
            elif smpl_publisher is not None:
                if not hasattr(smpl_publisher, "publish"):
                    raise ValueError("smpl_publisher must be 'default', a bus name, None or an object with publish()")
                self.smpl_publisher = smpl_publisher
            self.smpl_bus_name = None if self.smpl_publisher is None else getattr(self.smpl_publisher, "name", None)
        self._smpl_last_published: SmplReference | None = None
        self._smpl_log: dict[str, list] = {k: [] for k in ("vec_rt", "vec_pub", "rt_status", "pub_status", "veto",
                                                             "held", "step_ms", "t_host_publish_s")}
        # optional Roban S17 21-DoF stream (for Option A CycloneDDS bridge -> lejulab_platform heft_pico)
        self.roban = None
        self.roban_publisher = None
        self.owns_roban_publisher = False
        self.roban_bus_name: str | None = None
        if want_roban:
            t0 = time.perf_counter()
            if roban_stream is None or roban_stream is True:
                roban_cfg_name = str(rcfg.get("retarget_config") or "retarget_keypoint_ik_roban_s17")
                self.roban = make_roban_retargeter(roban_cfg_name)
                self.init_s["roban_warmup"] = _warm_retargeter(self.roban)
            else:
                self.roban = roban_stream
            if not (hasattr(self.roban, "step") and hasattr(self.roban, "reset")):
                raise ValueError("roban_stream must be True / False / None or a Retargeter-like object")
            self.init_s["roban_retargeter"] = time.perf_counter() - t0
            if isinstance(roban_publisher, str):
                if want_bus and (self.publisher is not None or self.roban_only):
                    from ..bus.endpoint import open_reference_publisher
                    from ..bus.shm_seqlock import load_bus_config
                    name = rcfg.get("bus_name") or load_bus_config()["roban_bus_name"]
                    self.roban_publisher = open_reference_publisher(
                        name if roban_publisher == "default" else roban_publisher,
                        default_name=name,
                        payload="roban_s17",
                    )
                    self.owns_roban_publisher = self.roban_publisher is not None
            elif roban_publisher is not None:
                if not hasattr(roban_publisher, "publish"):
                    raise ValueError("roban_publisher must be 'default', a bus name, None or an object with publish()")
                self.roban_publisher = roban_publisher
            self.roban_bus_name = None if self.roban_publisher is None else getattr(self.roban_publisher, "name", None)
        self._roban_last_published: RobotReference | None = None
        self._roban_log: dict[str, list] = {k: [] for k in ("q28_rt", "q28_pub", "rt_status", "pub_status", "veto",
                                                              "held", "step_ms", "t_host_publish_s")}
        self.initial_prior = initial_prior
        self.tap.set_seed(initial_prior)
        self.capture_video = bool(capture_video)
        self.live_preview = live_preview                     # LivePreview or None: operator display, after the publish
        self.video_tiles: list[bytes] = []
        self.video_capture_ms: list[float] = []
        self._iter = None
        self._last_published: RobotReference | None = None
        self._last_seq: int | None = None
        self._log: dict[str, list] = {k: [] for k in LOG_FIELDS}
        self.n_frames = 0
        self.n_publish_calls = 0
        self.close_hold: dict | None = None
        self.calibration_events: list[dict] = []
        self.closed = False
        self.t_wall0: float | None = None
        self.t_wall1: float | None = None
        self.host_rx_comparable = bool(getattr(source, "host_rx_comparable", False))

    # -- one frame -----------------------------------------------------------------------------------------------------
    def step(self, bundle=None) -> FrameResult | None:
        if self.closed:
            raise RuntimeError("vision process is closed")
        stage: dict[str, float] = {}
        if bundle is None:
            if self._iter is None:
                self._iter = iter(self.source)
            t0 = host_now_s()
            try:
                bundle = next(self._iter)
            except StopIteration:
                return None
            stage["source_wait"] = _ms(t0)
        if self.t_wall0 is None:
            self.t_wall0 = host_now_s()
        t_start = host_now_s()
        if self._last_seq is not None and int(bundle.seq) <= self._last_seq:
            raise ValueError(f"bundle seq {bundle.seq} after {self._last_seq}: seq must strictly increase")
        if self.validate:
            t0 = host_now_s()
            bundle.validate()
            stage["validate_bundle"] = _ms(t0)
        self.tap.last_prior_kind, self.tap.last_prior_seq = "not_called", -1
        t0 = host_now_s()
        sk = self.pipeline.process(bundle)
        stage["perception"] = _ms(t0)
        k2d = self.pipeline.last_k2d
        if self.validate:
            t0 = host_now_s()
            k2d.validate()
            sk.validate()
            stage["validate_perception"] = _ms(t0)
        for key, pk in _PIPE_KEYS.items():
            stage[key] = float(sk.stage_ms[pk]) if pk in sk.stage_ms else math.nan
        t0 = host_now_s()
        ref = self.retargeter.step(sk)
        stage["retarget"] = _ms(t0)
        gate = self.pipeline.last_gate
        status, veto = published_status(ref.status, sk.tracking_state, gate, self.streak_frames)
        out = ref if status is None else hold_reference(ref, self._last_published, status)
        if self.simulated_2d:
            out = _with_source(out, "synthetic")
        if self.validate:
            t0 = host_now_s()
            ref.validate()
            out.validate()
            stage["validate_reference"] = _ms(t0)
        if self.smpl is not None and self.smpl_only:
            # SMPL-only fast path: publish SmplReference directly without GMR/main-bus overhead
            spub, smpl_ms = self._step_smpl(sk, gate)
            t_done = host_now_s()
            pub = out
            stage["retarget"] = smpl_ms
            stage["publish"] = 0.0
            self.n_publish_calls += 1
            self._last_published = pub
            self._last_seq = int(bundle.seq)
            stage["total"] = (t_done - t_start) * 1e3
            stage["validate"] = sum(stage.get(k, 0.0) for k in ("validate_bundle", "validate_perception",
                                                                "validate_reference"))
            stage["perception_retarget"] = stage["perception"] + stage["retarget"]
            t_pub = float(spub.t_host_publish_s) if math.isfinite(float(spub.t_host_publish_s)) else t_done
            stage["receive_to_publish"] = ((t_pub - float(bundle.t_host_rx_s)) * 1e3 if self.host_rx_comparable
                                           else math.nan)
            t0 = host_now_s()
            self._append_log(bundle, k2d, sk, gate, ref, pub, veto, stage, t_done)
            stage["log"] = _ms(t0)
            if self.roban is not None:
                self._step_roban(sk, gate)
        elif self.roban is not None and self.roban_only:
            # Roban-only fast path: publish 21-DoF Roban S17 RobotReference directly without GMR/main-bus overhead
            rpub, roban_ms = self._step_roban(sk, gate)
            t_done = host_now_s()
            pub = out
            stage["retarget"] = roban_ms
            stage["publish"] = 0.0
            self.n_publish_calls += 1
            self._last_published = pub
            self._last_seq = int(bundle.seq)
            stage["total"] = (t_done - t_start) * 1e3
            stage["validate"] = sum(stage.get(k, 0.0) for k in ("validate_bundle", "validate_perception",
                                                                "validate_reference"))
            stage["perception_retarget"] = stage["perception"] + stage["retarget"]
            t_pub = float(rpub.t_host_publish_s) if math.isfinite(float(rpub.t_host_publish_s)) else t_done
            stage["receive_to_publish"] = ((t_pub - float(bundle.t_host_rx_s)) * 1e3 if self.host_rx_comparable
                                           else math.nan)
            t0 = host_now_s()
            self._append_log(bundle, k2d, sk, gate, ref, pub, veto, stage, t_done)
            stage["log"] = _ms(t0)
            if self.smpl is not None:
                self._step_smpl(sk, gate)
        else:
            t0 = host_now_s()
            pub = self.publisher.publish(out) if self.publisher is not None else out
            t_done = host_now_s()
            stage["publish"] = (t_done - t0) * 1e3
            self.n_publish_calls += 1
            self._last_published = pub
            self._last_seq = int(bundle.seq)
            stage["total"] = (t_done - t_start) * 1e3
            stage["validate"] = sum(stage.get(k, 0.0) for k in ("validate_bundle", "validate_perception",
                                                                "validate_reference"))
            stage["perception_retarget"] = stage["perception"] + stage["retarget"]
            t_pub = float(pub.t_host_publish_s) if math.isfinite(float(pub.t_host_publish_s)) else t_done
            stage["receive_to_publish"] = ((t_pub - float(bundle.t_host_rx_s)) * 1e3 if self.host_rx_comparable
                                           else math.nan)
            t0 = host_now_s()
            self._append_log(bundle, k2d, sk, gate, ref, pub, veto, stage, t_done)
            stage["log"] = _ms(t0)
            if self.smpl is not None:                                     # after the main publish: never delays it
                self._step_smpl(sk, gate)
            if self.roban is not None:                                    # after the main publish: never delays it
                self._step_roban(sk, gate)
        for name, r in zip(self.compare_names, self.compare):        # after the publish: never delays it
            t0 = host_now_s()
            cref = r.step(sk)
            cms = _ms(t0)
            if self.validate:
                cref.validate()
            cst, cveto = published_status(cref.status, sk.tracking_state, gate, self.streak_frames)
            cdg = getattr(r, "last_diagnostics", None)
            L = self._cmp_log[name]
            L["q36"].append(cref.to_q36())
            L["rt_status"].append(cref.status)
            L["pub_status"].append(cref.status if cst is None else cst)
            L["veto"].append("" if cveto is None else cveto)
            L["reasons"].append("" if cdg is None else "+".join(str(x) for x in getattr(cdg, "reasons", ())))
            L["held"].append("" if cdg is None else "+".join(str(x) for x in getattr(cdg, "held_groups", ())))
            L["step_ms"].append(cms)
            cobs = getattr(cdg, "calibration", None)
            if cobs is not None and (cobs.just_calibrated or cobs.recalibrated):
                self.calibration_events.append({"who": f"compare:{name}", "event": "complete" if cobs.just_calibrated
                                                else f"restart:{cobs.recalibrated}", "seq": int(sk.seq),
                                                "t_capture_s": float(sk.t_capture_s)})
        self._log["stage_ms"][-1] = np.array([stage.get(k, math.nan) for k in STAGE_KEYS])
        if self.live_preview is not None:
            self.live_preview.offer(bundle, k2d, sk, pub, stage, self._log["fresh"][-1])
        if self.capture_video:
            t0 = host_now_s()
            self.video_tiles.append(encode_camera_mosaic(bundle, k2d, self.cfg["video"]))
            self.video_capture_ms.append(_ms(t0))
        self.n_frames += 1
        self.t_wall1 = host_now_s()
        return FrameResult(seq=int(sk.seq), t_capture_s=float(sk.t_capture_s), skeleton=sk, retargeted=ref,
                           published=pub, veto=veto, stage_ms=stage)

    def _step_smpl(self, sk: Skeleton3D, gate) -> tuple[SmplReference, float]:
        t0 = host_now_s()
        sref = self.smpl.step(sk)
        st, sveto = published_status(sref.status, sk.tracking_state, gate, self.streak_frames)
        sout = sref if st is None else smpl_hold_reference(sref, self._smpl_last_published, st)
        if self.simulated_2d:
            sout = replace(sout, source="synthetic")
        if self.validate:
            sref.validate()
            sout.validate()
        spub = self.smpl_publisher.publish(sout) if self.smpl_publisher is not None else sout
        smpl_ms = _ms(t0)
        self._smpl_last_published = spub
        dg = getattr(self.smpl, "last_diagnostics", None)
        L = self._smpl_log
        L["vec_rt"].append(smpl_reference_to_vector(sref))
        L["vec_pub"].append(smpl_reference_to_vector(spub))
        L["rt_status"].append(sref.status)
        L["pub_status"].append(spub.status)
        L["veto"].append("" if sveto is None else sveto)
        L["held"].append("" if dg is None else "+".join(str(x) for x in getattr(dg, "held_groups", ())))
        L["step_ms"].append(smpl_ms)
        L["t_host_publish_s"].append(float(spub.t_host_publish_s))
        return spub, smpl_ms

    def _step_roban(self, sk: Skeleton3D, gate) -> tuple[RobotReference, float]:
        from ..contracts.roban import N_ROBAN_JOINTS
        t0 = host_now_s()
        rref = self.roban.step(sk)
        st, rveto = published_status(rref.status, sk.tracking_state, gate, self.streak_frames)
        rout = rref if st is None else hold_reference(rref, self._roban_last_published, st)
        if self.simulated_2d:
            rout = _with_source(rout, "synthetic")
        if self.validate:
            rref.validate(n_joints=N_ROBAN_JOINTS)
            rout.validate(n_joints=N_ROBAN_JOINTS)
        rpub = self.roban_publisher.publish(rout) if self.roban_publisher is not None else rout
        roban_ms = _ms(t0)
        self._roban_last_published = rpub
        dg = getattr(self.roban, "last_diagnostics", None)
        L = self._roban_log
        L["q28_rt"].append(rref.to_q())
        L["q28_pub"].append(rpub.to_q())
        L["rt_status"].append(rref.status)
        L["pub_status"].append(rpub.status)
        L["veto"].append("" if rveto is None else rveto)
        L["held"].append("" if dg is None else "+".join(str(x) for x in getattr(dg, "held_groups", ())))
        L["step_ms"].append(roban_ms)
        L["t_host_publish_s"].append(float(rpub.t_host_publish_s))
        return rpub, roban_ms

    def run(self, max_frames: int | None = None, *, progress_every: int | None = None) -> dict:
        every = int(progress_every if progress_every is not None else self.cfg["log"]["progress_every_n"])
        while max_frames is None or self.n_frames < int(max_frames):
            r = self.step()
            if r is None:
                break
            if every > 0 and self.n_frames % every == 0:
                if self.smpl is not None and self.smpl_only:
                    sp = self._smpl_last_published
                    sv = self._smpl_log["veto"][-1] if self._smpl_log["veto"] else ""
                    sm = self._smpl_log["step_ms"][-1] if self._smpl_log["step_ms"] else math.nan
                    st_str = sp.status if sp is not None else "no_valid_reference"
                    print(f"frame {self.n_frames} seq {r.seq}: {r.skeleton.tracking_state} -> {st_str}"
                          f"{'' if not sv else ' (' + sv + ')'}; perception {r.stage_ms['perception']:.1f} "
                          f"ms, smpl {sm:.1f} ms, total {r.stage_ms['total']:.1f} ms", flush=True)
                elif self.roban is not None and self.roban_only:
                    rp = self._roban_last_published
                    rv = self._roban_log["veto"][-1] if self._roban_log["veto"] else ""
                    rm = self._roban_log["step_ms"][-1] if self._roban_log["step_ms"] else math.nan
                    st_str = rp.status if rp is not None else "no_valid_reference"
                    print(f"frame {self.n_frames} seq {r.seq}: {r.skeleton.tracking_state} -> {st_str}"
                          f"{'' if not rv else ' (' + rv + ')'}; perception {r.stage_ms['perception']:.1f} "
                          f"ms, roban_s17 {rm:.1f} ms, total {r.stage_ms['total']:.1f} ms", flush=True)
                else:
                    sm_txt = (f", smpl {self._smpl_log['step_ms'][-1]:.1f} ms"
                              if (self.smpl is not None and self._smpl_log["step_ms"]) else "")
                    print(f"frame {self.n_frames} seq {r.seq}: {r.skeleton.tracking_state} -> {r.published.status}"
                          f"{'' if r.veto is None else ' (' + r.veto + ')'}; perception {r.stage_ms['perception']:.1f} "
                          f"ms, retarget {r.stage_ms['retarget']:.1f} ms{sm_txt}, total {r.stage_ms['total']:.1f} ms",
                          flush=True)
        return self.summary()

    # -- logging -------------------------------------------------------------------------------------------------------
    def _append_log(self, bundle, k2d, sk, gate, ref, pub, veto, stage, t_done) -> None:
        L = self._log
        n = len(self.rig.serials)
        tri = self.pipeline.last_triangulation
        flt = self.pipeline.last_filter
        dg = getattr(self.retargeter, "last_diagnostics", None)
        obs = getattr(dg, "calibration", None)
        info = getattr(self.tap.inner, "last_info", {}) or {}
        L["seq"].append(int(sk.seq))
        L["t_capture_s"].append(float(sk.t_capture_s))
        L["t_host_rx_s"].append(float(bundle.t_host_rx_s))
        L["t_host_publish_s"].append(float(pub.t_host_publish_s))
        L["t_host_done_s"].append(float(t_done))
        L["uvc"].append(np.asarray(k2d.uvc, dtype=np.float64))
        L["boxes_xyxy"].append(np.full((n, 4), np.nan) if k2d.boxes_xyxy is None
                               else np.asarray(k2d.boxes_xyxy, dtype=np.float64))
        L["valid_cams"].append(np.asarray(bundle.valid_cam_mask, dtype=bool))
        L["points_m"].append(np.asarray(sk.points_m, dtype=np.float64))
        L["valid"].append(np.asarray(sk.valid, dtype=bool))
        L["n_views"].append(np.asarray(sk.n_views, dtype=np.int16))
        L["reproj_px"].append(np.asarray(sk.reproj_px, dtype=np.float64))
        L["covariance_m2"].append(
            np.full((NUM_KEYPOINTS, 3, 3), np.nan, dtype=np.float32)
            if sk.covariance_m2 is None else np.asarray(sk.covariance_m2, dtype=np.float32)
        )
        L["fresh"].append(np.asarray(flt.fresh, dtype=bool) if flt is not None else np.zeros(NUM_KEYPOINTS, bool))
        L["tri_status"].append(np.asarray(tri.status, dtype=np.int8) if tri is not None
                               else np.full(NUM_KEYPOINTS, -1, np.int8))
        L["tracking_state"].append(sk.tracking_state)
        L["gate_phase"].append("" if gate is None else gate.phase)
        L["gate_accepted"].append(bool(gate is not None and gate.accepted))
        L["gate_reasons"].append("" if gate is None else "+".join(gate.reasons))
        L["gate_event"].append("" if gate is None or gate.calibration_event is None else gate.calibration_event)
        L["gate_calibration_sample"].append(bool(gate is not None and gate.calibration_sample))
        L["gate_not_ok"].append(-1 if gate is None else int(gate.consecutive_not_ok))
        L["rt_status"].append(ref.status)
        L["rt_reasons"].append("" if dg is None else "+".join(str(r) for r in getattr(dg, "reasons", ())))
        L["rt_held"].append("" if dg is None else "+".join(str(h) for h in getattr(dg, "held_groups", ())))
        L["rt_calib_state"].append("" if obs is None else obs.state)
        L["rt_calib_reasons"].append("" if obs is None else "+".join(obs.reasons))
        L["rt_calib_sample"].append(bool(obs is not None and obs.sample_accepted))
        L["rt_just_calibrated"].append(bool(obs is not None and obs.just_calibrated))
        L["rt_recalibrated"].append("" if obs is None or obs.recalibrated is None else str(obs.recalibrated))
        L["rt_solve_ms"].append(math.nan if dg is None else float(getattr(dg, "solve_ms", math.nan)))
        # keypoint_ik: ik_task_cost; GMR: final task error of stage 2 (task_error[1]); NaN when not reported
        cost = getattr(dg, "ik_task_cost", None)
        if cost is None:
            te = getattr(dg, "task_error", None)
            cost = te[-1] if isinstance(te, (tuple, list)) and te else math.nan
        L["rt_ik_cost"].append(math.nan if dg is None else float(cost))
        L["pub_status"].append(pub.status)
        L["pub_source"].append(pub.source)
        L["veto"].append("" if veto is None else veto)
        L["q36_rt"].append(ref.to_q36())
        L["dq35_rt"].append(ref.to_dq35())
        L["q36_pub"].append(pub.to_q36())
        L["dq35_pub"].append(pub.to_dq35())
        L["packed_pub"].append(pack_reference(pub))
        L["prior_seq"].append(int(self.tap.last_prior_seq))
        L["prior_kind"].append(str(self.tap.last_prior_kind))
        L["detector_calls"].append(int(info.get("detector_calls", -1)))
        L["crop_source"].append("|".join(str(s) for s in info.get("crop_source", [])))
        L["policy_reasons"].append("|".join(str(s) for s in info.get("reasons", [])))
        L["stage_ms"].append(None)
        if gate is not None and gate.calibration_event is not None:
            self.calibration_events.append({"who": "perception_gate", "event": gate.calibration_event,
                                            "seq": int(sk.seq), "t_capture_s": float(sk.t_capture_s)})
        if obs is not None and (obs.just_calibrated or obs.recalibrated):
            self.calibration_events.append({"who": "retargeter", "event": "complete" if obs.just_calibrated
                                            else f"restart:{obs.recalibrated}", "seq": int(sk.seq),
                                            "t_capture_s": float(sk.t_capture_s)})

    def log_arrays(self) -> dict[str, np.ndarray]:
        """Per-frame log as numpy arrays (LOG_FIELDS + cmp_<name>_* of each comparison retargeter; strings as unicode
        arrays, never pickled objects)."""
        out = log_lists_to_arrays(self._log, n_cams=len(self.rig.serials))
        for name, L in self._cmp_log.items():
            n = len(L["q36"])
            out[f"cmp_{name}_q36"] = np.array(L["q36"], dtype=np.float64).reshape(n, 7 + N_JOINTS)
            for key in ("rt_status", "pub_status", "veto", "reasons", "held"):
                out[f"cmp_{name}_{key}"] = np.array(L[key], dtype=str) if n else np.zeros(0, dtype="<U1")
            out[f"cmp_{name}_step_ms"] = np.array(L["step_ms"], dtype=np.float64)
        if self.smpl is not None:
            L = self._smpl_log
            n = min(len(v) for v in L.values())
            out["smpl_vec_rt"] = np.array(L["vec_rt"][:n], dtype=np.float64).reshape(n, SMPL_VECTOR_SIZE)
            out["smpl_vec_pub"] = np.array(L["vec_pub"][:n], dtype=np.float64).reshape(n, SMPL_VECTOR_SIZE)
            for key in ("rt_status", "pub_status", "veto", "held"):
                out[f"smpl_{key}"] = np.array(L[key][:n], dtype=str) if n else np.zeros(0, dtype="<U1")
            out["smpl_step_ms"] = np.array(L["step_ms"][:n], dtype=np.float64)
            out["smpl_t_host_publish_s"] = np.array(L["t_host_publish_s"][:n], dtype=np.float64)
        if self.roban is not None:
            from ..contracts.roban import N_ROBAN_JOINTS
            L = self._roban_log
            n = min(len(v) for v in L.values())
            out["roban_q28_rt"] = np.array(L["q28_rt"][:n], dtype=np.float64).reshape(n, 7 + N_ROBAN_JOINTS)
            out["roban_q28_pub"] = np.array(L["q28_pub"][:n], dtype=np.float64).reshape(n, 7 + N_ROBAN_JOINTS)
            for key in ("rt_status", "pub_status", "veto", "held"):
                out[f"roban_{key}"] = np.array(L[key][:n], dtype=str) if n else np.zeros(0, dtype="<U1")
            out["roban_step_ms"] = np.array(L["step_ms"][:n], dtype=np.float64)
            out["roban_t_host_publish_s"] = np.array(L["t_host_publish_s"][:n], dtype=np.float64)
        return out

    def summary(self) -> dict:
        log = self.log_arrays()
        out = analyse_log(log, fps=self.fps, cfg=self.cfg, retarget_calibration=_calibration_dict(self.retargeter),
                          gate_reference=self.pipeline.gate.reference)
        out["retargeter"] = self.retargeter_name
        out["retargeters"] = analyse_retargeters(
            log, fps=self.fps, cfg=self.cfg, main=self.retargeter_name, compare=self.compare_names,
            calibrations={self.retargeter_name: _calibration_dict(self.retargeter),
                          **{n: _calibration_dict(r) for n, r in zip(self.compare_names, self.compare)}})
        out["label"] = LABEL
        if self.smpl is not None and "smpl_step_ms" in log:
            sst = log["smpl_pub_status"]
            out["smpl_stream"] = {"bus": self.smpl_bus_name, "step_ms": M.latency_summary(list(log["smpl_step_ms"]))
                                  if log["smpl_step_ms"].size else None,
                                  "published_tracking_share": float(np.mean(np.isin(sst, VALID_TRACKING_STATUS)))
                                  if sst.size else math.nan,
                                  "pub_status": dict(Counter(sst.tolist())), "veto": dict(Counter(
                                      v for v in log["smpl_veto"].tolist() if v))}
        if self.roban is not None and "roban_step_ms" in log:
            rst = log["roban_pub_status"]
            roban_extra = _analyse_roban_stream(log)
            out["roban_stream"] = {"bus": self.roban_bus_name, "step_ms": M.latency_summary(list(log["roban_step_ms"]))
                                   if log["roban_step_ms"].size else None,
                                   "published_tracking_share": float(np.mean(np.isin(rst, VALID_TRACKING_STATUS)))
                                   if rst.size else math.nan,
                                   "pub_status": dict(Counter(rst.tolist())), "veto": dict(Counter(
                                       v for v in log["roban_veto"].tolist() if v)),
                                   "calibration": _calibration_dict(self.roban),
                                   **roban_extra}
        out["process"] = self.describe()
        out["calibration_events"] = list(self.calibration_events)
        out["publish_calls"] = {"frames": self.n_frames, "publish_calls": self.n_publish_calls,
                                "per_frame": (self.n_publish_calls / self.n_frames) if self.n_frames else math.nan,
                                "close_hold": self.close_hold}
        src_stats = self.source.stats() if hasattr(self.source, "stats") else {}
        out["source_stats"] = src_stats
        out["video_capture_ms"] = M.latency_summary(self.video_capture_ms) if self.video_capture_ms else None
        out["wall_s"] = (self.t_wall1 - self.t_wall0) if self.t_wall0 is not None and self.t_wall1 else math.nan
        return out

    def describe(self) -> dict:
        b = self.tap.inner
        return {
            "backend": self.backend_label, "backend_name": self.tap.name, "simulated_2d": self.simulated_2d,
            "providers": getattr(b, "providers", None), "pose_model": getattr(b, "pose_model", None),
            "model_paths": getattr(b, "model_paths", None), "trt": getattr(b, "trt_info", None),
            "detection_policy": getattr(getattr(b, "policy", None), "mode", None),
            "filter_mode": self.pipeline.filter_mode,
            "one_euro": {k: self.perception_cfg["temporal_filter"]["one_euro"].get(k)
                         for k in ("min_cutoff_hz", "beta_s_per_m", "derivative_cutoff_hz")},
            "retargeter": self.retargeter_name,
            "compare_retargeters": list(self.compare_names),
            "validate": self.validate, "publish_veto_streak_frames": self.streak_frames,
            "bus": self.bus_name, "owns_publisher": self.owns_publisher,
            "smpl_stream": None if self.smpl is None else {
                "retargeter": str(getattr(self.smpl, "name", "smpl_ik")),
                "output_shape_mode": getattr(self.smpl, "output_shape_mode", None),
                "smpl_only": self.smpl_only,
                "bus": self.smpl_bus_name,
            },
            "roban_stream": None if self.roban is None else {
                "retargeter": str(getattr(self.roban, "name", "keypoint_ik")),
                "roban_only": self.roban_only,
                "bus": self.roban_bus_name,
            },
            "source": self.source.info() if hasattr(self.source, "info") else {"type": type(self.source).__name__},
            "fps_nominal": self.fps, "host_rx_comparable": self.host_rx_comparable, "init_s": dict(self.init_s),
            "initial_prior": None if self.initial_prior is None else {
                "seq": int(self.initial_prior.seq), "backend": self.initial_prior.backend,
                "tracking_state": self.initial_prior.tracking_state,
                "valid_points": int(np.count_nonzero(self.initial_prior.valid))},
            "multi_person": "single-person 2D backend with guarded re-acquisition; the old multi-person association "
                            "(g1_imitation S1b) is NOT ported",
        }

    def write_outputs(self, run_dir: str | Path, summary: dict | None = None) -> Path:
        """log.npz + summary.json into run_dir (created). Returns run_dir."""
        d = Path(run_dir)
        d.mkdir(parents=True, exist_ok=True)
        log = self.log_arrays()
        extra = {"camera_serials": np.array(self.rig.serials), "stage_keys": np.array(STAGE_KEYS),
                 "rig_P": self.rig.P, "rig_K": self.rig.K, "fps_nominal": np.array(self.fps),
                 "label": np.array(LABEL), "status_codes_json": np.array(json.dumps(REFERENCE_STATUS_CODES))}
        # written to temporary names and renamed: an interrupted write never leaves a log.npz that looks complete
        tmp = d / "log.npz.partial.npz"
        np.savez_compressed(tmp, **log, **extra)
        os.replace(tmp, d / "log.npz")
        s = self.summary() if summary is None else summary
        tmp_s = d / "summary.json.partial"
        tmp_s.write_text(json.dumps(_jsonable(s), indent=1), encoding="utf-8")
        os.replace(tmp_s, d / "summary.json")
        return d

    # -- shutdown ------------------------------------------------------------------------------------------------------
    def close(self) -> None:
        """Final HOLD if the last published reference was trackable, then close an owned publisher and the source."""
        if self.closed:
            return
        self.closed = True
        try:
            last = self._last_published
            if self.publisher is not None and last is not None and last.status in VALID_TRACKING_STATUS:
                hold = hold_reference(last, last, "no_valid_reference")
                pub = self.publisher.publish(hold)
                self.n_publish_calls += 1
                self.close_hold = {"seq": int(pub.seq), "t_host_publish_s": float(pub.t_host_publish_s),
                                   "t_host_done_s": host_now_s(), "packed": pack_reference(pub).tolist()}
            slast = self._smpl_last_published
            if self.smpl_publisher is not None and slast is not None and slast.status in VALID_TRACKING_STATUS:
                self.smpl_publisher.publish(smpl_hold_reference(slast, slast, "no_valid_reference"))
            rlast = self._roban_last_published
            if self.roban_publisher is not None and rlast is not None and rlast.status in VALID_TRACKING_STATUS:
                self.roban_publisher.publish(hold_reference(rlast, rlast, "no_valid_reference"))
        finally:
            try:
                if self.owns_publisher and self.publisher is not None:
                    self.publisher.close()
                if self.owns_smpl_publisher and self.smpl_publisher is not None:
                    self.smpl_publisher.close()
                if self.owns_roban_publisher and self.roban_publisher is not None:
                    self.roban_publisher.close()
            finally:
                if hasattr(self.source, "close"):
                    self.source.close()

    def __enter__(self) -> "VisionProcess":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _warm_retargeter(rt) -> float:
    """Run a throw-away copy of the retargeter on a synthetic standing skeleton (process-level warm-up of mink / DAQP /
    scipy code paths) so the first real frames are not timed cold. The real retargeter's state is untouched."""
    import copy as _copy
    from ..perception_3d.synthetic import synthesize_human_27_pose
    t0 = time.perf_counter()
    try:
        tmp = type(rt)(_copy.deepcopy(rt.cfg), spec=rt.spec, model=rt.model)
    except (TypeError, AttributeError):         # injected test doubles / retargeters without that constructor
        return 0.0
    X = synthesize_human_27_pose()
    for k in range(45):
        sk = Skeleton3D(seq=k, t_capture_s=(k + 1) / 30.0, points_m=X, valid=np.ones(NUM_KEYPOINTS, bool),
                        n_views=np.full(NUM_KEYPOINTS, 3), reproj_px=np.full(NUM_KEYPOINTS, 1.0),
                        tracking_state="OK", filtered="none", backend="synthetic:warmup")
        tmp.step(sk)
    return time.perf_counter() - t0


def _calibration_dict(rt) -> dict | None:
    cal = getattr(rt, "calibration", None)
    res = getattr(cal, "result", None)
    out = None
    if res is not None:
        out = {"scale": float(res.scale), "floor_offset_m": float(res.floor_offset_m), "n_samples": int(res.n_samples),
               "t_start_s": float(res.t_start_s), "t_end_s": float(res.t_end_s),
               "standing_hip_height_m": float(res.standing_hip_height_m), "torso_length_m": float(res.torso_length_m),
               "human_leg_length_m": float(res.human_leg_length_m), "robot_leg_length_m": float(res.robot_leg_length_m),
               "segment_lengths_m": {k: float(v) for k, v in res.segment_lengths_m.items()},
               "segment_sample_counts": {k: int(v) for k, v in res.segment_sample_counts.items()}}
    if cal is not None:
        out = dict(out or {}, state=getattr(cal, "state", None), n_restarts=int(getattr(cal, "n_restarts", 0)),
                   n_gap_restarts=int(getattr(cal, "n_gap_restarts", 0)),
                   last_restart_reason=getattr(cal, "last_restart_reason", None))
    return out


# ---- per-frame log ----------------------------------------------------------------------------------------------------
# name -> (dtype, per-frame shape with "N" = number of cameras, or None for scalars / text)
LOG_SPECS: dict[str, tuple[str, tuple | None]] = {
    "seq": ("int64", None), "t_capture_s": ("float64", None), "t_host_rx_s": ("float64", None),
    "t_host_publish_s": ("float64", None), "t_host_done_s": ("float64", None),
    "uvc": ("float64", ("N", NUM_KEYPOINTS, 3)), "boxes_xyxy": ("float64", ("N", 4)), "valid_cams": ("bool", ("N",)),
    "points_m": ("float64", (NUM_KEYPOINTS, 3)), "valid": ("bool", (NUM_KEYPOINTS,)),
    "n_views": ("int16", (NUM_KEYPOINTS,)), "reproj_px": ("float64", (NUM_KEYPOINTS,)),
    "covariance_m2": ("float32", (NUM_KEYPOINTS, 3, 3)),
    "fresh": ("bool", (NUM_KEYPOINTS,)), "tri_status": ("int8", (NUM_KEYPOINTS,)),
    "tracking_state": ("str", None), "gate_phase": ("str", None), "gate_accepted": ("bool", None),
    "gate_reasons": ("str", None), "gate_event": ("str", None), "gate_calibration_sample": ("bool", None),
    "gate_not_ok": ("int64", None), "rt_status": ("str", None), "rt_reasons": ("str", None), "rt_held": ("str", None),
    "rt_calib_state": ("str", None), "rt_calib_reasons": ("str", None), "rt_calib_sample": ("bool", None),
    "rt_just_calibrated": ("bool", None), "rt_recalibrated": ("str", None), "rt_solve_ms": ("float64", None),
    "rt_ik_cost": ("float64", None), "pub_status": ("str", None), "pub_source": ("str", None), "veto": ("str", None),
    "q36_rt": ("float64", (7 + N_JOINTS,)), "dq35_rt": ("float64", (6 + N_JOINTS,)),
    "q36_pub": ("float64", (7 + N_JOINTS,)), "dq35_pub": ("float64", (6 + N_JOINTS,)),
    "packed_pub": ("float64", (REFERENCE_PACKED_SIZE,)), "prior_seq": ("int64", None), "prior_kind": ("str", None),
    "detector_calls": ("int64", None), "crop_source": ("str", None), "policy_reasons": ("str", None),
    "stage_ms": ("float64", (len(STAGE_KEYS),)),
}
LOG_FIELDS = tuple(LOG_SPECS)


def log_lists_to_arrays(lists: dict, *, n_cams: int) -> dict[str, np.ndarray]:
    """Per-frame lists -> arrays. All fields are cut to the shortest list: an interrupt (SIGINT) inside one frame's
    append leaves that frame partially logged, and it is dropped instead of misaligning the fields."""
    out = {}
    n_min = min((len(lists[name]) for name in LOG_SPECS), default=0)
    for name, (dtype, shape) in LOG_SPECS.items():
        v = lists[name][:n_min]
        if dtype == "str":
            out[name] = np.array(v, dtype=str) if v else np.zeros(0, dtype="<U1")
        elif shape is None:
            out[name] = np.array(v, dtype=dtype)
        else:
            tail = tuple(n_cams if s == "N" else s for s in shape)
            out[name] = np.stack(v).astype(dtype) if v else np.zeros((0,) + tail, dtype=dtype)
    return out


def load_log(path: str | Path) -> dict[str, np.ndarray]:
    """log.npz of a run (no pickled objects are ever loaded)."""
    with np.load(Path(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _jsonable(o):
    """JSON-safe copy: numpy scalars / arrays to Python, NaN -> None (unknown), +-inf -> "inf" / "-inf"."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path: str | Path, obj) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_jsonable(obj), indent=1, allow_nan=False), encoding="utf-8")
    return p


# ---- analysis helpers (offline; zero-phase filters are analysis tools, never in the data path) -------------------------
def _fractions(values) -> dict:
    c = Counter(str(v) for v in values)
    n = max(1, sum(c.values()))
    return {k: {"frames": c[k], "fraction": c[k] / n} for k in sorted(c)}


def _counts(strings, sep: str = "+", drop=("",)) -> dict:
    c = Counter()
    for s in strings:
        for tok in str(s).split(sep):
            if tok not in drop:
                c[tok] += 1
    return dict(c.most_common())


def _runs(mask: np.ndarray, t: np.ndarray, max_gap_s: float, min_len: int) -> list[tuple[int, int]]:
    """[a, b) index runs where mask holds and consecutive capture times are <= max_gap_s apart (length >= min_len)."""
    out, a = [], None
    for k in range(len(mask)):
        if mask[k] and a is not None and t[k] - t[k - 1] <= max_gap_s:
            continue
        if a is not None and k - a >= min_len:
            out.append((a, k))
        a = k if mask[k] else None
    if a is not None and len(mask) - a >= min_len:
        out.append((a, len(mask)))
    return out


def _joint_jitter(q29: np.ndarray, run_list, fs: float, groups: dict, cutoff_hz: float) -> dict:
    if not run_list or not math.isfinite(fs) or cutoff_hz >= 0.5 * fs:
        return {"n_runs": 0, "n_samples": 0}
    sq = np.zeros(q29.shape[1])
    n = 0
    diffs = []
    for a, b in run_list:
        x = q29[a:b]
        sq += M.rms_above_cutoff(x, fs, cutoff_hz) ** 2 * (b - a)
        n += b - a
        diffs.append(np.abs(np.diff(x, axis=0)))
    rms = np.sqrt(sq / n)
    p99 = np.percentile(np.concatenate(diffs, axis=0), 99, axis=0)
    out = {"n_runs": len(run_list), "n_samples": int(n), "cutoff_hz": cutoff_hz, "fs_hz": fs,
           "run_lengths": [int(b - a) for a, b in run_list], "groups": {}}
    for g, idx in groups.items():
        out["groups"][g] = {"rms_above_cutoff_rad": float(np.sqrt(np.mean(rms[idx] ** 2))),
                            "frame_jump_p99_rad": float(np.max(p99[idx]))}
    out["all_joints"] = {"rms_above_cutoff_rad": float(np.sqrt(np.mean(rms ** 2))),
                         "frame_jump_p99_rad": float(np.max(p99))}
    return out


def _point_jitter(points: np.ndarray, ok: np.ndarray, t: np.ndarray, fs: float, cutoff_hz: float, min_len: int,
                  max_gap_s: float) -> dict:
    """Per body group: RMS (over its keypoints) of the 3D residual above cutoff_hz (mm) on runs where the point is
    measured in consecutive frames."""
    out = {}
    if not math.isfinite(fs) or cutoff_hz >= 0.5 * fs:
        return out
    for g, names in BODY_GROUPS.items():
        sq, n = 0.0, 0
        for j in indices(names):
            for a, b in _runs(ok[:, j], t, max_gap_s, min_len):
                r = M.rms_above_cutoff(points[a:b, j], fs, cutoff_hz)      # (3,) per axis
                sq += float(np.sum(r ** 2)) * (b - a)
                n += b - a
        out[g] = {"rms_above_cutoff_mm": 1e3 * math.sqrt(sq / n) if n else math.nan, "n_samples": int(n)}
    return out


def _bone_lengths(points: np.ndarray, ok: np.ndarray) -> dict[str, np.ndarray]:
    out = {}
    for name, (a, b) in BONES.items():
        ia, ib = KP[a], KP[b]
        L = np.linalg.norm(points[:, ib] - points[:, ia], axis=1)
        out[name] = np.where(ok[:, ia] & ok[:, ib], L, np.nan)
    return out


def _summary(values) -> dict:
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "p50": math.nan, "p90": math.nan, "p99": math.nan, "max": math.nan, "mean": math.nan}
    p50, p90, p99 = np.percentile(v, [50, 90, 99])
    return {"n": int(v.size), "p50": float(p50), "p90": float(p90), "p99": float(p99), "max": float(v.max()),
            "mean": float(v.mean())}


def _stage_summary(values) -> dict:
    s = M.latency_summary(values)
    return {k: s[k] for k in ("n", "p50", "p95", "p99", "max", "mean")}


def _mid_hip(points: np.ndarray, valid: np.ndarray) -> np.ndarray:
    lh, rh = KP["left_hip"], KP["right_hip"]
    m = 0.5 * (points[:, lh] + points[:, rh])
    return np.where((valid[:, lh] & valid[:, rh])[:, None], m, np.nan)


def _joint_groups() -> dict[str, np.ndarray]:
    from ..contracts.robot_spec import load_robot_spec
    spec = load_robot_spec()
    return {g: spec.group_indices(g) for g in spec.groups}


def _analyse_roban_stream(log: dict) -> dict:
    """Summarize Roban S17 21-DoF joint step jumps, root yaw jumps, and limb-hold shares on tracking frames."""
    rst = log.get("roban_pub_status")
    q28 = log.get("roban_q28_pub")
    held = log.get("roban_held")
    if rst is None or rst.size == 0 or q28 is None or q28.ndim != 2 or q28.shape[1] < 28:
        return {"joint_jumps_deg": {"pairs": 0}, "held_shares_on_tracking": {}}
    trk = np.isin(rst, VALID_TRACKING_STATUS)
    n_trk = int(trk.sum())
    held_shares: dict[str, float] = {}
    if held is not None and n_trk > 0:
        tok_counts: Counter[str] = Counter()
        no_hold = 0
        for s in held[trk].tolist():
            if not s:
                no_hold += 1
            else:
                for tok in str(s).split("+"):
                    tok_counts[tok] += 1
        held_shares["no_hold"] = round(no_hold / n_trk, 4)
        for tok, cnt in tok_counts.most_common():
            held_shares[tok] = round(cnt / n_trk, 4)
    consec = trk[:-1] & trk[1:]
    n_pairs = int(consec.sum())
    jumps: dict[str, object] = {"pairs": n_pairs}
    if n_pairs > 0:
        q_deg = np.degrees(q28[:, 7:28])
        dq = np.abs(np.diff(q_deg, axis=0))[consec]  # (P, 21): 0..11 legs, 12 waist, 13..20 arms
        max_per_frame = np.nanmax(dq, axis=1)
        fin = max_per_frame[np.isfinite(max_per_frame)]
        if fin.size:
            jumps.update(
                p99_deg=round(float(np.percentile(fin, 99)), 2),
                max_deg=round(float(np.max(fin)), 2),
                frames_gt_15deg=int(np.sum(fin > 15.0)),
                frames_gt_30deg=int(np.sum(fin > 30.0)),
                legs_max_deg=round(float(np.nanmax(dq[:, :12])), 2),
                waist_max_deg=round(float(np.nanmax(dq[:, 12:13])), 2),
                arms_max_deg=round(float(np.nanmax(dq[:, 13:21])), 2),
            )
        quat = q28[:, 3:7]
        w, x, y, z_ = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        yaw = np.degrees(np.arctan2(2.0 * (w * z_ + x * y), 1.0 - 2.0 * (y * y + z_ * z_)))
        dyaw = np.abs(((np.diff(yaw) + 180.0) % 360.0) - 180.0)[consec]
        dyaw_f = dyaw[np.isfinite(dyaw)]
        if dyaw_f.size:
            jumps["root_yaw_max_deg"] = round(float(np.max(dyaw_f)), 2)
            jumps["root_yaw_gt_15deg"] = int(np.sum(dyaw_f > 15.0))
    return {"joint_jumps_deg": jumps, "held_shares_on_tracking": held_shares}


def _longest_true_run(mask: np.ndarray) -> tuple[int, int]:
    """(start, length) of the longest run of True (length 0 if none)."""
    best, cur, start = (0, 0), 0, 0
    for k, m in enumerate(np.asarray(mask, dtype=bool)):
        if m:
            if cur == 0:
                start = k
            cur += 1
            if cur > best[1]:
                best = (start, cur)
        else:
            cur = 0
    return best


def _calibration_analysis(log: dict, retarget_calibration: dict | None, gate_reference: dict | None) -> dict:
    seq, t = log["seq"], log["t_capture_s"]
    out: dict = {}
    # retargeter (operator calibration of 重构方案 §4.2.2; it gates every 'tracking' reference)
    done = np.flatnonzero(log["rt_just_calibrated"])
    restarts = [(int(seq[k]), str(r)) for k, r in enumerate(log["rt_recalibrated"]) if r]
    samples = np.asarray(log["rt_calib_sample"], dtype=bool)
    s0, slen = _longest_true_run(samples)
    rt = {"completed": bool(done.size), "restarts": restarts[:50], "n_restarts_logged": len(restarts),
          "sample_frames": int(samples.sum()),
          "longest_consecutive_sample_run": {"frames": int(slen), "first_seq": int(seq[s0]) if slen else None,
                                             "span_s": float(t[s0 + slen - 1] - t[s0]) if slen else 0.0},
          "result": retarget_calibration}
    if done.size:
        k = int(done[0])
        rt.update(first_completion={"frame_index": k, "seq": int(seq[k]), "t_capture_s": float(t[k])},
                  completions=[int(seq[i]) for i in done])
    not_cal = log["rt_calib_state"] != "calibrated"
    rt["reasons_while_not_calibrated"] = _counts(log["rt_calib_reasons"][not_cal])
    rt["frames_not_calibrated"] = int(not_cal.sum())
    out["retargeter"] = rt
    # perception plausibility gate (its own standing calibration; frames are never OK before it completes)
    gdone = np.flatnonzero(log["gate_event"] == "complete")
    gs = np.asarray(log["gate_calibration_sample"], dtype=bool)
    g0, glen = _longest_true_run(gs)
    g = {"completed": bool(gdone.size), "events": [(int(seq[k]), str(e)) for k, e in enumerate(log["gate_event"])
                                                   if e][:50],
         "sample_frames": int(gs.sum()), "longest_consecutive_sample_run": {
             "frames": int(glen), "first_seq": int(seq[g0]) if glen else None,
             "span_s": float(t[g0 + glen - 1] - t[g0]) if glen else 0.0},
         "reference_medians": gate_reference}
    if gdone.size:
        k = int(gdone[0])
        g["first_completion"] = {"frame_index": k, "seq": int(seq[k]), "t_capture_s": float(t[k])}
    calibrating = log["gate_phase"] == "calibrating"
    g["reasons_while_calibrating"] = _counts(log["gate_reasons"][calibrating])
    g["frames_calibrating"] = int(calibrating.sum())
    out["perception_gate"] = g
    trk = np.flatnonzero(log["pub_status"] == "tracking")
    out["first_published_tracking"] = None if trk.size == 0 else {
        "frame_index": int(trk[0]), "seq": int(seq[trk[0]]), "t_capture_s": float(t[trk[0]])}
    return out


def _identity_indicators(log: dict, fps: float, cfg: dict, retarget_calibration: dict | None,
                         gate_reference: dict | None) -> dict:
    thr = float(cfg["metrics"]["pelvis_jump_m"])
    pts, valid, seq, t = log["points_m"], log["valid"], log["seq"], log["t_capture_s"]
    mh = _mid_hip(pts, valid)
    fin = np.all(np.isfinite(mh), axis=1)
    max_gap = 1.5 / fps if math.isfinite(fps) and fps > 0 else math.inf
    steps, jumps, reacq = [], [], []
    last = None                                        # (index, mid-hip) of the last finite mid-hip
    for k in range(len(seq)):
        if not fin[k]:
            continue
        if last is not None:
            d = float(np.linalg.norm(mh[k] - last[1]))
            consecutive = (last[0] == k - 1) and (t[k] - t[k - 1] <= max_gap)
            if consecutive:
                steps.append(d)
                if d > thr:
                    jumps.append({"seq": int(seq[k]), "jump_m": d})
            else:
                reacq.append({"seq_before": int(seq[last[0]]), "seq_after": int(seq[k]), "gap_frames": int(k - last[0]),
                              "jump_m": d, "over_threshold": bool(d > thr)})
        last = (k, mh[k])
    out = {"pelvis_jump_threshold_m": thr,
           "consecutive_mid_hip_step_m": _summary(steps),
           "consecutive_jumps_over_threshold": {"count": len(jumps), "frames": jumps[:50]},
           "jumps_across_mid_hip_gaps": {"count": len(reacq), "over_threshold": int(sum(r["over_threshold"]
                                                                                     for r in reacq)),
                                         "gaps": reacq[:50]}}
    rcfg = load_config("retarget_keypoint_ik")["frame_plausibility"]
    lo, hi = float(rcfg["length_ratio_min"]), float(rcfg["length_ratio_max"])
    L = _bone_lengths(pts, valid)
    present = log["tracking_state"] != "LOST"
    for label, ref in (("vs_retargeter_calibration", None if retarget_calibration is None
                        else retarget_calibration.get("segment_lengths_m")),
                       ("vs_perception_gate_calibration", gate_reference)):
        if not ref:
            out[f"bone_outliers_{label}"] = {"available": False,
                                             "reason": "calibration never completed: no calibrated medians"}
            continue
        per_bone, any_out, n_checked = {}, np.zeros(len(seq), bool), np.zeros(len(seq), bool)
        for b, x in L.items():
            med = ref.get(b)
            if med is None or not med > 0:
                continue
            r = x / float(med)
            ok = present & np.isfinite(r)
            bad = ok & ((r < lo) | (r > hi))
            per_bone[b] = {"frames_checked": int(ok.sum()), "outlier_frames": int(bad.sum()),
                           "ratio": _summary(r[ok])}
            any_out |= bad
            n_checked |= ok
        out[f"bone_outliers_{label}"] = {"available": True, "ratio_range": [lo, hi],
                                         "frames_checked": int(n_checked.sum()),
                                         "frames_with_any_outlier": int(any_out.sum()),
                                         "first_outlier_seqs": [int(s) for s in seq[any_out][:30]],
                                         "per_bone": per_bone}
    out["note"] = ("indicators only: the 2D backend is single-person with guarded re-acquisition and the old "
                   "multi-person association (S1b) is not ported, so identity correctness is NOT claimed")
    return out


def analyse_log(log: dict, *, fps: float, cfg: dict, retarget_calibration: dict | None = None,
                gate_reference: dict | None = None) -> dict:
    """Run statistics from a per-frame log (LOG_FIELDS arrays). Offline analysis: zero-phase jitter filters."""
    n = int(len(log["seq"]))
    out: dict = {"n_frames": n, "fps_nominal": fps}
    if n == 0:
        return out
    t, seq = log["t_capture_s"], log["seq"]
    out["seq_range"] = [int(seq[0]), int(seq[-1])]
    out["t_capture_s_range"] = [float(t[0]), float(t[-1])]
    out["t_capture_strictly_increasing"] = bool(np.all(np.diff(t) > 0))
    st = log["stage_ms"]
    col = {k: st[:, i] for i, k in enumerate(STAGE_KEYS)}
    out["stage_ms"] = {k: _stage_summary(v) for k, v in col.items() if np.any(np.isfinite(v))}
    budget = float(cfg["metrics"]["frame_budget_ms"])
    pr, tot = col["perception_retarget"], col["total"]
    out["frame_budget"] = {
        "budget_ms": budget, "perception_plus_retarget_ms": _stage_summary(pr),
        "fraction_frames_perception_plus_retarget_within_budget": float(np.mean(pr <= budget)),
        "total_ms": _stage_summary(tot), "fraction_frames_total_within_budget": float(np.mean(tot <= budget)),
        "note": "perception + retarget = pipeline.process + retargeter.step wall time; total adds validation, publish "
                "and bookkeeping; decoding / reading the source is NOT included (stage source_wait, source_stats)"}
    v = col["validate"]
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = v / tot
    out["validate_overhead"] = {"validate_ms": _stage_summary(v), "fraction_of_total": _summary(frac),
                                "note": "FrameBundle + Keypoints2D + Skeleton3D + RobotReference (x2) validate() in "
                                        "this process; the bus publisher's own validate() is inside 'publish'"}
    out["tracking_state"] = _fractions(log["tracking_state"])
    out["retarget_status"] = _fractions(log["rt_status"])
    out["published_status"] = _fractions(log["pub_status"])
    out["published_source"] = _fractions(log["pub_source"])
    out["veto_reasons"] = _counts(log["veto"], sep="\x00")
    lost = log["tracking_state"] == "LOST"
    out["lost_published_tracking_frames"] = int(np.sum(lost & np.isin(log["pub_status"], VALID_TRACKING_STATUS)))
    out["gate_reason_counts"] = _counts(log["gate_reasons"])
    out["retarget_hold_reasons"] = _counts(log["rt_reasons"][log["rt_status"] == "no_valid_reference"])
    out["held_groups_in_retarget_tracking"] = _counts(log["rt_held"][log["rt_status"] == "tracking"])
    out["calibration"] = _calibration_analysis(log, retarget_calibration, gate_reference)
    # 2D / triangulation
    det = log["detector_calls"]
    out["detector"] = {"frames_with_detector": int(np.sum(det > 0)), "calls_total": int(np.sum(det[det > 0])),
                       "crop_sources": _counts(log["crop_source"], sep="|")}
    called = log["prior_kind"] != "not_called"
    ok_handoff = [bool(log["prior_seq"][k] == seq[k - 1]) for k in range(1, n) if called[k]]
    out["prior_handoff"] = {"backend_calls": int(called.sum()), "first_prior_kind": str(log["prior_kind"][0]),
                            "frames_after_first_with_previous_skeleton_as_prior": int(sum(ok_handoff)),
                            "frames_after_first_backend_called": len(ok_handoff),
                            "kinds": _counts(log["prior_kind"], sep="\x00")}
    from ..perception_3d.triangulation import STATUS_NAMES
    ts = log["tri_status"]
    out["triangulation_status_counts"] = {nm: int(np.sum(ts == c)) for c, nm in enumerate(STATUS_NAMES)}
    fresh_ok = log["valid"] & log["fresh"] & (log["n_views"] >= 2) & np.isfinite(log["reproj_px"])
    rp = log["reproj_px"]
    out["reprojection_px"] = {"all_fresh_points": _summary(rp[fresh_ok]), "groups": {
        g: _summary(rp[:, indices(names)][fresh_ok[:, indices(names)]]) for g, names in BODY_GROUPS.items()}}
    nv = log["n_views"][fresh_ok]
    out["supporting_views_of_fresh_points"] = {str(k): int(np.sum(nv == k)) for k in range(2, len(log["valid_cams"][0]) + 1)}
    out["valid_points_per_frame"] = _summary(log["valid"].sum(axis=1))
    # bone lengths
    L = _bone_lengths(log["points_m"], log["valid"])
    cv_out = {}
    for label, sel in (("skeleton_OK_frames", log["tracking_state"] == "OK"),
                       ("skeleton_not_LOST_frames", ~lost),
                       ("published_tracking_frames", log["pub_status"] == "tracking")):
        per = {}
        for b, x in L.items():
            y = x[sel]
            y = y[np.isfinite(y)]
            per[b] = {"n": int(y.size), "mean_m": float(y.mean()) if y.size else math.nan,
                      "cv": float(y.std() / y.mean()) if y.size >= 2 and y.mean() > 0 else math.nan}
        cvs = [p["cv"] for p in per.values() if math.isfinite(p["cv"])]
        cv_out[label] = {"frames": int(sel.sum()), "median_cv_over_bones": float(np.median(cvs)) if cvs else math.nan,
                         "per_bone": per}
    out["bone_length_cv"] = cv_out
    # jitter
    fs = float(fps)
    cut = float(cfg["metrics"]["jitter_cutoff_hz"])
    min_run = int(cfg["metrics"]["jitter_min_run_frames"])
    max_gap = 1.5 / fs if math.isfinite(fs) and fs > 0 else math.inf
    groups = _joint_groups()
    trk = log["pub_status"] == "tracking"
    runs_pub = _runs(trk, t, max_gap, min_run)
    out["reference_jitter_published"] = _joint_jitter(log["q36_pub"][:, 7:], runs_pub, fs, groups, cut)
    if runs_pub and math.isfinite(fs) and cut < 0.5 * fs:
        sq, m = np.zeros(3), 0
        for a, b in runs_pub:
            sq += M.rms_above_cutoff(log["q36_pub"][a:b, 0:3], fs, cut) ** 2 * (b - a)
            m += b - a
        out["reference_jitter_published"]["root_pos_rms_above_cutoff_mm"] = (1e3 * np.sqrt(sq / m)).tolist()
    runs_rt = _runs(log["rt_status"] == "tracking", t, max_gap, min_run)
    out["reference_jitter_retargeter_output"] = _joint_jitter(log["q36_rt"][:, 7:], runs_rt, fs, groups, cut)
    out["keypoint_jitter_fresh_points"] = _point_jitter(log["points_m"], log["valid"] & log["fresh"], t, fs, cut,
                                                        min_run, max_gap)
    out["identity_switch_indicators"] = _identity_indicators(log, fs, cfg, retarget_calibration, gate_reference)
    return out


def _jump_fractions(q29: np.ndarray, trk: np.ndarray, t: np.ndarray, fps: float, thr: float) -> dict:
    """Fraction of consecutive (both tracking, <= 1.5 frame periods apart) frame pairs where any body (non-wrist) /
    wrist joint moves more than thr rad (tools/jitter_ablation.py definition, restricted to tracking pairs)."""
    from ..contracts.robot_spec import load_robot_spec
    spec = load_robot_spec()
    wr = np.concatenate([spec.group_indices("left_wrist"), spec.group_indices("right_wrist")])
    body = np.array([i for i in range(N_JOINTS) if i not in set(wr.tolist())])
    max_gap = 1.5 / fps if math.isfinite(fps) and fps > 0 else math.inf
    pair = trk[1:] & trk[:-1] & (np.diff(t) <= max_gap)
    if not pair.any():
        return {"pairs": 0, "threshold_rad": thr, "frames_body_jump": math.nan, "frames_wrist_jump": math.nan}
    d = np.abs(np.diff(q29, axis=0))[pair]
    return {"pairs": int(pair.sum()), "threshold_rad": thr,
            "frames_body_jump": float(np.mean(np.any(d[:, body] > thr, axis=1))),
            "frames_wrist_jump": float(np.mean(np.any(d[:, wr] > thr, axis=1))),
            "max_body_step_rad": float(d[:, body].max()), "max_wrist_step_rad": float(d[:, wr].max())}


def analyse_retargeters(log: dict, *, fps: float, cfg: dict, main: str, compare=(), calibrations: dict | None = None
                        ) -> dict:
    """Per retargeter on the SAME Skeleton3D stream: status fractions (raw and after the publish rule), reference
    jitter of its tracking runs (>5 Hz RMS per joint group, frame-jump p99), fraction of frame pairs with a body /
    wrist joint jump > metrics.joint_jump_rad, step time, calibration, and joint agreement with the main one. The main
    retargeter's numbers are those of the PUBLISHED reference; comparison retargeters were never published."""
    t = log["t_capture_s"]
    fs = float(fps)
    cut = float(cfg["metrics"]["jitter_cutoff_hz"])
    min_run = int(cfg["metrics"]["jitter_min_run_frames"])
    thr = float(cfg["metrics"].get("joint_jump_rad", 0.5))
    max_gap = 1.5 / fs if math.isfinite(fs) and fs > 0 else math.inf
    groups = _joint_groups()
    series = {main: (log["q36_pub"], log["rt_status"], log["pub_status"], log["stage_ms"][:, STAGE_KEYS.index(
        "retarget")])}
    for n in compare:
        series[n] = (log[f"cmp_{n}_q36"], log[f"cmp_{n}_rt_status"], log[f"cmp_{n}_pub_status"],
                     log[f"cmp_{n}_step_ms"])
    out: dict = {"main_published": main, "compare_never_published": list(compare),
                 "note": "same Skeleton3D stream for every retargeter (perception ran once); jitter on runs of "
                         "published-rule 'tracking' frames; raw references, no low-pass (the controller filters)"}
    for name, (q36, raw, pub, ms) in series.items():
        trk = np.asarray(pub) == "tracking"
        runs = _runs(trk, t, max_gap, min_run)
        out[name] = {"status_raw": _fractions(raw), "status_after_publish_rule": _fractions(pub),
                     "step_ms": _stage_summary(ms),
                     "jitter": _joint_jitter(q36[:, 7:], runs, fs, groups, cut),
                     "joint_jumps": _jump_fractions(q36[:, 7:], trk, t, fs, thr),
                     "calibration": (calibrations or {}).get(name)}
    for n in compare:
        a = np.asarray(log["pub_status"]) == "tracking"
        b = np.asarray(log[f"cmp_{n}_pub_status"]) == "tracking"
        both = a & b
        if both.any():
            dq = log["q36_pub"][both, 7:] - log[f"cmp_{n}_q36"][both, 7:]
            out[f"{main}_vs_{n}"] = {"frames_both_tracking": int(both.sum()),
                                     "joint_rmse_rad": float(np.sqrt(np.mean(dq ** 2))),
                                     "groups": {g: {"rmse_rad": float(np.sqrt(np.mean(dq[:, idx] ** 2))),
                                                    "p99_abs_rad": float(np.percentile(np.abs(dq[:, idx]), 99))}
                                                for g, idx in groups.items()},
                                     "root_z_diff_m_median": float(np.median(log["q36_pub"][both, 2]
                                                                             - log[f"cmp_{n}_q36"][both, 2]))}
        else:
            out[f"{main}_vs_{n}"] = {"frames_both_tracking": 0}
    return out


def compare_runs(log_a: dict, log_b: dict, *, labels=("A", "B")) -> dict:
    """Skeleton3D / reference agreement of two runs on the same frames (matched by seq). Distances in mm over points
    valid in both runs ('fresh' = measured this frame in both)."""
    common, ia, ib = np.intersect1d(log_a["seq"], log_b["seq"], return_indices=True)
    out: dict = {"labels": list(labels), "common_frames": int(common.size)}
    if common.size == 0:
        return out
    pa, pb = log_a["points_m"][ia], log_b["points_m"][ib]
    va, vb = log_a["valid"][ia], log_b["valid"][ib]
    fa, fb = log_a["fresh"][ia], log_b["fresh"][ib]
    d = 1e3 * np.linalg.norm(pa - pb, axis=2)
    for label, m in (("valid_in_both", va & vb), ("fresh_in_both", va & vb & fa & fb)):
        out[f"point_distance_mm_{label}"] = {"all": _summary(d[m]), "groups": {
            g: _summary(d[:, indices(n)][m[:, indices(n)]]) for g, n in BODY_GROUPS.items()}}
    sa, sb = log_a["tracking_state"][ia], log_b["tracking_state"][ib]
    out["tracking_state_agreement"] = float(np.mean(sa == sb))
    out["tracking_state_pairs"] = _counts([f"{x}|{y}" for x, y in zip(sa, sb)], sep="\x00")
    ua, ub = log_a["pub_status"][ia], log_b["pub_status"][ib]
    out["published_status_agreement"] = float(np.mean(ua == ub))
    both = (ua == "tracking") & (ub == "tracking")
    if both.any():
        dq = log_a["q36_pub"][ia][both, 7:] - log_b["q36_pub"][ib][both, 7:]
        out["published_joint_difference_rad_on_frames_both_tracking"] = {
            "frames": int(both.sum()), "rmse": float(np.sqrt(np.mean(dq ** 2))),
            "groups": {g: {"rmse": float(np.sqrt(np.mean(dq[:, idx] ** 2))),
                           "p99_abs": float(np.percentile(np.abs(dq[:, idx]), 99))} for g, idx in _joint_groups().items()}}
    return out


# ---- visible result: composite video (local only) ---------------------------------------------------------------------
_EDGE_IDX = tuple((KP[a], KP[b]) for a, b in SKELETON_EDGES)
_LEFT_IDX = {i for n, i in KP.items() if n.startswith("left_")}
_RIGHT_IDX = {i for n, i in KP.items() if n.startswith("right_")}
COL_LEFT, COL_RIGHT, COL_MID = (60, 200, 60), (40, 120, 255), (230, 230, 230)     # BGR: left green, right orange


def _edge_colour(a: int, b: int):
    if a in _LEFT_IDX and b in _LEFT_IDX:
        return COL_LEFT
    if a in _RIGHT_IDX and b in _RIGHT_IDX:
        return COL_RIGHT
    return COL_MID


def tile_size(image_wh: tuple[int, int], vcfg: dict) -> tuple[int, int]:
    """(w, h) of one camera tile: width from video.tile_wh, height from the camera aspect ratio (even numbers)."""
    w = int(vcfg["tile_wh"][0]) // 2 * 2
    h = int(round(w * image_wh[1] / image_wh[0])) // 2 * 2
    return w, h


def encode_camera_mosaic(bundle, k2d, vcfg: dict) -> bytes:
    """draw_camera_mosaic() JPEG-encoded in memory (quality video.jpeg_quality)."""
    import cv2
    sheet = draw_camera_mosaic(bundle, k2d, vcfg)
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, int(vcfg.get("jpeg_quality", 85))])
    if not ok:
        raise RuntimeError("JPEG encoding of the camera mosaic failed")
    return buf.tobytes()


def draw_camera_mosaic(bundle, k2d, vcfg: dict) -> np.ndarray:
    """2 x ceil(N/2) BGR mosaic of the bundle's views (tile size tile_size()) with the 2D keypoints and crop boxes
    drawn. Views marked invalid are dark with 'invalid'. Left limbs green, right orange."""
    import cv2
    from ..perception_3d.debayer import to_bgr8
    n = bundle.n_cams
    h0, w0 = int(bundle.images.shape[1]), int(bundle.images.shape[2])
    tw, th = tile_size((w0, h0), vcfg)
    sx, sy = tw / w0, th / h0
    cmin = float(vcfg["min_confidence"])
    cols = 2
    rows = (n + 1) // 2
    sheet = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    uvc = np.asarray(k2d.uvc)
    for i in range(n):
        r, c = divmod(i, cols)
        if bool(bundle.valid_cam_mask[i]):
            img = to_bgr8(np.asarray(bundle.images[i]), bundle.pixel_format)
            tile = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        else:
            tile = np.zeros((th, tw, 3), np.uint8)
            cv2.putText(tile, "invalid view", (10, th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1, cv2.LINE_AA)
        u = uvc[i]
        ok = (u[:, 2] >= cmin) & np.all(np.isfinite(u[:, :2]), axis=1)
        p = np.stack([u[:, 0] * sx, u[:, 1] * sy], axis=1)
        for a, b in _EDGE_IDX:
            if ok[a] and ok[b]:
                cv2.line(tile, (int(p[a, 0]), int(p[a, 1])), (int(p[b, 0]), int(p[b, 1])), _edge_colour(a, b), 1,
                         cv2.LINE_AA)
        for j in np.flatnonzero(ok):
            cv2.circle(tile, (int(p[j, 0]), int(p[j, 1])), 2, (0, 0, 255), -1, cv2.LINE_AA)
        if k2d.boxes_xyxy is not None and np.all(np.isfinite(k2d.boxes_xyxy[i])):
            x1, y1, x2, y2 = k2d.boxes_xyxy[i]
            cv2.rectangle(tile, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), (255, 160, 0), 1)
        cv2.putText(tile, str(bundle.camera_serials[i]), (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
    return sheet


def _view_camera(lookat: np.ndarray, distance: float, azimuth_deg: float, elevation_deg: float, wh: tuple[int, int],
                 fovy_deg: float):
    """Virtual pinhole camera with MuJoCo's free-camera convention (forward = (cos el cos az, cos el sin az, sin el),
    position = lookat - distance * forward), so the skeleton panel and the robot preview share a viewpoint."""
    from ..perception_3d.synthetic import look_at_rotation_w2c
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    pos = np.asarray(lookat, dtype=np.float64) - distance * fwd
    R = look_at_rotation_w2c(pos, lookat)
    f = 0.5 * wh[1] / math.tan(math.radians(fovy_deg) / 2.0)
    K = np.array([[f, 0.0, 0.5 * wh[0]], [0.0, f, 0.5 * wh[1]], [0.0, 0.0, 1.0]])
    return R, -R @ pos, K


def draw_skeleton_panel(points: np.ndarray, valid: np.ndarray, fresh: np.ndarray, wh: tuple[int, int], *,
                        lookat: np.ndarray, distance: float, azimuth_deg: float, elevation_deg: float,
                        fovy_deg: float = 45.0, title: str = "") -> np.ndarray:
    """Skeleton3D drawn from a virtual camera (floor grid z = 0 around the look-at point). Points held by the filter
    (valid, not fresh) are hollow; unknown points are not drawn."""
    import cv2
    w, h = int(wh[0]), int(wh[1])
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    R, t, K = _view_camera(lookat, distance, azimuth_deg, elevation_deg, (w, h), fovy_deg)

    def proj(X):
        xc = np.asarray(X, dtype=np.float64) @ R.T + t
        z = xc[..., 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            uv = (xc[..., :2] / z[..., None]) @ K[:2, :2].T + K[:2, 2]
        return uv, z

    cx, cy = float(lookat[0]), float(lookat[1])
    for s in np.arange(-2.0, 2.01, 0.5):
        for a, b in (((cx + s, cy - 2.0, 0.0), (cx + s, cy + 2.0, 0.0)), ((cx - 2.0, cy + s, 0.0), (cx + 2.0, cy + s, 0.0))):
            uv, z = proj(np.array([a, b]))
            if np.all(z > 0.05) and np.all(np.isfinite(uv)):
                cv2.line(img, tuple(int(v) for v in uv[0]), tuple(int(v) for v in uv[1]), (60, 60, 60), 1, cv2.LINE_AA)
    P = np.asarray(points, dtype=np.float64)
    ok = np.asarray(valid, dtype=bool) & np.all(np.isfinite(P), axis=1)
    uv, z = proj(np.where(ok[:, None], P, 0.0))
    ok &= (z > 0.05) & np.all(np.isfinite(uv), axis=1)
    for a, b in _EDGE_IDX:
        if ok[a] and ok[b]:
            cv2.line(img, (int(uv[a, 0]), int(uv[a, 1])), (int(uv[b, 0]), int(uv[b, 1])), _edge_colour(a, b), 2,
                     cv2.LINE_AA)
    fr = np.asarray(fresh, dtype=bool)
    for j in np.flatnonzero(ok):
        cv2.circle(img, (int(uv[j, 0]), int(uv[j, 1])), 3, (255, 255, 255), -1 if fr[j] else 1, cv2.LINE_AA)
    if title:
        cv2.putText(img, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    return img


def median_heading_rad(log: dict) -> float:
    """Median heading (yaw of the published root over 'tracking' frames; else of the hip line), NaN if unknown."""
    trk = np.flatnonzero(log["pub_status"] == "tracking")
    if trk.size:
        yaws = np.array([yaw_from_quat_wxyz(log["q36_pub"][k, 3:7]) for k in trk])
        return float(np.angle(np.mean(np.exp(1j * yaws))))
    lh, rh = KP["left_hip"], KP["right_hip"]
    ok = log["valid"][:, lh] & log["valid"][:, rh]
    if not ok.any():
        return math.nan
    lat = log["points_m"][ok, lh] - log["points_m"][ok, rh]
    yaws = np.arctan2(lat[:, 1], lat[:, 0]) - math.pi / 2.0
    return float(np.angle(np.mean(np.exp(1j * yaws))))


def render_run_video(log: dict, tiles: list[bytes], out_path: str | Path, *, model, fps: float, vcfg: dict,
                     run_label: str = "", work_dir: str | Path | None = None) -> dict:
    """Composite mp4: [camera mosaic + 2D keypoints | Skeleton3D | G1 kinematic preview of the PUBLISHED reference],
    one output frame per logged frame, header 'kinematic reference, not physics'. The robot panel is rendered by
    retargeting/preview.render_reference_video (MUJOCO_GL=egl) into robot_preview.mp4 and read back. Returns info."""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import cv2
    from ..retargeting.preview import render_reference_video
    n = int(len(log["seq"]))
    if n == 0 or len(tiles) != n:
        raise ValueError(f"need one camera tile per logged frame ({len(tiles)} tiles, {n} frames)")
    out = Path(out_path)
    work = Path(work_dir) if work_dir is not None else out.parent
    pw, ph = (int(v) for v in vcfg["panel_wh"])
    heading = median_heading_rad(log)
    az = (math.degrees(heading) if math.isfinite(heading) else 0.0) + float(vcfg["view_azimuth_offset_deg"])
    el = float(vcfg["preview_elevation_deg"])
    q_pub = log["q36_pub"].copy()
    for k in range(n):
        q_pub[k, 3:7] /= np.linalg.norm(q_pub[k, 3:7])
    preview = work / "robot_preview.mp4"
    t0 = time.perf_counter()
    render_reference_video(q_pub, preview, model=model, status=[str(s) for s in log["pub_status"]], fps=float(fps),
                           width=pw, height=ph, distance_m=float(vcfg["preview_distance_m"]), azimuth_deg=az,
                           elevation_deg=el)
    t_preview = time.perf_counter() - t0
    cap = cv2.VideoCapture(str(preview))
    first = cv2.imdecode(np.frombuffer(tiles[0], np.uint8), cv2.IMREAD_COLOR)
    mh, mw = first.shape[:2]
    H = max(mh, ph)
    hdr = int(vcfg.get("header_h", 36))
    W = mw + 2 * pw
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (W, H + hdr))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"cannot open video writer for {out}")
    mid = _mid_hip(log["points_m"], log["valid"])
    fin = np.all(np.isfinite(mid), axis=1)
    lookat_h = np.nanmedian(mid[fin], axis=0) if fin.any() else np.array([0.0, 0.0, 0.9])
    n_robot = 0
    t0 = time.perf_counter()
    try:
        for k in range(n):
            frame = np.zeros((H + hdr, W, 3), dtype=np.uint8)
            mosaic = cv2.imdecode(np.frombuffer(tiles[k], np.uint8), cv2.IMREAD_COLOR)
            frame[hdr:hdr + mosaic.shape[0], :mosaic.shape[1]] = mosaic
            if fin[k]:
                lookat_h = 0.9 * lookat_h + 0.1 * mid[k] if k else mid[k]
            look = np.array([lookat_h[0], lookat_h[1], 0.9])
            sk = draw_skeleton_panel(log["points_m"][k], log["valid"][k], log["fresh"][k], (pw, ph), lookat=look,
                                     distance=float(vcfg["skeleton_distance_m"]), azimuth_deg=az, elevation_deg=el,
                                     title=f"Skeleton3D {log['tracking_state'][k]} (hollow = held)")
            frame[hdr:hdr + ph, mw:mw + pw] = sk
            ok, rob = cap.read()
            if ok and rob is not None:
                n_robot += 1
                rob = cv2.resize(rob, (pw, ph)) if rob.shape[:2] != (ph, pw) else rob
                frame[hdr:hdr + ph, mw + pw:mw + 2 * pw] = rob
                cv2.putText(frame, "G1 published reference", (mw + pw + 8, hdr + ph - 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (255, 255, 255), 1, cv2.LINE_AA)
            pub, veto = str(log["pub_status"][k]), str(log["veto"][k])
            line1 = (f"KINEMATIC REFERENCE, NOT PHYSICS | {run_label} | seq {int(log['seq'][k])} "
                     f"t {float(log['t_capture_s'][k]):.3f} s")
            line2 = (f"skeleton {log['tracking_state'][k]} | retarget {log['rt_status'][k]} | published {pub}"
                     + (f" ({veto[:60]})" if veto else ""))
            colour = (60, 200, 60) if pub == "tracking" else ((40, 200, 230) if pub == "calibrating" else (60, 60, 230))
            cv2.putText(frame, line1, (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, line2, (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
        cap.release()
    return {"path": str(out), "frames": n, "robot_frames_read_back": n_robot, "size_wh": [W, H + hdr], "fps": fps,
            "azimuth_deg": az, "elevation_deg": el, "median_heading_rad": heading, "robot_preview": str(preview),
            "robot_preview_render_s": t_preview, "composite_s": time.perf_counter() - t0,
            "label": "kinematic reference, not physics (mj_kinematics of the published reference; no dynamics)"}


# ---- cross-runtime bus check (subscriber side runs in the ROBOT runtime: numpy + bus only) ----------------------------
def record_bus(name: str, out_path: str | Path, *, poll_hz: float, timeout_s: float, idle_after_close_s: float = 0.5,
               start_timeout_s: float = 120.0, max_polls: int | None = None, on_ready=None) -> dict:
    """Subscribe to bus `name` (ShmReferenceSubscriber, validate=True) and poll latest() at poll_hz until the publisher
    has been gone (segment closed / unlinked) for idle_after_close_s after at least one sample, or timeout_s.
    Records every poll (host time before / after, new-sample flag, sample index) and every NEW sample (packed 77
    values, read time) into out_path (.npz). A BusError (torn / invalid / undecodable sample) is recorded and the run
    continues, so it is counted instead of hidden. Returns a short dict (also stored in the npz as json)."""
    from ..bus.shm_seqlock import BusError, ShmReferenceSubscriber
    period = 1.0 / float(poll_hz)
    sub = ShmReferenceSubscriber(name, validate=True)
    if on_ready is not None:
        on_ready()
    polls_b, polls_a, polls_idx = [], [], []
    samples, sample_t, errors = [], [], []
    last_stamp = None
    t0 = host_now_s()
    t_next = t0
    gone_since = None
    reason = "timeout"
    try:
        while True:
            now = host_now_s()
            if now - t0 > float(timeout_s):
                break
            if not samples and now - t0 > float(start_timeout_s):
                reason = "no_publisher"
                break
            if max_polls is not None and len(polls_b) >= int(max_polls):
                reason = "max_polls"
                break
            t_next += period
            b = host_now_s()
            try:
                ref = sub.latest()
                err = None
            except BusError as e:                     # never hidden: counted and stored
                ref, err = None, repr(e)
            a = host_now_s()
            idx = -1
            if err is not None:
                errors.append((b, a, err))
            elif ref is not None:
                stamp = float(ref.t_host_publish_s)
                if last_stamp is None or stamp != last_stamp:
                    samples.append(pack_reference(ref))
                    sample_t.append((b, a))
                    last_stamp = stamp
                idx = len(samples) - 1
            polls_b.append(b)
            polls_a.append(a)
            polls_idx.append(idx)
            if samples:
                attached = bool(sub.info()["attached"])
                if not attached:
                    gone_since = a if gone_since is None else gone_since
                    if a - gone_since >= float(idle_after_close_s):
                        reason = "publisher_closed"
                        break
                else:
                    gone_since = None
            delay = t_next - host_now_s()
            if delay > 0:
                time.sleep(delay)
            else:
                t_next = host_now_s()                 # fell behind: re-phase instead of bursting
        info = sub.info()
    finally:
        sub.close()
    import platform
    import sys
    meta = {"bus": name, "poll_hz": float(poll_hz), "polls": len(polls_b), "new_samples": len(samples),
            "bus_errors": len(errors), "stop_reason": reason, "python": sys.version.split()[0],
            "executable_runtime": sys.prefix, "machine": platform.machine(), "subscriber_info": info}
    np.savez(Path(out_path), poll_t_before=np.array(polls_b), poll_t_after=np.array(polls_a),
             poll_sample=np.array(polls_idx, dtype=np.int64),
             samples_packed=np.array(samples, dtype=np.float64).reshape(-1, REFERENCE_PACKED_SIZE),
             sample_t_before=np.array([s[0] for s in sample_t]), sample_t_after=np.array([s[1] for s in sample_t]),
             error_t=np.array([e[0] for e in errors]), error_text=np.array([e[2] for e in errors], dtype=str),
             meta_json=np.array(json.dumps(_jsonable(meta))))
    return meta


def analyse_bus_recording(published_packed: np.ndarray, published_done_s: np.ndarray, rec: dict, *,
                          consumer_period_s: float | None = None) -> dict:
    """Compare what the publisher wrote with what a subscriber recorded (record_bus npz as a dict).

    published_packed (K, 77): stamped references in publish order (t_host_publish_s = P_k, the stamp taken just before
    the write); published_done_s (K,): host time right after publish() returned (D_k >= write completion).
    Checks: every received sample equals one published sample bit for bit (all 77 values, so a torn mix of two
    samples or a decoding error cannot pass); samples arrive in publish order; no read ENDS before the publish stamp
    of the sample it returned (a read may start before the write completes).
    A published sample that was never received is explained by latest-state overwrite iff no poll interval
    [t_before, t_after] lies inside [D_k, P_{k+1}) (the only window in which it was certainly the newest sample);
    otherwise it is UNEXPLAINED. Ages (host s): first-observation latency (first read - P_k) and the age of the
    newest sample at every poll (t_after - P of the sample returned)."""
    pub = np.asarray(published_packed, dtype=np.float64)
    done = np.asarray(published_done_s, dtype=np.float64)
    K = pub.shape[0]
    sl = {"t_host_publish_s": 3, "seq": 1, "status": 4}
    P = pub[:, sl["t_host_publish_s"]]
    got = np.asarray(rec["samples_packed"], dtype=np.float64).reshape(-1, REFERENCE_PACKED_SIZE)
    sb, sa = np.asarray(rec["sample_t_before"]), np.asarray(rec["sample_t_after"])
    pb, pa = np.asarray(rec["poll_t_before"]), np.asarray(rec["poll_t_after"])
    pidx = np.asarray(rec["poll_sample"], dtype=np.int64)
    by_stamp = {float(P[k]): k for k in range(K)}
    matched, mismatched, unknown = [], [], []
    for i in range(got.shape[0]):
        k = by_stamp.get(float(got[i, sl["t_host_publish_s"]]))
        if k is None:
            unknown.append(i)
        elif np.array_equal(got[i], pub[k]):
            matched.append((i, k))
        else:
            mismatched.append((i, k))
    ks = np.array([k for _, k in matched], dtype=np.int64)
    in_order = bool(np.all(np.diff(ks) > 0)) if ks.size else True
    causal = bool(all(sa[i] >= P[k] for i, k in matched))      # a read cannot END before the sample was stamped
    received = np.zeros(K, dtype=bool)
    received[ks] = True
    unexplained, explained = [], 0
    for k in np.flatnonzero(~received):
        lo, hi = done[k], (P[k + 1] if k + 1 < K else math.inf)
        inside = np.any((pb >= lo) & (pa < hi))
        if inside:
            unexplained.append(int(k))
        else:
            explained += 1
    t_first_poll = float(pb[0]) if pb.size else math.inf
    before_first_poll = [int(k) for k in np.flatnonzero(~received) if P[k + 1 if k + 1 < K else k] < t_first_poll]
    first_lat = np.array([sa[i] - P[k] for i, k in matched])
    poll_age = []
    for j in range(pb.size):
        i = pidx[j]
        if i >= 0:
            poll_age.append(pa[j] - got[i, sl["t_host_publish_s"]])
    seqs_pub = pub[:, sl["seq"]].astype(np.int64)
    out = {
        "published_samples": int(K), "received_distinct_samples": int(got.shape[0]),
        "bit_exact_matches": len(matched), "payload_mismatches": len(mismatched), "unknown_stamps": len(unknown),
        "bus_errors": int(np.asarray(rec.get("error_t", np.zeros(0))).size), "received_in_publish_order": in_order,
        "no_read_before_publish": causal, "polls": int(pb.size),
        "missed_samples": int(K - received.sum()), "missed_explained_by_overwrite": int(explained),
        "missed_superseded_before_first_poll": len(before_first_poll),
        "missed_unexplained": unexplained[:50], "n_missed_unexplained": len(unexplained),
        "missed_seqs": [int(s) for s in seqs_pub[~received][:100]],
        "first_observation_latency_ms": _summary(1e3 * first_lat),
        "age_at_poll_ms": _summary(1e3 * np.asarray(poll_age)),
        "publish_interval_ms": _summary(1e3 * np.diff(P)) if K > 1 else _summary([]),
        "poll_interval_ms": _summary(1e3 * np.diff(pb)) if pb.size > 1 else _summary([]),
        "read_duration_ms": _summary(1e3 * (pa - pb)),
    }
    if consumer_period_s is not None:
        out["consumer_period_s"] = float(consumer_period_s)
    out["verdict"] = ("PASS" if (not mismatched and not unknown and out["bus_errors"] == 0 and in_order and causal
                                 and not unexplained) else "FAIL")
    return out


def replay_references_on_bus(packed: np.ndarray, name: str, *, rate_hz: float, start_delay_s: float = 1.0) -> dict:
    """Publish the logged references (packed (K, 77); t_host_publish_s is restamped by the bus) on bus `name` at a
    fixed rate (host clock). Returns {"packed": stamped (K, 77), "done_s": (K,), "late_ticks": int}. The publisher
    closes the bus at the end (subscribers see the segment closed)."""
    from ..bus.shm_seqlock import ShmReferencePublisher
    from ..contracts.messages import unpack_reference
    period = 1.0 / float(rate_hz)
    out, done = [], []
    late = 0
    with ShmReferencePublisher(name) as pubr:
        time.sleep(float(start_delay_s))
        t_next = host_now_s()
        for row in np.asarray(packed, dtype=np.float64):
            ref = unpack_reference(row)
            ref.t_host_publish_s = math.nan
            delay = t_next - host_now_s()
            if delay > 0:
                time.sleep(delay)
            else:
                late += 1
            stamped = pubr.publish(ref)
            done.append(host_now_s())
            out.append(pack_reference(stamped))
            t_next += period
        time.sleep(0.2)
    return {"packed": np.array(out), "done_s": np.array(done), "late_ticks": late, "rate_hz": float(rate_hz)}
