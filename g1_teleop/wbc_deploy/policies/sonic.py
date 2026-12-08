"""GEAR-SONIC (sonic_v11) whole-body RL policy adapter behind wbc_deploy.interfaces.WholeBodyPolicy.

Pinned to NVlabs/GR00T-WholeBodyControl@45c03fac (Apache-2.0) via configs/wbc_sonic.json and
configs/assets.json (`sonic_v11_encoder`, `sonic_v11_decoder`).

Contract
--------
Inputs:
  state:      RobotState (contracts.messages): q, dq (29,) rad, rad/s in SDK joint order;
              quat_wxyz (4,) pelvis IMU quaternion [w, x, y, z] (Z up); gyro_body (3,) rad/s.
  reference:  RobotReference (contracts.messages): root_quat_wxyz (4,), joint_pos_rad (29,) rad,
              joint_vel_rad_s (29,) rad/s (SDK order). Root XY/height are not inputs to SONIC.
              In Mode 2 (`encoder_mode="smpl"`), accepts `SmplReference` (SMPL-24 root-local joints in m,
              Z-up world root_quat_wxyz, wrist_q6_rad in rad). Optional `smpl_pelvis_pitch_offset_deg`
              (deg, finite within [-30, 30], default 0.0 from config `policy.smpl_pelvis_pitch_offset_deg`)
              applies a pure rigid pelvis-local frame pitch alignment (+Y right-hand forward pitch in Z-up:
              `R_ref' = R_ref @ R_y(theta)`, `p_local' = R_y(theta)^T @ p_local`), preserving exact world-space
              joint positions (`R_ref' @ p_local' == R_ref @ p_local`) with zero effect on Mode 0 (`g1`).
Outputs:
  target_q:   (29,) float64 joint position targets in SDK joint order (rad):
              default_q + action_scale * raw_sdk.
Causal lookahead buffer (`preview_s`):
  SONIC's G1 encoder consumes 10 reference frames spaced `reference_step_s = 0.1 s` apart (0..0.9 s).
  - When `preview_s = 0.0`, `step()` repeats the current sample across all 10 slots (zero extra delay).
  - When `preview_s > 0.0` (e.g. `0.5 s`), `step()` maintains a strictly causal FIFO buffer of past
    received references, tracks the sample from `preview_s` ago (slot 0), fills slots up to
    `preview_s` with already-received buffered samples, and clamps later slots to the newest sample.
    `last_tracked_reference` records the delayed sample actually tracked on the last tick.
  Clamping the slots beyond the newest sample is what upstream does for streamed references too
  (gear_sonic_deploy g1_deploy_onnx_ref.cpp GatherMotion*MultiFrame: "If beyond motion length, clamp to last frame";
  its teleop streamer publishes a sliding buffer of past frames). Measured 2026-11-16 in MuJoCo on 10 recorded
  references (reports/2026-11-16-sonic-gait-shuffle-diagnosis.md): replacing the clamped slots by the true future
  (non-causal) changed the foot lift-offs without a reference swing from 107 to 100 and the survival not at all, so the
  clamp is not what makes the robot take extra small steps. preview_s = 0 is worse than 0.25 s on upstream's own
  walking clip (path 0.62 vs 0.89 of the reference).
Time Base:
  Fixed control period control_dt_s = 0.02 s (50 Hz nominal; caller drives tick cadence).
Failure Behavior:
  Non-finite or wrongly shaped state/reference/model output, zero-norm quaternions,
  or missing/mismatched assets raise ValueError or AssetMissing/AssetHashMismatch.
  History, buffer, and last_action advance only after a successful finite inference.
"""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from ...assets import asset_path, output_dir, sha256_file
from ...config import load_config
from ...contracts.messages import N_JOINTS, RobotReference, RobotState
from ...contracts.robot_spec import load_robot_spec
from ...contracts.smpl import N_SMPL_JOINTS, N_SMPL_WRISTS, SmplReference
from ..policy_binding import extract_and_validate_controller_adaptation
from .twist2 import _quat_from_rpy_wxyz, _quat_unit, _vec


# Verified official Mode 2 (SMPL) encoder layouts from NVlabs/GR00T-WholeBodyControl
# gear_sonic_deploy/policy/release/observation_config_{sonic_v1_1,low_latency}.yaml.
_DEFAULT_SMPL_LAYOUTS: dict[int, dict] = {
    1751: {  # sonic_v11: 10 frames step1 (0.18 s), heading-normalized anchor
        "window_len": 10,
        "reference_step_s": 0.02,
        "default_preview_s": 0.18,
        "orientation_frame": "heading",
        "joints_offset": 911,
        "orient_offset": 1631,
        "wrists_offset": 1691,
    },
    1247: {  # sonic_lowlat: 4 frames step1 (0.06 s), body-frame anchor
        "window_len": 4,
        "reference_step_s": 0.02,
        "default_preview_s": 0.06,
        "orientation_frame": "body",
        "joints_offset": 911,
        "orient_offset": 1199,
        "wrists_offset": 1223,
    },
}


def _rotation6(matrix: np.ndarray) -> np.ndarray:
    """First two rotation matrix columns, row-major flattening (official SONIC layout)."""
    return np.asarray(matrix, dtype=np.float64)[..., :, :2].reshape(-1)


class _OrtInferSonic:
    """Lazy-imported ONNX Runtime / native TensorRT encoder+decoder runner for SONIC v1.1 ('cpu' | 'cuda' | 'tensorrt').

    GPU backends are strict fp32 (never fp16/tf32) and fail closed: if neither the requested ONNX Runtime EP nor native
    TensorRT (when backend='tensorrt') initializes cleanly, GpuRuntimeUnavailable is raised instead of CPU fallback."""

    def __init__(
        self,
        encoder_path: Path,
        decoder_path: Path,
        ort_cfg: dict,
        *,
        encoder_width: int,
        decoder_width: int,
        token_dim: int,
        cache_subdir: str = "sonic_v11",
    ) -> None:
        from .gpu_runtime import (
            GpuRuntimeUnavailable,
            NativeTrtRunner,
            check_session_providers,
            load_gpu_runtime,
            providers_for,
        )

        self.backend = str(ort_cfg.get("backend", "cpu"))
        spin = ort_cfg.get("allow_spinning")
        self.allow_spinning = None if spin is None else bool(spin)
        self.encoder_path = encoder_path
        self.decoder_path = decoder_path
        self.encoder_sha256 = sha256_file(encoder_path)
        self.decoder_sha256 = sha256_file(decoder_path)
        self.token_dim = int(token_dim)
        self.encoder = None
        self.decoder = None
        self._trt_enc: NativeTrtRunner | None = None
        self._trt_dec: NativeTrtRunner | None = None

        cache = output_dir("trt_cache", cache_subdir) if self.backend == "tensorrt" else None
        dev_id = int(ort_cfg.get("device_id", 0))

        ort_err: GpuRuntimeUnavailable | None = None
        if self.backend != "cpu":
            try:
                self.runtime_info = load_gpu_runtime(self.backend)
            except GpuRuntimeUnavailable as exc:
                if self.backend != "tensorrt":
                    raise
                ort_err = exc
        else:
            self.runtime_info = load_gpu_runtime("cpu")

        if ort_err is None:
            import onnxruntime as ort

            def _opts():
                # one SessionOptions per session: TRT EP registers its plugin domain into options,
                # and sharing one between encoder and decoder logged "trt.plugins is already in session option"
                o = ort.SessionOptions()
                o.intra_op_num_threads = int(ort_cfg.get("intra_op_num_threads", 1))
                o.inter_op_num_threads = int(ort_cfg.get("inter_op_num_threads", 1))
                o.log_severity_level = 3
                if spin is not None:  # false: workers block instead of busy-waiting on the robot runner's cores
                    o.add_session_config_entry("session.intra_op.allow_spinning", "1" if bool(spin) else "0")
                return o

            if self.backend == "cpu":
                providers = list(ort_cfg.get("providers", ["CPUExecutionProvider"]))
            else:
                providers = providers_for(self.backend, engine_cache_dir=cache, device_id=dev_id)

            self.encoder = ort.InferenceSession(str(encoder_path), sess_options=_opts(), providers=providers)
            self.decoder = ort.InferenceSession(str(decoder_path), sess_options=_opts(), providers=providers)
            if self.backend != "cpu":
                check_session_providers(self.encoder, self.backend, "SONIC encoder")
                check_session_providers(self.decoder, self.backend, "SONIC decoder")

            enc_in = self.encoder.get_inputs()
            enc_out = self.encoder.get_outputs()
            dec_in = self.decoder.get_inputs()
            dec_out = self.decoder.get_outputs()
            if len(enc_in) != 1 or len(enc_out) != 1:
                raise ValueError(f"SONIC encoder must have 1 input and 1 output, got {len(enc_in)} and {len(enc_out)}")
            if len(dec_in) != 1 or len(dec_out) != 1:
                raise ValueError(f"SONIC decoder must have 1 input and 1 output, got {len(dec_in)} and {len(dec_out)}")
            if enc_in[0].shape != [1, encoder_width]:
                raise ValueError(f"Unexpected SONIC encoder input shape {enc_in[0].shape}, expected [1, {encoder_width}]")
            if dec_in[0].shape != [1, decoder_width]:
                raise ValueError(f"Unexpected SONIC decoder input shape {dec_in[0].shape}, expected [1, {decoder_width}]")
            enc_in_name, enc_out_name = enc_in[0].name, enc_out[0].name
            dec_in_name, dec_out_name = dec_in[0].name, dec_out[0].name
            self._run_encoder = lambda x: self.encoder.run([enc_out_name], {enc_in_name: x})[0]
            self._run_decoder = lambda x: self.decoder.run([dec_out_name], {dec_in_name: x})[0]
        else:
            assert cache is not None
            try:
                trt_enc = NativeTrtRunner(
                    encoder_path, self.encoder_sha256, cache,
                    expected_input_shape=(1, int(encoder_width)),
                    expected_output_shape=(1, self.token_dim),
                    device_id=dev_id,
                )
                trt_dec = NativeTrtRunner(
                    decoder_path, self.decoder_sha256, cache,
                    expected_input_shape=(1, int(decoder_width)),
                    expected_output_shape=(1, N_JOINTS),
                    device_id=dev_id,
                )
            except GpuRuntimeUnavailable as trt_exc:
                raise GpuRuntimeUnavailable(f"{ort_err}; native TensorRT unavailable: {trt_exc}") from trt_exc
            self._trt_enc = trt_enc
            self._trt_dec = trt_dec
            self.runtime_info = dict(trt_enc.runtime_info)
            self._run_encoder = trt_enc.run
            self._run_decoder = trt_dec.run

        # Warm-up before any control tick: TensorRT builds / loads its engine and CUDA allocates on the first runs
        # (seconds on a cold engine cache), which must never happen inside the 50 Hz loop.
        n_warm = int(ort_cfg.get("warmup_runs", 5))
        for _ in range(max(n_warm, 0)):
            self(np.zeros(encoder_width, dtype=np.float32), np.zeros(decoder_width - self.token_dim, dtype=np.float32))

    def __call__(self, enc_obs: np.ndarray, history_vec: np.ndarray) -> np.ndarray:
        token = self._run_encoder(enc_obs[None, :]).reshape(self.token_dim)
        obs = np.r_[token, history_vec].astype(np.float32)[None, :]
        return self._run_decoder(obs)

    def close(self) -> None:
        for runner in (self._trt_enc, self._trt_dec):
            if runner is not None:
                runner.close()


class SonicPolicy:
    """WholeBodyPolicy adapter for NVlabs GEAR-SONIC (`sonic_v11`) ONNX encoder+decoder."""

    def __init__(
        self,
        *,
        cfg: dict | None = None,
        gains_variant: str = "sonic_default",
        control_dt_s: float | None = None,
        preview_s: float | None = None,
        encoder_mode: str = "g1",
        smpl_pelvis_pitch_offset_deg: float | None = None,
        infer: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.config = dict(load_config("wbc_sonic") if cfg is None else cfg)
        self.spec = load_robot_spec(self.config.get("robot_config", "robot_g1_29dof"))
        pol = self.config["policy"]
        gains_map = self.config["gains"]
        if gains_variant not in gains_map:
            raise ValueError(f"unknown gains_variant {gains_variant!r}; expected one of {tuple(gains_map)}")
        gains = gains_map[gains_variant]
        self.gains_variant = gains_variant

        if encoder_mode not in ("g1", "smpl"):
            raise ValueError(f"encoder_mode must be 'g1' or 'smpl', got {encoder_mode!r}")
        self.encoder_mode = str(encoder_mode)

        self.name = str(self.config["name"])
        self.control_dt_s = float(pol["control_dt_s"] if control_dt_s is None else control_dt_s)
        if not (math.isfinite(self.control_dt_s) and self.control_dt_s > 0.0):
            raise ValueError(f"control_dt_s must be positive finite, got {self.control_dt_s}")

        self.window_len = int(pol["window_len"])
        self.reference_step_s = float(pol["reference_step_s"])
        self.heading_frame = str(pol["orientation_frame"]) == "heading"
        self.encoder_width = int(pol["encoder_width"])
        self.decoder_width = int(pol["decoder_width"])
        self.token_dim = int(pol.get("token_dim", 64))

        smpl_layout = pol.get("smpl_encoder") or _DEFAULT_SMPL_LAYOUTS.get(self.encoder_width)
        if smpl_layout is not None:
            self.smpl_window_len = int(smpl_layout["window_len"])
            self.smpl_reference_step_s = float(smpl_layout["reference_step_s"])
            self.smpl_heading_frame = str(smpl_layout["orientation_frame"]) == "heading"
            self.smpl_joints_offset = int(smpl_layout["joints_offset"])
            self.smpl_orient_offset = int(smpl_layout["orient_offset"])
            self.smpl_wrists_offset = int(smpl_layout["wrists_offset"])
            expected_orient = self.smpl_joints_offset + self.smpl_window_len * N_SMPL_JOINTS * 3
            expected_wrists = expected_orient + self.smpl_window_len * 6
            expected_end = expected_wrists + self.smpl_window_len * N_SMPL_WRISTS
            if (
                self.smpl_orient_offset != expected_orient
                or self.smpl_wrists_offset != expected_wrists
                or expected_end > self.encoder_width
            ):
                raise ValueError(
                    f"Inconsistent SONIC Mode-2 SMPL layout for encoder_width={self.encoder_width}: {smpl_layout}"
                )
            default_smpl_preview = float(
                smpl_layout.get("default_preview_s", (self.smpl_window_len - 1) * self.smpl_reference_step_s)
            )
        else:
            if self.encoder_mode == "smpl":
                raise ValueError(
                    f"encoder_mode='smpl' requires policy.smpl_encoder or known encoder_width in "
                    f"{tuple(_DEFAULT_SMPL_LAYOUTS)}, got encoder_width={self.encoder_width}"
                )
            self.smpl_window_len = 0
            self.smpl_reference_step_s = 0.02
            self.smpl_heading_frame = self.heading_frame
            self.smpl_joints_offset = 0
            self.smpl_orient_offset = 0
            self.smpl_wrists_offset = 0
            default_smpl_preview = 0.0

        if preview_s is None:
            self.preview_s = default_smpl_preview if self.encoder_mode == "smpl" else float(pol.get("preview_s", 0.5))
        else:
            self.preview_s = float(preview_s)
        if not (math.isfinite(self.preview_s) and self.preview_s >= 0.0):
            raise ValueError(f"preview_s must be finite >= 0, got {self.preview_s}")

        raw_pitch_off = (
            pol.get(
                "smpl_pelvis_pitch_offset_deg",
                smpl_layout.get("pelvis_pitch_offset_deg", 0.0) if smpl_layout is not None else 0.0,
            )
            if smpl_pelvis_pitch_offset_deg is None
            else smpl_pelvis_pitch_offset_deg
        )
        self.smpl_pelvis_pitch_offset_deg = float(raw_pitch_off)
        if not (math.isfinite(self.smpl_pelvis_pitch_offset_deg) and abs(self.smpl_pelvis_pitch_offset_deg) <= 30.0):
            raise ValueError(
                f"smpl_pelvis_pitch_offset_deg must be finite within [-30, 30] deg, got {self.smpl_pelvis_pitch_offset_deg}"
            )
        if abs(self.smpl_pelvis_pitch_offset_deg) > 1e-12:
            self._smpl_pelvis_rot: Rotation | None = Rotation.from_euler(
                "y", math.radians(self.smpl_pelvis_pitch_offset_deg)
            )
            self._smpl_pelvis_rot_mat: np.ndarray | None = self._smpl_pelvis_rot.as_matrix()
        else:
            self._smpl_pelvis_rot = None
            self._smpl_pelvis_rot_mat = None

        self.policy_joint_names = tuple(pol["joint_names"])
        self.policy_sdk_idx = self.spec.indices(self.policy_joint_names)
        if not np.array_equal(self.policy_sdk_idx, np.arange(N_JOINTS, dtype=np.int64)):
            raise ValueError("SONIC policy.joint_names must span all 29 SDK joints in SDK order")

        self.onnx_joint_names = tuple(pol["onnx_joint_names"])
        self.order = self.spec.indices(self.onnx_joint_names)
        if sorted(self.order.tolist()) != list(range(N_JOINTS)):
            raise ValueError("SONIC policy.onnx_joint_names is not a bijection over 29 SDK joints")
        self.inverse = np.argsort(self.order)
        self.wrist_roll_sdk_idx = self.spec.indices(("left_wrist_roll_joint", "right_wrist_roll_joint"))

        self.action_scale = _vec(pol["action_scale"], N_JOINTS, "policy.action_scale")
        clip_raw = pol.get("action_clip")
        self.action_clip = math.inf if clip_raw is None else float(clip_raw)
        if clip_raw is not None and not (math.isfinite(self.action_clip) and self.action_clip > 0.0):
            raise ValueError("policy.action_clip must be null or positive finite")

        self.kp = _vec(gains["kp"], N_JOINTS, f"gains.{gains_variant}.kp")
        self.kd = _vec(gains["kd"], N_JOINTS, f"gains.{gains_variant}.kd")
        self.default_q = _vec(gains["default_q"], N_JOINTS, f"gains.{gains_variant}.default_q")

        self.encoder_asset_key = str(self.config["assets"]["encoder_onnx"])
        self.decoder_asset_key = str(self.config["assets"]["decoder_onnx"])
        if infer is None:
            enc_path = asset_path(self.encoder_asset_key)
            dec_path = asset_path(self.decoder_asset_key)
            self._infer: Callable[[np.ndarray, np.ndarray], np.ndarray] = _OrtInferSonic(
                enc_path,
                dec_path,
                self.config["onnx_runtime"],
                encoder_width=self.encoder_width,
                decoder_width=self.decoder_width,
                token_dim=self.token_dim,
                cache_subdir=self.name,
            )
            self.encoder_sha256: str | None = self._infer.encoder_sha256
            self.decoder_sha256: str | None = self._infer.decoder_sha256
            self.inference_backend = self._infer.backend
            self.inference_runtime = dict(self._infer.runtime_info)
        else:
            self._infer = infer
            self.encoder_sha256 = None
            self.decoder_sha256 = None
            self.inference_backend = "injected"
            self.inference_runtime = {}

        self.controller_adaptation = extract_and_validate_controller_adaptation(
            self.config, kp=self.kp, kd=self.kd, spec=self.spec, policy_name=self.name, check_sim_plant=True
        )

        self._history: deque = deque(maxlen=self.window_len)
        self._ref_buf: deque[RobotReference] = deque()
        self._smpl_ref_buf: deque[SmplReference] = deque()
        self.last_action = np.zeros(N_JOINTS, dtype=np.float64)
        self.last_raw_action = np.zeros(N_JOINTS, dtype=np.float32)
        self.last_tracked_reference: RobotReference | None = None
        self.last_tracked_smpl_reference: SmplReference | None = None
        self.n_steps = 0
        self.reset()

    def reset(self) -> None:
        self._history = deque(maxlen=self.window_len)
        self._ref_buf = deque()
        self._smpl_ref_buf = deque()
        self.last_action = np.zeros(N_JOINTS, dtype=np.float64)
        self.last_raw_action = np.zeros(N_JOINTS, dtype=np.float32)
        self.last_tracked_reference = None
        self.last_tracked_smpl_reference = None
        self.n_steps = 0

    def _validate_reference(self, reference: RobotReference) -> tuple[np.ndarray, np.ndarray, Rotation]:
        q_ref = _vec(reference.joint_pos_rad, N_JOINTS, "reference.joint_pos_rad")
        dq_ref = _vec(reference.joint_vel_rad_s, N_JOINTS, "reference.joint_vel_rad_s")
        quat = _quat_unit(reference.root_quat_wxyz, "reference.root_quat_wxyz")
        quat_u = quat / float(np.linalg.norm(quat))
        rot = Rotation.from_quat(quat_u[[1, 2, 3, 0]])
        return q_ref, dq_ref, rot

    def _validate_smpl_reference(self, reference: SmplReference) -> tuple[np.ndarray, Rotation, np.ndarray]:
        joints = np.asarray(reference.joints_local_m, dtype=np.float64)
        if joints.shape != (N_SMPL_JOINTS, 3) or not np.all(np.isfinite(joints)):
            raise ValueError(f"reference.joints_local_m must be finite ({N_SMPL_JOINTS}, 3), got {joints.shape}")
        wrists = _vec(reference.wrist_q6_rad, N_SMPL_WRISTS, "reference.wrist_q6_rad")
        quat = _quat_unit(reference.root_quat_wxyz, "reference.root_quat_wxyz")
        quat_u = quat / float(np.linalg.norm(quat))
        rot = Rotation.from_quat(quat_u[[1, 2, 3, 0]])
        return joints, rot, wrists

    @property
    def effective_preview_s(self) -> float:
        """Delay actually applied: round(preview_s / control_dt_s) ticks (e.g. 0.25 s @ 50 Hz -> 12 ticks = 0.24 s)."""
        return max(int(round(self.preview_s / self.control_dt_s)), 0) * self.control_dt_s

    def _build_causal_window(self, reference: RobotReference) -> tuple[deque[RobotReference], RobotReference, list[RobotReference]]:
        delay_ticks = int(round(self.preview_s / self.control_dt_s))
        if delay_ticks <= 0:
            return deque(), reference, [reference] * self.window_len
        buf_len = delay_ticks + 1
        if not self._ref_buf:
            cand: deque[RobotReference] = deque([reference] * buf_len, maxlen=buf_len)
        else:
            cand = deque(self._ref_buf, maxlen=buf_len)
            cand.append(reference)
        tracked = cand[0]
        win_refs = [
            cand[min(int(round(k * self.reference_step_s / self.control_dt_s)), len(cand) - 1)]
            for k in range(self.window_len)
        ]
        return cand, tracked, win_refs

    def _build_smpl_causal_window(self, reference: SmplReference) -> tuple[deque[SmplReference], SmplReference, list[SmplReference]]:
        delay_ticks = int(round(self.preview_s / self.control_dt_s))
        if delay_ticks <= 0:
            return deque(), reference, [reference] * self.smpl_window_len
        buf_len = delay_ticks + 1
        if not self._smpl_ref_buf:
            cand: deque[SmplReference] = deque([reference] * buf_len, maxlen=buf_len)
        else:
            cand = deque(self._smpl_ref_buf, maxlen=buf_len)
            cand.append(reference)
        tracked = cand[0]
        win_refs = [
            cand[min(int(round(k * self.smpl_reference_step_s / self.control_dt_s)), len(cand) - 1)]
            for k in range(self.smpl_window_len)
        ]
        return cand, tracked, win_refs

    def _prepare_proprioception(self, state: RobotState) -> tuple[Rotation, deque, np.ndarray]:
        q29 = _vec(state.q, N_JOINTS, "state.q")
        dq29 = _vec(state.dq, N_JOINTS, "state.dq")
        q_imu = _quat_unit(state.quat_wxyz, "state.quat_wxyz")
        q_imu_u = q_imu / float(np.linalg.norm(q_imu))
        omega = _vec(state.gyro_body, 3, "state.gyro_body")

        rotation = Rotation.from_quat(q_imu_u[[1, 2, 3, 0]])
        current = (
            omega.copy(),
            (q29 - self.default_q)[self.order],
            dq29[self.order].copy(),
            self.last_action.copy(),
            rotation.inv().apply([0.0, 0.0, -1.0]),
        )
        if not self._history:
            # Official StateLogger::makeZeroEntry_ uses a zero quaternion, so missing history gravity = +Z.
            empty = (
                np.zeros(3, dtype=np.float64),
                np.zeros(N_JOINTS, dtype=np.float64),
                np.zeros(N_JOINTS, dtype=np.float64),
                np.zeros(N_JOINTS, dtype=np.float64),
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
            )
            hist_cand: deque = deque([empty] * (self.window_len - 1), maxlen=self.window_len)
        else:
            hist_cand = deque(self._history, maxlen=self.window_len)
        hist_cand.append(current)
        history_vec = np.concatenate([np.concatenate([row[j] for row in hist_cand]) for j in range(5)]).astype(np.float32)
        return rotation, hist_cand, history_vec

    def _infer_and_commit(self, enc: np.ndarray, hist_cand: deque, history_vec: np.ndarray) -> np.ndarray:
        raw_out = np.asarray(self._infer(enc, history_vec), dtype=np.float32)
        if raw_out.shape != (1, N_JOINTS):
            raise ValueError(f"SONIC decoder returned shape {raw_out.shape}, expected (1, {N_JOINTS})")
        action = raw_out[0].astype(np.float64)
        if not np.all(np.isfinite(action)):
            raise ValueError("SONIC decoder returned non-finite action")

        raw_sdk = action[self.inverse]
        if math.isfinite(self.action_clip):
            raw_sdk = np.clip(raw_sdk, -self.action_clip, self.action_clip)
        target = self.default_q + self.action_scale * raw_sdk

        self._history = hist_cand
        self.last_action = action.copy()
        self.last_raw_action = raw_sdk.astype(np.float32)
        self.n_steps += 1
        return target

    def step_window(
        self,
        ref_q_win: np.ndarray,
        ref_dq_win: np.ndarray,
        ref_rotations: Rotation,
        state: RobotState,
    ) -> np.ndarray:
        """Run SONIC Mode 0 ('g1') on an explicit window `(W, 29)` q/dq + W root rotations (world)."""
        ref_q = np.asarray(ref_q_win, dtype=np.float64)
        ref_dq = np.asarray(ref_dq_win, dtype=np.float64)
        if (
            ref_q.shape != (self.window_len, N_JOINTS)
            or ref_dq.shape != (self.window_len, N_JOINTS)
            or ref_rotations.single
            or len(ref_rotations) != self.window_len
            or not np.isfinite(np.r_[ref_q.ravel(), ref_dq.ravel(), ref_rotations.as_quat().ravel()]).all()
        ):
            raise ValueError("Require a finite 10-sample 29-joint SONIC reference window (q, dq, root orientation)")

        rotation, hist_cand, history_vec = self._prepare_proprioception(state)
        if self.heading_frame:
            forward = rotation.apply([1.0, 0.0, 0.0])
            anchor = Rotation.from_euler("z", float(np.arctan2(forward[1], forward[0])))
        else:
            anchor = rotation

        enc = np.zeros(self.encoder_width, dtype=np.float32)
        enc[4:294] = ref_q[:, self.order].ravel()
        enc[294:584] = ref_dq[:, self.order].ravel()
        enc[584:644] = np.concatenate([_rotation6(m) for m in (anchor.inv() * ref_rotations).as_matrix()])
        return self._infer_and_commit(enc, hist_cand, history_vec)

    def step_smpl_window(
        self,
        joints_local_win: np.ndarray,
        ref_rotations: Rotation,
        wrist_q6_win: np.ndarray,
        state: RobotState,
    ) -> np.ndarray:
        """Run SONIC Mode 2 ('smpl') on an explicit SMPL window `(W_s, 24, 3)` local joints + W_s root rotations + `(W_s, 6)` wrists."""
        if self.smpl_window_len <= 0:
            raise ValueError(f"SMPL encoder layout is not configured for {self.name}")
        jl = np.asarray(joints_local_win, dtype=np.float64)
        wr = np.asarray(wrist_q6_win, dtype=np.float64)
        wlen = self.smpl_window_len
        if (
            jl.shape != (wlen, N_SMPL_JOINTS, 3)
            or wr.shape != (wlen, N_SMPL_WRISTS)
            or ref_rotations.single
            or len(ref_rotations) != wlen
            or not np.isfinite(np.r_[jl.ravel(), wr.ravel(), ref_rotations.as_quat().ravel()]).all()
        ):
            raise ValueError(f"Require a finite {wlen}-sample SMPL-24 reference window (joints_local, root_rot, wrists)")

        if self._smpl_pelvis_rot is not None and self._smpl_pelvis_rot_mat is not None:
            # Pure rigid pelvis-local frame pitch alignment (+Y forward pitch in Z-up frame):
            # R_ref' = R_ref @ R_y(theta), p_local' = R_y(theta)^T @ p_local (row-vector form: jl @ R_y(theta)).
            # World-space joint positions are preserved identically: R_ref' @ p_local' == R_ref @ p_local.
            jl = jl @ self._smpl_pelvis_rot_mat
            ref_rotations = ref_rotations * self._smpl_pelvis_rot

        rotation, hist_cand, history_vec = self._prepare_proprioception(state)
        if self.smpl_heading_frame:
            forward = rotation.apply([1.0, 0.0, 0.0])
            anchor = Rotation.from_euler("z", float(np.arctan2(forward[1], forward[0])))
        else:
            anchor = rotation

        enc = np.zeros(self.encoder_width, dtype=np.float32)
        enc[0] = 2.0  # encoder_mode_4 = [2, 0, 0, 0] -> Mode 2 (SMPL)
        enc[self.smpl_joints_offset : self.smpl_orient_offset] = jl.reshape(-1)
        enc[self.smpl_orient_offset : self.smpl_wrists_offset] = np.concatenate(
            [_rotation6(m) for m in (anchor.inv() * ref_rotations).as_matrix()]
        )
        enc[self.smpl_wrists_offset : self.smpl_wrists_offset + wlen * N_SMPL_WRISTS] = wr.reshape(-1)
        return self._infer_and_commit(enc, hist_cand, history_vec)

    def step_smpl(self, state: RobotState, reference: SmplReference) -> np.ndarray:
        """Advance causal SMPL preview buffer, run SONIC Mode 2 encoder+decoder, return 29 SDK targets."""
        if not isinstance(reference, SmplReference):
            raise TypeError(f"step_smpl requires SmplReference, got {type(reference).__name__}")
        self._validate_smpl_reference(reference)
        buf_cand, tracked_ref, win_refs = self._build_smpl_causal_window(reference)
        jls, rots, wrs = [], [], []
        for rf in win_refs:
            j_l, r_rot, w_q = self._validate_smpl_reference(rf)
            jls.append(j_l)
            rots.append(r_rot)
            wrs.append(w_q)
        target = self.step_smpl_window(
            np.asarray(jls, dtype=np.float64),
            Rotation.concatenate(rots),
            np.asarray(wrs, dtype=np.float64),
            state,
        )
        if self.preview_s > 0.0:
            self._smpl_ref_buf = buf_cand
        self.last_tracked_smpl_reference = tracked_ref
        return target

    def step(self, state: RobotState, reference: RobotReference | SmplReference) -> np.ndarray:
        """Advance causal preview buffer (if `preview_s > 0`), run SONIC encoder+decoder, return 29 SDK targets."""
        if self.encoder_mode == "smpl":
            if not isinstance(reference, SmplReference):
                raise TypeError(f"SonicPolicy(encoder_mode='smpl') expects SmplReference, got {type(reference).__name__}")
            return self.step_smpl(state, reference)
        if not isinstance(reference, RobotReference):
            raise TypeError(f"SonicPolicy(encoder_mode='g1') expects RobotReference, got {type(reference).__name__}")
        self._validate_reference(reference)
        buf_cand, tracked_ref, win_refs = self._build_causal_window(reference)
        qs, dqs, rots = [], [], []
        for rf in win_refs:
            q_r, dq_r, r_rot = self._validate_reference(rf)
            qs.append(q_r)
            dqs.append(dq_r)
            rots.append(r_rot)
        target = self.step_window(
            np.asarray(qs, dtype=np.float64),
            np.asarray(dqs, dtype=np.float64),
            Rotation.concatenate(rots),
            state,
        )
        if self.preview_s > 0.0:
            self._ref_buf = buf_cand
        self.last_tracked_reference = tracked_ref
        return target

    def describe(self) -> dict:
        return {
            "name": self.name,
            "encoder_mode": self.encoder_mode,
            "encoder_asset": self.encoder_asset_key,
            "decoder_asset": self.decoder_asset_key,
            "encoder_sha256": self.encoder_sha256,
            "decoder_sha256": self.decoder_sha256,
            "gains_variant": self.gains_variant,
            "inference_backend": self.inference_backend,
            "inference_runtime": self.inference_runtime,
            "control_dt_s": self.control_dt_s,
            "window_len": self.smpl_window_len if self.encoder_mode == "smpl" else self.window_len,
            "reference_step_s": self.smpl_reference_step_s if self.encoder_mode == "smpl" else self.reference_step_s,
            "preview_s": self.preview_s,
            "effective_preview_s": self.effective_preview_s,
            "smpl_pelvis_pitch_offset_deg": self.smpl_pelvis_pitch_offset_deg if self.encoder_mode == "smpl" else 0.0,
            "action_dim": N_JOINTS,
        }


def default_reference(
    root_xy: tuple[float, float] = (0.0, 0.0),
    yaw_rad: float = 0.0,
    *,
    cfg: dict | None = None,
) -> RobotReference:
    """SONIC v1.1 nominal idle standing reference (default_q, FK pelvis height z = 0.757 m)."""
    c = load_config("wbc_sonic") if cfg is None else cfg
    ref = c["default_mimic_reference"]
    pos = np.array([float(root_xy[0]), float(root_xy[1]), float(ref["root_pos_m"][2])], dtype=np.float64)
    r, p, y0 = (float(x) for x in ref["root_rpy_rad"])
    quat = _quat_from_rpy_wxyz(r, p, y0 + float(yaw_rad))
    return RobotReference(
        seq=0,
        t_capture_s=0.0,
        t_host_publish_s=math.nan,
        root_pos_m=pos,
        root_quat_wxyz=quat,
        joint_pos_rad=np.asarray(ref["joint_pos_rad"], dtype=np.float64),
        root_lin_vel_m_s=np.asarray(ref["root_lin_vel_body_m_s"], dtype=np.float64),
        root_ang_vel_rad_s=np.asarray(ref["root_ang_vel_body_rad_s"], dtype=np.float64),
        joint_vel_rad_s=np.zeros(N_JOINTS, dtype=np.float64),
        status="tracking",
        source="synthetic",
    )
