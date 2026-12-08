"""TWIST2 whole-body RL policy adapter behind wbc_deploy.interfaces.WholeBodyPolicy.

Pinned to amazon-far/TWIST2@b06178f19a22f2138cbd31f60c6d494bc263f67d
(configs/wbc_twist2.json, configs/assets_twist2.json).

Contract
--------
Inputs:
  state:      RobotState (contracts.messages): q, dq (29,) rad, rad/s in SDK joint order;
              quat_wxyz (4,) pelvis IMU quaternion [w, x, y, z] (Z up); gyro_body (3,) rad/s.
  reference:  RobotReference (contracts.messages): root_pos_m (3,) m, root_quat_wxyz (4,),
              root_lin_vel_m_s (3,) m/s in reference world, root_ang_vel_rad_s (3,) rad/s in body frame,
              joint_pos_rad (29,) rad in SDK joint order.
Outputs:
  target_q:   (29,) float64 joint position targets in SDK joint order (rad):
              default_q + action_scale * clip(raw_29, -action_clip, action_clip),
              where action_scale = 0.5 and action_clip = 10.0.
Observation (1432 float32):
  [obs_full (127) | obs_hist (10 x 127 = 1270, oldest first) | future_obs (35 = mimic_obs)]
  obs_full = [mimic_obs (35) | proprio_obs (92)]:
    mimic_obs (35): [root_vel_body_xy (2), root_z (1), roll (1), pitch (1),
                     root_ang_vel_body_z (1), dof_pos_29 (29)]  (no yaw term)
    proprio_obs (92): [gyro_body * 0.25 (3), imu_roll_pitch (2),
                       dof_pos_29 - default_q29 (29),
                       dof_vel_29_ankles_zeroed * 0.05 (29),
                       last_raw_action (29)]
Units & Frames:
  SI units (m, rad, m/s, rad/s, N m, s). Reference linear velocity is rotated from world
  into the reference body frame; reference angular velocity and IMU gyro are body-frame.
Time Base:
  Fixed control period control_dt_s = 0.02 s (50 Hz nominal; caller drives tick cadence).
Failure Behavior:
  Non-finite or wrongly shaped state/reference/model output, zero-norm quaternions,
  or missing/mismatched assets raise ValueError or AssetMissing/AssetHashMismatch
  (never silently clamped or coerced). Caller (G1Controller) latches DAMPING.
Verification:
  g1_teleop/tests/test_twist2_spec.py, test_twist2_observation.py,
  test_twist2_onnx.py, test_twist2_sim.py (runs in both local_cpu and g1_robot runtimes).
"""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np

from ...assets import asset_path, output_dir, sha256_file
from ...config import load_config
from ...contracts.messages import N_JOINTS, RobotReference, RobotState
from ...contracts.robot_spec import load_robot_spec
from ..policy_binding import extract_and_validate_controller_adaptation
from .twist import rotate_world_to_body, twist_rpy_from_quat_wxyz


class _OrtInfer2:
    """Lazy-imported ONNX Runtime single-session runner for TWIST2 (input (1, 1432) -> output (1, 29))."""

    def __init__(self, onnx_path: Path, ort_cfg: dict, *, cache_subdir: str = "twist2") -> None:
        import onnxruntime as ort

        from .gpu_runtime import check_session_providers, load_gpu_runtime, providers_for

        self.backend = str(ort_cfg.get("backend", "cpu"))
        self.runtime_info = load_gpu_runtime(self.backend)
        spin = ort_cfg.get("allow_spinning")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(ort_cfg.get("intra_op_num_threads", 1))
        opts.inter_op_num_threads = int(ort_cfg.get("inter_op_num_threads", 1))
        opts.log_severity_level = 3
        if spin is not None:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "1" if bool(spin) else "0")
        if self.backend == "cpu":
            providers = list(ort_cfg.get("providers", ["CPUExecutionProvider"]))
        else:
            cache = output_dir("trt_cache", cache_subdir) if self.backend == "tensorrt" else None
            providers = providers_for(self.backend, engine_cache_dir=cache, device_id=int(ort_cfg.get("device_id", 0)))
        self.path = onnx_path
        self.sha256 = sha256_file(onnx_path)
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        if self.backend != "cpu":
            check_session_providers(self.session, self.backend, "TWIST2 policy")
        ins = self.session.get_inputs()
        outs = self.session.get_outputs()
        if len(ins) != 1 or len(outs) != 1:
            raise ValueError(f"TWIST2 ONNX must have 1 input and 1 output, got {len(ins)} and {len(outs)}")
        self.input_name = ins[0].name
        self.output_name = outs[0].name
        warmup = int(ort_cfg.get("warmup_runs", 3 if self.backend != "cpu" else 0))
        if warmup > 0:
            z = np.zeros((1, int(ins[0].shape[1])), dtype=np.float32)
            for _ in range(warmup):
                self.session.run([self.output_name], {self.input_name: z})

    def __call__(self, obs_1x1432: np.ndarray) -> np.ndarray:
        return self.session.run([self.output_name], {self.input_name: obs_1x1432})[0]


def _vec(arr, n: int, label: str) -> np.ndarray:
    v = np.asarray(arr, dtype=np.float64)
    if v.shape != (n,):
        raise ValueError(f"{label} must have shape ({n},), got {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{label} contains non-finite values")
    return v


def _quat_unit(q, label: str) -> np.ndarray:
    v = _vec(q, 4, label)
    if float(np.linalg.norm(v)) < 1e-6:
        raise ValueError(f"{label} has near-zero norm")
    return v


class Twist2Policy:
    """WholeBodyPolicy adapter for amazon-far/TWIST2 ONNX student policy (29-DoF, 1432-d obs)."""

    def __init__(
        self,
        *,
        cfg: dict | None = None,
        model_asset: str | None = None,
        gains_variant: str = "real_robot_yaml",
        history_init: str | None = None,
        control_dt_s: float | None = None,
        infer: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.config = dict(load_config("wbc_twist2") if cfg is None else cfg)
        self.spec = load_robot_spec(self.config.get("robot_config", "robot_g1_29dof"))
        pol = self.config["policy"]
        obs = self.config["observation"]
        gains_map = self.config["gains"]
        if gains_variant not in gains_map:
            raise ValueError(f"unknown gains_variant {gains_variant!r}; expected one of {tuple(gains_map)}")
        gains = gains_map[gains_variant]
        self.gains_variant = gains_variant

        self.policy_joint_names = tuple(pol["joint_names"])
        self.policy_sdk_idx = self.spec.indices(self.policy_joint_names)
        if not np.array_equal(self.policy_sdk_idx, np.arange(N_JOINTS, dtype=np.int64)):
            raise ValueError("TWIST2 policy joints must span all 29 SDK joints in SDK order")
        self.wrist_roll_sdk_idx = self.spec.indices(("left_wrist_roll_joint", "right_wrist_roll_joint"))

        self.mimic_dim = int(obs["mimic_dim"])
        self.proprio_dim = int(obs["proprio_dim"])
        self.single_dim = int(obs["single_dim"])
        self.history_len = int(obs["history_len"])
        self.future_dim = int(obs["future_dim"])
        self.obs_dim = int(obs["total_dim"])
        if self.mimic_dim + self.proprio_dim != self.single_dim:
            raise ValueError("mimic_dim + proprio_dim != single_dim")
        if self.single_dim * (1 + self.history_len) + self.future_dim != self.obs_dim:
            raise ValueError("observation dims inconsistent with total_dim")

        proprio_by_name = {t["name"]: t for t in obs["proprio_terms"]}
        self.ang_vel_scale = float(proprio_by_name["ang_vel_body"]["scale"])
        self.dof_pos_scale = float(proprio_by_name["dof_pos_rel_rad"]["scale"])
        self.dof_vel_scale = float(proprio_by_name["dof_vel_rad_s"]["scale"])

        ankles = list(pol["ankle_zero_dof_vel_joints"])
        self.zero_dof_vel_policy_idx = np.array(
            [self.policy_joint_names.index(n) for n in ankles], dtype=np.int64
        )
        self.dof_vel_mask = np.ones(N_JOINTS, dtype=np.float64)
        self.dof_vel_mask[self.zero_dof_vel_policy_idx] = 0.0

        self.name = str(self.config["name"])
        self.control_dt_s = float(pol["control_dt_s"] if control_dt_s is None else control_dt_s)
        self.action_scale = float(pol["action_scale"])
        self.action_clip = float(pol["action_clip"])
        self.kp = _vec(gains["kp"], N_JOINTS, f"gains.{gains_variant}.kp")
        self.kd = _vec(gains["kd"], N_JOINTS, f"gains.{gains_variant}.kd")
        self.default_q = _vec(gains["default_q"], N_JOINTS, f"gains.{gains_variant}.default_q")
        self.default_q_policy = self.default_q.copy()

        self.history_init = str(pol["history_init"] if history_init is None else history_init)
        if self.history_init not in ("zeros", "training"):
            raise ValueError(f"history_init must be 'zeros' or 'training', got {self.history_init!r}")

        self.model_asset_key = str(model_asset or self.config["assets"]["onnx"])
        if infer is None:
            onnx_file = asset_path(self.model_asset_key)
            ort_runner = _OrtInfer2(onnx_file, self.config["onnx_runtime"], cache_subdir=self.name)
            self._infer: Callable[[np.ndarray], np.ndarray] = ort_runner
            self.onnx_sha256: str | None = ort_runner.sha256
            self.inference_backend: str = ort_runner.backend
            self.inference_runtime: dict = ort_runner.runtime_info
        else:
            self._infer = infer
            self.onnx_sha256 = None
            self.inference_backend = "custom"
            self.inference_runtime = {"backend": "custom"}

        self.controller_adaptation = extract_and_validate_controller_adaptation(
            self.config,
            kp=self.kp,
            kd=self.kd,
            spec=self.spec,
            policy_name=self.name,
            check_sim_plant=(gains_variant != "real_robot_yaml"),
        )

        self._history: deque[np.ndarray] = deque(maxlen=self.history_len)
        self.last_raw_action = np.zeros(N_JOINTS, dtype=np.float32)
        self.n_steps = 0
        self.reset()

    def reset(self) -> None:
        self._history.clear()
        for _ in range(self.history_len):
            self._history.append(np.zeros(self.single_dim, dtype=np.float32))
        self.last_raw_action = np.zeros(N_JOINTS, dtype=np.float32)
        self.n_steps = 0

    def mimic_terms(self, reference: RobotReference) -> np.ndarray:
        """Build 35-d TWIST2 mimic_obs: [lin_vel_body_xy(2), z(1), roll(1), pitch(1), ang_vel_z(1), dof_29(29)]."""
        pos = _vec(reference.root_pos_m, 3, "reference.root_pos_m")
        q_ref = _quat_unit(reference.root_quat_wxyz, "reference.root_quat_wxyz")
        v_world = _vec(reference.root_lin_vel_m_s, 3, "reference.root_lin_vel_m_s")
        w_body = _vec(reference.root_ang_vel_rad_s, 3, "reference.root_ang_vel_rad_s")
        j29 = _vec(reference.joint_pos_rad, N_JOINTS, "reference.joint_pos_rad")

        roll, pitch, _yaw = twist_rpy_from_quat_wxyz(q_ref)
        v_body = rotate_world_to_body(q_ref, v_world)
        return np.concatenate([
            v_body[0:2],
            np.array([pos[2], roll, pitch, w_body[2]], dtype=np.float64),
            j29,
        ])

    def proprio_terms(self, state: RobotState) -> np.ndarray:
        """Build 92-d TWIST2 proprio_obs: [gyro*0.25(3), roll_pitch(2), rel_q(29), masked_dq*0.05(29), last_act(29)]."""
        q29 = _vec(state.q, N_JOINTS, "state.q")
        dq29 = _vec(state.dq, N_JOINTS, "state.dq")
        q_imu = _quat_unit(state.quat_wxyz, "state.quat_wxyz")
        gyro = _vec(state.gyro_body, 3, "state.gyro_body")

        roll, pitch, _yaw = twist_rpy_from_quat_wxyz(q_imu)
        rel_q = (q29 - self.default_q) * self.dof_pos_scale
        dq_scaled = dq29 * self.dof_vel_mask * self.dof_vel_scale
        return np.concatenate([
            gyro * self.ang_vel_scale,
            np.array([roll, pitch], dtype=np.float64),
            rel_q,
            dq_scaled,
            self.last_raw_action.astype(np.float64),
        ])

    def observation(
        self,
        state: RobotState,
        reference: RobotReference,
        *,
        future_reference: RobotReference | None = None,
    ) -> np.ndarray:
        """Assemble the 1432-d float32 observation vector without mutating history."""
        mimic = self.mimic_terms(reference)
        proprio = self.proprio_terms(state)
        obs_full = np.concatenate([mimic, proprio]).astype(np.float32)
        obs_hist = np.concatenate(list(self._history)).astype(np.float32)
        future = mimic if future_reference is None else self.mimic_terms(future_reference)
        return np.concatenate([obs_full, obs_hist, future.astype(np.float32)]).astype(np.float32)

    def split_observation(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Slice a 1432-d TWIST2 observation back into named semantic blocks."""
        o = np.asarray(obs)
        if o.shape != (self.obs_dim,):
            raise ValueError(f"expected obs shape ({self.obs_dim},), got {o.shape}")
        return {
            "ref_lin_vel_body_xy": o[0:2],
            "ref_root_height": o[2:3],
            "ref_roll_pitch": o[3:5],
            "ref_ang_vel_z": o[5:6],
            "ref_dof_pos": o[6:35],
            "gyro": o[35:38],
            "imu_roll_pitch": o[38:40],
            "dof_pos_rel": o[40:69],
            "dof_vel": o[69:98],
            "last_action": o[98:127],
            "history": o[127:1397].reshape(self.history_len, self.single_dim),
            "future": o[1397:1432],
        }

    def step(self, state: RobotState, reference: RobotReference) -> np.ndarray:
        """Compute 1432-d obs, run ONNX, advance history & last_action, return 29 SDK joint targets (rad)."""
        obs = self.observation(state, reference)
        obs_full = obs[: self.single_dim].copy()

        raw_out = np.asarray(self._infer(obs[None, :]), dtype=np.float32)
        if raw_out.shape != (1, N_JOINTS):
            raise ValueError(f"TWIST2 model returned shape {raw_out.shape}, expected (1, {N_JOINTS})")
        raw = raw_out[0]
        if not np.all(np.isfinite(raw)):
            raise ValueError("TWIST2 model returned non-finite action")

        # Update history AFTER reading obs_hist; training init fills all 10 slots after first step (episode_length<=1)
        if self.history_init == "training" and self.n_steps == 0:
            self._history.clear()
            for _ in range(self.history_len):
                self._history.append(obs_full)
        else:
            self._history.append(obs_full)
        self.last_raw_action = raw.copy()
        self.n_steps += 1

        clipped = np.clip(raw.astype(np.float64), -self.action_clip, self.action_clip)
        return self.default_q + self.action_scale * clipped

    def describe(self) -> dict:
        return {
            "name": self.name,
            "model_asset": self.model_asset_key,
            "onnx_sha256": self.onnx_sha256,
            "gains_variant": self.gains_variant,
            "control_dt_s": self.control_dt_s,
            "action_dim": N_JOINTS,
            "obs_dim": self.obs_dim,
            "history_init": self.history_init,
        }


def _quat_from_rpy_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Intrinsic ZYX Euler (roll, pitch, yaw) to unit quaternion [w, x, y, z] without scipy."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)


def default_reference(
    root_xy: tuple[float, float] = (0.0, 0.0),
    yaw_rad: float = 0.0,
    *,
    cfg: dict | None = None,
) -> RobotReference:
    """TWIST2 idle standing reference (DEFAULT_MIMIC_OBS_G1, z = 0.80 m, shoulder_roll = +-0.4 rad)."""
    c = load_config("wbc_twist2") if cfg is None else cfg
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
