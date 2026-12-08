"""YAHMP whole-body RL policy adapter behind wbc_deploy.interfaces.WholeBodyPolicy.

Pinned to hucebot/yahmp (synced with upstream fabio-amadio/yahmp@7953a1f4, arXiv:2607.19903)
via configs/wbc_yahmp.json and configs/assets_yahmp.json.

Contract
--------
Inputs:
  state:      RobotState (contracts.messages): q, dq (29,) rad, rad/s in SDK joint order;
              quat_wxyz (4,) pelvis IMU quaternion [w, x, y, z] (Z up); gyro_body (3,) rad/s.
  reference:  RobotReference (contracts.messages): root_pos_m (3,) m, root_quat_wxyz (4,),
              root_lin_vel_m_s (3,) m/s in reference world W, root_ang_vel_rad_s (3,) rad/s in
              pelvis body frame, joint_pos_rad (29,) rad, joint_vel_rad_s (29,) rad/s (SDK order).
Outputs:
  target_q:   (29,) float64 joint position targets in SDK joint order (rad):
              reference.joint_pos_rad + action_offset + action_scale * raw_29
              (YAHMP residual_joint_position semantics; optionally clipped by action_clip if set).
Observation (1727 float32):
  [current (157) | history (10 x 157 = 1570, oldest first [t-10, ..., t-1])]
  current = [command (64) | proprio (93)]:
    command (64): [joint_pos_rad (29), joint_vel_rad_s (29), anchor_lin_vel_body_xy (2),
                   anchor_ang_vel_body_z (1), anchor_pos_z_m (1), roll_rad (1), pitch_rad (1)]
    proprio (93): [gyro_body (3), projected_gravity (3), q - default_q (29), dq (29), last_raw_action (29)]
Units & Frames:
  SI units (m, rad, m/s, rad/s, N m, s). Reference linear velocity is rotated from world W into the
  reference pelvis body frame; reference angular velocity and IMU gyro are body-frame.
Time Base:
  Fixed control period control_dt_s = 0.02 s (50 Hz nominal; caller drives tick cadence).
Failure Behavior:
  Non-finite or wrongly shaped state/reference/model output, zero-norm quaternions,
  or missing/mismatched assets raise ValueError or AssetMissing/AssetHashMismatch.
  History and last_raw_action advance only after a successful inference (fail-safe for G1Controller).
Verification:
  g1_teleop/tests/test_yahmp_policy.py (observation layout, history timing, residual action, ONNX determinism).
"""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
from typing import Callable

import numpy as np

from ...assets import asset_path, sha256_file
from ...config import load_config
from ...contracts.messages import N_JOINTS, RobotReference, RobotState
from ...contracts.robot_spec import load_robot_spec
from ..policy_binding import extract_and_validate_controller_adaptation
from .twist import rotate_world_to_body, twist_rpy_from_quat_wxyz
from .twist2 import _quat_unit, _vec

_GRAVITY_UNIT_W = np.array([0.0, 0.0, -1.0], dtype=np.float64)


class _OrtInferYahmp:
    """Lazy-imported ONNX Runtime single-session runner for YAHMP (input (1, 1727) -> output (1, 29))."""

    def __init__(self, onnx_path: Path, ort_cfg: dict) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(ort_cfg.get("intra_op_num_threads", 1))
        opts.inter_op_num_threads = int(ort_cfg.get("inter_op_num_threads", 1))
        providers = list(ort_cfg.get("providers", ["CPUExecutionProvider"]))
        self.path = onnx_path
        self.sha256 = sha256_file(onnx_path)
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        ins = self.session.get_inputs()
        outs = self.session.get_outputs()
        if len(ins) != 1 or len(outs) != 1:
            raise ValueError(f"YAHMP ONNX must have 1 input and 1 output, got {len(ins)} and {len(outs)}")
        self.input_name = ins[0].name
        self.output_name = outs[0].name

    def __call__(self, obs_1x1727: np.ndarray) -> np.ndarray:
        return self.session.run([self.output_name], {self.input_name: obs_1x1727})[0]


class YahmpPolicy:
    """WholeBodyPolicy adapter for hucebot/yahmp ONNX nominal policy (29-DoF, 1727-d obs)."""

    def __init__(
        self,
        *,
        cfg: dict | None = None,
        model_asset: str | None = None,
        gains_variant: str = "mjlab_default",
        history_init: str | None = None,
        control_dt_s: float | None = None,
        infer: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.config = dict(load_config("wbc_yahmp") if cfg is None else cfg)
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
            raise ValueError("YAHMP policy joints must span all 29 SDK joints in SDK order")
        self.wrist_roll_sdk_idx = self.spec.indices(("left_wrist_roll_joint", "right_wrist_roll_joint"))

        self.command_dim = int(obs["command_dim"])
        self.proprio_dim = int(obs["proprio_dim"])
        self.single_dim = int(obs["single_dim"])
        self.history_len = int(obs["history_len"])
        self.obs_dim = int(obs["total_dim"])
        if self.command_dim + self.proprio_dim != self.single_dim:
            raise ValueError("command_dim + proprio_dim != single_dim")
        if self.single_dim * (1 + self.history_len) != self.obs_dim:
            raise ValueError("observation dims inconsistent with total_dim")

        semantics = str(pol["action_semantics"])
        if semantics != "residual_joint_position":
            raise ValueError(f"YahmpPolicy supports residual_joint_position only, got {semantics!r}")
        self.action_semantics = semantics

        self.name = str(self.config["name"])
        self.control_dt_s = float(pol["control_dt_s"] if control_dt_s is None else control_dt_s)
        self.action_scale = _vec(pol["action_scale"], N_JOINTS, "policy.action_scale")
        self.action_offset = float(pol.get("action_offset", 0.0))
        if not math.isfinite(self.action_offset):
            raise ValueError("policy.action_offset must be finite")
        clip_raw = pol.get("action_clip")
        self.action_clip = math.inf if clip_raw is None else float(clip_raw)
        if clip_raw is not None and not (math.isfinite(self.action_clip) and self.action_clip > 0.0):
            raise ValueError("policy.action_clip must be null or positive finite")

        self.kp = _vec(gains["kp"], N_JOINTS, f"gains.{gains_variant}.kp")
        self.kd = _vec(gains["kd"], N_JOINTS, f"gains.{gains_variant}.kd")
        self.default_q = _vec(gains["default_q"], N_JOINTS, f"gains.{gains_variant}.default_q")

        self.history_init = str(pol.get("history_init", "training") if history_init is None else history_init)
        if self.history_init not in ("training", "zeros"):
            raise ValueError(f"history_init must be 'training' or 'zeros', got {self.history_init!r}")

        self.model_asset_key = str(model_asset or self.config["assets"]["onnx"])
        if infer is None:
            onnx_file = asset_path(self.model_asset_key)
            self._infer: Callable[[np.ndarray], np.ndarray] = _OrtInferYahmp(onnx_file, self.config["onnx_runtime"])
            self.onnx_sha256: str | None = self._infer.sha256
        else:
            self._infer = infer
            self.onnx_sha256 = None

        self.controller_adaptation = extract_and_validate_controller_adaptation(
            self.config, kp=self.kp, kd=self.kd, spec=self.spec, policy_name=self.name, check_sim_plant=True
        )

        self._history: deque[np.ndarray] = deque(maxlen=self.history_len)
        self._history_ready = False
        self.last_raw_action = np.zeros(N_JOINTS, dtype=np.float32)
        self.n_steps = 0
        self.reset()

    def reset(self) -> None:
        self._history.clear()
        for _ in range(self.history_len):
            self._history.append(np.zeros(self.single_dim, dtype=np.float32))
        self._history_ready = False
        self.last_raw_action = np.zeros(N_JOINTS, dtype=np.float32)
        self.n_steps = 0

    def command_terms(self, reference: RobotReference) -> np.ndarray:
        """Build 64-d YAHMP command: [joint_pos(29), joint_vel(29), v_b_xy(2), w_b_z(1), z(1), roll(1), pitch(1)]."""
        pos = _vec(reference.root_pos_m, 3, "reference.root_pos_m")
        q_ref = _quat_unit(reference.root_quat_wxyz, "reference.root_quat_wxyz")
        q_ref_u = q_ref / float(np.linalg.norm(q_ref))
        v_world = _vec(reference.root_lin_vel_m_s, 3, "reference.root_lin_vel_m_s")
        w_body = _vec(reference.root_ang_vel_rad_s, 3, "reference.root_ang_vel_rad_s")
        j29 = _vec(reference.joint_pos_rad, N_JOINTS, "reference.joint_pos_rad")
        dq29 = _vec(reference.joint_vel_rad_s, N_JOINTS, "reference.joint_vel_rad_s")

        roll, pitch, _yaw = twist_rpy_from_quat_wxyz(q_ref_u)
        v_body = rotate_world_to_body(q_ref_u, v_world)
        return np.concatenate([
            j29,
            dq29,
            v_body[0:2],
            np.array([w_body[2], pos[2], roll, pitch], dtype=np.float64),
        ])

    def proprio_terms(self, state: RobotState) -> np.ndarray:
        """Build 93-d YAHMP proprio: [gyro(3), projected_gravity(3), q - default_q(29), dq(29), last_action(29)]."""
        q29 = _vec(state.q, N_JOINTS, "state.q")
        dq29 = _vec(state.dq, N_JOINTS, "state.dq")
        q_imu = _quat_unit(state.quat_wxyz, "state.quat_wxyz")
        q_imu_u = q_imu / float(np.linalg.norm(q_imu))
        gyro = _vec(state.gyro_body, 3, "state.gyro_body")

        proj_g = rotate_world_to_body(q_imu_u, _GRAVITY_UNIT_W)
        return np.concatenate([
            gyro,
            proj_g,
            q29 - self.default_q,
            dq29,
            self.last_raw_action.astype(np.float64),
        ])

    def observation(self, state: RobotState, reference: RobotReference) -> np.ndarray:
        """Assemble the 1727-d float32 observation vector without mutating history."""
        cmd = self.command_terms(reference)
        proprio = self.proprio_terms(state)
        current = np.concatenate([cmd, proprio]).astype(np.float32)
        if not self._history_ready and self.history_init == "training":
            # Matches YahmpObservationHistory: step 0 repeats c_0 H times before the first shift.
            obs_hist = np.tile(current, self.history_len).astype(np.float32)
        else:
            obs_hist = np.concatenate(list(self._history)).astype(np.float32)
        return np.concatenate([current, obs_hist]).astype(np.float32)

    def split_observation(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Slice a 1727-d YAHMP observation back into named semantic blocks."""
        o = np.asarray(obs)
        if o.shape != (self.obs_dim,):
            raise ValueError(f"expected obs shape ({self.obs_dim},), got {o.shape}")
        return {
            "ref_joint_pos": o[0:29],
            "ref_joint_vel": o[29:58],
            "ref_lin_vel_body_xy": o[58:60],
            "ref_ang_vel_z": o[60:61],
            "ref_root_height": o[61:62],
            "ref_roll_pitch": o[62:64],
            "base_ang_vel": o[64:67],
            "projected_gravity": o[67:70],
            "joint_pos": o[70:99],
            "joint_vel": o[99:128],
            "actions": o[128:157],
            "history": o[157:1727].reshape(self.history_len, self.single_dim),
        }

    def step(self, state: RobotState, reference: RobotReference) -> np.ndarray:
        """Compute 1727-d obs, run ONNX, advance history & last_action, return 29 SDK joint targets (rad)."""
        obs = self.observation(state, reference)
        obs_curr = obs[: self.single_dim].copy()
        j_ref = _vec(reference.joint_pos_rad, N_JOINTS, "reference.joint_pos_rad")

        raw_out = np.asarray(self._infer(obs[None, :]), dtype=np.float32)
        if raw_out.shape != (1, N_JOINTS):
            raise ValueError(f"YAHMP model returned shape {raw_out.shape}, expected (1, {N_JOINTS})")
        raw = raw_out[0]
        if not np.all(np.isfinite(raw)):
            raise ValueError("YAHMP model returned non-finite action")

        raw_f64 = raw.astype(np.float64)
        if math.isfinite(self.action_clip):
            raw_f64 = np.clip(raw_f64, -self.action_clip, self.action_clip)
        target = j_ref + self.action_offset + self.action_scale * raw_f64

        if not self._history_ready:
            if self.history_init == "training":
                self._history.clear()
                for _ in range(self.history_len):
                    self._history.append(obs_curr)
            else:
                self._history.append(obs_curr)
            self._history_ready = True
        else:
            self._history.append(obs_curr)
        self.last_raw_action = raw.copy()
        self.n_steps += 1
        return target

    def describe(self) -> dict:
        return {
            "name": self.name,
            "model_asset": self.model_asset_key,
            "onnx_sha256": self.onnx_sha256,
            "gains_variant": self.gains_variant,
            "action_semantics": self.action_semantics,
            "control_dt_s": self.control_dt_s,
            "action_dim": N_JOINTS,
            "obs_dim": self.obs_dim,
            "history_init": self.history_init,
        }


def default_reference(
    root_xy: tuple[float, float] = (0.0, 0.0),
    yaw_rad: float = 0.0,
    *,
    cfg: dict | None = None,
) -> RobotReference:
    """YAHMP nominal idle standing reference (default_joint_pos, FK pelvis height z = 0.757 m)."""
    from .twist2 import _quat_from_rpy_wxyz

    c = load_config("wbc_yahmp") if cfg is None else cfg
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
