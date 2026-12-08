"""Leju Roban S17 HEFT student whole-body RL policy adapter behind wbc_deploy.interfaces.WholeBodyPolicy.

Pinned to Leek-LYK/lejulab_platform@3d904079c17c1406ba997b1a829a3f3f83ac8189 (`HeftRLController`,
`src/leju-controllers/leju-rl-controller/config/17/controllers/config_heft.yaml`,
`src/leju-controllers/leju-rl-controller/config/17/policy/heft/heft_roban_10w.onnx`).

Contract
--------
Inputs:
  state:      RobotState (contracts.messages): q, dq (21,) rad, rad/s in Roban S17 SDK order (`ROBAN_21_JOINTS`);
              quat_wxyz (4,) root orientation [w, x, y, z] (Z up); gyro_body (3,) rad/s.
  reference:  RobotReference (contracts.messages): root_pos_m (3,) m, root_quat_wxyz (4,),
              joint_pos_rad (21,) rad in Roban S17 SDK order (joint velocities are not read by HEFT).
Outputs:
  target_q:   (21,) float64 joint position targets in Roban S17 SDK order (rad):
              default_q + map_heft_to_sdk(joint_direction * filtered_action * action_scale),
              with action_clip = 10.0 and action EMA alpha = 0.9.
Observation (1313 float32):
  S = 13 future/past reference slots ([0, 1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -4, -8]),
  H = 9 proprio history taps ([0, 1, 2, 3, 4, 8, 12, 16, 20]), P = 8 previous raw actions:
    [boot_indicator (1),
     ref_pos_diff_in_ref0 ((S-1)*3 = 36),
     rel_rot6d_col_major (S*6 = 78),
     ref_jpos_heft (S*21 = 273),
     ref_jpos_err_heft (S*21 = 273),
     ref_root_z (S = 13),
     ref_proj_gravity (S*3 = 39),
     angvel_hist (H*3 = 27),
     projg_hist (H*3 = 27),
     jpos_hist (H*21 = 189),
     jvel_hist (H*21 = 189),
     prev_actions (P*21 = 168)]  -> total 1313.
Causal streaming lookahead (`preview_s`):
  Matches upstream `LiveHeftReferenceProvider` (`cursor_delay = 0.16 s` = 8 ticks at 50 Hz):
  `step(state, reference)` buffers received references causally, places the tracking cursor at
  `newest - round(preview_s / control_dt_s)`, and indexes `future_steps` relative to that cursor
  (clamped at buffer boundaries). Explicit window evaluation is also available via `step_window(...)`.
Time Base:
  Fixed control period `control_dt_s = 0.02 s` (50 Hz nominal; caller drives tick cadence).
Failure Behavior:
  Non-finite or wrongly shaped state/reference/model output, zero-norm quaternions, or missing/mismatched
  assets raise ValueError or AssetMissing/AssetHashMismatch. Internal buffers and boot counter advance
  ONLY after a successful finite inference.
"""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from ...assets import asset_path, sha256_file
from ...config import load_config
from ...contracts.messages import RobotReference, RobotState
from ...contracts.robot_spec import JointIndexMap, load_robot_spec
from ..policy_binding import extract_and_validate_controller_adaptation


def _rotation6_col_major(matrix: np.ndarray) -> np.ndarray:
    """Column-major 6D rotation [col0; col1] matching upstream HeftRLController::quatToRot6d."""
    m = np.asarray(matrix, dtype=np.float64)
    return np.concatenate([m[:, 0], m[:, 1]])


def _vec(arr, n: int, label: str) -> np.ndarray:
    v = np.asarray(arr, dtype=np.float64)
    if v.shape != (n,):
        raise ValueError(f"{label} must have shape ({n},), got {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{label} contains non-finite values")
    return v


def _quat_to_rot(q_wxyz, label: str) -> Rotation:
    q = _vec(q_wxyz, 4, label)
    n = float(np.linalg.norm(q))
    if n < 1e-6:
        raise ValueError(f"{label} has near-zero norm")
    q = q / n
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


class _OrtInferHeft:
    """Lazy-imported ONNX Runtime single-session runner for HEFT (input (1, 1313) -> output (1, 21))."""

    def __init__(self, onnx_path: Path, ort_cfg: dict, *, input_name: str, output_name: str, expected_obs_dim: int):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(ort_cfg.get("intra_op_num_threads", 1))
        opts.inter_op_num_threads = int(ort_cfg.get("inter_op_num_threads", 1))
        opts.log_severity_level = 3
        spin = ort_cfg.get("allow_spinning")
        if spin is not None:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "1" if bool(spin) else "0")
        providers = list(ort_cfg.get("providers", ["CPUExecutionProvider"]))
        self.path = onnx_path
        self.sha256 = sha256_file(onnx_path)
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        ins = self.session.get_inputs()
        in_map = {i.name: i for i in ins}
        out_map = {o.name: o for o in self.session.get_outputs()}
        if input_name not in in_map:
            raise ValueError(f"HEFT ONNX missing input {input_name!r}; available {list(in_map)}")
        if output_name not in out_map:
            raise ValueError(f"HEFT ONNX missing output {output_name!r}; available {list(out_map)}")
        if in_map[input_name].shape[-1] != expected_obs_dim:
            raise ValueError(f"HEFT ONNX input dim {in_map[input_name].shape} != expected {expected_obs_dim}")
        self.input_name = input_name
        self.output_name = output_name
        warmup = int(ort_cfg.get("warmup_runs", 0))
        if warmup > 0:
            z = np.zeros((1, expected_obs_dim), dtype=np.float32)
            for _ in range(warmup):
                self.session.run([self.output_name], {self.input_name: z})

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.session.run([self.output_name], {self.input_name: obs})[0]


def default_reference(
    *,
    cfg: dict | None = None,
    root_xy: tuple[float, float] | np.ndarray = (0.0, 0.0),
    yaw_rad: float = 0.0,
    seq: int = 0,
    t_capture_s: float = 0.0,
    t_host_publish_s: float = math.nan,
    status: str = "stance",
    source: str = "stance",
) -> RobotReference:
    """Neutral standing 21-DoF Roban S17 RobotReference at `(root_xy, yaw_rad)`."""
    c = load_config("wbc_heft_roban_s17") if cfg is None else cfg
    dm = c["default_mimic_reference"]
    xy = np.asarray(root_xy, dtype=np.float64).reshape(2)
    pos = np.array([xy[0], xy[1], float(dm["root_pos_m"][2])], dtype=np.float64)
    q = np.array([math.cos(0.5 * float(yaw_rad)), 0.0, 0.0, math.sin(0.5 * float(yaw_rad))], dtype=np.float64)
    jpos = np.asarray(dm["joint_pos_rad"], dtype=np.float64).copy()
    return RobotReference(
        seq=int(seq),
        t_capture_s=float(t_capture_s),
        t_host_publish_s=float(t_host_publish_s),
        root_pos_m=pos,
        root_quat_wxyz=q,
        joint_pos_rad=jpos,
        root_lin_vel_m_s=np.zeros(3, dtype=np.float64),
        root_ang_vel_rad_s=np.zeros(3, dtype=np.float64),
        joint_vel_rad_s=np.zeros(jpos.size, dtype=np.float64),
        status=status,
        source=source,
    )


class HeftPolicy:
    """WholeBodyPolicy adapter for Leju Roban S17 HEFT whole-body tracker (21-DoF, 1313-d obs, 50 Hz)."""

    def __init__(
        self,
        *,
        cfg: dict | None = None,
        model_asset: str | None = None,
        gains_variant: str = "heft_default",
        preview_s: float | None = None,
        align_initial_yaw: bool | None = None,
        infer: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.config = dict(load_config("wbc_heft_roban_s17") if cfg is None else cfg)
        self.name = str(self.config.get("name", "heft_roban_s17"))
        self.spec = load_robot_spec(self.config.get("robot_config", "robot_roban_s17_21dof"))
        self.n_joints = int(self.spec.n)
        pol = self.config["policy"]
        gains_map = self.config["gains"]
        if gains_variant not in gains_map:
            raise ValueError(f"unknown gains_variant {gains_variant!r}; expected one of {tuple(gains_map)}")
        gains = gains_map[gains_variant]
        self.gains_variant = gains_variant

        self.control_dt_s = float(pol["control_dt_s"])
        self.reference_step_s = float(pol.get("reference_step_s", self.control_dt_s))
        self.future_steps = [int(x) for x in pol["future_steps"]]
        self.history_taps = [int(x) for x in pol["history_steps"]]
        self.prev_action_steps = int(pol["prev_action_steps"])
        self.boot_indicator_max = float(pol["boot_indicator_max"])
        self.action_clip = float(pol["action_clip"])
        self.action_alpha = float(pol["action_alpha"])
        self.expected_obs_dim = int(pol["expected_obs_dim"])
        self.align_initial_yaw = bool(pol.get("align_initial_yaw", True) if align_initial_yaw is None else align_initial_yaw)
        self.imu_on_torso = bool(pol.get("imu_on_torso", False))
        self.window_len = len(self.future_steps)
        if not (0.0 <= self.action_alpha <= 1.0):
            raise ValueError(f"action_alpha must be in [0, 1], got {self.action_alpha}")

        req_preview = float(pol.get("preview_s", 0.16) if preview_s is None else preview_s)
        if not (math.isfinite(req_preview) and req_preview >= 0.0):
            raise ValueError(f"preview_s must be finite and >= 0, got {req_preview}")
        self.preview_steps = int(round(req_preview / self.control_dt_s))
        self.effective_preview_s = float(self.preview_steps * self.control_dt_s)

        self.policy_joint_names = tuple(pol["policy_joint_names"])
        self.jmap = JointIndexMap(self.spec.joint_names, self.policy_joint_names)
        self._waist_sdk_idx = self.spec.index("waist_yaw_joint")
        self.joint_direction_heft = _vec(pol["joint_direction_heft_order"], self.n_joints, "joint_direction_heft_order")
        self.action_scale_heft = _vec(pol["action_scale_heft_order"], self.n_joints, "action_scale_heft_order")

        self.kp = _vec(gains["kp"], self.n_joints, "kp")
        self.kd = _vec(gains["kd"], self.n_joints, "kd")
        self.default_q = _vec(gains["default_q"], self.n_joints, "default_q")
        self.controller_adaptation = extract_and_validate_controller_adaptation(
            self.config,
            kp=self.kp,
            kd=self.kd,
            spec=self.spec,
            policy_name=self.name,
            check_sim_plant=False,
        )

        # Verify observation dimension matches formula
        S = self.window_len
        H = len(self.history_taps)
        computed_obs = 1 + (S - 1) * 3 + S * 6 + S * self.n_joints * 2 + S + S * 3 + H * (3 + 3 + 2 * self.n_joints) + self.prev_action_steps * self.n_joints
        if computed_obs != self.expected_obs_dim:
            raise ValueError(f"HEFT obs dim formula {computed_obs} != expected_obs_dim {self.expected_obs_dim}")

        if infer is not None:
            self._infer = infer
            self.model_sha256: str | None = None
        else:
            asset_name = model_asset or str(self.config["assets"]["policy_onnx"])
            onnx_path = asset_path(asset_name, verify=True)
            runner = _OrtInferHeft(
                onnx_path,
                self.config.get("onnx_runtime", {}),
                input_name=str(pol.get("input_name", "policy")),
                output_name=str(pol.get("output_name", "action")),
                expected_obs_dim=self.expected_obs_dim,
            )
            self._infer = runner
            self.model_sha256 = runner.sha256

        self._cap = max(self.history_taps) + 1
        self._min_future_step = min(self.future_steps)
        self._max_future_step = max(self.future_steps)
        self._ref_buf_maxlen = max(1, self.preview_steps + max(0, -self._min_future_step) + max(0, self._max_future_step) + 4)
        self.reset()

    def reset(self) -> None:
        self._angvel_buf = [np.zeros(3, dtype=np.float64) for _ in range(self._cap)]
        self._projg_buf = [np.zeros(3, dtype=np.float64) for _ in range(self._cap)]
        self._jpos_buf = [np.zeros(self.n_joints, dtype=np.float64) for _ in range(self._cap)]
        self._jvel_buf = [np.zeros(self.n_joints, dtype=np.float64) for _ in range(self._cap)]
        self._action_buf = [np.zeros(self.n_joints, dtype=np.float64) for _ in range(max(1, self.prev_action_steps))]
        self._boot_counter = float(self.boot_indicator_max)
        self._history_primed = False
        self._filtered_action: np.ndarray | None = None
        self.last_action = np.zeros(self.n_joints, dtype=np.float64)
        self._dummy_yaw: float | None = None
        self._ref_buf: deque[tuple[np.ndarray, Rotation, np.ndarray]] = deque(maxlen=self._ref_buf_maxlen)
        self.last_tracked_reference: RobotReference | None = None

    def _compute_aligned_base(self, r_imu: Rotation, q_sdk: np.ndarray, ref_rot0: Rotation) -> tuple[Rotation, float]:
        r_root = r_imu
        if self.imu_on_torso:
            r_root = r_imu * Rotation.from_euler("z", -float(q_sdk[self._waist_sdk_idx]))
        dummy_yaw = self._dummy_yaw
        if dummy_yaw is None:
            if self.align_initial_yaw:
                r_bt = ref_rot0 * r_root.inv()
                rv = r_bt.as_rotvec()
                ang = float(np.linalg.norm(rv))
                dummy_yaw = -ang if (ang > 1e-8 and rv[2] > 0.0) else ang
            else:
                dummy_yaw = 0.0
        rq_aligned = Rotation.from_euler("z", dummy_yaw).inv() * r_root
        return rq_aligned, dummy_yaw

    def step_window(
        self,
        state: RobotState,
        ref_pos_win: np.ndarray,
        ref_rotations: Rotation,
        ref_q_win: np.ndarray,
    ) -> np.ndarray:
        """Evaluate HEFT on an explicit S-slot reference window (positions (S,3), rotations (S,), joints (S,21) SDK order)."""
        q_sdk = _vec(state.q, self.n_joints, "state.q")
        dq_sdk = _vec(state.dq, self.n_joints, "state.dq")
        r_imu = _quat_to_rot(state.quat_wxyz, "state.quat_wxyz")
        omega = _vec(state.gyro_body, 3, "state.gyro_body")

        f_pos = np.asarray(ref_pos_win, dtype=np.float64)
        ref_q = np.asarray(ref_q_win, dtype=np.float64)
        S = self.window_len
        if f_pos.shape != (S, 3) or ref_q.shape != (S, self.n_joints) or ref_rotations.single or len(ref_rotations) != S:
            raise ValueError(f"Expected finite {S}-slot HEFT window: pos {(S, 3)}, q {(S, self.n_joints)}")
        if not (np.all(np.isfinite(f_pos)) and np.all(np.isfinite(ref_q)) and np.all(np.isfinite(ref_rotations.as_quat()))):
            raise ValueError("HEFT reference window contains non-finite values")

        rq_aligned, next_dummy_yaw = self._compute_aligned_base(r_imu, q_sdk, ref_rotations[0])
        proj_g = r_imu.inv().apply([0.0, 0.0, -1.0])
        n_g = float(np.linalg.norm(proj_g))
        if n_g > 1e-12:
            proj_g = proj_g / n_g

        q_heft = self.joint_direction_heft * self.jmap.to_dst(q_sdk)
        v_heft = self.joint_direction_heft * self.jmap.to_dst(dq_sdk)

        if not self._history_primed:
            angvel_buf = [omega.copy() for _ in range(self._cap)]
            projg_buf = [proj_g.copy() for _ in range(self._cap)]
            jpos_buf = [q_heft.copy() for _ in range(self._cap)]
            jvel_buf = [v_heft.copy() for _ in range(self._cap)]
            action_buf = [np.zeros(self.n_joints, dtype=np.float64) for _ in range(max(1, self.prev_action_steps))]
        else:
            angvel_buf = list(self._angvel_buf)
            projg_buf = list(self._projg_buf)
            jpos_buf = list(self._jpos_buf)
            jvel_buf = list(self._jvel_buf)
            action_buf = list(self._action_buf)

        angvel_buf = [omega.copy()] + angvel_buf[:-1]
        projg_buf = [proj_g.copy()] + projg_buf[:-1]
        jpos_buf = [q_heft.copy()] + jpos_buf[:-1]
        jvel_buf = [v_heft.copy()] + jvel_buf[:-1]
        action_buf = [self.last_action.copy()] + action_buf[:-1]

        f_jpos = self.jmap.to_dst(ref_q) * self.joint_direction_heft
        obs_parts: list[np.ndarray] = [np.array([self._boot_counter / self.boot_indicator_max], dtype=np.float64)]
        r0_inv = ref_rotations[0].inv()
        for i in range(1, S):
            obs_parts.append(r0_inv.apply(f_pos[i] - f_pos[0]))
        rel_mats = (rq_aligned.inv() * ref_rotations).as_matrix()
        for i in range(S):
            obs_parts.append(_rotation6_col_major(rel_mats[i]))
        for i in range(S):
            obs_parts.append(f_jpos[i])
        for i in range(S):
            obs_parts.append(f_jpos[i] - q_heft)
        obs_parts.append(f_pos[:, 2])
        for i in range(S):
            obs_parts.append(ref_rotations[i].inv().apply([0.0, 0.0, -1.0]))
        obs_parts.append(np.concatenate([angvel_buf[k] for k in self.history_taps]))
        obs_parts.append(np.concatenate([projg_buf[k] for k in self.history_taps]))
        obs_parts.append(np.concatenate([jpos_buf[k] for k in self.history_taps]))
        obs_parts.append(np.concatenate([jvel_buf[k] for k in self.history_taps]))
        obs_parts.append(np.concatenate([action_buf[k] for k in range(self.prev_action_steps)]))

        obs = np.concatenate(obs_parts).astype(np.float32)[None]
        if obs.shape != (1, self.expected_obs_dim) or not np.all(np.isfinite(obs)):
            raise ValueError(f"Non-finite or misshaped HEFT observation: {obs.shape}")

        raw_out = np.asarray(self._infer(obs), dtype=np.float64).reshape(-1)
        if raw_out.shape != (self.n_joints,) or not np.all(np.isfinite(raw_out)):
            raise ValueError(f"Non-finite or misshaped HEFT output: {raw_out.shape}")

        raw_action = np.clip(raw_out, -self.action_clip, self.action_clip)
        if self._filtered_action is None or self.action_alpha >= 1.0:
            next_filtered = raw_action.copy()
        else:
            next_filtered = (1.0 - self.action_alpha) * self._filtered_action + self.action_alpha * raw_action

        # Commit state atomically after finite inference succeeds
        self._dummy_yaw = next_dummy_yaw
        self._history_primed = True
        self._angvel_buf = angvel_buf
        self._projg_buf = projg_buf
        self._jpos_buf = jpos_buf
        self._jvel_buf = jvel_buf
        self._action_buf = action_buf
        self.last_action = raw_action.copy()
        self._filtered_action = next_filtered
        self._boot_counter = max(self._boot_counter - 1.0, 0.0)

        q_target_heft = self.joint_direction_heft * (next_filtered * self.action_scale_heft)
        return self.default_q + self.jmap.to_src(q_target_heft)

    def step(self, state: RobotState, reference: RobotReference) -> np.ndarray:
        """Strictly causal single-tick WholeBodyPolicy interface using the preview/history FIFO buffer."""
        pos = _vec(reference.root_pos_m, 3, "reference.root_pos_m")
        rot = _quat_to_rot(reference.root_quat_wxyz, "reference.root_quat_wxyz")
        q_ref = _vec(reference.joint_pos_rad, self.n_joints, "reference.joint_pos_rad")

        # Build candidate buffer without mutating self._ref_buf until step_window succeeds
        cand = deque(self._ref_buf, maxlen=self._ref_buf_maxlen)
        sample = (pos.copy(), rot, q_ref.copy())
        if not cand:
            prime_count = max(1, self.preview_steps + max(0, -self._min_future_step) + 1)
            for _ in range(prime_count):
                cand.append(sample)
        else:
            cand.append(sample)

        n_buf = len(cand)
        cursor = max(0, n_buf - 1 - self.preview_steps)
        pos_win = np.empty((self.window_len, 3), dtype=np.float64)
        q_win = np.empty((self.window_len, self.n_joints), dtype=np.float64)
        rots_list: list[Rotation] = []
        for i, offset in enumerate(self.future_steps):
            idx = min(max(cursor + offset, 0), n_buf - 1)
            p_i, r_i, q_i = cand[idx]
            pos_win[i] = p_i
            rots_list.append(r_i)
            q_win[i] = q_i
        rots = Rotation.concatenate(rots_list)

        q_target = self.step_window(state, pos_win, rots, q_win)
        self._ref_buf = cand
        self.last_tracked_reference = reference
        return q_target


__all__ = ["HeftPolicy", "default_reference"]
