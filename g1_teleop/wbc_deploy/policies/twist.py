"""TWIST general motion tracker as a g1_teleop WholeBodyPolicy (重构方案 §5.1, first-priority policy).

Re-implements, without copying code, the observation and action logic of YanjieZe/TWIST@42d8c134
(deploy_real/server_low_level_g1_sim.py and server_low_level_g1_real.py), cross-checked against the training environment
(legged_gym/legged_gym/envs/g1/g1_mimic_distill.py). Every rule and number lives in configs/wbc_twist.json with file:line
citations of that source; the network is the TorchScript checkpoint assets/twist_general_motion_tracker.pt exported to
ONNX by tools/twist_export_onnx.py (asset twist_general_tracker_onnx).

Input
  state      contracts.messages.RobotState: q, dq (29, SDK order; rad, rad/s); quat_wxyz = pelvis IMU orientation (only
             roll and pitch are observed, so the arbitrary IMU yaw origin on hardware does not matter); gyro_body = pelvis
             body-frame angular velocity (rad/s).
  reference  contracts.messages.RobotReference for this tick: root_pos_m (z = pelvis height above the floor, m),
             root_quat_wxyz (pelvis in world W), root_lin_vel_m_s (WORLD frame, m/s), root_ang_vel_rad_s (PELVIS body
             frame, rad/s), joint_pos_rad (29, SDK order). TWIST does not observe joint_vel_rad_s or the root x / y.
Output
  step() -> (29,) joint position targets, SDK order, rad. Driven joints (23): default + 0.5 * clip(raw, -10, 10).
  Wrists: roll = reference wrist roll, pitch / yaw = 0 (TWIST deploy rule; wrists.roll_target = "zero" reproduces the
  training condition, where all wrist joints were fixed at 0). kp / kd / default_q are (29,) SDK-order attributes; the
  PD law TWIST was trained and deployed with is tau = kp (q* - q) - kd dq (target velocity 0).
Observation (1155 float32) = [mimic 31 | proprio 74 | history 10 x 105, oldest first]
  mimic    [0] reference root height (m)
           [1:4] reference roll, pitch, yaw: intrinsic Z-Y-X Euler angles of root_quat_wxyz; the yaw is the ABSOLUTE
                 world heading of the reference (the robot's own yaw is never observed)
           [4:7] R(q_ref)^T root_lin_vel_m_s: reference linear velocity in the reference ROOT frame (full rotation)
           [7]   reference yaw rate = root_ang_vel_rad_s[2] (body frame, as TWIST's quat_rotate_inverse(...)[2])
           [8:31] reference joint angles, policy order (absolute, unscaled)
  proprio  [31:34] gyro_body x 0.25 | [34:36] robot roll, pitch | [36:59] q - default | [59:82] dq x 0.05 with the
           four ankle entries set to 0 | [82:105] previous raw (unclipped) network output, zeros after reset
  history  previous 10 [mimic | proprio] vectors, oldest first, appended after each successful inference.
           history_init "zeros" (TWIST deploy) or "training" (step 0 sees zeros, steps 0 and 1 refill the history with
           copies of the newest vector, normal shifting afterwards).
Units, frames, time base: contracts.conventions (W: +X forward, +Y left, +Z up, floor z = 0; quaternions [w, x, y, z];
  metres, seconds, radians). The caller clocks step() every control_dt_s = 0.02 s; the policy keeps no clock and does
  not judge reference age (staleness and loss fallback belong to the state machine).
  TWIST samples its training reference one control step ahead (20 ms); a live stream cannot, so the adapter uses the
  reference it is given and any lookahead is the caller's decision.
Failure behaviour: ValueError on wrong shapes, non-finite or zero-norm inputs, a reference failing validate(), or a
  non-finite / wrongly shaped network output. History and last action advance only after a successful inference, so a
  failed step leaves the policy unchanged (the caller damps, then reset()). No joint-limit clipping or slew limiting is
  done here (TWIST has none either); that is the controller's job.
Verification: tests/test_twist_observation.py (every observation term against an independent scipy computation,
  history order, action and wrist rules with a stub network), tests/test_twist_spec.py (joint maps, gains, defaults
  against the TWIST sources), tests/test_twist_onnx.py (exported ONNX against TorchScript golden outputs),
  tests/test_twist_sim.py (observation identical to a literal transcription of TWIST's MuJoCo loop; short sim2sim stand).
Runtime: numpy and the contracts (numpy + scipy); onnxruntime is imported lazily. Python 3.10 compatible.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ...config import load_config
from ...contracts.conventions import quat_normalize_wxyz, quat_wxyz_from_rotation
from ...contracts.messages import N_JOINTS, RobotReference, RobotState
from ...contracts.robot_spec import JointIndexMap, RobotSpec, load_robot_spec
from ..policy_binding import extract_and_validate_controller_adaptation

CONFIG_NAME = "wbc_twist"
POLICY_NAME = "twist_general_v1"
CONTROL_DT_S = 0.02
HISTORY_INIT_MODES = ("zeros", "training")
WRIST_ROLL_TARGETS = ("reference", "zero")

InferFn = Callable[[np.ndarray], np.ndarray]


# ---- geometry, written exactly like the TWIST helpers (deploy_real/data_utils/rot_utils.py) -----------------------
def twist_rpy_from_quat_wxyz(q_wxyz) -> np.ndarray:
    """(roll, pitch, yaw) in rad of a [w, x, y, z] quaternion, as rot_utils.py:3-20 quatToEuler (Z-Y-X intrinsic;
    pitch saturates at +-pi/2 when |2(wy - zx)| >= 1). The quaternion is used as given (callers normalise)."""
    w, x, y, z = (float(v) for v in q_wxyz)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw], dtype=np.float64)


def rotate_world_to_body(q_wxyz, v_world) -> np.ndarray:
    """R(q)^T v: a world vector expressed in the body frame of q = [w, x, y, z] (TWIST quat_rotate_inverse,
    rot_utils.py:24-52, which takes [x, y, z, w]; identical formula a - b + c)."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    v = np.asarray(v_world, dtype=np.float64)
    w, u = q[0], q[1:4]
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(u, v) * (2.0 * w)
    c = u * (2.0 * float(np.dot(u, v)))
    return a - b + c


# ---- configuration ------------------------------------------------------------------------------------------------
def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"wbc_twist config: {msg}")


def _finite_array(x, shape: tuple[int, ...], name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


class _OrtInfer:
    """onnxruntime session wrapper: (1, 1155) float32 -> (23,) float32."""

    def __init__(self, model_path: Path, cfg: dict) -> None:
        import onnxruntime as ort   # lazy: the robot runtime has the CPU build, tests may run without it

        rt = cfg.get("onnx_runtime", {})
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(rt.get("intra_op_num_threads", 1))
        so.inter_op_num_threads = int(rt.get("inter_op_num_threads", 1))
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = [p for p in rt.get("providers", ["CPUExecutionProvider"]) if p in ort.get_available_providers()]
        if not providers:
            raise RuntimeError("none of the configured onnxruntime providers is available")
        self.session = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
        net = cfg["network"]
        inp, out = self.session.get_inputs(), self.session.get_outputs()
        if len(inp) != 1 or len(out) != 1 or inp[0].name != net["input_name"] or out[0].name != net["output_name"]:
            raise ValueError(f"unexpected ONNX signature {[i.name for i in inp]} -> {[o.name for o in out]}")
        if inp[0].shape[-1] != net["obs_dim"] or out[0].shape[-1] != net["action_dim"]:
            raise ValueError(f"unexpected ONNX shapes {inp[0].shape} -> {out[0].shape}")
        self._in = net["input_name"]
        self._out = net["output_name"]
        self.model_path = Path(model_path)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.session.run([self._out], {self._in: obs})[0]


class TwistPolicy:
    """TWIST student policy behind wbc_deploy.interfaces.WholeBodyPolicy (see the module docstring for the contract).

    infer:      optional callable (1, 1155) float32 -> (1, 23) or (23,) raw actions (tests use a stub); default is an
                onnxruntime CPU session on `model_path` or on the manifest asset configs/wbc_twist.json assets.onnx
                (sha256-checked; AssetMissing if absent).
    history_init / wrist_roll_target: override the config (observation.history_init, wrists.roll_target).
    """

    name: str = POLICY_NAME
    control_dt_s: float = CONTROL_DT_S

    def __init__(self, *, config_name: str = CONFIG_NAME, infer: Optional[InferFn] = None,
                 model_path: Optional[str | Path] = None, history_init: Optional[str] = None,
                 wrist_roll_target: Optional[str] = None, cfg: Optional[dict] = None) -> None:
        cfg = dict(load_config(config_name) if cfg is None else cfg)
        self.config = cfg
        _check(cfg["name"] == POLICY_NAME, f"name {cfg['name']!r} != {POLICY_NAME!r}")
        _check(abs(float(cfg["control"]["control_dt_s"]) - CONTROL_DT_S) < 1e-12, "control_dt_s must be 0.02")
        self.spec: RobotSpec = load_robot_spec(cfg.get("robot_config", "robot_g1_29dof"))
        _check(self.spec.n == N_JOINTS, "robot spec must have 29 joints")

        self.policy_joint_names: tuple[str, ...] = tuple(cfg["policy_joint_names"])
        self.n_actions = len(self.policy_joint_names)
        net = cfg["network"]
        _check(self.n_actions == int(net["action_dim"]), "policy_joint_names must match network.action_dim")
        self.joint_map = JointIndexMap(self.spec.joint_names, self.policy_joint_names, allow_subset=True)
        self.policy_sdk_idx = self.joint_map.dst_from_src.copy()     # (23,) SDK index of each policy joint

        joints = cfg["joints"]
        missing = [n for n in self.spec.joint_names if n not in joints]
        _check(not missing, f"joints table lacks {missing}")
        self.kp = np.array([float(joints[n]["kp"]) for n in self.spec.joint_names], dtype=np.float64)
        self.kd = np.array([float(joints[n]["kd"]) for n in self.spec.joint_names], dtype=np.float64)
        self.default_q = np.array([float(joints[n]["default_rad"]) for n in self.spec.joint_names], dtype=np.float64)
        _check(bool(np.all(self.kp >= 0.0) and np.all(self.kd >= 0.0)), "gains must be non-negative")
        _check(bool(np.all(self.default_q >= self.spec.lower) and np.all(self.default_q <= self.spec.upper)),
               "default pose outside the joint limits")
        self.default_q_policy = self.default_q[self.policy_sdk_idx].copy()

        act = cfg["action"]
        self.action_scale = float(act["scale"])
        self.action_clip = float(act["clip"])
        _check(self.action_scale > 0.0 and self.action_clip > 0.0, "action scale and clip must be positive")

        obs = cfg["observation"]
        self.mimic_dim = int(obs["mimic_dim"])
        self.proprio_dim = int(obs["proprio_dim"])
        self.single_dim = int(obs["single_dim"])
        self.history_len = int(obs["history_len"])
        self.obs_dim = int(obs["obs_dim"])
        _check(self.mimic_dim == 8 + self.n_actions, "mimic_dim must be 8 + n_actions")
        _check(self.proprio_dim == 3 + 2 + 3 * self.n_actions, "proprio_dim must be 5 + 3 n_actions")
        _check(self.single_dim == self.mimic_dim + self.proprio_dim, "single_dim must be mimic + proprio")
        _check(self.obs_dim == self.single_dim * (self.history_len + 1) == int(net["obs_dim"]), "obs_dim mismatch")
        sc = obs["scales"]
        self.ang_vel_scale = float(sc["ang_vel"])
        self.dof_pos_scale = float(sc["dof_pos"])
        self.dof_vel_scale = float(sc["dof_vel"])
        self.zero_dof_vel_policy_idx = np.array([self.policy_joint_names.index(n)
                                                 for n in obs["zeroed_dof_vel_joints"]], dtype=np.int64)

        self.history_init = history_init or obs["history_init"]
        _check(self.history_init in HISTORY_INIT_MODES, f"history_init {self.history_init!r} not in {HISTORY_INIT_MODES}")
        wr = cfg["wrists"]
        self.wrist_roll_target = wrist_roll_target or wr["roll_target"]
        _check(self.wrist_roll_target in WRIST_ROLL_TARGETS,
               f"wrists.roll_target {self.wrist_roll_target!r} not in {WRIST_ROLL_TARGETS}")
        self.wrist_pitch_yaw_target_rad = float(wr["pitch_yaw_target_rad"])
        self.wrist_roll_sdk_idx = self.spec.indices(("left_wrist_roll_joint", "right_wrist_roll_joint"))
        self.wrist_pitch_yaw_sdk_idx = self.spec.indices(("left_wrist_pitch_joint", "left_wrist_yaw_joint",
                                                          "right_wrist_pitch_joint", "right_wrist_yaw_joint"))
        undriven = set(range(N_JOINTS)) - set(self.policy_sdk_idx.tolist())
        _check(undriven == set(self.wrist_roll_sdk_idx.tolist()) | set(self.wrist_pitch_yaw_sdk_idx.tolist()),
               "the joints the policy does not drive must be exactly the six wrist joints")

        if infer is not None:
            self._infer: InferFn = infer
            self.model_path: Optional[Path] = None
        else:
            if model_path is None:
                from ...assets import asset_path
                model_path = asset_path(cfg["assets"]["onnx"])
            ort_infer = _OrtInfer(Path(model_path), cfg)
            self._infer = ort_infer
            self.model_path = ort_infer.model_path
        self.controller_adaptation = extract_and_validate_controller_adaptation(
            self.config, kp=self.kp, kd=self.kd, spec=self.spec, policy_name=self.name, check_sim_plant=True
        )
        self.reset()

    # ---- interface ----------------------------------------------------------------------------------------------
    def reset(self) -> None:
        """Clear history and last action (TWIST start-up state: zeros)."""
        self._history = np.zeros((self.history_len, self.single_dim), dtype=np.float64)   # row 0 = oldest
        self._last_action = np.zeros(self.n_actions, dtype=np.float32)
        self._n_steps = 0
        self.last_observation: Optional[np.ndarray] = None
        self.last_raw_action: Optional[np.ndarray] = None
        self.last_targets: Optional[np.ndarray] = None

    @property
    def n_steps(self) -> int:
        """Successful steps since the last reset()."""
        return self._n_steps

    def step(self, state: RobotState, reference: RobotReference) -> np.ndarray:
        obs, obs_full = self._observe(state, reference)
        raw = np.asarray(self._infer(obs[None, :]), dtype=np.float32).reshape(-1)
        if raw.shape != (self.n_actions,):
            raise ValueError(f"policy output has shape {raw.shape}, expected ({self.n_actions},)")
        if not np.all(np.isfinite(raw)):
            raise ValueError("policy output is not finite")
        targets = self._targets(raw, reference)
        # commit only after a successful inference
        self._push_history(obs_full)
        self._last_action = raw.copy()
        self._n_steps += 1
        self.last_observation = obs
        self.last_raw_action = raw.copy()
        self.last_targets = targets.copy()
        return targets

    # ---- observation ------------------------------------------------------------------------------------------------
    def observation(self, state: RobotState, reference: RobotReference) -> np.ndarray:
        """The (1155,) float32 observation step() would feed the network now (no internal state is changed)."""
        return self._observe(state, reference)[0]

    def mimic_terms(self, reference: RobotReference) -> np.ndarray:
        """(31,) float64 reference part of the observation."""
        reference.validate()
        q_ref = np.asarray(reference.root_quat_wxyz, dtype=np.float64)
        m = np.empty(self.mimic_dim, dtype=np.float64)
        m[0] = float(reference.root_pos_m[2])
        m[1:4] = twist_rpy_from_quat_wxyz(q_ref)
        m[4:7] = rotate_world_to_body(q_ref, reference.root_lin_vel_m_s)
        m[7] = float(reference.root_ang_vel_rad_s[2])
        m[8:] = np.asarray(reference.joint_pos_rad, dtype=np.float64)[self.policy_sdk_idx]
        return m

    def proprio_terms(self, state: RobotState) -> np.ndarray:
        """(74,) float64 robot part of the observation (uses the current last action)."""
        q = _finite_array(state.q, (N_JOINTS,), "state.q")
        dq = _finite_array(state.dq, (N_JOINTS,), "state.dq")
        gyro = _finite_array(state.gyro_body, (3,), "state.gyro_body")
        quat = quat_normalize_wxyz(_finite_array(state.quat_wxyz, (4,), "state.quat_wxyz"))
        n = self.n_actions
        p = np.empty(self.proprio_dim, dtype=np.float64)
        p[0:3] = gyro * self.ang_vel_scale
        p[3:5] = twist_rpy_from_quat_wxyz(quat)[:2]
        p[5:5 + n] = (q[self.policy_sdk_idx] - self.default_q_policy) * self.dof_pos_scale
        dq_obs = dq[self.policy_sdk_idx] * self.dof_vel_scale
        dq_obs[self.zero_dof_vel_policy_idx] = 0.0
        p[5 + n:5 + 2 * n] = dq_obs
        p[5 + 2 * n:] = self._last_action
        return p

    def split_observation(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Named views of a (1155,) observation (for logs and tests)."""
        o = np.asarray(obs)
        if o.shape != (self.obs_dim,):
            raise ValueError(f"expected ({self.obs_dim},), got {o.shape}")
        n, m = self.n_actions, self.mimic_dim
        return {
            "ref_root_height": o[0:1], "ref_roll_pitch_yaw": o[1:4], "ref_root_lin_vel_root": o[4:7],
            "ref_root_yaw_rate": o[7:8], "ref_joint_pos": o[8:m],
            "base_ang_vel": o[m:m + 3], "base_roll_pitch": o[m + 3:m + 5],
            "dof_pos_minus_default": o[m + 5:m + 5 + n], "dof_vel": o[m + 5 + n:m + 5 + 2 * n],
            "last_action": o[m + 5 + 2 * n:self.single_dim],
            "history": o[self.single_dim:].reshape(self.history_len, self.single_dim),
        }

    def _observe(self, state: RobotState, reference: RobotReference) -> tuple[np.ndarray, np.ndarray]:
        obs_full = np.concatenate([self.mimic_terms(reference), self.proprio_terms(state)])
        obs = np.concatenate([obs_full, self._history.reshape(-1)]).astype(np.float32)
        return obs, obs_full

    def _push_history(self, obs_full: np.ndarray) -> None:
        if self.history_init == "training" and self._n_steps <= 1:
            self._history[:] = obs_full[None, :]
        else:
            self._history[:-1] = self._history[1:]
            self._history[-1] = obs_full

    # ---- action -------------------------------------------------------------------------------------------------------
    def _targets(self, raw: np.ndarray, reference: RobotReference) -> np.ndarray:
        clipped = np.clip(raw.astype(np.float64), -self.action_clip, self.action_clip)
        out = self.default_q.copy()
        out[self.policy_sdk_idx] = self.default_q_policy + self.action_scale * clipped
        if self.wrist_roll_target == "reference":
            out[self.wrist_roll_sdk_idx] = np.asarray(reference.joint_pos_rad, dtype=np.float64)[self.wrist_roll_sdk_idx]
        else:
            out[self.wrist_roll_sdk_idx] = self.default_q[self.wrist_roll_sdk_idx]
        out[self.wrist_pitch_yaw_sdk_idx] = self.wrist_pitch_yaw_target_rad
        if not np.all(np.isfinite(out)):
            raise ValueError("joint targets are not finite")
        return out

    def describe(self) -> dict:
        """Settings that must accompany every result produced with this policy."""
        return {"name": self.name, "control_dt_s": self.control_dt_s, "history_init": self.history_init,
                "wrist_roll_target": self.wrist_roll_target, "action_scale": self.action_scale,
                "action_clip": self.action_clip, "model_path": None if self.model_path is None else str(self.model_path),
                "source_commit": self.config["source"]["commit"]}


def default_reference(*, config_name: str = CONFIG_NAME, root_xy=(0.0, 0.0), yaw_rad: float = 0.0, seq: int = 0,
                      t_capture_s: float = 0.0, status: str = "stance", source: str = "stance") -> RobotReference:
    """TWIST's idle reference DEFAULT_MIMIC_OBS_G1 (data_utils/params.py:4-18) as a RobotReference: pelvis at
    (x, y, 0.793 m), level, heading yaw_rad, zero velocities, default mimic joint angles (shoulder roll +-0.2)."""
    from scipy.spatial.transform import Rotation

    cfg = load_config(config_name)
    spec = load_robot_spec(cfg.get("robot_config", "robot_g1_29dof"))
    d = cfg["default_mimic_reference"]
    if any(float(v) != 0.0 for v in d["root_lin_vel_root_m_s"]) or float(d["yaw_rate_rad_s"]) != 0.0:
        raise ValueError("default_mimic_reference with non-zero velocities is not supported")
    joints = np.zeros(N_JOINTS, dtype=np.float64)
    for name, value in d["joint_pos_rad"].items():
        joints[spec.index(name)] = float(value)
    roll, pitch, yaw0 = (float(v) for v in d["roll_pitch_yaw_rad"])
    quat = quat_wxyz_from_rotation(Rotation.from_euler("ZYX", [yaw0 + float(yaw_rad), pitch, roll]))
    return RobotReference(seq=int(seq), t_capture_s=float(t_capture_s), t_host_publish_s=math.nan,
                          root_pos_m=np.array([float(root_xy[0]), float(root_xy[1]), float(d["root_height_m"])]),
                          root_quat_wxyz=quat, joint_pos_rad=joints, root_lin_vel_m_s=np.zeros(3),
                          root_ang_vel_rad_s=np.zeros(3), joint_vel_rad_s=np.zeros(N_JOINTS), status=status,
                          source=source)
