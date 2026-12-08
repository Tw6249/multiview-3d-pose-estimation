"""Self-contained Leju Roban 2.2 (roban_s17 / biped_s17) 21-DoF MuJoCo physics plant for simulation closed-loop.

Ported from g1_imitation/core/s6_mujoco_closed_loop.py::RobanPhysicsPlant (git 97c45ce) onto g1_teleop
contracts (RobotState, MotorCommand, RobotSpec, sha256-pinned asset manifest).

Contract
--------
Inputs:
  `step_pd(q_target_21, kp_21, kd_21, ...)` or `step_command(MotorCommand, ...)`: 21 body joint PD targets/gains
  in Roban S17 SDK order (`configs/robot_roban_s17_21dof.json`). The 2 non-policy head joints (`zhead_1_joint`,
  `zhead_2_joint`) are held at zero with `kp=100, kd=10` as in upstream `GenericRLController::updateRobotCmd`.
Outputs:
  `read_state(t_s) -> RobotState`: 21 body joint angles/velocities (SDK order), `base_link` quaternion [w, x, y, z],
  and `base_link` body angular velocity (rad/s).
Units & Frames:
  SI units (m, rad, rad/s, N m, s); MuJoCo world frame W (+X fwd, +Y left, +Z up, floor z = 0).
Time Base:
  Simulated seconds `physics_dt = 0.002 s` (500 Hz physics, 10 substeps per 50 Hz policy tick).
Failure Behavior:
  AssetMissing / AssetHashMismatch if the pinned MJCF is absent or modified; ValueError on mismatched joint
  counts, missing actuators, or non-finite inputs.
Scope:
  SIMULATION ONLY. Not a real-robot interface.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..assets import asset_path
from ..config import load_config
from ..contracts.conventions import quat_normalize_wxyz
from ..contracts.messages import MotorCommand, RobotState
from ..contracts.robot_spec import RobotSpec, load_robot_spec


class RobanPhysicsPlant:
    """500 Hz MuJoCo physics plant for Leju Roban S17 (21 actuated body joints + 2 held head joints)."""

    robot = "roban_s17"

    def __init__(
        self,
        *,
        cfg: dict | None = None,
        spec: RobotSpec | None = None,
        mjcf_path: str | Path | None = None,
        physics_dt: float | None = None,
    ) -> None:
        import mujoco

        self._mj = mujoco
        self.cfg = load_config("wbc_heft_roban_s17") if cfg is None else cfg
        self.spec = load_robot_spec(self.cfg.get("robot_config", "robot_roban_s17_21dof")) if spec is None else spec
        self.n_joints = int(self.spec.n)
        sim = self.cfg["sim"]
        if mjcf_path is None:
            assets = self.cfg["assets"]
            if "mjcf_body" in assets:
                asset_path(assets["mjcf_body"], verify=True)
            mjcf_path = asset_path(assets["mjcf"], verify=True)
        self.mjcf_path = Path(mjcf_path).resolve()
        self.model = mujoco.MjModel.from_xml_path(str(self.mjcf_path))
        self.model.opt.timestep = float(sim["sim_dt_s"] if physics_dt is None else physics_dt)
        self.dt = float(self.model.opt.timestep)
        self.data = mujoco.MjData(self.model)

        self.joint_ids = np.array([self.model.joint(n).id for n in self.spec.joint_names], dtype=np.int32)
        if self.model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or self.model.jnt_qposadr[0] != 0:
            raise ValueError("Expected a floating base as the first joint in Roban MJCF")
        self.qadr = self.model.jnt_qposadr[self.joint_ids].copy()
        self.vadr = self.model.jnt_dofadr[self.joint_ids].copy()

        act_of_joint = {
            int(self.model.actuator_trnid[a, 0]): a
            for a in range(self.model.nu)
            if self.model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
        }
        if any(int(j) not in act_of_joint for j in self.joint_ids):
            raise ValueError("Every Roban S17 body joint needs a joint actuator")
        self.act_ids = np.array([act_of_joint[int(j)] for j in self.joint_ids], dtype=np.int32)
        if not np.allclose(self.model.actuator_gear[self.act_ids, 0], 1.0):
            raise ValueError("Expected unit-gear torque actuators in Roban MJCF")

        self.limits = self.model.jnt_range[self.joint_ids].copy()
        self.effort = self.model.jnt_actfrcrange[self.joint_ids, 1].copy()
        if not np.all(self.effort > 0.0):
            raise ValueError("Actuator force ranges must be positive")

        head_names = tuple(sim.get("head_joints", ("zhead_1_joint", "zhead_2_joint")))
        head_jids = [
            self.model.joint(n).id
            for n in head_names
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0
        ]
        self._head_qadr = self.model.jnt_qposadr[head_jids].copy() if head_jids else np.empty(0, dtype=np.int32)
        self._head_vadr = self.model.jnt_dofadr[head_jids].copy() if head_jids else np.empty(0, dtype=np.int32)
        self._head_act_ids = (
            np.array([act_of_joint[int(j)] for j in head_jids], dtype=np.int32)
            if head_jids
            else np.empty(0, dtype=np.int32)
        )
        self._head_effort = (
            self.model.actuator_ctrlrange[self._head_act_ids, 1].copy()
            if head_jids
            else np.empty(0, dtype=np.float64)
        )
        self._head_kp = float(sim.get("head_kp", 100.0))
        self._head_kd = float(sim.get("head_kd", 10.0))

        self.pelvis_body = self.model.body(str(sim.get("pelvis_body", "base_link"))).id
        self.left_foot_body = self.model.body(str(sim.get("left_foot_body", "leg_l6_link"))).id
        self.right_foot_body = self.model.body(str(sim.get("right_foot_body", "leg_r6_link"))).id
        self.foot_bodies = {int(self.left_foot_body), int(self.right_foot_body)}
        self.floor_geom = self.model.geom("floor").id
        self.left_foot_geoms = set(
            range(
                int(self.model.body_geomadr[self.left_foot_body]),
                int(self.model.body_geomadr[self.left_foot_body] + self.model.body_geomnum[self.left_foot_body]),
            )
        )
        self.right_foot_geoms = set(
            range(
                int(self.model.body_geomadr[self.right_foot_body]),
                int(self.model.body_geomadr[self.right_foot_body] + self.model.body_geomnum[self.right_foot_body]),
            )
        )
        self._default_root_pos = np.asarray(sim.get("initial_root_pos_m", [0.0, 0.0, 0.75]), dtype=np.float64)
        self._default_q = np.asarray(sim.get("initial_joint_pos_rad", self.spec.default_stance), dtype=np.float64)
        self.n_sat_steps = np.zeros(self.n_joints, dtype=np.int64)
        self.n_steps = 0
        self.reset()

    def reset(
        self,
        root_pos: np.ndarray | list[float] | None = None,
        root_quat_wxyz: np.ndarray | list[float] | None = None,
        q_joints: np.ndarray | None = None,
    ) -> None:
        mj = self._mj
        pos = self._default_root_pos if root_pos is None else np.asarray(root_pos, dtype=np.float64)
        quat = (
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            if root_quat_wxyz is None
            else quat_normalize_wxyz(root_quat_wxyz)
        )
        qj = self._default_q if q_joints is None else np.asarray(q_joints, dtype=np.float64)
        if pos.shape != (3,) or qj.shape != (self.n_joints,):
            raise ValueError(f"Expected root_pos (3,) and q_joints ({self.n_joints},)")
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[0:3] = pos
        self.data.qpos[3:7] = quat
        self.data.qpos[self.qadr] = qj
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mj.mj_forward(self.model, self.data)
        self.n_sat_steps[:] = 0
        self.n_steps = 0

    def read_state(self, t_s: float) -> RobotState:
        """Read 21-DoF RobotState (`base_link` quaternion and body angular velocity)."""
        return RobotState(
            t_rx_s=float(t_s),
            q=self.data.qpos[self.qadr].copy(),
            dq=self.data.qvel[self.vadr].copy(),
            quat_wxyz=self.data.qpos[3:7].copy(),
            gyro_body=self.data.qvel[3:6].copy(),
        )

    def root_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.qpos[0:3].copy(), self.data.qpos[3:7].copy()

    def step_pd(
        self,
        q_target: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        *,
        n_substeps: int | None = None,
        control_dt: float = 0.02,
        dq_target: np.ndarray | None = None,
        tau_ff: np.ndarray | None = None,
    ) -> np.ndarray:
        """Advance MuJoCo by `n_substeps` (or `round(control_dt / dt)`) with PD torque control."""
        mj = self._mj
        qt = np.asarray(q_target, dtype=np.float64)
        kp_a = np.asarray(kp, dtype=np.float64)
        kd_a = np.asarray(kd, dtype=np.float64)
        if qt.shape != (self.n_joints,) or kp_a.shape != (self.n_joints,) or kd_a.shape != (self.n_joints,):
            raise ValueError(f"Expected ({self.n_joints},) PD vectors")
        if not (np.all(np.isfinite(qt)) and np.all(np.isfinite(kp_a)) and np.all(np.isfinite(kd_a))):
            raise ValueError("Non-finite PD command")
        dqt = np.zeros(self.n_joints, dtype=np.float64) if dq_target is None else np.asarray(dq_target, dtype=np.float64)
        tff = np.zeros(self.n_joints, dtype=np.float64) if tau_ff is None else np.asarray(tau_ff, dtype=np.float64)
        target = np.clip(qt, self.limits[:, 0], self.limits[:, 1])
        steps = max(1, round(float(control_dt) / self.dt)) if n_substeps is None else max(1, int(n_substeps))
        last_tau = np.zeros(self.n_joints, dtype=np.float64)
        for _ in range(steps):
            q = self.data.qpos[self.qadr]
            dq = self.data.qvel[self.vadr]
            raw_tau = kp_a * (target - q) + kd_a * (dqt - dq) + tff
            tau = np.clip(raw_tau, -self.effort, self.effort)
            self.n_sat_steps += (np.abs(raw_tau) >= self.effort - 1e-6).astype(np.int64)
            self.n_steps += 1
            self.data.ctrl[self.act_ids] = tau
            if self._head_act_ids.size > 0:
                hq = self.data.qpos[self._head_qadr]
                hdq = self.data.qvel[self._head_vadr]
                self.data.ctrl[self._head_act_ids] = np.clip(
                    -self._head_kp * hq - self._head_kd * hdq, -self._head_effort, self._head_effort
                )
            mj.mj_step(self.model, self.data)
            last_tau = tau.copy()
        return last_tau

    def step_command(self, cmd: MotorCommand, n_substeps: int = 1) -> np.ndarray:
        return self.step_pd(cmd.q, cmd.kp, cmd.kd, n_substeps=n_substeps, dq_target=cmd.dq, tau_ff=cmd.tau)

    def non_foot_floor_contact(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.dist > 1e-4:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 == self.floor_geom:
                other = int(self.model.geom_bodyid[g2])
            elif g2 == self.floor_geom:
                other = int(self.model.geom_bodyid[g1])
            else:
                continue
            if other not in self.foot_bodies:
                return True
        return False

    def measure_foot_vertical_forces_n(self) -> tuple[float, float]:
        mj = self._mj
        fz_left = 0.0
        fz_right = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            mj.mj_contactForce(self.model, self.data, i, cf)
            f_world = con.frame.reshape(3, 3).T @ cf[:3]
            if con.geom1 in self.left_foot_geoms or con.geom2 in self.left_foot_geoms:
                fz_left += abs(float(f_world[2]))
            if con.geom1 in self.right_foot_geoms or con.geom2 in self.right_foot_geoms:
                fz_right += abs(float(f_world[2]))
        return fz_left, fz_right


__all__ = ["RobanPhysicsPlant"]
