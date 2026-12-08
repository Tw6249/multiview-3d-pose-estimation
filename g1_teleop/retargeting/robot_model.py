"""Ported from g1_imitation/core/s6_mujoco_closed_loop.py::build_body_kinematic_model and the robot-geometry part of
g1_imitation/core/s45c_keypoint_ik.py::KeypointIKRetargeter._robot_geometry / _build_self_collision_limit (git 97c45ce
+ working tree 2026-11-11). Changes: G1 only (Roban S17 dropped); the MJCF is reached through the sha256-pinned asset
manifest (scene + included body file); the joint order is checked against configs/robot_g1_29dof.json and the 29 joint
ranges are replaced by the spec limits (spec = authority; mismatch > max_limit_mismatch_rad is an error); compiled
models are cached per process and handed out as copies; geometry is a frozen dataclass with per-side values (S45c kept
the right ankle offset and the left sole for both sides; the SONIC G1 is symmetric there, checked in tests);
collision geom pairs are exposed for distance statistics; optional disable_native_ccd (libccd instead of MuJoCo's
native convex collision for mesh distances; see the defect note in configs/retarget_keypoint_ik.json).

G1 29-DoF kinematic model for retargeting: MJCF loading, joint-order / limit checks, retarget geometry, FK helpers
and self-collision distances.

Input    configs/retarget_keypoint_ik.json "robot" section (asset names, body name templates with {side}, collision
         groups), contracts.robot_spec.RobotSpec.
Output   mujoco.MjModel with a free base + the 29 body joints (nq 36, nv 35); qpos = [pelvis xyz m, pelvis quat wxyz,
         29 joints rad in SDK order] = the RobotReference q36 layout (identity map, verified at load).
         RetargetGeometry (metres, frames: pelvis-origin zero pose, world axes).
Frames   world W (+X fwd, +Y left, +Z up, floor z = 0); MuJoCo body frames; quaternions [w, x, y, z].
Time     none (pure kinematics).
Failure  AssetMissing / AssetHashMismatch from g1_teleop.assets; ValueError if the compiled model is not the 29-joint
         G1 in SDK order, a configured body is missing, the spec limits disagree with the MJCF by more than
         max_limit_mismatch_rad, or the foot has no sole contact geometry.
Verified g1_teleop/tests/test_retarget_robot_model.py (joint order, spec limits applied, nq/nv, mirror symmetry of the
         geometry, sole points, collision pairs, q36 round trip).
Runtime  mujoco only (vision Py3.11 and robot Py3.10). Compiling the meshes takes about 0.8 s, a cached copy about
         0.06 s (indicative, 2026-11-11).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import lru_cache

import mujoco
import numpy as np

from ..assets import asset_path, sha256_file
from ..contracts.robot_spec import RobotSpec

SIDES = ("left", "right")


def _subtree_joints(body):
    for j in body.joints:
        yield j
    for c in body.bodies:
        yield from _subtree_joints(c)


def build_body_kinematic_model(mjcf_path, removed_subtree_roots, expected_joint_names) -> mujoco.MjModel:
    """Floating base + body joints only: removed subtrees (G1: Dex3 finger roots), their actuators and all sensors are
    deleted; link geometry and joint ranges are unchanged. Used for FK / IK / rendering, never for dynamics."""
    spec = mujoco.MjSpec.from_file(str(mjcf_path))
    roots = []
    for name in removed_subtree_roots:
        b = spec.body(name)
        if b is None:
            raise ValueError(f"{mjcf_path}: body {name!r} to remove not found")
        roots.append(b)
    dead = {j.name for r in roots for j in _subtree_joints(r)}
    for a in [a for a in spec.actuators if a.target in dead]:
        spec.delete(a)
    for s in list(spec.sensors):
        spec.delete(s)
    for r in roots:
        spec.delete(r)
    model = spec.compile()
    names = [model.joint(i).name for i in range(1, model.njnt)]
    n = len(expected_joint_names)
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or model.nq != 7 + n or model.nv != 6 + n:
        raise ValueError(f"kinematic model is not a free base + {n} joints: nq={model.nq} nv={model.nv}")
    if names != list(expected_joint_names):
        raise ValueError("kinematic model joint order differs from the robot spec SDK order")
    return model


@lru_cache(maxsize=4)
def _compiled(path_str: str, digest: str, removed: tuple[str, ...], joints: tuple[str, ...]) -> mujoco.MjModel:
    del digest                                     # part of the cache key only: other bytes -> another model
    return build_body_kinematic_model(path_str, removed, joints)


def load_kinematic_model(robot_cfg: dict, spec: RobotSpec) -> mujoco.MjModel:
    """Copy of the cached 29-joint kinematic model with the spec joint limits applied (see module docstring)."""
    path = asset_path(robot_cfg["mjcf_asset"])
    for extra in robot_cfg.get("mjcf_included_assets", ()):
        asset_path(extra)                          # hash-check the included body file too
    base = _compiled(str(path), sha256_file(path), tuple(robot_cfg["removed_subtree_roots"]), tuple(spec.joint_names))
    model = copy.deepcopy(base)
    jr = model.jnt_range[1:]
    mismatch = float(max(np.max(np.abs(jr[:, 0] - spec.lower)), np.max(np.abs(jr[:, 1] - spec.upper))))
    if mismatch > float(robot_cfg["max_limit_mismatch_rad"]):
        raise ValueError(f"robot spec limits differ from the MJCF ranges by {mismatch:.4g} rad")
    model.jnt_range[1:, 0] = spec.lower
    model.jnt_range[1:, 1] = spec.upper
    if bool(robot_cfg.get("disable_native_ccd", False)):
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)    # libccd for convex distances
    return model


def limit_mismatch_rad(model: mujoco.MjModel, spec: RobotSpec) -> float:
    jr = model.jnt_range[1:]
    return float(max(np.max(np.abs(jr[:, 0] - spec.lower)), np.max(np.abs(jr[:, 1] - spec.upper))))


def body_name(template: str, side: str) -> str:
    return str(template).format(side=side, s=side[0])


@dataclass(frozen=True)
class RetargetGeometry:
    """Robot segment geometry at the zero pose (all joints 0, pelvis at the origin, identity orientation), metres.

    hip_off[side]:   virtual hip centre (x, y of the knee body, z of the hip-pitch body) relative to the pelvis, so the
                     rest thigh is vertical like a human's.
    sh_off[side]:    virtual shoulder (x, y of the elbow body, z of the shoulder-roll body) relative to the torso body.
    lengths[side]:   thigh, shank, upper, fore (hip_off->knee, knee->ankle, shoulder->elbow, elbow->hand body).
    ankle_roll_off[side]: foot (ankle-roll) body origin relative to the ankle-pitch body, in the rest foot frame.
    torso_off:       torso body origin relative to the pelvis.
    sole_local[side]: (k, 3) sole contact points (box corners / sphere bottoms of colliding geoms) in the foot frame.
    pelvis_rest_z:   pelvis height that puts the lowest sole point of the zero pose on the floor.
    robot_leg_length_m: left thigh + shank (the scale numerator of the operator calibration).
    """
    hip_off: dict[str, np.ndarray]
    sh_off: dict[str, np.ndarray]
    lengths: dict[str, dict[str, float]]
    ankle_roll_off: dict[str, np.ndarray]
    torso_off: np.ndarray
    sole_local: dict[str, np.ndarray]
    pelvis_rest_z: float
    robot_leg_length_m: float
    body_ids: dict[str, int] = field(default_factory=dict)


def retarget_geometry(model: mujoco.MjModel, bodies: dict) -> RetargetGeometry:
    d = mujoco.MjData(model)
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0
    mujoco.mj_kinematics(model, d)
    ids: dict[str, int] = {}

    def bid(key: str, side: str | None = None) -> int:
        name = body_name(bodies[key], side) if side else str(bodies[key])
        i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if i < 0:
            raise ValueError(f"body {name!r} not in the kinematic model")
        ids[name] = int(i)
        return int(i)

    x = lambda i: d.xpos[i].copy()                      # noqa: E731
    torso = x(bid("torso"))
    bid("pelvis")
    hip_off, sh_off, lengths, ankle_off, sole = {}, {}, {}, {}, {}
    for s in SIDES:
        knee, ankle = x(bid("knee", s)), x(bid("ankle", s))
        hip_off[s] = np.array([knee[0], knee[1], x(bid("hip", s))[2]])
        elbow, hand = x(bid("elbow", s)), x(bid("hand", s))
        sh_off[s] = np.array([elbow[0], elbow[1], x(bid("shoulder", s))[2]]) - torso
        lengths[s] = dict(thigh=float(np.linalg.norm(knee - hip_off[s])), shank=float(np.linalg.norm(ankle - knee)),
                          upper=float(np.linalg.norm(elbow - (sh_off[s] + torso))),
                          fore=float(np.linalg.norm(hand - elbow)))
        foot = bid("foot", s)
        ankle_off[s] = x(foot) - ankle
        pts = []
        for g in range(model.body_geomadr[foot], model.body_geomadr[foot] + model.body_geomnum[foot]):
            if not model.geom_contype[g]:
                continue
            p, sz = model.geom_pos[g], model.geom_size[g]
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                pts += [p + np.array([sx * sz[0], sy * sz[1], -sz[2]]) for sx in (-1, 1) for sy in (-1, 1)]
            elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                pts.append(p - np.array([0.0, 0.0, sz[0]]))
        if not pts:
            raise ValueError(f"no sole contact geometry on {body_name(bodies['foot'], s)}")
        sole[s] = np.array(pts)
    left_ankle_z = x(ids[body_name(bodies["ankle"], "left")])[2]
    rest_z = float(-min(ankle_off["left"][2] + left_ankle_z + sole["left"][:, 2].min(), 0.0))
    return RetargetGeometry(hip_off=hip_off, sh_off=sh_off, lengths=lengths, ankle_roll_off=ankle_off,
                            torso_off=torso, sole_local=sole, pelvis_rest_z=rest_z,
                            robot_leg_length_m=lengths["left"]["thigh"] + lengths["left"]["shank"], body_ids=ids)


# ---- collision geometry ----------------------------------------------------------------------------------------------
def collision_geom_groups(model: mujoco.MjModel, body_groups: dict) -> dict[str, list[int]]:
    """Colliding geoms (contype or conaffinity != 0) of each named body group (unknown body names are skipped, as S45c)."""
    out: dict[str, list[int]] = {}
    for gname, bnames in body_groups.items():
        bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in bnames}
        bids.discard(-1)
        out[gname] = [g for g in range(model.ngeom)
                      if int(model.geom_bodyid[g]) in bids and (model.geom_contype[g] or model.geom_conaffinity[g])]
    return out


def collision_group_geom_pairs(model: mujoco.MjModel, body_groups: dict, group_pairs) -> list[tuple[list[int], list[int]]]:
    groups = collision_geom_groups(model, body_groups)
    return [(groups[a], groups[b]) for a, b in group_pairs if groups.get(a) and groups.get(b)]


def min_geom_pair_distance(model: mujoco.MjModel, data: mujoco.MjData, pairs, distmax: float = 0.2):
    """Smallest signed distance (m; < 0 = penetration) over geom id pairs at the current data.qpos kinematics, and the
    pair. Distances beyond distmax are reported as distmax (mj_geomDistance semantics). Call mj_kinematics first."""
    best = (float(distmax), None)
    fromto = np.empty(6)
    for g1, g2 in pairs:
        dist = float(mujoco.mj_geomDistance(model, data, int(g1), int(g2), float(distmax), fromto))
        if dist < best[0]:
            best = (dist, (int(g1), int(g2)))
    return best


# ---- q36 <-> qpos ----------------------------------------------------------------------------------------------------
def qpos_from_q36(model: mujoco.MjModel, q36: np.ndarray) -> np.ndarray:
    """The kinematic model's qpos IS q36 (free base + SDK-order joints, checked at load); returns a validated copy."""
    q = np.asarray(q36, dtype=np.float64)
    if q.shape != (model.nq,):
        raise ValueError(f"q36 must have shape ({model.nq},), got {q.shape}")
    return q.copy()


def forward_kinematics(model: mujoco.MjModel, q36: np.ndarray, data: mujoco.MjData | None = None) -> mujoco.MjData:
    d = data if data is not None else mujoco.MjData(model)
    d.qpos[:] = qpos_from_q36(model, q36)
    mujoco.mj_kinematics(model, d)
    return d
