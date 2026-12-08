"""Ported from g1_imitation/core/r5_g1_lowlevel.py (G1SelfCollisionChecker) and
g1_imitation/core/s6_mujoco_closed_loop.py (build_body_kinematic_model, G1 branch) (git 97c45ce + working tree
2026-11-11). Changes: the MJCF is reached through the asset manifest (default "g1_mjcf_sonic_scene43", sha256-pinned)
instead of the old pipeline config; the joint order is checked against the robot spec; floor contacts are skipped by
"geom belongs to the world body" instead of "geom index 0" (same result on this model: the world body holds only
the floor plane, checked 2026-11-11); one shared instance per asset name; a non-finite pose fails closed (contacts
raises ValueError, verify_ramp_plan fails with kind "nonfinite_pose"; the old checker found no contact in a NaN pose,
i.e. passed it); worst_new_penetration_m is reported as 0.0, not -0.0. Numerics and thresholds unchanged.

CPU kinematic self-collision checker for the pre-power ramp gate (MuJoCo only; imported lazily so the module can be
imported in any runtime).
Input   q29 (29,) joint angles (rad, SDK order); a ramp.RampPlan for verify_ramp_plan.
Output  contacts(q29) -> [(body_a, body_b, dist_m)] of penetrating geom pairs (dist < 0, metres, negative =
        penetration depth), floor excluded, with the floating base placed upright 1.2 m above the floor.
        verify_ramp_plan(plan) -> (ok, report): samples the plan at n_samples normalised points and fails on an
        initial penetration deeper than max_initial_penetration_m, a NEW pair penetrating deeper than
        max_new_penetration_m, an initially touching pair getting deeper by more than max_worsening_m, or any pair
        penetrating > 1 mm at the end point.
Frame / units: MuJoCo world of the kinematic model, metres. No time base (static poses).
Failure behaviour: missing / wrong-hash MJCF raises AssetMissing / AssetHashMismatch; a model whose 29 body joints do
        not match the robot spec raises ValueError; contacts() raises ValueError for a wrong shape or a non-finite
        pose and verify_ramp_plan() returns (False, report) for a plan with a non-finite pose. Geometry is the
        official SONIC G1 model with the Dex3 hand subtrees removed; the real robot's dummy hands are not modelled.
Verification: g1_teleop/tests/test_wbc_core_ramp_collision.py (real hanging telemetry of 2026-11-11: the two-stage
        plan is collision free, a direct path that sweeps the wrist through the hip is flagged).
"""
from __future__ import annotations

import threading

import numpy as np

from ..assets import asset_path

DEFAULT_MJCF_ASSET = "g1_mjcf_sonic_scene43"
_HAND_ROOTS = tuple(f"{s}_hand_{f}_0_link" for s in ("left", "right") for f in ("thumb", "middle", "index"))


def _subtree_joints(body):
    for j in body.joints:
        yield j
    for c in body.bodies:
        yield from _subtree_joints(c)


def build_body_kinematic_model(mjcf_path, joint_names, removed_subtree_roots=None):
    """Floating base + the body joints of `joint_names`; peripheral subtrees (`removed_subtree_roots`, default G1 Dex3
    finger subtrees), their actuators and all sensors removed. Link geometry and joint ranges are unchanged.
    Used for FK / collision checks, never for dynamics."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(mjcf_path))
    remove_names = _HAND_ROOTS if removed_subtree_roots is None else tuple(removed_subtree_roots)
    roots = [spec.body(name) for name in remove_names]
    roots = [r for r in roots if r is not None]
    dead = {j.name for r in roots for j in _subtree_joints(r)}
    for a in [a for a in spec.actuators if a.target in dead]:
        spec.delete(a)
    for s in list(spec.sensors):
        spec.delete(s)
    for r in roots:
        spec.delete(r)
    model = spec.compile()
    names = [model.joint(i).name for i in range(1, model.njnt)]
    if model.nq != 7 + len(joint_names) or names != list(joint_names):
        raise ValueError(f"kinematic model is not the {len(joint_names)}-joint body of the robot spec: nq={model.nq}")
    return model


class G1SelfCollisionChecker:
    """Lazy-loaded kinematic self-collision checker on a pinned robot MJCF geometry (thread-safe evaluation)."""

    _instances: dict[tuple, "G1SelfCollisionChecker"] = {}
    _lock = threading.Lock()

    def __init__(self, mjcf_asset: str = DEFAULT_MJCF_ASSET, joint_names=None, removed_subtree_roots=None) -> None:
        import mujoco

        if joint_names is None:
            from ..contracts.robot_spec import load_robot_spec
            joint_names = load_robot_spec().joint_names
        self._mj = mujoco
        self.mjcf_asset = mjcf_asset
        self.joint_names = tuple(joint_names)
        self.removed_subtree_roots = _HAND_ROOTS if removed_subtree_roots is None else tuple(removed_subtree_roots)
        self.model = build_body_kinematic_model(asset_path(mjcf_asset), self.joint_names, self.removed_subtree_roots)
        self.data = mujoco.MjData(self.model)
        self._world_geoms = set(int(g) for g in np.flatnonzero(self.model.geom_bodyid == 0))
        self._eval_lock = threading.Lock()

    @classmethod
    def shared(
        cls,
        mjcf_asset: str = DEFAULT_MJCF_ASSET,
        *,
        joint_names=None,
        removed_subtree_roots=None,
    ) -> "G1SelfCollisionChecker":
        if joint_names is None:
            from ..contracts.robot_spec import load_robot_spec
            joint_names = load_robot_spec().joint_names
        jtuple = tuple(joint_names)
        rtuple = _HAND_ROOTS if removed_subtree_roots is None else tuple(removed_subtree_roots)
        key = (mjcf_asset, jtuple, rtuple)
        with cls._lock:
            if key not in cls._instances:
                cls._instances[key] = cls(mjcf_asset, jtuple, rtuple)
            return cls._instances[key]

    def contacts(self, q29: np.ndarray) -> list[tuple[str, str, float]]:
        mj = self._mj
        q = np.asarray(q29, np.float64)
        if q.shape != (len(self.joint_names),):
            raise ValueError(f"q29 must have shape ({len(self.joint_names)},)")
        if not np.all(np.isfinite(q)):
            raise ValueError("q29 must be finite (MuJoCo finds no contact in a NaN pose: that is not a pass)")
        with self._eval_lock:
            self.data.qpos[:] = 0.0
            self.data.qpos[2] = 1.2                                 # suspended in air: no floor contact
            self.data.qpos[3] = 1.0
            self.data.qpos[7:] = q
            mj.mj_forward(self.model, self.data)
            out: list[tuple[str, str, float]] = []
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                if int(c.geom1) in self._world_geoms or int(c.geom2) in self._world_geoms or c.dist >= 0.0:
                    continue
                b1 = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[c.geom1]) or f"g{c.geom1}"
                b2 = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[c.geom2]) or f"g{c.geom2}"
                pair = (b1, b2) if b1 <= b2 else (b2, b1)
                out.append((pair[0], pair[1], float(c.dist)))
            return out

    def verify_ramp_plan(self, plan, *, n_samples: int = 41, max_initial_penetration_m: float = 0.020,
                         max_new_penetration_m: float = 0.003, max_worsening_m: float = 0.001) -> tuple[bool, dict]:
        if hasattr(plan, "waypoints"):
            pts = tuple(plan.waypoints)
            if not pts:
                return False, {"initial_contacts": [], "worst_new_penetration_m": None, "worst_worsening_m": None,
                               "violations": [{"kind": "nonfinite_pose"}]}
            q0 = pts[0]
        else:
            pts = (plan.q0, plan.q_clear, plan.q_stance)
            if getattr(plan, "q_untwist", None) is not None:
                pts = (*pts, plan.q_untwist)
            q0 = plan.q0
        if not all(np.all(np.isfinite(np.asarray(p, np.float64))) for p in pts):
            return False, {"initial_contacts": [], "worst_new_penetration_m": None, "worst_worsening_m": None,
                           "violations": [{"kind": "nonfinite_pose"}]}                  # fail closed
        init_pairs: dict[tuple[str, str], float] = {}
        for b1, b2, dist in self.contacts(q0):
            init_pairs[(b1, b2)] = min(init_pairs.get((b1, b2), 0.0), dist)
        worst_new = 0.0
        worst_worsen = 0.0
        violations: list[dict] = []
        for pair, d0 in init_pairs.items():
            if d0 < -float(max_initial_penetration_m):
                violations.append({"kind": "initial_deep_collision", "u": 0.0, "pair": list(pair),
                                   "dist_m": round(d0, 5)})
        for u in np.linspace(0.0, 1.0, max(3, int(n_samples)))[1:]:
            cur_pairs: dict[tuple[str, str], float] = {}
            for b1, b2, dist in self.contacts(plan.sample_normalized(float(u))):
                cur_pairs[(b1, b2)] = min(cur_pairs.get((b1, b2), 0.0), dist)
            for pair, dist in cur_pairs.items():
                d0 = init_pairs.get(pair, 0.0)
                if d0 == 0.0:
                    worst_new = min(worst_new, dist)
                    if dist < -float(max_new_penetration_m):
                        violations.append({"kind": "new_collision", "u": round(float(u), 3), "pair": list(pair),
                                           "dist_m": round(dist, 5)})
                else:
                    worsen = d0 - dist
                    worst_worsen = max(worst_worsen, worsen)
                    if worsen > float(max_worsening_m):
                        violations.append({"kind": "worsening_collision", "u": round(float(u), 3),
                                           "pair": list(pair), "init_dist_m": round(d0, 5), "dist_m": round(dist, 5)})
                if u >= 0.999 and dist < -0.001:
                    violations.append({"kind": "endpoint_collision", "u": 1.0, "pair": list(pair),
                                       "dist_m": round(dist, 5)})
        return (len(violations) == 0), {
            "initial_contacts": [{"pair": list(k), "dist_m": round(v, 5)} for k, v in sorted(init_pairs.items())],
            "worst_new_penetration_m": round(abs(float(worst_new)), 5),        # worst_new <= 0; abs: no -0.0
            "worst_worsening_m": round(float(worst_worsen), 5),
            "violations": violations[:5],
        }
