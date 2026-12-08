"""Robot joint specification (configs/robot_g1_29dof.json) and explicit, tested joint-order maps (重构方案 §6.3.2).

SDK / motor order is the canonical order of every 29-vector in g1_teleop messages. Any other order (a policy's
observation / action order, MuJoCo qpos order, a 23-DoF subset) is reached only through `JointIndexMap`, which is
built from joint NAMES and checks that the mapping is a bijection (or an explicit subset).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import load_config


@dataclass(frozen=True)
class RobotSpec:
    name: str
    joint_names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    torque_limit: np.ndarray
    default_stance: np.ndarray
    groups: dict[str, tuple[str, ...]] = field(default_factory=dict)
    subsets: dict[str, tuple[str, ...]] = field(default_factory=dict)
    mirror_pairs: dict[str, str] = field(default_factory=dict)
    mirror_signs: dict[str, float] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.joint_names)

    def index(self, name: str) -> int:
        try:
            return self.joint_names.index(name)
        except ValueError:
            raise KeyError(f"{name!r} is not a joint of {self.name}") from None

    def indices(self, names) -> np.ndarray:
        return np.array([self.index(n) for n in names], dtype=np.int64)

    def group_indices(self, group: str) -> np.ndarray:
        return self.indices(self.groups[group])

    def clip(self, q: np.ndarray, margin_rad: float = 0.0) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=np.float64), self.lower + margin_rad, self.upper - margin_rad)

    def mirror_permutation_and_sign(self) -> tuple[np.ndarray, np.ndarray]:
        """(perm, sign) such that mirrored_q = sign * q[perm] (mirror through the world XZ plane)."""
        perm = np.empty(self.n, dtype=np.int64)
        sign = np.ones(self.n, dtype=np.float64)
        if self.mirror_pairs and self.mirror_signs:
            for i, name in enumerate(self.joint_names):
                perm[i] = self.index(self.mirror_pairs[name])
                sign[i] = float(self.mirror_signs[name])
            return perm, sign
        for i, name in enumerate(self.joint_names):
            if name.startswith("left_"):
                other = "right_" + name[len("left_"):]
            elif name.startswith("right_"):
                other = "left_" + name[len("right_"):]
            else:
                other = name
            perm[i] = self.index(other)
            if "_roll_" in name or "_yaw_" in name:
                sign[i] = -1.0
        return perm, sign

    def mirror(self, q: np.ndarray) -> np.ndarray:
        perm, sign = self.mirror_permutation_and_sign()
        return sign * np.asarray(q, dtype=np.float64)[perm]


def load_robot_spec(config_name: str = "robot_g1_29dof") -> RobotSpec:
    cfg = load_config(config_name)
    names = tuple(cfg["joint_names_sdk_order"])
    lower = np.array(cfg["joint_limits_rad"]["lower"], dtype=np.float64)
    upper = np.array(cfg["joint_limits_rad"]["upper"], dtype=np.float64)
    tau = np.array(cfg["torque_limits_nm"]["values"], dtype=np.float64)
    stance = np.array(cfg["default_stance_rad"]["values"], dtype=np.float64)
    n = len(names)
    if len(set(names)) != n:
        raise ValueError("duplicate joint names")
    for arr, label in ((lower, "lower"), (upper, "upper"), (tau, "torque"), (stance, "stance")):
        if arr.shape != (n,):
            raise ValueError(f"{label} must have {n} entries")
    if np.any(lower >= upper):
        raise ValueError("joint lower limit must be below the upper limit")
    if np.any(stance < lower) or np.any(stance > upper):
        raise ValueError("default stance outside the joint limits")
    groups = {k: tuple(v) for k, v in cfg.get("groups", {}).items()}
    subsets = {k: tuple(v["joints"]) for k, v in cfg.get("subsets", {}).items()}
    for label, members in list(groups.items()) + list(subsets.items()):
        unknown = [m for m in members if m not in names]
        if unknown:
            raise ValueError(f"{label}: unknown joints {unknown}")
    mr = cfg.get("mirror_rule") or {}
    mirror_pairs = {str(k): str(v) for k, v in (mr.get("pairs") or {}).items()}
    mirror_signs = {str(k): float(v) for k, v in (mr.get("signs") or {}).items()}
    if bool(mirror_pairs) != bool(mirror_signs):
        raise ValueError("mirror_rule must specify both 'pairs' and 'signs' when either is present")
    if mirror_pairs:
        if set(mirror_pairs) != set(names) or set(mirror_signs) != set(names):
            raise ValueError("mirror_rule pairs and signs must cover every joint in joint_names_sdk_order")
        for k, v in mirror_pairs.items():
            if v not in names:
                raise ValueError(f"mirror_rule pair target {v!r} for {k!r} is not a joint")
            if mirror_signs[k] not in (-1.0, 1.0):
                raise ValueError(f"mirror_rule sign for {k!r} must be +-1.0")
    return RobotSpec(name=cfg["name"], joint_names=names, lower=lower, upper=upper, torque_limit=tau,
                     default_stance=stance, groups=groups, subsets=subsets,
                     mirror_pairs=mirror_pairs, mirror_signs=mirror_signs)


class JointIndexMap:
    """Reorder vectors between two named joint orders.

    to_dst(x_src): x_dst[j] = x_src[src.index(dst_names[j])]   (dst may be a subset of src if allow_subset)
    to_src(x_dst, fill): inverse; joints of src absent from dst take `fill` (scalar or (n_src,) array).
    """

    def __init__(self, src_names, dst_names, *, allow_subset: bool = False) -> None:
        self.src_names = tuple(src_names)
        self.dst_names = tuple(dst_names)
        if len(set(self.src_names)) != len(self.src_names) or len(set(self.dst_names)) != len(self.dst_names):
            raise ValueError("joint name lists must not contain duplicates")
        missing = [n for n in self.dst_names if n not in self.src_names]
        if missing:
            raise ValueError(f"destination joints not in source: {missing}")
        if not allow_subset and len(self.dst_names) != len(self.src_names):
            raise ValueError("orders differ in length; pass allow_subset=True for a subset map")
        self.dst_from_src = np.array([self.src_names.index(n) for n in self.dst_names], dtype=np.int64)

    def to_dst(self, x_src: np.ndarray) -> np.ndarray:
        x = np.asarray(x_src)
        if x.shape[-1] != len(self.src_names):
            raise ValueError(f"expected last dim {len(self.src_names)}, got {x.shape}")
        return x[..., self.dst_from_src]

    def to_src(self, x_dst: np.ndarray, fill=0.0) -> np.ndarray:
        x = np.asarray(x_dst, dtype=np.float64)
        if x.shape[-1] != len(self.dst_names):
            raise ValueError(f"expected last dim {len(self.dst_names)}, got {x.shape}")
        out = np.empty(x.shape[:-1] + (len(self.src_names),), dtype=np.float64)
        out[...] = fill
        out[..., self.dst_from_src] = x
        return out
