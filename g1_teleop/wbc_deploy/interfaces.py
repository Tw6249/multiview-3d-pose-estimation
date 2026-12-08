"""Whole-body control interfaces (重构方案 §5).

WholeBodyPolicy: a pretrained tracking policy behind one interface so SONIC, TWIST (pending source verification) and
later policies run in the same state machine, simulator and transport.
    name:          policy id ("sonic_v11", ...)
    control_dt_s:  policy period (0.02 s = 50 Hz for the supported policies)
    kp, kd:        (29,) SDK order PD gains the policy was trained with (joints a policy does not drive must still get
                   holding gains: 重构方案 §5.1 locks e.g. wrists at a fixed pose with PD damping)
    default_q:     (29,) SDK order pose the policy's actions are relative to
    reset():       clear history / last action
    step(state, reference) -> (29,) joint position targets, SDK order, rad. `reference` is the conditioned reference
                   for this tick (already passed through loss fallback); the policy derives its own observation from
                   it (joint pos/vel, root height, root velocities, orientation...). Raises ValueError on non-finite
                   input or output (the caller damps).
ControllerApi: what the bench / transport runners call on the state machine (500 Hz command tick, 50 Hz policy tick).
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..contracts.messages import MotorCommand, RobotReference, RobotState


@runtime_checkable
class WholeBodyPolicy(Protocol):
    name: str
    control_dt_s: float
    kp: np.ndarray
    kd: np.ndarray
    default_q: np.ndarray

    def reset(self) -> None: ...

    def step(self, state: RobotState, reference: RobotReference) -> np.ndarray: ...


@runtime_checkable
class ControllerApi(Protocol):
    @property
    def phase(self) -> str: ...

    def command_tick(self, state: RobotState | None, t_s: float) -> MotorCommand | None: ...

    def policy_tick(self, state: RobotState | None, reference: RobotReference | None, t_s: float) -> dict: ...

    def request_engage(self) -> None: ...

    def request_disengage(self) -> None: ...

    def request_safe_stop(self, t_s: float) -> None: ...

    def request_damping(self, reason: str, t_s: float) -> None: ...
