"""Retargeter interface (重构方案 §4): Skeleton3D -> RobotReference, causal, one frame per call.

Retargeter.step(skeleton) -> RobotReference
    - skeleton.t_capture_s strictly increasing; output.t_capture_s = the time the solution refers to.
    - status "calibrating" while the operator scale calibration (重构方案 §4.2.2) is not finished,
      "tracking" for a solution from this frame's observations,
      "no_valid_reference" when the skeleton is LOST / rejected (the pose is then the last solution or the stance and
      MUST NOT be tracked; the consumer applies its loss fallback). Missing limbs are held, never extrapolated.
    - joint positions within the robot spec limits; quaternions wxyz; SDK joint order.
BodyFrameBuilder.build(skeleton) -> BodyFrames   (Gram-Schmidt 6D frames, contracts.messages.BodyPose conventions)
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..contracts.messages import BodyFrames, RobotReference, Skeleton3D


@runtime_checkable
class Retargeter(Protocol):
    name: str

    def reset(self) -> None: ...

    def step(self, skeleton: Skeleton3D) -> RobotReference: ...


@runtime_checkable
class BodyFrameBuilder(Protocol):
    def build(self, skeleton: Skeleton3D) -> BodyFrames: ...
