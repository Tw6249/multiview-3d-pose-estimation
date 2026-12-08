"""Unified perception interface (重构方案 §3: 3A and 3B are parallel, hot-swappable backends behind one contract).

Keypoint2DBackend.infer(bundle, rig, prior) -> Keypoints2D
    bundle: contracts FrameBundle (camera order = bundle.camera_serials; rig must contain those serials)
    rig:    contracts.camera RigCalibration matching the image size of the bundle
    prior:  the previous Skeleton3D (or None) a backend MAY use to place person crops by reprojection; it must not
            copy prior points into its output (2D output comes from this bundle's pixels only)
    Output uvc in original distorted pixels; confidence 0 for points it did not see.
Perception3D.process(bundle) -> Skeleton3D   (2D backend -> undistort -> triangulate -> filter -> gate)
Perception3D.process_keypoints(k2d) -> Skeleton3D   (same chain from given 2D keypoints: replay / A-B tests)
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..contracts.camera import RigCalibration
from ..contracts.messages import FrameBundle, Keypoints2D, Skeleton3D


@runtime_checkable
class Keypoint2DBackend(Protocol):
    name: str

    def reset(self) -> None: ...

    def infer(self, bundle: FrameBundle, rig: RigCalibration, prior: Skeleton3D | None) -> Keypoints2D: ...


@runtime_checkable
class Perception3D(Protocol):
    def reset(self) -> None: ...

    def process(self, bundle: FrameBundle) -> Skeleton3D: ...

    def process_keypoints(self, k2d: Keypoints2D) -> Skeleton3D: ...
