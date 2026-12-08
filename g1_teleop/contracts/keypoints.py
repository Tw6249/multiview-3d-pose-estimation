"""Golden-27 keypoint layout (重构方案 §3.1): the subset of the 133 COCO-WholeBody points kept before triangulation.

27 = COCO body 17 (incl. 5 face points) + 6 foot points (big toe, small toe, heel per side) + 4 hand MCP points
(index MCP, pinky MCP per side). The wrist point of the body set is the hand root, so each hand keeps a 3-point palm
(wrist, index MCP, pinky MCP) and each foot a 3-point sole (heel, big toe, small toe) plus the ankle.
COCO-WholeBody hand layout: 21 points per hand, left hand starts at 91, right hand at 112; within a hand
0 = wrist, 5 = index MCP, 17 = pinky MCP.
"""
from __future__ import annotations

import numpy as np

COCO_WHOLEBODY_NUM_KEYPOINTS = 133
COCO_WHOLEBODY_LEFT_HAND_START = 91
COCO_WHOLEBODY_RIGHT_HAND_START = 112
HAND_INDEX_MCP = 5
HAND_PINKY_MCP = 17

GOLDEN_27_INDICES: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22,
    COCO_WHOLEBODY_LEFT_HAND_START + HAND_INDEX_MCP,    # 96
    COCO_WHOLEBODY_LEFT_HAND_START + HAND_PINKY_MCP,    # 108
    COCO_WHOLEBODY_RIGHT_HAND_START + HAND_INDEX_MCP,   # 117
    COCO_WHOLEBODY_RIGHT_HAND_START + HAND_PINKY_MCP,   # 129
)

GOLDEN_27_NAMES: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_big_toe", "left_small_toe", "left_heel", "right_big_toe", "right_small_toe", "right_heel",
    "left_index_mcp", "left_pinky_mcp", "right_index_mcp", "right_pinky_mcp",
)
NUM_KEYPOINTS = 27
KP: dict[str, int] = {name: i for i, name in enumerate(GOLDEN_27_NAMES)}

TRUNK = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
LEGS = ("left_knee", "right_knee", "left_ankle", "right_ankle")
ARMS = ("left_elbow", "right_elbow", "left_wrist", "right_wrist")
FEET = ("left_big_toe", "left_small_toe", "left_heel", "right_big_toe", "right_small_toe", "right_heel")
HANDS = ("left_index_mcp", "left_pinky_mcp", "right_index_mcp", "right_pinky_mcp")
FACE = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")
# 重构方案 §3.3: tracking is DEGRADED when any of these has < 2 supporting (high-confidence, inlier) camera views.
CORE_TRACKING_JOINTS = TRUNK + LEGS

PALM = {"left": ("left_wrist", "left_index_mcp", "left_pinky_mcp"),
        "right": ("right_wrist", "right_index_mcp", "right_pinky_mcp")}
SOLE = {"left": ("left_ankle", "left_heel", "left_big_toe", "left_small_toe"),
        "right": ("right_ankle", "right_heel", "right_big_toe", "right_small_toe")}


def _mirror_name(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[len("left_"):]
    if name.startswith("right_"):
        return "left_" + name[len("right_"):]
    return name


# MIRROR_PERMUTATION[i] = index of the left/right counterpart of keypoint i (nose maps to itself).
MIRROR_PERMUTATION: np.ndarray = np.array([KP[_mirror_name(n)] for n in GOLDEN_27_NAMES], dtype=np.int64)


def indices(names: tuple[str, ...] | list[str]) -> np.ndarray:
    return np.array([KP[n] for n in names], dtype=np.int64)


def mirror_points_y(points: np.ndarray) -> np.ndarray:
    """Mirror a (..., 27, 3) skeleton through the world XZ plane (y -> -y) and swap left/right labels.

    A mirrored human must produce the mirrored robot pose; used by left/right correctness tests (重构方案 §6.3.3).
    """
    p = np.asarray(points, dtype=np.float64)
    if p.shape[-2:] != (NUM_KEYPOINTS, 3):
        raise ValueError(f"expected (..., 27, 3), got {p.shape}")
    out = p[..., MIRROR_PERMUTATION, :].copy()
    out[..., 1] *= -1.0
    return out
