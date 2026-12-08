"""Compact reference extraction (route 4B reserved, retargeting/compact_reference.py). numpy / scipy only."""
from __future__ import annotations

import math

import numpy as np
import pytest

from g1_teleop.contracts.conventions import matrix_from_quat_wxyz
from g1_teleop.contracts.keypoints import KP, mirror_points_y
from g1_teleop.retargeting.body_frames import GramSchmidtBodyFrames
from g1_teleop.retargeting.compact_reference import COMPACT_LINKS, CompactReferenceExtractor

from .test_retarget_synthetic_pose import human_pose, skeleton

BF = GramSchmidtBodyFrames()
FPS = 30.0


def _frames(p, k):
    return BF.build(skeleton(p, (k + 1) / FPS, seq=k))


def test_static_pose_relative_links_and_height():
    ex = CompactReferenceExtractor(scale=0.8, floor_offset_m=0.02)
    p = human_pose()
    c = ex.step(_frames(p, 0))
    c.validate()
    assert np.all(np.isnan(c.pelvis_lin_vel_w_m_s)) and np.all(np.isnan(c.pelvis_ang_vel_body_rad_s))  # first frame
    mid_hip = 0.5 * (p[KP["left_hip"]] + p[KP["right_hip"]])
    assert c.pelvis_height_m == pytest.approx(0.8 * (mid_hip[2] - 0.02))
    assert np.allclose(c.links["left_foot"].position_pelvis_m, 0.8 * (p[KP["left_ankle"]] - mid_hip), atol=1e-12)
    assert np.allclose(c.links["right_hand"].position_pelvis_m, 0.8 * (p[KP["right_wrist"]] - mid_hip), atol=1e-12)
    assert set(c.links) == set(COMPACT_LINKS)
    c2 = ex.step(_frames(p, 1))
    assert np.allclose(c2.pelvis_lin_vel_w_m_s, 0.0, atol=1e-9) and np.allclose(c2.pelvis_ang_vel_body_rad_s, 0.0)


def test_relative_links_are_invariant_to_heading_and_velocities_follow_motion():
    a = CompactReferenceExtractor().step(_frames(human_pose(), 0))
    b = CompactReferenceExtractor().step(_frames(human_pose(torso_yaw_rad=1.1, root_xy_m=[0.5, -0.3]), 0))
    for name in COMPACT_LINKS:
        assert np.allclose(a.links[name].position_pelvis_m, b.links[name].position_pelvis_m, atol=1e-9), name
        qa, qb = a.links[name].quat_pelvis_wxyz, b.links[name].quat_pelvis_wxyz
        assert abs(abs(float(np.dot(qa, qb))) - 1.0) < 1e-9, name
    ex = CompactReferenceExtractor(scale=0.5)
    omega, v = 0.6, 0.3                                    # rad/s yaw rate, m/s forward
    out = [ex.step(_frames(human_pose(torso_yaw_rad=omega * k / FPS, root_xy_m=[v * k / FPS, 0.0]), k))
           for k in range(5)]
    assert np.allclose(out[-1].pelvis_ang_vel_body_rad_s, [0.0, 0.0, omega], atol=1e-9)
    assert np.allclose(out[-1].pelvis_lin_vel_w_m_s, [0.5 * v, 0.0, 0.0], atol=1e-9)


def test_unknown_inputs_stay_unknown():
    ex = CompactReferenceExtractor()
    p = human_pose()
    q = p.copy()
    q[KP["left_index_mcp"]] = np.nan
    q[KP["right_ankle"]] = np.nan
    c = ex.step(_frames(q, 0))
    assert c.links["left_hand"].quat_pelvis_wxyz is None and np.all(np.isfinite(c.links["left_hand"].position_pelvis_m))
    assert np.all(np.isnan(c.links["right_foot"].position_pelvis_m))
    lost = p.copy()
    lost[KP["left_hip"]] = np.nan
    c = ex.step(_frames(lost, 1))
    assert math.isnan(c.pelvis_height_m) and all(np.all(np.isnan(r.position_pelvis_m)) for r in c.links.values())
    c = ex.step(_frames(p, 2))                             # previous pelvis unknown -> velocities unknown, not 0
    assert np.all(np.isnan(c.pelvis_lin_vel_w_m_s)) and np.all(np.isnan(c.pelvis_ang_vel_body_rad_s))
    with pytest.raises(ValueError):
        ex.step(_frames(p, 2))
    with pytest.raises(ValueError):
        CompactReferenceExtractor(scale=0.0)


def test_mirrored_input_mirrors_relative_positions():
    p = human_pose(l_arm_dir=[0.3, 0.5, -0.6], torso_pitch_rad=0.2)
    a = CompactReferenceExtractor().step(_frames(p, 0))
    b = CompactReferenceExtractor().step(_frames(mirror_points_y(p), 0))
    for name in COMPACT_LINKS:
        other = name.replace("left_", "T_").replace("right_", "left_").replace("T_", "right_")
        assert np.allclose(b.links[other].position_pelvis_m, a.links[name].position_pelvis_m * [1, -1, 1], atol=1e-9)
        R = matrix_from_quat_wxyz(a.links[name].quat_pelvis_wxyz)
        Rb = matrix_from_quat_wxyz(b.links[other].quat_pelvis_wxyz)
        M = np.diag([1.0, -1.0, 1.0])
        assert np.allclose(Rb, M @ R @ M, atol=1e-9)
