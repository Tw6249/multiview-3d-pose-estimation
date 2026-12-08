"""SMPL reference kind end to end without physics (NEW 2026-11-20): contracts.smpl packing / controller vector, the
shared-memory bus payload 'smpl', G1Controller with a fake SONIC-Mode-2 policy (encoder_mode 'smpl'), the SMPL
pose-alignment gate, the run_robot alignment switches, and the vision process SMPL side stream. Synthetic data only:
the SMPL stance is built here (no SMPL-X model file needed), the plant is the ideal one of test_wbc_core_controller."""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

from g1_teleop.bus.shm_seqlock import BusLayoutError, ShmReferencePublisher, ShmReferenceSubscriber
from g1_teleop.config import load_config
from g1_teleop.contracts.messages import RobotReference
from g1_teleop.contracts.smpl import (N_SMPL_JOINTS, SMPL_24_PARENTS, SMPL_PACKED_SIZE, SMPL_VECTOR_SIZE,
                                      SmplReference, pack_smpl_reference, smpl_reference_from_vector,
                                      smpl_reference_to_vector, unpack_smpl_reference)
from g1_teleop.tests.test_wbc_core_controller import (CFG, STANCE, NoCollision, Plant, _advance, _ref, _state,
                                                      _to_stance)
from g1_teleop.tools.run_robot import apply_alignment_overrides
from g1_teleop.wbc_deploy.controller import G1Controller
from g1_teleop.wbc_deploy.smpl_reference import BONES, SmplAlignment


def _stance_joints() -> np.ndarray:
    """Synthetic upright SMPL-24 skeleton (root-local, pelvis at origin): plausible bone directions and lengths."""
    off = {1: (0, 0.08, -0.08), 2: (0, -0.08, -0.08), 3: (0, 0, 0.1), 4: (0, 0, -0.38), 5: (0, 0, -0.38),
           6: (0, 0, 0.13), 7: (0, 0, -0.4), 8: (0, 0, -0.4), 9: (0, 0, 0.05), 10: (0.12, 0, -0.05),
           11: (0.12, 0, -0.05), 12: (0, 0, 0.2), 13: (0, 0.08, 0.1), 14: (0, -0.08, 0.1), 15: (0.03, 0, 0.1),
           16: (0, 0.1, 0.0), 17: (0, -0.1, 0.0), 18: (0, 0.03, -0.27), 19: (0, -0.03, -0.27), 20: (0.05, 0, -0.24),
           21: (0.05, 0, -0.24), 22: (0.02, 0, -0.08), 23: (0.02, 0, -0.08)}
    j = np.zeros((N_SMPL_JOINTS, 3))
    for k in range(1, N_SMPL_JOINTS):
        j[k] = j[SMPL_24_PARENTS[k]] + np.asarray(off[k], float)
    return j


JOINTS0 = _stance_joints()


def _smpl(t, joints=None, yaw=0.0, status="tracking", age_s=0.03, source="smpl_ik") -> SmplReference:
    q = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])
    return SmplReference(seq=int(round(t * 50)), t_capture_s=t - 0.05, t_host_publish_s=t - age_s,
                         root_pos_m=np.array([0.1, -0.2, 0.92]), root_quat_wxyz=q,
                         joints_local_m=JOINTS0.copy() if joints is None else np.asarray(joints, float),
                         wrist_q6_rad=np.zeros(6), status=status, source=source)


STANCE_REF = SmplReference(seq=0, t_capture_s=0.0, t_host_publish_s=math.nan, root_pos_m=np.array([0.0, 0.0, 0.92]),
                           root_quat_wxyz=np.array([1.0, 0, 0, 0]), joints_local_m=JOINTS0.copy(),
                           wrist_q6_rad=np.zeros(6), status="stance", source="stance")


class SmplEchoPolicy:
    """Fake SONIC Mode-2 policy: records the SmplReference it gets, returns the robot stance."""
    name = "smpl_echo"
    control_dt_s = 0.02
    encoder_mode = "smpl"

    def __init__(self):
        self.kp = np.full(29, 50.0)
        self.kd = np.full(29, 2.0)
        self.default_q = STANCE.copy()
        self.calls: list = []

    def reset(self):
        pass

    def step(self, state, reference):
        assert isinstance(reference, SmplReference)
        reference.validate()
        self.calls.append(reference)
        return STANCE.copy()


def _ctrl(cfg=CFG, **kw):
    return G1Controller(SmplEchoPolicy(), stage="ground", control="policy", cfg=cfg, collision_checker=NoCollision(),
                        smpl_stance=STANCE_REF, **kw)


# ---- contracts ------------------------------------------------------------------------------------------------------
def test_pack_unpack_and_vector_round_trip():
    r = _smpl(3.0, yaw=0.4)
    r.t_host_publish_s = 2.97
    p = pack_smpl_reference(r)
    assert p.shape == (SMPL_PACKED_SIZE,)
    u = unpack_smpl_reference(p)
    for f in ("root_pos_m", "root_quat_wxyz", "joints_local_m", "wrist_q6_rad"):
        assert np.array_equal(getattr(u, f), getattr(r, f))
    assert (u.seq, u.t_capture_s, u.t_host_publish_s, u.status, u.source) == (r.seq, r.t_capture_s, 2.97, "tracking",
                                                                              "smpl_ik")
    v = smpl_reference_to_vector(r)
    assert v.shape == (SMPL_VECTOR_SIZE,)
    back = smpl_reference_from_vector(v, seq=1, t_capture_s=0.0, t_host_publish_s=0.0, status="stance", source="stance")
    assert np.allclose(back.joints_local_m, r.joints_local_m) and np.allclose(back.root_quat_wxyz, r.root_quat_wxyz)
    bad = p.copy()
    bad[0] = 1.0                                             # RobotReference layout version
    with pytest.raises(ValueError):
        unpack_smpl_reference(bad)


# ---- bus ------------------------------------------------------------------------------------------------------------
def test_smpl_bus_round_trip_and_payload_mismatch(tmp_path):
    name = f"t_smpl_{os.getpid()}"
    with ShmReferencePublisher(name, shm_dir=tmp_path, payload="smpl") as pub:
        with pytest.raises(TypeError):
            pub.publish(_ref(1.0))                            # a RobotReference on an SMPL bus
        sent = pub.publish(_smpl(1.0))
        with ShmReferenceSubscriber(name, shm_dir=tmp_path, payload="smpl") as sub:
            got = sub.latest()
            assert isinstance(got, SmplReference) and got.t_host_publish_s == sent.t_host_publish_s
            assert np.array_equal(got.joints_local_m, JOINTS0)
        with pytest.raises(BusLayoutError, match="payload 'smpl'"):
            ShmReferenceSubscriber(name, shm_dir=tmp_path)    # default payload 'robot' refuses the SMPL segment
    name2 = f"t_rob_{os.getpid()}"
    with ShmReferencePublisher(name2, shm_dir=tmp_path) as pub:
        pub.publish(_ref(1.0))
        with pytest.raises(BusLayoutError, match="payload 'robot'"):
            ShmReferenceSubscriber(name2, shm_dir=tmp_path, payload="smpl")


# ---- controller -----------------------------------------------------------------------------------------------------
def test_smpl_controller_refuses_pd_reference():
    with pytest.raises(ValueError, match="no joint angles"):
        G1Controller(SmplEchoPolicy(), stage="dry_run", control="pd_reference", cfg=CFG,
                     collision_checker=NoCollision(), smpl_stance=STANCE_REF)


def test_smpl_stance_engage_track_and_loss_fallback():
    plant = Plant()
    ctrl = _ctrl()
    assert ctrl.reference_kind == "smpl" and ctrl.n_ref == SMPL_VECTOR_SIZE - 7
    t = _to_stance(ctrl, plant, 0.0, ref_fn=lambda tt: _smpl(tt))
    pol = ctrl.policy
    assert pol.calls and pol.calls[-1].status == "stance"
    assert np.allclose(pol.calls[-1].joints_local_m, JOINTS0)
    t = _advance(ctrl, t, 1.2, plant, lambda tt: _smpl(tt, yaw=0.3))
    assert ctrl.alignment_status.passed, ctrl.alignment_status.summary()   # live pose = stance pose
    ctrl.request_engage()
    t = _advance(ctrl, t, 0.04, plant, lambda tt: _smpl(tt, yaw=0.3))
    assert ctrl.phase == "CLUTCH"
    t = _advance(ctrl, t, 2.2, plant, lambda tt: _smpl(tt, yaw=0.3))
    assert ctrl.phase == "TRACK" and pol.calls[-1].status == "tracking" and pol.calls[-1].source == "smpl_ik"
    # yaw alignment at engage: the robot (IMU yaw 0) receives the reference rotated by robot - reference heading
    w, z = pol.calls[-1].root_quat_wxyz[[0, 3]]
    assert abs(2.0 * math.atan2(z, w)) < 0.05
    # loss: invalid references go through the fallback to the SMPL stance, never become new motion
    t = _advance(ctrl, t, 3.5, plant, lambda tt: _smpl(tt, status="no_valid_reference"))
    assert pol.calls[-1].status == "stance" and np.allclose(pol.calls[-1].joints_local_m, JOINTS0, atol=1e-6)
    assert ctrl.phase == "TRACK" and ctrl.damping_reason is None


def test_smpl_controller_rejects_a_robot_reference():
    plant = Plant()
    ctrl = _ctrl()
    t = _to_stance(ctrl, plant, 0.0, ref_fn=lambda tt: _ref(tt))
    _advance(ctrl, t, 0.2, plant, lambda tt: _ref(tt))
    assert ctrl.stats()["ref_invalid_ticks"].get("wrong_reference_type", 0) > 0
    assert ctrl.stats()["ref_valid_ticks"] == 0


def test_g1_controller_rejects_an_smpl_reference():
    from g1_teleop.tests.test_wbc_core_controller import EchoPolicy
    plant = Plant()
    ctrl = G1Controller(EchoPolicy(), stage="ground", control="policy", cfg=CFG, collision_checker=NoCollision())
    assert ctrl.reference_kind == "robot"
    t = _to_stance(ctrl, plant, 0.0, ref_fn=lambda tt: _smpl(tt))
    _advance(ctrl, t, 0.2, plant, lambda tt: _smpl(tt))
    assert ctrl.stats()["ref_invalid_ticks"].get("wrong_reference_type", 0) > 0


def test_smpl_alignment_blocks_a_bent_forearm():
    al = SmplAlignment(CFG["pose_alignment_smpl"], STANCE_REF)
    body = smpl_reference_to_vector(STANCE_REF)[7:]
    assert np.allclose(al.bone_angles(body), 0.0, atol=1e-7)
    j = JOINTS0.copy()
    fore = j[20] - j[18]
    j[20] = j[18] + np.array([np.linalg.norm(fore), 0.0, 0.0])      # left forearm pointing forward (elbow ~90 deg)
    j[22] = j[20] + (JOINTS0[22] - JOINTS0[20])
    ang = al.bone_angles(smpl_reference_to_vector(_smpl(1.0, joints=j))[7:])
    i = BONES.index("left_wrist")
    assert ang[i] > al.config.thresholds_rad[i]
    assert not al.config.included[BONES.index("left_hand")]           # hand bones excluded by default


def test_alignment_switches_also_apply_to_the_smpl_gate():
    off = apply_alignment_overrides(CFG, no_alignment=True)
    assert off["pose_alignment"]["enabled"] is False and off["pose_alignment_smpl"]["enabled"] is False
    arms = apply_alignment_overrides(CFG, ignore_arm_alignment=True)
    assert {"arms", "collars", "hands"} <= set(arms["pose_alignment_smpl"]["exclude_groups"])
    assert CFG["pose_alignment_smpl"]["enabled"] is True                 # the input is not modified

