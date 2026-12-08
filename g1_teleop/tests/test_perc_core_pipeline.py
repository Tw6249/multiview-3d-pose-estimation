"""perception_3d/pipeline.py end to end: process_keypoints on live-log skeletons projected into the real rig
(SIMULATED 2D input), the bundle path with a stub 2D backend, stale views, contract checks on every frame."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from g1_teleop.config import load_config
from g1_teleop.contracts.camera import load_rig_calibration_json
from g1_teleop.contracts.conventions import host_now_s
from g1_teleop.contracts.keypoints import KP, NUM_KEYPOINTS
from g1_teleop.contracts.messages import FrameBundle, Keypoints2D
from g1_teleop.eval.datasets import iter_live_frame_log
from g1_teleop.perception_3d.interfaces import Keypoint2DBackend, Perception3D
from g1_teleop.perception_3d.pipeline import Perception3DPipeline
from g1_teleop.perception_3d.synthetic import circular_rig, keypoints2d_from_points, synthesize_human_27_pose

from .conftest import require_asset

CFG = load_config("perception_3d")
STAGES = {"undistort", "triangulate_kernel", "triangulate", "filter", "gate", "total"}


class StubBackend:
    """Keypoint2DBackend test double: projects a known skeleton for each bundle seq (SIMULATED 2D, not perception)."""
    name = "stub"

    def __init__(self, poses: dict[int, np.ndarray], noise_px: float = 1.0, garbage_view: int | None = None,
                 serial_override=None, time_shift_s: float = 0.0) -> None:
        self.poses = poses
        self.noise_px = noise_px
        self.garbage_view = garbage_view
        self.serial_override = serial_override
        self.time_shift_s = time_shift_s
        self.calls = 0
        self.priors = []
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(0)

    def infer(self, bundle, rig, prior):
        self.calls += 1
        self.priors.append(prior)
        k = keypoints2d_from_points(self.poses[bundle.seq], rig, confidence=0.9, noise_px=self.noise_px, rng=self.rng,
                                    seq=bundle.seq, t_capture_s=bundle.t_capture_s + self.time_shift_s,
                                    backend=self.name)
        uvc = k.uvc.copy()
        if self.garbage_view is not None:                 # confident garbage in a view the bundle marks stale
            uvc[self.garbage_view, :, :2] = self.rng.uniform(0, 600, (NUM_KEYPOINTS, 2))
            uvc[self.garbage_view, :, 2] = 0.95
        serials = tuple(self.serial_override) if self.serial_override else k.camera_serials
        return Keypoints2D(k.seq, k.t_capture_s, uvc, serials, k.backend, stage_ms={"pose": 1.5})


def _bundle(seq, t, rig, valid=None, size_wh=(812, 620)):
    n = len(rig.serials)
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    return FrameBundle(seq=seq, t_capture_s=t, t_host_rx_s=host_now_s(),
                       images=np.zeros((n, size_wh[1], size_wh[0]), np.uint8), pixel_format="Mono8",
                       valid_cam_mask=valid, dev_timestamps_s=np.where(valid, t, np.nan), camera_serials=rig.serials,
                       exposure_us=2000.0)


def test_pipeline_implements_the_perception_protocol():
    rig = circular_rig()
    p = Perception3DPipeline(None, rig)
    assert isinstance(p, Perception3D)
    assert isinstance(StubBackend({}), Keypoint2DBackend)
    assert p.filter_mode == "one_euro"


def test_process_keypoints_end_to_end_on_live_skeletons_in_the_real_rig():
    """Live-log skeletons (frames 8100-8700, standing operator) projected into calib_rig_bin2 with the logged
    per-camera confidences (realistic dropouts) and 2 px noise; every Skeleton3D must satisfy the contract."""
    pytest.importorskip("cv2")
    rig = load_rig_calibration_json(require_asset("calib_rig_bin2"))
    require_asset("live_frames_dqzero")
    pipe = Perception3DPipeline(None, rig)
    rng = np.random.default_rng(8)
    states, errs, n_ok_after = [], [], 0
    calibrated_at = None
    for fr in iter_live_frame_log("live_frames_dqzero", start=8100, stop=8700):
        X = fr.skeleton.points_m
        if not fr.skeleton.valid.all():
            continue
        k2d = keypoints2d_from_points(X, rig, confidence=fr.kp2d_conf, noise_px=2.0, rng=rng, seq=fr.index,
                                      t_capture_s=fr.skeleton.t_capture_s, backend="replay:live_frames_dqzero")
        t_rx = host_now_s()
        sk = pipe.process_keypoints(k2d, t_host_rx_s=t_rx)
        sk.validate()
        assert sk.seq == fr.index and sk.t_capture_s == fr.skeleton.t_capture_s
        assert sk.filtered == "one_euro" and sk.backend == "replay:live_frames_dqzero"
        assert sk.t_host_rx_s == t_rx and sk.t_host_done_s >= t_rx and STAGES <= set(sk.stage_ms)
        assert np.all(sk.n_views[sk.valid & pipe.last_filter.fresh] >= 2)
        if pipe.last_gate.calibration_event == "complete":
            calibrated_at = len(states)
        states.append(sk.tracking_state)
        if calibrated_at is not None and len(states) > calibrated_at + 30:
            errs.append(np.linalg.norm(sk.points_m - X, axis=1)[sk.valid])
            n_ok_after += sk.tracking_state == "OK"
    assert calibrated_at is not None and calibrated_at < 60
    assert n_ok_after / len(errs) > 0.95
    errs = np.concatenate(errs)
    assert np.median(errs) < 0.01


def test_bundle_path_uses_the_backend_and_ignores_stale_views():
    rig = circular_rig()
    X = synthesize_human_27_pose()
    poses = {k: X for k in range(5)}
    pipe = Perception3DPipeline(StubBackend(poses, garbage_view=1), rig)
    valid = np.array([True, False, True, True])
    for k in range(3):
        sk = pipe.process(_bundle(k, 10.0 + k / 60.0, rig, valid=valid))
        sk.validate()
        assert np.all(sk.n_views[sk.valid] <= 3)                       # the stale view never counts
        assert not pipe.last_triangulation.inlier_mask[1].any()
        assert np.all(pipe.last_k2d.uvc[1, :, 2] == 0.0)
        assert np.median(np.linalg.norm(sk.points_m - X, axis=1)) < 0.01
        assert sk.backend == "stub" and sk.stage_ms["2d_pose"] == 1.5 and sk.stage_ms["backend"] >= 0.0
    assert pipe.backend.calls == 3
    assert pipe.backend.priors[0] is None and pipe.backend.priors[1] is not None   # previous skeleton as prior


def test_bundle_with_fewer_than_two_valid_views_skips_the_backend():
    rig = circular_rig()
    X = synthesize_human_27_pose()
    pipe = Perception3DPipeline(StubBackend({k: X for k in range(5)}), rig)
    pipe.process(_bundle(0, 1.0, rig))
    sk = pipe.process(_bundle(1, 1.0 + 1 / 60.0, rig, valid=[True, False, False, False]))
    sk.validate()
    assert pipe.backend.calls == 1 and sk.stage_ms["backend"] == 0.0
    assert np.all(sk.n_views == 0)                                      # nothing measured this bundle
    assert sk.valid.all() and pipe.last_filter.held.all()               # held (<= max_hold_s), not invented
    assert sk.tracking_state != "OK"
    for k in range(2, 5):
        sk = pipe.process(_bundle(k, 1.0 + k / 60.0 + 0.1, rig, valid=[False, False, False, True]))
    assert not sk.valid.any() and sk.tracking_state == "LOST"          # holds expired -> unknown, LOST


def test_input_contract_violations_raise():
    rig = circular_rig()
    X = synthesize_human_27_pose()
    poses = {k: X for k in range(5)}
    pipe = Perception3DPipeline(StubBackend(poses), rig)
    with pytest.raises(ValueError):                                     # 1624x1240 frames vs a 812x620 calibration
        pipe.process(_bundle(0, 1.0, rig, size_wh=(1624, 1240)))
    with pytest.raises(ValueError):
        Perception3DPipeline(StubBackend(poses, serial_override=tuple(reversed(rig.serials))), rig).process(
            _bundle(0, 1.0, rig))
    with pytest.raises(ValueError):
        Perception3DPipeline(StubBackend(poses, time_shift_s=0.01), rig).process(_bundle(0, 1.0, rig))
    with pytest.raises(ValueError):
        Perception3DPipeline(None, rig).process(_bundle(0, 1.0, rig))  # no backend
    k2d = keypoints2d_from_points(X, rig, t_capture_s=2.0)
    p2 = Perception3DPipeline(None, rig)
    p2.process_keypoints(k2d)
    with pytest.raises(ValueError):
        p2.process_keypoints(k2d)                                       # capture time must increase
    bad = Keypoints2D(0, 3.0, k2d.uvc, ("SYN00", "SYN01", "SYN02", "OTHER"), "test")
    with pytest.raises(ValueError):
        p2.process_keypoints(bad)
    c = copy.deepcopy(CFG)
    c["pipeline"]["check_size"] = True
    with pytest.raises(ValueError):
        Perception3DPipeline(None, rig, c)


def test_rejected_frames_keep_the_measured_points():
    rig = circular_rig()
    pose = synthesize_human_27_pose()
    pipe = Perception3DPipeline(None, rig)
    t = 0.0
    for k in range(40):
        t = k / 30.0
        sk = pipe.process_keypoints(keypoints2d_from_points(pose, rig, t_capture_s=t, seq=k))
    assert sk.tracking_state == "OK"
    bad = pose.copy()
    bad[KP["left_knee"]] += [0.0, 0.0, -0.25]                          # implausible leg
    for k in range(40, 43):
        # 0.1 s apart: 0.25 m is within the 7.5 m/s triangulation speed gate, so the body gate must catch it
        sk = pipe.process_keypoints(keypoints2d_from_points(bad, rig, t_capture_s=t + 0.1 * (k - 39), seq=k))
        sk.validate()
        assert sk.tracking_state == "DEGRADED" and any("length_outlier" in r for r in pipe.last_gate.reasons)
        assert np.array_equal(sk.points_m, pipe.last_filter.points_m, equal_nan=True)   # as measured / filtered
    assert sk.points_m[KP["left_knee"], 2] < pose[KP["left_knee"], 2] - 0.1            # not replaced by old data
    assert pipe.last_gate.consecutive_not_ok == 3


def test_held_points_report_zero_views_then_become_unknown():
    rig = circular_rig()
    pose = synthesize_human_27_pose()
    pipe = Perception3DPipeline(None, rig)
    j = KP["right_wrist"]
    for k in range(30):
        pipe.process_keypoints(keypoints2d_from_points(pose, rig, t_capture_s=k / 60.0, seq=k))
    hidden = pose.copy()
    hidden[j] = np.nan                                                  # no camera sees the wrist
    seen_held = False
    for k in range(30, 40):
        sk = pipe.process_keypoints(keypoints2d_from_points(hidden, rig, t_capture_s=k / 60.0, seq=k))
        sk.validate()
        assert sk.n_views[j] == 0 and math.isnan(sk.reproj_px[j])
        age = (k - 29) / 60.0
        if age <= CFG["temporal_filter"]["max_hold_s"]:
            assert sk.valid[j]
            seen_held = True
        else:
            assert not sk.valid[j] and np.all(np.isnan(sk.points_m[j]))
    assert seen_held
    assert sk.tracking_state == "OK"                                    # a wrist is not a core tracking joint


def test_reset_restarts_every_stage():
    rig = circular_rig()
    pose = synthesize_human_27_pose()
    backend = StubBackend({k: pose for k in range(60)})
    pipe = Perception3DPipeline(backend, rig)
    for k in range(30):
        pipe.process(_bundle(k, 5.0 + k / 30.0, rig))
    assert pipe.gate.calibrated
    pipe.reset()
    assert not pipe.gate.calibrated and pipe.last_skeleton is None
    sk = pipe.process(_bundle(30, 0.5, rig))                            # earlier capture time is fine after reset
    sk.validate()
    assert pipe.last_gate.phase == "calibrating"
