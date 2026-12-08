"""runtime/vision_process.py with a simulated 2D backend (SyntheticKeypointBackend projects the TRUE synthetic pose:
simulated input, never a perception result) and injected mock retargeters, so the tests do not depend on GMR.

Checked: valid RobotReferences, strictly increasing t_capture_s, prior hand-off from the previous Skeleton3D, exactly
one publish per frame (plus one final hold at close), LOST / gate-rejected frames reach a REAL shm bus as non-tracking,
the configured retargeter name in logs and summaries, the comparison stream on the same Skeleton3D, no silent GMR ->
keypoint_ik fallback, config loading. Vision runtime (cv2 / numba for the pipeline); the analysis-only parts are
exercised in both runtimes by test_runtime_vision_cli.py."""
from __future__ import annotations

import math
import os
import uuid

import numpy as np
import pytest

pytest.importorskip("cv2")

from g1_teleop.contracts.keypoints import KP                                          # noqa: E402
from g1_teleop.contracts.messages import (N_JOINTS, VALID_TRACKING_STATUS, RobotReference,  # noqa: E402
                                          unpack_reference)
from g1_teleop.runtime import vision_process as V                                     # noqa: E402
from g1_teleop.runtime.sources import (SyntheticHumanSource, SyntheticKeypointBackend,  # noqa: E402
                                       default_synthetic_motion)

FPS = 30.0


class MockRetargeter:
    """Retargeter test double: 'calibrating' for the first n_cal frames, then 'tracking' (or the status given per seq)
    with a pose that encodes the seq; records every Skeleton3D it receives."""

    def __init__(self, name: str = "mock_main", n_cal: int = 5, status_by_seq: dict | None = None) -> None:
        self.name = name
        self.n_cal = n_cal
        self.status_by_seq = dict(status_by_seq or {})
        self.reset()

    def reset(self) -> None:
        self.seen = []
        self.last_diagnostics = None

    def step(self, sk):
        self.seen.append(sk)
        k = len(self.seen) - 1
        status = "calibrating" if k < self.n_cal else self.status_by_seq.get(int(sk.seq), "tracking")
        q = np.r_[0.01 * k, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0, np.full(N_JOINTS, 0.001 * k)]
        dq = np.zeros(6 + N_JOINTS)
        return RobotReference.from_q36_dq35(q, dq, seq=int(sk.seq), t_capture_s=float(sk.t_capture_s), status=status,
                                            source="keypoint_ik")


class RecordingPublisher:
    """In-memory publisher: stamps like the bus and keeps every published copy."""
    name = "memory"

    def __init__(self) -> None:
        self.published = []

    def publish(self, ref, *, t_host_s=None):
        ref.validate()
        from g1_teleop.contracts.conventions import host_now_s
        out = RobotReference(**{**ref.__dict__, "t_host_publish_s": host_now_s() if t_host_s is None else t_host_s})
        self.published.append(out)
        return out

    def close(self) -> None:
        pass


def _process(n=60, *, drop=None, retargeter=None, compare=(), publisher=None, cfg=None):
    src = SyntheticHumanSource(n, fps=FPS)
    be = SyntheticKeypointBackend(src.truth, drop=drop)
    rt = retargeter if retargeter is not None else MockRetargeter()
    vp = V.VisionProcess(src, be, publisher=publisher, cfg=cfg, retargeter=rt, compare=list(compare))
    return src, be, rt, vp


def test_config_loads_with_gmr_default_and_validates_names():
    cfg = V.load_vision_config()
    assert cfg["retargeter"] == "gmr" and cfg["backend"] in ("3A", "3B") and cfg["validate"] is True
    assert set(cfg["compare_retargeters"]) <= set(V.RETARGETERS) and "gmr" not in cfg["compare_retargeters"]
    assert cfg["retargeter_notes"] and cfg["source"] and cfg["notes"]
    with pytest.raises(ValueError):
        V.make_retargeter("does_not_exist")


def test_valid_references_monotonic_time_prior_handoff_and_one_publish_per_frame():
    pub = RecordingPublisher()
    src, be, rt, vp = _process(60, publisher=pub)
    results = []
    while (r := vp.step()) is not None:
        results.append(r)
    n = len(results)
    assert n == 60 and len(pub.published) == n                     # exactly one publish per frame
    t = [r.t_capture_s for r in results]
    assert all(b > a for a, b in zip(t, t[1:]))
    for r in results:
        r.skeleton.validate()
        r.published.validate()
        assert math.isfinite(r.published.t_host_publish_s)
    # prior hand-off: the backend saw None first, then exactly the previous frame's Skeleton3D
    assert be.priors[0] is None
    for k in range(1, n):
        assert be.priors[k] is results[k - 1].skeleton
    log = vp.log_arrays()
    assert list(log["prior_kind"][1:]) == ["previous"] * (n - 1)
    assert np.array_equal(log["prior_seq"][1:], log["seq"][:-1])
    vp.close()
    assert len(pub.published) == n + 1 and pub.published[-1].status == "no_valid_reference"   # final hold
    s = vp.summary()
    assert s["retargeter"] == "mock_main" and s["process"]["retargeter"] == "mock_main"
    assert s["publish_calls"]["frames"] == n and s["publish_calls"]["publish_calls"] == n + 1   # + final hold
    assert s["publish_calls"]["close_hold"] is not None and s["t_capture_strictly_increasing"]


def test_lost_frames_reach_a_real_shm_bus_as_non_tracking():
    from g1_teleop.bus.shm_seqlock import ShmReferenceSubscriber, lock_path
    name = f"g1t_vision_test_{uuid.uuid4().hex[:10]}"
    lost = set(range(40, 46))
    try:
        src, be, rt, vp = _process(60, drop={k: "all" for k in lost}, publisher=name)
        sub = ShmReferenceSubscriber(name)
        seen = {}
        while (r := vp.step()) is not None:
            got = sub.latest()                                      # read back right after the publish
            assert got is not None and got.seq == r.seq
            seen[r.seq] = (r.skeleton.tracking_state, r.retargeted.status, got.status)
        assert all(rs == "tracking" for k, (_, rs, _) in seen.items() if k >= rt.n_cal)  # the mock says tracking
        for k in lost:
            state, raw, on_bus = seen[k]
            assert on_bus not in VALID_TRACKING_STATUS, (k, state, raw, on_bus)
        assert any(seen[k][0] == "LOST" for k in lost)
        for k, (state, _, on_bus) in seen.items():
            if state == "LOST":
                assert on_bus not in VALID_TRACKING_STATUS
        vp.close()
        final = sub.latest()
        assert final.status == "no_valid_reference"
        sub.close()
        assert vp.summary()["lost_published_tracking_frames"] == 0
    finally:
        try:
            os.unlink(lock_path(name))
        except OSError:
            pass


def test_gate_calibration_and_rejection_veto_trackable_retargeter_output():
    """The mock retargeter claims 'tracking' from frame 5, before the perception gate has calibrated: those frames must
    be published as 'calibrating'; a frame the gate rejects (one-frame pelvis teleport) as 'no_valid_reference'."""
    poses = default_synthetic_motion(70, FPS)
    poses[55] = poses[55] + np.array([1.2, 0.0, 0.0])               # implausible 1.2 m jump for one frame
    src = SyntheticHumanSource(fps=FPS, poses=poses)
    be = SyntheticKeypointBackend(src.truth)
    pub = RecordingPublisher()
    vp = V.VisionProcess(src, be, publisher=pub, retargeter=MockRetargeter(n_cal=5), compare=[])
    res = []
    while (r := vp.step()) is not None:
        res.append(r)
    vp.close()
    gate_cal = [r for r in res if r.veto == "perception_gate_calibrating"]
    assert gate_cal and all(r.published.status == "calibrating" for r in gate_cal)
    assert res[55].published.status not in VALID_TRACKING_STATUS
    for r in res:
        if r.published.status not in VALID_TRACKING_STATUS and r.retargeted.status in VALID_TRACKING_STATUS:
            assert np.all(r.published.joint_vel_rad_s == 0.0)       # a hold carries zero velocity


def test_compare_retargeter_gets_the_same_skeletons_and_is_never_published():
    pub = RecordingPublisher()
    main, other = MockRetargeter("mock_main", n_cal=3), MockRetargeter("mock_cmp", n_cal=8)
    src, be, rt, vp = _process(50, retargeter=main, compare=[other], publisher=pub)
    while vp.step() is not None:
        pass
    vp.close()
    assert len(main.seen) == len(other.seen) == 50
    assert all(a is b for a, b in zip(main.seen, other.seen))      # perception ran once: identical objects
    assert len(pub.published) == 51                                 # main only (+ final hold)
    log = vp.log_arrays()
    assert log["cmp_mock_cmp_q36"].shape == (50, 36) and log["cmp_mock_cmp_rt_status"][7] == "calibrating"
    s = vp.summary()
    r = s["retargeters"]
    assert r["main_published"] == "mock_main" and r["compare_never_published"] == ["mock_cmp"]
    assert "jitter" in r["mock_main"] and "joint_jumps" in r["mock_cmp"]
    assert s["process"]["compare_retargeters"] == ["mock_cmp"]


def test_named_retargeter_is_built_and_gmr_never_falls_back(monkeypatch):
    built = []

    def fake(name):
        if name == "gmr":
            raise V.RetargeterUnavailable("gmr: simulated construction failure")
        built.append(name)
        return MockRetargeter(name)
    monkeypatch.setattr(V, "make_retargeter", fake)
    src = SyntheticHumanSource(10, fps=FPS)
    be = SyntheticKeypointBackend(src.truth)
    with pytest.raises(V.RetargeterUnavailable):
        V.VisionProcess(src, be, publisher=None, retargeter="gmr")
    assert built == []                                              # no keypoint_ik built behind the caller's back
    vp = V.VisionProcess(SyntheticHumanSource(10, fps=FPS), be, publisher=None, retargeter="keypoint_ik")
    assert vp.retargeter_name == "keypoint_ik" and built == ["keypoint_ik"]
    vp.close()


def test_make_retargeter_reports_import_failure_as_retargeter_unavailable(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def failing(name, *a, **kw):
        if name.endswith("gmr_backend"):
            raise ImportError("simulated: gmr_backend missing")
        return real_import(name, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", failing)
    with pytest.raises(V.RetargeterUnavailable, match="gmr"):
        V.make_retargeter("gmr")


def test_log_npz_and_summary_are_written(tmp_path):
    src, be, rt, vp = _process(40, publisher=None)
    vp.run()
    vp.close()
    d = vp.write_outputs(tmp_path / "run")
    with np.load(d / "log.npz", allow_pickle=False) as z:
        assert z["uvc"].shape == (40, 4, 27, 3) and z["points_m"].shape == (40, 27, 3)
        assert z["q36_pub"].shape == (40, 36) and z["packed_pub"].shape[0] == 40
        unpack_reference(z["packed_pub"][-1])
    import json
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    assert s["retargeter"] == "mock_main" and "stage_ms" in s and "frame_budget" in s
    assert s["label"].startswith("REPLAY / SIMULATION")


class MockSmplRetargeter:
    """SMPL-IK test double: 'calibrating' for n_cal frames, then 'tracking'; joints encode the frame index."""
    name = "smpl_ik"

    def __init__(self, n_cal: int = 4) -> None:
        self.n_cal = n_cal
        self.reset()

    def reset(self) -> None:
        self.seen = []
        self.last_diagnostics = None

    def step(self, sk):
        from g1_teleop.contracts.smpl import SmplReference
        self.seen.append(sk)
        k = len(self.seen) - 1
        j = np.zeros((24, 3))
        j[1:, 2] = -0.01 * np.arange(1, 24) - 0.001 * k
        return SmplReference(seq=int(sk.seq), t_capture_s=float(sk.t_capture_s), t_host_publish_s=math.nan,
                             root_pos_m=np.array([0.0, 0.0, 0.9]), root_quat_wxyz=np.array([1.0, 0, 0, 0]),
                             joints_local_m=j, wrist_q6_rad=np.zeros(6),
                             status="calibrating" if k < self.n_cal else "tracking", source="smpl_ik")


class RecordingSmplPublisher:
    name = "memory_smpl"

    def __init__(self) -> None:
        self.published = []

    def publish(self, ref, *, t_host_s=None):
        from dataclasses import replace
        from g1_teleop.contracts.conventions import host_now_s
        ref.validate()
        out = replace(ref, t_host_publish_s=host_now_s() if t_host_s is None else t_host_s)
        self.published.append(out)
        return out


def test_smpl_stream_is_published_after_the_main_stream_with_the_same_veto():
    """NEW 2026-11-20: the optional SMPL stream sees the SAME Skeleton3D objects as the main retargeter, is published on
    its own publisher once per frame (+ a final hold), and gets the main stream's veto (gate calibrating -> not
    trackable); the main stream is unchanged."""
    pub, spub = RecordingPublisher(), RecordingSmplPublisher()
    main, smpl = MockRetargeter("mock_main", n_cal=3), MockSmplRetargeter(n_cal=4)
    src = SyntheticHumanSource(50, fps=FPS)
    vp = V.VisionProcess(src, SyntheticKeypointBackend(src.truth), publisher=pub, retargeter=main, compare=[],
                         smpl_stream=smpl, smpl_publisher=spub)
    res = []
    while (r := vp.step()) is not None:
        res.append(r)
    vp.close()
    assert all(a is b for a, b in zip(main.seen, smpl.seen)) and len(smpl.seen) == 50
    assert len(pub.published) == 51 and len(spub.published) == 51      # one per frame + final hold each
    assert spub.published[-1].status == "no_valid_reference"
    log = vp.log_arrays()
    assert log["smpl_vec_pub"].shape == (50, 82) and log["smpl_rt_status"][2] == "calibrating"
    for k, r in enumerate(res):                                       # same veto as the main stream
        if r.veto == "perception_gate_calibrating" and log["smpl_rt_status"][k] == "tracking":
            assert log["smpl_pub_status"][k] == "calibrating"
    assert np.any(np.isin(log["smpl_pub_status"], VALID_TRACKING_STATUS))
    s = vp.summary()
    assert s["process"]["smpl_stream"]["retargeter"] == "smpl_ik" and s["smpl_stream"]["step_ms"] is not None


def test_smpl_stream_off_by_default():
    src, be, rt, vp = _process(5)
    assert vp.smpl is None and vp.describe()["smpl_stream"] is None
    vp.close()
