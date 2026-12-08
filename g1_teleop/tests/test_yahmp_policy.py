"""YAHMP policy adapter tests: metadata parity, 1727-d observation & history timing, residual action, and ONNX runtime."""
from __future__ import annotations

import copy
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.assets import AssetMissing
from g1_teleop.config import load_config
from g1_teleop.contracts.messages import RobotReference, RobotState
from g1_teleop.wbc_deploy.interfaces import WholeBodyPolicy
from g1_teleop.wbc_deploy.policies import load_policy
from g1_teleop.wbc_deploy.policies.yahmp import YahmpPolicy, default_reference

from .conftest import require_asset

ort = pytest.importorskip("onnxruntime")


def _stub_zero(_obs):
    return np.zeros((1, 29), dtype=np.float32)


def _sample_state(rng: np.random.Generator) -> RobotState:
    r = Rotation.from_euler("ZYX", [0.4, -0.18, 0.25])
    x, y, z, w = r.as_quat()
    return RobotState(
        t_rx_s=1.0,
        q=rng.uniform(-0.3, 0.3, size=29),
        dq=rng.uniform(-1.5, 1.5, size=29),
        quat_wxyz=np.array([w, x, y, z], dtype=np.float64),
        gyro_body=rng.normal(0.0, 0.4, size=3),
    )


def _sample_ref(rng: np.random.Generator) -> RobotReference:
    r = Rotation.from_euler("ZYX", [0.7, 0.12, -0.15])
    x, y, z, w = r.as_quat()
    return RobotReference(
        seq=3,
        t_capture_s=0.9,
        t_host_publish_s=0.95,
        root_pos_m=np.array([0.5, -0.2, 0.74], dtype=np.float64),
        root_quat_wxyz=np.array([w, x, y, z], dtype=np.float64),
        joint_pos_rad=rng.uniform(-0.4, 0.4, size=29),
        root_lin_vel_m_s=rng.normal(0.0, 0.6, size=3),
        root_ang_vel_rad_s=rng.normal(0.0, 0.5, size=3),
        joint_vel_rad_s=rng.uniform(-2.0, 2.0, size=29),
        status="tracking",
        source="synthetic",
    )


def test_yahmp_spec_and_protocol():
    pol = YahmpPolicy(infer=_stub_zero)
    assert isinstance(pol, WholeBodyPolicy)
    assert pol.name == "yahmp_g1_nominal"
    assert pol.control_dt_s == 0.02
    assert pol.obs_dim == 1727
    assert pol.kp.shape == (29,) and pol.kd.shape == (29,) and pol.default_q.shape == (29,)
    assert pol.action_scale.shape == (29,)


def test_config_matches_onnx_metadata():
    path = require_asset("yahmp_g1_onnx")
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    cfg = load_config("wbc_yahmp")

    def csv_f(key: str) -> np.ndarray:
        return np.array([float(x) for x in meta[key].split(",")], dtype=np.float64)

    assert meta["joint_names"].split(",") == cfg["policy"]["joint_names"]
    assert meta["action_target_names"].split(",") == cfg["policy"]["joint_names"]
    assert meta["action_semantics"] == cfg["policy"]["action_semantics"] == "residual_joint_position"
    assert meta["root_body_name"] == meta["anchor_body_name"] == "pelvis"
    assert int(meta["observation_dim"]) == cfg["observation"]["total_dim"] == 1727
    assert float(meta["control_dt"]) == cfg["policy"]["control_dt_s"]
    assert np.allclose(csv_f("action_scale"), np.asarray(cfg["policy"]["action_scale"]), atol=1e-7)
    gains = cfg["gains"]["mjlab_default"]
    assert np.allclose(csv_f("joint_stiffness"), np.asarray(gains["kp"]), atol=1e-7)
    assert np.allclose(csv_f("joint_damping"), np.asarray(gains["kd"]), atol=1e-7)
    assert np.allclose(csv_f("default_joint_pos"), np.asarray(gains["default_q"]), atol=1e-7)


def test_observation_terms_against_scipy_and_training_history_order():
    rng = np.random.default_rng(7)
    observed: list[np.ndarray] = []

    def _rec(obs_batch):
        observed.append(obs_batch[0].copy())
        return np.full((1, 29), 0.25, dtype=np.float32)

    pol = YahmpPolicy(infer=_rec, history_init="training")
    st0, rf0 = _sample_state(rng), _sample_ref(rng)
    obs0 = pol.observation(st0, rf0)
    assert obs0.shape == (1727,)
    s = pol.split_observation(obs0)

    r_ref = Rotation.from_quat(rf0.root_quat_wxyz[[1, 2, 3, 0]])
    r_imu = Rotation.from_quat(st0.quat_wxyz[[1, 2, 3, 0]])
    v_b = r_ref.inv().apply(rf0.root_lin_vel_m_s)
    g_b = r_imu.inv().apply(np.array([0.0, 0.0, -1.0]))
    yaw, pitch, roll = r_ref.as_euler("ZYX")

    assert np.allclose(s["ref_joint_pos"], rf0.joint_pos_rad, atol=1e-6)
    assert np.allclose(s["ref_joint_vel"], rf0.joint_vel_rad_s, atol=1e-6)
    assert np.allclose(s["ref_lin_vel_body_xy"], v_b[:2], atol=1e-6)
    assert np.allclose(s["ref_ang_vel_z"], [rf0.root_ang_vel_rad_s[2]], atol=1e-6)
    assert np.allclose(s["ref_root_height"], [rf0.root_pos_m[2]], atol=1e-6)
    assert np.allclose(s["ref_roll_pitch"], [roll, pitch], atol=1e-6)
    assert np.allclose(s["base_ang_vel"], st0.gyro_body, atol=1e-6)
    assert np.allclose(s["projected_gravity"], g_b, atol=1e-6)
    assert np.allclose(s["joint_pos"], st0.q - pol.default_q, atol=1e-6)
    # Unlike TWIST2, ankles are NOT zeroed and dq is unscaled
    assert np.allclose(s["joint_vel"], st0.dq, atol=1e-6)
    assert np.allclose(s["actions"], np.zeros(29), atol=1e-6)
    # Step 0 history repeats c_0 H=10 times
    assert np.all(s["history"] == obs0[:157][None, :])

    # Step 0 -> target = ref.joint_pos_rad + action_scale * raw
    tgt0 = pol.step(st0, rf0)
    assert np.allclose(tgt0, rf0.joint_pos_rad + pol.action_scale * 0.25, atol=1e-6)
    c0 = observed[0][:157]

    # Step 1 still sees [c_0 * 10] in history (YahmpObservationHistory parity)
    st1, rf1 = _sample_state(rng), _sample_ref(rng)
    pol.step(st1, rf1)
    c1 = observed[1][:157]
    h1 = observed[1][157:].reshape(10, 157)
    assert np.allclose(observed[1][128:157], np.full(29, 0.25, dtype=np.float32))
    assert np.all(h1 == c0[None, :])

    # Step 2 sees [c_0 * 9, c_1] in history
    st2, rf2 = _sample_state(rng), _sample_ref(rng)
    pol.step(st2, rf2)
    h2 = observed[2][157:].reshape(10, 157)
    assert np.all(h2[:9] == c0[None, :])
    assert np.all(h2[9] == c1)


def test_failed_inference_leaves_state_unchanged():
    rng = np.random.default_rng(11)
    should_fail = [False]

    def _flaky(obs):
        if should_fail[0]:
            return np.full((1, 29), np.nan, dtype=np.float32)
        return np.ones((1, 29), dtype=np.float32)

    pol = YahmpPolicy(infer=_flaky)
    st, rf = _sample_state(rng), _sample_ref(rng)
    pol.step(st, rf)
    hist_snap = [h.copy() for h in pol._history]
    last_act_snap = pol.last_raw_action.copy()

    should_fail[0] = True
    with pytest.raises(ValueError, match="non-finite"):
        pol.step(st, rf)
    assert pol.n_steps == 1
    assert np.array_equal(pol.last_raw_action, last_act_snap)
    assert all(np.array_equal(a, b) for a, b in zip(pol._history, hist_snap))


def test_onnx_loads_deterministically_and_load_policy():
    path = require_asset("yahmp_g1_onnx")
    pol, cfg, dref_fn = load_policy("yahmp", sim=True)
    assert pol.onnx_sha256 is not None
    assert cfg["name"] == "yahmp_g1_nominal"

    ref = dref_fn()
    st = RobotState(
        t_rx_s=0.0,
        q=pol.default_q.copy(),
        dq=np.zeros(29),
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        gyro_body=np.zeros(3),
    )

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    obs0 = pol.observation(st, ref)
    tgt0 = pol.step(st, ref)
    raw = sess.run([out_name], {in_name: obs0[None, :]})[0][0]
    assert np.allclose(tgt0, ref.joint_pos_rad + pol.action_scale * raw.astype(np.float64), atol=1e-6)

    tgt1 = pol.step(st, ref)
    pol.reset()
    assert np.array_equal(pol.step(st, ref), tgt0)
    assert np.array_equal(pol.step(st, ref), tgt1)

    t0 = time.perf_counter()
    for _ in range(50):
        pol.step(st, ref)
    assert ((time.perf_counter() - t0) * 1e3 / 50.0) < 5.0


def test_missing_onnx_fails_closed(monkeypatch):
    import g1_teleop.assets as assets_mod

    fake = copy.deepcopy(assets_mod.load_manifest())
    entry = dict(fake["assets"]["yahmp_g1_onnx"])
    entry["path"] = "outputs/third_party/yahmp/__absent__/g1_yahmp.onnx"
    fake["assets"]["yahmp_g1_onnx"] = entry
    monkeypatch.setattr("g1_teleop.assets.load_manifest", lambda: fake)
    with pytest.raises(AssetMissing):
        YahmpPolicy()


def test_yahmp_action_clip_and_real_robot_gains_variant():
    rng = np.random.default_rng(19)
    st, rf = _sample_state(rng), _sample_ref(rng)

    pol_clip = YahmpPolicy(infer=lambda _obs: np.full((1, 29), 50.0, dtype=np.float32))
    assert pol_clip.action_clip == pytest.approx(8.0)
    tgt = pol_clip.step(st, rf)
    assert np.allclose(tgt, rf.joint_pos_rad + pol_clip.action_scale * 8.0, atol=1e-9)
    # Raw unclipped action is preserved in observation history for ONNX parity
    assert np.allclose(pol_clip.last_raw_action, 50.0)

    pol_sim, _, _ = load_policy("yahmp", sim=True)
    pol_real, _, _ = load_policy("yahmp", sim=False)
    assert pol_sim.gains_variant == "mjlab_default"
    assert pol_real.gains_variant == "real_robot"

    wrist = np.array(["wrist" in n for n in pol_real.spec.joint_names])
    assert np.allclose(pol_real.kp[~wrist], pol_sim.kp[~wrist])
    assert np.allclose(pol_real.kd[~wrist], pol_sim.kd[~wrist])
    assert np.allclose(pol_real.kp[wrist], [8.0, 4.0, 4.0, 8.0, 4.0, 4.0])
    assert np.allclose(pol_real.kd[wrist], [0.4, 0.2, 0.2, 0.4, 0.2, 0.2])
