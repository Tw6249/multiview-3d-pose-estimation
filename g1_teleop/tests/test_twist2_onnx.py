"""TWIST2 ONNX models (assets twist2_1017_20k_onnx, twist2_1017_25k_onnx) in onnxruntime: batch-1 inference,
determinism, reset equivalence, latency, and fail-closed AssetMissing behavior. Robot and vision runtime."""
from __future__ import annotations

import copy
import time

import numpy as np
import pytest

from g1_teleop.assets import AssetMissing
from g1_teleop.config import load_config
from g1_teleop.wbc_deploy.policies.twist2 import Twist2Policy, default_reference

from .conftest import require_asset

ort = pytest.importorskip("onnxruntime")


@pytest.mark.parametrize("asset_key", ["twist2_1017_20k_onnx", "twist2_1017_25k_onnx"])
def test_onnx_loads_and_runs_deterministically(asset_key):
    from g1_teleop.contracts.messages import RobotState

    path = require_asset(asset_key)
    pol = Twist2Policy(model_asset=asset_key)
    assert pol.onnx_sha256 is not None
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    ref = default_reference()
    st = RobotState(
        t_rx_s=0.0,
        q=pol.default_q.copy(),
        dq=np.zeros(29),
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        gyro_body=np.zeros(3),
    )

    obs0 = pol.observation(st, ref)
    tgt0 = pol.step(st, ref)
    assert obs0.shape == (1432,) and tgt0.shape == (29,)
    assert np.all(np.isfinite(tgt0))

    raw_direct = sess.run([out_name], {in_name: obs0[None, :]})[0][0]
    expected_tgt0 = pol.default_q + pol.action_scale * np.clip(raw_direct.astype(np.float64), -10.0, 10.0)
    assert np.allclose(tgt0, expected_tgt0, atol=1e-6)

    # Second run after reset() is bitwise identical
    obs1 = pol.observation(st, ref)
    tgt1 = pol.step(st, ref)
    pol.reset()
    tgt0_again = pol.step(st, ref)
    tgt1_again = pol.step(st, ref)
    assert np.array_equal(tgt0, tgt0_again)
    assert np.array_equal(tgt1, tgt1_again)
    assert obs1.shape == (1432,)


def test_onnx_step_latency_is_sub_5ms():
    from g1_teleop.contracts.messages import RobotState

    require_asset("twist2_1017_20k_onnx")
    pol = Twist2Policy()
    ref = default_reference()
    st = RobotState(
        t_rx_s=0.0,
        q=pol.default_q.copy(),
        dq=np.zeros(29),
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        gyro_body=np.zeros(3),
    )
    for _ in range(10):
        pol.step(st, ref)
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        pol.step(st, ref)
        times.append((time.perf_counter() - t0) * 1e3)
    assert float(np.median(times)) < 5.0


def test_missing_onnx_fails_closed(monkeypatch):
    import g1_teleop.assets as assets_mod

    fake = copy.deepcopy(assets_mod.load_manifest())
    entry = dict(fake["assets"]["twist2_1017_20k_onnx"])
    entry["path"] = "outputs/third_party/TWIST2/__absent__/twist2.onnx"
    fake["assets"]["twist2_1017_20k_onnx"] = entry
    monkeypatch.setattr("g1_teleop.assets.load_manifest", lambda: fake)
    with pytest.raises(AssetMissing):
        Twist2Policy()
