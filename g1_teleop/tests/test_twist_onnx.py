"""Exported TWIST ONNX model (asset twist_general_tracker_onnx) in this runtime's onnxruntime: identical to the
TorchScript golden outputs, finite on adapter-built observations, and a clean skip when the asset is absent."""
from __future__ import annotations

import numpy as np
import pytest

from g1_teleop.assets import AssetMissing, load_manifest
from g1_teleop.contracts.messages import RobotState
from g1_teleop.wbc_deploy.policies.twist import TwistPolicy, default_reference

from .conftest import require_asset

ort = pytest.importorskip("onnxruntime")


def test_onnx_reproduces_torchscript_golden_outputs():
    require_asset("twist_general_tracker_onnx")
    golden = np.load(require_asset("twist_onnx_golden_io"))
    pol = TwistPolicy()
    obs, ref = golden["obs"], golden["actions_torch"]
    assert obs.shape[1] == 1155 and ref.shape[1] == 23 and obs.shape[0] >= 32
    out = np.concatenate([np.asarray(pol._infer(obs[i:i + 1])).reshape(1, -1) for i in range(obs.shape[0])])
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out - ref))) < 1e-5


def test_onnx_signature():
    path = require_asset("twist_general_tracker_onnx")
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (i,), (o,) = sess.get_inputs(), sess.get_outputs()
    assert (i.name, i.shape[1], o.name, o.shape[1]) == ("obs", 1155, "actions", 23)
    assert i.type == "tensor(float)" and o.type == "tensor(float)"
    y = sess.run(["actions"], {"obs": np.zeros((3, 1155), np.float32)})[0]          # dynamic batch
    assert y.shape == (3, 23) and np.all(np.isfinite(y))


def test_policy_outputs_finite_targets_on_the_default_stand():
    require_asset("twist_general_tracker_onnx")
    pol = TwistPolicy()
    ref = default_reference()
    st = RobotState(t_rx_s=0.0, q=pol.default_q.copy(), dq=np.zeros(29), quat_wxyz=np.array([1.0, 0, 0, 0]),
                    gyro_body=np.zeros(3))
    for _ in range(30):
        tgt = pol.step(st, ref)
        assert tgt.shape == (29,) and np.all(np.isfinite(tgt))
        assert np.all(np.isfinite(pol.last_raw_action))
    assert pol.n_steps == 30


def test_missing_model_asset_raises_asset_missing(monkeypatch):
    """With the ONNX asset absent, TwistPolicy() raises AssetMissing, which require_asset turns into a skip."""
    real = load_manifest()
    fake = {**real, "assets": dict(real["assets"])}
    entry = dict(fake["assets"]["twist_general_tracker_onnx"]) if "twist_general_tracker_onnx" in fake["assets"] else {
        "kind": "file", "sha256": "0" * 64}
    entry["path"] = "outputs/g1_teleop/twist/models/__absent__/twist.onnx"
    fake["assets"]["twist_general_tracker_onnx"] = entry
    monkeypatch.setattr("g1_teleop.assets.load_manifest", lambda: fake)
    with pytest.raises(AssetMissing):
        TwistPolicy()
