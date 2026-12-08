"""perc_2d: 3B TensorRT probe and failure path (perception_3d/backend_trt.py). Installs nothing."""
from __future__ import annotations

import copy

import pytest

pytest.importorskip("onnxruntime")

from g1_teleop.perception_3d.backend_ort import BackendUnavailable, load_perception_2d_config  # noqa: E402
from g1_teleop.perception_3d.backend_trt import (REQUIREMENT, TRT_SONAMES, TrtRtmwBackend,  # noqa: E402
                                                 engine_cache_dir, probe_tensorrt)


def test_probe_reports_every_check_without_raising():
    p = probe_tensorrt()
    for key in ("requirement", "cuda_driver", "compute_capability", "onnxruntime", "libs_asset", "tensorrt_libraries",
                "tensorrt_libraries_loadable", "tensorrt_version", "tensorrt_version_ok", "usable"):
        assert key in p
    assert set(p["tensorrt_libraries"]) == set(TRT_SONAMES)
    assert isinstance(p["onnxruntime"].get("tensorrt_ep_listed"), bool)
    assert p["usable"] == bool(p["onnxruntime"]["tensorrt_ep_listed"] and p["tensorrt_libraries_loadable"]
                               and p["tensorrt_version_ok"] is not False and p["cuda_driver"]["ready"])


def test_missing_library_asset_raises_with_the_exact_requirement():
    cfg = copy.deepcopy(load_perception_2d_config())
    cfg["trt"]["libs_asset"] = "no_such_trt_asset"
    p = probe_tensorrt("no_such_trt_asset")
    assert p["libs_asset"]["found"] is False and not p["usable"]
    with pytest.raises(BackendUnavailable) as e:
        TrtRtmwBackend(cfg)
    msg = str(e.value)
    assert REQUIREMENT in msg and "TensorRT >= 10.8" in msg and "not loadable" in msg


def test_cpu_device_is_refused():
    with pytest.raises(BackendUnavailable, match="needs CUDA"):
        TrtRtmwBackend(device="cpu")


def test_engine_cache_key_covers_model_version_gpu_precision_batch_and_level(tmp_path, monkeypatch):
    monkeypatch.setenv("G1_TELEOP_OUTPUT_ROOT", str(tmp_path))
    m = tmp_path / "model.onnx"
    m.write_bytes(b"abc")
    base = engine_cache_dir(m, (10, 9, 0), (12, 0), "fp16", 4, 3, "perc_2d/trt_cache")
    assert base.is_dir() and base.parent == tmp_path / "perc_2d" / "trt_cache"
    others = {engine_cache_dir(m, (10, 8, 0), (12, 0), "fp16", 4, 3, "perc_2d/trt_cache"),
              engine_cache_dir(m, (10, 9, 0), (8, 9), "fp16", 4, 3, "perc_2d/trt_cache"),
              engine_cache_dir(m, (10, 9, 0), (12, 0), "fp32", 4, 3, "perc_2d/trt_cache"),
              engine_cache_dir(m, (10, 9, 0), (12, 0), "fp16", 6, 3, "perc_2d/trt_cache"),
              engine_cache_dir(m, (10, 9, 0), (12, 0), "fp16", 4, 5, "perc_2d/trt_cache")}
    assert base not in others and len(others) == 5
    m.write_bytes(b"abd")
    from g1_teleop import assets
    assets._HASH_CACHE.clear()
    assert engine_cache_dir(m, (10, 9, 0), (12, 0), "fp16", 4, 3, "perc_2d/trt_cache") != base
    with pytest.raises(ValueError):
        engine_cache_dir(m, (10, 9, 0), (12, 0), "int8", 4, 3, "perc_2d/trt_cache")
