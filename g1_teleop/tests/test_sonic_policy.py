"""SONIC v1.1 policy adapter tests: encoder/decoder layout, causal preview buffer, ONNX determinism & sim standing."""
from __future__ import annotations

import copy
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1_teleop.assets import AssetMissing
from g1_teleop.config import load_config
from g1_teleop.contracts.messages import N_JOINTS, RobotReference, RobotState
from g1_teleop.contracts.robot_spec import load_robot_spec
from g1_teleop.tools.twist_sim_check import TwistPlant, initial_joints, prepare_sim_assets, run_case
from g1_teleop.wbc_deploy.interfaces import WholeBodyPolicy
from g1_teleop.wbc_deploy.policies import load_policy
from g1_teleop.wbc_deploy.policies.sonic import SonicPolicy, default_reference

from .conftest import require_asset

ort = pytest.importorskip("onnxruntime")


def _stub_zero(_enc, _hist):
    return np.zeros((1, N_JOINTS), dtype=np.float32)


def _sample_state(rng: np.random.Generator) -> RobotState:
    r = Rotation.from_euler("ZYX", [0.35, -0.12, 0.15])
    x, y, z, w = r.as_quat()
    return RobotState(
        t_rx_s=1.0,
        q=rng.uniform(-0.3, 0.3, size=N_JOINTS),
        dq=rng.uniform(-1.5, 1.5, size=N_JOINTS),
        quat_wxyz=np.array([w, x, y, z], dtype=np.float64),
        gyro_body=rng.normal(0.0, 0.3, size=3),
    )


def _sample_ref(seq: int, q_val: float) -> RobotReference:
    r = Rotation.from_euler("ZYX", [0.1 * seq, 0.05, -0.04])
    x, y, z, w = r.as_quat()
    return RobotReference(
        seq=seq,
        t_capture_s=0.02 * seq,
        t_host_publish_s=0.02 * seq,
        root_pos_m=np.array([0.0, 0.0, 0.757], dtype=np.float64),
        root_quat_wxyz=np.array([w, x, y, z], dtype=np.float64),
        joint_pos_rad=np.full(N_JOINTS, q_val, dtype=np.float64),
        root_lin_vel_m_s=np.zeros(3, dtype=np.float64),
        root_ang_vel_rad_s=np.zeros(3, dtype=np.float64),
        joint_vel_rad_s=np.full(N_JOINTS, 0.5 * q_val, dtype=np.float64),
        status="tracking",
        source="synthetic",
    )


def test_sonic_spec_and_protocol():
    pol = SonicPolicy(infer=_stub_zero, preview_s=0.0)
    assert isinstance(pol, WholeBodyPolicy)
    assert pol.name == "sonic_v11"
    assert pol.control_dt_s == 0.02
    assert pol.kp.shape == (29,) and pol.kd.shape == (29,) and pol.default_q.shape == (29,)
    assert pol.action_scale.shape == (29,)
    assert len(set(pol.onnx_joint_names)) == 29


def test_sonic_causal_preview_window_layout():
    seen_enc: list[np.ndarray] = []

    def _rec(enc, _hist):
        seen_enc.append(enc.copy())
        return np.zeros((1, N_JOINTS), dtype=np.float32)

    # preview_s = 0.20 s -> 10 ticks buffer (len=11): slots k=0..2 read indices 0, 5, 10; k>=3 clamp to newest
    pol = SonicPolicy(infer=_rec, preview_s=0.20)
    rng = np.random.default_rng(3)
    st = _sample_state(rng)
    refs = [_sample_ref(k, float(k + 1) * 0.01) for k in range(15)]
    for rf in refs:
        pol.step(st, rf)

    # Last tick received refs[14]; tracked sample is 10 ticks earlier = refs[4]
    assert pol.last_tracked_reference is not None
    assert pol.last_tracked_reference.seq == 4

    last_enc = seen_enc[-1]
    q_slots = last_enc[4:294].reshape(10, 29)
    # Slot 0 -> refs[4] (0.05), slot 1 -> refs[9] (0.10), slot 2 -> refs[14] (0.15), slots 3..9 clamp -> 0.15
    assert np.allclose(q_slots[0], 0.05, atol=1e-6)
    assert np.allclose(q_slots[1], 0.10, atol=1e-6)
    assert np.allclose(q_slots[2], 0.15, atol=1e-6)
    assert np.allclose(q_slots[3:], 0.15, atol=1e-6)
    assert np.allclose(last_enc[:4], 0.0)
    assert np.allclose(last_enc[644:], 0.0)


def test_sonic_zero_delay_mode_repeats_current_reference():
    seen_enc: list[np.ndarray] = []

    def _rec(enc, _hist):
        seen_enc.append(enc.copy())
        return np.zeros((1, N_JOINTS), dtype=np.float32)

    pol = SonicPolicy(infer=_rec, preview_s=0.0)
    rng = np.random.default_rng(5)
    st = _sample_state(rng)
    rf = _sample_ref(7, 0.123)
    pol.step(st, rf)
    q_slots = seen_enc[-1][4:294].reshape(10, 29)
    assert np.allclose(q_slots, 0.123, atol=1e-6)
    assert pol.last_tracked_reference is rf


def test_sonic_failed_inference_leaves_state_unchanged():
    rng = np.random.default_rng(11)
    fail = [False]

    def _flaky(_enc, _hist):
        if fail[0]:
            return np.full((1, N_JOINTS), np.nan, dtype=np.float32)
        return np.full((1, N_JOINTS), 0.25, dtype=np.float32)

    pol = SonicPolicy(infer=_flaky, preview_s=0.5)
    st = _sample_state(rng)
    pol.step(st, _sample_ref(0, 0.01))
    buf_snap = list(pol._ref_buf)
    hist_snap = len(pol._history)
    last_act_snap = pol.last_action.copy()

    fail[0] = True
    with pytest.raises(ValueError, match="non-finite"):
        pol.step(st, _sample_ref(1, 0.02))
    assert pol.n_steps == 1
    assert len(pol._ref_buf) == len(buf_snap)
    assert len(pol._history) == hist_snap
    assert np.array_equal(pol.last_action, last_act_snap)


def test_sonic_onnx_loads_deterministically_and_stands_in_mujoco():
    require_asset("sonic_v11_encoder")
    require_asset("sonic_v11_decoder")
    pol, cfg, dref_fn = load_policy("sonic", sim=True, preview_s=0.5)
    assert pol.encoder_sha256 is not None and pol.decoder_sha256 is not None
    assert cfg["name"] == "sonic_v11"

    ref = dref_fn()
    st = RobotState(
        t_rx_s=0.0,
        q=pol.default_q.copy(),
        dq=np.zeros(N_JOINTS),
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        gyro_body=np.zeros(3),
    )
    t0 = pol.step(st, ref)
    t1 = pol.step(st, ref)
    pol.reset()
    assert np.array_equal(pol.step(st, ref), t0)
    assert np.array_equal(pol.step(st, ref), t1)

    t_start = time.perf_counter()
    for _ in range(30):
        pol.step(st, ref)
    per_step_ms = (time.perf_counter() - t_start) * 1e3 / 30.0
    assert per_step_ms < 20.0

    # 3-second MuJoCo TwistPlant (wrist_implicit_damping) standing check
    spec = load_robot_spec(cfg["robot_config"])
    xml, _ = prepare_sim_assets(cfg)
    plant = TwistPlant(xml, cfg, spec, variant="wrist_implicit_damping")
    res = run_case(
        "sonic_stand_test",
        pol,
        plant,
        lambda _tau, _seq: (ref, -1),
        3.0,
        eval_start_s=0.0,
        init_root_pos=cfg["sim"]["initial_root_pos_m"],
        init_root_quat=ref.root_quat_wxyz,
        init_q29=initial_joints(cfg, spec),
    )
    assert res.summary["survived"]
    assert res.summary["tilt_deg"]["max"] < 10.0


def test_sonic_missing_onnx_fails_closed(monkeypatch):
    import g1_teleop.assets as assets_mod

    fake = copy.deepcopy(assets_mod.load_manifest())
    entry = dict(fake["assets"]["sonic_v11_encoder"])
    entry["path"] = "outputs/local_cpu/__absent__/model_encoder.onnx"
    fake["assets"]["sonic_v11_encoder"] = entry
    monkeypatch.setattr("g1_teleop.assets.load_manifest", lambda: fake)
    with pytest.raises(AssetMissing):
        SonicPolicy()


def test_sonic_gains_match_upstream_training_actuators():
    """kp/kd/action_scale = GR00T-WholeBodyControl@45c03fac gear_sonic/envs/manager_env/robots/g1.py actuators
    (armature * w^2, 2 * zeta * armature * w, w = 2 pi 10 Hz, zeta = 2; 'feet' and waist roll/pitch use 2x 5020;
    action_scale = 0.25 * effort / stiffness). 2026-11-16: ankle pitch had drifted to 3x 5020."""
    arm = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
    effort = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}
    w = 10 * 2.0 * 3.1415926535
    motor = {"hip_pitch": "7520_22", "hip_roll": "7520_22", "hip_yaw": "7520_14", "knee": "7520_22",
             "ankle_pitch": "5020", "ankle_roll": "5020", "waist_yaw": "7520_14", "waist_roll": "5020",
             "waist_pitch": "5020", "shoulder_pitch": "5020", "shoulder_roll": "5020", "shoulder_yaw": "5020",
             "elbow": "5020", "wrist_roll": "5020", "wrist_pitch": "4010", "wrist_yaw": "4010"}
    doubled = {"ankle_pitch", "ankle_roll", "waist_roll", "waist_pitch"}
    cfg = load_config("wbc_sonic")
    g = cfg["gains"]["sonic_default"]
    for i, name in enumerate(cfg["policy"]["joint_names"]):
        key = name.replace("left_", "").replace("right_", "").replace("_joint", "")
        m = motor[key]
        k = 2.0 if key in doubled else 1.0
        assert g["kp"][i] == pytest.approx(k * arm[m] * w * w, rel=1e-6), name
        assert g["kd"][i] == pytest.approx(k * 2.0 * 2.0 * arm[m] * w, rel=1e-6), name
        assert cfg["sim"]["stiffness"][i] == pytest.approx(g["kp"][i]) and cfg["sim"]["damping"][i] == pytest.approx(g["kd"][i])
        # upstream deploy scales actions with the single-motor stiffness (no 2x)
        assert cfg["policy"]["action_scale"][i] == pytest.approx(0.25 * effort[m] / (arm[m] * w * w), rel=1e-6), name
    assert cfg["onnx_runtime"]["allow_spinning"] is False


def test_sonic_ankle_pitch_variant_is_default_with_upstream_hardware_scaling():
    """Opt-in variant = sonic_default with ankle-pitch kp / kd x1.5 (upstream model card, SONIC v1.1 hardware tuning:
    --motor-kp-scale 4,10=1.5 --motor-kd-scale 4,10=1.5); it must never become the default silently."""
    cfg = load_config("wbc_sonic")
    base, var = cfg["gains"]["sonic_default"], cfg["gains"]["sonic_ankle_pitch_x1p5"]
    names = cfg["policy"]["joint_names"]
    assert [names[i] for i in (4, 10)] == ["left_ankle_pitch_joint", "right_ankle_pitch_joint"]
    for i in range(29):
        k = 1.5 if i in (4, 10) else 1.0
        assert var["kp"][i] == pytest.approx(k * base["kp"][i], rel=1e-9), names[i]
        assert var["kd"][i] == pytest.approx(k * base["kd"][i], rel=1e-9), names[i]
    assert var["default_q"] == base["default_q"]
    infer = lambda enc, hist: np.zeros((1, 29), dtype=np.float32)                      # noqa: E731
    assert SonicPolicy(infer=infer).gains_variant == "sonic_default"
    pol = SonicPolicy(infer=infer, gains_variant="sonic_ankle_pitch_x1p5")
    assert pol.kp[4] == pytest.approx(42.7519, abs=1e-3) and pol.kd[10] == pytest.approx(2.7217, abs=1e-3)
    with pytest.raises(ValueError, match="unknown gains_variant"):
        SonicPolicy(infer=infer, gains_variant="nope")


def _sonic_cfg(backend: str) -> dict:
    cfg = copy.deepcopy(load_config("wbc_sonic"))
    cfg["onnx_runtime"]["backend"] = backend
    return cfg


def test_sonic_gpu_backend_fails_closed_without_provider(monkeypatch):
    from g1_teleop.wbc_deploy.policies import gpu_runtime

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    for backend in ("cuda", "tensorrt"):
        with pytest.raises(gpu_runtime.GpuRuntimeUnavailable, match="not in onnxruntime"):
            gpu_runtime.load_gpu_runtime(backend)
    with pytest.raises(ValueError, match="unknown inference backend"):
        gpu_runtime.load_gpu_runtime("npu")

    class _FakeSession:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    with pytest.raises(gpu_runtime.GpuRuntimeUnavailable, match="requested TensorrtExecutionProvider"):
        gpu_runtime.check_session_providers(_FakeSession(), "tensorrt", "x")


@pytest.mark.parametrize("backend", ["cuda", "tensorrt"])
def test_sonic_gpu_backend_matches_cpu(backend):
    from g1_teleop.wbc_deploy.policies.gpu_runtime import GpuRuntimeUnavailable

    require_asset("sonic_v11_encoder")
    require_asset("sonic_v11_decoder")
    try:
        gpu = SonicPolicy(cfg=_sonic_cfg(backend), preview_s=0.25)
    except GpuRuntimeUnavailable as exc:
        pytest.skip(f"{backend} unavailable in this runtime: {exc}")
    cpu = SonicPolicy(cfg=_sonic_cfg("cpu"), preview_s=0.25)
    assert gpu.describe()["inference_backend"] == backend and cpu.describe()["inference_backend"] == "cpu"
    rng = np.random.default_rng(7)
    for k in range(20):
        st = _sample_state(rng)
        ref = _sample_ref(k, 0.02 * k)
        a, b = gpu.step(st, ref), cpu.step(st, ref)
        assert np.max(np.abs(a - b)) < 1e-4, k        # fp32 on both; measured ~1e-6 in raw action units
    t0 = time.perf_counter()
    for _ in range(50):
        gpu.step(st, ref)
    assert (time.perf_counter() - t0) * 1e3 / 50 < 5.0


def test_sonic_lowlat_body_frame_step1_and_mujoco_standing():
    require_asset("sonic_lowlat_encoder")
    require_asset("sonic_lowlat_decoder")
    pol, cfg, dref_fn = load_policy("sonic_lowlat", sim=True)
    assert pol.name == "sonic_lowlat"
    assert pol.encoder_width == 1247 and pol.decoder_width == 994
    assert pol.reference_step_s == 0.02 and pol.heading_frame is False
    assert abs(pol.effective_preview_s - 0.18) < 1e-12
    assert pol.encoder_sha256.startswith("60be4315")

    ref = dref_fn()
    spec = load_robot_spec(cfg["robot_config"])
    xml, _ = prepare_sim_assets(cfg)
    plant = TwistPlant(xml, cfg, spec, variant="wrist_implicit_damping")
    res = run_case(
        "sonic_lowlat_stand_test",
        pol,
        plant,
        lambda _tau, _seq: (ref, -1),
        3.0,
        eval_start_s=0.0,
        init_root_pos=cfg["sim"]["initial_root_pos_m"],
        init_root_quat=ref.root_quat_wxyz,
        init_q29=initial_joints(cfg, spec),
    )
    assert res.summary["survived"]
    assert res.summary["tilt_deg"]["max"] < 10.0


def test_jetson_gpu_runtime_system_libs_and_version_floor(monkeypatch, tmp_path: Path):
    from g1_teleop.wbc_deploy.policies import gpu_runtime

    monkeypatch.setattr(gpu_runtime, "_STATE", {})
    monkeypatch.setattr(gpu_runtime.platform, "machine", lambda: "aarch64")
    assert gpu_runtime._is_aarch64() is True
    assert gpu_runtime._min_trt_version() == (10, 0)

    # Simulate ORT with CUDA+TensorRT EP where pip preload fails and trt10_libs asset is missing -> uses system libs
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider"])
    monkeypatch.setattr(ort, "preload_dlls", lambda **_: (_ for _ in ()).throw(RuntimeError("no pip nvidia wheels")))

    loaded_paths: list[str] = []

    class _FakeNvinfer:
        def getInferLibVersion(self):
            return 100300  # Jetson JetPack 6 TensorRT 10.3.0

    def _fake_load_cdll(cands):
        loaded_paths.append(str(cands[0]))
        return object(), str(cands[0])

    sys_trt_dir = tmp_path / "sys_trt"
    sys_trt_dir.mkdir()
    for so in gpu_runtime.TRT_SONAMES:
        (sys_trt_dir / so).write_bytes(b"")

    monkeypatch.setattr(gpu_runtime, "_load_cdll_candidates", _fake_load_cdll)
    monkeypatch.setattr(gpu_runtime, "_JETSON_TRT_LIB_DIRS", (sys_trt_dir,))
    monkeypatch.setattr("g1_teleop.assets.asset_path", lambda _k: str(tmp_path / "missing_asset"))
    monkeypatch.setattr(gpu_runtime.ctypes, "CDLL", lambda p, mode=None: _FakeNvinfer() if "libnvinfer.so" in p else object())

    info = gpu_runtime.load_gpu_runtime("tensorrt")
    assert info["tensorrt"] == "10.3.0"
    assert len(loaded_paths) == 2

    # Reset to x86_64: TRT 10.3.0 must fail the 10.8 Blackwell floor, and pip preload failure must fail closed.
    monkeypatch.setattr(gpu_runtime, "_STATE", {})
    monkeypatch.setattr(gpu_runtime.platform, "machine", lambda: "x86_64")
    assert gpu_runtime._min_trt_version() == (10, 8)
    with pytest.raises(gpu_runtime.GpuRuntimeUnavailable, match="CUDA/cuDNN preload failed"):
        gpu_runtime.load_gpu_runtime("cuda")


def test_sonic_native_trt_fallback_and_strict_fp32(monkeypatch, tmp_path: Path):
    import types
    from g1_teleop.wbc_deploy.policies import gpu_runtime
    from g1_teleop.wbc_deploy.policies.sonic import _OrtInferSonic

    # 1. Fail closed chaining both ORT and native TRT errors when neither is usable
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(gpu_runtime, "_import_tensorrt_module", lambda: (_ for _ in ()).throw(
        gpu_runtime.GpuRuntimeUnavailable("no trt module")))
    enc_onnx = tmp_path / "enc.onnx"
    dec_onnx = tmp_path / "dec.onnx"
    enc_onnx.write_bytes(b"fake_enc")
    dec_onnx.write_bytes(b"fake_dec")
    with pytest.raises(gpu_runtime.GpuRuntimeUnavailable, match="native TensorRT unavailable: no trt module"):
        _OrtInferSonic(
            enc_onnx, dec_onnx, {"backend": "tensorrt", "warmup_runs": 1},
            encoder_width=16, decoder_width=12, token_dim=4, cache_subdir="test_trt_fail",
        )

    # 2. Mock native TensorRT 10.3 + libcudart: verify FP32 flags, engine caching, shape check, and execution
    monkeypatch.setattr(gpu_runtime, "_STATE", {})
    monkeypatch.setattr(gpu_runtime.platform, "machine", lambda: "aarch64")
    fake_mem: dict[int, bytearray] = {}
    next_ptr = [0x1000]
    cleared_flags: list[str] = []
    build_calls = [0]

    class _FakeCudaRt:
        def cudaGetDeviceCount(self, cnt_p):
            cnt_p._obj.value = 1
            return 0

        def cudaSetDevice(self, _dev):
            return 0

        def cudaDeviceGetAttribute(self, out_p, attr, _dev):
            out_p._obj.value = 8 if attr == 75 else 7  # sm_87 Orin
            return 0

        def cudaStreamCreate(self, st_p):
            st_p._obj.value = 0xCAFE
            return 0

        def cudaStreamSynchronize(self, _st):
            return 0

        def cudaStreamDestroy(self, _st):
            return 0

        def cudaMalloc(self, ptr_p, size):
            addr = next_ptr[0]
            next_ptr[0] += 0x1000
            fake_mem[addr] = bytearray(int(size))
            ptr_p._obj.value = addr
            return 0

        def cudaFree(self, ptr):
            val = getattr(ptr, "value", ptr)
            fake_mem.pop(val, None)
            return 0

        def cudaMemcpyAsync(self, dst, src, count, kind, _stream):
            d_addr = getattr(dst, "value", dst)
            s_addr = getattr(src, "value", src)
            n = int(count)
            if kind == gpu_runtime._CUDA_MEMCPY_H2D:
                raw = (gpu_runtime.ctypes.c_ubyte * n).from_address(s_addr)
                fake_mem[d_addr][:n] = bytes(raw)
            else:
                buf = (gpu_runtime.ctypes.c_ubyte * n).from_address(d_addr)
                buf[:] = fake_mem[s_addr][:n]
            return 0

        def cudaGetErrorString(self, rc):
            return f"err{rc}".encode()

    def _byref(obj):
        return types.SimpleNamespace(_obj=obj)

    class _FakeConfig:
        def set_memory_pool_limit(self, _pool, _lim):
            pass

        def clear_flag(self, fl):
            cleared_flags.append(str(fl))

    class _FakeBuilder:
        def __init__(self, _logger):
            pass

        def create_network(self, _flags):
            return object()

        def create_builder_config(self):
            return _FakeConfig()

        def build_serialized_network(self, _net, _cfg):
            build_calls[0] += 1
            return b"ENC" if build_calls[0] == 1 else b"DEC"

    class _FakeParser:
        num_errors = 0

        def __init__(self, _net, _logger):
            pass

        def parse_from_file(self, _path):
            return True

    class _FakeCtx:
        def __init__(self, kind: bytes):
            self.kind = kind
            self.addrs: dict[str, int] = {}

        def set_tensor_address(self, name: str, addr: int):
            self.addrs[name] = addr

        def execute_async_v3(self, _stream):
            in_arr = np.frombuffer(fake_mem[self.addrs["in"]], dtype=np.float32)
            out_n = 4 if self.kind == b"ENC" else 29
            out = np.full(out_n, float(in_arr.sum()) + (1.0 if self.kind == b"ENC" else 0.5), dtype=np.float32)
            fake_mem[self.addrs["out"]][:] = out.tobytes()
            return True

    class _FakeEngine:
        num_io_tensors = 2

        def __init__(self, raw: bytes):
            self.raw = raw

        def get_tensor_name(self, idx):
            return ("in", "out")[idx]

        def get_tensor_mode(self, name):
            return "INPUT" if name == "in" else "OUTPUT"

        def get_tensor_shape(self, name):
            if name == "in":
                return (1, 16) if self.raw == b"ENC" else (1, 12)
            return (1, 4) if self.raw == b"ENC" else (1, 29)

        def get_tensor_dtype(self, _name):
            return np.float32

        def create_execution_context(self):
            return _FakeCtx(self.raw)

    class _FakeRuntime:
        def __init__(self, _logger):
            pass

        def deserialize_cuda_engine(self, raw: bytes):
            return _FakeEngine(raw)

    fake_trt = types.SimpleNamespace(
        __version__="10.3.0",
        Logger=lambda _lvl: object(),
        Builder=_FakeBuilder,
        OnnxParser=_FakeParser,
        Runtime=_FakeRuntime,
        NetworkDefinitionCreationFlag=types.SimpleNamespace(EXPLICIT_BATCH=0),
        MemoryPoolType=types.SimpleNamespace(WORKSPACE=0),
        BuilderFlag=types.SimpleNamespace(FP16="FP16", INT8="INT8", TF32="TF32"),
        TensorIOMode=types.SimpleNamespace(INPUT="INPUT", OUTPUT="OUTPUT"),
        nptype=lambda dt: dt,
    )
    fake_trt.Logger.WARNING = 1

    monkeypatch.setattr(gpu_runtime, "_import_tensorrt_module", lambda: fake_trt)
    monkeypatch.setattr(gpu_runtime, "_find_cudart_library", lambda: _FakeCudaRt())
    monkeypatch.setattr(gpu_runtime.ctypes, "byref", _byref)
    monkeypatch.setattr("g1_teleop.wbc_deploy.policies.sonic.output_dir", lambda *parts: tmp_path.joinpath(*parts))

    runner = _OrtInferSonic(
        enc_onnx, dec_onnx, {"backend": "tensorrt", "warmup_runs": 2},
        encoder_width=16, decoder_width=12, token_dim=4, cache_subdir="fake_orin",
    )
    assert runner.runtime_info == {
        "backend": "tensorrt", "provider": "native_trt",
        "tensorrt": "10.3.0", "compute_capability": "sm_87", "device_id": 0,
    }
    assert build_calls[0] == 2
    assert set(cleared_flags) == {"FP16", "INT8", "TF32"}
    assert runner._trt_enc.engine_path.exists() and "trt10.3.0_sm_87_fp32.engine" in runner._trt_enc.engine_path.name

    out = runner(np.ones(16, dtype=np.float32), np.full(8, 2.0, dtype=np.float32))
    # encoder sums 16 -> token=4x17.0=68.0 + history 8x2.0=16.0 -> sum=84.0 + 0.5 = 84.5
    assert out.shape == (1, 29) and np.allclose(out, 84.5)

    # Re-create runner with populated cache: must reuse .engine files with 0 extra builds
    runner2 = _OrtInferSonic(
        enc_onnx, dec_onnx, {"backend": "tensorrt", "warmup_runs": 0},
        encoder_width=16, decoder_width=12, token_dim=4, cache_subdir="fake_orin",
    )
    assert build_calls[0] == 2
    runner.close()
    runner2.close()
    assert fake_mem == {}


def test_sonic_1s_preview_fills_all_10_slots_without_clamping():
    seen_enc: list[np.ndarray] = []

    def _rec(enc, _hist):
        seen_enc.append(enc.copy())
        return np.zeros((1, N_JOINTS), dtype=np.float32)

    pol = SonicPolicy(infer=_rec, preview_s=1.0)
    assert pol.effective_preview_s == 1.0
    st = _sample_state(np.random.default_rng(11))
    refs = [_sample_ref(k, float(k + 1) * 0.01) for k in range(60)]
    for rf in refs:
        pol.step(st, rf)

    # Last tick received refs[59]; 50 ticks earlier = refs[9], slots k=0..9 map to refs[9, 14, ..., 54] (all distinct).
    assert pol.last_tracked_reference is not None
    assert pol.last_tracked_reference.seq == 9
    q_slots = seen_enc[-1][4:294].reshape(10, 29)
    for k in range(10):
        expected = float(9 + 5 * k + 1) * 0.01
        assert np.allclose(q_slots[k], expected, atol=1e-6), f"slot {k}"


def test_controller_with_sonic_1s_preview_no_lag_fault_and_clean_stop():
    from g1_teleop.wbc_deploy.controller import G1Controller

    cfg = copy.deepcopy(load_config("wbc_controller"))
    cfg["pose_alignment"]["enabled"] = False
    cfg["startup"]["check_ramp_self_collision"] = False
    cfg["startup"]["ramp_to_stance_s"] = 0.06
    cfg["startup"]["ramp_stage1_min_s"] = 0.0
    cfg["startup"]["arm_adducted_threshold_rad"] = -10.0
    cfg["startup"]["hip_adducted_threshold_rad"] = -10.0
    cfg["startup"]["arm_yaw_twisted_threshold_rad"] = 10.0
    cfg["startup"]["gain_ramp_s"] = 0.02
    cfg["engage"]["clutch_s"] = 0.2
    cfg["shutdown"]["stance_hold_s"] = 0.2
    cfg["shutdown"]["gain_decay_s"] = 0.1
    cfg["shutdown"]["final_damping_s"] = 0.04

    pol = SonicPolicy(infer=_stub_zero, preview_s=1.0)
    ctrl = G1Controller(pol, stage="ground", control="policy", cfg=cfg, t_start_s=0.0)
    spec = ctrl.spec
    q_meas = spec.default_stance.copy()
    dq_meas = np.zeros(N_JOINTS, dtype=np.float64)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def mk_state(t_s: float) -> RobotState:
        return RobotState(
            t_rx_s=t_s, q=q_meas.copy(), dq=dq_meas.copy(), quat_wxyz=quat,
            gyro_body=np.zeros(3), mode_machine=5, buttons=frozenset(),
        )

    def mk_ref(seq: int, t_s: float) -> RobotReference:
        q_ref = spec.default_stance.copy()
        q_ref[0] += 0.1 * float(np.sin(0.5 * t_s))
        return RobotReference(
            seq=seq, t_capture_s=t_s, t_host_publish_s=t_s,
            root_pos_m=np.array([0.0, 0.0, 0.78]), root_quat_wxyz=quat,
            joint_pos_rad=q_ref, root_lin_vel_m_s=np.zeros(3),
            root_ang_vel_rad_s=np.zeros(3), joint_vel_rad_s=np.zeros(N_JOINTS),
            status="tracking", source="replay",
        )

    t = 0.0
    seq = 0
    engaged = False
    track_ticks = 0
    stop_sent = False
    for step_idx in range(1, 3000):
        t = step_idx * 0.002
        st = mk_state(t)
        cmd = ctrl.command_tick(st, t)
        if cmd is not None and cmd.phase not in ("SOFT_STOP", "DAMPING"):
            q_meas = cmd.q.copy()
        if step_idx % 10 == 0:
            seq += 1
            ctrl.policy_tick(st, mk_ref(seq, t), t)
            if ctrl.phase == "STANCE" and not engaged:
                ctrl.request_engage()
                engaged = True
            elif ctrl.phase == "TRACK":
                track_ticks += 1
                if track_ticks == 75 and not stop_sent:
                    ctrl.request_safe_stop(t)
                    stop_sent = True
        if ctrl.is_safe_stop_done(t):
            break

    assert ctrl.damping_reason == "safe_stop"
    assert ctrl.stats()["ref_invalid_ticks"] == {}
    ev_by_to = {e["to"]: e["t_s"] for e in ctrl.events if "to" in e}
    assert {"RAMP", "STANCE", "CLUTCH", "TRACK", "UNCLUTCH", "SOFT_STOP", "DAMPING"} <= set(ev_by_to)
    unclutch_stance_t = max(e["t_s"] for e in ctrl.events if e.get("from") == "UNCLUTCH" and e.get("to") == "STANCE")
    # Must hold STANCE for at least effective_preview_s (1.0 s) after UNCLUTCH completes before entering SOFT_STOP.
    assert ev_by_to["SOFT_STOP"] - unclutch_stance_t >= 1.0 - 1e-3


# ---- Mode 2 (SMPL) opt-in encoder tests -------------------------------------------------------------------------------

def _sample_smpl_ref(seq: int, val: float, yaw_rad: float = 0.0) -> "SmplReference":
    from g1_teleop.contracts.smpl import N_SMPL_JOINTS, N_SMPL_WRISTS, SmplReference

    jl = np.full((N_SMPL_JOINTS, 3), val, dtype=np.float64)
    jl[0] = 0.0
    q = Rotation.from_euler("z", yaw_rad).as_quat()
    return SmplReference(
        seq=seq,
        t_capture_s=0.02 * seq,
        t_host_publish_s=0.02 * seq,
        root_pos_m=np.array([0.0, 0.0, 0.9], dtype=np.float64),
        root_quat_wxyz=np.array([q[3], q[0], q[1], q[2]], dtype=np.float64),
        joints_local_m=jl,
        wrist_q6_rad=np.full(N_SMPL_WRISTS, 0.25 * val, dtype=np.float64),
        status="tracking",
        source="synthetic",
    )


def test_sonic_smpl_mode_v11_and_lowlat_layouts():
    seen_v11: list[np.ndarray] = []
    seen_ll: list[np.ndarray] = []

    def _rec_v11(enc, _hist):
        seen_v11.append(enc.copy())
        return np.zeros((1, N_JOINTS), dtype=np.float32)

    def _rec_ll(enc, _hist):
        seen_ll.append(enc.copy())
        return np.zeros((1, N_JOINTS), dtype=np.float32)

    rng = np.random.default_rng(77)
    st = _sample_state(rng)

    # sonic_v11 Mode 2: encoder_width=1751, 10 frames step1 (preview_s=0.18 -> 9 ticks)
    pol_v11 = SonicPolicy(
        cfg=load_config("wbc_sonic"),
        encoder_mode="smpl",
        smpl_pelvis_pitch_offset_deg=0.0,
        infer=_rec_v11,
    )
    assert pol_v11.encoder_mode == "smpl"
    assert pol_v11.smpl_window_len == 10
    assert pol_v11.preview_s == pytest.approx(0.18)
    for k in range(12):
        pol_v11.step(st, _sample_smpl_ref(k, 0.01 * (k + 1)))
    enc = seen_v11[-1]
    assert enc.shape == (1751,)
    assert np.allclose(enc[:4], [2.0, 0.0, 0.0, 0.0])
    assert np.allclose(enc[4:911], 0.0)
    jl_slots = enc[911:1631].reshape(10, 24, 3)
    # Last received k=11 -> buffer holds k=2..11 -> slot 0 is k=2 (0.03), slot 9 is k=11 (0.12)
    assert pol_v11.last_tracked_smpl_reference is not None
    assert pol_v11.last_tracked_smpl_reference.seq == 2
    assert np.allclose(jl_slots[0, 1:], 0.03, atol=1e-6)
    assert np.allclose(jl_slots[9, 1:], 0.12, atol=1e-6)
    wr_slots = enc[1691:1751].reshape(10, 6)
    assert np.allclose(wr_slots[0], 0.25 * 0.03, atol=1e-6)
    assert np.allclose(wr_slots[9], 0.25 * 0.12, atol=1e-6)

    # sonic_lowlat Mode 2: encoder_width=1247, 4 frames step1 (preview_s=0.06 -> 3 ticks)
    pol_ll = SonicPolicy(
        cfg=load_config("wbc_sonic_lowlat"),
        encoder_mode="smpl",
        smpl_pelvis_pitch_offset_deg=0.0,
        infer=_rec_ll,
    )
    assert pol_ll.smpl_window_len == 4
    assert pol_ll.preview_s == pytest.approx(0.06)
    for k in range(6):
        pol_ll.step(st, _sample_smpl_ref(k, 0.02 * (k + 1)))
    enc_ll = seen_ll[-1]
    assert enc_ll.shape == (1247,)
    assert np.allclose(enc_ll[:4], [2.0, 0.0, 0.0, 0.0])
    assert np.allclose(enc_ll[4:911], 0.0)
    jl_ll = enc_ll[911:1199].reshape(4, 24, 3)
    assert pol_ll.last_tracked_smpl_reference is not None
    assert pol_ll.last_tracked_smpl_reference.seq == 2
    assert np.allclose(jl_ll[0, 1:], 0.06, atol=1e-6)
    assert np.allclose(jl_ll[3, 1:], 0.12, atol=1e-6)

    # Mode mismatch must raise TypeError cleanly
    with pytest.raises(TypeError):
        pol_v11.step(st, _sample_ref(0, 0.0))
    pol_g1 = SonicPolicy(cfg=load_config("wbc_sonic"), encoder_mode="g1", infer=_stub_zero)
    with pytest.raises(TypeError):
        pol_g1.step(st, _sample_smpl_ref(0, 0.0))


def test_sonic_smpl_mode_failure_atomicity():
    rng = np.random.default_rng(19)
    fail = [False]

    def _flaky(_enc, _hist):
        if fail[0]:
            return np.full((1, N_JOINTS), np.nan, dtype=np.float32)
        return np.full((1, N_JOINTS), 0.1, dtype=np.float32)

    pol = SonicPolicy(cfg=load_config("wbc_sonic_lowlat"), encoder_mode="smpl", infer=_flaky)
    st = _sample_state(rng)
    pol.step(st, _sample_smpl_ref(0, 0.01))
    buf_len = len(pol._smpl_ref_buf)
    hist_len = len(pol._history)
    last_act = pol.last_action.copy()

    fail[0] = True
    with pytest.raises(ValueError, match="non-finite"):
        pol.step(st, _sample_smpl_ref(1, 0.02))
    assert pol.n_steps == 1
    assert len(pol._smpl_ref_buf) == buf_len
    assert len(pol._history) == hist_len
    assert np.array_equal(pol.last_action, last_act)


def test_sonic_smpl_pelvis_pitch_offset_world_invariance_and_config():
    from g1_teleop.contracts.smpl import N_SMPL_JOINTS, N_SMPL_WRISTS, SmplReference

    cfg_v11 = load_config("wbc_sonic")
    cfg_ll = load_config("wbc_sonic_lowlat")
    cfg_no_off = copy.deepcopy(cfg_v11)
    cfg_no_off["policy"].pop("smpl_pelvis_pitch_offset_deg", None)

    # Config defaults & describe()
    p_v11 = SonicPolicy(cfg=cfg_v11, encoder_mode="smpl", infer=_stub_zero)
    p_ll = SonicPolicy(cfg=cfg_ll, encoder_mode="smpl", infer=_stub_zero)
    p_zero = SonicPolicy(cfg=cfg_no_off, encoder_mode="smpl", infer=_stub_zero)
    p_g1 = SonicPolicy(cfg=cfg_v11, encoder_mode="g1", infer=_stub_zero)
    assert p_v11.smpl_pelvis_pitch_offset_deg == pytest.approx(12.0)
    assert p_ll.smpl_pelvis_pitch_offset_deg == pytest.approx(5.0)
    assert p_zero.smpl_pelvis_pitch_offset_deg == pytest.approx(0.0)
    assert p_v11.describe()["smpl_pelvis_pitch_offset_deg"] == pytest.approx(12.0)
    assert p_g1.describe()["smpl_pelvis_pitch_offset_deg"] == pytest.approx(0.0)

    # Fail-closed validation
    for bad in (float("nan"), float("inf"), 31.0, -35.0):
        with pytest.raises(ValueError, match="smpl_pelvis_pitch_offset_deg"):
            SonicPolicy(cfg=cfg_v11, encoder_mode="smpl", smpl_pelvis_pitch_offset_deg=bad, infer=_stub_zero)

    # World-space geometry invariance: R_enc @ p_local_enc == R_anchor.T @ R_ref @ p_local_orig
    rng = np.random.default_rng(2026)
    st = _sample_state(rng)
    jl = rng.uniform(-0.8, 0.8, size=(N_SMPL_JOINTS, 3))
    jl[0] = 0.0
    r_ref = Rotation.from_euler("ZYX", [1.23, -0.18, 0.09])
    q_xyzw = r_ref.as_quat()
    ref_in = SmplReference(
        seq=5, t_capture_s=0.1, t_host_publish_s=0.1,
        root_pos_m=np.array([0.2, -0.3, 0.93], dtype=np.float64),
        root_quat_wxyz=np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64),
        joints_local_m=jl.copy(),
        wrist_q6_rad=rng.uniform(-0.2, 0.2, size=N_SMPL_WRISTS),
        status="tracking", source="synthetic",
    )

    def _capture_enc(cfg, off_deg: float) -> np.ndarray:
        seen: list[np.ndarray] = []
        pol = SonicPolicy(
            cfg=cfg, encoder_mode="smpl", preview_s=0.0, smpl_pelvis_pitch_offset_deg=off_deg,
            infer=lambda enc, _h: (seen.append(enc.copy()), np.zeros((1, N_JOINTS), dtype=np.float32))[1],
        )
        pol.step(st, ref_in)
        assert np.array_equal(pol.last_tracked_smpl_reference.joints_local_m, jl)
        return seen[-1]

    for cfg_cur, j_off, o_off, off_deg in ((cfg_v11, 911, 1631, 12.0), (cfg_ll, 911, 1199, 5.0)):
        e0 = _capture_enc(cfg_cur, 0.0)
        e1 = _capture_enc(cfg_cur, off_deg)
        jl0 = e0[j_off : j_off + N_SMPL_JOINTS * 3].reshape(N_SMPL_JOINTS, 3)
        jl1 = e1[j_off : j_off + N_SMPL_JOINTS * 3].reshape(N_SMPL_JOINTS, 3)
        assert np.allclose(jl1[0], 0.0, atol=1e-7)
        assert not np.allclose(jl0[1:], jl1[1:], atol=1e-3)

        def _mat_from_rot6(r6: np.ndarray) -> np.ndarray:
            c0 = r6.reshape(3, 2)[:, 0]
            c1 = r6.reshape(3, 2)[:, 1]
            return np.column_stack([c0, c1, np.cross(c0, c1)])

        R0 = _mat_from_rot6(e0[o_off : o_off + 6])
        R1 = _mat_from_rot6(e1[o_off : o_off + 6])
        # Anchor-frame (and therefore world-frame) joint positions must be identical
        assert np.allclose(jl0 @ R0.T, jl1 @ R1.T, atol=1e-5)

    # Mode 0 ('g1') must be bit-for-bit unaffected by smpl_pelvis_pitch_offset_deg
    g1_seen: list[np.ndarray] = []
    for off in (0.0, 12.0):
        pol_g = SonicPolicy(
            cfg=cfg_v11, encoder_mode="g1", preview_s=0.0, smpl_pelvis_pitch_offset_deg=off,
            infer=lambda enc, _h: (g1_seen.append(enc.copy()), np.zeros((1, N_JOINTS), dtype=np.float32))[1],
        )
        pol_g.step(st, _sample_ref(1, 0.05))
    assert np.array_equal(g1_seen[0], g1_seen[1])


def test_sonic_smpl_pelvis_pitch_offset_improves_mujoco_standing():
    import mujoco
    from g1_teleop.wbc_deploy.smpl_reference import load_smpl_stance

    require_asset("sonic_v11_encoder")
    require_asset("sonic_v11_decoder")
    try:
        stance = load_smpl_stance()
    except AssetMissing as exc:
        pytest.skip(str(exc))

    cfg = load_config("wbc_sonic")
    spec = load_robot_spec(cfg["robot_config"])
    xml, _ = prepare_sim_assets(cfg)
    init_pos = list(cfg["sim"]["initial_root_pos_m"])
    init_q = initial_joints(cfg, spec)

    def _mean_torso_pitch_deg(off_deg: float | None) -> float:
        pol = SonicPolicy(cfg=cfg, encoder_mode="smpl", preview_s=0.0, smpl_pelvis_pitch_offset_deg=off_deg)
        plant = TwistPlant(xml, cfg, spec, variant="wrist_implicit_damping")
        plant.reset(root_pos=init_pos, root_quat_wxyz=[1.0, 0.0, 0.0, 0.0], q29=init_q)
        tor_id = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        pitches = []
        for k in range(150):  # 3.0 s
            st = plant.read_state(k * 0.02)
            tgt = pol.step(st, stance)
            plant.step_pd(tgt, pol.kp, pol.kd, 20)
            if k >= 100:
                R_tor = plant.data.xmat[tor_id].reshape(3, 3)
                pitches.append(float(Rotation.from_matrix(R_tor).as_euler("xyz", degrees=True)[1]))
        assert plant.non_foot_floor_contact() is None
        return float(np.mean(pitches))

    tor_base = _mean_torso_pitch_deg(0.0)
    tor_cfg = _mean_torso_pitch_deg(None)  # uses wbc_sonic.json default (+12.0 deg)
    assert tor_base < -8.0
    assert tor_cfg > tor_base + 4.0
    assert abs(tor_cfg) < 6.5


