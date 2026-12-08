"""Tests for g1_teleop.tools.single_terminal (all-in-one single-terminal console & mode command builder)."""
from __future__ import annotations

from pathlib import Path

import pytest

from g1_teleop.tools.single_terminal import (
    ROBOT_GPU_PY,
    ROBOT_PY,
    ConsoleConfig,
    build_step_command,
    config_from_args,
    execute_step,
    list_manifest_segments,
    main,
    select_python_for_step,
)


def test_build_step_commands_for_all_modes(tmp_path: Path):
    cfg = ConsoleConfig()

    # 1) probe
    cmd_p, out_p, log_p = build_step_command("probe", cfg, ts="t0", out_dir=tmp_path)
    assert Path(cmd_p[0]) == ROBOT_PY and "g1_teleop.tools.robot_probe" in cmd_p
    assert out_p == tmp_path / "single_probe_t0.json" and log_p is None

    # 2) dry_run (debug mode with TensorRT + managed replay, 5s timed default)
    cmd_d, out_d, log_d = build_step_command("dry_run", cfg, ts="t0", out_dir=tmp_path)
    assert Path(cmd_d[0]) == ROBOT_GPU_PY
    assert "--stage" in cmd_d and cmd_d[cmd_d.index("--stage") + 1] == "dry_run"
    assert "--replay-segment" in cmd_d and "run12_seg2_09" in cmd_d
    assert "--duration-s" in cmd_d and cmd_d[cmd_d.index("--duration-s") + 1] == "5"
    assert out_d == tmp_path / "single_dry_run_t0_stats.json" and log_d == tmp_path / "single_dry_run_t0_log.jsonl"

    # 3) limp (zero_gain + release-mode, --bus none)
    cmd_l, _, _ = build_step_command("limp", cfg, ts="t0", out_dir=tmp_path)
    assert Path(cmd_l[0]) == ROBOT_PY
    assert "--stage" in cmd_l and cmd_l[cmd_l.index("--stage") + 1] == "zero_gain"
    assert "--release-mode" in cmd_l and "--bus" in cmd_l and cmd_l[cmd_l.index("--bus") + 1] == "none"

    # 4) hang (pd_reference, release-mode only when requested)
    cmd_h, _, _ = build_step_command("hang", cfg, ts="t0", out_dir=tmp_path)
    assert Path(cmd_h[0]) == ROBOT_PY and "--release-mode" not in cmd_h
    assert cmd_h[cmd_h.index("--stage") + 1] == "hang"
    assert cmd_h[cmd_h.index("--control") + 1] == "pd_reference"
    assert "--replay-segment" in cmd_h

    cfg_h_rel = ConsoleConfig(hang_release_mode=True, ref_source="none")
    cmd_h2, _, _ = build_step_command("hang", cfg_h_rel, ts="t0", out_dir=tmp_path)
    assert "--release-mode" in cmd_h2 and cmd_h2[cmd_h2.index("--bus") + 1] == "none"

    # 5) ground (SONIC TensorRT + --stance-arm-handoff-s 0.8 + managed replay)
    cmd_g, _, _ = build_step_command("ground", cfg, ts="t0", out_dir=tmp_path)
    assert Path(cmd_g[0]) == ROBOT_GPU_PY
    assert cmd_g[cmd_g.index("--stage") + 1] == "ground"
    assert "--policy-backend" in cmd_g and cmd_g[cmd_g.index("--policy-backend") + 1] == "tensorrt"
    assert "--stance-arm-handoff-s" in cmd_g and cmd_g[cmd_g.index("--stance-arm-handoff-s") + 1] == "0.8"
    assert "--no-alignment" in cmd_g and "--release-mode" not in cmd_g

    # Non-SONIC policy uses CPU ROBOT_PY cleanly
    cfg_yh = ConsoleConfig(policy="yahmp", preview_s=None, policy_backend=None)
    assert select_python_for_step("ground", cfg_yh) == ROBOT_PY


def test_hardware_gate_and_print_cmd_cli(monkeypatch, capsys, tmp_path: Path):
    monkeypatch.delenv("G1T_HARDWARE", raising=False)
    assert execute_step("probe", ConsoleConfig(target="robot"), print_only=False) == 2

    rc = main(["--mode", "ground", "--print-cmd", "--replay-mode", "slerp50", "--ref-mode", "off"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "G1T_HARDWARE=1" in out and "--replay-mode slerp50" in out and "--ref-mode off" in out

    assert main(["--mode", "menu", "--print-cmd"]) == 2
    assert list_manifest_segments(tmp_path / "missing.json") == []
    with pytest.raises(ValueError, match="at most one"):
        from g1_teleop.tools.single_terminal import build_parser
        config_from_args(build_parser().parse_args(["--no-replay", "--external-bus"]))
