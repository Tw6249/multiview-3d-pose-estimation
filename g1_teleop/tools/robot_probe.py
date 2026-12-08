"""Read-only G1 robot DDS probe and hardware binding CLI (Python 3.10+ compatible).

NEVER opens a LowCmd_ publisher (read_only=True on UnitreeSdk2Transport). Subscribes to rt/lowstate, verifies HG
wire CRC, checks MotionSwitcherClient active mode, diagnoses startup pose / speed / ramp self-collision readiness,
and optionally binds serial_number + mode_machine + firmware_version into g1_teleop/configs/real_robot.json.

Usage:
  G1T_HARDWARE=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.robot_probe \
      --target robot --duration-s 2.0 --out outputs/g1_robot/real_robot_probe.json
  G1T_HARDWARE=1 outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.robot_probe \
      --target robot --duration-s 3.0 --write-binding \
      --serial-number "<SN>" --independent-stop "<HARDWARE_ESTOP_NOTE>"
  # DDS simulator loopback target (domain 1, lo):
  outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.robot_probe --target sim --duration-s 2.0
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
from pathlib import Path

from ..config import CONFIG_DIR, REPO_ROOT, load_config
from ..contracts.robot_spec import load_robot_spec
from ..runtime.robot_process import require_hardware_env, run_probe, write_robot_binding
from ..wbc_deploy.unitree_transport import UnitreeSdk2Transport, resolve_dds_endpoint


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m g1_teleop.tools.robot_probe",
                                 description="Read-only G1 LowState DDS probe & binding helper (never sends LowCmd)")
    ap.add_argument("--target", choices=("robot", "onboard", "sim"), default="robot")
    ap.add_argument("--domain-id", type=int, default=None)
    ap.add_argument("--iface", default=None)
    ap.add_argument("--dds-address", default=None)
    ap.add_argument("--no-verify-net", action="store_true")
    ap.add_argument("--duration-s", type=float, default=2.0)
    ap.add_argument("--no-collision-check", action="store_true",
                    help="skip MuJoCo two-stage ramp self-collision precheck")
    ap.add_argument("--out", default=None, help="write JSON probe report to PATH")
    ap.add_argument("--write-binding", action="store_true",
                    help="write mode_machine, firmware_version, serial_number into configs/real_robot.json")
    ap.add_argument("--serial-number", default=None)
    ap.add_argument("--independent-stop", default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        require_hardware_env(args.target)
    except PermissionError as exc:
        print(f"ERROR: {exc}")
        return 2

    real_cfg = load_config("real_robot")
    ctrl_cfg = load_config("wbc_controller")
    spec = load_robot_spec(ctrl_cfg.get("robot_spec", "robot_g1_29dof"))
    endpoint = resolve_dds_endpoint(
        real_cfg,
        args.target,
        domain_id=args.domain_id,
        interface=args.iface,
        address=args.dds_address,
        verify_network=False if args.no_verify_net else None,
    )

    transport = UnitreeSdk2Transport(
        endpoint,
        button_bits=ctrl_cfg["remote"]["button_bits"],
        read_only=True,
    )
    try:
        report = run_probe(
            transport,
            spec=spec,
            ctrl_cfg=ctrl_cfg,
            duration_s=float(args.duration_s),
            check_collision=not bool(args.no_collision_check),
        )
    finally:
        transport.close()

    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = REPO_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.write_binding:
        min_frames = int(real_cfg.get("runner", {}).get("min_probe_frames", 100))
        binding = write_robot_binding(
            CONFIG_DIR / "real_robot.json",
            report,
            serial_number=args.serial_number,
            independent_stop=args.independent_stop,
            min_frames=min_frames,
        )
        report["binding_written"] = binding

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("lowstate_received", 0) > 0 and report.get("lowstate_crc_bad", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
