"""Option A bridge CLI: stream 21-DoF Roban S17 references to `lejulab_platform` (`heft_pico`).

Supports TWO transport topologies:

1) **Wi-Fi / LAN UDP -> Onboard Local-DDS Relay (RECOMMENDED for Wi-Fi-only Roban)**:
   Keeps Roban's stock `/etc/cyclonedds/cyclonedds_shm.xml` untouched (preserving internal `lan1`
   `192.168.26.1` + iceoryx SHM and preventing domain-0 cross-talk between multiple Roban units
   on the same Wi-Fi subnet). Runs in EITHER Py3.11 or Py3.10 on the workstation (no local
   `cyclonedds` needed):

   # On Roban (one-time copy of scripts/roban_wifi_relay.py -> ~/roban_wifi_relay.py):
   python3 ~/roban_wifi_relay.py --port 28766

   # On Workstation — Option 1a (single-process live multi-camera vision -> Roban over Wi-Fi):
   G1T_HARDWARE=1 outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.run_vision \\
       --source live --route roban --backend 3A --bus udp://192.168.50.211:28766

   # On Workstation — Option 1b (pre-camera link test using neutral stand CSV over Wi-Fi):
   outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.run_roban_heft_bridge \\
       --stand-test --udp-to 192.168.50.211:28766 [--loop]

   # On Workstation — Option 1c (forward local shm bus -> Roban over Wi-Fi):
   outputs/local_cpu/runtime/bin/python -m g1_teleop.tools.run_roban_heft_bridge \\
       --udp-to 192.168.50.211:28766 --rate-hz 50

2) **Direct CycloneDDS (`outputs/g1_robot/runtime/bin/python`, Py3.10 with `cyclonedds==0.10.2`)**:
   # Live shm (or `--bus udp://0.0.0.0:28766`) -> local/LAN CycloneDDS:
   outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.run_roban_heft_bridge \\
       --iface <eth_nic> --domain-id 0 --rate-hz 50
   # Monitor incoming `/rt/pico/heft_reference` DDS packets:
   outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.run_roban_heft_bridge \\
       --monitor --iface <eth_nic> --domain-id 0
   # Local end-to-end CycloneDDS loopback + MuJoCo closed-loop verification (SIMULATION ONLY):
   outputs/g1_robot/runtime/bin/python -m g1_teleop.tools.run_roban_heft_bridge --sim-verify

Safety & Contract
-----------------
- Publishes `leju::msgs::HeftReference` on `/rt/pico/heft_reference` (`schema_version=1`, `robot_version="roban_s17"`),
  HEFT joint order with `waist_yaw_joint` sign `-1.0`.
- Stale (`age > max_age_ms`), calibrating, lost, or non-finite inputs ALWAYS emit `valid=False` / non-trackable stop
  frames with zero velocities, so `leju-rl-controller`'s `LiveHeftReferenceProvider` holds safely and falls back to `amp`.
- Clean Ctrl-C / SIGTERM emits explicit stop frames before exiting.
- Real-robot execution relies on the onboard `lejulab_platform` stack (`leju-hardware` + `leju-rl-controller` +
  independent joystick/hardware e-stop) and must be verified on a gantry first.
"""
from __future__ import annotations

import argparse
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np

from ..assets import asset_path
from ..bus.endpoint import open_reference_subscriber
from ..bus.heft_dds import (
    HEFT_REFERENCE_TOPIC,
    ROBAN_S17_ROBOT_VERSION,
    HeftDdsPublisher,
    HeftDdsSubscriber,
    HeftReferenceTranslator,
)
from ..bus.shm_seqlock import load_bus_config
from ..bus.udp_bus import DEFAULT_ROBAN_UDP_PORT, UdpReferencePublisher
from ..contracts.conventions import host_now_s, tilt_rad_from_quat_wxyz
from ..contracts.messages import RobotReference
from ..contracts.roban import N_ROBAN_JOINTS
from ..retargeting.heft_csv import load_heft_deploy_references


def _parse_host_port(spec: str, default_port: int) -> tuple[str, int]:
    raw = str(spec).strip()
    if raw.lower().startswith("udp://"):
        raw = raw[6:].split("/", 1)[0].split("?", 1)[0]
    if ":" in raw:
        host, port_s = raw.rsplit(":", 1)
        host = host.strip("[] ")
        if not host or not port_s.isdigit():
            raise ValueError(f"Invalid --udp-to endpoint {spec!r}; expected HOST[:PORT]")
        port = int(port_s)
    else:
        host = raw.strip("[] ")
        port = int(default_port)
    if not host or not (1 <= port <= 65535):
        raise ValueError(f"Invalid --udp-to endpoint {spec!r}; expected HOST[:PORT]")
    return host, port


def _make_hold_reference(
    last_ref: RobotReference | None,
    *,
    seq: int,
    status: str = "no_valid_reference",
    source: str = "replay",
) -> RobotReference:
    pos = np.array([0.0, 0.0, 0.75], dtype=np.float64) if last_ref is None else np.asarray(last_ref.root_pos_m, dtype=np.float64).copy()
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) if last_ref is None else np.asarray(last_ref.root_quat_wxyz, dtype=np.float64).copy()
    q = np.zeros(N_ROBAN_JOINTS, dtype=np.float64) if last_ref is None else np.asarray(last_ref.joint_pos_rad, dtype=np.float64).copy()
    return RobotReference(
        seq=int(seq),
        t_capture_s=time.time(),
        t_host_publish_s=host_now_s(),
        root_pos_m=pos,
        root_quat_wxyz=quat,
        joint_pos_rad=q,
        root_lin_vel_m_s=np.zeros(3, dtype=np.float64),
        root_ang_vel_rad_s=np.zeros(3, dtype=np.float64),
        joint_vel_rad_s=np.zeros(N_ROBAN_JOINTS, dtype=np.float64),
        status=status,
        source=source,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m g1_teleop.tools.run_roban_heft_bridge",
        description="Option A bridge: g1_teleop Roban S17 21-DoF -> lejulab_platform /rt/pico/heft_reference (CycloneDDS or Wi-Fi UDP)",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--monitor", action="store_true", help="subscribe and print incoming HeftReference DDS frames")
    mode.add_argument("--replay-csv", default=None, metavar="CSV", help="stream a 49-col HEFT CSV over CycloneDDS or --udp-to")
    mode.add_argument(
        "--stand-test",
        action="store_true",
        help="stream the pinned Roban S17 neutral standing CSV (heft_roban_s17_stand_csv) for link testing",
    )
    mode.add_argument(
        "--sim-verify",
        action="store_true",
        help="run local CycloneDDS loopback -> HeftPolicy -> MuJoCo RobanPhysicsPlant verification (SIMULATION ONLY)",
    )

    ap.add_argument(
        "--bus",
        default="default",
        help="input bus spec carrying payload 'roban_s17': shm bus name or 'udp://0.0.0.0:28766' (default: configs/bus.json roban_bus_name)",
    )
    ap.add_argument(
        "--udp-to",
        default=None,
        metavar="HOST[:PORT]",
        help=f"send 21-DoF Roban references over Wi-Fi/LAN UDP to onboard scripts/roban_wifi_relay.py "
             f"(default port {DEFAULT_ROBAN_UDP_PORT}; no local CycloneDDS required)",
    )
    ap.add_argument(
        "--udp-bus-name",
        default=None,
        help="logical bus_id tag for --udp-to datagrams (default: configs/bus.json roban_bus_name)",
    )
    ap.add_argument("--topic", default=HEFT_REFERENCE_TOPIC, help=f"CycloneDDS topic (default: {HEFT_REFERENCE_TOPIC})")
    ap.add_argument("--domain-id", type=int, default=0, help="CycloneDDS domain ID (default: 0, matching lejulab)")
    ap.add_argument("--iface", default=None, help="bind CycloneDDS to a specific NIC name or IP (sets CYCLONEDDS_URI)")
    ap.add_argument("--robot-version", default=ROBAN_S17_ROBOT_VERSION, help=f"IDL robot_version (default: {ROBAN_S17_ROBOT_VERSION})")
    ap.add_argument("--rate-hz", type=float, default=50.0, help="publish/replay cadence in Hz (default: 50.0)")
    ap.add_argument("--max-age-ms", type=float, default=100.0, help="reference staleness limit in ms (default: 100.0)")
    ap.add_argument("--duration-s", type=float, default=None, help="optional max run duration in seconds")
    ap.add_argument("--loop", action="store_true", help="CSV replay: loop continuously until Ctrl-C or --duration-s")
    ap.add_argument("--print-hz", type=float, default=2.0, help="status print frequency in Hz (default: 2.0)")
    return ap


def _install_stop_handler() -> list[bool]:
    stop = [False]

    def _on_sig(_signum, _frame):
        stop[0] = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)
    return stop


def _send_shutdown_invalid(pub: HeftDdsPublisher, tr: HeftReferenceTranslator, n: int = 3) -> None:
    for _ in range(n):
        try:
            pub.write(tr.make_invalid_frame(reason="shutdown"))
            time.sleep(0.01)
        except Exception:
            break


def _send_udp_shutdown_hold(pub: UdpReferencePublisher, last_ref: RobotReference | None, seq_start: int, n: int = 3) -> None:
    for i in range(n):
        try:
            pub.publish(_make_hold_reference(last_ref, seq=seq_start + i + 1, status="no_valid_reference"))
            time.sleep(0.01)
        except Exception:
            break


def _run_udp_live_forward(args) -> int:
    bus_cfg = load_bus_config()
    roban_bus_name = bus_cfg["roban_bus_name"]
    in_spec = roban_bus_name if args.bus in (None, "", "default") else str(args.bus)
    default_udp_port = int((bus_cfg.get("udp") or {}).get("roban_udp_port", DEFAULT_ROBAN_UDP_PORT))
    host, port = _parse_host_port(args.udp_to, default_udp_port)
    udp_bus_name = args.udp_bus_name or roban_bus_name

    rate_hz = float(args.rate_hz)
    if not (math.isfinite(rate_hz) and rate_hz > 0.0):
        raise ValueError(f"--rate-hz must be positive finite, got {rate_hz}")
    dt = 1.0 / rate_hz
    max_age_s = float(args.max_age_ms) * 1e-3
    print_period = (1.0 / float(args.print_hz)) if float(args.print_hz) > 0.0 else math.inf

    sub = open_reference_subscriber(in_spec, default_name=roban_bus_name, payload="roban_s17")
    if sub is None:
        raise ValueError(f"cannot run live forward with --bus {args.bus!r}")
    pub = UdpReferencePublisher(udp_bus_name, host=host, port=port, payload="roban_s17")
    stop = _install_stop_handler()

    print(
        f"[roban_heft_bridge] LIVE UDP FORWARD in={in_spec} -> udp://{host}:{port}/{udp_bus_name} "
        f"(payload=roban_s17, 552 B) rate={rate_hz:.1f}Hz max_age={args.max_age_ms:.0f}ms",
        flush=True,
    )

    t0 = time.monotonic()
    next_tick = t0
    last_print = t0
    last_valid_ref: RobotReference | None = None
    seq = 0
    n_valid = 0
    n_hold = 0
    reason = "no_reference"
    try:
        while not stop[0]:
            now_mono = time.monotonic()
            if args.duration_s is not None and (now_mono - t0) >= float(args.duration_s):
                break
            ref = sub.latest()
            now_h = host_now_s()
            seq += 1
            out_ref: RobotReference
            if ref is None:
                reason = "no_reference"
                out_ref = _make_hold_reference(last_valid_ref, seq=seq, status="no_valid_reference")
                n_hold += 1
            elif ref.status == "calibrating":
                reason = "calibrating"
                out_ref = _make_hold_reference(last_valid_ref, seq=seq, status="calibrating", source=ref.source)
                n_hold += 1
            elif not math.isfinite(float(ref.t_host_publish_s)):
                reason = "unstamped"
                out_ref = _make_hold_reference(last_valid_ref, seq=seq, status="no_valid_reference", source=ref.source)
                n_hold += 1
            else:
                age = now_h - float(ref.t_host_publish_s)
                if age > max_age_s:
                    reason = f"stale({age * 1e3:.0f}ms)"
                    out_ref = _make_hold_reference(last_valid_ref, seq=seq, status="no_valid_reference", source=ref.source)
                    n_hold += 1
                elif age < -0.005:
                    reason = f"future({age * 1e3:.0f}ms)"
                    out_ref = _make_hold_reference(last_valid_ref, seq=seq, status="no_valid_reference", source=ref.source)
                    n_hold += 1
                elif not ref.is_trackable:
                    reason = f"status:{ref.status}"
                    out_ref = _make_hold_reference(last_valid_ref, seq=seq, status="no_valid_reference", source=ref.source)
                    n_hold += 1
                else:
                    reason = "ok"
                    last_valid_ref = ref
                    out_ref = ref
                    n_valid += 1

            pub.publish(out_ref, t_host_s=now_h)

            if (now_mono - last_print) >= print_period:
                age_ms = (now_h - float(ref.t_host_publish_s)) * 1e3 if (ref is not None and math.isfinite(ref.t_host_publish_s)) else math.nan
                print(
                    f"[udp-bridge] tx={pub.stats()['packets_sent']} reason={reason} in_age={age_ms:5.1f}ms "
                    f"z={out_ref.root_pos_m[2]:.3f}m waist_sdk={math.degrees(out_ref.joint_pos_rad[12]):+5.1f}deg "
                    f"(ok={n_valid} hold={n_hold})",
                    flush=True,
                )
                last_print = now_mono

            next_tick += dt
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            elif sleep_s < -5.0 * dt:
                next_tick = time.monotonic()
    finally:
        _send_udp_shutdown_hold(pub, last_valid_ref, seq)
        pub.close()
        sub.close()
    print(f"[roban_heft_bridge] UDP forward stopped cleanly: sent={pub.stats()['packets_sent']} ok={n_valid} hold={n_hold}", flush=True)
    return 0


def _run_udp_csv_replay(args) -> int:
    bus_cfg = load_bus_config()
    roban_bus_name = bus_cfg["roban_bus_name"]
    default_udp_port = int((bus_cfg.get("udp") or {}).get("roban_udp_port", DEFAULT_ROBAN_UDP_PORT))
    host, port = _parse_host_port(args.udp_to, default_udp_port)
    udp_bus_name = args.udp_bus_name or roban_bus_name

    csv_path = Path(asset_path("heft_roban_s17_stand_csv")) if args.stand_test else Path(args.replay_csv)
    refs = load_heft_deploy_references(csv_path, dt_s=1.0 / float(args.rate_hz))
    if not refs:
        raise ValueError(f"empty HEFT CSV: {csv_path}")

    dt = 1.0 / float(args.rate_hz)
    print_period = (1.0 / float(args.print_hz)) if float(args.print_hz) > 0.0 else math.inf
    pub = UdpReferencePublisher(udp_bus_name, host=host, port=port, payload="roban_s17")
    stop = _install_stop_handler()

    print(
        f"[roban_heft_bridge] UDP CSV REPLAY {csv_path.name} ({len(refs)} frames, loop={args.loop}) -> "
        f"udp://{host}:{port}/{udp_bus_name} (payload=roban_s17, 552 B) rate={args.rate_hz:.1f}Hz",
        flush=True,
    )

    t0 = time.monotonic()
    next_tick = t0
    last_print = t0
    idx = 0
    seq = 0
    last_ref: RobotReference | None = None
    try:
        while not stop[0]:
            now_mono = time.monotonic()
            if args.duration_s is not None and (now_mono - t0) >= float(args.duration_s):
                break
            if idx >= len(refs):
                if args.loop:
                    idx = 0
                else:
                    break
            src_ref = refs[idx]
            idx += 1
            seq += 1
            stamped = RobotReference(
                seq=seq,
                t_capture_s=time.time(),
                t_host_publish_s=host_now_s(),
                root_pos_m=src_ref.root_pos_m,
                root_quat_wxyz=src_ref.root_quat_wxyz,
                joint_pos_rad=src_ref.joint_pos_rad,
                root_lin_vel_m_s=src_ref.root_lin_vel_m_s,
                root_ang_vel_rad_s=src_ref.root_ang_vel_rad_s,
                joint_vel_rad_s=src_ref.joint_vel_rad_s,
                status="tracking",
                source="replay",
            )
            pub.publish(stamped)
            last_ref = stamped
            if (now_mono - last_print) >= print_period:
                print(
                    f"[udp-csv] frame={idx}/{len(refs)} tx={pub.stats()['packets_sent']} "
                    f"z={stamped.root_pos_m[2]:.3f}m waist_sdk={math.degrees(stamped.joint_pos_rad[12]):+5.1f}deg",
                    flush=True,
                )
                last_print = now_mono
            next_tick += dt
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    finally:
        _send_udp_shutdown_hold(pub, last_ref, seq)
        pub.close()
    print(f"[roban_heft_bridge] UDP CSV replay finished: sent={pub.stats()['packets_sent']}", flush=True)
    return 0


def run_live_bridge(args) -> int:
    if args.udp_to:
        return _run_udp_live_forward(args)
    bus_cfg = load_bus_config()
    roban_bus_name = bus_cfg["roban_bus_name"]
    in_spec = roban_bus_name if args.bus in (None, "", "default") else str(args.bus)
    rate_hz = float(args.rate_hz)
    if not (math.isfinite(rate_hz) and rate_hz > 0.0):
        raise ValueError(f"--rate-hz must be positive finite, got {rate_hz}")
    dt = 1.0 / rate_hz
    print_period = (1.0 / float(args.print_hz)) if float(args.print_hz) > 0.0 else math.inf

    sub = open_reference_subscriber(in_spec, default_name=roban_bus_name, payload="roban_s17")
    if sub is None:
        raise ValueError(f"cannot run live bridge with --bus {args.bus!r}")
    tr = HeftReferenceTranslator(
        robot_version=args.robot_version,
        max_age_s=float(args.max_age_ms) * 1e-3,
        initial_epoch=((int(time.time()) & 0x00FFFFFF) << 8),
    )
    pub = HeftDdsPublisher(domain_id=args.domain_id, topic=args.topic, iface=args.iface)
    stop = _install_stop_handler()

    print(
        f"[roban_heft_bridge] LIVE in={in_spec} (payload=roban_s17) -> DDS domain={args.domain_id} "
        f"topic={args.topic} robot_version={args.robot_version} iface={args.iface or 'default'} "
        f"rate={rate_hz:.1f}Hz max_age={args.max_age_ms:.0f}ms",
        flush=True,
    )

    t0 = time.monotonic()
    next_tick = t0
    last_print = t0
    n_valid = 0
    n_invalid = 0
    try:
        while not stop[0]:
            now_mono = time.monotonic()
            if args.duration_s is not None and (now_mono - t0) >= float(args.duration_s):
                break
            ref = sub.latest()
            now_h = host_now_s()
            frame = tr.translate(ref, now_host_s=now_h, check_freshness=True)
            pub.write(frame)
            if frame.valid:
                n_valid += 1
            else:
                n_invalid += 1

            if (now_mono - last_print) >= print_period:
                age_ms = (now_h - float(ref.t_host_publish_s)) * 1e3 if (ref is not None and math.isfinite(ref.t_host_publish_s)) else math.nan
                print(
                    f"[bridge] seq={frame.seq} epoch={frame.calibration_epoch} valid={int(frame.valid)} "
                    f"cal={int(frame.calibrated)} reason={tr.last_reason} age={age_ms:5.1f}ms "
                    f"z={frame.root_pos[2]:.3f}m waist_heft={math.degrees(frame.q[0]):+5.1f}deg "
                    f"(ok={n_valid} hold={n_invalid})",
                    flush=True,
                )
                last_print = now_mono

            next_tick += dt
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            elif sleep_s < -5.0 * dt:
                next_tick = time.monotonic()
    finally:
        _send_shutdown_invalid(pub, tr)
        pub.close()
        sub.close()
    print(f"[roban_heft_bridge] stopped cleanly: total={pub.n_published} valid={n_valid} invalid={n_invalid}", flush=True)
    return 0


def run_csv_replay(args) -> int:
    if args.udp_to:
        return _run_udp_csv_replay(args)
    csv_path = Path(asset_path("heft_roban_s17_stand_csv")) if args.stand_test else Path(args.replay_csv)
    refs = load_heft_deploy_references(csv_path, dt_s=1.0 / float(args.rate_hz))
    if not refs:
        raise ValueError(f"empty HEFT CSV: {csv_path}")

    dt = 1.0 / float(args.rate_hz)
    print_period = (1.0 / float(args.print_hz)) if float(args.print_hz) > 0.0 else math.inf
    tr = HeftReferenceTranslator(robot_version=args.robot_version, max_age_s=1.0)
    pub = HeftDdsPublisher(domain_id=args.domain_id, topic=args.topic, iface=args.iface)
    stop = _install_stop_handler()

    print(
        f"[roban_heft_bridge] CSV REPLAY {csv_path.name} ({len(refs)} frames, loop={args.loop}) -> "
        f"DDS domain={args.domain_id} topic={args.topic} iface={args.iface or 'default'} rate={args.rate_hz:.1f}Hz",
        flush=True,
    )

    t0 = time.monotonic()
    next_tick = t0
    last_print = t0
    idx = 0
    try:
        while not stop[0]:
            now_mono = time.monotonic()
            if args.duration_s is not None and (now_mono - t0) >= float(args.duration_s):
                break
            if idx >= len(refs):
                if args.loop:
                    idx = 0
                else:
                    break
            ref = refs[idx]
            idx += 1
            frame = tr.translate(ref, now_host_s=host_now_s(), check_freshness=False)
            pub.write(frame)
            if (now_mono - last_print) >= print_period:
                print(
                    f"[csv] frame={idx}/{len(refs)} seq={frame.seq} epoch={frame.calibration_epoch} "
                    f"z={frame.root_pos[2]:.3f}m waist_heft={math.degrees(frame.q[0]):+5.1f}deg",
                    flush=True,
                )
                last_print = now_mono
            next_tick += dt
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    finally:
        _send_shutdown_invalid(pub, tr)
        pub.close()
    print(f"[roban_heft_bridge] CSV replay finished: published={pub.n_published}", flush=True)
    return 0


def run_monitor(args) -> int:
    sub = HeftDdsSubscriber(domain_id=args.domain_id, topic=args.topic, iface=args.iface)
    stop = _install_stop_handler()
    print(
        f"[roban_heft_bridge] MONITOR DDS domain={args.domain_id} topic={args.topic} iface={args.iface or 'default'}",
        flush=True,
    )
    t0 = time.monotonic()
    last_print = t0
    print_period = (1.0 / float(args.print_hz)) if float(args.print_hz) > 0.0 else 0.5
    win_count = 0
    total = 0
    last_frame = None
    try:
        while not stop[0]:
            now_mono = time.monotonic()
            if args.duration_s is not None and (now_mono - t0) >= float(args.duration_s):
                break
            frames = sub.take(64)
            if frames:
                win_count += len(frames)
                total += len(frames)
                last_frame = frames[-1]
            if (now_mono - last_print) >= print_period:
                hz = win_count / max(now_mono - last_print, 1e-6)
                if last_frame is None:
                    print(f"[monitor] waiting for samples on {args.topic} (total=0)", flush=True)
                else:
                    print(
                        f"[monitor] rx={hz:5.1f}Hz total={total} seq={last_frame.seq} epoch={last_frame.calibration_epoch} "
                        f"ver={last_frame.robot_version} valid={int(last_frame.valid)} cal={int(last_frame.calibrated)} "
                        f"pos=[{last_frame.root_pos[0]:+.2f},{last_frame.root_pos[1]:+.2f},{last_frame.root_pos[2]:+.3f}] "
                        f"waist_heft={math.degrees(last_frame.q[0]):+5.1f}deg",
                        flush=True,
                    )
                win_count = 0
                last_print = now_mono
            time.sleep(0.005)
    finally:
        sub.close()
    return 0


def run_sim_verify(args) -> int:
    """Real CycloneDDS wire loopback -> HeftPolicy -> 500 Hz MuJoCo RobanPhysicsPlant (SIMULATION ONLY)."""
    from ..wbc_deploy.policies.heft import HeftPolicy
    from ..wbc_deploy.roban_sim import RobanPhysicsPlant

    domain_id = 79 if args.domain_id == 0 else int(args.domain_id)
    topic = "/rt/pico/heft_reference_sim_verify"
    csv_path = asset_path("heft_roban_s17_walk_csv")
    refs = load_heft_deploy_references(csv_path, dt_s=0.02)[:250]  # 5.0 s walk clip

    tr = HeftReferenceTranslator(robot_version=args.robot_version)
    policy = HeftPolicy(preview_s=0.16)
    plant = RobanPhysicsPlant(cfg=policy.config, spec=policy.spec)
    policy.reset()
    plant.reset()
    substeps = int(round(policy.control_dt_s / plant.dt))

    tilts: list[float] = []
    zs: list[float] = []
    n_dds_rx = 0
    p0 = plant.root_pose()[0].copy()

    with HeftDdsPublisher(domain_id=domain_id, topic=topic) as pub, HeftDdsSubscriber(domain_id=domain_id, topic=topic) as sub:
        time.sleep(0.15)  # DDS discovery settle
        for k, ref in enumerate(refs):
            wire_out = tr.translate(ref, now_host_s=host_now_s(), check_freshness=False)
            pub.write(wire_out)

            wire_in = None
            for _ in range(50):
                got = sub.take(32)
                if got:
                    wire_in = got[-1]
                    break
                time.sleep(0.001)
            if wire_in is None:
                raise RuntimeError(f"DDS loopback timed out at frame {k}")
            n_dds_rx += 1
            if wire_in.seq != wire_out.seq or not np.allclose(wire_in.q, wire_out.q, atol=1e-12):
                raise RuntimeError(f"DDS loopback mismatch at frame {k}")

            sdk_ref = wire_in.to_roban_sdk_reference()
            st = plant.read_state(k * policy.control_dt_s)
            q_tgt = policy.step(st, sdk_ref)
            plant.step_pd(q_tgt, policy.kp, policy.kd, n_substeps=substeps)

            pos, quat = plant.root_pose()
            tilts.append(float(np.degrees(tilt_rad_from_quat_wxyz(quat))))
            zs.append(float(pos[2]))
            if plant.non_foot_floor_contact():
                raise RuntimeError(f"sim-verify fell (non-foot floor contact) at t={k * 0.02:.2f}s")

    disp = float(np.linalg.norm(plant.root_pose()[0][:2] - p0[:2]))
    print(
        f"[sim-verify] OK (SIMULATION ONLY): {n_dds_rx}/{len(refs)} real CycloneDDS frames looped -> HeftPolicy -> "
        f"RobanPhysicsPlant (5.0 s walk): tilt p95={np.percentile(tilts, 95):.2f}deg max={np.max(tilts):.2f}deg, "
        f"min_z={np.min(zs):.3f}m, xy_travel={disp:.3f}m, non_foot_contact=False",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.sim_verify:
        return run_sim_verify(args)
    if args.monitor:
        return run_monitor(args)
    if args.stand_test or args.replay_csv:
        return run_csv_replay(args)
    return run_live_bridge(args)


if __name__ == "__main__":
    raise SystemExit(main())
