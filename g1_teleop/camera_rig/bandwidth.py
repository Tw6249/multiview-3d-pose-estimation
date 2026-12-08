"""Ported from g1_imitation/core/r1_hik_capture.py (compute_gige_stream_profile, inspect_linux_network_interfaces) (git
97c45ce + working tree 2026-11-11). Changes: the old function compared the SUM of all cameras with one host link
(1 GbE laptop / 10 GbE NIC); the rig now has one 1 Gb/s link per camera into a PoE switch and a 10 GbE uplink, so
the planner checks every camera link and the uplink separately, counts GVSP / IP / UDP / Ethernet overhead per
packet explicitly (instead of a flat 4 %), reports the frame transfer time (latency) and the exposure / frame-period
budget, and gives the reasons for every verdict; the NIC reader is read-only and limited to one interface.

GigE Vision stream planner for the four-camera rig (重构方案 §1.2 / §2).

Input:   sensor size (MV-CS020-10GC: 1624 x 1240), binning (1 or 2), fps, bytes per pixel (BayerRG8 = 1), number of
         cameras, GevSCPSPacketSize (8164 B = MV_CC_GetOptimalPacketSize on this rig, outputs/hik_check/report.json),
         camera link and uplink speeds (Mb/s), allowed link utilisation, exposure.
Output:  GigELinkPlan (frozen dataclass; to_dict() for JSON) with per-camera and uplink figures and the verdict.
Arithmetic (all per camera unless stated):
  frame payload       P = (W / binning) * (H / binning) * bytes_per_pixel            [bytes]
  GVSP payload/packet p = packet_size - 36    (IP 20 + UDP 8 + GVSP 8 header bytes inside GevSCPSPacketSize)
  data packets        n = ceil(P / p)
  wire bytes / packet packet_size + 38        (Ethernet header 14 + FCS 4 + preamble/SFD 8 + inter-frame gap 12)
  wire bytes / frame  F = n * (packet_size + 38) + leader + trailer, leader/trailer = 2 x (36 + 44 + 38) bytes
                      (GVSP image leader 44 B payload, trailer counted the same: an upper bound, negligible)
  camera wire rate    R = F * fps * 8 / 1e6                                           [Mb/s]
  utilisation         u = R / camera_link_mbps; the link is OK if u <= max_link_utilisation (default 0.90: headroom
                      for GVCP control, PTP, action commands and resends; an engineering margin, not a measurement)
  uplink              N * R / uplink_mbps (same limit); frame transfer time F * 8 / link speed [ms]
  1624 x 1240 @ 60 Hz: P = 2 013 760 B, n = 248, F = 2 034 332 B, R = 976.5 Mb/s, u = 0.977 -> AT/OVER the 1 Gb/s
                      camera link (the measured ResultingFrameRate 57.58 fps at full resolution, 5 ms exposure,
                      corresponds to 937 Mb/s by the same arithmetic: the camera already limits itself below 60 fps).
  812 x 620 @ 60 Hz:  P = 503 440 B, n = 62, F = 508 760 B, R = 244.2 Mb/s, u = 0.244 -> feasible; uplink 4 x 244 =
                      977 Mb/s = 9.8 % of 10 GbE; transfer 4.07 ms per frame (part of the photon-to-host latency).
  Exposure: TriggerMode On (Action) needs exposure_us * 1e-6 < 1 / fps (and the camera's ResultingFrameRate >= fps,
            read back by camera_rig.capture); 60 Hz -> exposure < 16.7 ms.
Units:   bytes, Mb/s (1e6 bit/s), ms, Hz. No time base (static plan).
Failure: ValueError on non-physical input. The plan is arithmetic, not a measurement: confirm with
         python -m g1_teleop.tools.camera_sync_check (hardware).
Verified: g1_teleop/tests/test_camera_bandwidth.py (numbers above; the 2026-11-09 laptop case: 4 cameras on one 1 GbE
          link, full resolution 30 fps = 242 MB/s over, 2x2 binning 30 fps = 60 MB/s fine).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path

IP_UDP_GVSP_HEADER_BYTES = 20 + 8 + 8      # inside GevSCPSPacketSize
ETHERNET_OVERHEAD_BYTES = 14 + 4 + 8 + 12  # header, FCS, preamble + SFD, inter-frame gap (outside the packet size)
GVSP_LEADER_TRAILER_PAYLOAD_BYTES = 44     # image leader payload (trailer counted with the same size: upper bound)
SENSOR_WH_MV_CS020_10GC = (1624, 1240)


@dataclass(frozen=True)
class GigELinkPlan:
    width: int
    height: int
    binning: int
    fps: float
    n_cams: int
    bytes_per_pixel: int
    packet_size_bytes: int
    payload_per_packet_bytes: int
    packets_per_frame: int
    frame_payload_bytes: int
    frame_wire_bytes: int
    camera_payload_mbps: float
    camera_wire_mbps: float
    camera_link_mbps: float
    camera_link_utilisation: float
    uplink_mbps: float
    uplink_wire_mbps: float
    uplink_utilisation: float
    max_link_utilisation: float
    frame_transfer_ms: float
    frame_period_ms: float
    exposure_us: float | None
    camera_link_ok: bool
    uplink_ok: bool
    exposure_ok: bool | None
    feasible: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["reasons"] = list(self.reasons)
        return d


def plan_gige_stream(*, fps: float, binning: int = 1, n_cams: int = 4,
                     sensor_wh: tuple[int, int] = SENSOR_WH_MV_CS020_10GC, bytes_per_pixel: int = 1,
                     packet_size_bytes: int = 8164, camera_link_mbps: float = 1000.0, uplink_mbps: float = 10000.0,
                     max_link_utilisation: float = 0.90, exposure_us: float | None = None) -> GigELinkPlan:
    """Per-camera link + uplink plan (see module docstring for the arithmetic)."""
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError("fps must be finite and > 0")
    if int(binning) not in (1, 2, 4) or int(n_cams) < 1 or int(bytes_per_pixel) < 1:
        raise ValueError("binning must be 1, 2 or 4; n_cams and bytes_per_pixel >= 1")
    if int(packet_size_bytes) <= IP_UDP_GVSP_HEADER_BYTES or int(packet_size_bytes) > 16384:
        raise ValueError("packet_size_bytes must be in (36, 16384]")
    if not (camera_link_mbps > 0 and uplink_mbps > 0 and 0 < max_link_utilisation <= 1):
        raise ValueError("link speeds must be > 0 and max_link_utilisation in (0, 1]")
    w, h = int(sensor_wh[0]) // int(binning), int(sensor_wh[1]) // int(binning)
    payload = w * h * int(bytes_per_pixel)
    p = int(packet_size_bytes) - IP_UDP_GVSP_HEADER_BYTES
    n_pk = int(math.ceil(payload / p))
    leader_trailer = 2 * (IP_UDP_GVSP_HEADER_BYTES + GVSP_LEADER_TRAILER_PAYLOAD_BYTES + ETHERNET_OVERHEAD_BYTES)
    wire = n_pk * (int(packet_size_bytes) + ETHERNET_OVERHEAD_BYTES) + leader_trailer
    cam_payload_mbps = payload * fps * 8.0 / 1e6
    cam_wire_mbps = wire * fps * 8.0 / 1e6
    u_cam = cam_wire_mbps / float(camera_link_mbps)
    up_wire = cam_wire_mbps * int(n_cams)
    u_up = up_wire / float(uplink_mbps)
    period_ms = 1e3 / fps
    transfer_ms = wire * 8.0 / (float(camera_link_mbps) * 1e6) * 1e3
    reasons = []
    cam_ok = u_cam <= max_link_utilisation
    if not cam_ok:
        reasons.append(f"camera link: {cam_wire_mbps:.1f} Mb/s = {100 * u_cam:.1f} % of {camera_link_mbps:g} Mb/s "
                       f"(limit {100 * max_link_utilisation:.0f} %)")
    up_ok = u_up <= max_link_utilisation
    if not up_ok:
        reasons.append(f"uplink: {up_wire:.1f} Mb/s = {100 * u_up:.1f} % of {uplink_mbps:g} Mb/s "
                       f"(limit {100 * max_link_utilisation:.0f} %)")
    exp_ok = None
    if exposure_us is not None:
        exp_ok = 0.0 < float(exposure_us) * 1e-3 < period_ms
        if not exp_ok:
            reasons.append(f"exposure {float(exposure_us) / 1e3:.2f} ms does not fit the {period_ms:.2f} ms period")
    if transfer_ms > period_ms:
        reasons.append(f"frame transfer {transfer_ms:.2f} ms exceeds the {period_ms:.2f} ms period")
    feasible = cam_ok and up_ok and exp_ok is not False and transfer_ms <= period_ms
    return GigELinkPlan(
        width=w, height=h, binning=int(binning), fps=float(fps), n_cams=int(n_cams), bytes_per_pixel=int(bytes_per_pixel),
        packet_size_bytes=int(packet_size_bytes), payload_per_packet_bytes=p, packets_per_frame=n_pk,
        frame_payload_bytes=payload, frame_wire_bytes=wire, camera_payload_mbps=cam_payload_mbps,
        camera_wire_mbps=cam_wire_mbps, camera_link_mbps=float(camera_link_mbps), camera_link_utilisation=u_cam,
        uplink_mbps=float(uplink_mbps), uplink_wire_mbps=up_wire, uplink_utilisation=u_up,
        max_link_utilisation=float(max_link_utilisation), frame_transfer_ms=transfer_ms, frame_period_ms=period_ms,
        exposure_us=None if exposure_us is None else float(exposure_us), camera_link_ok=cam_ok, uplink_ok=up_ok,
        exposure_ok=exp_ok, feasible=feasible, reasons=tuple(reasons))


def max_fps_for_link(*, binning: int = 1, sensor_wh: tuple[int, int] = SENSOR_WH_MV_CS020_10GC,
                     bytes_per_pixel: int = 1, packet_size_bytes: int = 8164, link_mbps: float = 1000.0,
                     utilisation: float = 1.0) -> float:
    """Frame rate at which one camera fills `utilisation` of its link (same arithmetic as plan_gige_stream)."""
    plan = plan_gige_stream(fps=1.0, binning=binning, n_cams=1, sensor_wh=sensor_wh, bytes_per_pixel=bytes_per_pixel,
                            packet_size_bytes=packet_size_bytes, camera_link_mbps=link_mbps, uplink_mbps=link_mbps)
    return utilisation * link_mbps / plan.camera_wire_mbps


def read_nic_status(ifname: str, sys_class_net: str | Path = "/sys/class/net") -> dict:
    """Read-only link status of one network interface from sysfs: operstate, speed (Mb/s, -1 unknown), MTU, driver.
    Missing interface -> {"present": False}. Never changes anything."""
    d = Path(sys_class_net) / ifname
    if not d.exists():
        return {"name": ifname, "present": False}

    def _read(name: str) -> str | None:
        try:
            return (d / name).read_text(encoding="utf-8").strip()
        except OSError:
            return None

    speed = _read("speed")
    mtu = _read("mtu")
    driver = None
    try:
        drv = d / "device" / "driver"
        driver = drv.resolve().name if drv.exists() else None
    except OSError:
        driver = None
    try:
        speed_mbps = int(speed) if speed is not None else -1
    except ValueError:
        speed_mbps = -1
    return {"name": ifname, "present": True, "operstate": _read("operstate"), "speed_mbps": speed_mbps,
            "mtu": int(mtu) if mtu and mtu.isdigit() else None, "driver": driver,
            "jumbo_ready": bool(mtu and mtu.isdigit() and int(mtu) >= 8220)}
