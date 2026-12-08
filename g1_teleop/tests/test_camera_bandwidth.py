"""camera_rig.bandwidth: per-camera GigE link + uplink plan (arithmetic, not a measurement)."""
from __future__ import annotations

import math

import pytest

from g1_teleop.camera_rig.bandwidth import (ETHERNET_OVERHEAD_BYTES, IP_UDP_GVSP_HEADER_BYTES, max_fps_for_link,
                                            plan_gige_stream, read_nic_status)


def test_full_resolution_60hz_is_at_or_over_the_camera_link():
    p = plan_gige_stream(fps=60.0, binning=1, exposure_us=6000.0)
    assert (p.width, p.height) == (1624, 1240) and p.frame_payload_bytes == 2_013_760
    assert p.packets_per_frame == 248 and p.frame_wire_bytes == 2_034_332
    assert p.camera_wire_mbps == pytest.approx(976.48, abs=0.01)
    assert p.camera_link_utilisation >= 0.9 and not p.camera_link_ok and not p.feasible
    assert p.uplink_ok and p.uplink_utilisation == pytest.approx(0.3906, abs=1e-4)   # the 10 GbE uplink is fine
    assert any(r.startswith("camera link") for r in p.reasons)
    assert p.frame_transfer_ms == pytest.approx(16.27, abs=0.01)                    # ~ the whole 16.7 ms period


def test_binned_812x620_60hz_is_feasible():
    p = plan_gige_stream(fps=60.0, binning=2, exposure_us=6000.0)
    assert (p.width, p.height) == (812, 620) and p.frame_payload_bytes == 503_440
    assert p.packets_per_frame == 62 and p.frame_wire_bytes == 508_760
    assert p.camera_payload_mbps == pytest.approx(241.65, abs=0.01)
    assert p.camera_wire_mbps == pytest.approx(244.20, abs=0.01)
    assert p.camera_link_utilisation == pytest.approx(0.2442, abs=1e-4)
    assert p.uplink_wire_mbps == pytest.approx(976.8, abs=0.1) and p.uplink_utilisation < 0.1
    assert p.frame_transfer_ms == pytest.approx(4.07, abs=0.01)
    assert p.feasible and p.reasons == () and p.exposure_ok
    # the brief's expected recording rate: 4 x 812 x 620 x 60 = 120.8 MB/s of payload
    assert 4 * p.camera_payload_mbps / 8 == pytest.approx(120.8, abs=0.05)


def test_arithmetic_is_explicit():
    p = plan_gige_stream(fps=30.0, binning=2, packet_size_bytes=1500)
    payload_per_packet = 1500 - IP_UDP_GVSP_HEADER_BYTES
    n = math.ceil(p.frame_payload_bytes / payload_per_packet)
    assert p.payload_per_packet_bytes == payload_per_packet and p.packets_per_frame == n
    leader_trailer = 2 * (IP_UDP_GVSP_HEADER_BYTES + 44 + ETHERNET_OVERHEAD_BYTES)
    assert p.frame_wire_bytes == n * (1500 + ETHERNET_OVERHEAD_BYTES) + leader_trailer
    assert p.camera_wire_mbps == pytest.approx(p.frame_wire_bytes * 30 * 8 / 1e6)
    d = p.to_dict()
    assert d["reasons"] == [] and d["packets_per_frame"] == n


def test_laptop_case_of_2026_11_09_four_cameras_on_one_gigabit_link():
    """g1_teleop/reports/2026-11-09-hik-poe-sync.md: full resolution 30 fps needs ~242 MB/s (19 % complete bundles measured);
    2x2 binning ~60 MB/s worked (300/300 bundles)."""
    full = plan_gige_stream(fps=30.0, binning=1, n_cams=4, uplink_mbps=1000.0)
    binned = plan_gige_stream(fps=30.0, binning=2, n_cams=4, uplink_mbps=1000.0)
    assert 4 * full.camera_payload_mbps / 8 == pytest.approx(241.7, abs=0.1) and not full.uplink_ok
    assert 4 * binned.camera_payload_mbps / 8 == pytest.approx(60.4, abs=0.1) and binned.uplink_ok


def test_measured_resulting_frame_rate_matches_the_link_arithmetic():
    """outputs/hik_check/report.json: ResultingFrameRate 57.58 fps at full resolution (5 ms, free-run)."""
    p = plan_gige_stream(fps=57.5824, binning=1)
    assert p.camera_wire_mbps == pytest.approx(937.1, abs=0.1)
    assert max_fps_for_link(binning=1) == pytest.approx(61.45, abs=0.01)           # 100 % of 1 Gb/s
    assert max_fps_for_link(binning=1, utilisation=0.9) < 57.58 < max_fps_for_link(binning=1)


def test_exposure_and_input_checks():
    p = plan_gige_stream(fps=60.0, binning=2, exposure_us=20000.0)
    assert p.exposure_ok is False and not p.feasible and any("exposure" in r for r in p.reasons)
    assert plan_gige_stream(fps=60.0, binning=2).exposure_ok is None
    for bad in ({"fps": 0.0}, {"fps": 60.0, "binning": 3}, {"fps": 60.0, "packet_size_bytes": 20},
                {"fps": 60.0, "max_link_utilisation": 1.5}):
        with pytest.raises(ValueError):
            plan_gige_stream(**bad)


def test_nic_status_is_read_only_and_tolerates_missing_interfaces(tmp_path):
    lo = read_nic_status("lo")
    assert lo["present"] is True and lo["name"] == "lo"
    assert read_nic_status("definitely_not_a_nic0") == {"name": "definitely_not_a_nic0", "present": False}
    fake = tmp_path / "eth9"
    fake.mkdir()
    (fake / "mtu").write_text("9000\n")
    (fake / "speed").write_text("10000\n")
    (fake / "operstate").write_text("up\n")
    s = read_nic_status("eth9", sys_class_net=tmp_path)
    assert s["mtu"] == 9000 and s["speed_mbps"] == 10000 and s["jumbo_ready"] and s["operstate"] == "up"
