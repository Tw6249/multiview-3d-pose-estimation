"""tools/calibrate_rig.py end to end on a RENDERED synthetic session written in the capture format (PNG + meta.json):
detection from images, calibration, gates, rig JSON (full and derived binned), coverage summary. Known rig, so the
recovered camera centres and the world frame are checked against the truth. No camera, no real data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from g1_teleop.camera_rig import calibration as C  # noqa: E402
from g1_teleop.contracts.camera import load_rig_calibration_json  # noqa: E402

from .test_calib_synthetic import (FLOOR_R, K0, DIST0, SIZE, board_texture, distortion_maps,  # noqa: E402
                                   make_rig, random_board_pose, render_view)

PATTERN_S, SQUARE_S, THICK_S = (9, 6), 0.09, 0.004


def _visible(cam, R_wb, t_wb, size=SIZE, margin=12):
    X = (R_wb @ C.board_points(PATTERN_S, SQUARE_S).T).T + t_wb
    if R_wb[:, 2] @ (cam["centre"] - X.mean(axis=0)) >= 0:
        return False
    Xc = X @ cam["R"].T + cam["t"]
    if np.any(Xc[:, 2] <= 0.2):
        return False
    uv = cv2.projectPoints(X, cv2.Rodrigues(cam["R"])[0], cam["t"], cam["K"], cam["dist"])[0].reshape(-1, 2)
    return bool((uv > margin).all() and (uv[:, 0] < size[0] - margin).all() and (uv[:, 1] < size[1] - margin).all())


def write_rendered_session(root: Path, seed: int = 4, n_free: int = 34, floor_offsets=((0.0, 0.0), (0.3, 0.25))):
    """Session <root>/{extrinsics,floor}/<id>/<serial>.png + meta.json (old capture format) of a known 4-camera rig.
    Floor board k: corner 0 at (dx, dy, thickness), columns along world +X. Returns the rig truth."""
    rng = np.random.default_rng(seed)
    cams = make_rig(height=2.0, target=(0.0, 0.0, 0.7))
    serials = sorted(cams)
    tex, A = board_texture(PATTERN_S, SQUARE_S, px=30)
    maps = {s: distortion_maps(cams[s]["K"], cams[s]["dist"], SIZE) for s in serials}
    blank = np.full((SIZE[1], SIZE[0], 3), 128, np.uint8)
    poses = []
    while len(poses) < n_free:
        R_wb, t_wb = random_board_pose(cams, rng, PATTERN_S, SQUARE_S)
        if any(_visible(cams[s], R_wb, t_wb) for s in serials):
            poses.append(("extrinsics", R_wb, t_wb))
    poses += [("floor", FLOOR_R, np.array([dx, dy, THICK_S])) for dx, dy in floor_offsets]
    counters = {"extrinsics": 0, "floor": 0}
    for phase, R_wb, t_wb in poses:
        bdir = root / phase / f"{counters[phase]:04d}"
        counters[phase] += 1
        bdir.mkdir(parents=True)
        for s in serials:
            cam = cams[s]
            if _visible(cam, R_wb, t_wb):
                R_cb = cam["R"] @ R_wb
                t_cb = cam["R"] @ t_wb + cam["t"]
                gray = render_view(cam["K"], maps[s], R_cb, t_cb, SIZE, tex, A)
                img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                img = blank
            cv2.imencode(".png", img)[1].tofile(str(bdir / f"{s}.png"))
        meta = dict(serials=serials, dev_timestamps_s=[100.0 + counters[phase]] * 4, exposure_us=[5000.0] * 4,
                    image_size_wh=list(SIZE), binning=1, pattern=list(PATTERN_S), phase=phase,
                    detected=[_visible(cams[s], R_wb, t_wb) for s in serials])
        (bdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return cams


@pytest.fixture(scope="module")
def rendered_session(tmp_path_factory):
    root = tmp_path_factory.mktemp("calib_session") / "synthetic_session"
    cams = write_rendered_session(root)
    return root, cams


def test_cli_end_to_end_on_rendered_session(rendered_session, tmp_path, monkeypatch, capsys):
    from g1_teleop.tools import calibrate_rig
    root, cams = rendered_session
    monkeypatch.setenv("G1_TELEOP_OUTPUT_ROOT", str(tmp_path / "out"))
    rc = calibrate_rig.main(["--session", str(root), "--name", "synthetic", "--square-mm", "90",
                             "--board-thickness-mm", "4", "--workers", "4", "--target", "0.2", "0.1"])
    printed = capsys.readouterr().out
    out = tmp_path / "out" / "calibration" / "synthetic"
    report = json.loads((out / "calibration_report.json").read_text(encoding="utf-8"))
    assert rc == 0, report["failures"]
    assert sum(len(v) for v in report["detections"].values()) >= 40
    assert report["floor_check"]["bundles_triangulated"] == 2
    assert report["floor_check"]["z_abs_err_mm_max"] < 2.0
    full = load_rig_calibration_json(out / "physical_cameras.json")
    binned = load_rig_calibration_json(out / "physical_cameras_bin2_406x310.json")
    raw_b = json.loads((out / "physical_cameras_bin2_406x310.json").read_text(encoding="utf-8"))
    assert raw_b["binning"]["principal_point_convention"] == "scale" and raw_b["binning"]["verified"] is False
    for cam in full.cameras:                            # old world definition = the synthetic world (see writer)
        truth = cams[cam.serial]
        assert np.linalg.norm(cam.centre_w - truth["centre"]) < 0.01, (cam.serial, cam.centre_w, truth["centre"])
        assert np.allclose(cam.K[:2, :2], truth["K"][:2, :2], rtol=0.01)
        assert abs(cam.K[0, 2] - truth["K"][0, 2]) < 3.0 and abs(cam.K[1, 2] - truth["K"][1, 2]) < 3.0
        b = binned.camera(cam.serial)
        assert b.image_size_wh == (SIZE[0] // 2, SIZE[1] // 2)
        assert np.allclose(b.K[:2], cam.K[:2] / 2.0) and np.allclose(b.R_w2c, cam.R_w2c)
    cov = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
    assert cov["full_body_cameras_at_target"] >= 0 and set(cov["area_m2_full_body_ge"]) == {"1", "2", "3", "4"}
    assert "whole-body coverage" in printed and "area (m^2) seen whole-body" in printed
    assert "gate camera_bundle_rmse_px" in printed and "re-capture advice" in printed
    assert all(not str(p).startswith("/") for p in report["outputs"])


def test_cli_rejected_calibration_writes_report_only(rendered_session, tmp_path, monkeypatch, capsys):
    """A failed gate -> exit code 1, report written, no rig files. The floor gate is made impossible to meet through
    the config (1e-6 mm): only the CLI's reject path is under test (see the next test for why a wrong thickness
    cannot be used to provoke a failure)."""
    from g1_teleop.tools import calibrate_rig
    root, _ = rendered_session
    real_load = calibrate_rig.load_config

    def strict_config(name):
        cfg = real_load(name)
        if name == "calibration":
            cfg = json.loads(json.dumps(cfg))
            cfg["gates"]["max_floor_z_err_mm"] = 1e-6
        return cfg

    monkeypatch.setattr(calibrate_rig, "load_config", strict_config)
    monkeypatch.setenv("G1_TELEOP_OUTPUT_ROOT", str(tmp_path / "out"))
    rc = calibrate_rig.main(["--session", str(root), "--name", "strict_gate", "--square-mm", "90",
                             "--board-thickness-mm", "4", "--workers", "4"])
    out = tmp_path / "out" / "calibration" / "strict_gate"
    assert rc == 1
    report = json.loads((out / "calibration_report.json").read_text(encoding="utf-8"))
    assert any("floor Z error" in f for f in report["failures"])
    assert not (out / "physical_cameras.json").exists() and not list(out.glob("physical_cameras_bin*"))
    assert "calibration REJECTED" in capsys.readouterr().out


def test_wrong_board_thickness_is_not_observable(rendered_session, tmp_path, monkeypatch):
    """Negative result (2026-11-12): no gate can detect a wrong board thickness. The world origin is placed
    `thickness` below the floor board's top and the floor check compares the triangulated corners with that same
    `thickness`, so a wrong value shifts the whole world vertically by the error while every gate still passes. The
    thickness (like the square size, which sets the scale) must be measured, not trusted to the gates."""
    from g1_teleop.tools import calibrate_rig
    root, _ = rendered_session
    monkeypatch.setenv("G1_TELEOP_OUTPUT_ROOT", str(tmp_path / "out"))
    centres = {}
    for name, thick_mm in (("t4", "4"), ("t20", "20")):
        assert calibrate_rig.main(["--session", str(root), "--name", name, "--square-mm", "90",
                                   "--board-thickness-mm", thick_mm, "--workers", "4"]) == 0
        rig = load_rig_calibration_json(tmp_path / "out" / "calibration" / name / "physical_cameras.json")
        centres[name] = {c.serial: c.centre_w for c in rig.cameras}
    for serial, c4 in centres["t4"].items():
        d = centres["t20"][serial] - c4
        assert abs(d[2] - 0.016) < 1e-3 and np.linalg.norm(d[:2]) < 1e-3, (serial, d)


def test_output_dir_guard_refuses_the_old_calibration_directory(tmp_path, monkeypatch):
    from g1_teleop.tools import calibrate_rig
    old = calibrate_rig.OLD_OUTPUT_DIR
    monkeypatch.setenv("G1_TELEOP_OUTPUT_ROOT", str(old.parent))        # .../outputs -> outputs/calibration/<name>
    before = sorted(p.name for p in old.iterdir()) if old.exists() else None
    with pytest.raises(ValueError, match="refusing"):
        calibrate_rig.calibration_output_dir("should_not_exist")
    after = sorted(p.name for p in old.iterdir()) if old.exists() else None
    assert before == after                                              # nothing was created there
    for bad in ("", "..", "a/b", ".hidden"):
        with pytest.raises(ValueError):
            calibrate_rig.calibration_output_dir(bad)
    monkeypatch.setenv("G1_TELEOP_OUTPUT_ROOT", str(tmp_path))
    assert calibrate_rig.calibration_output_dir("ok").is_dir()
