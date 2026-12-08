"""calib: the ported calibration (camera_rig/calibration.py) re-run on the real 2026-11-10 session and compared with the
files the old tool wrote from it (outputs/calibration/physical_cameras*.json, calibration_report.json). Slow (~25 s).

Tolerances fixed before the run: K within 0.5 %, camera centres within 5 mm, per-camera bundle RMSE within 0.05 px of
the old report. Measured 2026-11-12: K max rel diff 6.2e-7, centres 0.6-0.9 mm, rotation <= 0.026 deg, bundle RMSE
diff <= 0.0048 px, derived bin2 K within 4e-4 px of the old bin2 file (which is exactly the full rig with K / 2, the
"scale" principal-point convention). The floor |z| max differs (1.66 vs 1.56 mm) because the port corrects the
2x-upscale corner mapping of the old tool (floor/0000 DB3104131; see calibration.py)."""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pytest

pytest.importorskip("cv2")

from g1_teleop.assets import asset_entry  # noqa: E402
from g1_teleop.camera_rig import calibration as C  # noqa: E402

from .conftest import require_asset  # noqa: E402

pytestmark = pytest.mark.slow


def session_listing_sha256(root) -> str:
    """sha256 over every file of the session in sorted order: relative path, size in bytes, and the bytes of each
    meta.json (the image bytes are covered by their sizes and the PNG check in the detector; cheap to recompute)."""
    h = hashlib.sha256()
    for p in sorted(q for q in root.rglob("*") if q.is_file()):
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode())
        h.update(str(p.stat().st_size).encode())
        if p.name == "meta.json":
            h.update(p.read_bytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def regression():
    session = require_asset("calib_session_20261110")
    old_full = json.loads(require_asset("calib_rig_full_20261110").read_text(encoding="utf-8"))
    old_bin2 = json.loads(require_asset("calib_rig_bin2_20261110").read_text(encoding="utf-8"))
    old_report = json.loads(require_asset("calib_report_20261110").read_text(encoding="utf-8"))
    assert session_listing_sha256(session) == asset_entry("calib_session_20261110")["listing_sha256"]
    t0 = time.perf_counter()
    bundles = C.load_session(session, method="classic", fast_check=True, floor_upscale=True, workers=8)
    rig, report = C.calibrate_session(bundles, C.Board((11, 8), 0.045, 0.003))
    return dict(rig=rig, report=report, old_full=old_full, old_bin2=old_bin2, old_report=old_report,
                seconds=time.perf_counter() - t0)


def test_gates_pass_and_camera_errors_match_the_old_report(regression):
    r, old = regression["report"], regression["old_report"]
    assert r["failures"] == [], r["failures"]
    for s, cam in old["cameras"].items():
        assert r["cameras"][s]["views"] == cam["views"], s
        assert abs(r["cameras"][s]["intrinsic_rmse_px"] - cam["intrinsic_rmse_px"]) < 1e-3, s
        assert abs(r["cameras"][s]["bundle_rmse_px"] - cam["bundle_rmse_px"]) < 0.05, s
    assert r["floor_check"]["z_abs_err_mm_max"] < 3.0


def test_rig_matches_the_old_full_resolution_file(regression):
    cmp = C.compare_rigs(regression["rig"], regression["old_full"])
    assert set(cmp) == set(regression["old_full"]["cameras"])
    for s, d in cmp.items():
        assert d["K_rel_diff_max"] < 5e-3, (s, d["K_rel_diff"])
        assert d["centre_diff_m"] < 5e-3, (s, d["centre_diff_m"])
        assert d["rotation_diff_deg"] < 0.2, (s, d["rotation_diff_deg"])
        assert d["image_size_equal"], s


def test_derived_bin2_matches_the_old_bin2_file(regression):
    b2 = C.derive_binned(regression["rig"], 2, "scale")
    old = regression["old_bin2"]["cameras"]
    for s, cam in b2["cameras"].items():
        assert cam["image_size_wh"] == old[s]["image_size_wh"] == [812, 620]
        assert np.allclose(np.array(cam["K"]), np.array(old[s]["K"]), atol=1e-2), s
        # the old bin2 file is the old full rig with K / 2 (principal point c / 2: the "scale" convention)
        Kf = np.array(regression["old_full"]["cameras"][s]["K"])
        assert np.allclose(np.array(old[s]["K"]), np.diag([0.5, 0.5, 1.0]) @ Kf, atol=1e-9), s
