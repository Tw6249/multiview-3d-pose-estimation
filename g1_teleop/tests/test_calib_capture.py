"""tools/calib_capture.py without cameras: the save rule, the operator guidance lines ("[提示] ...") and the
--replay path through the same selector / writer / live mosaic as the hardware loop (rendered synthetic session)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from g1_teleop.tools import calib_capture as cc  # noqa: E402

from .test_calib_cli import PATTERN_S, write_rendered_session  # noqa: E402

DET = {"method": "classic", "fast_check": True, "floor_upscale": True}


def test_selector_rules():
    sel = cc.BundleSelector(min_views=2, min_interval_s=0.5, min_move_px=15.0, max_spread_s=1e-3)
    c = np.zeros((4, 2))
    ts = {"a": 1.0, "b": 1.0}
    assert sel.decide({"a": c, "b": None}, ts, 0.0) == (False, "1 views < 2")
    assert sel.decide({"a": c, "b": c}, {"a": 1.0, "b": 1.01}, 0.0)[1].startswith("timestamp spread")
    assert sel.decide({"a": c, "b": c}, ts, 0.0) == (True, "new board position")
    sel.commit({"a": c, "b": c}, 0.0)
    assert sel.decide({"a": c, "b": c}, ts, 0.1) == (False, "too soon")
    assert sel.decide({"a": c, "b": c}, ts, 1.0) == (False, "board did not move")
    assert sel.decide({"a": c + 20, "b": c}, ts, 1.0) == (True, "new board position")
    assert sel.decide({"a": None, "b": None}, ts, 1.0, force=True)[0] is False


def test_guidance_is_actionable():
    serials = ["DB3104127", "DB3104131", "DB3104143", "DB3104150"]
    tip = cc.progress_tip(phase="extrinsics", seen=[], serials=serials, why="0 views < 2", min_views=2,
                          saved_total=3, per_camera={})
    assert "看到棋盘 0/4 台" in tip and "没有相机看到完整棋盘" in tip and "已存 3 组" in tip
    tip = cc.progress_tip(phase="extrinsics", seen=["DB3104127"], serials=serials, why="1 views < 2", min_views=2,
                          saved_total=0, per_camera={})
    assert "127" in tip and "至少需要 2 台" in tip
    sug = cc.SUGGESTED["intrinsics"]
    tip = cc.progress_tip(phase="intrinsics", seen=["DB3104131"], serials=serials, why="board did not move",
                          min_views=1, saved_total=5, per_camera={s: sug for s in serials[:2]})
    assert "换一个位置" in tip and "接下来对准 143" in tip
    tip = cc.progress_tip(phase="intrinsics", seen=[], serials=serials, why="too soon", min_views=1,
                          saved_total=5, per_camera={s: sug for s in serials})
    assert "每台都够了" in tip
    assert "外参" in cc.next_step_cn("intrinsics", 80, {s: sug for s in serials})
    assert "还不够" in cc.next_step_cn("intrinsics", 3, {serials[0]: 1})
    assert "求解标定" in cc.next_step_cn("floor", cc.SUGGESTED["floor"], {})
    for phase in cc.PHASES:
        assert cc.PHASE_GUIDE[phase]


def test_replay_logs_tips_writes_bundles_and_live_jpg(tmp_path):
    src_root = tmp_path / "src"
    write_rendered_session(src_root, n_free=6)
    n_src = len(list((src_root / "extrinsics").glob("*/meta.json")))
    out_dir, live = tmp_path / "out" / "sess", tmp_path / "live.jpg"
    lines, live_seen = [], []
    t = iter(np.arange(0.0, 1000.0, 1.0))                 # 1 s per bundle: never "too soon", a tip every bundle

    def log(m):
        lines.append(m)
        if live.exists():
            live_seen.append(live.stat().st_size)

    res = cc.run_phase(cc.replay_bundles(src_root, "extrinsics"), out_dir=out_dir, phase="extrinsics",
                       pattern=PATTERN_S, binning=1, selector=cc.BundleSelector(min_views=2), detection=DET,
                       bayer_mode="none", capture={"source": "replay"}, max_bundles=400, window=False, log=log,
                       live_jpg=live, live_hz=100.0, clock=lambda: float(next(t)))
    tips = [m for m in lines if m.startswith("[提示] ")]
    assert tips[0] == "[提示] " + cc.PHASE_GUIDE["extrinsics"]
    assert any("看到棋盘" in m for m in tips) and "累计" in tips[-1]
    assert res["saved"] > 0 and res["saved"] == res["total"] <= n_src
    assert len(list((out_dir / "extrinsics").glob("*/meta.json"))) == res["saved"]
    assert live_seen and not live.exists()                # written during the run, removed at the end
    counts = cc.session_view_counts(out_dir / "extrinsics")
    assert counts == res["per_camera_views"] and sum(counts.values()) >= 2 * res["saved"]

    # same session again: numbering continues, nothing is overwritten, earlier views are counted
    lines.clear()
    res2 = cc.run_phase(cc.replay_bundles(src_root, "extrinsics"), out_dir=out_dir, phase="extrinsics",
                        pattern=PATTERN_S, binning=1, selector=cc.BundleSelector(min_views=2), detection=DET,
                        bayer_mode="none", capture={"source": "replay"}, max_bundles=2, window=False, log=log,
                        clock=lambda: float(next(t)))
    assert res2["first_id"] == res["saved"] and res2["saved"] == 2 and res2["total"] == res["saved"] + 2


def test_keyboard_interrupt_ends_the_phase_with_a_summary(tmp_path):
    src_root = tmp_path / "src"
    write_rendered_session(src_root, n_free=4)
    live = tmp_path / "live.jpg"

    def interrupted():
        it = cc.replay_bundles(src_root, "extrinsics")
        yield next(it)
        raise KeyboardInterrupt

    lines = []
    res = cc.run_phase(interrupted(), out_dir=tmp_path / "o", phase="extrinsics", pattern=PATTERN_S, binning=1,
                       selector=cc.BundleSelector(min_views=2), detection=DET, bayer_mode="none", capture={},
                       max_bundles=10, window=False, log=lines.append, live_jpg=live, live_hz=100.0)
    assert res["bundles_seen"] == 1 and "累计" in lines[-1] and not live.exists()


def test_pair_quota_and_status():
    sel = cc.BundleSelector(min_views=2, pair_target=2)
    c = np.zeros((4, 2))
    ts = {"A": 1.0, "B": 1.0, "C": 1.0}
    for k in range(2):
        ok, _ = sel.decide({"A": c + 20 * (k + 1), "B": c + 20 * (k + 1), "C": None}, ts, float(k))
        assert ok
        sel.commit({"A": c + 20 * (k + 1), "B": c + 20 * (k + 1), "C": None}, float(k))
    ok, why = sel.decide({"A": c + 99, "B": c + 99, "C": None}, ts, 10.0)
    assert not ok and why == "pair A-B already covered" and "已经够了" in cc.why_cn(why, n_seen=2, min_views=2,
                                                                                    phase="extrinsics")
    ok, why = sel.decide({"A": c + 99, "B": c + 99, "C": c + 99}, ts, 10.0)    # 3 views: always eligible
    assert ok
    assert sel.decide({"A": c + 99, "B": None, "C": c + 99}, ts, 10.0)[0]       # pair A-C still open

    serials = ["S127", "S131", "S143", "S150"]
    # Starting from empty counts: only adjacent ring pairs are asked, never diagonals (127-143 / 131-150)
    ps0 = cc.pair_status(serials, {}, 4)
    assert not ps0["ready"]
    assert {k for k, _ in ps0["todo"]} == {"S127-S131", "S131-S143", "S143-S150", "S127-S150"}
    assert all(k not in ("S127-S143", "S131-S150") for k, _ in ps0["todo"])
    # 2026-11-16 structure: two groups, one weak bridge, diagonals never seen
    counts = {"S143-S150": 25, "S127-S131": 19, "S131-S143": 11, "S127-S150": 3}
    ps = cc.pair_status(serials, counts, 8)
    assert not ps["ready"] and ("S127-S150", 3) in ps["todo"]
    assert all(k not in ("S127-S143",) for k, _ in ps["todo"])               # unreachable diagonal not asked first
    loop = {"S127-S131": 8, "S131-S143": 8, "S143-S150": 8, "S127-S150": 8}
    assert cc.pair_status(serials, loop, 8)["ready"]
    tip = cc.progress_tip(phase="extrinsics", seen=[], serials=serials, why="0 views < 2", min_views=2,
                          saved_total=58, per_camera={s: 1 for s in serials}, pair_counts=counts)
    assert "还缺同框" in tip and "127-150 3/" in tip
    assert "还不够" in cc.next_step_cn("extrinsics", 58, {s: 1 for s in serials}, counts)
    assert "地面" in cc.next_step_cn("extrinsics", 32, {s: 1 for s in serials}, loop)


def test_session_pair_counts(tmp_path):
    for k, det in enumerate(([True, True, False], [True, True, True], [False, True, True])):
        d = tmp_path / "extrinsics" / f"{k:04d}"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"serials": ["A", "B", "C"], "detected": det}), encoding="utf-8")
    assert cc.session_pair_counts(tmp_path / "extrinsics") == {"A-B": 2, "A-C": 1, "B-C": 2}


def test_floor_bundle_needs_a_still_board():
    sel = cc.BundleSelector(min_views=2, still_s=1.0)
    c = np.zeros((4, 2))
    ts = {"A": 1.0, "B": 1.0}
    t = 0.0
    for k in range(10):                                   # carried: 20 px per frame for 1 s -> never saved
        ok, why = sel.decide({"A": c + 20 * k, "B": c + 20 * k}, ts, t)
        assert not ok
        t += 0.1
    assert "板子还在动" in cc.why_cn(why, n_seen=2, min_views=2, phase="floor")
    p = c + 500
    saved = None
    for k in range(15):                                   # put down: still (0.3 px jitter) -> saved after ~1 s
        ok, _ = sel.decide({"A": p + 0.3 * (k % 2), "B": p}, ts, t)
        if ok and saved is None:
            saved = k
        t += 0.1
    assert saved is not None and 9 <= saved <= 11


def test_capture_config_requires_still_boards_and_tip_is_phase_specific():
    """2026-11-16: intrinsics exposure 10 ms (dark room) -> intrinsics / extrinsics bundles also need a still board."""
    from g1_teleop.config import load_config
    cap = load_config("calibration")["capture"]
    assert cap["exposure_us"]["intrinsics"] == 10000.0
    assert cap["still_s"] == {"intrinsics": 0.5, "extrinsics": 0.5, "floor": 1.0}
    why = "board not still (0.2 s < 0.5 s)"
    assert "放平在地上" in cc.why_cn(why, n_seen=1, min_views=1, phase="floor")
    for phase in ("intrinsics", "extrinsics"):
        txt = cc.why_cn(why, n_seen=1, min_views=1, phase=phase)
        assert "停稳" in txt and "放平在地上" not in txt


def test_1gbe_pacing_policy_and_reuse_intrinsics(tmp_path):
    assert cc.choose_1gbe_capture_pacing(binning=1, fps=10.0, link_mbps=1000, scpd_ticks=None) == (8.0, 7500)
    assert cc.choose_1gbe_capture_pacing(binning=1, fps=5.0, link_mbps=1000, scpd_ticks=None) == (5.0, 7500)
    assert cc.choose_1gbe_capture_pacing(binning=1, fps=10.0, link_mbps=10000, scpd_ticks=None) == (10.0, None)
    assert cc.choose_1gbe_capture_pacing(binning=2, fps=50.0, link_mbps=1000, scpd_ticks=None) == (50.0, None)
    assert cc.choose_1gbe_capture_pacing(binning=1, fps=10.0, link_mbps=10000, scpd_ticks=6000) == (10.0, 6000)

    src = tmp_path / "old_sess"
    (src / "intrinsics" / "0000").mkdir(parents=True)
    dst = tmp_path / "new_sess"
    link = cc.link_reused_intrinsics(dst, src)
    assert link.is_symlink() and link.resolve() == (src / "intrinsics").resolve()
    assert cc.link_reused_intrinsics(dst, src) == link           # idempotent on same target


def test_detect_corners_live_and_unified_dashboard_render(tmp_path):
    src_root = tmp_path / "src"
    write_rendered_session(src_root, n_free=4)
    total_ref = total_live = 0
    last_fb = last_views = last_corners = last_means = None
    for fb in cc.replay_bundles(src_root, "extrinsics"):
        views = cc.to_bgr_views(fb, "none")
        corners, means = {}, {}
        for s, im in views.items():
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            means[s] = float(gray.mean())
            ref_c, _ = cc.C.detect_corners(gray, PATTERN_S, method="robust")
            live_c, _ = cc.detect_corners_live(gray, PATTERN_S, method="robust")
            corners[s] = live_c
            total_ref += int(ref_c is not None)
            total_live += int(live_c is not None)
            if ref_c is not None and live_c is not None:
                assert float(np.median(np.linalg.norm(ref_c - live_c, axis=1))) < 0.05
        last_fb, last_views, last_corners, last_means = fb, views, corners, means
    assert total_ref > 0 and total_live == total_ref

    serials = list(last_fb.camera_serials)
    seen = [s for s, c in last_corners.items() if c is not None]
    for phase in ("intrinsics", "extrinsics", "floor"):
        panel = cc.render_dashboard_panel(
            height=888, width=520, phase=phase, session="test_sess", serials=serials, seen=seen,
            saved_total=3, disp_fps=8.0, cur_exp_us=7000.0, why="new board position", min_views=2,
            still_frac=0.5, per_camera={s: 3 for s in serials}, pair_counts={}, pair_target=8,
            recent_saves=["#0002 [12:00:00] 同框：127+131"], flash_saved=(phase == "extrinsics"),
            saved_label="SAVED #0002 (127+131)")
        sheet = cc.render_unified_sheet(
            views=last_views, corners=last_corners, means=last_means, pattern=PATTERN_S,
            panel_bgr=panel, flash_saved=(phase == "extrinsics"), saved_label="SAVED #0002")
        assert sheet.ndim == 3 and sheet.shape[2] == 3 and sheet.shape[1] == 580 * 2 + 520

