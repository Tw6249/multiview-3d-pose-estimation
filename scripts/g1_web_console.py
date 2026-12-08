#!/usr/bin/env python3
"""多机器人遥操作只读监控页（纯标准库 HTTP + HTML5），由 `teleopctl web`（兼容 `g1ctl web`）启动。

- 只读：显示任务状态、控制器阶段、日志、实时画面、仿真结果与视频；没有任何会启动、停止或向任务发键的接口
  （POST / PUT / DELETE 一律 405）。操作与停止用 `teleopctl`；首要停止手段是硬件手柄（G1: L2+B；Roban: X / 急停）。
- 固定端口：端口被占用时不再悄悄换端口（以前换端口后，VS Code 转发的旧标签页指向空端口，表现为"打不开"）；
  被本监控的旧实例占用（`outputs/launcher/web.pid` 记录）则先停掉它再绑定，被其他程序占用则报错并说明。
- 仓库内 OpenCV `mp4v` 视频在服务端按需转码缓存为浏览器原生支持的 WebM (`VP80`) 供 `<video>` 播放。
Verified: tests/test_g1_launcher.py（HTTP、只读、端口策略、视频 Range）。
"""
from __future__ import annotations

import errno
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Callable
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import g1_launcher as gl  # noqa: E402

VIDEO_CACHE_DIR = gl.RUN / "video_cache"
PID_FILE = gl.RUN / "web.pid"
MONITOR_ID = "g1-monitor"
READ_ONLY_ERROR = "只读监控：本页面不能操作任务。操作用 teleopctl（兼容 g1ctl）；停止用遥控器 L2+B / Roban 手柄 X 或 teleopctl d。"
_TRANSCODE_LOCKS_GUARD = threading.Lock()
_TRANSCODE_LOCKS: dict[str, threading.Lock] = {}

_TRANSCODE_SCRIPT = """
import sys
from pathlib import Path
import cv2

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
cap = cv2.VideoCapture(str(src))
if not cap.isOpened():
    raise RuntimeError(f"无法打开视频: {src}")
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if w <= 0 or h <= 0:
    raise RuntimeError(f"无效视频尺寸: {w}x{h}")
writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"VP80"), float(fps), (w, h))
if not writer.isOpened():
    raise RuntimeError("OpenCV VP80 编码器初始化失败")
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
finally:
    cap.release()
    writer.release()
if not dst.is_file() or dst.stat().st_size == 0:
    raise RuntimeError("WebM 转码输出为空")
"""


def _lock_for_key(key: str) -> threading.Lock:
    with _TRANSCODE_LOCKS_GUARD:
        lock = _TRANSCODE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _TRANSCODE_LOCKS[key] = lock
        return lock


def _default_transcode_webm(src: Path, tmp_dst: Path) -> None:
    gst = shutil.which("gst-launch-1.0")
    if gst:
        res_gst = subprocess.run(
            [
                gst, "-q",
                "filesrc", f"location={src}", "!",
                "decodebin", "!",
                "videoconvert", "!",
                "video/x-raw,format=I420", "!",
                "vp8enc", "deadline=1", "cpu-used=8", "threads=8",
                "target-bitrate=3500000", "keyframe-max-dist=60", "!",
                "webmmux", "!",
                "filesink", f"location={tmp_dst}",
            ],
            capture_output=True, text=True, check=False, timeout=180,
        )
        if res_gst.returncode == 0 and tmp_dst.is_file() and tmp_dst.stat().st_size > 0:
            return
        tmp_dst.unlink(missing_ok=True)

    py = gl.VIS_PY if gl.VIS_PY.exists() else Path(sys.executable)
    res = subprocess.run(
        [str(py), "-c", _TRANSCODE_SCRIPT, str(src), str(tmp_dst)],
        capture_output=True, text=True, check=False, timeout=180,
    )
    if res.returncode != 0:
        msg = (res.stderr or res.stdout or "transcode failed").strip()
        raise RuntimeError(msg[-400:])


def ensure_browser_video(
    src: Path,
    *,
    cache_dir: Path = VIDEO_CACHE_DIR,
    transcode_fn: Callable[[Path, Path], None] | None = None,
) -> Path:
    """Return a browser-playable WebM path for `src`, transcoding & caching `.mp4` on first access."""
    if src.suffix.lower() == ".webm":
        return src
    st = src.stat()
    sig = f"{src.resolve()}:{st.st_mtime_ns}:{st.st_size}"
    digest = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{src.stem}_{digest}.webm"
    if cached.is_file() and cached.stat().st_size > 0:
        return cached

    fn = transcode_fn or _default_transcode_webm
    with _lock_for_key(digest):
        if cached.is_file() and cached.stat().st_size > 0:
            return cached
        tmp = cache_dir / f".{src.stem}_{digest}.{os.getpid()}.tmp.webm"
        try:
            fn(src, tmp)
            os.replace(tmp, cached)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    return cached


def parse_byte_range(range_header: str | None, total_size: int) -> tuple[int, int] | None:
    """Parse an HTTP `Range: bytes=...` header into inclusive `(start, end)` or `None` if invalid."""
    if not range_header or total_size <= 0:
        return None
    val = range_header.strip()
    if not val.startswith("bytes="):
        return None
    spec = val[len("bytes="):].split(",", 1)[0].strip()
    if "-" not in spec:
        return None
    start_s, end_s = spec.split("-", 1)
    try:
        if not start_s:
            suffix = int(end_s)
            if suffix <= 0:
                return None
            start = max(0, total_size - suffix)
            end = total_size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else total_size - 1
    except ValueError:
        return None
    if start < 0 or start >= total_size or end < start:
        return None
    return start, min(end, total_size - 1)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>G1 监控</title>
<style>
  :root {
    --bg: #eceef0; --panel: #f9fafb; --line: #d3d8dd; --line-soft: #e4e7ea;
    --ink: #15181c; --ink-2: #4b535c; --ink-3: #7d858e;
    --field: #ffffff; --field-line: #bfc6cd; --hover: #eef1f3;
    --go: #1d6b52; --red: #c4231c;
    --ok: #1d7a4b; --fail: #b3261e; --led-off: #b5bbc2; --sel: #e3ece8;
    --warn-bg: #fbf1e1; --warn-line: #e2c48f; --warn-ink: #6a4300;
    --log-bg: #101316; --log-ink: #c8d0d8;
    --mono: ui-monospace, "JetBrains Mono", "SFMono-Regular", Menlo, Consolas, "Noto Sans Mono CJK SC", monospace;
    --sans: system-ui, -apple-system, "Segoe UI", "Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei", sans-serif;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #101214; --panel: #171a1d; --line: #2a2f34; --line-soft: #212529;
      --ink: #e2e5e8; --ink-2: #a8afb7; --ink-3: #737b84;
      --field: #0f1113; --field-line: #363c43; --hover: #1e2226;
      --go: #2a8a68; --red: #d6362b;
      --ok: #46b47e; --fail: #e8574e; --led-off: #474d54; --sel: #1d2a25;
      --warn-bg: #2a2115; --warn-line: #5c4520; --warn-ink: #e2b86e;
      --log-bg: #0a0c0e; --log-ink: #c1c9d1;
    }
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; background: var(--bg); color: var(--ink); }
  body { font: 13px/1.5 var(--sans); }
  .num, code { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  code { font-size: 12px; }

  .topbar { position: sticky; top: 0; z-index: 30; display: flex; align-items: stretch;
            background: var(--panel); border-bottom: 1px solid var(--line); min-height: 48px; }
  .brand { display: flex; align-items: center; gap: 8px; padding: 0 16px; border-right: 1px solid var(--line);
           font-weight: 650; font-size: 14px; white-space: nowrap; }
  .brand small { font: 11px var(--mono); color: var(--ink-3); font-weight: 400; border: 1px solid var(--line);
                 border-radius: 2px; padding: 0 5px; }
  .status-strip { display: flex; flex-wrap: wrap; align-items: center; gap: 2px 14px; padding: 6px 16px; flex: 1; min-width: 0; }
  .st { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--ink-3); white-space: nowrap; }
  .st.on { color: var(--ink); }
  .st.bad { color: var(--fail); }
  .led { width: 7px; height: 7px; border-radius: 50%; background: var(--led-off); flex: none; }
  .st.on .led { background: var(--ok); }
  .st.bad .led { background: var(--fail); }
  .st.vision { padding-right: 14px; border-right: 1px solid var(--line-soft); }
  .stopbox { display: flex; flex-direction: column; justify-content: center; padding: 4px 16px; min-width: 210px;
             border-left: 3px solid var(--red); background: color-mix(in srgb, var(--red) 9%, var(--panel)); }
  .stopbox b { color: var(--red); font-size: 13px; letter-spacing: .02em; }
  .stopbox span { font: 11px var(--mono); color: var(--ink-2); }

  @media (max-width: 720px) {
    .topbar { flex-wrap: wrap; position: static; }
    .brand { border-right: 0; min-height: 44px; }
    .stopbox { flex: 1; min-width: 0; }
    .status-strip { order: 3; flex-basis: 100%; border-top: 1px solid var(--line-soft); }
    .tabs { position: static; }
  }
  .banner { margin: 12px 16px 0; padding: 8px 12px; border: 1px solid var(--warn-line); border-left-width: 3px;
            background: var(--warn-bg); color: var(--warn-ink); font-size: 12.5px; display: none; }
  .banner.show { display: block; }

  .layout { display: grid; grid-template-columns: minmax(0, 1.3fr) minmax(0, 1fr); min-height: calc(100vh - 49px); }
  @media (max-width: 1080px) { .layout { grid-template-columns: 1fr; } }
  .left-col { border-right: 1px solid var(--line); min-width: 0; }
  .tabs { display: flex; padding: 0 16px; border-bottom: 1px solid var(--line); background: var(--panel);
          position: sticky; top: 49px; z-index: 20; overflow-x: auto; overflow-y: hidden; }
  .tab { border: 0; border-bottom: 2px solid transparent; background: none; color: var(--ink-3); cursor: pointer;
         padding: 10px 14px 8px; font: 550 13px var(--sans); white-space: nowrap; height: auto; border-radius: 0; }
  .tab:hover { color: var(--ink); background: none; }
  .tab.active { color: var(--ink); border-bottom-color: var(--ink); }
  .pane { padding: 0 0 24px; }

  .sec { display: grid; grid-template-columns: 44px minmax(0, 1fr); border-bottom: 1px solid var(--line-soft); padding: 14px 16px 14px 0; }
  .sec-no { font: 11px var(--mono); color: var(--ink-3); text-align: right; padding: 2px 12px 0 0; }
  .sec-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; margin-bottom: 6px; }
  .sec h3 { margin: 0; font-size: 13.5px; font-weight: 650; }
  .sec-head .aside { font-size: 12px; color: var(--ink-3); }
  .cmdline { margin: 8px 0 0; font-size: 12px; color: var(--ink-3); }
  .cmdline code { color: var(--ink-2); background: var(--field); border: 1px solid var(--line-soft); border-radius: 2px;
                  padding: 0 5px; word-break: break-all; }
  .muted { color: var(--ink-3); font-size: 12px; }
  .spacer { flex: 1; }
  .row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: 6px 0; }

  .readout { border: 1px solid var(--line-soft); background: var(--field); border-radius: 3px; padding: 8px 10px;
             font-size: 12.5px; color: var(--ink-2); overflow-x: auto; }
  .readout.empty { color: var(--ink-3); }
  .kv { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 3px 16px; margin: 0; }
  .kv dt { color: var(--ink-3); font-size: 12px; }
  .kv dd { margin: 0; color: var(--ink); font-family: var(--mono); font-size: 12px; }
  .kv.cols { grid-template-columns: max-content minmax(0, 1fr) max-content minmax(0, 1fr); }
  @media (max-width: 640px) { .kv.cols { grid-template-columns: max-content minmax(0, 1fr); } }
  .readout .title { font-weight: 600; color: var(--ink); margin-bottom: 6px; }
  .readout .title code { font-weight: 400; color: var(--ink-3); font-size: 11.5px; margin-left: 6px; }
  .flag { display: inline-block; font: 600 10.5px var(--mono); padding: 0 5px; border-radius: 2px; margin-right: 6px;
          border: 1px solid currentColor; }
  .flag.ok, .ok { color: var(--ok); }
  .flag.fail, .bad-text { color: var(--fail); }
  .ok, .bad-text { font-weight: 600; }
  table.res { border-collapse: collapse; width: 100%; font-size: 12px; margin-top: 4px; }
  table.res th { text-align: left; font-weight: 500; color: var(--ink-3); padding: 3px 10px 3px 0; border-bottom: 1px solid var(--line-soft); }
  table.res td { font-family: var(--mono); padding: 3px 10px 3px 0; border-bottom: 1px solid var(--line-soft); }
  .guide { margin: 4px 0 10px; padding: 8px 12px 8px 28px; border-left: 3px solid var(--go); background: var(--field); font-size: 12.5px; }
  .tipline { margin: 6px 0; padding: 6px 10px; border: 1px solid var(--line-soft); border-radius: 3px; background: var(--field); }
  .tipline.empty { color: var(--ink-3); }
  .steps { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 8px; }
  .step { padding: 3px 10px; border: 1px solid var(--field-line); border-radius: 12px; font-size: 12px; color: var(--ink-2); }
  .step.done { border-color: var(--ok); color: var(--ok); }
  .step.cur { background: var(--ink); color: var(--panel); border-color: var(--ink); }
  input[type="text"] { height: 26px; padding: 0 8px; border: 1px solid var(--field-line); border-radius: 3px;
                       font: 12.5px var(--mono); background: var(--field); color: var(--ink); width: 180px; }
  button { height: 24px; border: 1px solid var(--field-line); background: var(--field); color: var(--ink); border-radius: 3px;
           padding: 0 9px; font: 550 12px var(--sans); cursor: pointer; }
  button:hover { background: var(--hover); }

  .phase-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; margin: 0 0 8px; }
  .phase-title { font-size: 17px; font-weight: 650; }
  .phase-code { font: 11.5px var(--mono); color: var(--ink-3); }
  .track { display: flex; flex-wrap: wrap; margin: 0 0 10px; border: 1px solid var(--line-soft); border-radius: 3px; overflow: hidden; }
  .track > div { flex: 1 1 0; min-width: 64px; padding: 5px 6px; font-size: 11.5px; text-align: center; color: var(--ink-3);
                 background: var(--field); border-left: 1px solid var(--line-soft); white-space: nowrap; }
  .track > div:first-child { border-left: 0; }
  .track > div.cur { background: var(--ink); color: var(--panel); font-weight: 600; }
  .track > div.cur.track-run { background: var(--go); color: #fff; }
  .track > div.cur.track-off { background: var(--red); color: #fff; }

  .right-col { min-width: 0; }
  .log-panel { position: sticky; top: 49px; height: calc(100vh - 49px); display: flex; flex-direction: column; background: var(--log-bg); }
  @media (max-width: 1080px) { .log-panel { position: static; height: 460px; } }
  .log-head { display: flex; align-items: center; gap: 10px; padding: 8px 12px; border-bottom: 1px solid #22272c; color: #8b949e; font-size: 12px; }
  .log-head b { color: #c8d0d8; font-weight: 600; }
  .log-head select { background: #15191d; border: 1px solid #2c3238; color: #c8d0d8; height: 26px; border-radius: 3px; }
  .log-head label { color: #8b949e; display: inline-flex; gap: 6px; align-items: center; }
  pre.logview { flex: 1; margin: 0; padding: 10px 12px; color: var(--log-ink); background: var(--log-bg);
                font: 12px/1.45 var(--mono); overflow: auto; white-space: pre-wrap; word-break: break-word; }

  .video-box { background: #000; margin-top: 8px; border-radius: 3px; overflow: hidden; display: none; }
  .video-box.show { display: block; }
  .video-box video { width: 100%; max-height: 420px; display: block; background: #000; }
  .video-list { margin-top: 8px; border: 1px solid var(--line-soft); border-radius: 3px; max-height: 280px; overflow-y: auto; background: var(--field); }
  .video-item { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: center; gap: 8px;
                padding: 5px 10px; border-bottom: 1px solid var(--line-soft); font-size: 12.5px; }
  .video-item:last-child { border-bottom: none; }
  .video-item.selected { background: var(--sel); }
  .video-item .name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .tag, .size { font: 11px var(--mono); color: var(--ink-3); }
  .tag { margin-right: 8px; } .size { margin-left: 6px; }
  .video-item .acts { display: flex; gap: 4px; }

  .live { margin-top: 10px; border: 1px solid var(--line-soft); border-radius: 3px; background: #000; display: none; }
  .live.show { display: block; }
  .live-head { display: flex; align-items: center; gap: 10px; padding: 5px 10px; background: var(--panel);
               border-bottom: 1px solid var(--line-soft); font-size: 12px; color: var(--ink-3); }
  .live-head .age { font-family: var(--mono); }
  .live-head .age.stale { color: var(--fail); font-weight: 600; }
  .live img { display: block; width: 100%; height: auto; min-height: 120px; }
  .live a { color: var(--ink-2); }

  .route-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-top: 8px; }
  @media (max-width: 760px) { .route-grid { grid-template-columns: 1fr; } }
  .route-card { border: 1px solid var(--line-soft); background: var(--field); border-radius: 4px; padding: 8px 10px; }
  .route-card.active { border-color: var(--ok); background: var(--sel); }
  .route-head { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-bottom: 4px; }
  .route-head b { font-size: 12.5px; }
  .rbadge { font: 11px var(--mono); padding: 1px 6px; border-radius: 2px; border: 1px solid var(--line); color: var(--ink-2); }
  .rbadge.live { border-color: var(--ok); color: var(--ok); }
  .rbadge.sim { border-color: var(--warn-line); background: var(--warn-bg); color: var(--warn-ink); }
  .route-meta { font: 11.5px var(--mono); color: var(--ink-2); }
  .route-note { font-size: 11.5px; color: var(--ink-3); margin: 3px 0 6px; }
  .route-cmds { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 11.5px; }
  .copy-btn { font: 11px var(--sans); padding: 1px 7px; border: 1px solid var(--field-line); border-radius: 2px;
              background: var(--panel); color: var(--ink-2); cursor: pointer; }
  .copy-btn:hover { background: var(--hover); color: var(--ink); }
</style>
</head>
<body>
<div class="topbar">
  <div class="brand">Teleop 监控 <small>只读</small></div>
  <div class="status-strip">
    <span id="vision-pill" class="st vision"><i class="led"></i><span>视觉 · 检测中</span></span>
    <span id="pills" style="display:contents;"></span>
  </div>
  <div class="stopbox" title="本页面没有任何控制功能">
    <b>停止：遥控器 L2+B / 手柄 X</b>
    <span>终端 teleopctl d · 控制器窗口输入 d</span>
  </div>
</div>

<div class="layout">
  <div class="left-col">
    <div class="tabs">
      <button class="tab active" onclick="switchTab('robot', this)">真机 / 演练</button>
      <button class="tab" onclick="switchTab('sim', this)">离线评测</button>
      <button class="tab" onclick="switchTab('calib', this)">采集与标定</button>
    </div>
    <div id="tmux-banner" class="banner"></div>
    <div id="conn-banner" class="banner">与监控服务的连接断开：页面上的状态已过期。停止不依赖本页面：遥控器 L2+B / 手柄 X 或终端 <code>teleopctl d</code>。</div>

    <div id="tab-robot" class="pane">
      <section class="sec">
        <div class="sec-no">00</div>
        <div>
          <div class="sec-head"><h3>控制路线速查</h3><span class="aside">只读展示 · 终端直接运行 <code>teleopctl</code> 交互切换</span></div>
          <div id="route-grid" class="route-grid"></div>
        </div>
      </section>

      <section class="sec">
        <div class="sec-no">01</div>
        <div>
          <div class="sec-head"><h3>控制器</h3><span id="ctrl-task" class="aside"></span></div>
          <div class="phase-head">
            <span id="ctrl-phase" class="phase-title">控制器未运行</span>
            <span id="ctrl-phase-code" class="phase-code"></span>
          </div>
          <div id="phase-track" class="track"></div>
          <div id="ctrl-cmd" class="cmdline"></div>
          <div id="ctrl-result" class="readout empty" style="margin-top:10px;">本次尚无运行统计</div>
          <div class="cmdline">操作：<code>teleopctl attach</code> 进入窗口（G1: yes→e→x/q；Roban: e→x/q；d=急停）·
            一键向导：<code>teleopctl g1</code> / <code>teleopctl roban</code></div>
        </div>
      </section>

      <section class="sec">
        <div class="sec-no">02</div>
        <div>
          <div class="sec-head"><h3>视觉推流</h3><span class="aside"><code id="stream-bus">/dev/shm/g1_teleop_reference</code></span></div>
          <div id="stream-status" class="muted">未运行</div>
          <div class="live" data-live="stream">
            <div class="live-head"><span>实时画面</span><span class="age"></span><span class="spacer"></span>
              <a href="/live" target="_blank" rel="noopener">新窗口打开</a></div>
            <img alt="" />
          </div>
          <div class="cmdline">启动 / 停止：<code>teleopctl stream [r1|r2|r3|roban]</code> · <code>teleopctl stop stream</code></div>
        </div>
      </section>

      <section class="sec">
        <div class="sec-no">03</div>
        <div>
          <div class="sec-head"><h3>上电前检查</h3><span class="aside">最近一次只读探测</span></div>
          <div id="probe-box" class="readout empty">尚未探测</div>
          <div class="row">
            <span class="cmdline" style="margin:0">运行：<code>teleopctl probe</code></span>
            <span class="spacer"></span>
            <button onclick="loadCpu()">CPU 占用</button>
          </div>
          <div id="cpu-box" class="muted"></div>
        </div>
      </section>
    </div>

    <div id="tab-sim" class="pane" style="display:none;">
      <section class="sec">
        <div class="sec-no">A</div>
        <div>
          <div class="sec-head"><h3>仿真评测结果</h3><span class="aside">仅仿真，不代表实机</span></div>
          <div id="sim-eval-result" class="readout empty">尚未运行</div>
          <div class="cmdline">运行：<code>teleopctl v2p --run &lt;视觉运行名&gt;</code> · <code>teleopctl bench</code> · <code>teleopctl compare</code>（四路线对照）</div>
        </div>
      </section>
      <section class="sec">
        <div class="sec-no">B</div>
        <div>
          <div class="sec-head"><h3>视频</h3><span class="aside">首次播放时转码为 WebM 并缓存</span></div>
          <div class="row" style="justify-content:space-between;">
            <span id="video-now-playing" class="muted">未选择</span>
            <span id="video-transcode-hint" class="muted"></span>
          </div>
          <div id="video-box" class="video-box"><video id="video-player" controls playsinline preload="metadata"></video></div>
          <div id="video-list" class="video-list"></div>
        </div>
      </section>
    </div>

    <div id="tab-calib" class="pane" style="display:none;">
      <section class="sec">
        <div class="sec-no">A</div>
        <div>
          <div class="sec-head"><h3>采集 / 本地预览</h3></div>
          <div id="prev-status" class="muted">未运行</div>
          <div class="live" data-live="preview">
            <div class="live-head"><span>实时画面</span><span class="age"></span><span class="spacer"></span>
              <a href="/live" target="_blank" rel="noopener">新窗口打开</a></div>
            <img alt="" />
          </div>
          <div class="cmdline">运行：<code>teleopctl preview</code> · <code>teleopctl preview --record-raw</code></div>
        </div>
      </section>
      <section class="sec">
        <div class="sec-no">B</div>
        <div>
          <div class="sec-head"><h3>相机标定</h3><span id="calib-status" class="aside">未运行</span></div>
          <div class="row">
            <span class="muted">会话</span>
            <input type="text" id="calib-session" placeholder="默认：当前 / 上次采集" oninput="LAST_CALIB_SIG=''; pollState()" />
          </div>
          <div class="steps" id="calib-steps"></div>
          <ol class="guide" id="calib-guide" style="display:none;"></ol>
          <div id="calib-tip" class="tipline empty">采集运行时，这里显示几台相机看到棋盘、为什么没保存、下一步怎么做。</div>
          <div class="live" data-live="calib">
            <div class="live-head"><span>实时画面（绿框 = 该相机看到完整棋盘）</span><span class="age"></span><span class="spacer"></span>
              <a href="/live" target="_blank" rel="noopener">新窗口打开</a></div>
            <img alt="" />
          </div>
          <div id="calib-progress" class="readout empty">没有会话。</div>
          <div id="calib-report" class="readout empty" style="margin-top:8px;">还没有该会话的求解结果。</div>
          <div class="cmdline">采集：<code>teleopctl calib --phase intrinsics|extrinsics|floor --session &lt;名&gt;</code> ·
            求解：<code>teleopctl calib-solve --session &lt;名&gt; --square-mm &lt;实测&gt; --thickness-mm &lt;实测&gt;</code></div>
        </div>
      </section>
    </div>
  </div>

  <div class="right-col">
    <div class="log-panel">
      <div class="log-head">
        <b>日志</b>
        <select id="log-select" onchange="setLog(this.value)"></select>
        <span class="spacer"></span>
        <label><input type="checkbox" id="chk-autoscroll" checked /> 跟随末尾</label>
      </div>
      <pre id="log-view" class="logview">等待日志…</pre>
    </div>
  </div>
</div>

<script>
let STATE = null;
let ACTIVE_LOG = 'ctrl';
let LAST_VIDEO_REL = '';
let LAST_VIDEOS_SIG = '';
let LAST_CALIB_SIG = '';
let LAST_ROUTES_SIG = '';
let LOG_OPTS_DONE = false;
const PHASES = [
  ['WAIT_STATE', '等待状态'], ['RAMP', '上力'], ['STANCE', '站姿'], ['CLUTCH', '进入跟随'],
  ['TRACK', '跟随'], ['UNCLUTCH', '退出跟随'], ['SOFT_STOP', '卸力'], ['DAMPING', '阻尼'],
];
const CALIB_PHASE_CN = {intrinsics: '内参', extrinsics: '外参', floor: '地面', binning_pair: 'binning 配对'};

function $(id) { return document.getElementById(id); }
function esc(s) {
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
function fx(v, n) { const x = Number(v); return Number.isFinite(x) ? x.toFixed(n) : '—'; }
function flag(ok) { return ok ? '<span class="flag ok">OK</span>' : '<span class="flag fail">FAIL</span>'; }
function kv(rows, cls='') {
  return `<dl class="kv ${cls}">` + rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('') + '</dl>';
}
function setReadout(id, html, empty=false) {
  const el = $(id);
  el.classList.toggle('empty', empty);
  if (el.innerHTML !== html) el.innerHTML = html;
}
function switchTab(name, btn) {
  for (const t of ['robot', 'sim', 'calib']) $('tab-' + t).style.display = (t === name ? 'block' : 'none');
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
}
function setLog(name) { ACTIVE_LOG = name; $('log-select').value = name; pollState(); }
function clock(t) { return t ? new Date(t * 1000).toLocaleTimeString('zh-CN', {hour12: false}) : ''; }
function taskLine(t) {
  if (!t) return '';
  if (t.running) return `运行中 · ${clock(t.started_unix)} 启动`;
  if (t.exit_code !== null && t.exit_code !== undefined) return `已退出（码 ${t.exit_code}）· ${clock(t.started_unix)} 启动`;
  return '';
}

async function loadCpu() {
  try {
    const res = await (await fetch('/api/cpu')).json();
    const rows = res.rows || [];
    $('cpu-box').innerHTML = rows.length
      ? 'CPU top 4　' + rows.map(r => `${esc(r[1])} <span class="num">${fx(r[0], 0)}%</span>`).join('　')
      : '无法读取 CPU 占用';
  } catch (e) { $('cpu-box').textContent = '无法读取 CPU 占用'; }
}

function copyCmd(btn, cmd) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(cmd).then(() => {
      const orig = btn.textContent;
      btn.textContent = '已复制';
      setTimeout(() => { btn.textContent = orig; }, 1200);
    }).catch(() => {});
  }
}

function renderRoutes(st) {
  const routes = st.routes || [];
  const activeId = (st.vision && st.vision.running) ? st.vision.route : null;
  const sig = JSON.stringify([activeId, routes.map(r => r.id)]);
  if (sig === LAST_ROUTES_SIG) return;
  LAST_ROUTES_SIG = sig;
  $('route-grid').innerHTML = routes.map(r => {
    const on = activeId === r.id;
    const bcls = on ? 'live' : (r.sim_only ? 'sim' : 'live');
    const btxt = on ? '当前运行' : r.badge;
    return `<div class="route-card ${on ? 'active' : ''}">`
      + `<div class="route-head"><b>${esc(r.num)}) ${esc(r.short)}</b> <code>${esc(r.id)}</code> `
      + `<span class="rbadge ${bcls}">${esc(btxt)}</span></div>`
      + `<div class="route-meta">${esc(r.metrics)}</div>`
      + `<div class="route-note">${esc(r.caution)}</div>`
      + `<div class="route-cmds"><code>${esc(r.cmd_go)}</code>`
      + `<button class="copy-btn" onclick="copyCmd(this, '${esc(r.cmd_go)}')">复制向导</button>`
      + `<button class="copy-btn" onclick="copyCmd(this, '${esc(r.cmd_stream)}')">复制推流</button></div>`
      + `</div>`;
  }).join('');
}

function renderPhaseTrack(ctrl) {
  const cur = ctrl.running ? ctrl.phase : null;
  const html = PHASES.map(([code, label]) => {
    let cls = '';
    if (code === cur) cls = 'cur' + (code === 'TRACK' ? ' track-run' : code === 'DAMPING' ? ' track-off' : '');
    return `<div class="${cls}" title="${code}">${label}</div>`;
  }).join('');
  if ($('phase-track').innerHTML !== html) $('phase-track').innerHTML = html;
}

function renderCalib(st) {
  const c = st.calib || {}, run = st.running || {};
  $('calib-status').textContent = run.calib ? `采集中 · ${CALIB_PHASE_CN[c.phase] || c.phase || ''}`
                                : (run.calib_solve ? '求解中…（几十秒到几分钟）' : '未运行');
  const tip = $('calib-tip');
  if (c.tip) { tip.textContent = c.tip; tip.classList.remove('empty'); }
  else if (run.calib) { tip.textContent = '正在打开相机…（首次需要几秒）'; tip.classList.remove('empty'); }
  const guide = (st.calib_guide || {})[c.phase] || [];
  $('calib-guide').style.display = run.calib && guide.length ? 'block' : 'none';
  const gh = guide.map(t => `<li>${esc(t)}</li>`).join('');
  if ($('calib-guide').innerHTML !== gh) $('calib-guide').innerHTML = gh;

  const prog = c.session;
  const sig = JSON.stringify([prog, c.phase]);
  if (sig !== LAST_CALIB_SIG) {
    LAST_CALIB_SIG = sig;
    if (!prog) {
      $('calib-steps').innerHTML = '';
      setReadout('calib-progress', $('calib-session').value.trim() ? '会话名只能用字母、数字、_ . -' : '没有会话。', true);
    } else {
      const sug = prog.suggested || {}, ph = prog.phases || {}, xp = prog.extrinsics_pairs;
      const done = k => k === 'intrinsics'
        ? (Object.keys(ph.intrinsics.per_camera).length > 0 && Math.min(...Object.values(ph.intrinsics.per_camera)) >= (sug.intrinsics || 0))
        : (k === 'extrinsics' && xp) ? xp.ready : ph[k].bundles >= (sug[k] || 1);
      const pcn = k => k.split('-').map(x => x.slice(-3)).join('-');
      $('calib-steps').innerHTML = ['intrinsics', 'extrinsics', 'floor'].map((k, i) =>
        `<span class="step ${done(k) ? 'done' : ''} ${k === c.phase && run.calib ? 'cur' : ''}">${i + 1}. ${CALIB_PHASE_CN[k]} ${done(k) ? '✓' : ''}</span>`).join('')
        + `<span class="step ${prog.ready_to_solve ? 'done' : ''}">4. 求解</span>`;
      if (!prog.exists) {
        setReadout('calib-progress', `会话 <code>${esc(prog.session)}</code> 还没有任何数据。`, true);
      } else {
        const camCell = n => `<span class="${n >= (sug.intrinsics || 0) ? 'ok' : 'bad-text'}">${n}</span>`;
        let html = `<div class="title">会话进度<code>data/calib_capture/${esc(prog.session)}</code></div><table class="res"><thead><tr><th>阶段</th><th>已存组数</th><th>建议</th><th>各相机看到棋盘的张数</th></tr></thead><tbody>`;
        for (const k of ['intrinsics', 'extrinsics', 'floor']) {
          const pc = ph[k].per_camera;
          const per = Object.keys(pc).sort().map(sn => `${esc(sn.slice(-3))}:${k === 'intrinsics' ? camCell(pc[sn]) : pc[sn]}`).join(' ');
          html += `<tr><td>${CALIB_PHASE_CN[k]}</td><td class="${done(k) ? 'ok' : ''}">${ph[k].bundles}</td><td>≥${sug[k]}${k === 'intrinsics' ? ' /台' : ''}</td><td>${per || '—'}</td></tr>`;
        }
        html += '</tbody></table>';
        if (xp && ph.extrinsics.bundles) {
          const pr = Object.entries(ph.extrinsics.pairs || {}).sort().map(([k, n]) =>
            `<span class="${n >= xp.target ? 'ok' : ''}">${esc(pcn(k))}:${n}</span>`).join(' ');
          html += `<div style="margin-top:6px">外参相机对同框（目标：每台相机和 ≥2 台各 ≥${xp.target} 组）：${pr}</div>`;
          html += xp.ready ? '<div class="ok">外参够了。</div>'
            : `<div class="bad-text">还缺：${xp.todo.map(([k, n]) => `${esc(pcn(k))} ${n}/${xp.target}`).join('，')}（棋盘转到这两台中间，板面朝斜上方）</div>`;
        }
        html += prog.ready_to_solve ? '<div class="ok" style="margin-top:6px">数量都达到建议值，可以求解。</div>'
              : (prog.can_solve ? '<div class="muted" style="margin-top:6px">三个阶段都有数据，已可尝试求解；未达建议值时门禁更容易不通过。</div>' : '');
        setReadout('calib-progress', html);
      }
    }
  }

  if (run.calib_solve) return;
  const r = c.report;
  if (!r) { setReadout('calib-report', '还没有该会话的求解结果。', true); return; }
  const rows = (r.gates || []).map(g => `<tr><td>${esc(g.gate)}</td><td>${esc(g.camera || '')}</td><td>${fx(g.value, 3)}</td><td>${fx(g.limit, 2)}</td><td>${flag(g.passed)}</td></tr>`).join('');
  const worst = (r.worst_views || []).map(v => `<li><code>${esc(v.bundle)}</code> ${esc(v.serial)}：${fx(v.final_rmse_px, 2)} px</li>`).join('');
  setReadout('calib-report',
    `<div class="title">${r.passed ? '<span class="ok">门禁全部通过</span>' : '<span class="bad-text">门禁未通过，未写出相机标定文件</span>'}<code>${esc(r.dir)}</code></div>`
    + `<table class="res"><thead><tr><th>门禁</th><th>相机</th><th>数值</th><th>上限</th><th></th></tr></thead><tbody>${rows}</tbody></table>`
    + (r.full_body_cameras_at_target != null ? `<div style="margin-top:6px">原点处全身可见相机数：<b>${esc(r.full_body_cameras_at_target)}</b>（未考虑遮挡）</div>` : '')
    + (worst ? `<div style="margin-top:6px">误差最大的画面：<ul>${worst}</ul></div>` : '')
    + (r.passed ? '<div class="muted" style="margin-top:6px">如需启用新标定，需要手动更新 configs/assets.json 中 calib_rig_bin2 / calib_rig_full 的路径和 sha256。</div>' : ''));
}

function playVideo(relPath) {
  LAST_VIDEO_REL = relPath;
  $('video-now-playing').innerHTML = `<code>${esc(relPath)}</code>`;
  $('video-transcode-hint').textContent = '加载 / 转码中…';
  $('video-box').classList.add('show');
  const vid = $('video-player');
  vid.oncanplay = () => { $('video-transcode-hint').textContent = 'WebM / VP8'; };
  vid.onerror = () => { $('video-transcode-hint').textContent = '加载失败，可下载原文件'; };
  vid.src = '/api/video?path=' + encodeURIComponent(relPath);
  vid.load();
  vid.play().catch(() => {});
  renderVideos(STATE ? STATE.videos : []);
}
function renderVideos(videos) {
  const box = $('video-list');
  const sig = JSON.stringify((videos || []).map(v => [v.rel_path, v.mtime])) + '|' + LAST_VIDEO_REL;
  if (sig === LAST_VIDEOS_SIG) return;
  LAST_VIDEOS_SIG = sig;
  if (!videos || !videos.length) { box.innerHTML = '<div class="video-item muted">暂无视频</div>'; return; }
  box.innerHTML = videos.map(v => {
    const mb = (v.size_bytes / (1024 * 1024)).toFixed(1);
    const sel = v.rel_path === LAST_VIDEO_REL ? ' selected' : '';
    const qp = esc(encodeURIComponent(v.rel_path));
    return `<div class="video-item${sel}">
      <span class="name" title="${esc(v.rel_path)}"><span class="tag">${esc(v.category)}</span>${esc(v.name)}<span class="size">${mb} MB</span></span>
      <span class="acts">
        <button onclick="playVideo('${esc(v.rel_path)}')">播放</button>
        <a href="/api/video?path=${qp}&download=1" download><button type="button">下载</button></a>
      </span>
    </div>`;
  }).join('');
}

let LIVE_BUSY = false;
function renderLive(st) {
  const run = st.running || {}, lv = st.live_view || {};
  for (const box of document.querySelectorAll('.live')) {
    const on = Boolean(run[box.dataset.live]);
    box.classList.toggle('show', on);
    if (!on) continue;
    const age = box.querySelector('.age');
    if (!lv.exists) { age.textContent = '等待第一帧…'; age.classList.remove('stale'); }
    else {
      age.textContent = lv.stale ? `${fx(lv.age_s, 1)} s 未更新` : `${fx(lv.age_s, 1)} s 前更新`;
      age.classList.toggle('stale', Boolean(lv.stale));
    }
  }
}
function liveLoop() {
  const boxes = [...document.querySelectorAll('.live.show')].filter(b => b.offsetParent !== null);
  if (!boxes.length || LIVE_BUSY || !(STATE && STATE.live_view && STATE.live_view.exists)) { setTimeout(liveLoop, 200); return; }
  LIVE_BUSY = true;
  const img = new Image();
  const done = () => { LIVE_BUSY = false; setTimeout(liveLoop, 100); };
  img.onload = () => { for (const b of boxes) b.querySelector('img').src = img.src; done(); };
  img.onerror = done;
  img.src = '/api/live.jpg?t=' + Date.now();
}

function renderState(st) {
  STATE = st;
  const run = st.running || {}, tasks = st.tasks || {};
  if (!LOG_OPTS_DONE) {
    LOG_OPTS_DONE = true;
    $('log-select').innerHTML = Object.entries(st.names || {}).map(([k, l]) => `<option value="${esc(k)}">${esc(l)}</option>`).join('');
    $('log-select').value = ACTIVE_LOG;
  }
  const tb = $('tmux-banner');
  tb.classList.toggle('show', !(st.tmux && st.tmux.available));
  tb.textContent = (st.tmux && st.tmux.hint) ? st.tmux.hint + ' 没有 tmux 时这里看不到任何任务状态。' : '';

  const pillsHtml = Object.entries(st.names || {}).map(([k, label]) => {
    const t = tasks[k] || {};
    const bad = !t.running && t.exit_code !== null && t.exit_code !== undefined && t.exit_code !== 0;
    return `<span class="st ${t.running ? 'on' : (bad ? 'bad' : '')}" title="${esc(taskLine(t))}"><i class="led"></i>${esc(label)}</span>`;
  }).join('');
  if ($('pills').innerHTML !== pillsHtml) $('pills').innerHTML = pillsHtml;

  const vis = st.vision || {};
  let vcls = '', vtxt = '视觉 · 未运行';
  const rtag = vis.route ? ` <code style="margin-left:4px;">${esc(vis.route)}</code>` : '';
  if (vis.running && vis.tracking_frac !== null) {
    vcls = vis.status === 'tracking' ? 'on' : 'bad';
    vtxt = `视觉 · ${esc(vis.status)} <span class="num">${fx(vis.tracking_frac * 100, 0)}%</span>${rtag}`;
  } else if (vis.running) { vtxt = `视觉 · 初始化${rtag}`; }
  $('vision-pill').className = 'st vision ' + vcls;
  $('vision-pill').innerHTML = `<i class="led"></i><span>${vtxt}</span>`;
  if ($('stream-bus') && vis.bus_display) $('stream-bus').textContent = vis.bus_display;
  renderRoutes(st);
  const rlabel = vis.route_label ? ` · ${esc(vis.route_label)}` : '';
  $('stream-status').innerHTML = run.stream
    ? (vis.ready ? '<span class="ok">就绪</span> · 共享内存更新中' : '启动中…') + `${rlabel} · ${esc(taskLine(tasks.stream))}`
    : (esc(taskLine(tasks.stream)) || '未运行');

  const ctrl = st.ctrl || {};
  $('ctrl-phase').textContent = ctrl.running ? ctrl.phase_cn : '控制器未运行';
  const left = ctrl.deadline_left_s;
  $('ctrl-phase-code').textContent = (ctrl.running && ctrl.phase ? ctrl.phase : '')
    + (ctrl.running && left != null && !['DAMPING', 'SOFT_STOP'].includes(ctrl.phase)
       ? `   定时停止：还剩 ${Math.max(0, Math.round(left))} s` : '');
  $('ctrl-task').textContent = taskLine(tasks.ctrl);
  const tc = tasks.ctrl || {};
  const cmd = (tc.running || (tc.exit_code !== null && tc.exit_code !== undefined)) ? tc.cmd : '';
  const cmdHtml = cmd ? `命令：<code>${esc(cmd)}</code>` : '';
  if ($('ctrl-cmd').innerHTML !== cmdHtml) $('ctrl-cmd').innerHTML = cmdHtml;
  renderPhaseTrack(ctrl);
  if (ctrl.parsed_result) {
    const s = ctrl.parsed_result;
    const cyc = s.cycle_deviation_ms_mean_p99_p999_max || [0,0,0,0];
    const pol = s.policy_ms_p50_p99_max || [0,0,0];
    const tilt = s.tilt_deg_p50_p99_max || [0,0,0];
    setReadout('ctrl-result',
      `<div class="title">上次运行<code>${esc(s._file_name || '')}</code></div>`
      + kv([
          ['stage', esc(s.stage)], ['policy', esc(s.policy)],
          ['时长', `${esc(s.wall_s)} s`], ['结束原因', esc(s.damping_reason)],
          ['周期偏差 mean / p99.9', `${fx(cyc[0], 3)} / ${fx(cyc[2], 2)} ms`], ['策略耗时 p99', `${fx(pol[1], 1)} ms`],
          ['最大倾角', `${fx(tilt[2], 1)}°`],
        ], 'cols'));
  } else if (ctrl.running) {
    setReadout('ctrl-result', '运行中（统计在控制器退出后写出）', true);
  }

  if (run.probe) setReadout('probe-box', '探测中…', true);
  else if (st.probe && st.probe.parsed) {
    const pr = st.probe.parsed, errs = pr.motor_error_joints || [];
    let html = kv([
      ['lowstate', `${flag(pr.lowstate_hz > 900)}<span class="num">${fx(pr.lowstate_hz, 0)} Hz</span>`],
      ['CRC 错误', `${flag(pr.lowstate_crc_bad === 0)}${esc(pr.lowstate_crc_bad)}`],
      ['电机故障', `${flag(!errs.length)}${errs.length ? esc(errs.join(', ')) : '无'}`],
      ['最高温', `${flag((pr.max_motor_temp_c || 0) < 60)}${esc(pr.max_motor_temp_c)} °C`],
      ['倾角', `${flag((pr.tilt_deg || 0) < 10)}${esc(pr.tilt_deg)}°`],
      ['准入', pr.ready ? '<span class="ok">通过</span>' : '<span class="bad-text">不通过</span>'],
      ['ai 服务', pr.ai_active ? '仍在运行 → 吊架阶段加 --release-mode' : '已释放'],
    ]);
    if (pr.fault) html += `<div class="bad-text" style="margin-top:6px;">${esc(pr.fault)}</div>`;
    setReadout('probe-box', html);
  }

  const se = st.sim_eval || {};
  if (se.running) setReadout('sim-eval-result', '运行中…（见右侧日志）', true);
  else if (se.parsed && se.parsed.data) {
    const meta = se.parsed, d = meta.data;
    const playBtn = meta.video_rel ? ` <button style="margin-left:8px;" onclick="playVideo('${esc(meta.video_rel)}')">播放对比视频</button>` : '';
    if (meta.kind === 'v2p') {
      const r = d.result || {}, tilt = r.tilt_deg || {}, rmse = r.joint_rmse_rad || {}, sh = r.shake_index_deg || {};
      setReadout('sim-eval-result',
        `<div class="title">闭环仿真<code>${esc(r.vision_run || '')}</code>${playBtn}</div>`
        + kv([
            ['plant', esc(r.plant_variant)], ['rate / vel', `${esc(r.max_target_rate_rad_s)} / ${esc(r.joint_vel_scale)}`],
            ['存活', `${r.survived ? '<span class="ok">是</span>' : '<span class="bad-text">否</span>'} · ${esc(r.primary_reason || '全程完成')}`],
            ['跟踪时长', `${fx(r.tracked_seconds || 0, 1)} s`],
            ['关节 RMSE', `${fx(rmse.at_best_lag || 0, 4)} rad`], ['倾角 p95 / max', `${fx(tilt.p95 || 0, 1)}° / ${fx(tilt.max || 0, 1)}°`],
            ['高频抖动 p90', `${fx(sh.p90 || 0, 3)}°`],
          ], 'cols'));
    } else if (d.variants) {
      let rows = '';
      for (const [vn, vr] of Object.entries(d.variants || {})) {
        const a = vr.aggregate || {};
        rows += `<tr><td><code>${esc(vn)}</code></td><td>${esc(a.survived)}</td><td>${esc(a.mean_path_ratio_survived)}</td>`
             + `<td>${esc(a.mean_tilt_p95_survived)}°</td><td>${esc(a.mean_shake_p95_survived)}°</td><td>${esc(a.mean_lag_ms_survived)} ms</td></tr>`;
      }
      setReadout('sim-eval-result',
        `<div class="title">四路线离线对照<code>smpl_sonic_benchmark</code></div>`
        + `<table class="res"><thead><tr><th>变体</th><th>存活</th><th>路径比</th><th>倾角 p95</th><th>抖动 p95</th><th>滞后</th></tr></thead><tbody>${rows}</tbody></table>`);
    } else {
      let rows = '';
      for (const [m, eps] of Object.entries(d.results || {})) {
        for (const [ep, r] of Object.entries(eps || {})) {
          rows += `<tr><td>${esc(m)}</td><td>${esc(ep)}</td><td>${r.completed ? '<span class="ok">ok</span>' : '<span class="bad-text">fail</span>'}</td>`
               + `<td>${esc(r.rmse_rad)}</td><td>${esc(r.tilt_p95_deg)}°</td><td>${esc(r.shake_p95_deg)}°</td><td>${esc(r.final_phase || '')}</td></tr>`;
        }
      }
      setReadout('sim-eval-result',
        `<div class="title">步态基准<code>${esc(d.policy)} · ${esc(d.plant_variant)}</code></div>`
        + `<table class="res"><thead><tr><th>mode</th><th>episode</th><th>完成</th><th>RMSE rad</th><th>倾角 p95</th><th>抖动 p95</th><th>末相位</th></tr></thead><tbody>${rows}</tbody></table>`);
    }
  }

  $('prev-status').textContent = taskLine(tasks.preview) || '未运行';
  renderCalib(st);
  renderVideos(st.videos || []);
  renderLive(st);

  const lv = $('log-view');
  const txt = (st.log && st.log.text) || '';
  if (lv.textContent !== txt) {
    lv.textContent = txt || '（暂无输出）';
    if ($('chk-autoscroll').checked) lv.scrollTop = lv.scrollHeight;
  }
}

async function pollState() {
  try {
    const cs = $('calib-session').value.trim();
    const r = await fetch(`/api/state?log=${encodeURIComponent(ACTIVE_LOG)}&calib_session=${encodeURIComponent(cs)}`);
    if (!r.ok) throw new Error(String(r.status));
    renderState(await r.json());
    $('conn-banner').classList.remove('show');
  } catch (e) {
    $('conn-banner').classList.add('show');
  }
}

pollState();
setInterval(pollState, 1000);
liveLoop();
</script>
</body>
</html>
"""


LIVE_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>G1 实时画面</title>
<style>
  html, body { margin: 0; height: 100%; background: #0b0d0f; color: #8b949e;
               font: 12px ui-monospace, Menlo, Consolas, monospace; }
  body { display: flex; flex-direction: column; }
  .bar { display: flex; gap: 14px; padding: 6px 12px; border-bottom: 1px solid #22272c; }
  .bar .stale { color: #e8574e; font-weight: 600; }
  .stage { flex: 1; display: flex; align-items: center; justify-content: center; min-height: 0; }
  img { max-width: 100%; max-height: 100%; object-fit: contain; }
</style>
</head>
<body>
<div class="bar"><span>G1 实时画面</span><span id="age">连接中…</span></div>
<div class="stage"><img id="img" alt="" /></div>
<script>
let lastOk = 0;
function tick() {
  const img = new Image();
  img.onload = () => { document.getElementById('img').src = img.src; lastOk = Date.now(); setTimeout(tick, 100); };
  img.onerror = () => setTimeout(tick, 500);
  img.src = '/api/live.jpg?t=' + Date.now();
}
setInterval(async () => {
  const el = document.getElementById('age');
  try {
    const st = await (await fetch('/api/state?log=stream')).json();
    const lv = st.live_view || {};
    if (!lv.exists) { el.textContent = '无画面：视觉推流 / 预览未运行'; el.className = ''; }
    else { el.textContent = lv.stale ? `${lv.age_s.toFixed(1)} s 未更新` : `${lv.age_s.toFixed(1)} s 前更新`;
           el.className = lv.stale ? 'stale' : ''; }
  } catch (e) { el.textContent = '控制台连接断开'; el.className = 'stale'; }
}, 1000);
tick();
</script>
</body>
</html>
"""


def make_handler(video_cache_dir: Path = VIDEO_CACHE_DIR) -> type[BaseHTTPRequestHandler]:
    class MonitorHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, code: int, payload: dict, extra_headers: dict | None = None) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, page: str) -> None:
            body = page.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _serve_file(self, path: Path, content_type: str, *, download_name: str | None = None) -> None:
            total = path.stat().st_size
            rng = parse_byte_range(self.headers.get("Range"), total) if not download_name else None
            if self.headers.get("Range") and rng is None and not download_name:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{total}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if rng is not None:
                start, end = rng
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            else:
                start, length = 0, total
                self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                rem = length
                while rem > 0:
                    chunk = f.read(min(65536, rem))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    rem -= len(chunk)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in {"/", "/index.html"}:
                self._send_html(HTML_PAGE)
                return
            if parsed.path == "/live":
                self._send_html(LIVE_PAGE)
                return
            if parsed.path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "service": MONITOR_ID, "pid": os.getpid(), "read_only": True})
                return
            if parsed.path == "/api/live.jpg":
                try:
                    data = gl.LIVE_JPG.read_bytes()
                except OSError:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "没有实时画面（视觉推流 / 预览未运行）"})
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            if parsed.path == "/api/state":
                log_name = (qs.get("log") or ["ctrl"])[0]
                calib_session = (qs.get("calib_session") or [""])[0]
                self._send_json(HTTPStatus.OK, gl.get_console_state(log_name=log_name, calib_session=calib_session))
                return
            if parsed.path == "/api/cpu":
                self._send_json(HTTPStatus.OK, {"rows": gl.top_cpu()})
                return
            if parsed.path == "/api/video":
                rel = unquote((qs.get("path") or [""])[0])
                src = gl.resolve_safe_video_path(rel)
                if src is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "视频不存在或路径非法"})
                    return
                if (qs.get("download") or ["0"])[0] == "1":
                    ctype = "video/webm" if src.suffix.lower() == ".webm" else "video/mp4"
                    self._serve_file(src, ctype, download_name=src.name)
                    return
                try:
                    playable = ensure_browser_video(src, cache_dir=video_cache_dir)
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"转码失败: {exc}"})
                    return
                self._serve_file(playable, "video/webm")
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

        def _read_only(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length:
                self.rfile.read(min(length, 1_000_000))
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"ok": False, "error": READ_ONLY_ERROR},
                            {"Allow": "GET, HEAD"})

        do_POST = do_PUT = do_DELETE = do_PATCH = _read_only

    return MonitorHandler


class _MonitorServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _read_pid_file(pid_file: Path) -> tuple[int, int] | None:
    try:
        pid_s, port_s = pid_file.read_text(encoding="utf-8").split()[:2]
        return int(pid_s), int(port_s)
    except (OSError, ValueError):
        return None


def _is_monitor_process(pid: int) -> bool:
    """True only for a live process whose command line is this monitor (never kills anything else)."""
    try:
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    joined = b" ".join(argv)
    return (b"g1_web_console" in joined or ((b"teleopctl" in joined or b"g1ctl" in joined) and b"web" in argv)
            or (b"g1_launcher" in joined and b"--web" in argv))


def _stop_stale_monitor(port: int, pid_file: Path, wait_s: float = 3.0) -> int | None:
    """SIGTERM the previous monitor recorded in `pid_file` for this port; returns its pid when one was stopped."""
    rec = _read_pid_file(pid_file)
    if rec is None or rec[1] != port or rec[0] == os.getpid() or not _is_monitor_process(rec[0]):
        return None
    pid = rec[0]
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return None
    t_end = time.time() + wait_s
    while time.time() < t_end and _is_monitor_process(pid):
        time.sleep(0.05)
    return pid


def bind_web_server(host: str = "127.0.0.1", port: int = 8765, *, pid_file: Path = PID_FILE,
                    video_cache_dir: Path = VIDEO_CACHE_DIR) -> tuple[ThreadingHTTPServer, int | None]:
    """Bind exactly `port` (no silent fallback: a forwarded browser tab must keep pointing at the right server).
    A previous instance of this monitor still holding the port (recorded in `pid_file`) is stopped first; anything
    else holding it raises OSError with an explanation. Returns (server, pid of the stopped old monitor or None)."""
    handler = make_handler(video_cache_dir=video_cache_dir)
    try:
        return _MonitorServer((host, port), handler), None
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE or port == 0:
            raise
    old = _stop_stale_monitor(port, pid_file)
    if old is not None:
        for _ in range(40):
            try:
                return _MonitorServer((host, port), handler), old
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                time.sleep(0.05)
    raise OSError(errno.EADDRINUSE,
                  f"端口 {port} 被其他程序占用（不是记录在 {pid_file} 的 Teleop 监控）。"
                  f"查看占用者：ss -ltnp 'sport = :{port}'；或换端口：teleopctl web --port {port + 1}")


def run_web(host: str = "127.0.0.1", port: int = 8765, *, pid_file: Path = PID_FILE) -> int:
    try:
        srv, old = bind_web_server(host=host, port=port, pid_file=pid_file)
    except OSError as exc:
        print(f"无法启动 Teleop 监控（{host}:{port}）：{exc.strerror or exc}", file=sys.stderr)
        return 1
    actual_port = srv.server_address[1]
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(f"{os.getpid()} {actual_port}\n", encoding="utf-8")
    if old is not None:
        print(f"已停止占用端口 {actual_port} 的旧监控进程（pid {old}）。", flush=True)
    print(f"Teleop 监控（只读）已启动: http://{host}:{actual_port}", flush=True)
    print(f"本页面不能控制机器人。{gl.STOP_HINT}", flush=True)
    if not gl.tmux_bin():
        print(gl.TMUX_INSTALL_HINT, flush=True)

    def _on_sig(*_):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGHUP, _on_sig)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        rec = _read_pid_file(pid_file)
        if rec is not None and rec[0] == os.getpid():
            pid_file.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    from scripts.teleopctl import main as _teleopctl_main
    raise SystemExit(_teleopctl_main(["web", *sys.argv[1:]]))
