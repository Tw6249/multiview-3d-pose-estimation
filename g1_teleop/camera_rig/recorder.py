"""Ported from scripts/stream_recorder.py (git 97c45ce + working tree 2026-11-11). Changes: the design is kept
(background writer thread, bounded queue, drops counted in a summary, writer errors re-raised at close), but it records
the raw synchronised camera data (every FrameBundle field) instead of the MJPG display window; dropped bundles are also
written into the index (never silent); adds the replay side.

Raw synchronised recording and deterministic replay of FrameBundles (重构方案 §6.1 "四目同步录制回放器").

Format "g1_teleop.raw_bundles", version 1: one directory with
  meta.json          written when recording starts (status "recording") and rewritten atomically at close (status
                     "closed" + counters). Keys: format, format_version, camera_serials, pixel_format, height, width,
                     channels, frame_bytes, image_shape, fps, binning, exposure_us, gains_db, trigger_mode,
                     calibration {asset, sha256}, software {package, version, python, numpy}, created_utc,
                     host_time_start_s, status, counters, extra.
  index.jsonl        one JSON object per line, in submission (seq) order:
                       recorded: {"seq", "k", "t_capture_s", "t_host_rx_s", "dev_timestamps_s": [s | null],
                                  "valid": [bool], "offsets": [bytes per camera], "exposure_us"}
                       dropped:  {"seq", "dropped": reason, "t_capture_s", "t_host_rx_s"}
                     k = ordinal of the recorded bundle; floats are written with repr (exact round trip), NaN as null.
  cam_<serial>.raw   one append-only file per camera; fixed frame size frame_bytes = H * W * channels (BayerRG8 /
                     Mono8: 1, BGR8: 3); frame k at offset k * frame_bytes. Invalid views are written as the zero
                     image the bundle carries, so every file holds exactly one frame per recorded bundle.
  Rate: 4 x 812 x 620 x 60 Hz = 120.8 MB/s for BayerRG8 with 2x2 binning (4 x 1624 x 1240 x 60 Hz = 483 MB/s full).

RawRecorder(out_dir, ...).submit(bundle) -> bool
  Input:   FrameBundles of one camera set / pixel format / image size, in seq order (the capture session's sink).
  Output:  the directory above. submit() never blocks: a bundle that finds the bounded queue full is dropped,
           counted and written to the index as {"dropped": "writer_queue_full"}; a bundle that does not match the
           recording's format is written as {"dropped": "format_mismatch"}.
  Failure: FileExistsError if out_dir already holds a recording (never overwritten); a writer-thread I/O error is
           re-raised by close() as RecorderError (meta.json records it).
RawReplay(path).bundles(realtime=False) -> Iterator[FrameBundle]
  Output:  the recorded bundles in recorded order, bit-identical in every field (seq, both times, images, mask, device
           timestamps incl. NaN, serials, pixel format, exposure). realtime=True paces by the recorded device-time
           spacing (t_capture_s) divided by `speed`; restamp_host_time=True replaces t_host_rx_s by the replay host
           time (then NOT bit-identical; for live-like ages). Dropped markers are skipped and listed in dropped;
           index lines that do not parse or point past the end of a raw file (crash during recording) are skipped
           and counted in stats.
Units / time base: as FrameBundle (device PTP seconds, host monotonic seconds); offsets in bytes.
Verified: g1_teleop/tests/test_camera_recorder.py (bit-exact round trip with drops, an invalid camera and writer-queue
          drops; replay order, timestamps and pacing; truncated files; BGR8) in the vision and robot runtimes.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import queue
import re
import threading
import time
from typing import Iterator, Sequence

import numpy as np

from .. import __version__ as G1T_VERSION
from ..contracts.conventions import host_now_s
from ..contracts.messages import PIXEL_FORMATS, FrameBundle

FORMAT_NAME = "g1_teleop.raw_bundles"
FORMAT_VERSION = 1
META_FILE = "meta.json"
INDEX_FILE = "index.jsonl"
_STOP = object()
_SERIAL_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class RecorderError(RuntimeError):
    pass


def raw_file_name(serial: str) -> str:
    if not _SERIAL_RE.match(serial):
        raise ValueError(f"camera serial {serial!r} is not usable as a file name")
    return f"cam_{serial}.raw"


def image_shape_for(pixel_format: str, height: int, width: int) -> tuple[int, ...]:
    if pixel_format not in PIXEL_FORMATS:
        raise ValueError(f"pixel_format {pixel_format!r} not in {PIXEL_FORMATS}")
    return (int(height), int(width), 3) if pixel_format == "BGR8" else (int(height), int(width))


def _num(x) -> float | None:
    v = float(x)
    return v if math.isfinite(v) else None


def _write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class RawRecorder:
    """Background writer of the raw format (see module docstring). submit() is safe from one producer thread."""

    def __init__(self, out_dir: str | Path, *, camera_serials: Sequence[str], pixel_format: str,
                 image_shape: Sequence[int], fps: float, exposure_us: float, binning: int | None = None,
                 gains_db: dict | None = None, trigger_mode: str | None = None, calibration_asset: str | None = None,
                 calibration_sha256: str | None = None, queue_len: int = 60, flush_every_n: int = 30,
                 extra_meta: dict | None = None, start: bool = True):
        self.dir = Path(out_dir)
        self.camera_serials = tuple(str(s) for s in camera_serials)
        if not self.camera_serials or len(set(self.camera_serials)) != len(self.camera_serials):
            raise ValueError("camera_serials must be non-empty and unique")
        shape = tuple(int(v) for v in image_shape)
        if pixel_format not in PIXEL_FORMATS or shape != image_shape_for(pixel_format, shape[0], shape[1]) \
                or min(shape) <= 0:
            raise ValueError(f"image_shape {shape} does not fit pixel format {pixel_format!r}")
        if int(queue_len) < 1 or int(flush_every_n) < 1:
            raise ValueError("queue_len and flush_every_n must be >= 1")
        self.pixel_format = pixel_format
        self.image_shape = shape
        self.frame_bytes = int(np.prod(shape))
        self.dir.mkdir(parents=True, exist_ok=True)
        if (self.dir / META_FILE).exists() or (self.dir / INDEX_FILE).exists():
            raise FileExistsError(f"{self.dir} already holds a recording (never overwritten)")
        self._flush_every = int(flush_every_n)
        self.meta = {
            "format": FORMAT_NAME, "format_version": FORMAT_VERSION,
            "camera_serials": list(self.camera_serials), "pixel_format": pixel_format,
            "height": shape[0], "width": shape[1], "channels": 3 if pixel_format == "BGR8" else 1,
            "frame_bytes": self.frame_bytes, "image_shape": list(shape),
            "raw_files": {s: raw_file_name(s) for s in self.camera_serials},
            "fps": float(fps), "binning": binning, "exposure_us": float(exposure_us),
            "gains_db": dict(gains_db) if gains_db is not None else None, "trigger_mode": trigger_mode,
            "calibration": None if calibration_asset is None else {"asset": calibration_asset,
                                                                  "sha256": calibration_sha256},
            "software": {"package": "g1_teleop", "version": G1T_VERSION, "python": platform.python_version(),
                         "numpy": np.__version__},
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "host_time_start_s": host_now_s(),
            "status": "recording", "counters": None, "extra": dict(extra_meta or {}),
        }
        self._raw = [open(self.dir / raw_file_name(s), "xb") for s in self.camera_serials]
        self._index = open(self.dir / INDEX_FILE, "x", encoding="utf-8")
        _write_json_atomic(self.dir / META_FILE, self.meta)
        self._q: queue.Queue = queue.Queue(maxsize=int(queue_len))
        self._lock = threading.Lock()
        self._pending_drops: list[tuple[int, float, float, str]] = []
        self.counters = {"bundles_submitted": 0, "bundles_recorded": 0, "bundles_dropped_writer_queue_full": 0,
                         "bundles_dropped_format_mismatch": 0, "seq_not_increasing": 0, "bytes_written": 0,
                         "seq_first": None, "seq_last": None}
        self._last_seq: int | None = None
        self._error: BaseException | None = None
        self._closed = False
        self._t_start = time.perf_counter()
        self._t_end: float | None = None
        self._thread = threading.Thread(target=self._run, name="raw_recorder", daemon=True)
        self._started = False
        if start:
            self.start()

    # ---- producer side --------------------------------------------------------------------------------------------
    def start(self) -> None:
        """Start the writer thread (deferred start lets a caller pre-fill the queue, e.g. to test drop handling)."""
        if not self._started:
            self._started = True
            self._thread.start()

    def submit(self, bundle: FrameBundle) -> bool:
        """Queue one bundle (not copied: it must not be modified afterwards). False = dropped (queue full)."""
        if self._closed:
            raise RecorderError("recorder is closed")
        with self._lock:
            self.counters["bundles_submitted"] += 1
        try:
            self._q.put_nowait(bundle)
            return True
        except queue.Full:
            with self._lock:
                self._pending_drops.append((int(bundle.seq), float(bundle.t_capture_s), float(bundle.t_host_rx_s),
                                            "writer_queue_full"))
                self.counters["bundles_dropped_writer_queue_full"] += 1
            return False

    def close(self, timeout_s: float | None = 60.0) -> dict:
        """Write everything queued, close the files, finalise meta.json; returns the summary. Re-raises writer errors."""
        if not self._closed:
            self._closed = True
            self.start()
            self._q.put(_STOP)
            self._thread.join(timeout_s)
            if self._thread.is_alive():
                self._error = self._error or RecorderError(f"writer did not finish within {timeout_s} s")
            self._t_end = time.perf_counter()
            self.meta["status"] = "closed" if self._error is None else "closed_with_error"
            self.meta["counters"] = self.summary()
            _write_json_atomic(self.dir / META_FILE, self.meta)
        if self._error is not None:
            raise RecorderError(f"raw recorder failed: {self._error!r}") from self._error
        return self.summary()

    def summary(self) -> dict:
        with self._lock:
            c = dict(self.counters)
        wall = ((self._t_end or time.perf_counter()) - self._t_start)
        c.update(path=str(self.dir), wall_s=wall, mean_write_MB_s=(c["bytes_written"] / 1e6 / wall) if wall > 0 else None,
                 queue_len=self._q.maxsize, writer_error=None if self._error is None else repr(self._error))
        return c

    # ---- writer thread --------------------------------------------------------------------------------------------
    def _run(self) -> None:
        try:
            while True:
                item = self._q.get()
                if item is _STOP:
                    break
                self._write_bundle(item)
            self._flush_drops(None)
        except BaseException as e:   # surfaced by close()
            self._error = e
        finally:
            for f in self._raw:
                try:
                    f.close()
                except OSError as e:
                    self._error = self._error or e
            try:
                self._index.close()
            except OSError as e:
                self._error = self._error or e

    def _flush_drops(self, upto_seq: int | None) -> None:
        with self._lock:
            if upto_seq is None:
                todo, self._pending_drops = self._pending_drops, []
            else:
                todo = [d for d in self._pending_drops if d[0] < upto_seq]
                self._pending_drops = [d for d in self._pending_drops if d[0] >= upto_seq]
        for seq, tc, th, reason in sorted(todo):
            self._index.write(json.dumps({"seq": seq, "dropped": reason, "t_capture_s": _num(tc),
                                          "t_host_rx_s": _num(th)}, allow_nan=False) + "\n")

    def _matches(self, b: FrameBundle) -> bool:
        img = b.images
        return (tuple(b.camera_serials) == self.camera_serials and b.pixel_format == self.pixel_format
                and isinstance(img, np.ndarray) and img.dtype == np.uint8
                and img.shape == (len(self.camera_serials),) + self.image_shape)

    def _write_bundle(self, b: FrameBundle) -> None:
        seq = int(b.seq)
        self._flush_drops(seq)
        if not self._matches(b):
            with self._lock:
                self.counters["bundles_dropped_format_mismatch"] += 1
            self._index.write(json.dumps({"seq": seq, "dropped": "format_mismatch", "t_capture_s": _num(b.t_capture_s),
                                          "t_host_rx_s": _num(b.t_host_rx_s)}, allow_nan=False) + "\n")
            return
        k = self.counters["bundles_recorded"]
        offset = k * self.frame_bytes
        images = np.ascontiguousarray(b.images)
        for c, f in enumerate(self._raw):
            f.write(memoryview(images[c]).cast("B"))
        line = {"seq": seq, "k": k, "t_capture_s": float(b.t_capture_s), "t_host_rx_s": float(b.t_host_rx_s),
                "dev_timestamps_s": [_num(v) for v in np.asarray(b.dev_timestamps_s, dtype=np.float64)],
                "valid": [bool(v) for v in np.asarray(b.valid_cam_mask, dtype=bool)],
                "offsets": [offset] * len(self._raw), "exposure_us": float(b.exposure_us)}
        self._index.write(json.dumps(line, allow_nan=False) + "\n")
        with self._lock:
            self.counters["bundles_recorded"] = k + 1
            self.counters["bytes_written"] += self.frame_bytes * len(self._raw)
            if self.counters["seq_first"] is None:
                self.counters["seq_first"] = seq
            if self._last_seq is not None and seq <= self._last_seq:
                self.counters["seq_not_increasing"] += 1
            self.counters["seq_last"] = seq
        self._last_seq = seq
        if (k + 1) % self._flush_every == 0:
            for f in self._raw:
                f.flush()
            self._index.flush()


class RawReplay:
    """Reader of the raw format (see module docstring)."""

    def __init__(self, path: str | Path):
        self.dir = Path(path)
        self.meta = json.loads((self.dir / META_FILE).read_text(encoding="utf-8"))
        if self.meta.get("format") != FORMAT_NAME or int(self.meta.get("format_version", -1)) != FORMAT_VERSION:
            raise ValueError(f"{self.dir}: not a {FORMAT_NAME} v{FORMAT_VERSION} recording")
        self.camera_serials = tuple(self.meta["camera_serials"])
        self.pixel_format = str(self.meta["pixel_format"])
        self.image_shape = image_shape_for(self.pixel_format, self.meta["height"], self.meta["width"])
        self.frame_bytes = int(np.prod(self.image_shape))
        if int(self.meta["frame_bytes"]) != self.frame_bytes:
            raise ValueError(f"{self.dir}: frame_bytes {self.meta['frame_bytes']} != H*W*channels {self.frame_bytes}")
        self._raw_paths = [self.dir / raw_file_name(s) for s in self.camera_serials]
        sizes = [p.stat().st_size for p in self._raw_paths]
        self.entries: list[dict] = []
        self.dropped: list[dict] = []
        self.stats = {"bad_lines": 0, "truncated_bundles": 0, "status": self.meta.get("status")}
        n = len(self.camera_serials)
        with open(self.dir / INDEX_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    if "dropped" in d:
                        self.dropped.append(d)
                        continue
                    offs = [int(v) for v in d["offsets"]]
                    if len(offs) != n or len(d["valid"]) != n or len(d["dev_timestamps_s"]) != n:
                        raise ValueError("camera count mismatch")
                except (ValueError, KeyError, TypeError):
                    self.stats["bad_lines"] += 1
                    continue
                if any(o < 0 or o + self.frame_bytes > sz for o, sz in zip(offs, sizes)):
                    self.stats["truncated_bundles"] += 1
                    continue
                self.entries.append(d)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def dropped_seqs(self) -> list[int]:
        return [int(d["seq"]) for d in self.dropped]

    def bundles(self, *, realtime: bool = False, speed: float = 1.0, start: int = 0, stop: int | None = None,
                restamp_host_time: bool = False) -> Iterator[FrameBundle]:
        if not speed > 0.0:
            raise ValueError("speed must be > 0")
        files = [open(p, "rb") for p in self._raw_paths]
        try:
            wall0 = cap0 = None
            for e in self.entries[start:stop]:
                images = np.empty((len(files),) + self.image_shape, dtype=np.uint8)
                for c, f in enumerate(files):
                    f.seek(int(e["offsets"][c]))
                    got = f.readinto(memoryview(images[c]).cast("B"))
                    if got != self.frame_bytes:
                        raise RecorderError(f"short read in {self._raw_paths[c].name} at {e['offsets'][c]}")
                t_cap = float(e["t_capture_s"])
                if realtime:
                    if wall0 is None:
                        wall0, cap0 = host_now_s(), t_cap
                    else:
                        delay = wall0 + (t_cap - cap0) / speed - host_now_s()
                        if delay > 0.0:
                            time.sleep(delay)
                mask = np.array(e["valid"], dtype=bool)
                ts = np.array([np.nan if v is None else float(v) for v in e["dev_timestamps_s"]], dtype=np.float64)
                for a in (images, mask, ts):
                    a.setflags(write=False)
                yield FrameBundle(seq=int(e["seq"]), t_capture_s=t_cap,
                                  t_host_rx_s=host_now_s() if restamp_host_time else float(e["t_host_rx_s"]),
                                  images=images, pixel_format=self.pixel_format, valid_cam_mask=mask,
                                  dev_timestamps_s=ts, camera_serials=self.camera_serials,
                                  exposure_us=float(e["exposure_us"]))
        finally:
            for f in files:
                f.close()
