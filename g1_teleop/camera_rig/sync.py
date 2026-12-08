"""Ported from scripts/hik_realtime_stream.py (cam_worker: grouping frames by device-timestamp slot, 1 ms spread
rejection, dropping slots older than 3) and g1_imitation/core/r1_hik_capture.py (assemble_synchronized_bundle: skew
gate against the bundle median, zero-filled invalid views, no stale frames) (git 97c45ce + working tree 2026-11-11).
Changes: pure numpy (no cv2, no Bayer conversion: perception owns debayering); one assembler for every backend
(hardware threads, simulator, tests); output is the contracts FrameBundle; the skew gate is max |t_dev - median|
<= max_skew_s (configs/camera_rig.json, 100 us for PTP + Action) instead of max - min <= 1 ms; slots are closed by
per-camera watermarks (a slot is final as soon as every missing camera has delivered a later frame), by age, by a
memory cap and optionally by a host deadline; frame-number / slot consistency, late, duplicate, future, corrupt and
out-of-order frames are counted per camera instead of being dropped silently; optional degraded mode
(min_valid_cams < N) emits bundles with invalid views marked; a host-arrival consistency guard rejects views whose
device timestamp agrees with the slot while they arrived far apart in host time (gross clock error).

Bundle assembly: per-camera frame records -> contracts FrameBundle (重构方案 §2.1).

Input:   FrameRecord per camera frame (serial, frame_num, dev_timestamp_s, host_rx_s, image, lost_packets) from the
         hardware threads (camera_rig.capture) or the simulator (camera_rig.sim_backend), in host arrival order.
         Cameras interleave arbitrarily; each camera's own records are expected in its frame order (one grab thread
         per camera). A record whose image is None is a frame that arrived unusable (lost packets, wrong size/format).
Output:  FrameBundle for every slot that passed the checks, strictly increasing seq; images are read-only arrays
         ((N, H, W) for BayerRG8 / Mono8, (N, H, W, 3) for BGR8), invalid views zero-filled.
Method:  slot = floor((t_dev - t0) * fps + 0.5); t0 = given origin (PTP + Action: the first scheduled trigger time, so
         seq = trigger index) or the first record's device time. A frame is a timing outlier when
         |t_dev - median(t_dev of the slot)| > max_skew_s. A slot is emitted when it holds >= min_valid_cams usable,
         consistent frames. Default min_valid_cams = N: complete bundles only (重构方案 §2.1: drop every incomplete or
         unsynchronised bundle). With min_valid_cams < N a slot that can no longer complete is emitted with the missing,
         corrupt or outlier views marked invalid.
         A slot is final (closed) when it is complete, when every camera missing from it has already delivered a later
         slot, when the median camera watermark is more than max_pending_slots ahead of it, when more than
         max_pending_total slots are open (oldest first), or (optional) max_wait_s after its first frame (host time).
         Slots are closed in increasing order, so emitted seq values strictly increase.
Units / time base: seconds. t_dev, t0, t_capture_s: camera device (PTP) time. host_rx_s, t_host_rx_s: host monotonic
         time (contracts.conventions.host_now_s). seq = slot index from t0 (gaps = slots not emitted).
         t_capture_s = mean device time of the valid views. t_host_rx_s = host time at which the bundle became
         available (arrival of its last frame, or of the record whose arrival closed the slot).
Failure: data problems never raise: the record is dropped and counted (stats()); a frame is used only in its own slot
         and never after that slot was emitted or closed (it is then counted as late); unknown stays unknown (NaN
         device timestamps, zero images and valid_cam_mask False for invalid views). ValueError on a bad
         configuration.
Verified: g1_teleop/tests/test_camera_sync.py (skew, drops, corrupt frames, out-of-order arrival, late, duplicate and
         future frames, degraded mode, frame-number consistency, host-arrival guard) in the vision and robot runtimes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from ..contracts.messages import PIXEL_FORMATS, FrameBundle

FRAME_NUM_MODULUS = 1 << 32          # nFrameNum is a 32-bit counter (MV_FRAME_OUT_INFO_EX)

CAMERA_COUNTERS = (
    "records",                 # records received for this camera
    "used",                    # frames that ended up as a valid view of an emitted bundle
    "corrupt",                 # image None (lost packets / wrong size or format reported by the backend)
    "bad_shape",               # image present but not the bundle's shape / dtype (treated as corrupt)
    "bad_timestamp",           # non-finite device timestamp (dropped)
    "before_origin",           # slot < 0 (earlier than t0; dropped)
    "late",                    # slot already emitted or closed (dropped, never reused)
    "future",                  # slot more than max_future_slots ahead of the median watermark (gross clock error)
    "duplicate",               # a second frame of this camera for an open slot (the first one is kept)
    "out_of_order",            # slot older than this camera's previous frame (accepted if the slot is still open)
    "spread_outlier",          # |t_dev - slot median| > max_skew_s
    "rx_outlier",              # |host_rx - slot median host_rx| > max_rx_spread_s
    "frames_lost_in_transit",  # frame-number gaps that match slot gaps: produced by the camera, never received
    "slots_without_frame",     # slot advanced more than the frame number: missed triggers or a timestamp jump
    "frame_num_ahead_of_slot",  # frame number advanced more than the slot: extra frames or a timestamp step back
)


@dataclass(frozen=True)
class FrameRecord:
    """One frame of one camera as delivered by a capture backend (hardware thread or simulator).

    serial:              camera serial number.
    frame_num:           camera frame counter (nFrameNum), +1 per frame the camera produced (32-bit, wraps).
    dev_timestamp_s:     device time of the frame (camera PTP clock), seconds = ticks / GevTimestampTickFrequency.
    host_rx_s:           host monotonic time (contracts.conventions.host_now_s) when the frame reached the host.
    image:               (H, W) uint8 (BayerRG8 / Mono8) or (H, W, 3) uint8 (BGR8); None = frame unusable.
    lost_packets:        packets the transport reported lost for this frame (0 for a good frame).
    dev_timestamp_ticks: raw device timestamp in ticks, -1 if unknown (the simulator has no ticks).
    """
    serial: str
    frame_num: int
    dev_timestamp_s: float
    host_rx_s: float
    image: np.ndarray | None
    lost_packets: int = 0
    dev_timestamp_ticks: int = -1


class _Slot:
    __slots__ = ("frames", "first_rx")

    def __init__(self, first_rx: float):
        self.frames: dict[int, FrameRecord] = {}
        self.first_rx = first_rx


def phase_centred_origin(first_timestamps_s: Sequence[float], fps: float) -> float:
    """Slot origin t0 that centres the cameras' exposure phases on the slot grid (free-run mode).

    Free-running cameras expose with arbitrary, stable phases. t0 is chosen so that the circular mean of the phases
    (t_c - t0) * fps mod 1 is 0; every camera within half a period of that mean then rounds into the same slot. With
    PTP + Action all phases are equal and any camera's timestamp is a valid origin. ValueError on empty / non-finite
    input."""
    t = np.asarray(list(first_timestamps_s), dtype=np.float64)
    if t.size == 0 or not np.all(np.isfinite(t)) or not (fps > 0.0):
        raise ValueError("need finite first timestamps and fps > 0")
    t_ref = float(t[0])
    ph = 2.0 * math.pi * np.mod((t - t_ref) * fps, 1.0)
    mean_angle = math.atan2(float(np.mean(np.sin(ph))), float(np.mean(np.cos(ph))))
    return t_ref + mean_angle / (2.0 * math.pi * fps)


def bundle_skew_s(bundle: FrameBundle) -> tuple[float, float]:
    """(max - min, max |t - median|) of the valid views' device timestamps, seconds; (nan, nan) with no valid view."""
    t = np.asarray(bundle.dev_timestamps_s, dtype=np.float64)[np.asarray(bundle.valid_cam_mask, dtype=bool)]
    if t.size == 0:
        return math.nan, math.nan
    return float(t.max() - t.min()), float(np.max(np.abs(t - np.median(t))))


class BundleAssembler:
    """Groups FrameRecords into FrameBundles (see module docstring). Single-threaded: callers serialise push()."""

    def __init__(self, camera_serials: Sequence[str], fps: float, *, max_skew_s: float, exposure_us: float,
                 pixel_format: str = "BayerRG8", image_shape: tuple[int, ...] | None = None,
                 min_valid_cams: int | None = None, max_pending_slots: int = 3, max_future_slots: int = 60,
                 max_pending_total: int | None = None, max_rx_spread_s: float | None = None,
                 max_wait_s: float | None = None, t0_s: float | None = None):
        serials = tuple(str(s) for s in camera_serials)
        if not serials or len(set(serials)) != len(serials):
            raise ValueError("camera_serials must be non-empty and unique")
        if not (math.isfinite(float(fps)) and float(fps) > 0.0):
            raise ValueError("fps must be finite and > 0")
        if not (math.isfinite(float(max_skew_s)) and float(max_skew_s) >= 0.0):
            raise ValueError("max_skew_s must be finite and >= 0")
        if not (math.isfinite(float(exposure_us)) and float(exposure_us) > 0.0):
            raise ValueError("exposure_us must be finite and > 0")
        if pixel_format not in PIXEL_FORMATS:
            raise ValueError(f"pixel_format {pixel_format!r} not in {PIXEL_FORMATS}")
        n = len(serials)
        mv = n if min_valid_cams is None else int(min_valid_cams)
        if not 1 <= mv <= n:
            raise ValueError(f"min_valid_cams must be in [1, {n}], got {mv}")
        if int(max_pending_slots) < 0 or int(max_future_slots) < 1:
            raise ValueError("max_pending_slots must be >= 0 and max_future_slots >= 1")
        total = (int(max_pending_slots) + int(max_future_slots) + 2) if max_pending_total is None \
            else int(max_pending_total)
        if total < 1:
            raise ValueError("max_pending_total must be >= 1")
        for name, v in (("max_rx_spread_s", max_rx_spread_s), ("max_wait_s", max_wait_s)):
            if v is not None and not (math.isfinite(float(v)) and float(v) > 0.0):
                raise ValueError(f"{name} must be None or finite and > 0")
        if t0_s is not None and not math.isfinite(float(t0_s)):
            raise ValueError("t0_s must be finite")
        self.camera_serials = serials
        self.n_cams = n
        self.fps = float(fps)
        self.max_skew_s = float(max_skew_s)
        self.exposure_us = float(exposure_us)
        self.pixel_format = pixel_format
        self.min_valid_cams = mv
        self.max_pending_slots = int(max_pending_slots)
        self.max_future_slots = int(max_future_slots)
        self.max_pending_total = total
        self.max_rx_spread_s = None if max_rx_spread_s is None else float(max_rx_spread_s)
        self.max_wait_s = None if max_wait_s is None else float(max_wait_s)
        self._index = {s: i for i, s in enumerate(serials)}
        self._shape = None if image_shape is None else self._check_shape(tuple(int(v) for v in image_shape))
        self._t0 = None if t0_s is None else float(t0_s)
        self.reset_state()

    # ---- configuration helpers ------------------------------------------------------------------------------------
    def _check_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        want = 3 if self.pixel_format == "BGR8" else 2
        if len(shape) != want or any(v <= 0 for v in shape) or (want == 3 and shape[2] != 3):
            raise ValueError(f"image_shape {shape} does not fit pixel format {self.pixel_format}")
        return shape

    def reset_state(self) -> None:
        """Forget all open slots, watermarks and counters (configuration and t0 given at construction are kept)."""
        self._pending: dict[int, _Slot] = {}
        self._closed_upto: int | None = None
        self._watermark: list[int | None] = [None] * self.n_cams
        self._last_frame: list[tuple[int, int] | None] = [None] * self.n_cams
        self.counters = {"records": 0, "unknown_serial": 0, "bundles_emitted": 0, "bundles_partial": 0,
                         "slots_incomplete": 0, "slots_spread_rejected": 0, "slots_evicted_memory_cap": 0}
        self.camera_counters = [dict.fromkeys(CAMERA_COUNTERS, 0) for _ in range(self.n_cams)]
        self._first_seq: int | None = None
        self._last_seq: int | None = None
        self._max_abs_phase = 0.0
        self._last_skew_s = math.nan
        self._view_rx: dict[int, np.ndarray] = {}

    @property
    def t0_s(self) -> float | None:
        return self._t0

    def set_origin(self, t0_s: float) -> None:
        """Fix the slot origin (device seconds) before the first record; RuntimeError afterwards."""
        if self.counters["records"] != 0:
            raise RuntimeError("records were already assembled; the slot origin can no longer change")
        if not math.isfinite(float(t0_s)):
            raise ValueError("t0_s must be finite")
        self._t0 = float(t0_s)

    @property
    def image_shape(self) -> tuple[int, ...] | None:
        return self._shape

    # ---- main entry points ----------------------------------------------------------------------------------------
    def push(self, rec: FrameRecord) -> list[FrameBundle]:
        """Add one record; return the bundles that became final (0, 1 or several, increasing seq)."""
        self.counters["records"] += 1
        c = self._index.get(rec.serial)
        if c is None:
            self.counters["unknown_serial"] += 1
            return []
        cc = self.camera_counters[c]
        cc["records"] += 1
        t = float(rec.dev_timestamp_s)
        h = float(rec.host_rx_s)
        if not (math.isfinite(t) and math.isfinite(h)):
            cc["bad_timestamp"] += 1
            return []
        if self._t0 is None:
            self._t0 = t
        x = (t - self._t0) * self.fps
        slot = int(math.floor(x + 0.5))
        self._max_abs_phase = max(self._max_abs_phase, abs(x - slot))
        if slot < 0:
            cc["before_origin"] += 1
            return []
        if self._closed_upto is not None and slot <= self._closed_upto:
            cc["late"] += 1
            return []
        now = self._now_slot(require_majority=True)
        if now is not None and slot - now > self.max_future_slots:
            cc["future"] += 1
            return []
        rec = self._screen_image(rec, cc)
        self._frame_number_check(c, rec, slot, cc)
        pend = self._pending.get(slot)
        if pend is None:
            pend = self._pending[slot] = _Slot(h)
        if c in pend.frames:
            cc["duplicate"] += 1
            return []
        pend.frames[c] = rec
        wm = self._watermark[c]
        self._watermark[c] = slot if wm is None else max(wm, slot)
        out: list[FrameBundle] = []
        while len(self._pending) > self.max_pending_total:       # memory cap: oldest first
            k = min(self._pending)
            self.counters["slots_evicted_memory_cap"] += 1
            out.extend(self._finalize(k, h))
        self._close_ready(h, out)
        return out

    def flush(self, host_now_s: float | None = None) -> list[FrameBundle]:
        """End of stream: close every open slot in order (complete or, in degraded mode, emittable ones are emitted)."""
        out: list[FrameBundle] = []
        while self._pending:
            k = min(self._pending)
            ev = host_now_s if host_now_s is not None else max(r.host_rx_s for r in self._pending[k].frames.values())
            out.extend(self._finalize(k, float(ev)))
        return out

    # ---- internals ------------------------------------------------------------------------------------------------
    def _screen_image(self, rec: FrameRecord, cc: dict) -> FrameRecord:
        img = rec.image
        if img is None:
            cc["corrupt"] += 1
            return rec
        a = np.asarray(img)
        if a.dtype != np.uint8:
            cc["bad_shape"] += 1
            cc["corrupt"] += 1
            return _replace_image(rec, None)
        if self._shape is None:
            try:
                self._shape = self._check_shape(tuple(a.shape))
            except ValueError:
                cc["bad_shape"] += 1
                cc["corrupt"] += 1
                return _replace_image(rec, None)
        elif tuple(a.shape) != self._shape:
            cc["bad_shape"] += 1
            cc["corrupt"] += 1
            return _replace_image(rec, None)
        return rec

    def _frame_number_check(self, c: int, rec: FrameRecord, slot: int, cc: dict) -> None:
        prev = self._last_frame[c]
        if prev is None:
            self._last_frame[c] = (int(rec.frame_num), slot)
            return
        d_slot = slot - prev[1]
        if d_slot < 0:
            cc["out_of_order"] += 1
            return
        if d_slot == 0:
            return                      # duplicate; counted by the caller
        d_frame = (int(rec.frame_num) - prev[0]) % FRAME_NUM_MODULUS
        if d_frame >= 1:
            cc["frames_lost_in_transit"] += min(d_frame, d_slot) - 1
        if d_slot > d_frame:
            cc["slots_without_frame"] += d_slot - d_frame
        elif d_frame > d_slot:
            cc["frame_num_ahead_of_slot"] += d_frame - d_slot
        self._last_frame[c] = (int(rec.frame_num), slot)

    def _now_slot(self, *, require_majority: bool) -> int | None:
        wm = sorted(w for w in self._watermark if w is not None)
        if not wm or (require_majority and len(wm) < self.n_cams // 2 + 1):
            return None
        return wm[(len(wm) - 1) // 2]          # lower median: robust to a minority of dead / wrong-clock cameras

    def _is_final(self, k: int, host_now: float) -> bool:
        slot = self._pending[k]
        if len(slot.frames) == self.n_cams:
            return True
        missing = [c for c in range(self.n_cams) if c not in slot.frames]
        if all(self._watermark[c] is not None and self._watermark[c] > k for c in missing):
            return True
        now = self._now_slot(require_majority=False)
        if now is not None and now - k > self.max_pending_slots:
            return True
        return self.max_wait_s is not None and host_now - slot.first_rx > self.max_wait_s

    def _close_ready(self, host_now: float, out: list[FrameBundle]) -> None:
        while self._pending:
            k = min(self._pending)
            if not self._is_final(k, host_now):
                break
            out.extend(self._finalize(k, host_now))

    def _finalize(self, k: int, event_host_s: float) -> list[FrameBundle]:
        slot = self._pending.pop(k)
        self._closed_upto = k if self._closed_upto is None else max(self._closed_upto, k)
        usable = [c for c in sorted(slot.frames) if slot.frames[c].image is not None]
        if len(usable) < self.min_valid_cams:
            self.counters["slots_incomplete"] += 1
            return []
        t = np.array([slot.frames[c].dev_timestamp_s for c in usable], dtype=np.float64)
        rx = np.array([slot.frames[c].host_rx_s for c in usable], dtype=np.float64)
        dev_ok = np.abs(t - np.median(t)) <= self.max_skew_s
        rx_ok = np.ones(len(usable), dtype=bool) if self.max_rx_spread_s is None \
            else np.abs(rx - np.median(rx)) <= self.max_rx_spread_s
        valid = []
        for j, c in enumerate(usable):
            if not dev_ok[j]:
                self.camera_counters[c]["spread_outlier"] += 1
            elif not rx_ok[j]:
                self.camera_counters[c]["rx_outlier"] += 1
            else:
                valid.append(c)
        if len(valid) < self.min_valid_cams:
            self.counters["slots_spread_rejected"] += 1
            return []
        n = self.n_cams
        images = np.zeros((n,) + self._shape, dtype=np.uint8)
        mask = np.zeros(n, dtype=bool)
        dev_ts = np.full(n, np.nan, dtype=np.float64)
        t_rx = float(event_host_s)
        for c in valid:
            r = slot.frames[c]
            images[c] = r.image
            mask[c] = True
            dev_ts[c] = float(r.dev_timestamp_s)
            t_rx = max(t_rx, float(r.host_rx_s))
            self.camera_counters[c]["used"] += 1
        view_rx = np.full(n, np.nan, dtype=np.float64)
        for c in valid:
            view_rx[c] = float(slot.frames[c].host_rx_s)
        if len(self._view_rx) >= 64:                          # bounded: only the newest bundles are kept
            self._view_rx.pop(min(self._view_rx))
        self._view_rx[int(k)] = view_rx
        for a in (images, mask, dev_ts):
            a.setflags(write=False)        # sinks share one bundle (consumer, recorder): never modified in place
        bundle = FrameBundle(seq=int(k), t_capture_s=float(np.mean(dev_ts[mask])), t_host_rx_s=t_rx, images=images,
                             pixel_format=self.pixel_format, valid_cam_mask=mask, dev_timestamps_s=dev_ts,
                             camera_serials=self.camera_serials, exposure_us=self.exposure_us)
        self.counters["bundles_emitted"] += 1
        if len(valid) < n:
            self.counters["bundles_partial"] += 1
        if self._first_seq is None:
            self._first_seq = int(k)
        self._last_seq = int(k)
        self._last_skew_s = bundle_skew_s(bundle)[1]
        return [bundle]

    def pop_view_rx(self, seq: int) -> np.ndarray | None:
        """Host arrival time of every view of emitted bundle `seq` ((N,), NaN for invalid views), once; None if
        unknown. The capture session pairs the earliest arrival with that view's device time for the clock mapper."""
        return self._view_rx.pop(int(seq), None)

    # ---- reporting ------------------------------------------------------------------------------------------------
    def stats(self) -> dict:
        """Counters (see CAMERA_COUNTERS), slot range, open slots and timing diagnostics. JSON-serialisable."""
        span = None if self._first_seq is None else self._last_seq - self._first_seq + 1
        return {
            **self.counters,
            "first_seq": self._first_seq,
            "last_seq": self._last_seq,
            "slots_spanned": span,
            "complete_fraction_of_span": (self.counters["bundles_emitted"] / span) if span else None,
            "open_slots": len(self._pending),
            "t0_s": self._t0,
            "max_abs_phase_residual_periods": self._max_abs_phase,
            "last_bundle_max_dev_from_median_s": None if math.isnan(self._last_skew_s) else self._last_skew_s,
            "per_camera": {s: dict(self.camera_counters[i]) for i, s in enumerate(self.camera_serials)},
        }


def _replace_image(rec: FrameRecord, image: np.ndarray | None) -> FrameRecord:
    return FrameRecord(rec.serial, rec.frame_num, rec.dev_timestamp_s, rec.host_rx_s, image, rec.lost_packets,
                       rec.dev_timestamp_ticks)


class BundleStats:
    """Sink collecting per-bundle timing for acceptance tools (camera_sync_check): seq, t_capture_s, t_host_rx_s,
    spread (max - min of the valid device timestamps), max |t - median| and the number of valid views. Memory: about
    40 bytes per bundle (30 min at 60 Hz: about 4 MB). submit() is called from the session worker only."""

    def __init__(self, gate_max_skew_s: float | None = None):
        self.gate_max_skew_s = None if gate_max_skew_s is None else float(gate_max_skew_s)
        self._rows: list[tuple[int, float, float, float, float, int]] = []

    def submit(self, bundle: FrameBundle) -> bool:
        spread, dev = bundle_skew_s(bundle)
        self._rows.append((int(bundle.seq), float(bundle.t_capture_s), float(bundle.t_host_rx_s), spread, dev,
                           int(np.count_nonzero(bundle.valid_cam_mask))))
        return True

    def __len__(self) -> int:
        return len(self._rows)

    def arrays(self) -> dict[str, np.ndarray]:
        a = np.array(self._rows, dtype=np.float64).reshape(-1, 6)
        return {"seq": a[:, 0].astype(np.int64), "t_capture_s": a[:, 1], "t_host_rx_s": a[:, 2],
                "spread_s": a[:, 3], "max_dev_from_median_s": a[:, 4], "n_valid": a[:, 5].astype(np.int64)}

    def summary(self, *, expected_slots: int | None = None, n_cams: int | None = None) -> dict:
        """Spread percentiles (us), completeness (bundles / expected_slots, or / seq span), achieved rate (Hz, from
        device time), fraction passing the production gate (max |t - median| <= gate_max_skew_s)."""
        a = self.arrays()
        n = int(a["seq"].size)
        out: dict = {"bundles": n}
        if n == 0:
            return out
        span = int(a["seq"][-1] - a["seq"][0] + 1)
        denom = expected_slots if expected_slots else span
        full = a["n_valid"] == n_cams if n_cams else np.ones(n, dtype=bool)
        sp = a["spread_s"][full & np.isfinite(a["spread_s"])]
        out.update(seq_first=int(a["seq"][0]), seq_last=int(a["seq"][-1]), seq_span=span,
                   expected_slots=expected_slots, complete_bundles=int(np.count_nonzero(full)),
                   complete_fraction=float(np.count_nonzero(full)) / denom if denom else None)
        if sp.size:
            p50, p99 = np.percentile(sp, [50, 99])
            out.update(spread_us_p50=float(p50 * 1e6), spread_us_p99=float(p99 * 1e6), spread_us_max=float(sp.max() * 1e6))
        if self.gate_max_skew_s is not None:
            ok = full & (a["max_dev_from_median_s"] <= self.gate_max_skew_s)
            out["gate_max_skew_s"] = self.gate_max_skew_s
            out["gate_pass_fraction"] = float(np.count_nonzero(ok)) / denom if denom else None
        t = a["t_capture_s"]
        if n > 1 and t[-1] > t[0]:
            out["achieved_rate_hz"] = (n - 1) / float(t[-1] - t[0])
            out["slot_rate_hz"] = (span - 1) / float(t[-1] - t[0])
        return out
