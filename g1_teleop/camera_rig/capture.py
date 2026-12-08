"""Ported from scripts/hik_sync_capture_test.py (Camera.configure / grab_loop / close, wait_ptp, clock_agreement,
issue_actions) and scripts/hik_realtime_stream.py (one grab thread per camera, per-serial gain, PTP lock wait, Action
thread feeding device-timestamp bundling) (git 97c45ce + working tree 2026-11-11). Changes: settings come from
configs/camera_rig.json (CaptureConfig) instead of CLI defaults; the SDK is imported lazily (camera_rig.hik_sdk), so
this module imports without it; grab threads copy the frame once (ctypes.memmove) and hand FrameRecords to a bounded
queue (CaptureSession) whose single worker assembles bundles (camera_rig.sync), updates the clock mapper
(camera_rig.clock) and feeds non-blocking sinks (live consumer queue keeping the newest bundles, raw recorder); frames
with lost packets / wrong size / wrong pixel type become counted corrupt records instead of disappearing; Action
commands are scheduled on the device-time grid start + k / fps with the host issue time taken from a periodically
re-latched clock (the old code latched once and paced on the host clock, so host/device drift moves the lead out of
(0, period) after minutes), the lead is checked against the period at configuration time (the camera action queue
holds one command), late commands are skipped and counted, ACKs are sampled; GevIEEE1588 roles may be one camera
master or (optionally) an external master; OffsetX/Y are reset before Width/Height; a settings report is read back
from every camera; no Bayer conversion (perception owns debayering); the no-PTP "newest image per camera" free-run
grouping of the old live stream is not ported (it breaks the PTP time base of FrameBundle): the fallback is
ptp_freerun (PTP clocks, free-running exposure, device-time grouping with a looser skew gate).

Synchronised capture of the four-camera rig (重构方案 §2.1).

Input:   configs/camera_rig.json (CaptureConfig via load_capture_config, CLI overrides); hardware: 4 Hikrobot
         MV-CS020-10GC on the camera subnet (configs/camera_rig.json cameras / host_nic).
Output:  CaptureSession dispatching contracts FrameBundles to sinks (LatestBundleQueue for a live consumer,
         recorder.RawRecorder, sync.BundleStats); HikRig.report(): per-camera settings read back (ResultingFrameRate,
         exposure, gain, binning, packet size, GevSCPD, trigger, PTP status, tick frequency), PTP lock time and clock
         agreement, Action statistics, grab statistics.
Modes:   ptp_action  -- GevIEEE1588 on, TriggerSource Action1; the host broadcasts scheduled action commands
                        (nActionTime = start + k / fps in device ticks) so all cameras expose at the same PTP instant;
                        bundle origin t0 = first scheduled time, so seq = trigger index.
         ptp_freerun -- GevIEEE1588 on, TriggerMode Off, AcquisitionFrameRate = fps: shared clock, unaligned exposure
                        phases (degraded fallback); origin = phase-centred over the first frame of every camera.
Units:   seconds (device PTP time, host monotonic time), microseconds (exposure), dB (gain), Hz, ticks of
         GevTimestampTickFrequency for device registers.
Time base: FrameRecord.dev_timestamp_s = ticks / tick_hz; host_rx_s = host_now_s() right after MV_CC_GetImageBuffer
         returned. Action scheduling maps device <-> host time with clock.LatchClock (GevTimestampControlLatch).
Failure: configuration errors (lead >= period, exposure >= period, unknown mode) raise ValueError before any camera
         is touched; a missing / unopenable camera, a failed required node write or a PTP lock timeout raise
         (MvsError / RuntimeError) and the rig is closed; at run time nothing is retried silently: grab timeouts /
         errors, corrupt frames, record-queue drops, late (skipped) action commands, ACK error statuses, consumer drops
         and sink errors are counted in stats() / report(). Camera settings are volatile (no UserSet is written).
Hardware: HikCamera / ActionTrigger / HikRig talk to cameras and were NOT run while this package was written (no
         hardware access); tests cover the pure parts (config, lead check, schedule arithmetic, CaptureSession and
         LatestBundleQueue with the simulator) and the hardware path only under @pytest.mark.hardware.
Verified: g1_teleop/tests/test_camera_capture.py (+ test_camera_sync / _clock / _sim / _recorder for the parts used).
"""
from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import dataclass, field, replace
import math
import queue
import threading
import time
from typing import Iterable, Sequence

import numpy as np

from ..config import load_config
from ..contracts.conventions import host_now_s
from ..contracts.messages import PIXEL_FORMATS, FrameBundle
from .clock import ClockMapper, ClockMapperConfig, LatchClock, LatchClockConfig
from .sync import BundleAssembler, FrameRecord, phase_centred_origin

TRIGGER_MODES = ("ptp_action", "ptp_freerun")
_STOP = object()


# ---- configuration ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CameraSpec:
    serial: str
    ip: str | None = None
    gain_db: float | None = None


@dataclass(frozen=True)
class ActionConfig:
    device_key: int = 0x1234
    group_key: int = 1
    group_mask: int = 1
    lead_fraction_of_period: float = 0.5
    min_lead_s: float = 0.001
    start_delay_s: float = 0.3
    ack_first_n: int = 3
    ack_every_n: int = 600
    ack_timeout_ms: int = 4
    relatch_period_s: float = 1.0


def check_action_lead(lead_s: float, period_s: float, min_lead_s: float) -> None:
    """The camera action queue holds ONE scheduled command (g1_teleop/reports/2026-11-09-hik-poe-sync.md: 40 ms lead at a 33 ms
    period halved the rate). Command k is pending during [t_k - lead, t_k] and command k+1 is issued at
    t_k + period - lead, so lead < period is required; lead >= min_lead_s leaves time for the network and the issue
    jitter. ValueError otherwise."""
    if not (math.isfinite(lead_s) and math.isfinite(period_s) and period_s > 0.0):
        raise ValueError("lead and period must be finite, period > 0")
    if not (min_lead_s <= lead_s < period_s):
        raise ValueError(f"action lead {lead_s * 1e3:.2f} ms must be in [{min_lead_s * 1e3:.2f}, "
                         f"{period_s * 1e3:.2f}) ms (one-command action queue)")


def action_fire_ticks(start_ticks: int, k: int, tick_hz: float, fps: float) -> int:
    """Device tick of trigger k on the grid start + k / fps (integer ticks; the increment is exact in float64 for
    k / fps * tick_hz < 2**53, i.e. > 100 days at 1 GHz ticks)."""
    return int(start_ticks) + int(round(k * float(tick_hz) / float(fps)))


@dataclass(frozen=True)
class CaptureConfig:
    cameras: tuple[CameraSpec, ...]
    trigger_mode: str = "ptp_action"
    fps: float = 30.0
    binning: int = 2
    pixel_format: str = "BayerRG8"
    exposure_us: float = 6000.0
    sensor_wh: tuple[int, int] = (1624, 1240)
    max_skew_s: float = 1.0e-4
    min_valid_cams: int | None = None
    max_pending_slots: int = 3
    max_future_slots: int = 30
    max_rx_spread_s: float | None = 0.05
    max_wait_s: float | None = None
    max_origin_spread_s: float = 1.0
    ptp_lock_timeout_s: float = 60.0
    ptp_poll_s: float = 0.5
    ptp_allow_external_master: bool = False
    ptp_agreement_latches: int = 20
    action: ActionConfig = field(default_factory=ActionConfig)
    packet_size: str | int = "optimal"
    scpd_step_ticks: int = 1500
    grab_timeout_ms: int = 200
    sdk_image_node_num: int | None = None
    record_queue_len: int = 64
    consumer_queue_len: int = 2
    clock: ClockMapperConfig = field(default_factory=ClockMapperConfig)
    latch: LatchClockConfig = field(default_factory=LatchClockConfig)
    sdk: dict = field(default_factory=dict)
    host_nic: dict = field(default_factory=dict)
    calibration_asset: str | None = None

    def __post_init__(self):
        if not self.cameras or len({c.serial for c in self.cameras}) != len(self.cameras):
            raise ValueError("cameras must be non-empty with unique serials")
        if self.trigger_mode not in TRIGGER_MODES:
            raise ValueError(f"trigger_mode {self.trigger_mode!r} not in {TRIGGER_MODES}")
        if not (math.isfinite(self.fps) and self.fps > 0.0):
            raise ValueError("fps must be finite and > 0")
        if int(self.binning) not in (1, 2):
            raise ValueError("binning must be 1 or 2")
        if self.pixel_format not in PIXEL_FORMATS:
            raise ValueError(f"pixel_format {self.pixel_format!r} not in {PIXEL_FORMATS}")
        if not (0.0 < self.exposure_us * 1e-6 < self.period_s):
            raise ValueError(f"exposure {self.exposure_us} us does not fit the {self.period_s * 1e3:.2f} ms period")
        n = len(self.cameras)
        if self.min_valid_cams is not None and not 1 <= int(self.min_valid_cams) <= n:
            raise ValueError(f"min_valid_cams must be in [1, {n}]")
        if self.trigger_mode == "ptp_action":
            check_action_lead(self.action_lead_s, self.period_s, self.action.min_lead_s)
        if not (self.packet_size == "optimal" or (isinstance(self.packet_size, int) and self.packet_size > 0)):
            raise ValueError("packet_size must be 'optimal' or a positive int")

    @property
    def serials(self) -> tuple[str, ...]:
        return tuple(c.serial for c in self.cameras)

    @property
    def period_s(self) -> float:
        return 1.0 / self.fps

    @property
    def action_lead_s(self) -> float:
        return self.action.lead_fraction_of_period * self.period_s

    @property
    def image_shape(self) -> tuple[int, ...]:
        w, h = self.sensor_wh[0] // int(self.binning), self.sensor_wh[1] // int(self.binning)
        return (h, w, 3) if self.pixel_format == "BGR8" else (h, w)

    @property
    def gains_db(self) -> dict[str, float | None]:
        return {c.serial: c.gain_db for c in self.cameras}


def load_capture_config(name: str = "camera_rig", *, trigger_mode: str | None = None, fps: float | None = None,
                        binning: int | None = None, exposure_us: float | None = None,
                        gains_db: Sequence[float] | None = None, min_valid_cams: int | None = None) -> CaptureConfig:
    """CaptureConfig from configs/<name>.json with optional overrides (gains_db: one value for all cameras or one
    per camera in serial order)."""
    d = load_config(name)
    cap, syn, ptp, st = d["capture"], d["sync"], d["ptp"], d["stream"]
    mode = trigger_mode or cap["trigger_mode"]
    b = int(binning if binning is not None else cap["binning"])
    cams = [CameraSpec(str(c["serial"]), c.get("ip"), None if c.get("gain_db") is None else float(c["gain_db"]))
            for c in d["cameras"]]
    if gains_db is not None:
        g = [float(v) for v in gains_db]
        if len(g) not in (1, len(cams)):
            raise ValueError(f"gains_db needs 1 or {len(cams)} values")
        cams = [replace(c, gain_db=g[0] if len(g) == 1 else g[i]) for i, c in enumerate(cams)]
    a = d.get("action", {})
    action = ActionConfig(**{k: a[k] for k in ActionConfig.__dataclass_fields__ if k in a})
    skew = syn["max_skew_s"]
    return CaptureConfig(
        cameras=tuple(cams), trigger_mode=mode, fps=float(fps if fps is not None else cap["fps"]), binning=b,
        pixel_format=cap.get("pixel_format", "BayerRG8"),
        exposure_us=float(exposure_us if exposure_us is not None else cap["exposure_us"]),
        sensor_wh=tuple(int(v) for v in d.get("sensor_wh", (1624, 1240))),
        max_skew_s=float(skew[mode] if isinstance(skew, dict) else skew),
        min_valid_cams=min_valid_cams if min_valid_cams is not None else syn.get("min_valid_cams"),
        max_pending_slots=int(syn.get("max_pending_slots", 3)), max_future_slots=int(syn.get("max_future_slots", 60)),
        max_rx_spread_s=syn.get("max_rx_spread_s"), max_wait_s=syn.get("max_wait_s"),
        max_origin_spread_s=float(syn.get("max_origin_spread_s", 1.0)),
        ptp_lock_timeout_s=float(ptp.get("lock_timeout_s", 60.0)), ptp_poll_s=float(ptp.get("poll_s", 0.5)),
        ptp_allow_external_master=bool(ptp.get("allow_external_master", False)),
        ptp_agreement_latches=int(ptp.get("agreement_latches", 20)), action=action,
        packet_size=st.get("packet_size", "optimal"),
        scpd_step_ticks=int(st.get("scpd_step_ticks_by_binning", {}).get(str(b), 0)),
        grab_timeout_ms=int(st.get("grab_timeout_ms", 200)), sdk_image_node_num=st.get("sdk_image_node_num"),
        record_queue_len=int(st.get("record_queue_len", 64)), consumer_queue_len=int(st.get("consumer_queue_len", 2)),
        clock=ClockMapperConfig.from_dict(d.get("clock_mapper")), latch=LatchClockConfig.from_dict(d.get("latch_clock")),
        sdk=dict(d.get("sdk", {})), host_nic=dict(d.get("host_nic", {})),
        calibration_asset=d.get("calibration_assets_by_binning", {}).get(str(b)))


def build_assembler(cfg: CaptureConfig, *, image_shape: tuple[int, ...] | None = None,
                    exposure_us: float | None = None, max_skew_s: float | None = None) -> BundleAssembler:
    """The BundleAssembler a capture with this configuration uses (overrides: read-back values, diagnostic gate)."""
    return BundleAssembler(cfg.serials, cfg.fps, max_skew_s=cfg.max_skew_s if max_skew_s is None else max_skew_s,
                           exposure_us=cfg.exposure_us if exposure_us is None else exposure_us,
                           pixel_format=cfg.pixel_format, image_shape=image_shape or cfg.image_shape,
                           min_valid_cams=cfg.min_valid_cams, max_pending_slots=cfg.max_pending_slots,
                           max_future_slots=cfg.max_future_slots, max_rx_spread_s=cfg.max_rx_spread_s,
                           max_wait_s=cfg.max_wait_s)


# ---- generic session (no SDK) ----------------------------------------------------------------------------------------
class LatestBundleQueue:
    """Sink for a live consumer: keeps the newest `maxlen` bundles; when full the OLDEST is dropped and counted (a live
    consumer must not work through stale bundles). get() blocks up to `timeout` s; None on timeout / after close()."""

    def __init__(self, maxlen: int = 2):
        if int(maxlen) < 1:
            raise ValueError("maxlen must be >= 1")
        self.maxlen = int(maxlen)
        self._dq: deque = deque()
        self._cv = threading.Condition()
        self._closed = False
        self.submitted = 0
        self.dropped_oldest = 0
        self.delivered = 0

    def submit(self, bundle: FrameBundle) -> bool:
        with self._cv:
            dropped = len(self._dq) >= self.maxlen
            if dropped:
                self._dq.popleft()
                self.dropped_oldest += 1
            self._dq.append(bundle)
            self.submitted += 1
            self._cv.notify()
        return not dropped

    def get(self, timeout: float | None = None) -> FrameBundle | None:
        with self._cv:
            self._cv.wait_for(lambda: self._dq or self._closed, timeout)
            if self._dq:
                self.delivered += 1
                return self._dq.popleft()
            return None

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def stats(self) -> dict:
        with self._cv:
            return {"submitted": self.submitted, "dropped_oldest": self.dropped_oldest, "delivered": self.delivered,
                    "queued": len(self._dq), "maxlen": self.maxlen}


class CaptureSession:
    """Frame records (from grab threads or the simulator) -> BundleAssembler -> ClockMapper -> sinks.

    push_record() is thread-safe and never blocks (bounded queue; overflow is counted per camera). One worker thread
    (threaded=True) or the caller (threaded=False, process_record) assembles; every bundle updates the clock mapper
    with the EARLIEST-arriving valid view of the bundle (its device timestamp, its host arrival): gated views only (a
    camera on a wrong clock cannot pull the envelope), and the minimum of that delay is attainable, so
    clock.to_host(t) = host time of the exposure + the fastest single-frame latency (exposure end, readout,
    transfer, driver). Bundle availability is later by the slowest view: t_host_rx_s - to_host(t_capture_s).
    Each bundle is then handed to every sink's submit() (sink exceptions are counted, never fatal).
    origin: "first_record" (assembler default), "phase_centred" (free-run: wait for the first frame of every camera,
    at most origin_timeout_s of host time, then sync.phase_centred_origin), "deferred" (records are dropped and
    counted until set_origin() is called; PTP + Action), or a float t0 (device seconds).
    Sinks receive the same read-only bundle object."""

    def __init__(self, assembler: BundleAssembler, *, clock: ClockMapper | None = None, sinks: Iterable = (),
                 record_queue_len: int = 64, origin="first_record", origin_timeout_s: float = 2.0,
                 max_origin_spread_s: float = 1.0, threaded: bool = True, latency_stats: bool = False):
        if int(record_queue_len) < 1:
            raise ValueError("record_queue_len must be >= 1")
        self.assembler = assembler
        self.clock = clock
        self._sinks = list(sinks)
        self._threaded = bool(threaded)
        self._q: queue.Queue = queue.Queue(maxsize=int(record_queue_len))
        self._origin_mode = origin if isinstance(origin, str) else "fixed"
        if self._origin_mode not in ("first_record", "phase_centred", "deferred", "fixed"):
            raise ValueError(f"unknown origin {origin!r}")
        if self._origin_mode == "fixed":
            self._set_assembler_origin(float(origin))
        self._origin_timeout_s = float(origin_timeout_s)
        self._max_origin_spread_s = float(max_origin_spread_s)
        self._origin_buf: list[FrameRecord] = []
        self._latency_stats = bool(latency_stats)
        self._latency_ms: deque = deque(maxlen=4096)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False
        self.error: str | None = None
        self.counters = {"records_pushed": 0, "records_processed": 0, "records_before_origin_set": 0,
                         "bundles_dispatched": 0, "sink_errors": 0}
        self.record_queue_drops = {s: 0 for s in assembler.camera_serials}
        self.last_sink_error: str | None = None

    # ---- setup ------------------------------------------------------------------------------------------------------
    def _set_assembler_origin(self, t0_s: float) -> None:
        self.assembler.set_origin(float(t0_s))

    def set_origin(self, t0_s: float) -> None:
        """Fix the slot origin (device seconds): PTP + Action passes the first scheduled trigger time."""
        with self._lock:
            self._set_assembler_origin(float(t0_s))
            self._origin_mode = "fixed"

    def add_sink(self, sink) -> None:
        with self._lock:
            self._sinks.append(sink)

    def start(self) -> None:
        if self._threaded and self._thread is None:
            self._running = True
            self._thread = threading.Thread(target=self._run, name="capture_session", daemon=True)
            self._thread.start()

    # ---- producers --------------------------------------------------------------------------------------------------
    def push_record(self, rec: FrameRecord) -> bool:
        """Thread-safe, non-blocking. False if the record was dropped (queue full)."""
        with self._lock:
            self.counters["records_pushed"] += 1
        if not self._threaded:
            self.process_record(rec)
            return True
        try:
            self._q.put_nowait(rec)
            return True
        except queue.Full:
            with self._lock:
                if rec.serial in self.record_queue_drops:
                    self.record_queue_drops[rec.serial] += 1
            return False

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is _STOP:
                break
            try:
                self.process_record(item)
            except Exception as e:           # never die silently: record the error, keep draining
                self.error = self.error or f"assembly failed: {e!r}"

    # ---- processing (single consumer) -------------------------------------------------------------------------------
    def process_record(self, rec: FrameRecord) -> list[FrameBundle]:
        self.counters["records_processed"] += 1
        mode = self._origin_mode
        if mode == "deferred":
            self.counters["records_before_origin_set"] += 1
            return []
        if mode == "phase_centred":
            return self._buffer_for_origin(rec)
        bundles = self.assembler.push(rec)
        self._dispatch(bundles)
        return bundles

    def _buffer_for_origin(self, rec: FrameRecord) -> list[FrameBundle]:
        buf = self._origin_buf
        buf.append(rec)
        known = set(self.assembler.camera_serials)
        firsts: dict[str, float] = {}
        for r in buf:
            if r.serial in known and math.isfinite(r.dev_timestamp_s):
                firsts.setdefault(r.serial, float(r.dev_timestamp_s))
        n = self.assembler.n_cams
        timed_out = rec.host_rx_s - buf[0].host_rx_s > self._origin_timeout_s
        if len(firsts) < n and not timed_out and len(buf) < 8 * n:
            return []
        if not firsts:
            self.error = "no usable timestamp to place the slot origin"
            buf.clear()
            return []
        ts = list(firsts.values())
        if max(ts) - min(ts) > self._max_origin_spread_s:
            self.error = (f"first frames span {max(ts) - min(ts):.3f} s > {self._max_origin_spread_s} s: cameras do not "
                          "share a clock (PTP not locked?)")
            self._origin_mode = "deferred"     # stop: nothing is assembled from cameras on different clocks
            buf.clear()
            return []
        self._set_assembler_origin(phase_centred_origin(ts, self.assembler.fps))
        self._origin_mode = "fixed"
        out: list[FrameBundle] = []
        for r in buf:
            b = self.assembler.push(r)
            self._dispatch(b)
            out.extend(b)
        buf.clear()
        return out

    def _dispatch(self, bundles: list[FrameBundle]) -> None:
        for b in bundles:
            self.counters["bundles_dispatched"] += 1
            rx = self.assembler.pop_view_rx(b.seq)
            if self.clock is not None and rx is not None and np.any(np.isfinite(rx)):
                j = int(np.nanargmin(rx))            # earliest view: its delay has an attainable minimum
                self.clock.update(float(b.dev_timestamps_s[j]), float(rx[j]))
            if self._latency_stats:
                self._latency_ms.append((host_now_s() - b.t_host_rx_s) * 1e3)
            for s in list(self._sinks):
                try:
                    s.submit(b)
                except Exception as e:
                    self.counters["sink_errors"] += 1
                    self.last_sink_error = f"{type(s).__name__}: {e!r}"

    # ---- shutdown / stats -------------------------------------------------------------------------------------------
    def stop(self, timeout_s: float = 5.0, flush: bool = True) -> None:
        """Stop the worker after the queued records; flush=True closes the open slots (emitting what is complete).
        If the worker does not stop within timeout_s, error is set and nothing is flushed (no concurrent assembly)."""
        if self._thread is not None:
            try:
                self._q.put(_STOP, timeout=timeout_s)
            except queue.Full:
                self.error = self.error or "record queue full at stop"
            self._thread.join(timeout_s)
            if self._thread.is_alive():
                self.error = self.error or "capture session worker did not stop"
                return
            self._thread = None
            self._running = False
        if flush and self._origin_mode in ("fixed", "first_record"):
            self._dispatch(self.assembler.flush())

    def stats(self) -> dict:
        lat = np.asarray(self._latency_ms, dtype=np.float64)
        return {
            **self.counters,
            "record_queue_drops": dict(self.record_queue_drops),
            "record_queue_len": self._q.maxsize,
            "origin_mode": self._origin_mode,
            "error": self.error,
            "last_sink_error": self.last_sink_error,
            "assembler": self.assembler.stats(),
            "clock": None if self.clock is None else self.clock.stats(),
            "dispatch_latency_ms": None if lat.size == 0 else {
                "p50": float(np.percentile(lat, 50)), "p99": float(np.percentile(lat, 99)), "max": float(lat.max())},
        }


# ---- hardware (Hikrobot MVS SDK; not run during development) ---------------------------------------------------------
def _sdk_module():
    from . import hik_sdk           # lazy: importing capture.py never touches the SDK
    return hik_sdk


class HikCamera:
    """One opened MV-CS020-10GC (exclusive access). Hardware only."""

    def __init__(self, sdk, info, spec: CameraSpec):
        from . import hik_sdk
        self._h = hik_sdk
        self.sdk = sdk
        ident = hik_sdk.gige_identity(info)
        self.serial, self.ip, self.netmask, self.host_nic_ip = (ident["serial"], ident["ip"], ident["netmask"],
                                                                ident["host_nic_ip"])
        self.model = ident["model"]
        self.spec = spec
        self.warnings: list[str] = []
        if spec.ip and spec.ip != self.ip:
            self.warnings.append(f"configured ip {spec.ip} but the camera is at {self.ip}")
        self.cam = sdk.MvCamera()
        hik_sdk.check(self.cam.MV_CC_CreateHandle(info), f"{self.serial} create handle")
        ret = self.cam.MV_CC_OpenDevice(sdk.MV_ACCESS_Exclusive, 0)
        if ret != 0:
            self.cam.MV_CC_DestroyHandle()
            raise hik_sdk.MvsError(f"{self.serial} open (close the MVS client or any program using the camera)", ret)
        self.nodes = hik_sdk.NodeAccess(sdk, self.cam, self.serial)
        self.width = self.height = None
        self.exposure_us = self.gain_db = None
        self.stats = {"frames": 0, "grab_timeouts": 0, "grab_errors": 0, "lost_packet_frames": 0,
                      "bad_size_or_format": 0, "last_error": None}
        self._grabbing = False
        self._open = True

    def configure(self, index: int, cfg: CaptureConfig) -> None:
        """Apply the capture settings (order as the hardware-tested scripts/hik_sync_capture_test.py configure)."""
        n = self.nodes
        self.cam.MV_CC_StopGrabbing()
        b = int(cfg.binning)
        n.set_enum("BinningHorizontal", f"BinningHorizontal{b}")
        n.set_enum("BinningVertical", f"BinningVertical{b}")
        for key in ("OffsetX", "OffsetY"):
            try:
                n.set_int(key, 0)
            except self._h.MvsError as e:
                self.warnings.append(str(e))
        n.set_int("Width", n.get_int_max("Width"))
        n.set_int("Height", n.get_int_max("Height"))
        n.set_enum("PixelFormat", cfg.pixel_format)
        n.set_enum("ExposureAuto", "Off")
        n.set_float("ExposureTime", float(cfg.exposure_us))
        if self.spec.gain_db is not None:
            n.set_enum("GainAuto", "Off")
            n.set_float("Gain", float(self.spec.gain_db))
        if cfg.packet_size == "optimal":
            packet = int(self.cam.MV_CC_GetOptimalPacketSize())
            if packet > 0:
                n.set_int("GevSCPSPacketSize", packet)
            else:
                self.warnings.append(f"MV_CC_GetOptimalPacketSize returned {packet}; packet size left unchanged")
        else:
            n.set_int("GevSCPSPacketSize", int(cfg.packet_size))
        n.set_int("GevSCPD", int(index) * int(cfg.scpd_step_ticks))
        if cfg.trigger_mode == "ptp_action":
            n.set_bool("AcquisitionFrameRateEnable", False)
            n.set_enum("TriggerMode", "On")
            n.set_enum("TriggerSource", "Action1")
            n.set_int("ActionDeviceKey", cfg.action.device_key)
            n.set_int("ActionGroupKey", cfg.action.group_key)
            n.set_int("ActionGroupMask", cfg.action.group_mask)
        else:
            n.set_enum("TriggerMode", "Off")
            n.set_bool("AcquisitionFrameRateEnable", True)
            n.set_float("AcquisitionFrameRate", float(cfg.fps))
        if cfg.sdk_image_node_num:
            self._h.check(self.cam.MV_CC_SetImageNodeNum(int(cfg.sdk_image_node_num)), f"{self.serial} image nodes")
        self.width, self.height = n.get_int("Width"), n.get_int("Height")
        self.exposure_us = n.get_float("ExposureTime")
        self.gain_db = n.try_get("float", "Gain")

    def enable_ptp(self) -> None:
        self.nodes.set_bool("GevIEEE1588", True)

    def ptp_status(self) -> str | None:
        return self.nodes.try_get("enum", "GevIEEE1588Status")

    def tick_hz(self) -> float:
        return float(self.nodes.get_int("GevTimestampTickFrequency"))

    def settings_report(self) -> dict:
        t = self.nodes.try_get
        return {
            "serial": self.serial, "model": self.model, "ip": self.ip, "netmask": self.netmask,
            "host_nic_ip": self.host_nic_ip, "firmware": t("string", "DeviceFirmwareVersion"),
            "width": t("int", "Width"), "height": t("int", "Height"),
            "binning_h": t("enum", "BinningHorizontal"), "binning_v": t("enum", "BinningVertical"),
            "pixel_format": t("enum", "PixelFormat"), "exposure_auto": t("enum", "ExposureAuto"),
            "exposure_us": t("float_range", "ExposureTime"), "gain_auto": t("enum", "GainAuto"),
            "gain_db": t("float_range", "Gain"), "trigger_mode": t("enum", "TriggerMode"),
            "trigger_source": t("enum", "TriggerSource"),
            "acquisition_frame_rate_enable": t("bool", "AcquisitionFrameRateEnable"),
            "acquisition_frame_rate": t("float", "AcquisitionFrameRate"),
            "resulting_frame_rate": t("float", "ResultingFrameRate"),
            "packet_size": t("int", "GevSCPSPacketSize"), "scpd": t("int", "GevSCPD"),
            "ptp_enabled": t("bool", "GevIEEE1588"), "ptp_status": t("enum", "GevIEEE1588Status"),
            "tick_hz": t("int", "GevTimestampTickFrequency"), "action_queue_size": t("int", "ActionQueueSize"),
            "link_speed_mbps": t("int", "GevLinkSpeed"), "balance_white_auto": t("enum", "BalanceWhiteAuto"),
            "warnings": list(self.warnings), "grab": dict(self.stats),
        }

    def start_grabbing(self) -> None:
        self._h.check(self.cam.MV_CC_StartGrabbing(), f"{self.serial} start grabbing")
        self._grabbing = True

    def stop_grabbing(self) -> None:
        if self._grabbing:
            self.cam.MV_CC_StopGrabbing()
            self._grabbing = False

    def grab_loop(self, push, stop: threading.Event, *, pixel_format: str, image_shape: tuple[int, ...],
                  tick_hz: float, timeout_ms: int) -> None:
        """Grab thread: one FrameRecord per frame to push(); corrupt frames are pushed with image None."""
        sdk = self.sdk
        want_type = int(getattr(sdk, self._h.PIXEL_TYPE_SYMBOL[pixel_format]))
        nbytes = int(np.prod(image_shape))
        h_want, w_want = int(image_shape[0]), int(image_shape[1])
        frame = sdk.MV_FRAME_OUT()
        no_data = int(sdk.MV_E_NODATA)
        while not stop.is_set():
            ctypes.memset(ctypes.byref(frame), 0, ctypes.sizeof(frame))
            ret = self.cam.MV_CC_GetImageBuffer(frame, int(timeout_ms))
            if ret != 0 or not frame.pBufAddr:
                key = "grab_timeouts" if (ret & 0xFFFFFFFF) == no_data else "grab_errors"
                self.stats[key] += 1
                if key == "grab_errors":
                    self.stats["last_error"] = f"0x{ret & 0xFFFFFFFF:08x}"
                continue
            t_rx = host_now_s()
            img, lost, ok_geom, ticks, frame_num = None, -1, False, -1, -1
            try:
                info = frame.stFrameInfo
                ticks = (int(info.nDevTimeStampHigh) << 32) | int(info.nDevTimeStampLow)
                lost = int(info.nLostPacket)
                frame_num = int(info.nFrameNum)
                ok_geom = (int(info.enPixelType) == want_type and int(info.nHeight) == h_want
                           and int(info.nWidth) == w_want and int(info.nFrameLen) >= nbytes)
                if lost == 0 and ok_geom:
                    img = np.empty(image_shape, dtype=np.uint8)
                    ctypes.memmove(img.ctypes.data, frame.pBufAddr, nbytes)
            finally:
                self.cam.MV_CC_FreeImageBuffer(frame)
            self.stats["frames"] += 1
            if lost:
                self.stats["lost_packet_frames"] += 1
            elif not ok_geom:
                self.stats["bad_size_or_format"] += 1
            push(FrameRecord(self.serial, frame_num, ticks / tick_hz, t_rx, img, lost, ticks))

    def close(self) -> None:
        if self._open:
            self.stop_grabbing()
            self.cam.MV_CC_CloseDevice()
            self.cam.MV_CC_DestroyHandle()
            self._open = False


def wait_ptp_lock(cams: Sequence[HikCamera], *, timeout_s: float, poll_s: float = 0.5,
                  allow_external_master: bool = False) -> tuple[dict, float]:
    """Enable GevIEEE1588 on every camera and wait for exactly one Master + (N-1) Slave (or N Slave with an external
    master if allowed). RuntimeError with the last states on timeout."""
    for c in cams:
        c.enable_ptp()
    t0 = host_now_s()
    while True:
        states = {c.serial: c.ptp_status() for c in cams}
        n_master = sum(s == "Master" for s in states.values())
        n_slave = sum(s == "Slave" for s in states.values())
        if (n_master == 1 and n_slave == len(cams) - 1) or (allow_external_master and n_slave == len(cams)):
            return states, host_now_s() - t0
        if host_now_s() - t0 > timeout_s:
            raise RuntimeError(f"PTP did not lock within {timeout_s:.0f} s: {states}")
        time.sleep(poll_s)


def clock_agreement(cams: Sequence[HikCamera], tick_hz: float, repeats: int = 20) -> dict:
    """Back-to-back latches of every camera clock: offset to camera 0 after removing the host time between the
    latches (ms). Limited by the host read delay (g1_teleop/reports/2026-11-09-hik-poe-sync.md: median <= 0.015 ms)."""
    rows = []
    for _ in range(max(1, int(repeats))):
        sample = []
        for c in cams:
            ticks, h0, h1 = c.nodes.latch_timestamp()
            sample.append((ticks / tick_hz, 0.5 * (h0 + h1), h1 - h0))
        ref_dev, ref_host, _ = sample[0]
        rows.append([(dev - ref_dev) - (host - ref_host) for dev, host, _ in sample])
    off_ms = np.array(rows) * 1e3
    return {"serials": [c.serial for c in cams],
            "median_offset_vs_cam0_ms": np.median(off_ms, axis=0).round(4).tolist(),
            "p10_p90_spread_ms": (np.percentile(off_ms, 90, axis=0) - np.percentile(off_ms, 10, axis=0)).round(4).tolist()}


class ActionTrigger:
    """Issues scheduled Action1 commands on the device-time grid (hardware only; see module docstring)."""

    def __init__(self, sdk, ref_cam: HikCamera, *, tick_hz: float, fps: float, cfg: ActionConfig, broadcast_ip: str,
                 host_nic_ip: str, latch_cfg: LatchClockConfig | None = None):
        from . import hik_sdk
        self._h = hik_sdk
        self.sdk, self.ref_cam = sdk, ref_cam
        self.tick_hz, self.fps, self.cfg = float(tick_hz), float(fps), cfg
        self.period_s = 1.0 / self.fps
        self.lead_s = cfg.lead_fraction_of_period * self.period_s
        check_action_lead(self.lead_s, self.period_s, cfg.min_lead_s)
        self.latch = LatchClock(latch_cfg)
        self.ref_ticks: int | None = None
        self.start_ticks: int | None = None
        self._bcast = broadcast_ip.encode("ascii")          # kept alive: the struct holds a char pointer to it
        self.info = sdk.MV_ACTION_CMD_INFO()
        self.results = sdk.MV_ACTION_CMD_RESULT_LIST()
        self.info.nDeviceKey, self.info.nGroupKey, self.info.nGroupMask = cfg.device_key, cfg.group_key, cfg.group_mask
        self.info.pBroadcastAddress = self._bcast
        self.info.bSpecialNetEnable = 1
        self.info.nSpecialNetIP = hik_sdk.u32_from_ip(host_nic_ip)
        self.info.bActionTimeEnable = 1
        self.stats = {"issued": 0, "skipped_late": 0, "issue_errors": 0, "last_issue_error": None, "ack_checks": 0,
                      "ack_status_counts": {}, "relatches": 0, "relatch_errors": 0, "min_margin_ms": None,
                      "lead_ms": self.lead_s * 1e3, "broadcast": broadcast_ip, "first_acks": []}

    def _latch(self) -> None:
        ticks, h0, h1 = self.ref_cam.nodes.latch_timestamp()
        if self.ref_ticks is None:
            self.ref_ticks = int(ticks)
        self.latch.add((int(ticks) - self.ref_ticks) / self.tick_hz, h0, h1)

    def prepare(self, n_latches: int = 5) -> int:
        """Latch the reference camera, place trigger 0 start_delay_s from now; returns its absolute device tick."""
        for _ in range(max(1, int(n_latches))):
            self._latch()
        now_rel = float(self.latch.to_dev(host_now_s()))
        self.start_ticks = self.ref_ticks + int(round((now_rel + self.cfg.start_delay_s) * self.tick_hz))
        return self.start_ticks

    def _issue(self, fire_ticks: int, want_ack: bool) -> None:
        self.info.nActionTime = int(fire_ticks)
        self.info.nTimeOut = int(self.cfg.ack_timeout_ms) if want_ack else 0
        ret = self.sdk.MvCamera.MV_GIGE_IssueActionCommand(self.info, self.results)
        if ret != 0:
            self.stats["issue_errors"] += 1
            self.stats["last_issue_error"] = f"0x{ret & 0xFFFFFFFF:08x}"
        if want_ack:
            self.stats["ack_checks"] += 1
            acks = []
            for i in range(int(self.results.nNumResults)):
                r = self.results.pResults[i]
                code = int(r.nStatus) & 0xFFFF
                name = self._h.ACTION_STATUS.get(code, f"0x{code:04x}")
                self.stats["ack_status_counts"][name] = self.stats["ack_status_counts"].get(name, 0) + 1
                acks.append((self._h.c_text(r.strDeviceAddress), name))
            if len(self.stats["first_acks"]) < self.cfg.ack_first_n:
                self.stats["first_acks"].append({"ret": f"0x{ret & 0xFFFFFFFF:08x}", "acks": acks})

    def run(self, stop: threading.Event) -> None:
        if self.start_ticks is None:
            raise RuntimeError("ActionTrigger.prepare() must run first")
        k = 0
        next_relatch = host_now_s() + self.cfg.relatch_period_s
        while not stop.is_set():
            fire_ticks = action_fire_ticks(self.start_ticks, k, self.tick_hz, self.fps)
            fire_host = float(self.latch.to_host((fire_ticks - self.ref_ticks) / self.tick_hz))
            issue_at = fire_host - self.lead_s
            while not stop.is_set():
                rem = issue_at - host_now_s()
                if rem <= 0.0:
                    break
                time.sleep(min(rem, 0.05))
            if stop.is_set():
                break
            margin = fire_host - host_now_s()
            if margin < self.cfg.min_lead_s:
                self.stats["skipped_late"] += 1          # never issued for a time (almost) past
            else:
                want_ack = k < self.cfg.ack_first_n or (self.cfg.ack_every_n > 0 and k % self.cfg.ack_every_n == 0)
                self._issue(fire_ticks, want_ack)
                self.stats["issued"] += 1
                m = margin * 1e3
                self.stats["min_margin_ms"] = m if self.stats["min_margin_ms"] is None else min(self.stats["min_margin_ms"], m)
            k += 1
            if host_now_s() >= next_relatch:            # right after issuing: a full period of slack
                try:
                    self._latch()
                    self.stats["relatches"] += 1
                except self._h.MvsError:
                    self.stats["relatch_errors"] += 1
                next_relatch += self.cfg.relatch_period_s
        self.stats["triggers_scheduled"] = k
        self.stats["latch_clock"] = self.latch.stats()


class HikRig:
    """The camera rig of configs/camera_rig.json: open -> start(sinks) -> stop -> close (hardware only)."""

    def __init__(self, config: CaptureConfig, *, sdk=None):
        self.cfg = config
        self.sdk = sdk
        self.cams: list[HikCamera] = []
        self.tick_hz: float | None = None
        self.ptp_states: dict | None = None
        self.ptp_lock_s: float | None = None
        self.agreement: dict | None = None
        self.settings: list[dict] = []
        self.session: CaptureSession | None = None
        self.trigger: ActionTrigger | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._initialized = False
        self.thread_errors: list[str] = []

    def __enter__(self) -> "HikRig":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        try:
            self.stop()
        finally:
            self.close()

    def open(self) -> None:
        hik_sdk = _sdk_module()
        sdk = self.sdk = self.sdk if self.sdk is not None else hik_sdk.load_mvs_sdk(self.cfg.sdk)
        hik_sdk.check(sdk.MvCamera.MV_CC_Initialize(), "MV_CC_Initialize")
        self._initialized = True
        try:
            infos = hik_sdk.enumerate_gige_devices(sdk)
            by_serial = {hik_sdk.gige_identity(i)["serial"]: i for i in infos}
            missing = [s for s in self.cfg.serials if s not in by_serial]
            if missing:
                raise RuntimeError(f"cameras {missing} not found; visible: {sorted(by_serial)}")
            for spec in self.cfg.cameras:
                self.cams.append(HikCamera(sdk, by_serial[spec.serial], spec))
            for i, c in enumerate(self.cams):
                c.configure(i, self.cfg)
            shapes = {(c.height, c.width) for c in self.cams}
            if len(shapes) != 1:
                raise RuntimeError(f"cameras report different image sizes {shapes}")
            self.ptp_states, self.ptp_lock_s = wait_ptp_lock(
                self.cams, timeout_s=self.cfg.ptp_lock_timeout_s, poll_s=self.cfg.ptp_poll_s,
                allow_external_master=self.cfg.ptp_allow_external_master)
            ticks = {c.serial: c.tick_hz() for c in self.cams}
            if len(set(ticks.values())) != 1:
                raise RuntimeError(f"cameras report different GevTimestampTickFrequency {ticks}")
            self.tick_hz = float(next(iter(ticks.values())))
            self.agreement = clock_agreement(self.cams, self.tick_hz, self.cfg.ptp_agreement_latches)
            self.settings = [c.settings_report() for c in self.cams]
        except BaseException:
            self.close()
            raise

    @property
    def image_shape(self) -> tuple[int, ...]:
        h, w = self.cams[0].height, self.cams[0].width
        return (h, w, 3) if self.cfg.pixel_format == "BGR8" else (h, w)

    def ptp_status(self) -> dict:
        return {c.serial: c.ptp_status() for c in self.cams}

    def start(self, *, sinks: Iterable = (), max_skew_s: float | None = None) -> CaptureSession:
        """Start acquisition; bundles go to `sinks`. max_skew_s overrides the gate (diagnostic measurement only)."""
        if not self.cams or self.tick_hz is None:
            raise RuntimeError("open() first")
        cfg = self.cfg
        asm = build_assembler(cfg, image_shape=self.image_shape, exposure_us=float(self.cams[0].exposure_us),
                              max_skew_s=max_skew_s)
        action = cfg.trigger_mode == "ptp_action"
        self.session = CaptureSession(asm, clock=ClockMapper(cfg.clock), sinks=sinks,
                                      record_queue_len=cfg.record_queue_len,
                                      origin="deferred" if action else "phase_centred",
                                      max_origin_spread_s=cfg.max_origin_spread_s, latency_stats=True)
        self.session.start()
        self._stop.clear()
        for c in self.cams:
            c.start_grabbing()
        for c in self.cams:
            self._spawn(f"grab_{c.serial}", c.grab_loop, self.session.push_record, self._stop,
                        pixel_format=cfg.pixel_format, image_shape=self.image_shape, tick_hz=self.tick_hz,
                        timeout_ms=cfg.grab_timeout_ms)
        if action:
            hik_sdk = _sdk_module()
            ref = self.cams[0]
            self.trigger = ActionTrigger(self.sdk, ref, tick_hz=self.tick_hz, fps=cfg.fps, cfg=cfg.action,
                                         broadcast_ip=hik_sdk.broadcast_address(ref.ip, ref.netmask),
                                         host_nic_ip=ref.host_nic_ip, latch_cfg=cfg.latch)
            start_ticks = self.trigger.prepare()
            self.session.set_origin(start_ticks / self.tick_hz)
            self._spawn("action_trigger", self.trigger.run, self._stop)
        return self.session

    def _spawn(self, name: str, fn, *args, **kwargs) -> None:
        def guarded():
            try:
                fn(*args, **kwargs)
            except BaseException as e:     # surfaced in report() / by the tools; stops the capture
                self.thread_errors.append(f"{name}: {e!r}")
                self._stop.set()
        t = threading.Thread(target=guarded, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()
        for c in self.cams:
            try:
                c.stop_grabbing()
            except Exception as e:  # noqa: BLE001 - report and continue shutting down
                self.thread_errors.append(f"stop {c.serial}: {e!r}")
        if self.session is not None:
            self.session.stop(flush=True)

    def close(self) -> None:
        for c in self.cams:
            try:
                c.close()
            except Exception as e:  # noqa: BLE001
                self.thread_errors.append(f"close {c.serial}: {e!r}")
        self.cams = []
        if self._initialized:
            self.sdk.MvCamera.MV_CC_Finalize()
            self._initialized = False

    def report(self) -> dict:
        return {"trigger_mode": self.cfg.trigger_mode, "fps": self.cfg.fps, "binning": self.cfg.binning,
                "exposure_us_configured": self.cfg.exposure_us, "tick_hz": self.tick_hz,
                "ptp_states_at_lock": self.ptp_states, "ptp_lock_s": self.ptp_lock_s,
                "clock_agreement": self.agreement, "cameras": self.settings,
                "grab": {c.serial: dict(c.stats) for c in self.cams},
                "action": None if self.trigger is None else dict(self.trigger.stats),
                "session": None if self.session is None else self.session.stats(),
                "thread_errors": list(self.thread_errors)}
