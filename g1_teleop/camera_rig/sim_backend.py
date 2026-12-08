"""Ported from g1_imitation/core/r1_hik_capture.py (SimulatedBayerCaptureBackend: deterministic simulated BayerRG8
rig with injected skew and dropped cameras) (git 97c45ce + working tree 2026-11-11). Changes: produces per-camera
FrameRecords (the same records the hardware grab threads produce) in host arrival order instead of finished bundles;
adds device/host clock drift, receive delay and jitter, stalls, frames lost in transit, corrupt frames, missed
triggers, dead and unsynchronised cameras, per-frame identity stamps and ground-truth arrays for tests.

Deterministic simulated camera rig (for tests and offline development; NOT a camera model for perception).

Input:   SimRigConfig (all randomness from one seed).
Output:  SimulatedRig.records(): FrameRecord stream sorted by host arrival time (ties: camera order); one camera's
         records are in its frame order, as with one grab thread per camera. Ground truth in SimulatedRig.truth.
Model (seconds): trigger k fires at device time T_k = t0_dev_s + k / fps. Camera c's timestamp is
         T_k + exposure_skew_s[c] + N(0, timestamp_jitter_s) (+ unsynced_offset_s for an unsynchronised camera: a wrong
         timestamp, the exposure itself happened on time). Host clock: host(t_dev) = host_t0_s + (t_dev - t0_dev_s) *
         (1 + drift_ppm 1e-6). Arrival = host(T_k + exposure_skew_s[c]) + min_delay_s + camera_delay_s[c] + jitter
         (uniform(0, host_jitter_s) or exponential with mean host_jitter_s), held to the end of any stall window, and
         never earlier than that camera's previous frame. Missed trigger: no frame, frame_num does not advance. Lost in
         transit: frame_num advances, nothing is delivered. Corrupt: delivered with image None and lost_packets > 0.
Images:  (H, W) or (H, W, 3) uint8 per camera: a seeded random base image rolled by the frame index, with a stamp in
         the first 10 bytes (frame index uint64 LE, camera index, 0xA5) so any stale or misplaced view is detectable
         (decode_stamp).
Time base: device seconds for dev_timestamp_s; host seconds (synthetic monotonic) for host_rx_s.
Failure: ValueError on an inconsistent configuration. Simulation only: no statement about real cameras follows from it.
Verified: g1_teleop/tests/test_camera_sim.py (determinism, drops, skew, invalid cameras, arrival order).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from ..contracts.messages import PIXEL_FORMATS
from .sync import FrameRecord

STAMP_MAGIC = 0xA5
STAMP_BYTES = 10


@dataclass(frozen=True)
class SimRigConfig:
    camera_serials: tuple[str, ...] = ("SIM00", "SIM01", "SIM02", "SIM03")
    n_frames: int = 120
    fps: float = 60.0
    image_shape: tuple[int, ...] = (24, 32)        # (H, W) for BayerRG8 / Mono8, (H, W, 3) for BGR8
    pixel_format: str = "BayerRG8"
    exposure_us: float = 6000.0
    seed: int = 0
    t0_dev_s: float = 1000.0                       # device (PTP) time of trigger 0
    host_t0_s: float = 50.0                        # host time of trigger 0
    drift_ppm: float = 0.0                         # host clock rate - 1 relative to the device clock, ppm
    exposure_skew_s: tuple[float, ...] | None = None   # per camera, true exposure offset (timestamp follows it)
    timestamp_jitter_s: float = 0.0                # Gaussian sigma of the device timestamp noise
    min_delay_s: float = 0.004                     # exposure -> host minimum delay (readout, transfer, driver)
    camera_delay_s: tuple[float, ...] | None = None    # extra per-camera delay (packet stagger, link)
    host_jitter_s: float = 0.0
    host_jitter_dist: str = "uniform"              # "uniform" (0, host_jitter_s) or "exponential" (mean)
    drop_prob: float = 0.0                         # lost in transit
    corrupt_prob: float = 0.0                      # delivered with lost packets
    miss_prob: float = 0.0                         # trigger missed by the camera
    drops: tuple[tuple[int, int], ...] = ()        # explicit (frame index, camera index) lost in transit
    corrupt: tuple[tuple[int, int], ...] = ()      # explicit (frame index, camera index) corrupt
    misses: tuple[tuple[int, int], ...] = ()       # explicit (frame index, camera index) missed triggers
    dead_cams: tuple[int, ...] = ()                # never deliver anything
    unsynced_cams: tuple[int, ...] = ()            # timestamps carry unsynced_offset_s
    unsynced_offset_s: float = 3.0e-3
    stalls: tuple[tuple[float, float], ...] = ()   # (start, duration) in host seconds after host_t0_s
    frame_num0: int = 1

    def __post_init__(self):
        n = len(self.camera_serials)
        if n < 1 or len(set(self.camera_serials)) != n:
            raise ValueError("camera_serials must be non-empty and unique")
        if self.pixel_format not in PIXEL_FORMATS:
            raise ValueError(f"pixel_format {self.pixel_format!r} not in {PIXEL_FORMATS}")
        want = 3 if self.pixel_format == "BGR8" else 2
        shp = tuple(self.image_shape)
        if len(shp) != want or (want == 3 and shp[2] != 3) or any(v <= 0 for v in shp):
            raise ValueError(f"image_shape {shp} does not fit {self.pixel_format}")
        if int(np.prod(shp)) < STAMP_BYTES:
            raise ValueError(f"images need at least {STAMP_BYTES} bytes for the identity stamp")
        if not (self.n_frames >= 0 and self.fps > 0 and self.exposure_us > 0):
            raise ValueError("n_frames >= 0, fps > 0 and exposure_us > 0 are required")
        for name in ("exposure_skew_s", "camera_delay_s"):
            v = getattr(self, name)
            if v is not None and len(v) != n:
                raise ValueError(f"{name} needs one value per camera")
        for name in ("drop_prob", "corrupt_prob", "miss_prob"):
            if not 0.0 <= float(getattr(self, name)) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.host_jitter_dist not in ("uniform", "exponential"):
            raise ValueError("host_jitter_dist must be 'uniform' or 'exponential'")
        if self.min_delay_s < 0 or self.host_jitter_s < 0 or self.timestamp_jitter_s < 0:
            raise ValueError("delays and jitters must be >= 0")
        for c in tuple(self.dead_cams) + tuple(self.unsynced_cams):
            if not 0 <= int(c) < n:
                raise ValueError(f"camera index {c} out of range")


@dataclass
class SimTruth:
    """Ground truth of a simulated run (tests only; never a perception input). Arrays are (N_cams, n_frames)."""
    trigger_dev_s: np.ndarray            # (K,) T_k
    trigger_host_s: np.ndarray           # (K,) host time of T_k
    exposure_dev_s: np.ndarray           # true exposure device time T_k + skew (NaN if not produced)
    timestamp_dev_s: np.ndarray          # reported timestamp (NaN if not produced)
    host_rx_s: np.ndarray                # arrival host time (NaN if not delivered)
    produced: np.ndarray                 # camera produced a frame for trigger k
    delivered: np.ndarray                # record delivered (possibly corrupt)
    corrupt: np.ndarray                  # delivered with image None
    frame_num: np.ndarray                # frame number of produced frames (-1 otherwise)
    host_of_dev: tuple[float, float, float] = field(default=(0.0, 0.0, 1.0))  # (host_t0, t0_dev, rate)

    def host_from_dev(self, t_dev_s):
        h0, t0, rate = self.host_of_dev
        return h0 + (np.asarray(t_dev_s, dtype=np.float64) - t0) * rate


def decode_stamp(image: np.ndarray) -> tuple[int, int] | None:
    """(camera index, frame index) stamped by the simulator, or None if the image carries no stamp."""
    b = np.ascontiguousarray(image).reshape(-1)[:STAMP_BYTES].tobytes()
    if len(b) < STAMP_BYTES or b[9] != STAMP_MAGIC:
        return None
    return int(b[8]), int.from_bytes(b[:8], "little")


class SimulatedRig:
    """Deterministic camera rig producing FrameRecords (see module docstring)."""

    def __init__(self, config: SimRigConfig | None = None):
        self.cfg = cfg = config or SimRigConfig()
        n, K = len(cfg.camera_serials), int(cfg.n_frames)
        rng = np.random.default_rng(cfg.seed)
        # all random draws first, in a fixed order (determinism does not depend on which options are used)
        u_miss = rng.random((n, K))
        u_drop = rng.random((n, K))
        u_corrupt = rng.random((n, K))
        ts_noise = rng.standard_normal((n, K))
        jit = rng.random((n, K)) if cfg.host_jitter_dist == "uniform" else rng.exponential(1.0, (n, K))
        self._base = [rng.integers(0, 256, size=cfg.image_shape, dtype=np.uint8) for _ in range(n)]

        k = np.arange(K, dtype=np.float64)
        rate = 1.0 + cfg.drift_ppm * 1e-6
        trig_dev = cfg.t0_dev_s + k / cfg.fps
        skew = np.zeros(n) if cfg.exposure_skew_s is None else np.asarray(cfg.exposure_skew_s, dtype=np.float64)
        cam_delay = np.zeros(n) if cfg.camera_delay_s is None else np.asarray(cfg.camera_delay_s, dtype=np.float64)
        produced = u_miss >= cfg.miss_prob
        for (fk, c) in cfg.misses:
            produced[c, fk] = False
        lost = (u_drop < cfg.drop_prob) & produced
        for (fk, c) in cfg.drops:
            lost[c, fk] = produced[c, fk]
        for c in cfg.dead_cams:
            lost[c, :] = produced[c, :]
        delivered = produced & ~lost
        corrupt = (u_corrupt < cfg.corrupt_prob) & delivered
        for (fk, c) in cfg.corrupt:
            corrupt[c, fk] = delivered[c, fk]

        expo = trig_dev[None, :] + skew[:, None]
        stamp_t = expo + cfg.timestamp_jitter_s * ts_noise
        for c in cfg.unsynced_cams:
            stamp_t[c] = stamp_t[c] + cfg.unsynced_offset_s
        host_of = lambda t: cfg.host_t0_s + (t - cfg.t0_dev_s) * rate   # noqa: E731
        rx = host_of(expo) + cfg.min_delay_s + cam_delay[:, None] + cfg.host_jitter_s * jit
        for (s0, dur) in cfg.stalls:
            a, b = cfg.host_t0_s + s0, cfg.host_t0_s + s0 + dur
            inside = (rx >= a) & (rx < b)
            rx = np.where(inside, b + 1e-6 * np.cumsum(inside, axis=1), rx)
        for c in range(n):                                  # one grab thread per camera: arrivals in frame order
            rx[c] = np.maximum.accumulate(np.where(delivered[c], rx[c], -np.inf))
        frame_num = np.where(produced, cfg.frame_num0 + np.cumsum(produced, axis=1) - 1, -1)

        self.truth = SimTruth(
            trigger_dev_s=trig_dev, trigger_host_s=host_of(trig_dev),
            exposure_dev_s=np.where(produced, expo, np.nan), timestamp_dev_s=np.where(produced, stamp_t, np.nan),
            host_rx_s=np.where(delivered, rx, np.nan), produced=produced, delivered=delivered, corrupt=corrupt,
            frame_num=frame_num.astype(np.int64), host_of_dev=(cfg.host_t0_s, cfg.t0_dev_s, rate))
        cc, kk = np.nonzero(delivered)
        order = np.lexsort((cc, rx[cc, kk]))               # by arrival time, then camera index
        self._order = [(int(cc[i]), int(kk[i])) for i in order]

    @property
    def camera_serials(self) -> tuple[str, ...]:
        return self.cfg.camera_serials

    def frame_image(self, cam: int, k: int) -> np.ndarray:
        """The image camera `cam` delivers for trigger k (deterministic)."""
        base = self._base[cam]
        img = np.roll(base, shift=int(k) % base.shape[1], axis=1)
        flat = img.reshape(-1)
        flat[:8] = np.frombuffer(int(k).to_bytes(8, "little"), dtype=np.uint8)
        flat[8] = cam & 0xFF
        flat[9] = STAMP_MAGIC
        return img

    def records(self) -> Iterator[FrameRecord]:
        """FrameRecords in host arrival order."""
        T = self.truth
        for c, k in self._order:
            bad = bool(T.corrupt[c, k])
            yield FrameRecord(serial=self.cfg.camera_serials[c], frame_num=int(T.frame_num[c, k]),
                              dev_timestamp_s=float(T.timestamp_dev_s[c, k]), host_rx_s=float(T.host_rx_s[c, k]),
                              image=None if bad else self.frame_image(c, k), lost_packets=3 if bad else 0)

    def records_of_camera(self, cam: int) -> list[FrameRecord]:
        """One camera's records in its frame order (for per-camera producer threads)."""
        return [r for r in self.records() if r.serial == self.cfg.camera_serials[cam]]

    def expected_complete_triggers(self) -> np.ndarray:
        """Trigger indices where every camera delivered a usable frame (an upper bound for complete-only assembly)."""
        T = self.truth
        return np.nonzero(np.all(T.delivered & ~T.corrupt, axis=0))[0]
