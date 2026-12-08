"""Shared-memory reference bus under concurrency (重构方案 §1.1 latest-state overwrite).

Tear detection ("latest() never returns a torn sample"). Every element of every sample encodes its sample number, so
a mix of two samples is detected (test_bus_helpers.check_encoded):
- lapping writers keep rewriting the very slot readers are directed to, following the seqlock protocol, which is what
  an honest publisher does when it completes two publishes during one read: a writer THREAD (>= 5 kHz, GIL switch
  interval 20 us, payload copied in chunks so that a GIL switch can leave the slot half written) against a reader
  thread for >= 1 s, and a writer PROCESS (true parallelism; payload in one copy like the publisher, and in chunks)
  against the test process.
- mutation self-check: the same harnesses with a naive reader (pub_count, then a copy of the announced slot, no seq or
  CRC checks) MUST see torn samples, which shows the harnesses can detect tearing at all.
Honest-publisher stress (latch, throughput, strictly increasing samples). These are NOT evidence of tear detection:
with two latch slots an honest writer almost never touches the slot being read, and a naive reader passed them too in
a mutation run on 2026-11-12. Writer thread >= 5 kHz through ShmReferencePublisher with a reader thread for >= 1 s, and
the same across processes.
Lifecycle across processes: multiprocessing "spawn" child publishes, parent subscribes (seq strictly increasing, ages
finite and small); a SIGKILLed publisher leaves a readable sample and its segment is retired by the next publisher; a
second publisher is refused across processes; subscriber processes never unlink.
Measurements (latency, age, time until BusError, stress counts) are printed (pytest -s) and written to
outputs/g1_teleop/bus/<tag>_py3X_<run id>.json only when G1T_RECORD_MEASUREMENTS=1, so a rerun never overwrites a file
cited as evidence. The CPU is shared with other jobs: every timing assertion is loose, the numbers are indicative only.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import platform
import signal
import sys
import threading
import time

import numpy as np
import pytest

from g1_teleop.assets import output_dir
from g1_teleop.bus import shm_seqlock as S
from g1_teleop.bus.shm_seqlock import (
    BusError, PublisherExistsError, ShmReferencePublisher, ShmReferenceSubscriber, inspect_segment, reference_is_fresh,
)
from g1_teleop.contracts.conventions import host_now_s

from . import test_bus_helpers as H

X86_64 = platform.machine() in ("x86_64", "AMD64")
SPAWN = mp.get_context("spawn")
START_TIMEOUT_S = 120.0       # a spawn child imports numpy + scipy; generous because the machine is shared
LAP_CHUNK = 7                 # values per piece in chunked lapping writes (77 values = 11 pieces)
RUN_ID = f"{time.strftime('%Y%m%dT%H%M%S')}_{os.getpid()}"


@pytest.fixture
def bus_name():
    name = H.unique_bus_name("c")
    yield name
    H.cleanup_bus(name)


class _Child:
    """Start a spawn child; on exit join it, killing it if it hangs."""

    def __init__(self, target, *args) -> None:
        self.p = SPAWN.Process(target=target, args=args, daemon=True)

    def __enter__(self):
        self.p.start()
        return self.p

    def __exit__(self, *exc) -> None:
        self.p.join(60)
        if self.p.is_alive():
            self.p.kill()
            self.p.join(10)


def _pct(values, scale: float) -> dict:
    v = np.asarray(values, dtype=np.float64) * scale
    if v.size == 0:
        return {"n": 0}
    p50, p99 = np.percentile(v, [50, 99])
    return {"n": int(v.size), "p50": float(p50), "p99": float(p99), "max": float(v.max())}


def _record(tag: str, data: dict) -> None:
    """Print a measurement; write it to a run-specific file only when G1T_RECORD_MEASUREMENTS=1 (never overwrites)."""
    data = dict(data)
    data["conditions"] = {
        "python": sys.version.split()[0], "executable": os.path.basename(sys.executable),
        "machine": platform.machine(), "cpu_count": os.cpu_count(), "loadavg_1_5_15": list(os.getloadavg()),
        "date_local": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": RUN_ID,
        "note": "shared CPU (other jobs running); indicative numbers, not a benchmark",
    }
    print(f"\n[bus measurement] {tag}: {json.dumps(data)}")
    if os.environ.get("G1T_RECORD_MEASUREMENTS") == "1":
        path = output_dir("bus") / f"{tag}_py{sys.version_info.major}{sys.version_info.minor}_{RUN_ID}.json"
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _read_loop(sub: ShmReferenceSubscriber, duration_s: float, *, check_t_host: bool = True,
               record_ages: bool = False, stop_event=None, yield_every: int = 0) -> dict:
    """Poll latest() for duration_s, checking every returned sample for internal consistency. yield_every > 0
    sleeps 1 us (about 60 us with Linux timer slack) every that many calls, handing the GIL to a writer thread."""
    out = {"calls": 0, "reads": 0, "none": 0, "busy": 0, "distinct": 0, "n_errors": 0, "first_errors": [],
           "backwards": 0, "new_seqs": [], "ages_s": []}
    last_seq = -1
    last_t = None
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < duration_s:
        if stop_event is not None and stop_event.is_set():
            break
        out["calls"] += 1
        if yield_every and out["calls"] % yield_every == 0:
            time.sleep(1e-6)
        try:
            ref = sub.latest()
        except BusError:
            out["busy"] += 1
            continue
        t_seen = host_now_s()
        if ref is None:
            out["none"] += 1
            continue
        out["reads"] += 1
        err = H.check_encoded(ref, check_t_host=check_t_host)
        if err is not None:
            out["n_errors"] += 1
            if len(out["first_errors"]) < 5:
                out["first_errors"].append(err)
        if ref.seq < last_seq:
            out["backwards"] += 1
        if ref.seq != last_seq:
            out["distinct"] += 1
        last_seq = ref.seq
        if record_ages and ref.t_host_publish_s != last_t:
            out["new_seqs"].append(int(ref.seq))
            out["ages_s"].append(t_seen - ref.t_host_publish_s)
            last_t = ref.t_host_publish_s
    out["elapsed_s"] = time.perf_counter() - t0
    return out


def _summary(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in ("new_seqs", "ages_s")}


# ---- tear detection: lapping writers + mutation self-check -----------------------------------------------------------
def _naive_read(seg) -> tuple[int, np.ndarray | None]:
    """Mutation of ShmReferenceSubscriber._read without its seq and CRC checks (test harness self-check only)."""
    n = int(seg.m.u64[S.W_PUB_COUNT])
    if n == 0:
        return 0, None
    return n, seg.m.slots[(n - 1) & 1].copy()


def _lapping_subscriber(bus_name: str, naive: bool) -> ShmReferenceSubscriber:
    # validate=False: a torn sample must reach check_encoded instead of being turned into a BusError by validate()
    sub = ShmReferenceSubscriber(bus_name, validate=False)
    if naive:
        sub._read = _naive_read            # instance attribute shadows the method
    return sub


def _threaded_lapping_run(bus_name: str, *, naive: bool, chunk: int | None, duration_s: float = 1.2) -> dict:
    """A writer thread laps the reader thread on every write (H.lapping_write into the announced slot)."""
    pub = ShmReferencePublisher(bus_name)                 # owns the segment; the hostile writer bypasses it
    pub.publish(H.encoded_reference(1), t_host_s=H.encoded_t_host(1))
    sub = _lapping_subscriber(bus_name, naive)
    raw = H.RawSegment(bus_name)
    n0 = int(raw.u64[S.W_PUB_COUNT])
    j = (n0 - 1) & 1
    stop = threading.Event()
    w: dict = {"n": 0, "exc": None}
    r: dict = {"exc": None}

    def writer():
        try:
            u, slot, base = raw.u64, raw.m.slots[j], S.SLOT_BASE[j]
            k = n0
            while not stop.is_set():
                k += 2
                H.lapping_write(u, slot, base, k, chunk)
                w["n"] += 1
        except BaseException as e:      # pragma: no cover - reported by the assertion of the caller
            w["exc"] = repr(e)

    def reader():
        try:
            r.update(_read_loop(sub, 60.0, stop_event=stop, yield_every=8))
        except BaseException as e:      # pragma: no cover
            r["exc"] = repr(e)

    old = sys.getswitchinterval()
    sys.setswitchinterval(2e-5)         # let the GIL switch inside the writes and reads, not only every 5 ms
    try:
        threads = [threading.Thread(target=writer, daemon=True), threading.Thread(target=reader, daemon=True)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        time.sleep(duration_s)
        stop.set()
        for t in threads:
            t.join(60)
        elapsed = time.perf_counter() - t0
    finally:
        sys.setswitchinterval(old)
    info = sub.info()
    raw.close()
    sub.close()
    pub.close()
    return {"mode": "threads", "naive": naive, "chunk": chunk, "writer_rate_hz": w["n"] / elapsed,
            "n_written": w["n"], "elapsed_s": elapsed, "writer_exc": w["exc"], "reader_exc": r["exc"],
            "reader": r, "subscriber_info": info}


def _process_lapping_run(bus_name: str, *, naive: bool, chunk: int | None, duration_s: float = 1.2) -> dict:
    """A raw writer process laps the reader (this process) on every write (H.child_raw_lapping_writer)."""
    pub = ShmReferencePublisher(bus_name)
    pub.publish(H.encoded_reference(1), t_host_s=H.encoded_t_host(1))
    sub = _lapping_subscriber(bus_name, naive)
    ready, stop = SPAWN.Event(), SPAWN.Event()
    recv, send = SPAWN.Pipe(duplex=False)
    with _Child(H.child_raw_lapping_writer, bus_name, 60.0, 20e-6, chunk, ready, stop, send) as p:
        try:
            assert ready.wait(START_TIMEOUT_S), "raw writer child did not start"
            res = _read_loop(sub, duration_s)
        finally:
            stop.set()
        assert recv.poll(60), "raw writer child did not report"
        wstats = recv.recv()
    info = sub.info()
    sub.close()
    pub.close()
    return {"mode": "process", "naive": naive, "chunk": chunk, "writer": wstats, "exitcode": p.exitcode,
            "reader": res, "subscriber_info": info}


def _lap_record(tag: str, out: dict) -> None:
    rec = {k: v for k, v in out.items() if k != "reader"}
    rec["reader"] = _summary(out["reader"]) if "n_errors" in out["reader"] else out["reader"]
    _record(tag, rec)


def _assert_never_torn(out: dict) -> None:
    r, info = out["reader"], out["subscriber_info"]
    assert r["elapsed_s"] >= 1.0
    assert r["n_errors"] == 0, r["first_errors"]
    assert r["backwards"] == 0
    assert r["distinct"] >= 10, _summary(r)          # the reader did get samples of the racing writer
    assert info["n_retries"] > 0, info                # and the collision path was exercised
    if X86_64:
        assert info["n_crc_mismatch"] == 0 and info["n_seq_anomaly"] == 0, info


def test_threaded_lapping_writer_never_tears_a_read(bus_name):
    out = _threaded_lapping_run(bus_name, naive=False, chunk=LAP_CHUNK)
    _lap_record("lapping_threaded", out)
    assert out["writer_exc"] is None and out["reader_exc"] is None, (out["writer_exc"], out["reader_exc"])
    assert out["elapsed_s"] >= 1.0
    assert out["writer_rate_hz"] >= 5000.0, f"writer only reached {out['writer_rate_hz']:.0f} Hz"
    _assert_never_torn(out)


@pytest.mark.parametrize("chunk", [None, LAP_CHUNK], ids=["one_copy", "chunked"])
def test_cross_process_lapping_writer_never_tears_a_read(bus_name, chunk):
    out = _process_lapping_run(bus_name, naive=False, chunk=chunk)
    _lap_record(f"lapping_process_{'chunked' if chunk else 'one_copy'}", out)
    assert out["exitcode"] == 0
    assert out["writer"]["rate_hz"] >= 5000.0, out["writer"]
    _assert_never_torn(out)


@pytest.mark.parametrize("mode", ["threads", "process"])
def test_lapping_harness_sees_torn_reads_of_a_naive_reader(bus_name, mode):
    """Mutation self-check: without the seq and CRC checks the same harness must report torn samples, otherwise the
    two tests above could not fail and would prove nothing."""
    run = _threaded_lapping_run if mode == "threads" else _process_lapping_run
    out = run(bus_name, naive=True, chunk=LAP_CHUNK)
    _lap_record(f"lapping_mutation_{mode}", out)
    assert out.get("writer_exc") is None and out.get("reader_exc") is None, out
    r = out["reader"]
    assert r["reads"] >= 1000, _summary(r)
    assert r["n_errors"] > 0, ("the harness saw no torn sample even with the seq and CRC checks removed: it can not "
                               f"detect tearing ({_summary(r)})")


# ---- honest-publisher stress (latch, throughput, monotonicity; not a tear detector) ----------------------------------
def test_threaded_honest_publisher_stress(bus_name):
    """Writer thread publishes through ShmReferencePublisher at >= 5 kHz, a reader thread checks every sample for
    >= 1 s. Shows the latch, the throughput and strictly increasing samples; it is NOT a tear detector (module
    docstring)."""
    duration_s = 1.2
    pub = ShmReferencePublisher(bus_name)
    sub = ShmReferenceSubscriber(bus_name)
    stop = threading.Event()
    w = {"n": 0, "exc": None}
    r: dict = {"exc": None}

    def writer():
        try:
            k = 0
            while not stop.is_set():
                k += 1
                pub.publish(H.encoded_reference(k), t_host_s=H.encoded_t_host(k))
            w["n"] = k
        except BaseException as e:      # pragma: no cover - reported by the assertion below
            w["exc"] = repr(e)

    def reader():
        try:
            # without the periodic hand-off the GIL favours the reader and the writer fell to 6.6-11 kHz in
            # trial runs on the shared CPU (2026-11-11)
            r.update(_read_loop(sub, 60.0, stop_event=stop, yield_every=8))
        except BaseException as e:      # pragma: no cover
            r["exc"] = repr(e)

    old = sys.getswitchinterval()
    sys.setswitchinterval(2e-5)         # let the GIL switch inside publish() / latest(), not only every 5 ms
    try:
        threads = [threading.Thread(target=writer, daemon=True), threading.Thread(target=reader, daemon=True)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        time.sleep(duration_s)
        stop.set()
        for t in threads:
            t.join(60)
        elapsed = time.perf_counter() - t0
    finally:
        sys.setswitchinterval(old)
    info = sub.info()
    pub.close()
    sub.close()
    rate = w["n"] / elapsed
    _record("honest_threaded", {"writer_rate_hz": rate, "n_published": w["n"], "elapsed_s": elapsed,
                                "reader": _summary(r), "subscriber_info": info})
    assert w["exc"] is None and r["exc"] is None, (w["exc"], r["exc"])
    assert elapsed >= 1.0 and r["elapsed_s"] >= 1.0
    assert rate >= 5000.0, f"writer only reached {rate:.0f} Hz"
    assert r["n_errors"] == 0, r["first_errors"]
    assert r["backwards"] == 0
    assert r["reads"] >= 1000 and r["distinct"] >= 100, _summary(r)
    if X86_64:
        assert info["n_crc_mismatch"] == 0 and info["n_seq_anomaly"] == 0, info


def test_cross_process_honest_publisher_stress(bus_name):
    """A child process publishes flat out through ShmReferencePublisher, this process reads for >= 1 s. Latch,
    throughput, monotonicity; NOT a tear detector (module docstring)."""
    ready = SPAWN.Event()
    recv, send = SPAWN.Pipe(duplex=False)
    with _Child(H.child_flat_out_writer, bus_name, 1.8, ready, send) as p:
        assert ready.wait(START_TIMEOUT_S), "writer child did not start"
        sub = ShmReferenceSubscriber(bus_name)
        res = _read_loop(sub, 1.2)
        assert recv.poll(60), "writer child did not report"
        wstats = recv.recv()
    info = sub.info()
    sub.close()
    _record("honest_cross_process", {"writer": wstats, "reader": _summary(res), "subscriber_info": info})
    assert p.exitcode == 0
    assert wstats["rate_hz"] >= 5000.0, wstats
    assert res["elapsed_s"] >= 1.0
    assert res["n_errors"] == 0, res["first_errors"]
    assert res["backwards"] == 0 and res["busy"] == 0
    assert res["reads"] >= 1000 and res["distinct"] >= 500, _summary(res)
    if X86_64:
        assert info["n_crc_mismatch"] == 0 and info["n_seq_anomaly"] == 0, info


# ---- cross-process lifecycle -----------------------------------------------------------------------------------------
def test_spawn_child_publishes_parent_subscribes(bus_name):
    ready, stop = SPAWN.Event(), SPAWN.Event()
    recv, send = SPAWN.Pipe(duplex=False)
    sub = ShmReferenceSubscriber(bus_name)           # created before the publisher exists
    with _Child(H.child_paced_publisher, bus_name, 1000.0, 30.0, ready, stop, send) as p:
        assert ready.wait(START_TIMEOUT_S), "publisher child did not start"
        res = _read_loop(sub, 1.0, check_t_host=False, record_ages=True)
        stop.set()
        assert recv.poll(60), "publisher child did not report"
        pstats = recv.recv()
    assert p.exitcode == 0
    seqs = np.asarray(res["new_seqs"])
    ages = np.asarray(res["ages_s"])
    _record("cross_process_age", {"publish_rate_hz": 1000.0, "n_new_samples_seen": int(seqs.size),
                                  "age_at_first_sight_ms": _pct(ages, 1e3), "child_publish_us": pstats["publish"],
                                  "reader": _summary(res)})
    assert res["n_errors"] == 0, res["first_errors"]
    assert seqs.size >= 200, _summary(res)
    assert np.all(np.diff(seqs) > 0)                 # strictly increasing: never an older sample after a newer one
    assert np.all(np.isfinite(ages)) and np.all(ages >= 0.0)
    assert float(np.percentile(ages, 50)) < 5e-3 and float(ages.max()) < 0.5
    # the child closed its publisher: segment gone, the final sample is kept with its old stamp
    assert not S.segment_path(bus_name).exists()
    last = sub.latest()
    assert last.seq == pstats["n_published"] and H.check_encoded(last, check_t_host=False) is None
    time.sleep(0.15)
    assert reference_is_fresh(last, 0.1) is False
    sub.close()


def test_sigkilled_publisher_leaves_a_readable_sample_and_is_retired(bus_name):
    ready = SPAWN.Event()
    recv, send = SPAWN.Pipe(duplex=False)
    sub = ShmReferenceSubscriber(bus_name)
    p = SPAWN.Process(target=H.child_publish_until_killed, args=(bus_name, ready, send), daemon=True)
    p.start()
    try:
        assert ready.wait(START_TIMEOUT_S), "publisher child did not start"
        child_pid = recv.recv()
        res = _read_loop(sub, 0.3)
        os.kill(p.pid, signal.SIGKILL)                # possibly in the middle of a write
        p.join(30)
    finally:
        if p.is_alive():
            p.kill()
            p.join(10)
    assert p.exitcode == -signal.SIGKILL
    assert res["n_errors"] == 0 and res["reads"] > 0
    seg = inspect_segment(bus_name)                  # nobody unlinked it; its writer is dead
    assert seg["exists"] and seg["state"] == "active" and seg["publisher_pid"] == child_pid
    assert seg["publisher_pid_alive"] is False and seg["lock_file_matches_segment"] is True
    retries_before = sub.info()["n_retries"]
    last = sub.latest()
    assert last is not None and H.check_encoded(last) is None
    assert sub.latest().seq == last.seq               # frozen
    assert sub.info()["n_retries"] == retries_before  # a half-written slot (if the kill hit a write) is never read
    pub = ShmReferencePublisher(bus_name)            # the kernel released the dead publisher's lock
    info = pub.replaced_stale_segment
    assert info is not None and info["publisher_pid"] == child_pid and info["pub_count"] == last.seq
    assert "same inode" in info["retired_because"]
    assert sub.latest().seq == last.seq               # superseded -> re-attached to the new segment, cache kept
    assert sub.info()["segment_inode"] == pub.info()["segment_inode"]
    pub.publish(H.encoded_reference(10 ** 6), t_host_s=H.encoded_t_host(10 ** 6))
    assert sub.latest().seq == 10 ** 6
    pub.close()
    sub.close()


def test_second_publisher_refused_across_processes_until_the_holder_closes(bus_name):
    ready, release = SPAWN.Event(), SPAWN.Event()
    recv, send = SPAWN.Pipe(duplex=False)
    with _Child(H.child_hold_publisher, bus_name, ready, release, send) as p:
        assert ready.wait(START_TIMEOUT_S), "holder child did not start"
        child_pid = recv.recv()
        with pytest.raises(PublisherExistsError) as ei:
            ShmReferencePublisher(bus_name)
        assert ei.value.holder_pid == child_pid and f"pid {child_pid}" in str(ei.value)
        with ShmReferenceSubscriber(bus_name) as sub:  # the refused attempt touched nothing
            assert sub.latest().seq == 1
        release.set()
        assert recv.poll(60) and recv.recv() == "closed"
    assert p.exitcode == 0
    assert not S.segment_path(bus_name).exists()
    with ShmReferencePublisher(bus_name) as pub:
        assert pub.replaced_stale_segment is None


@pytest.mark.parametrize("close_before_exit", [True, False])
def test_subscriber_processes_never_unlink_the_segment(bus_name, close_before_exit):
    path = S.segment_path(bus_name)
    pub = ShmReferencePublisher(bus_name)
    pub.publish(H.encoded_reference(1), t_host_s=H.encoded_t_host(1))
    ino = os.stat(path).st_ino
    recv, send = SPAWN.Pipe(duplex=False)
    with _Child(H.child_subscriber_read, bus_name, close_before_exit, send) as p:
        assert recv.poll(START_TIMEOUT_S), "subscriber child did not report"
        assert recv.recv() == 1
    assert p.exitcode == 0
    assert path.exists() and os.stat(path).st_ino == ino
    pub.publish(H.encoded_reference(2), t_host_s=H.encoded_t_host(2))
    with ShmReferenceSubscriber(bus_name) as sub:
        assert sub.latest().seq == 2
    pub.close()


# ---- latency and bounds ----------------------------------------------------------------------------------------------
def test_in_process_publish_and_read_latency(bus_name):
    n = 20000
    refs = [H.encoded_reference(k) for k in range(1, 2001)]    # prebuilt: time the bus, not the test encoder
    pub = ShmReferencePublisher(bus_name)
    sub = ShmReferenceSubscriber(bus_name)
    t_pub, t_new, t_same = [], [], []
    for i in range(n):
        a = time.perf_counter()
        pub.publish(refs[i % 2000])
        t_pub.append(time.perf_counter() - a)
    for i in range(n):
        pub.publish(refs[i % 2000])
        a = time.perf_counter()
        sub.latest()
        t_new.append(time.perf_counter() - a)
    for _ in range(n):
        a = time.perf_counter()
        sub.latest()
        t_same.append(time.perf_counter() - a)
    info = sub.info()
    pub.close()
    sub.close()
    stats = {"publish_us": _pct(t_pub, 1e6), "latest_new_sample_us": _pct(t_new, 1e6),
             "latest_unchanged_us": _pct(t_same, 1e6), "subscriber_info": info,
             "what": "single thread, same process: publish() = validate + pack + ownership checks (state word, two "
                     "lstat) + stamp + seqlock write + unpack of the returned copy; latest() new = seqlock read + "
                     "CRC + unpack + validate; unchanged = seqlock read + CRC + unpack of the cached payload"}
    _record("latency_in_process", stats)
    for key in ("publish_us", "latest_new_sample_us", "latest_unchanged_us"):
        assert stats[key]["p50"] < 1000.0, stats            # loose: expected tens of microseconds
    assert info["n_retries"] == 0


def test_time_until_bus_error_when_the_latest_slot_is_stuck(bus_name):
    """latest() on a slot stuck mid-write (head odd forever) with the default retry config: BusError every time, in
    bounded time (the number quoted in configs/bus.json shm.notes)."""
    pub = ShmReferencePublisher(bus_name)
    pub.publish(H.encoded_reference(1), t_host_s=H.encoded_t_host(1))
    sub = ShmReferenceSubscriber(bus_name)
    raw = H.RawSegment(bus_name)
    raw.u64[raw.latest_slot_base() + S.SLOT_HEAD] += 1
    durations = []
    for _ in range(50):
        t0 = time.perf_counter()
        with pytest.raises(BusError, match="no consistent sample after"):
            sub.latest()
        durations.append(time.perf_counter() - t0)
    raw.close()
    sub.close()
    pub.close()
    shm = S.load_bus_config()["shm"]
    _record("bus_error_time", {"time_until_bus_error_ms": _pct(durations, 1e3),
                               "config": {k: shm[k] for k in ("read_max_attempts", "read_spin_attempts",
                                                              "read_retry_sleep_s")}})
    assert max(durations) < 1.0                              # loose (expected a few ms) on a shared CPU
