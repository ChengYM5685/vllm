# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""11-26 touch overlay: GPU prefix hits refresh the pool's LRU.

With touch_gpu_hits, every admission sends the pool keys of its GPU prefix hit
to MORI BatchTouch (tail first, so the head ends most recent), off the
scheduler thread. Stores, lookups and restores are unchanged, and with the
option off nothing is touched at all.
"""

import threading
import time
from collections import Counter
from concurrent.futures import Future

import pytest

import vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler as umbp_scheduler
from tests.v1.kv_connector.unit.test_umbp_lazy_turns import (
    _BASE,
    _BS,
    _PRESSURE,
    _TURNS,
    _Engine,
    _request,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone import (
    _StandaloneSchedulerHandle,
)

_MODES = {
    "eager_all": {},
    "eager_new": {"store_mode": "new", "save_decode_cache": True},
    "eager_new_exists": {"store_mode": "new_exists"},
    "lazy": {"lazy_offload": True},
}


class _FakeTouch:
    """Pool side of BatchTouch: records each call, moves the keys it holds."""

    def __init__(self, store, *, supported=True, fail=False, hold=False) -> None:
        self.store = store
        self.supported = supported
        self.fail = fail
        self.hold = hold
        self.calls: list[list[str]] = []
        self.held: list[Future] = []

    def supports_touch(self) -> bool:
        return self.supported

    def touch_async(self, keys, chunk_keys):
        keys = list(keys)
        self.calls.append(keys)
        future: Future = Future()
        if self.fail:
            future.set_exception(RuntimeError("pool went away"))
        elif self.hold:
            self.held.append(future)
        else:
            future.set_result((sum(self.store.contains(key) for key in keys), 1e-4))
        return future


def _install(monkeypatch, engine: _Engine, fake: _FakeTouch | None) -> None:
    handle = engine.scheduler.connector.connector_scheduler.runtime
    if fake is not None:
        monkeypatch.setattr(handle, "touch_async", fake.touch_async, raising=False)
        monkeypatch.setattr(
            handle, "supports_touch", fake.supports_touch, raising=False
        )


def _scenario(monkeypatch, socket_dir, extra, fake_kwargs=None):
    """Three turns, pressure that evicts them from the GPU, a fourth turn."""
    monkeypatch.setattr(umbp_scheduler, "_DIAG_S", 0.0)
    engine = _Engine(monkeypatch, socket_dir, extra)
    fake = None
    if fake_kwargs is not None:
        fake = _FakeTouch(engine.runtime._store, **fake_kwargs)
        _install(monkeypatch, engine, fake)
    try:
        admitted = []
        for turn, length in enumerate(_TURNS):
            admitted.append(engine.run(_request(f"turn{turn}", _BASE[:length])))
        for index in range(_PRESSURE):
            tokens = list(range(100000 + 1000 * index, 100000 + 1000 * index + 120))
            engine.run(_request(f"other{index}", tokens))
        engine.loaded_ok = engine.loaded_bad = 0
        admitted.append(engine.run(_request("turn3", _BASE[: _TURNS[-1] + 40])))
        scheduler = engine.scheduler.connector.connector_scheduler
        # As the next step would: collect the last touch's result.
        if scheduler._touch_gpu_hits:
            scheduler._flush_touches()
        return {
            "admitted": admitted,
            "staged": Counter(engine.staged),
            "hits": dict(engine.hits),
            "loaded": (engine.loaded_ok, engine.loaded_bad),
            "keys": engine.keys(_BASE[: _TURNS[-1]]),
            "diag": Counter(scheduler._diag.c),
            "fake": fake,
            "scheduler": scheduler,
        }
    finally:
        engine.close()


def _same_behavior(off, on) -> None:
    assert on["admitted"] == off["admitted"]
    assert on["staged"] == off["staged"]
    assert on["hits"] == off["hits"]
    assert on["loaded"] == off["loaded"] and on["loaded"][1] == 0


@pytest.mark.parametrize("mode", list(_MODES))
def test_touch_off_makes_no_touch_calls(monkeypatch, socket_dir, mode):
    run = _scenario(monkeypatch, socket_dir, _MODES[mode], fake_kwargs={})
    assert run["fake"].calls == []
    assert not run["scheduler"]._touch_local
    assert not any(name.startswith("touch") for name in run["diag"])


@pytest.mark.parametrize("mode", list(_MODES))
def test_gpu_hits_are_touched_tail_first(monkeypatch, socket_dir, mode):
    off = _scenario(monkeypatch, socket_dir, _MODES[mode])
    extra = {**_MODES[mode], "touch_gpu_hits": True, "touch_dedup_s": 0}
    on = _scenario(monkeypatch, socket_dir, extra, fake_kwargs={})
    # Stores, lookups, hits and restored bytes are those of the same mode
    # without touches.
    _same_behavior(off, on)
    assert on["admitted"][:3] == [0, 7 * _BS, 12 * _BS]
    keys = on["keys"]
    local3 = on["hits"]["turn3"][0] // _BS
    expected = [keys[:7][::-1], keys[:12][::-1]]
    if local3:
        expected.append(keys[:local3][::-1])
    # Turn 1 and the unrelated requests have no GPU hit: nothing is sent.
    assert on["fake"].calls == expected
    diag = on["diag"]
    sent = sum(map(len, expected))
    assert diag["touch_keys"] == diag["touch_blocks"] == sent
    assert diag["touch_calls"] == len(expected)
    assert diag["touch_failed"] == diag["touch_errors"] == 0
    assert diag["touch_dropped_keys"] == diag["touch_dedup_blocks"] == 0
    if mode == "lazy":
        # Nothing was near eviction yet, so the pool held none of them; a
        # touch of keys the pool lacks is skipped there.
        assert diag["touch_moved"] < sent
    else:
        assert diag["touch_moved"] == sent


def test_recently_touched_blocks_are_not_sent_again(monkeypatch, socket_dir):
    extra = {"touch_gpu_hits": True, "touch_dedup_s": 3600}
    run = _scenario(monkeypatch, socket_dir, extra, fake_kwargs={})
    keys = run["keys"]
    calls = run["fake"].calls
    assert calls[0] == keys[:7][::-1]
    # Turn 3 hits 12 blocks; the first 7 were touched by turn 2.
    assert calls[1] == keys[7:12][::-1]
    assert len(calls) == 2
    assert run["diag"]["touch_dedup_blocks"] >= 7


@pytest.mark.parametrize("variant", ["old_mori", "no_touch_runtime"])
def test_touch_degrades_without_batch_touch(monkeypatch, socket_dir, variant):
    warnings: list[str] = []
    real_warning = umbp_scheduler.logger.warning

    def record(message, *args, **kwargs):
        warnings.append(message % args if args else message)
        real_warning(message, *args, **kwargs)

    monkeypatch.setattr(umbp_scheduler.logger, "warning", record)
    off = _scenario(monkeypatch, socket_dir, {})
    extra = {"touch_gpu_hits": True}
    kwargs = {"supported": False} if variant == "old_mori" else None
    on = _scenario(monkeypatch, socket_dir, extra, fake_kwargs=kwargs)
    _same_behavior(off, on)
    disabled = [text for text in warnings if "touch_gpu_hits is disabled" in text]
    assert len(disabled) == 1
    if variant == "old_mori":
        assert "batch_touch" in disabled[0]
        assert on["fake"].calls == []
    assert on["scheduler"]._touch_supported is False
    assert on["diag"]["touch_failed"] == on["diag"]["touch_errors"] == 0


def test_failed_touches_are_only_counted(monkeypatch, socket_dir):
    off = _scenario(monkeypatch, socket_dir, {"store_mode": "new"})
    extra = {"store_mode": "new", "touch_gpu_hits": True, "touch_dedup_s": 0}
    on = _scenario(monkeypatch, socket_dir, extra, fake_kwargs={"fail": True})
    _same_behavior(off, on)
    assert on["diag"]["touch_failed"] == on["diag"]["touch_calls"] >= 2


def test_touch_raising_on_submit_is_only_counted(monkeypatch, socket_dir):
    def broken(keys, chunk_keys):
        raise RuntimeError("UMBP standalone scheduler client is closed")

    monkeypatch.setattr(umbp_scheduler, "_DIAG_S", 0.0)
    engine = _Engine(monkeypatch, socket_dir, {"touch_gpu_hits": True})
    handle = engine.scheduler.connector.connector_scheduler.runtime
    monkeypatch.setattr(handle, "touch_async", broken, raising=False)
    try:
        for turn, length in enumerate(_TURNS):
            engine.run(_request(f"turn{turn}", _BASE[:length]))
        diag = engine.scheduler.connector.connector_scheduler._diag.c
        assert diag["touch_failed"] == 2 and diag["touch_calls"] == 2
    finally:
        engine.close()


def test_one_touch_in_flight_merges_and_caps_the_queue(monkeypatch, socket_dir):
    monkeypatch.setattr(umbp_scheduler, "_DIAG_S", 0.0)
    extra = {"touch_gpu_hits": True, "touch_dedup_s": 0, "touch_max_pending_keys": 9}
    engine = _Engine(monkeypatch, socket_dir, extra)
    fake = _FakeTouch(engine.runtime._store, hold=True)
    _install(monkeypatch, engine, fake)
    scheduler = engine.scheduler.connector.connector_scheduler
    try:
        engine.run(_request("turn0", _BASE[: _TURNS[0]]))
        engine.run(_request("turn1", _BASE[: _TURNS[1]]))
        engine.run(_request("turn2", _BASE[: _TURNS[2]]))
        keys = engine.keys(_BASE[: _TURNS[-1]])
        # Turn 2's touch is still in flight; turn 3's 12 keys wait behind it,
        # capped at 9: the oldest (tail-most) 3 are dropped.
        assert fake.calls == [keys[:7][::-1]]
        assert scheduler._touch_pending == keys[:9][::-1]
        assert scheduler._diag.c["touch_dropped_keys"] == 3
        fake.held[0].set_result((7, 1e-3))
        fake.hold = False
        # The next step collects the finished touch and sends what waited.
        scheduler._flush_touches()
        assert fake.calls[1:] == [keys[:9][::-1]]
        assert scheduler._diag.c["touch_moved"] == 7
        assert scheduler._diag.c["touch_busy_steps"] >= 1
        assert scheduler._touch_pending == []
    finally:
        engine.close()


class _FakeClient:
    def __init__(self, *, touch=True, block: threading.Event | None = None):
        self.touched: list[list[str]] = []
        self.closed = False
        self.entered = threading.Event()
        self._block = block
        if touch:
            self.batch_touch = self._batch_touch

    def _batch_touch(self, keys):
        self.entered.set()
        if self._block is not None:
            self._block.wait()
        self.touched.append(list(keys))
        return len(keys) - 1

    def close(self):
        self.closed = True


def _handle(client) -> _StandaloneSchedulerHandle:
    return _StandaloneSchedulerHandle(
        client, "unix:///tmp/umbp-test.sock", call_timeout_s=1.0, close_timeout_s=5.0
    )


def test_standalone_touch_chunks_off_the_calling_thread():
    client = _FakeClient()
    handle = _handle(client)
    assert handle.supports_touch()
    moved, seconds = handle.touch_async(["a", "b", "c", "d", "e"], 2).result(5)
    assert client.touched == [["a", "b"], ["c", "d"], ["e"]]
    assert moved == 1 + 1 + 0 and seconds >= 0
    handle.close()
    assert client.closed


def test_standalone_without_batch_touch_reports_unsupported():
    handle = _handle(_FakeClient(touch=False))
    assert not handle.supports_touch()
    handle.close()


def test_standalone_close_leaves_a_stuck_touch_behind():
    release = threading.Event()
    client = _FakeClient(block=release)
    handle = _handle(client)
    future = handle.touch_async(["a"], 16)
    assert client.entered.wait(5)
    start = time.monotonic()
    handle.close()
    # A touch that never returns must not hold up shutdown for close_timeout.
    assert time.monotonic() - start < 3.0
    assert not client.closed
    release.set()
    assert future.result(5)[0] == 0


def test_standalone_close_drops_a_touch_that_has_not_started():
    release = threading.Event()
    client = _FakeClient(block=release)
    handle = _handle(client)
    first = handle.touch_async(["a"], 16)
    assert client.entered.wait(5)
    queued = handle.touch_async(["b"], 16)
    release.set()
    assert first.result(5)[0] == 0
    handle.close()
    assert client.closed
    assert queued.cancelled() or queued.done()


def test_diag_line_unchanged_without_touch(monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr(umbp_scheduler, "_DIAG_S", 1e-9)
    def record(message, *args):
        lines.append(message % args)

    monkeypatch.setattr(umbp_scheduler.logger, "info", record)
    for touch in (False, True):
        diag = umbp_scheduler._Diag()
        diag.touch = touch
        diag.add("touch_keys", 3)
        time.sleep(0.001)
        diag.maybe_log(None)
    assert "touch" not in lines[0]
    assert "touch_keys=3" in lines[1] and "touch=n0/" in lines[1]
