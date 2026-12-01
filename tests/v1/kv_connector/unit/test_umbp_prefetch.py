# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""prefetch_on_enqueue: a new request's prompt objects are staged in pool DRAM."""

import threading
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

import vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone as sa
import vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler as umbp_scheduler
from tests.v1.kv_connector.umbp_test_utils import (
    _kv_cache_config,
    _SchedulerHandle,
    _vllm_config,
    make_request,
    make_scheduler_output,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector import (
    UMBPStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockIdentityCodec,
    RankTopology,
    UMBPNamespace,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone import (
    _StandaloneSchedulerHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler import (
    UMBPStoreConnectorScheduler,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="UMBP requires ROCm"
)

_CODEC = BlockIdentityCodec(UMBPNamespace("prefetch"))


class _PrefetchHandle(_SchedulerHandle):
    """Scheduler handle that records prefetches; futures resolve on demand."""

    def __init__(self, *, resolve: bool = True, fail: bool = False) -> None:
        super().__init__([])
        self.resolve = resolve
        self.fail = fail
        self.prefetches: list[list[str]] = []
        self.futures: list[Future] = []

    def prefetch_async(self, keys):
        self.prefetches.append(list(keys))
        future: Future = Future()
        if self.fail:
            future.set_exception(RuntimeError("pool went away"))
        elif self.resolve:
            future.set_result(len(keys))
        self.futures.append(future)
        return future

    def clear(self):
        return True


def _scheduler(handle, topology=None, **extra) -> UMBPStoreConnectorScheduler:
    return UMBPStoreConnectorScheduler(
        _vllm_config({"mode": "standalone", **extra}),
        _kv_cache_config(),
        handle,
        _CODEC,
        topology,
    )


def _request(request_id: str = "r", hashes=(b"a", b"b", b"c")):
    return make_request(
        request_id, num_tokens=16 * len(hashes), block_hashes=list(hashes)
    )


def _key(block_hash: bytes) -> str:
    return _CODEC.key(block_hash, 0)


def _step(scheduler) -> None:
    scheduler.build_connector_meta(make_scheduler_output())


def test_prefetch_is_off_by_default():
    handle = _PrefetchHandle()
    scheduler = _scheduler(handle)
    try:
        scheduler.on_new_request(_request())
        _step(scheduler)
    finally:
        scheduler.close()
    assert handle.prefetches == []


def test_new_request_prefetches_its_prompt_keys_on_the_next_step():
    handle = _PrefetchHandle()
    scheduler = _scheduler(handle, prefetch_on_enqueue=True)
    try:
        scheduler.on_new_request(_request())
        # Keys go out with the step's metadata, off the enqueue path.
        assert handle.prefetches == []
        _step(scheduler)
    finally:
        scheduler.close()
    # The keys a lookup asks for: the block holding the last token is not.
    assert handle.prefetches == [[_key(b"a"), _key(b"b")]]
    assert handle.queries == []


def test_prefetch_covers_every_rank():
    handle = _PrefetchHandle()
    topology = RankTopology(tp_size=2)
    scheduler = _scheduler(handle, topology, prefetch_on_enqueue=True)
    try:
        scheduler.on_new_request(_request(hashes=(b"a", b"b")))
        _step(scheduler)
    finally:
        scheduler.close()
    assert handle.prefetches == [list(_CODEC.keys_for_topology(b"a", topology, (0,)))]
    assert len(handle.prefetches[0]) == 2


def test_request_shorter_than_a_block_prefetches_nothing():
    handle = _PrefetchHandle()
    scheduler = _scheduler(handle, prefetch_on_enqueue=True)
    try:
        scheduler.on_new_request(make_request("r", num_tokens=8, block_hashes=[]))
        _step(scheduler)
    finally:
        scheduler.close()
    assert handle.prefetches == []


def test_prefetch_needs_lookup():
    handle = _PrefetchHandle()
    scheduler = _scheduler(handle, prefetch_on_enqueue=True, enable_lookup=False)
    try:
        assert not scheduler.prefetch_on_enqueue
        scheduler.on_new_request(_request())
        _step(scheduler)
    finally:
        scheduler.close()
    assert handle.prefetches == []


def test_one_prefetch_in_flight_and_later_keys_wait_for_it():
    handle = _PrefetchHandle(resolve=False)
    scheduler = _scheduler(handle, prefetch_on_enqueue=True)
    try:
        scheduler.on_new_request(_request("first", hashes=(b"a", b"b")))
        _step(scheduler)
        scheduler.on_new_request(_request("second", hashes=(b"c", b"d")))
        scheduler.on_new_request(_request("third", hashes=(b"e", b"f")))
        _step(scheduler)
        assert handle.prefetches == [[_key(b"a")]]
        handle.futures[0].set_result(1)
        _step(scheduler)
    finally:
        scheduler.close()
    assert handle.prefetches == [[_key(b"a")], [_key(b"c"), _key(b"e")]]


def test_pending_keys_are_capped_oldest_first(monkeypatch):
    monkeypatch.setattr(umbp_scheduler, "_PREFETCH_MAX_PENDING_KEYS", 2)
    handle = _PrefetchHandle()
    scheduler = _scheduler(handle, prefetch_on_enqueue=True)
    try:
        scheduler.on_new_request(_request("first", hashes=(b"a", b"b", b"c")))
        scheduler.on_new_request(_request("second", hashes=(b"d", b"e")))
        _step(scheduler)
    finally:
        scheduler.close()
    assert handle.prefetches == [[_key(b"b"), _key(b"d")]]


def test_failed_prefetch_is_only_logged():
    handle = _PrefetchHandle(fail=True)
    scheduler = _scheduler(handle, prefetch_on_enqueue=True)
    try:
        scheduler.on_new_request(_request("first", hashes=(b"a", b"b")))
        _step(scheduler)
        scheduler.on_new_request(_request("second", hashes=(b"c", b"d")))
        _step(scheduler)
    finally:
        scheduler.close()
    assert scheduler.prefetch_on_enqueue
    assert handle.prefetches == [[_key(b"a")], [_key(b"c")]]


class _NoPrefetchHandle(_SchedulerHandle):
    def prefetch_async(self, keys):
        return None


@pytest.mark.parametrize(
    "handle", [_SchedulerHandle([]), _NoPrefetchHandle([])], ids=["absent", "none"]
)
def test_runtime_that_cannot_prefetch_disables_the_option(handle):
    scheduler = _scheduler(handle, prefetch_on_enqueue=True)
    try:
        scheduler.on_new_request(_request("first"))
        _step(scheduler)
        assert not scheduler.prefetch_on_enqueue
        scheduler.on_new_request(_request("second"))
        _step(scheduler)
    finally:
        scheduler.close()
    assert scheduler._prefetch_pending == []


def test_reset_store_drops_pending_keys():
    handle = _PrefetchHandle()
    scheduler = _scheduler(handle, prefetch_on_enqueue=True)
    try:
        scheduler.on_new_request(_request())
        assert scheduler.reset_store()
        _step(scheduler)
    finally:
        scheduler.close()
    assert handle.prefetches == []


def test_connector_forwards_new_requests_to_its_scheduler():
    seen: list[SimpleNamespace] = []
    connector = SimpleNamespace(
        connector_scheduler=SimpleNamespace(on_new_request=seen.append)
    )
    request = _request()
    UMBPStoreConnector.on_new_request(connector, request)
    assert seen == [request]


class _PrefetchClient:
    def __init__(self, *, block: threading.Event | None = None) -> None:
        self.calls: list[list[str]] = []
        self.block = block

    def batch_prefetch(self, keys):
        if self.block is not None:
            self.block.wait(timeout=5)
        self.calls.append(list(keys))
        return len(keys) - 1

    def close(self):
        pass


def test_standalone_handle_batches_prefetches(monkeypatch):
    monkeypatch.setattr(sa, "_PREFETCH_BATCH_KEYS", 2)
    client = _PrefetchClient()
    handle = _StandaloneSchedulerHandle(client, "unix:///tmp/pf.sock", 1.0, 1.0)
    try:
        future = handle.prefetch_async(["k1", "k2", "k3"])
        assert future is not None
        assert future.result(timeout=5) == 1 + 0
    finally:
        handle.close()
    assert client.calls == [["k1", "k2"], ["k3"]]


def test_standalone_handle_without_batch_prefetch_cannot_prefetch():
    client = SimpleNamespace(close=lambda: None)
    handle = _StandaloneSchedulerHandle(client, "unix:///tmp/pf.sock", 1.0, 1.0)
    try:
        assert handle.prefetch_async(["k"]) is None
    finally:
        handle.close()


def test_standalone_close_leaves_a_stuck_prefetch_behind():
    gate = threading.Event()
    client = _PrefetchClient(block=gate)
    handle = _StandaloneSchedulerHandle(client, "unix:///tmp/pf.sock", 1.0, 0.1)
    try:
        handle.prefetch_async(["k"])
        handle.close()
        # MORI's close() would wait for the stuck call; the client is dropped.
        assert handle._client is None
    finally:
        gate.set()
