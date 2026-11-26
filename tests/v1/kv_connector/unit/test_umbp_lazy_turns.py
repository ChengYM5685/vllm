# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Store traffic of agentic turns through the real scheduler and block pool.

Each turn extends the previous prompt, so it hits the previous turn's blocks in
the GPU prefix cache. Eager stores (the default) submit that hit again every
turn. With lazy_offload a block is stored once, when it nears eviction from
the GPU, and every block the GPU evicts can still be restored.
"""

from collections import Counter

import pytest
import torch

import vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler as umbp_scheduler
from tests.v1.kv_connector.umbp_test_utils import handshake, install_memory_runtime
from tests.v1.kv_connector.unit.utils import (
    EOS_TOKEN_ID,
    create_model_runner_output,
    create_scheduler,
    create_vllm_config,
)
from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector import (
    UMBPStoreConnector,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
)
from vllm.v1.request import Request

_BS = 16
_NUM_BLOCKS = 64
# Lazy scan window derived from it: 2 * cdiv(128, 16) = 16 blocks.
_BATCH_TOKENS = 128
_BASE = list(range(1000, 1400))
# Turn prompts: 7, 12, 16 full blocks (+ a partial block).
_TURNS = (120, 200, 264)
# Unrelated 8-block requests, twice the pool: evict the conversation.
_PRESSURE = 16


def _kv_cache_config() -> KVCacheConfig:
    spec = FullAttentionSpec(
        block_size=_BS, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    page = spec.page_size_bytes
    return KVCacheConfig(
        num_blocks=_NUM_BLOCKS,
        kv_cache_groups=[KVCacheGroupSpec(["full"], spec)],
        kv_cache_tensors=[
            KVCacheTensor(
                size=_NUM_BLOCKS * page,
                layers=["full"],
                layer_stride=_NUM_BLOCKS * page,
                block_stride=page,
            )
        ],
    )


def _request(request_id: str, tokens: list[int]) -> Request:
    init_none_hash(sha256)
    params = SamplingParams(max_tokens=1)
    params.update_from_generation_config({}, EOS_TOKEN_ID)
    return Request(
        request_id=request_id,
        prompt_token_ids=tokens,
        sampling_params=params,
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(_BS, sha256),
    )


def _fill(block_hash: bytes) -> int:
    """KV byte the fake model writes for a block, from the block's hash."""
    return 1 + block_hash[0] % 255


class _Engine:
    def __init__(self, monkeypatch, socket_dir, extra: dict) -> None:
        self.runtime = install_memory_runtime(monkeypatch)
        self.staged: Counter = Counter()
        store = self.runtime._store
        stage = store.stage

        def counting_stage(job_id, key, value):
            self.staged[key] += 1
            stage(job_id, key, value)

        monkeypatch.setattr(store, "stage", counting_stage)
        kv_cache_config = _kv_cache_config()
        vllm_config = create_vllm_config(
            kv_connector="UMBPStoreConnector",
            kv_role="kv_both",
            max_num_batched_tokens=_BATCH_TOKENS,
            block_size=_BS,
            kv_connector_extra_config={
                "mode": "embedded",
                "lookup_dir": socket_dir,
                "load_async": False,
                **extra,
            },
            kv_load_failure_policy="fail",
        )
        self.scheduler = create_scheduler(
            vllm_config, num_blocks=_NUM_BLOCKS, kv_cache_config=kv_cache_config
        )
        self.worker = UMBPStoreConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )
        page = kv_cache_config.kv_cache_tensors[0].block_stride
        self.kv = torch.zeros((_NUM_BLOCKS, page), dtype=torch.uint8)
        self.worker.register_kv_caches({"full": self.kv})
        handshake(self.scheduler.connector, self.worker)
        self.loaded_ok = 0
        self.loaded_bad = 0
        self.hits: dict[str, tuple[int, int]] = {}

    def _block_ids(self, request_id: str) -> list[int]:
        return list(self.scheduler.kv_cache_manager.get_block_ids(request_id)[0])

    def _write_computed(self, output) -> None:
        """Write the KV the model computes this step into the GPU blocks."""
        cached = output.scheduled_cached_reqs
        computed = {
            new.req_id: new.num_computed_tokens for new in output.scheduled_new_reqs
        }
        computed.update(zip(cached.req_ids, cached.num_computed_tokens))
        for request_id, start in computed.items():
            request = self.scheduler.requests[request_id]
            end = start + output.num_scheduled_tokens[request_id]
            block_ids = self._block_ids(request_id)
            end_block = min(end // _BS, len(request.block_hashes))
            for index in range(start // _BS, end_block):
                self.kv[block_ids[index]].fill_(_fill(request.block_hashes[index]))

    def _check_loaded(self, output) -> None:
        """Compare restored blocks with the KV written when they were computed."""
        for new in output.scheduled_new_reqs:
            request = self.scheduler.requests[new.req_id]
            stats = request.prefill_stats
            local = stats.num_local_cached_tokens
            self.hits[new.req_id] = (local, stats.num_external_cached_tokens)
            block_ids = self._block_ids(new.req_id)
            for index in range(new.num_computed_tokens // _BS):
                expected = _fill(request.block_hashes[index])
                if bool((self.kv[block_ids[index]] == expected).all()):
                    self.loaded_ok += index * _BS >= local
                else:
                    self.loaded_bad += 1

    def step(self):
        scheduler, worker = self.scheduler, self.worker
        output = scheduler.schedule()
        worker.bind_connector_metadata(output.kv_connector_metadata)
        worker.start_load_kv(None)
        self._check_loaded(output)
        self._write_computed(output)
        worker.wait_for_save()
        results = worker.get_transfer_results(output.finished_req_ids)
        runner_output = create_model_runner_output(
            [scheduler.requests[req_id] for req_id in output.num_scheduled_tokens],
            finished_sending=results.finished_sending,
            finished_recving=results.finished_recving,
            failed_recving=results.failed_recving,
            invalid_block_ids=worker.get_block_ids_with_load_errors(),
            kv_connector_worker_meta=worker.build_connector_worker_meta(),
        )
        worker.clear_connector_metadata()
        scheduler.update_from_output(output, runner_output)
        return output

    def run(self, request: Request) -> int:
        """Run a request (and the lazy work it leaves) to the end.

        Returns:
            Tokens the request had computed (GPU and pool hits) on admission.
        """
        self.scheduler.add_request(request)
        admitted = None
        for _ in range(50):
            if not self.scheduler.has_requests():
                return admitted
            output = self.step()
            for new in output.scheduled_new_reqs:
                if new.req_id == request.request_id:
                    admitted = new.num_computed_tokens
        raise AssertionError("the engine did not drain")

    def keys(self, tokens: list[int]) -> list[str]:
        codec = self.scheduler.connector.connector_scheduler.codec
        request = _request("keys", tokens)
        return [codec.key(block_hash, 0) for block_hash in request.block_hashes]

    def close(self) -> None:
        self.worker.shutdown()


def _conversation(engine: _Engine) -> list[tuple[int, int]]:
    """Run the turns; (tokens computed on admission, keys staged) per turn."""
    rows = []
    for turn, length in enumerate(_TURNS):
        before = sum(engine.staged.values())
        admitted = engine.run(_request(f"turn{turn}", _BASE[:length]))
        rows.append((admitted, sum(engine.staged.values()) - before))
    return rows


@pytest.mark.parametrize(
    ("extra", "turn_stores"),
    [
        # Upstream eager: each turn re-submits the GPU prefix hit.
        ({}, [7, 12, 16]),
        # 11-26 store_mode overlay: only the blocks each turn computes.
        ({"store_mode": "new"}, [7, 5, 4]),
        # Lazy: nothing is near eviction yet, so nothing is stored.
        ({"lazy_offload": True}, [0, 0, 0]),
    ],
    ids=["eager_all", "eager_new", "lazy"],
)
def test_turns_store_traffic_and_restore(
    monkeypatch, socket_dir, extra, turn_stores
):
    engine = _Engine(monkeypatch, socket_dir, extra)
    try:
        rows = _conversation(engine)
        # Each turn hits the previous turn's full blocks in the GPU.
        assert [admitted for admitted, _ in rows] == [0, 7 * _BS, 12 * _BS]
        assert [stores for _, stores in rows] == turn_stores

        # Unrelated requests evict the conversation from the GPU.
        for index in range(_PRESSURE):
            tokens = list(range(100000 + 1000 * index, 100000 + 1000 * index + 120))
            engine.run(_request(f"other{index}", tokens))
        conversation = engine.keys(_BASE[: _TURNS[-1]])
        assert len(conversation) == 16
        if extra.get("lazy_offload"):
            # Stored once each, when they reached the eviction end.
            assert [engine.staged[key] for key in conversation] == [1] * 16
            assert max(engine.staged.values()) == 1
        elif extra.get("store_mode") == "new":
            assert [engine.staged[key] for key in conversation] == [1] * 16
        else:
            assert [engine.staged[key] for key in conversation] == (
                [3] * 7 + [2] * 5 + [1] * 4
            )
        assert engine.scheduler.kv_cache_manager.get_computed_blocks(
            _request("probe", _BASE[: _TURNS[-1]])
        )[1] < 16 * _BS, "the pressure did not evict the conversation from the GPU"

        # The next turn restores every evicted block from the pool, intact.
        engine.loaded_ok = engine.loaded_bad = 0
        admitted = engine.run(_request("turn3", _BASE[: _TURNS[-1] + 40]))
        assert admitted == 16 * _BS
        local, external = engine.hits["turn3"]
        assert local + external == 16 * _BS and external > 0
        assert engine.loaded_bad == 0
        assert engine.loaded_ok == external // _BS
    finally:
        engine.close()


def test_lazy_turns_report_scan_counters(monkeypatch, socket_dir):
    # Keep the 11-26 overlay counters from being logged and reset mid-test.
    monkeypatch.setattr(umbp_scheduler, "_DIAG_S", 0.0)
    engine = _Engine(monkeypatch, socket_dir, {"lazy_offload": True})
    try:
        scheduler = engine.scheduler.connector.connector_scheduler
        assert scheduler.lazy_offload
        assert scheduler._lazy_target_blocks == 2 * _BATCH_TOKENS // _BS
        _conversation(engine)
        for index in range(_PRESSURE):
            tokens = list(range(100000 + 1000 * index, 100000 + 1000 * index + 120))
            engine.run(_request(f"other{index}", tokens))
        counters = scheduler._diag.c
        assert counters["lazy_stored_ok"] == sum(engine.staged.values())
        assert counters["lazy_plans"] == counters["lazy_stored_ok"]
        assert counters["lazy_store_failed"] == 0
        assert counters["lazy_unavailable"] == 0
        assert counters["lazy_lookup_n"] > 0
        assert counters["lazy_chain_blocks"] > 0
    finally:
        engine.close()
