# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared scheduler-side UMBP connector behavior."""

from __future__ import annotations

import logging
import os
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from itertools import islice
from typing import Any, cast

from vllm.config import VllmConfig
from vllm.distributed.kv_events import BlockRemoved, BlockStored, KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import (
    get_kv_cache_coordinator,
    replay_boundaries,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
    resolve_dcp_kv_block_size,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    SlidingWindowSpec,
    SparseCacheRole,
    UniformTypeKVCacheSpecs,
    iter_layer_specs,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from .data import (
    BlockIdentityCodec,
    BlockLoadBatch,
    BlockStoreBatch,
    BlockTransferPlan,
    LoadSpec,
    RankTopology,
    RequestTracker,
    StoreEventResult,
    UMBPConnectorMetadata,
    UMBPConnectorWorkerMetadata,
)
from .runtime import UMBPSchedulerHandle

logger = init_logger(__name__)

_LAZY_RETRY_INITIAL_S = 0.1
_LAZY_RETRY_MAX_S = 5.0
_LAZY_RECHECK_S = 1.0

# 11-26 Crusoe overlay (personal-handoff tp4-umbp-1125/RESULT-crusoe-1126.md).
# store_mode (kv_connector_extra_config "store_mode", else env UMBP_VLLM_STORE_MODE):
#   all        upstream: a request admitted with only a local (GPU prefix-cache) hit plans
#              its whole context for store, so every turn re-puts the shared prefix;
#   new        skip the local hit: store only blocks this engine computes (as SimpleCPUOffload
#              eager); restored (pool) blocks keep the upstream residency check;
#   new_exists as new, but local-hit blocks the pool no longer holds are stored again
#              (residency lookup over the local hit, like the upstream restored-block check).
_STORE_MODES = ("all", "new", "new_exists")
# UMBP_VLLM_DIAG_S > 0: one INFO line per interval with scheduler-side counters / timings.
_DIAG_S = float(os.environ.get("UMBP_VLLM_DIAG_S", "60"))
# 11-26 touch overlay. touch_gpu_hits (kv_connector_extra_config, default false):
# on admission, the pool keys (every rank's) of the request's GPU prefix hit go
# to MORI BatchTouch (ROCm/mori #779 / #882), so the pool counts them as just
# used, as SimpleCPUOffload moves the CPU copy of a GPU hit to its MRU end.
# Off: no change at all.
#   touch_dedup_s           skip a block touched less than this ago (5 s)
#   touch_max_pending_keys  keys queued behind an in-flight touch; the oldest
#                           are dropped beyond it (65536)
#   touch_batch_keys        keys per BatchTouch call (16384)
# One touch is in flight at a time, on the runtime's own thread; failures are
# only counted.
_TOUCH_RECENT_MAX = 65536
_TOUCH_LOG_INTERVAL_S = 60.0
# 11-30 prefetch overlay (pd9n umbp-ovpf). prefetch_on_enqueue (kv_connector_extra_config,
# default false): when a request is enqueued (Scheduler.add_request ->
# connector.on_new_request), the pool keys (every rank's) of its prompt blocks go to
# MORI BatchPrefetch (ROCm/mori #823), so the pool stages SSD-resident objects in DRAM
# while the request waits; the later lookup / load is unchanged. Off: no change at all.
#   prefetch_max_pending_keys  keys queued behind an in-flight hint; oldest dropped (65536)
#   prefetch_batch_keys        keys per BatchPrefetch call (4096)
# One hint is in flight at a time, on the runtime's own thread; failures are only counted.


class _Diag:
    """Scheduler-side counters for the 11-26 analysis; logged every _DIAG_S."""

    def __init__(self) -> None:
        self.c: Counter = Counter()
        self.mx: Counter = Counter()
        self.t0 = time.monotonic()
        # Set by the scheduler with lazy_offload: appends a "lazy:" section.
        self.lazy = False
        # Set with touch_gpu_hits: appends the touch_* fields.
        self.touch = False
        # Set with prefetch_on_enqueue: appends the prefetch_* fields.
        self.prefetch = False

    def add(self, name: str, value: float = 1) -> None:
        self.c[name] += value

    def ms(self, name: str, seconds: float) -> None:
        ms = seconds * 1000.0
        self.c[name + "_ms"] += ms
        self.c[name + "_n"] += 1
        if ms > self.mx[name]:
            self.mx[name] = ms

    def maybe_log(self, runtime: Any) -> None:
        if _DIAG_S <= 0:
            return
        now = time.monotonic()
        if now - self.t0 < _DIAG_S:
            return
        c, mx = self.c, self.mx
        fails = getattr(runtime, "diag_failures", None)

        def t(name: str) -> str:
            n = c[name + "_n"]
            return f"{name}=n{n:.0f}/sum{c[name + '_ms']:.0f}ms/max{mx[name]:.1f}ms"

        lazy = ""
        if self.lazy:
            # walked = free-queue blocks examined (settled ones are skipped);
            # plans = keys stored (window + pulled-in prefix-chain blocks);
            # confirmed / settled / chain_blocks = cache sizes at log time.
            lazy = " " + " ".join(
                [t("lazy_scan"), t("lazy_lookup")]
                + [
                    f"lazy_{name}={c['lazy_' + name]:.0f}"
                    for name in (
                        "walked",
                        "candidates",
                        "lookup_keys",
                        "plans",
                        "window_blocks",
                        "stored_ok",
                        "store_failed",
                        "unavailable",
                        "backoff_skips",
                        "rechecks",
                        "confirmed",
                        "settled",
                        "chain_blocks",
                    )
                ]
            )
        if self.touch:
            # queue = scheduler-thread time deriving keys; touch = BatchTouch calls
            # (on the runtime's thread); moved = pool copies made most recent
            # (keys the pool does not hold are skipped); pending / inflight = at
            # log time.
            lazy += " " + " ".join(
                [t("touch_queue"), t("touch")]
                + [
                    f"touch_{name}={c['touch_' + name]:.0f}"
                    for name in (
                        "reqs",
                        "blocks",
                        "dedup_blocks",
                        "calls",
                        "keys",
                        "moved",
                        "failed",
                        "dropped_keys",
                        "busy_steps",
                        "errors",
                        "pending",
                        "inflight",
                    )
                ]
            )
        if self.prefetch:
            # queue = scheduler-thread time deriving keys on enqueue; prefetch =
            # BatchPrefetch calls (runtime thread); admitted = keys the pool took
            # (already-DRAM / queued / absent keys are skipped).
            lazy += " " + " ".join(
                [t("prefetch_queue"), t("prefetch")]
                + [
                    f"prefetch_{name}={c['prefetch_' + name]:.0f}"
                    for name in (
                        "reqs",
                        "queued_keys",
                        "calls",
                        "keys",
                        "admitted",
                        "failed",
                        "dropped_keys",
                        "busy_steps",
                        "errors",
                        "pending",
                        "inflight",
                    )
                ]
            )
        logger.info(
            "UMBP-diag %.1fs: %s %s %s %s new_reqs=%d local_hit_reqs=%d "
            "local_hit_blocks=%d skipped_local_blocks=%d resident_checked_blocks=%d "
            "resident_skipped_blocks=%d store_keys=%d store_reqs=%d decode_store_keys=%d "
            "lookup_keys=%d slow_lookups(>=0.5s)=%d ext_hit_returns=%d ext_hit_tokens=%d "
            "lookup_failures_total=%s%s",
            now - self.t0,
            t("meta"),
            t("plan"),
            t("lookup"),
            t("resident"),
            c["new_reqs"],
            c["local_hit_reqs"],
            c["local_hit_blocks"],
            c["skipped_local_blocks"],
            c["resident_checked_blocks"],
            c["resident_skipped_blocks"],
            c["store_keys"],
            c["store_reqs"],
            c["decode_store_keys"],
            c["lookup_keys"],
            c["slow_lookups"],
            c["ext_hit_reqs"],
            c["ext_hit_tokens"],
            fails,
            lazy,
        )
        self.c = Counter()
        self.mx = Counter()
        self.t0 = now


@lru_cache(maxsize=8192)
def _rank_keys(
    codec: BlockIdentityCodec,
    topology: RankTopology,
    block_hash: bytes,
    group_id: int,
) -> tuple[str, ...]:
    """Reuse immutable object identities, not runtime residency."""
    return codec.keys_for_topology(block_hash, topology, (group_id,))


@lru_cache(maxsize=8192)
def _decode_lazy_block_hash(
    codec: BlockIdentityCodec, block_hash_with_group: BlockHashWithGroupId
) -> tuple[int, bytes, str]:
    """Decode an immutable block identity for lazy candidate selection."""
    group_id = get_group_id(block_hash_with_group)
    block_hash = get_block_hash(block_hash_with_group)
    return group_id, block_hash, codec.key(block_hash, group_id)


def _free_to_cached_front(pool: BlockPool, block_ids: Sequence[int]) -> None:
    """Free blocks so they are the first cached blocks the pool evicts.

    Core keeps uncached blocks at the front of the free queue, to be reused
    first. `evict_first` alone would put these blocks ahead of them and drop a
    prefix-cache hit while empty blocks are still free.
    """
    queue = pool.free_block_queue
    uncached = 0
    for block in queue.iter_blocks_after(None):
        if block.block_hash is not None:
            break
        uncached += 1
    front = queue.popleft_n(uncached)
    pool.free_blocks(
        (pool.blocks[block_id] for block_id in block_ids), evict_first=True
    )
    queue.prepend_n(front)


def _unwrap_store_spec(spec: KVCacheSpec) -> KVCacheSpec:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return next(iter(spec.kv_cache_specs.values()))
    return spec


@dataclass
class _StoreEvent:
    plan_groups: tuple[Sequence[BlockTransferPlan], ...]
    result: StoreEventResult = field(default_factory=StoreEventResult)
    # Free-queue blocks pinned by a lazy scan.
    lazy_block_ids: tuple[int, ...] = ()
    # Those the scan found in its window, in free-queue order. The others are
    # prefix blocks pulled in from elsewhere in the queue.
    lazy_window_block_ids: tuple[int, ...] = ()

    def iter_plans(self):
        for plans in self.plan_groups:
            yield from plans

    def iter_keys(self):
        for plans in self.plan_groups:
            if isinstance(plans, BlockStoreBatch):
                yield from plans.keys
            else:
                yield from (plan.key for plan in plans)

    def block_ids(self):
        for plans in self.plan_groups:
            if isinstance(plans, BlockStoreBatch):
                yield from plans.block_ids
            else:
                yield from (plan.block_id for plan in plans)


@dataclass(frozen=True)
class _LookupContext:
    request: Request
    local_tokens: int
    num_tokens: int
    hashes: tuple[bytes, ...]
    objects: dict[int, list[tuple[bytes, tuple[str, ...]]]]
    keys: list[str]


@dataclass(frozen=True)
class _PendingLookup:
    context: _LookupContext
    future: Future[Sequence[bool | None]]


@dataclass
class _EventObject:
    serial: int
    plan: BlockTransferPlan | None
    published: bool = False


@dataclass(frozen=True)
class _EventLookup:
    objects: tuple[tuple[tuple[int, bytes], int], ...]
    future: Future[Sequence[bool | None]]


_LazyCandidate = tuple[KVCacheBlock, str, int, bytes]
"""Block, key, group and hash of one lazy store candidate."""


class _LookupBlockPool(BlockPool):
    """Request-scoped residency view for the core hit-window algorithms."""

    def __init__(self, hash_block_size: int) -> None:
        super().__init__(
            num_gpu_blocks=1,
            enable_caching=True,
            hash_block_size=hash_block_size,
            enable_kv_cache_events=False,
        )
        self.hits: list[set[bytes]] = []
        self.hit_blocks: dict[bytes, KVCacheBlock] = {}

    def get_cached_block(
        self, block_hash: bytes, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        if any(block_hash not in self.hits[group] for group in kv_cache_group_ids):
            return None
        block = self.hit_blocks.get(block_hash)
        if block is None:
            block = KVCacheBlock(
                block_id=len(self.hit_blocks) + 1,
                block_hash=make_block_hash_with_group_id(
                    BlockHash(block_hash), kv_cache_group_ids[0]
                ),
            )
            self.hit_blocks[block_hash] = block
        return [block] * len(kv_cache_group_ids)

    def clear_lookup(self) -> None:
        self.hits = []
        self.hit_blocks.clear()


class UMBPStoreConnectorScheduler:
    """Own vLLM prefix matching while the runtime owns lookup transport.

    Without a runtime and codec the scheduler neither looks up nor stores
    until ``bind_namespace`` supplies them.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        runtime: UMBPSchedulerHandle | None,
        codec: BlockIdentityCodec | None,
        topology: RankTopology | None = None,
    ) -> None:
        self.block_size, resolved_hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        self.kv_cache_config = kv_cache_config
        dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self._dcp_size = dcp_size
        self._retention_interval = kv_cache_config.prefix_cache_retention_interval
        self.group_block_sizes = {
            group_id: resolve_dcp_kv_block_size(group.kv_cache_spec, dcp_size)
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        }
        # Mamba "align" block tables are not append-only: a position may hold
        # the live state the next step writes, or a speculative block core will
        # relocate, so positional stores would read or pin the wrong block.
        # Core hands off each committed boundary state instead
        # (_add_boundary_state_plans).
        self._boundary_handoff_groups = frozenset(
            group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            if isinstance(group.kv_cache_spec, MambaSpec)
            and getattr(group.kv_cache_spec, "mamba_cache_mode", None) == "align"
        )
        self.runtime = runtime
        self.enable_kv_cache_events = bool(
            vllm_config.kv_events_config
            and vllm_config.kv_events_config.enable_kv_cache_events
        )
        self.codec = codec
        self.topology = topology or RankTopology()
        transfer_config = vllm_config.kv_transfer_config
        assert transfer_config is not None
        extra = transfer_config.kv_connector_extra_config
        self.load_async = bool(extra.get("load_async", True))
        if not self.load_async and (
            len(kv_cache_config.kv_cache_groups) > 1
            or any(
                isinstance(spec, MambaSpec)
                or getattr(spec, "cache_role", None) == SparseCacheRole.INDEXER
                for group in kv_cache_config.kv_cache_groups
                for spec in iter_layer_specs(group.kv_cache_spec)
            )
        ):
            # Core accepts only request-level load failures for several cache
            # groups, and acts on them only while the request waits for an
            # asynchronous load. Mamba-style and sparse-attention indexer
            # layers also read restored state before any wait_for_layer_load.
            logger.warning(
                "UMBP loads asynchronously for models with several KV cache "
                "groups, Mamba-style or sparse-attention indexer layers; "
                "load_async=false is ignored"
            )
            self.load_async = True
        self.enable_lookup = bool(extra.get("enable_lookup", True))
        self.lookup_async = bool(extra.get("lookup_async", False))
        self.save_decode_cache = bool(extra.get("save_decode_cache", False))
        self._store_mode = str(
            extra.get("store_mode", os.environ.get("UMBP_VLLM_STORE_MODE", "all"))
        )
        if self._store_mode not in _STORE_MODES:
            raise ValueError(f"store_mode must be one of {_STORE_MODES}")
        # Local-hit tokens of requests whose first scheduled step only loaded.
        self._deferred_local: dict[str, int] = {}
        self._diag = _Diag()
        self._touch_gpu_hits = bool(extra.get("touch_gpu_hits", False))
        self._touch_dedup_s = extra.get("touch_dedup_s", 5.0)
        if type(self._touch_dedup_s) not in (int, float) or self._touch_dedup_s < 0:
            raise ValueError("touch_dedup_s must be a non-negative number")
        self._touch_max_pending = extra.get("touch_max_pending_keys", 65536)
        self._touch_batch_keys = extra.get("touch_batch_keys", 16384)
        for name, value in (
            ("touch_max_pending_keys", self._touch_max_pending),
            ("touch_batch_keys", self._touch_batch_keys),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        # GPU prefix-hit tokens get_num_new_matched_tokens saw, by request,
        # until update_state_after_alloc admits the request.
        self._touch_local: dict[str, int] = {}
        self._touch_pending: list[str] = []
        # (group, block hash) -> when last queued, oldest first.
        self._touch_recent: OrderedDict[tuple[int, bytes], float] = OrderedDict()
        self._touch_future: Future | None = None
        # None until the bound runtime is probed for touch support.
        self._touch_supported: bool | None = None
        self._touch_last_log = float("-inf")
        self._prefetch_on_enqueue = bool(extra.get("prefetch_on_enqueue", False))
        self._prefetch_max_pending = extra.get("prefetch_max_pending_keys", 65536)
        self._prefetch_batch_keys = extra.get("prefetch_batch_keys", 4096)
        for name, value in (
            ("prefetch_max_pending_keys", self._prefetch_max_pending),
            ("prefetch_batch_keys", self._prefetch_batch_keys),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self._prefetch_pending: list[str] = []
        self._prefetch_future: Future | None = None
        self._prefetch_supported: bool | None = None
        self._prefetch_last_log = float("-inf")
        self._diag.prefetch = self._prefetch_on_enqueue
        if self._prefetch_on_enqueue:
            logger.info(
                "UMBP scheduler (11-30 prefetch overlay): prefetch_on_enqueue=True "
                "prefetch_max_pending_keys=%d prefetch_batch_keys=%d",
                self._prefetch_max_pending,
                self._prefetch_batch_keys,
            )
        self._diag.touch = self._touch_gpu_hits
        if self._touch_gpu_hits:
            logger.info(
                "UMBP scheduler (11-26 touch overlay): touch_gpu_hits=True "
                "touch_dedup_s=%s touch_max_pending_keys=%d touch_batch_keys=%d",
                self._touch_dedup_s,
                self._touch_max_pending,
                self._touch_batch_keys,
            )
        # A kv_consumer only restores from the pool, as with other store
        # connectors; it never offloads its own KV.
        self.store_enabled = getattr(transfer_config, "kv_role", None) != "kv_consumer"
        self.lazy_offload = self.store_enabled and bool(
            extra.get("lazy_offload", False)
        )
        self.enable_partial_hash_hits = bool(
            extra.get("enable_partial_hash_hits", False)
        )
        # Request.block_hashes are computed at this size; keys index into them.
        self.hash_block_size = resolved_hash_block_size
        lookup_groups = [
            kv_cache_config.kv_cache_groups[group_id]
            for group_id in kv_cache_config.prefix_cacheable_group_ids
        ]
        model_config = getattr(vllm_config, "model_config", None)
        speculative_config = getattr(vllm_config, "speculative_config", None)
        use_eagle = bool(
            speculative_config is not None and speculative_config.use_eagle_block_drop()
        )
        self.use_eagle = use_eagle
        explicit_eagle_groups = {
            group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            if group.is_eagle_group
        }
        self._eagle_store_groups = (
            explicit_eagle_groups
            if explicit_eagle_groups or not use_eagle
            else set(kv_cache_config.prefix_cacheable_group_ids)
        )
        max_model_len = getattr(
            model_config,
            "max_model_len",
            kv_cache_config.num_blocks * self.block_size,
        )
        lookup_config = replace(
            kv_cache_config,
            kv_cache_groups=lookup_groups,
            num_blocks=1,
        )
        self._lookup_coordinator = (
            get_kv_cache_coordinator(
                kv_cache_config=lookup_config,
                max_model_len=max_model_len,
                max_in_flight_tokens=vllm_config.max_in_flight_tokens,
                use_eagle=use_eagle,
                enable_caching=True,
                enable_kv_cache_events=False,
                dcp_world_size=dcp_size,
                pcp_world_size=getattr(
                    vllm_config.parallel_config,
                    "prefill_context_parallel_size",
                    1,
                ),
                scheduler_block_size=self.block_size,
                hash_block_size=self.hash_block_size,
                # As core's scheduler builds its coordinator.
                num_prefill_lookahead=vllm_config.num_prefill_lookahead_tokens,
                allow_partial_hash_hits=self.enable_partial_hash_hits,
            )
            if lookup_groups
            and (
                len(lookup_groups) > 1
                or not isinstance(
                    _unwrap_store_spec(lookup_groups[0].kv_cache_spec),
                    FullAttentionSpec,
                )
            )
            else None
        )
        self._lookup_pool = _LookupBlockPool(self.hash_block_size)
        self._local_cache_lookup: Callable[[int, bytes], bool] | None = None
        if self._lookup_coordinator is not None:
            self._lookup_coordinator.block_pool = self._lookup_pool
            for manager in self._lookup_coordinator.single_type_managers:
                manager.block_pool = self._lookup_pool
                manager._null_block = self._lookup_pool.null_block
        self._pending_loads: dict[str, list[BlockTransferPlan] | BlockLoadBatch] = {}
        self._load_specs: dict[str, LoadSpec] = {}
        self._lookup_units = {
            group_id: (
                self.hash_block_size
                if self.enable_partial_hash_hits
                and (
                    self._lookup_coordinator is None
                    or self._lookup_coordinator.enable_partial_hash_hits
                )
                else self.group_block_sizes[group_id]
            )
            for group_id in kv_cache_config.prefix_cacheable_group_ids
        }
        self._pending_lookups: dict[str, _PendingLookup] = {}
        self._lookup_executor = ThreadPoolExecutor(
            max_workers=int(extra.get("lookup_workers", 2)),
            thread_name_prefix="umbp-lookup",
        )
        self._requests: dict[str, Request] = {}
        self._request_trackers: dict[str, RequestTracker] = {}
        self._pending_finished_stores: dict[str, list[BlockTransferPlan]] = {}
        self._gpu_block_pool: BlockPool | None = None
        self._store_events: dict[int, _StoreEvent] = {}
        self._kv_events: list[KVCacheEvent] = []
        self._event_objects: dict[tuple[int, bytes], _EventObject] = {}
        self._pending_event_objects: dict[tuple[int, bytes], int] = {}
        self._event_lookup: _EventLookup | None = None
        self._event_serial = 0
        self._next_event_reconcile = 0.0
        self._event_max_objects = extra.get("kv_event_max_objects", 65536)
        if type(self._event_max_objects) is not int or self._event_max_objects <= 0:
            raise ValueError("kv_event_max_objects must be a positive integer")
        self._event_check_batch_size = 256
        self._event_publications_suppressed = 0
        self._num_workers = getattr(vllm_config.parallel_config, "world_size", 1)
        self._lazy_scan_pending = False
        self._lazy_lookup_failures = 0
        self._lazy_retry_at = 0.0
        self._lazy_store_failures = 0
        self._lazy_store_retry_at = 0.0
        self._lazy_recheck_at = 0.0
        # Keys a lookup or a completed store showed resident, with the block
        # and hash they were seen on.
        self._lazy_confirmed: dict[str, tuple[int, bytes]] = {}
        # Free-queue blocks whose keys and prefix chain are all confirmed, by
        # the block hash they had then. A scan skips them until the recheck.
        self._lazy_settled: dict[int, BlockHashWithGroupId] = {}
        self._lazy_prefix_chains_by_block: dict[
            int,
            tuple[tuple[tuple[int, str, int, bytes], ...], int],
        ] = {}
        configured_lazy_target = extra.get("lazy_offload_max_blocks")
        if configured_lazy_target is not None and (
            type(configured_lazy_target) is not int or configured_lazy_target < 0
        ):
            raise ValueError("lazy_offload_max_blocks must be a non-negative integer")
        self._lazy_target_blocks = (
            configured_lazy_target
            if configured_lazy_target is not None
            else self._estimate_lazy_target_blocks(
                kv_cache_config,
                getattr(
                    getattr(vllm_config, "scheduler_config", None),
                    "max_num_batched_tokens",
                    self.block_size,
                ),
                dcp_size,
            )
        )
        self._store_event_counter = 0
        self._diag.lazy = self.lazy_offload
        logger.info(
            "UMBP scheduler (11-26 lazy overlay): lazy_offload=%s "
            "lazy_offload_max_blocks=%d (%s) store_mode=%s save_decode_cache=%s "
            "diag_interval=%ss groups=%s prefix_cacheable=%s",
            self.lazy_offload,
            self._lazy_target_blocks,
            "configured" if configured_lazy_target is not None else "derived",
            self._store_mode,
            self.save_decode_cache,
            _DIAG_S,
            [
                (
                    type(group.kv_cache_spec).__name__,
                    type(_unwrap_store_spec(group.kv_cache_spec)).__name__,
                    self.group_block_sizes[group_id],
                )
                for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            ],
            list(kv_cache_config.prefix_cacheable_group_ids),
        )
        if self.lazy_offload and (
            self._store_mode != "all" or self.save_decode_cache
        ):
            logger.warning(
                "UMBP lazy_offload ignores store_mode=%s / save_decode_cache=%s: "
                "lazy stores follow the GPU free queue, decode blocks included",
                self._store_mode,
                self.save_decode_cache,
            )

    @staticmethod
    def _estimate_lazy_target_blocks(
        kv_cache_config: KVCacheConfig,
        max_num_batched_tokens: int,
        dcp_size: int,
    ) -> int:
        target = 0
        prefix_group_ids = set(kv_cache_config.prefix_cacheable_group_ids)
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            if group_id not in prefix_group_ids:
                continue
            spec = group.kv_cache_spec
            block_size = resolve_dcp_kv_block_size(spec, dcp_size)
            if isinstance(spec, MambaSpec):
                target += 2
            elif isinstance(spec, SlidingWindowSpec):
                target += cdiv(spec.sliding_window, block_size) + 1
            else:
                target += cdiv(max_num_batched_tokens, block_size)
        return 2 * target

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        self._gpu_block_pool = gpu_block_pool

    def bind_local_cache_lookup(self, lookup: Callable[[int, bytes], bool]) -> None:
        self._local_cache_lookup = lookup

    def _has_local_block(self, group_id: int, block_hash: bytes) -> bool:
        if self._local_cache_lookup is not None:
            return self._local_cache_lookup(group_id, block_hash)
        pool = self._gpu_block_pool
        return pool is not None and bool(
            pool.get_cached_block(cast(BlockHash, block_hash), [group_id])
        )

    def bind_namespace(
        self, runtime: UMBPSchedulerHandle, codec: BlockIdentityCodec
    ) -> None:
        self.runtime = runtime
        self.codec = codec
        self._touch_supported = None

    def _timed_lookup(self, name: str, keys: Sequence[str]) -> Sequence[bool | None]:
        assert self.runtime is not None
        start = time.monotonic()
        try:
            return self.runtime.lookup(keys)
        finally:
            elapsed = time.monotonic() - start
            self._diag.ms(name, elapsed)
            self._diag.add("lookup_keys", len(keys))
            if elapsed >= 0.5:
                self._diag.add("slow_lookups")

    def on_new_request(self, request: Request) -> None:
        """11-30 prefetch overlay: queue a newly enqueued request's pool keys."""
        if not self._prefetch_on_enqueue or self._prefetch_supported is False:
            return
        if self.runtime is None or self.codec is None or not self.enable_lookup:
            return
        start = time.monotonic()
        try:
            hashes = tuple(request.block_hashes)
            align = (
                self.hash_block_size if self.enable_partial_hash_hits else self.block_size
            )
            if not hashes or request.num_tokens < align:
                return
            keys = self._build_lookup_context(request, 0, hashes).keys
            if not keys:
                return
            self._diag.add("prefetch_reqs")
            self._diag.add("prefetch_queued_keys", len(keys))
            self._prefetch_pending.extend(keys)
            overflow = len(self._prefetch_pending) - self._prefetch_max_pending
            if overflow > 0:
                del self._prefetch_pending[:overflow]
                self._diag.add("prefetch_dropped_keys", overflow)
        except Exception as exc:
            self._diag.add("prefetch_errors")
            now = time.monotonic()
            if now - self._prefetch_last_log >= _TOUCH_LOG_INTERVAL_S:
                self._prefetch_last_log = now
                logger.warning(
                    "UMBP prefetch_on_enqueue: no keys for request %s: %s",
                    request.request_id,
                    exc,
                )
        finally:
            self._diag.ms("prefetch_queue", time.monotonic() - start)

    def _prefetch_runtime_supported(self) -> bool:
        if self._prefetch_supported is None:
            runtime = self.runtime
            reason = None
            if not callable(getattr(runtime, "prefetch_async", None)):
                reason = f"the {type(runtime).__name__} runtime cannot prefetch"
            else:
                supports = getattr(runtime, "supports_prefetch", None)
                if callable(supports) and not supports():
                    reason = "the MORI client has no batch_prefetch (ROCm/mori #823)"
            self._prefetch_supported = reason is None
            if reason is not None:
                self._prefetch_pending.clear()
                logger.warning("UMBP prefetch_on_enqueue is disabled: %s", reason)
            else:
                logger.info("UMBP prefetch_on_enqueue: the pool supports BatchPrefetch")
        return self._prefetch_supported

    def _flush_prefetch(self) -> None:
        """Send the queued prefetch keys unless a hint is still in flight."""
        try:
            future = self._prefetch_future
            if future is not None:
                if not future.done():
                    if self._prefetch_pending:
                        self._diag.add("prefetch_busy_steps")
                    return
                self._prefetch_future = None
                try:
                    admitted, elapsed = future.result()
                except Exception as exc:
                    self._diag.add("prefetch_failed")
                    now = time.monotonic()
                    if now - self._prefetch_last_log >= _TOUCH_LOG_INTERVAL_S:
                        self._prefetch_last_log = now
                        logger.warning("UMBP prefetch hint failed: %s", exc)
                else:
                    self._diag.ms("prefetch", elapsed)
                    self._diag.add("prefetch_admitted", admitted)
            if not self._prefetch_pending or self.runtime is None:
                return
            if not self._prefetch_runtime_supported():
                return
            keys, self._prefetch_pending = self._prefetch_pending, []
            self._diag.add("prefetch_calls")
            self._diag.add("prefetch_keys", len(keys))
            self._prefetch_future = self.runtime.prefetch_async(  # type: ignore[attr-defined]
                keys, self._prefetch_batch_keys
            )
        except Exception as exc:
            self._diag.add("prefetch_failed")
            logger.warning("UMBP prefetch hint not sent: %s", exc)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if self._touch_gpu_hits:
            # As SimpleCPUOffload: refreshed every time a waiting request is
            # looked up, consumed when it is admitted.
            if num_computed_tokens > 0:
                self._touch_local[request.request_id] = num_computed_tokens
            else:
                self._touch_local.pop(request.request_id, None)
        need, load_async = self._get_num_new_matched_tokens(request, num_computed_tokens)
        if need:
            self._diag.add("ext_hit_reqs")
            self._diag.add("ext_hit_tokens", need)
        return need, load_async

    def _get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if not self.enable_lookup:
            return 0, False
        if self.runtime is None:
            logger.warning_once(
                "UMBP lookup is disabled until workers report their namespace"
            )
            return 0, False
        hashes = tuple(request.block_hashes)
        pending = self._pending_lookups.get(request.request_id)
        if pending is not None:
            context = pending.context
            if (
                context.request is not request
                or context.local_tokens != num_computed_tokens
                or context.num_tokens != request.num_tokens
                or context.hashes != hashes
            ):
                self._pending_lookups.pop(request.request_id)
                pending.future.cancel()
                pending = None
        align = (
            self.hash_block_size if self.enable_partial_hash_hits else self.block_size
        )
        if not hashes or request.num_tokens < align:
            return 0, False
        if num_computed_tokens % self.block_size != 0:
            return 0, False
        group_ids = self.kv_cache_config.prefix_cacheable_group_ids
        if not group_ids:
            return 0, False
        # vLLM must execute at least the final prompt token. Returning a hit
        # for the entire prompt leaves the scheduler with no new token to run.
        max_external_token = request.num_tokens - 1
        if max_external_token <= num_computed_tokens:
            self._load_specs.pop(request.request_id, None)
            return 0, False
        if pending is not None and not pending.future.done():
            return None, False
        if pending is None:
            context = self._build_lookup_context(request, num_computed_tokens, hashes)
            if self.lookup_async:
                self._pending_lookups[request.request_id] = _PendingLookup(
                    context,
                    # submit(fn, keys) as upstream, so executor fakes still fit.
                    self._lookup_executor.submit(
                        partial(self._timed_lookup, "lookup"), context.keys
                    ),
                )
                return None, False
        else:
            context = self._pending_lookups.pop(request.request_id).context
        try:
            # An unavailable rank cannot serve a load, so it counts as a miss.
            hits = [
                bool(hit)
                for hit in (
                    pending.future.result()
                    if pending is not None
                    else self._timed_lookup("lookup", context.keys)
                )
            ]
        except Exception as exc:
            logger.debug("UMBP lookup failed request=%s: %s", request.request_id, exc)
            return 0, False
        keys = context.keys
        logical_objects_by_group = context.objects
        if len(hits) != len(keys):
            logger.debug(
                "UMBP lookup returned an invalid result length request=%s",
                request.request_id,
            )
            return 0, False
        per_rank = self.topology.rank_count
        offset = 0
        logical_hits_by_group: dict[int, list[bool]] = {}
        for group_id in group_ids:
            group_size = len(logical_objects_by_group[group_id]) * per_rank
            group_hits = hits[offset : offset + group_size]
            offset += group_size
            logical_hits_by_group[group_id] = (
                group_hits
                if per_rank == 1
                else [
                    all(group_hits[index : index + per_rank])
                    for index in range(0, len(group_hits), per_rank)
                ]
            )
        if self._lookup_coordinator is None:
            group_id = group_ids[0]
            group_hits = logical_hits_by_group[group_id]
            units_per_block = (
                self.group_block_sizes[group_id] // self._lookup_units[group_id]
            )
            matched_units = 0
            for index in range(units_per_block - 1, len(group_hits), units_per_block):
                if not group_hits[index]:
                    break
                matched_units = index + 1
            # Interior hashes are sparse: only the saved tail needs to exist.
            for index in range(
                min(matched_units + units_per_block - 1, len(group_hits)) - 1,
                matched_units - 1,
                -1,
            ):
                if group_hits[index]:
                    matched_units = index + 1
                    break
            if self.use_eagle:
                # As core's coordinator: the drafter recomputes the last block.
                matched_units = max(0, matched_units - units_per_block)
            need_to_load = matched_units * self._lookup_units[group_id]
            block_hashes_by_group: tuple[tuple[bytes | None, ...], ...] = ()
        else:
            need_to_load, block_hashes_by_group = self._coordinate_external_hits(
                list(context.hashes),
                num_computed_tokens,
                max_external_token - num_computed_tokens,
                logical_objects_by_group,
                logical_hits_by_group,
            )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "UMBP lookup result request=%s keys=%s group_hits=%s load_tokens=%d",
                request.request_id,
                keys,
                logical_hits_by_group,
                need_to_load,
            )
        matched_tokens = num_computed_tokens + need_to_load
        if need_to_load <= 0:
            return 0, False
        self._load_specs[request.request_id] = LoadSpec(
            local_tokens=num_computed_tokens,
            external_tokens=matched_tokens,
            block_hashes_by_group=block_hashes_by_group,
        )
        load_async = self.load_async
        if block_hashes_by_group and not any(
            block_hash is not None
            for group_id, group_hashes in zip(
                group_ids, block_hashes_by_group, strict=True
            )
            for index, block_hash in enumerate(group_hashes)
            if index >= num_computed_tokens // self.group_block_sizes[group_id]
        ):
            load_async = False
        return need_to_load, load_async

    def _build_lookup_context(
        self, request: Request, local_tokens: int, hashes: tuple[bytes, ...]
    ) -> _LookupContext:
        assert self.codec is not None
        objects: dict[int, list[tuple[bytes, tuple[str, ...]]]] = {}
        keys: list[str] = []
        lookup_limit = request.num_tokens - 1
        if self.use_eagle and self._lookup_coordinator is not None:
            lookup_limit = min(request.num_tokens, len(hashes) * self.hash_block_size)
        for group_id, unit in self._lookup_units.items():
            group_objects = []
            for token_end in range(local_tokens + unit, lookup_limit + 1, unit):
                block_hash = self._object_hash_at_token_end(hashes, token_end)
                rank_keys = _rank_keys(self.codec, self.topology, block_hash, group_id)
                group_objects.append((block_hash, rank_keys))
                keys.extend(rank_keys)
            objects[group_id] = group_objects
        return _LookupContext(
            request, local_tokens, request.num_tokens, hashes, objects, keys
        )

    def _coordinate_external_hits(
        self,
        request_hashes: list[bytes],
        local_tokens: int,
        max_external_tokens: int,
        logical_objects_by_group: dict[int, list[tuple[bytes, tuple[str, ...]]]],
        logical_hits_by_group: dict[int, list[bool]],
    ) -> tuple[int, tuple[tuple[bytes | None, ...], ...]]:
        """Apply the core KV cache coordinator to runtime lookup results."""
        coordinator = self._lookup_coordinator
        assert coordinator is not None
        pool = self._lookup_pool
        try:
            pool.hits = [
                {
                    block_hash
                    for (block_hash, _), hit in zip(
                        logical_objects_by_group[group_id],
                        logical_hits_by_group[group_id],
                        strict=True,
                    )
                    if hit
                }
                for group_id in self.kv_cache_config.prefix_cacheable_group_ids
            ]
            if local_tokens:
                for group_index, group_id in enumerate(
                    self.kv_cache_config.prefix_cacheable_group_ids
                ):
                    for token_end in range(
                        self._lookup_units[group_id],
                        local_tokens + 1,
                        self._lookup_units[group_id],
                    ):
                        block_hash = self._object_hash_at_token_end(
                            request_hashes, token_end
                        )
                        if self._has_local_block(group_id, block_hash):
                            pool.hits[group_index].add(block_hash)
            hit_blocks, hit_length, _ = coordinator.find_longest_cache_hit(
                cast(list[BlockHash], request_hashes),
                local_tokens + max_external_tokens,
            )
            block_hashes_by_group = tuple(
                tuple(
                    None
                    if block.is_null or block.block_hash is None
                    else get_block_hash(block.block_hash)
                    for block in group_blocks
                )
                for group_blocks in hit_blocks
            )
            return max(0, hit_length - local_tokens), block_hashes_by_group
        finally:
            self._reset_lookup_coordinator()

    def _reset_lookup_coordinator(self) -> None:
        self._lookup_pool.clear_lookup()

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        self._requests[request.request_id] = request
        local_hit = (
            self._touch_local.pop(request.request_id, 0) if self._touch_gpu_hits else 0
        )
        block_groups = blocks.get_block_ids(
            group_ids=self.kv_cache_config.prefix_cacheable_group_ids
        )
        if not block_groups:
            return
        if local_hit:
            self._queue_gpu_hit_touch(request, local_hit, block_groups)
        tracker = self._tracker_for_request(request.request_id)
        # Core passes the request's whole table on every admission. A request
        # whose load failed is recomputed into newly allocated blocks.
        tracker.replace_blocks(tuple(list(group) for group in block_groups))
        if num_external_tokens <= 0:
            self._pending_loads.pop(request.request_id, None)
            self._load_specs.pop(request.request_id, None)
            return
        spec = self._load_specs.get(request.request_id)
        if spec is not None:
            tracker.load_spec = spec
            # A request admitted without its load would wait for it forever.
            assert num_external_tokens == spec.num_tokens_to_load, (
                f"UMBP matched {spec.num_tokens_to_load} external tokens for "
                f"request {request.request_id} but {num_external_tokens} were "
                "allocated"
            )
        plans = self._load_plans_for_external_tokens(
            request,
            tracker,
            block_groups,
            num_external_tokens,
        )
        self._pending_loads[request.request_id] = plans

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        start = time.monotonic()
        try:
            return self._build_connector_meta(scheduler_output)
        finally:
            self._diag.ms("meta", time.monotonic() - start)
            if self.lazy_offload:
                c = self._diag.c
                c["lazy_confirmed"] = len(self._lazy_confirmed)
                c["lazy_settled"] = len(self._lazy_settled)
                c["lazy_chain_blocks"] = len(self._lazy_prefix_chains_by_block)
            if self._touch_gpu_hits:
                self._flush_touches()
                c = self._diag.c
                c["touch_pending"] = len(self._touch_pending)
                c["touch_inflight"] = int(
                    self._touch_future is not None and not self._touch_future.done()
                )
            if self._prefetch_on_enqueue:
                self._flush_prefetch()
                c = self._diag.c
                c["prefetch_pending"] = len(self._prefetch_pending)
                c["prefetch_inflight"] = int(
                    self._prefetch_future is not None
                    and not self._prefetch_future.done()
                )
            self._diag.maybe_log(self.runtime)

    def _touch_log(self, message: str, *args: Any) -> None:
        now = time.monotonic()
        if now - self._touch_last_log >= _TOUCH_LOG_INTERVAL_S:
            self._touch_last_log = now
            logger.warning(message, *args)

    def _touch_runtime_supported(self) -> bool:
        if self._touch_supported is None:
            runtime = self.runtime
            reason = None
            if not callable(getattr(runtime, "touch_async", None)):
                reason = (
                    f"the {type(runtime).__name__} runtime cannot touch (only "
                    "the 11-26 touch overlay's standalone runtime can)"
                )
            else:
                supports = getattr(runtime, "supports_touch", None)
                if callable(supports) and not supports():
                    reason = (
                        "the MORI client has no batch_touch (BatchTouch is ROCm/mori "
                        "#779 / #882, e.g. main 94c7f60f; amd_mori 1.2.3.post1 "
                        "predates it)"
                    )
            self._touch_supported = reason is None
            if reason is not None:
                self._touch_local.clear()
                self._touch_pending.clear()
                self._touch_recent.clear()
                logger.warning(
                    "UMBP touch_gpu_hits is disabled: %s; GPU prefix hits do not "
                    "refresh the pool's LRU",
                    reason,
                )
            else:
                logger.info("UMBP touch_gpu_hits: the pool supports BatchTouch")
        return self._touch_supported

    def _queue_gpu_hit_touch(
        self, request: Request, local_tokens: int, block_groups: Sequence[list[int]]
    ) -> None:
        """Queue the pool keys of an admitted request's GPU prefix hit."""
        if self._touch_supported is False or self.codec is None:
            return
        start = time.monotonic()
        try:
            self._queue_gpu_hit_touch_impl(request, local_tokens, block_groups, start)
        except Exception as exc:
            self._diag.add("touch_errors")
            self._touch_log(
                "UMBP touch_gpu_hits: no keys for request %s: %s",
                request.request_id,
                exc,
            )
        finally:
            self._diag.ms("touch_queue", time.monotonic() - start)

    def _queue_gpu_hit_touch_impl(
        self,
        request: Request,
        local_tokens: int,
        block_groups: Sequence[list[int]],
        now: float,
    ) -> None:
        assert self.codec is not None
        local = local_tokens // self.hash_block_size * self.hash_block_size
        hashes = request.block_hashes
        dedup_s = self._touch_dedup_s
        recent = self._touch_recent
        while recent and now - next(iter(recent.values())) >= dedup_s:
            recent.popitem(last=False)
        keys: list[str] = []
        touched = deduped = 0
        for group_id, block_ids in zip(
            self.kv_cache_config.prefix_cacheable_group_ids, block_groups
        ):
            if group_id in self._boundary_handoff_groups:
                continue
            group_block_size = self.group_block_sizes[group_id]
            num_blocks = min(
                local // group_block_size,
                len(block_ids),
                len(hashes) * self.hash_block_size // group_block_size,
            )
            if num_blocks <= 0:
                continue
            indices = range(num_blocks)
            # Only blocks a store would have written (core's reachable mask).
            mask = self._store_mask(request, group_id, indices)
            # Tail first: the pool makes the last key the most recent, so the
            # head of the prefix outlives its tail, as core frees a request.
            for index in reversed(indices):
                if block_ids[index] == NULL_BLOCK_ID or (
                    mask is not None and not mask[index]
                ):
                    continue
                block_hash = self._object_hash_at_token_end(
                    hashes, (index + 1) * group_block_size
                )
                if dedup_s > 0:
                    identity = (group_id, block_hash)
                    if identity in recent:
                        deduped += 1
                        continue
                    recent[identity] = now
                touched += 1
                keys.extend(_rank_keys(self.codec, self.topology, block_hash, group_id))
        while len(recent) > _TOUCH_RECENT_MAX:
            recent.popitem(last=False)
        self._diag.add("touch_reqs")
        self._diag.add("touch_blocks", touched)
        self._diag.add("touch_dedup_blocks", deduped)
        if keys:
            self._touch_pending.extend(keys)
            overflow = len(self._touch_pending) - self._touch_max_pending
            if overflow > 0:
                del self._touch_pending[:overflow]
                self._diag.add("touch_dropped_keys", overflow)

    def _flush_touches(self) -> None:
        """Send the queued keys unless a touch is still in flight."""
        try:
            future = self._touch_future
            if future is not None:
                if not future.done():
                    if self._touch_pending:
                        self._diag.add("touch_busy_steps")
                    return
                self._touch_future = None
                try:
                    moved, elapsed = future.result()
                except Exception as exc:
                    self._diag.add("touch_failed")
                    self._touch_log("UMBP touch of GPU prefix hits failed: %s", exc)
                else:
                    self._diag.ms("touch", elapsed)
                    self._diag.add("touch_moved", moved)
            if not self._touch_pending or self.runtime is None:
                return
            if not self._touch_runtime_supported():
                return
            keys, self._touch_pending = self._touch_pending, []
            self._diag.add("touch_calls")
            self._diag.add("touch_keys", len(keys))
            self._touch_future = self.runtime.touch_async(  # type: ignore[attr-defined]
                keys, self._touch_batch_keys
            )
        except Exception as exc:
            self._diag.add("touch_failed")
            self._touch_log("UMBP touch of GPU prefix hits not sent: %s", exc)

    def _local_skip_tokens(self, tracker: RequestTracker, computed_tokens: int) -> int:
        """Tokens of an admission's local (GPU prefix-cache) hit."""
        local = (
            tracker.load_spec.local_tokens
            if tracker.load_spec is not None
            else computed_tokens
        )
        return local // self.hash_block_size * self.hash_block_size

    def _build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        meta = UMBPConnectorMetadata(async_load=self.load_async)
        reserved_store_keys = {
            key for event in self._store_events.values() for key in event.iter_keys()
        }
        for request_id in scheduler_output.finished_req_ids:
            self._pending_loads.pop(request_id, None)
            self._load_specs.pop(request_id, None)
            self._request_trackers.pop(request_id, None)
            self._requests.pop(request_id, None)
            self._deferred_local.pop(request_id, None)
            self._touch_local.pop(request_id, None)
            pending = self._pending_lookups.pop(request_id, None)
            if pending is not None:
                pending.future.cancel()
        for request in scheduler_output.scheduled_new_reqs:
            load_plans = self._pending_loads.pop(request.req_id, [])
            self._load_specs.pop(request.req_id, None)
            self._diag.add("new_reqs")
            if load_plans:
                meta.load_requests[request.req_id] = load_plans
                # Stores start on a later (cached) step; keep this admission's
                # local hit for it.
                self._deferred_local[request.req_id] = self._local_skip_tokens(
                    self._tracker_for_request(request.req_id),
                    request.num_computed_tokens,
                )
            else:
                tracker = self._tracker_for_request(request.req_id)
                local_tokens = self._local_skip_tokens(
                    tracker, request.num_computed_tokens
                )
                total_tokens = (
                    request.num_computed_tokens
                    + scheduler_output.num_scheduled_tokens[request.req_id]
                )
                tracked_request = self._requests.get(request.req_id)
                selected_block_ids = tuple(
                    request.block_ids[group_id]
                    for group_id in (self.kv_cache_config.prefix_cacheable_group_ids)
                )
                store_plans = (
                    None
                    if (
                        not self.store_enabled
                        or self.lazy_offload
                        or tracked_request is None
                    )
                    else self._store_plans(
                        tracked_request,
                        tracker,
                        total_tokens,
                        block_ids_override=selected_block_ids,
                        skip_keys=reserved_store_keys,
                        local_tokens=local_tokens,
                    )
                )
                logger.debug(
                    "UMBP store planning request=%s tokens=%d plans=%d keys=%s",
                    request.req_id,
                    total_tokens,
                    len(store_plans) if store_plans is not None else 0,
                    tuple(store_plans.keys) if store_plans is not None else (),
                )
                if store_plans:
                    meta.store_requests[request.req_id] = store_plans
                    reserved_store_keys.update(store_plans.keys)
                    self._diag.add("store_reqs")
                    self._diag.add("store_keys", len(store_plans.keys))

        block_state = getattr(scheduler_output, "kv_connector_block_state", None)
        cached_reqs = scheduler_output.scheduled_cached_reqs
        resumed_ids: set[str] = set(getattr(cached_reqs, "resumed_req_ids", ()))
        for request_id in cached_reqs.req_ids:
            load_plans = self._pending_loads.pop(request_id, [])
            self._load_specs.pop(request_id, None)
            if load_plans:
                meta.load_requests[request_id] = load_plans
            elif self.store_enabled and not self.lazy_offload:
                cached_request = self._requests.get(request_id)
                cached_tracker = self._request_trackers.get(request_id)
                if cached_request is not None and cached_tracker is not None:
                    request_index = cached_reqs.req_ids.index(request_id)
                    num_computed_tokens = cached_reqs.num_computed_tokens[request_index]
                    # num_tokens counts sampled tokens, so a decode step is still
                    # short of it; only the prompt bounds the prefill.
                    is_prefill = num_computed_tokens < cached_request.num_prompt_tokens
                    if not is_prefill and not self.save_decode_cache:
                        continue
                    new_block_ids = cached_reqs.new_block_ids[request_index]
                    local_tokens = self._deferred_local.pop(request_id, 0)
                    if new_block_ids:
                        selected = tuple(
                            new_block_ids[group_id]
                            for group_id in (
                                self.kv_cache_config.prefix_cacheable_group_ids
                            )
                        )
                        if request_id in resumed_ids:
                            cached_tracker.replace_blocks(selected)
                            local_tokens = self._local_skip_tokens(
                                cached_tracker, num_computed_tokens
                            )
                        else:
                            cached_tracker.update_blocks(selected)
                    # The appended table keeps blocks core has since freed, such
                    # as sliding-window blocks out of the window, which a store
                    # would read; core's current table does not.
                    current = (
                        block_state.get_block_ids(request_id)
                        if block_state is not None
                        else None
                    )
                    if current is not None:
                        cached_tracker.block_ids = tuple(
                            list(current[group_id])
                            for group_id in (
                                self.kv_cache_config.prefix_cacheable_group_ids
                            )
                        )
                    total_tokens = (
                        num_computed_tokens
                        + scheduler_output.num_scheduled_tokens[request_id]
                    )
                    if not self.save_decode_cache:
                        total_tokens = min(
                            total_tokens, cached_request.num_prompt_tokens
                        )
                    store_plans = self._store_plans(
                        cached_request,
                        cached_tracker,
                        total_tokens,
                        block_ids_override=cached_tracker.block_ids,
                        skip_keys=reserved_store_keys,
                        local_tokens=local_tokens,
                    )
                    if store_plans:
                        meta.store_requests[request_id] = store_plans
                        reserved_store_keys.update(store_plans.keys)
                        self._diag.add("store_keys", len(store_plans.keys))
                        if not is_prefill:
                            self._diag.add("decode_store_keys", len(store_plans.keys))

        # Async loads are admitted without scheduling model tokens, so those
        # requests are absent from both scheduled request collections above.
        # Forward their plans explicitly so workers can start the transfer and
        # eventually move the request out of WAITING_FOR_REMOTE_KVS.
        for request_id, load_plans in list(self._pending_loads.items()):
            self._pending_loads.pop(request_id, None)
            self._load_specs.pop(request_id, None)
            if load_plans:
                meta.load_requests[request_id] = load_plans

        for request_id in scheduler_output.preempted_req_ids or set():
            meta.preempted_request_ids.add(request_id)
            self._load_specs.pop(request_id, None)
            if preempted_tracker := self._request_trackers.get(request_id):
                preempted_tracker.reset()

        if (
            self.store_enabled
            and block_state is not None
            and block_state.boundary_state_offloads
        ):
            self._add_boundary_state_plans(
                block_state.boundary_state_offloads,
                meta,
                set(scheduler_output.finished_req_ids),
                set(scheduler_output.preempted_req_ids or ()),
            )

        finished_stores = self._pending_finished_stores
        self._pending_finished_stores = {}
        for plans in finished_stores.values():
            meta.store_plans.extend(plans)
        lazy_plans: list[BlockTransferPlan] = []
        lazy_window: tuple[int, ...] = ()
        if self.lazy_offload:
            # Requests finishing (request_finished), admitted or preempted, or
            # growing into new blocks are what move the eviction end of the
            # free queue. Steps without them skip the scan.
            if (
                scheduler_output.scheduled_new_reqs
                or scheduler_output.preempted_req_ids
                or any(
                    (block_ids := cached_reqs.new_block_ids[index]) is not None
                    and any(block_ids)
                    for index in range(len(cached_reqs.req_ids))
                )
            ):
                self._lazy_scan_pending = True
            now = time.monotonic()
            if now < self._lazy_retry_at or now < self._lazy_store_retry_at:
                self._diag.add("lazy_backoff_skips")
            if now >= self._lazy_retry_at and now >= self._lazy_store_retry_at:
                lazy_plans, lazy_window, lookup_succeeded = (
                    self._prepare_lazy_store_plans()
                )
                meta.store_plans.extend(lazy_plans)
                self._record_lazy_lookup(lookup_succeeded)
                if lazy_plans:
                    # Pinning shifts later blocks into the window.
                    self._lazy_scan_pending = True
        event_plan_groups = tuple(meta.store_plan_groups())
        if event_plan_groups:
            event = self._store_event_counter
            self._store_event_counter += 1
            meta.store_event = event
            self._store_events[event] = _StoreEvent(
                event_plan_groups,
                lazy_block_ids=tuple(
                    dict.fromkeys(plan.block_id for plan in lazy_plans)
                ),
                lazy_window_block_ids=lazy_window,
            )
            if self._gpu_block_pool is not None:
                self._gpu_block_pool.touch(
                    [
                        self._gpu_block_pool.blocks[block_id]
                        for block_id in dict.fromkeys(
                            block_id
                            for plans in event_plan_groups
                            for block_id in (
                                plans.block_ids
                                if isinstance(plans, BlockStoreBatch)
                                else (plan.block_id for plan in plans)
                            )
                        )
                    ]
                )
                # Transfer ownership from request-finish pins to the event.
                for plans in finished_stores.values():
                    self._gpu_block_pool.free_blocks(
                        self._gpu_block_pool.blocks[block_id]
                        for block_id in dict.fromkeys(plan.block_id for plan in plans)
                    )
        return meta

    def _prepare_lazy_store_plans(
        self,
    ) -> tuple[list[BlockTransferPlan], tuple[int, ...], bool]:
        """Return plans, their blocks found in the window, and lookup success."""
        start = time.monotonic()
        try:
            plans, window, ok = self._prepare_lazy_store_plans_impl()
        finally:
            self._diag.ms("lazy_scan", time.monotonic() - start)
        self._diag.add("lazy_plans", len(plans))
        self._diag.add("lazy_window_blocks", len(window))
        if not ok:
            self._diag.add("lazy_unavailable")
        return plans, window, ok

    def _prepare_lazy_store_plans_impl(
        self,
    ) -> tuple[list[BlockTransferPlan], tuple[int, ...], bool]:
        pool = self._gpu_block_pool
        if (
            pool is None
            or self.runtime is None
            or self.codec is None
            or self._lazy_target_blocks <= 0
        ):
            self._lazy_scan_pending = False
            return [], (), True
        now = time.monotonic()
        if now < self._lazy_store_retry_at:
            return [], (), True
        recheck = now >= self._lazy_recheck_at
        if not self._lazy_scan_pending and not recheck:
            return [], (), True
        self._lazy_scan_pending = False
        if recheck:
            self._diag.add("lazy_rechecks")
        candidates: list[_LazyCandidate] = []
        seen_keys: set[str] = set()
        observed_keys: set[str] = set()
        expanded_chains: dict[int, int] = {}
        visited_by_group: dict[int, int] = {}
        unhashed = 0
        walked: list[KVCacheBlock] = []
        window_position: dict[int, int] = {}
        in_flight_keys = {
            key for event in self._store_events.values() for key in event.iter_keys()
        }
        aliases = getattr(pool, "cached_block_hashes_by_block", {})
        prefix_groups = self.kv_cache_config.prefix_cacheable_group_ids
        settled = self._lazy_settled
        if recheck:
            settled.clear()

        def add_candidate(
            block: KVCacheBlock,
            key: str,
            group_id: int,
            block_hash: bytes,
        ) -> None:
            observed_keys.add(key)
            if not recheck and self._lazy_confirmed.get(key) == (
                block.block_id,
                block_hash,
            ):
                return
            if key in seen_keys or key in in_flight_keys:
                return
            seen_keys.add(key)
            candidates.append((block, key, group_id, block_hash))

        for covered, block in enumerate(pool.free_block_queue.iter_blocks_after(None)):
            if covered >= self._lazy_target_blocks:
                break
            if block.is_null or block.block_hash is None:
                unhashed += 1
                continue
            window_position[block.block_id] = covered
            # Allocation moves this window nearly every step under load, so
            # most blocks were already resolved by an earlier scan.
            if settled.get(block.block_id) == block.block_hash:
                continue
            walked.append(block)
            block_hashes = (
                block.block_hash,
                *aliases.get(block.block_id, ()),
            )
            for block_hash_with_group in block_hashes:
                group_id, block_hash, key = _decode_lazy_block_hash(
                    self.codec, block_hash_with_group
                )
                if group_id not in prefix_groups:
                    continue
                visited_by_group[group_id] = visited_by_group.get(group_id, 0) + 1
                add_candidate(block, key, group_id, block_hash)

            chain_entry = self._lazy_prefix_chains_by_block.get(block.block_id)
            if chain_entry is None:
                continue
            chain, chain_index = chain_entry
            _, _, tail_group_id, tail_hash = chain[chain_index]
            expected_tail_hash = make_block_hash_with_group_id(
                BlockHash(tail_hash), tail_group_id
            )
            if (
                expected_tail_hash != block.block_hash
                and expected_tail_hash not in aliases.get(block.block_id, ())
            ):
                # Block IDs are recycled. Do not expand a prefix chain whose
                # tail identity no longer matches the free-queue block.
                del self._lazy_prefix_chains_by_block[block.block_id]
                continue
            start = expanded_chains.get(id(chain), 0)
            if chain_index < start:
                continue
            expanded_chains[id(chain)] = chain_index + 1
            # Tail first, as core freed them, so completed stores return the
            # chain to the free queue in its original eviction order.
            for block_id, key, group_id, block_hash in reversed(
                chain[start : chain_index + 1]
            ):
                if key in seen_keys or key in in_flight_keys:
                    continue
                prefix_block = pool.blocks[block_id]
                expected_hash = make_block_hash_with_group_id(
                    BlockHash(block_hash), group_id
                )
                if prefix_block.is_null or (
                    expected_hash != prefix_block.block_hash
                    and expected_hash not in aliases.get(block_id, ())
                ):
                    continue
                add_candidate(prefix_block, key, group_id, block_hash)

        logger.debug(
            "UMBP lazy scan target=%d free=%d unhashed=%d walked=%d "
            "keys_by_group=%s candidates=%d",
            self._lazy_target_blocks,
            getattr(pool.free_block_queue, "num_free_blocks", -1),
            unhashed,
            len(walked),
            tuple(sorted(visited_by_group.items())),
            len(candidates),
        )
        self._diag.add("lazy_walked", len(walked))
        self._diag.add("lazy_candidates", len(candidates))
        if recheck:
            # Settled blocks skip the walk above, so only a full scan sees
            # every key still in the window and can bound the cache.
            self._lazy_confirmed = {
                key: identity
                for key, identity in self._lazy_confirmed.items()
                if key in observed_keys or key in in_flight_keys
            }
            self._lazy_recheck_at = now + _LAZY_RECHECK_S
        if not candidates:
            self._settle_lazy_blocks(walked)
            return [], (), True
        keys = [
            rank_key
            for _, _, group_id, block_hash in candidates
            for rank_key in _rank_keys(self.codec, self.topology, block_hash, group_id)
        ]
        # Synchronous on purpose: this step's pins move later blocks toward
        # eviction, so a miss must be pinned now, and a lookup thread left to
        # compete with the engine loop can stall into a false "unavailable".
        # Confirmed keys make this lookup small except for the periodic
        # recheck.
        lookup_start = time.monotonic()
        try:
            hits = list(self.runtime.lookup(keys))
        except Exception as exc:
            logger.warning("UMBP lazy residency lookup failed: %s", exc)
            return [], (), False
        finally:
            self._diag.ms("lazy_lookup", time.monotonic() - lookup_start)
            self._diag.add("lazy_lookup_keys", len(keys))
        plans, ok = self._lazy_plans_for_hits(candidates, hits)
        if ok:
            self._settle_lazy_blocks(walked)
        window = sorted(
            {plan.block_id for plan in plans} & window_position.keys(),
            key=window_position.__getitem__,
        )
        return plans, tuple(window), ok

    def _settle_lazy_blocks(self, walked: Sequence[KVCacheBlock]) -> None:
        """Mark walked blocks whose keys and prefix chain are all confirmed."""
        assert self.codec is not None and self._gpu_block_pool is not None
        pool = self._gpu_block_pool
        aliases = getattr(pool, "cached_block_hashes_by_block", {})
        prefix_groups = self.kv_cache_config.prefix_cacheable_group_ids
        confirmed = self._lazy_confirmed
        closed: dict[int, int] = {}
        for block in walked:
            block_hash = block.block_hash
            # Aliases can gain keys while the block is reused, which its
            # primary hash would not show.
            if block_hash is None or block.block_id in aliases:
                continue
            group_id, raw_hash, key = _decode_lazy_block_hash(self.codec, block_hash)
            if group_id in prefix_groups and confirmed.get(key) != (
                block.block_id,
                raw_hash,
            ):
                continue
            chain_entry = self._lazy_prefix_chains_by_block.get(block.block_id)
            if chain_entry is not None:
                chain, chain_index = chain_entry
                done = closed.get(id(chain))
                if done is None:
                    done = 0
                    for block_id, chain_key, chain_group, chain_hash in chain:
                        if confirmed.get(chain_key) != (block_id, chain_hash):
                            # The walk skips a recycled prefix block, so
                            # nothing is left to store for it.
                            prefix_block = pool.blocks[block_id]
                            expected = make_block_hash_with_group_id(
                                BlockHash(chain_hash), chain_group
                            )
                            if not prefix_block.is_null and (
                                expected == prefix_block.block_hash
                                or expected in aliases.get(block_id, ())
                            ):
                                break
                        done += 1
                    closed[id(chain)] = done
                if done <= chain_index:
                    continue
            self._lazy_settled[block.block_id] = block_hash

    def _lazy_plans_for_hits(
        self,
        candidates: Sequence[_LazyCandidate],
        hits: Sequence[bool | None],
    ) -> tuple[list[BlockTransferPlan], bool]:
        assert self.codec is not None
        # Base image (4fab5a0747) predates per-group key widths (#64715): every
        # object has one key per rank, as _rank_keys returns.
        widths = [self.topology.rank_count] * len(candidates)
        expected = sum(widths)
        if len(hits) != expected or any(hit is None for hit in hits):
            # Unreachable is not absent. Storing the window on it would
            # resubmit every block each step while the pool is down.
            logger.warning(
                "UMBP lazy residency lookup unavailable (%d results for %d keys)",
                len(hits),
                expected,
            )
            return [], False
        plans: list[BlockTransferPlan] = []
        offset = 0
        for (block, key, group_id, block_hash), width in zip(
            candidates, widths, strict=True
        ):
            start = offset
            offset += width
            if all(hits[start : start + width]):
                self._lazy_confirmed[key] = (block.block_id, block_hash)
                continue
            self._lazy_confirmed.pop(key, None)
            plans.append(
                BlockTransferPlan(
                    key=key,
                    block_id=block.block_id,
                    group_id=group_id,
                    block_hash=block_hash,
                    block_size=self.group_block_sizes[group_id],
                )
            )
        return plans, True

    @staticmethod
    def _lazy_backoff(failures: int) -> float:
        return min(_LAZY_RETRY_MAX_S, _LAZY_RETRY_INITIAL_S * 2 ** min(failures, 16))

    def _record_lazy_lookup(self, succeeded: bool) -> None:
        if succeeded:
            self._lazy_lookup_failures = 0
            self._lazy_retry_at = 0.0
            return
        self._lazy_retry_at = time.monotonic() + self._lazy_backoff(
            self._lazy_lookup_failures
        )
        self._lazy_lookup_failures += 1
        self._lazy_scan_pending = True

    def _record_lazy_store(self, event: _StoreEvent) -> None:
        lazy_block_ids = set(event.lazy_block_ids)
        failed = False
        for plan in event.iter_plans():
            if plan.block_id not in lazy_block_ids or plan.block_hash is None:
                continue
            if (plan.group_id, plan.block_hash) in event.result.failed_objects:
                failed = True
                self._lazy_confirmed.pop(plan.key, None)
                self._diag.add("lazy_store_failed")
            else:
                self._lazy_confirmed[plan.key] = (plan.block_id, plan.block_hash)
                self._diag.add("lazy_stored_ok")
        if not failed:
            self._lazy_store_failures = 0
            self._lazy_store_retry_at = 0.0
            return
        self._lazy_store_retry_at = time.monotonic() + self._lazy_backoff(
            self._lazy_store_failures
        )
        self._lazy_store_failures += 1
        self._lazy_scan_pending = True

    def _add_boundary_state_plans(
        self,
        offloads: dict[str, list[tuple[int, int, int]]],
        meta: UMBPConnectorMetadata,
        finished: set[str],
        preempted: set[str],
    ) -> None:
        """Store exact Mamba/hybrid boundary blocks handed off by core."""
        if self.codec is None:
            return
        prefix_groups = set(self.kv_cache_config.prefix_cacheable_group_ids)
        for request_id, entries in offloads.items():
            if request_id in finished or request_id in preempted:
                logger.debug(
                    "UMBP boundary offloads dropped request=%s entries=%d: %s",
                    request_id,
                    len(entries),
                    "finished" if request_id in finished else "preempted",
                )
                continue
            request = self._requests.get(request_id)
            tracker = self._request_trackers.get(request_id)
            if request is None or tracker is None:
                logger.debug(
                    "UMBP boundary offloads dropped request=%s entries=%d: untracked",
                    request_id,
                    len(entries),
                )
                continue
            plans: list[BlockTransferPlan] = []
            for group_id, block_id, boundary_tokens in entries:
                if group_id not in prefix_groups or block_id == NULL_BLOCK_ID:
                    continue
                if boundary_tokens <= 0:
                    continue
                hash_index = boundary_tokens // self.hash_block_size - 1
                if not 0 <= hash_index < len(request.block_hashes):
                    continue
                block_hash = request.block_hashes[hash_index]
                plans.append(
                    BlockTransferPlan(
                        key=self.codec.key(block_hash, group_id),
                        block_id=block_id,
                        request_id=request_id,
                        group_id=group_id,
                        block_hash=block_hash,
                        parent_block_hash=(
                            request.block_hashes[hash_index - 1]
                            if self.enable_kv_cache_events and hash_index > 0
                            else None
                        ),
                        block_size=self.group_block_sizes[group_id],
                    )
                )
            logger.debug(
                "UMBP boundary offloads request=%s offered=%d stored=%d boundaries=%s",
                request_id,
                len(entries),
                len(plans),
                sorted({entry[2] for entry in entries}),
            )
            if plans:
                meta.store_plans.extend(plans)

    def _tracker_for_request(self, request_id: str) -> RequestTracker:
        return self._request_trackers.setdefault(request_id, RequestTracker())

    def _load_plans_for_external_tokens(
        self,
        request: Any,
        tracker: RequestTracker,
        block_groups: tuple[list[int], ...],
        num_external_tokens: int,
    ) -> BlockLoadBatch:
        """Batch the logical objects selected by the external hit window."""
        assert self.codec is not None
        group_ids = self.kv_cache_config.prefix_cacheable_group_ids
        spec = tracker.load_spec
        local_tokens = spec.local_tokens if spec is not None else 0
        end_tokens = local_tokens + num_external_tokens
        keys: list[str] = []
        destinations: list[int] = []
        groups: list[int] = []
        if spec is not None and spec.block_hashes_by_group:
            for group_index, group_id in enumerate(group_ids):
                group_block_size = self.group_block_sizes[group_id]
                start_block = local_tokens // group_block_size
                for block_index, block_hash in enumerate(
                    spec.block_hashes_by_group[group_index]
                ):
                    if block_index < start_block or block_hash is None:
                        continue
                    block_id = block_groups[group_index][block_index]
                    if block_id == NULL_BLOCK_ID:
                        raise RuntimeError(
                            "UMBP external hit mapped a runtime object to a null "
                            f"destination block for group {group_id}"
                        )
                    keys.append(self.codec.key(block_hash, group_id=group_id))
                    destinations.append(block_id)
                    groups.append(group_id)
            return BlockLoadBatch(keys, destinations, groups, request.request_id)
        for group_index, group_id in enumerate(group_ids):
            group_block_size = self.group_block_sizes[group_id]
            start_block = local_tokens // group_block_size
            num_full_blocks = end_tokens // group_block_size
            for block_index in range(start_block, num_full_blocks):
                token_end = (block_index + 1) * group_block_size
                keys.append(
                    self.codec.key(
                        self._object_hash_at_token_end(request.block_hashes, token_end),
                        group_id=group_id,
                    )
                )
                destinations.append(block_groups[group_index][block_index])
                groups.append(group_id)
        partial_tokens = end_tokens % self.block_size
        if partial_tokens and self.enable_partial_hash_hits:
            hash_index = end_tokens // self.hash_block_size - 1
            for group_index, group_id in enumerate(group_ids):
                block_index = end_tokens // self.group_block_sizes[group_id]
                group_block_ids = block_groups[group_index]
                if (
                    block_index >= len(group_block_ids)
                    or group_block_ids[block_index] == NULL_BLOCK_ID
                ):
                    raise RuntimeError("UMBP partial hit has no destination block")
                keys.append(self.codec.key(request.block_hashes[hash_index], group_id))
                destinations.append(group_block_ids[block_index])
                groups.append(group_id)
        return BlockLoadBatch(keys, destinations, groups, request.request_id)

    def _object_hash_at_token_end(
        self, hashes: Sequence[bytes], token_end: int
    ) -> bytes:
        hash_index = token_end // self.hash_block_size - 1
        if hash_index < 0 or hash_index >= len(hashes):
            raise ValueError(
                f"request has {len(hashes)} hashes, needs index {hash_index}"
            )
        return hashes[hash_index]

    def _store_plans(
        self,
        request: Any,
        tracker: RequestTracker,
        token_count: int,
        block_ids_override: tuple[list[int], ...] | None = None,
        skip_keys: set[str] | None = None,
        local_tokens: int = 0,
    ) -> BlockStoreBatch:
        """Describe full blocks produced by a scheduled prefill."""
        start = time.monotonic()
        try:
            return self._store_plans_impl(
                request,
                tracker,
                token_count,
                block_ids_override,
                skip_keys,
                local_tokens,
            )
        finally:
            self._diag.ms("plan", time.monotonic() - start)

    def _store_plans_impl(
        self,
        request: Any,
        tracker: RequestTracker,
        token_count: int,
        block_ids_override: tuple[list[int], ...] | None,
        skip_keys: set[str] | None,
        local_tokens: int,
    ) -> BlockStoreBatch:
        request_id = getattr(request, "request_id", None) or request.req_id
        if self.codec is None:
            return BlockStoreBatch([], [], [], [], [], [], [], request_id)
        group_ids = self.kv_cache_config.prefix_cacheable_group_ids
        # Scheduled speculative tokens are not yet verified and have no block
        # hash; a block is storable only once its hash exists.
        token_count = min(token_count, len(request.block_hashes) * self.hash_block_size)
        resident_tokens = (
            tracker.load_spec.external_tokens if tracker.load_spec is not None else 0
        )
        if local_tokens > 0:
            self._diag.add("local_hit_reqs")
            self._diag.add("local_hit_blocks", local_tokens // self.block_size)
            if self._store_mode == "new":
                # The local hit was stored when it was computed (or restored).
                skipped = max(0, local_tokens - tracker.saved_tokens)
                self._diag.add("skipped_local_blocks", skipped // self.block_size)
                tracker.saved_tokens = max(tracker.saved_tokens, local_tokens)
            elif self._store_mode == "new_exists":
                # Store only the local-hit blocks the pool has lost.
                resident_tokens = max(resident_tokens, local_tokens)
        previous_saved_tokens = tracker.saved_tokens
        # Hash-aligned rather than block-aligned: a group with smaller blocks
        # than the largest must not wait for that group's block to fill.
        save_to = tracker.mark_saved(token_count, self.hash_block_size)
        keys: list[str] = []
        source_block_ids: list[int] = []
        plan_group_ids: list[int] = []
        block_hashes: list[bytes] = []
        parent_block_hashes: list[bytes | None] = []
        token_ids_by_block: list[tuple[int, ...]] = []
        block_sizes: list[int] = []
        block_groups = (
            block_ids_override
            if block_ids_override is not None
            else tuple(request.block_ids[group_id] for group_id in group_ids)
        )
        candidate_ranges = {
            group_id: range(
                previous_saved_tokens // self.group_block_sizes[group_id],
                min(save_to // self.group_block_sizes[group_id], len(block_ids)),
            )
            for group_id, block_ids in zip(group_ids, block_groups)
            if group_id not in self._boundary_handoff_groups
        }
        block_ranges = {
            group_id: tuple(
                index
                for relative_index, index in enumerate(indices)
                if mask is None or mask[relative_index]
            )
            for group_id, indices in candidate_ranges.items()
            for mask in (self._store_mask(request, group_id, indices),)
        }
        resident_blocks = (
            self._restored_store_blocks(
                request, block_ranges, resident_tokens, block_groups
            )
            if resident_tokens > 0
            else {}
        )
        for group_id, block_ids in zip(group_ids, block_groups):
            if group_id not in block_ranges:
                continue
            group_block_size = self.group_block_sizes[group_id]
            resident = resident_blocks.get(group_id, ())
            for index in block_ranges[group_id]:
                if block_ids[index] == NULL_BLOCK_ID or index in resident:
                    continue
                token_end = (index + 1) * group_block_size
                block_hash = self._object_hash_at_token_end(
                    request.block_hashes, token_end
                )
                key = self.codec.key(block_hash, group_id=group_id)
                if skip_keys is not None and key in skip_keys:
                    continue
                keys.append(key)
                source_block_ids.append(block_ids[index])
                plan_group_ids.append(group_id)
                block_hashes.append(block_hash)
                parent_block_hashes.append(
                    self._object_hash_at_token_end(
                        request.block_hashes, token_end - group_block_size
                    )
                    if self.enable_kv_cache_events and index > 0
                    else None
                )
                token_ids_by_block.append(
                    tuple(request.all_token_ids[index * group_block_size : token_end])
                    if self.enable_kv_cache_events
                    else ()
                )
                block_sizes.append(group_block_size)
        return BlockStoreBatch(
            keys,
            source_block_ids,
            plan_group_ids,
            block_hashes,
            parent_block_hashes,
            token_ids_by_block,
            block_sizes,
            request_id,
        )

    def _restored_store_blocks(
        self,
        request: Any,
        block_ranges: Mapping[int, Sequence[int]],
        restored_tokens: int,
        block_groups: tuple[list[int], ...],
    ) -> dict[int, set[int]]:
        """Query residency before constructing plans for restored blocks."""
        assert self.runtime is not None and self.codec is not None
        # block_ranges covers only positionally stored groups; block_groups
        # follows prefix_cacheable_group_ids.
        blocks_of = dict(
            zip(
                self.kv_cache_config.prefix_cacheable_group_ids,
                block_groups,
                strict=True,
            )
        )
        candidates = {
            group_id: [
                index
                for index in indices
                if index < restored_tokens // self.group_block_sizes[group_id]
                if blocks_of[group_id][index] != NULL_BLOCK_ID
            ]
            for group_id, indices in block_ranges.items()
        }
        keys = [
            key
            for group_id, indices in candidates.items()
            for index in indices
            for key in _rank_keys(
                self.codec,
                self.topology,
                self._object_hash_at_token_end(
                    request.block_hashes, (index + 1) * self.group_block_sizes[group_id]
                ),
                group_id,
            )
        ]
        if not keys:
            return {}
        try:
            hits = list(self._timed_lookup("resident", keys))
        except Exception as exc:
            logger.debug("UMBP store residency check failed: %s", exc)
            return {}
        if len(hits) != len(keys):
            return {}
        ranks = self.topology.rank_count
        offset = 0
        resident = {}
        for group_id, indices in candidates.items():
            resident[group_id] = {
                index
                for position, index in enumerate(indices)
                if all(
                    hits[offset + position * ranks : offset + (position + 1) * ranks]
                )
            }
            offset += len(indices) * ranks
            self._diag.add("resident_checked_blocks", len(indices))
            self._diag.add("resident_skipped_blocks", len(resident[group_id]))
        return resident

    def _store_mask(
        self,
        request: Any,
        group_id: int,
        indices: range,
    ) -> list[bool] | None:
        """Keep only blocks that core's cache semantics can later reuse."""
        if not indices:
            return []
        group = self.kv_cache_config.kv_cache_groups[group_id]
        spec = _unwrap_store_spec(group.kv_cache_spec)
        manager_cls = KVCacheSpecRegistry.get_manager_class(spec)
        if manager_cls is None:
            return None
        num_prompt_tokens = getattr(request, "num_prompt_tokens", None)
        reachable_boundaries = (
            ()
            if num_prompt_tokens is None
            else replay_boundaries(
                num_prompt_tokens, self.block_size, use_eagle=self.use_eagle
            )
        )
        mask = manager_cls.reachable_block_mask(
            start_block=indices.start,
            end_block=indices.stop,
            alignment_tokens=self.block_size,
            kv_cache_spec=spec,
            use_eagle=group_id in self._eagle_store_groups,
            retention_interval=self._retention_interval,
            reachable_boundaries=reachable_boundaries,
            dcp_world_size=self._dcp_size,
        )
        if mask is not None and len(mask) != len(indices):
            raise RuntimeError(
                f"UMBP store mask for group {group_id} returned {len(mask)} "
                f"entries for {len(indices)} blocks"
            )
        return mask

    def request_finished(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        self._pending_loads.pop(request.request_id, None)
        self._load_specs.pop(request.request_id, None)
        self._requests.pop(request.request_id, None)
        self._touch_local.pop(request.request_id, None)
        pending = self._pending_lookups.pop(request.request_id, None)
        if pending is not None:
            pending.future.cancel()
        if self.lazy_offload:
            self._register_lazy_prefix_chains(request, block_ids)
            self._request_trackers.pop(request.request_id, None)
            self._lazy_scan_pending = True
        return False, None

    def _register_lazy_prefix_chains(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> None:
        """Remember full-attention chains so an at-risk tail stores its prefix."""
        if self.codec is None:
            return
        prompt_tokens = request.num_prompt_tokens
        save_to = min(prompt_tokens, request.num_computed_tokens)
        hashes = list(request.block_hashes)
        if save_to <= 0 or not hashes:
            return

        for group_id in self.kv_cache_config.prefix_cacheable_group_ids:
            # Unwrapped as eager stores do (_store_mask): a group of uniform
            # full-attention specs (e.g. disable_hybrid_kv_cache_manager with
            # mixed page sizes) is full attention, as upstream main's
            # issubclass(group.manager_cls, FullAttentionManager) finds.
            spec = _unwrap_store_spec(
                self.kv_cache_config.kv_cache_groups[group_id].kv_cache_spec
            )
            if not isinstance(spec, FullAttentionSpec) or group_id >= len(block_ids):
                continue
            group_block_size = self.group_block_sizes[group_id]
            num_blocks = min(save_to // group_block_size, len(block_ids[group_id]))
            chain: list[tuple[int, str, int, bytes]] = []
            for index, block_id in enumerate(block_ids[group_id][:num_blocks]):
                if block_id == NULL_BLOCK_ID:
                    continue
                token_end = (index + 1) * group_block_size
                block_hash = self._object_hash_at_token_end(hashes, token_end)
                chain.append(
                    (
                        block_id,
                        self.codec.key(block_hash, group_id),
                        group_id,
                        block_hash,
                    )
                )
            frozen_chain = tuple(chain)
            for index, (block_id, _, _, _) in enumerate(frozen_chain):
                self._lazy_prefix_chains_by_block[block_id] = (frozen_chain, index)

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        """Pin finished boundary pages without delaying core request cleanup."""
        pool = self._gpu_block_pool
        if (
            not self.store_enabled
            or self.codec is None
            or not partial_tail_offloads
            or pool is None
        ):
            return False
        if request.request_id in self._pending_finished_stores:
            return False
        prefix_groups = set(self.kv_cache_config.prefix_cacheable_group_ids)
        tracker = self._request_trackers.get(request.request_id)
        if tracker is None:
            return False
        boundaries = {entry[2] for entry in partial_tail_offloads}
        if len(boundaries) != 1:
            logger.warning("UMBP partial tail entries span several boundaries")
            return False
        boundary = boundaries.pop()
        if (
            boundary <= 0
            or boundary % self.hash_block_size != 0
            or boundary != request.num_computed_tokens
            or bool(getattr(request, "num_in_flight_tokens", 0))
        ):
            return False
        hash_index = boundary // self.hash_block_size - 1
        if hash_index >= len(request.block_hashes):
            return False
        sources = {
            group_id: block_id for group_id, block_id, _ in partial_tail_offloads
        }
        if not sources.keys() <= prefix_groups:
            return False
        # Core hands off Mamba state pages. Include the matching FA tail page
        # so every group can resolve the same fine-grained prefix boundary.
        for group_id in prefix_groups:
            spec = self.kv_cache_config.kv_cache_groups[group_id].kv_cache_spec
            if (
                isinstance(spec, FullAttentionSpec)
                and boundary % self.group_block_sizes[group_id]
            ):
                index = boundary // self.group_block_sizes[group_id]
                if index >= len(block_ids[group_id]):
                    return False
                sources.setdefault(group_id, block_ids[group_id][index])
        plans: list[BlockTransferPlan] = []
        for group_id, block_id in sources.items():
            if block_id == NULL_BLOCK_ID or not 0 <= block_id < len(pool.blocks):
                return False
            if pool.blocks[block_id].is_null:
                return False
            group_block_size = self.group_block_sizes[group_id]
            plans.append(
                BlockTransferPlan(
                    request_id=request.request_id,
                    block_id=block_id,
                    group_id=group_id,
                    key=self.codec.key(request.block_hashes[hash_index], group_id),
                    block_hash=request.block_hashes[hash_index],
                    block_size=group_block_size,
                )
            )
        # A Mamba page is a state snapshot, not a token-addressable byte array.
        # Store full pages for both state and attention, matching restore.
        pool.touch(
            [pool.blocks[block_id] for block_id in dict.fromkeys(sources.values())]
        )
        self._pending_finished_stores[request.request_id] = plans
        return False

    def update_connector_output(self, output: KVConnectorOutput) -> None:
        metadata = output.kv_connector_worker_meta
        if not isinstance(metadata, UMBPConnectorWorkerMetadata):
            return
        pool = self._gpu_block_pool
        for event_id, result in metadata.store_events.items():
            event = self._store_events.get(event_id)
            if event is None:
                continue
            event.result.merge(result)
            if event.result.completed_workers < self._num_workers:
                continue
            del self._store_events[event_id]
            if event.lazy_block_ids:
                self._record_lazy_store(event)
            if pool is not None:
                lazy_block_ids = set(event.lazy_block_ids)
                window = set(event.lazy_window_block_ids)
                block_ids = [
                    block_id
                    for block_id in dict.fromkeys(event.block_ids())
                    if block_id not in lazy_block_ids
                ]
                pool.free_blocks(
                    pool.blocks[block_id] for block_id in reversed(block_ids)
                )
                # Prefix blocks may come from the MRU end, so they are freed
                # like a request's, tail first, not to the eviction end.
                pool.free_blocks(
                    pool.blocks[block_id]
                    for block_id in event.lazy_block_ids
                    if block_id not in window
                )
                if event.lazy_window_block_ids:
                    # These were picked because they were next to be evicted.
                    _free_to_cached_front(pool, event.lazy_window_block_ids)
            if self.enable_kv_cache_events:
                self._queue_event_objects(event)
        self._reconcile_kv_events()

    def _queue_event_objects(self, event: _StoreEvent) -> None:
        seen: set[tuple[int, bytes]] = set()
        for plan in event.iter_plans():
            if plan.group_id is None or plan.block_hash is None:
                continue
            identity = (plan.group_id, plan.block_hash)
            if identity in seen or identity in event.result.failed_objects:
                continue
            seen.add(identity)
            previous = self._event_objects.get(identity)
            if previous is None and len(self._event_objects) >= self._event_max_objects:
                self._event_publications_suppressed += 1
                logger.warning_once(
                    "UMBP KV event tracking limit reached; suppressing new "
                    "BlockStored events until tracked objects are evicted"
                )
                continue
            self._event_serial += 1
            self._event_objects[identity] = _EventObject(
                self._event_serial, plan, previous.published if previous else False
            )
            self._pending_event_objects[identity] = self._event_serial

    def invalidate_kv_events(self, events: Sequence[KVCacheEvent]) -> None:
        removed = {
            (event.group_idx, block_hash)
            for event in events
            if isinstance(event, BlockRemoved)
            for block_hash in event.block_hashes
        }
        if not removed:
            return
        for identity in list(self._event_objects):
            group_id, block_hash = identity
            if (
                group_id,
                maybe_convert_block_hash(cast(BlockHash, block_hash)),
            ) in removed:
                del self._event_objects[identity]
                self._pending_event_objects.pop(identity, None)

    def _reconcile_kv_events(self) -> None:
        if (
            not self.enable_kv_cache_events
            or self.runtime is None
            or self.codec is None
        ):
            return
        pending = self._event_lookup
        if pending is not None:
            if not pending.future.done():
                return
            self._event_lookup = None
            try:
                hits = list(pending.future.result())
                if len(hits) != len(pending.objects) * self.topology.rank_count:
                    raise ValueError("invalid UMBP event residency result length")
            except Exception as exc:
                logger.debug("UMBP event residency check failed: %s", exc)
                hits = None
            for index, (identity, serial) in enumerate(pending.objects):
                record = self._event_objects.get(identity)
                if record is None or record.serial != serial:
                    continue
                # Rotate completed checks so a bounded batch visits every object.
                del self._event_objects[identity]
                self._pending_event_objects.pop(identity, None)
                if hits is None:
                    if record.published:
                        self._event_objects[identity] = record
                    continue
                ranks = self.topology.rank_count
                rank_hits = hits[index * ranks : (index + 1) * ranks]
                if any(hit is None for hit in rank_hits):
                    # Unreachable is not a removal; check again later.
                    self._event_objects[identity] = record
                    if not record.published:
                        self._pending_event_objects[identity] = serial
                    continue
                resident = all(rank_hits)
                if not resident:
                    if record.published:
                        group_id, block_hash = identity
                        self._kv_events.append(
                            BlockRemoved(
                                block_hashes=[
                                    maybe_convert_block_hash(
                                        cast(BlockHash, block_hash)
                                    )
                                ],
                                medium="CPU",
                                group_idx=group_id,
                                locality="LOCAL",
                            )
                        )
                    continue
                if not record.published:
                    plan = record.plan
                    assert plan is not None and plan.block_hash is not None
                    self._kv_events.append(
                        BlockStored(
                            block_hashes=[
                                maybe_convert_block_hash(
                                    cast(BlockHash, plan.block_hash)
                                )
                            ],
                            parent_block_hash=(
                                maybe_convert_block_hash(
                                    cast(BlockHash, plan.parent_block_hash)
                                )
                                if plan.parent_block_hash is not None
                                else None
                            ),
                            token_ids=list(plan.token_ids),
                            block_size=plan.block_size,
                            lora_id=None,
                            medium=plan.medium,
                            lora_name=None,
                            group_idx=plan.group_id,
                            locality="LOCAL",
                        )
                    )
                record.published = True
                record.plan = None
                self._event_objects[identity] = record
        if not self._event_objects:
            return
        now = time.monotonic()
        candidates = []
        if now >= self._next_event_reconcile:
            candidates = list(
                islice(
                    (
                        (identity, record.serial)
                        for identity, record in self._event_objects.items()
                        if record.published
                    ),
                    max(1, self._event_check_batch_size // 2),
                )
            )
            self._next_event_reconcile = now + 1.0
        selected = {identity for identity, _ in candidates}
        candidates.extend(
            islice(
                (
                    (identity, serial)
                    for identity, serial in self._pending_event_objects.items()
                    if identity not in selected
                ),
                self._event_check_batch_size - len(candidates),
            )
        )
        if not candidates:
            return
        keys = [
            key
            for (group_id, block_hash), _ in candidates
            for key in _rank_keys(self.codec, self.topology, block_hash, group_id)
        ]
        self._event_lookup = _EventLookup(
            tuple(candidates),
            self._lookup_executor.submit(self.runtime.lookup, keys),
        )

    def take_events(self) -> list[KVCacheEvent]:
        self._reconcile_kv_events()
        events = self._kv_events
        self._kv_events = []
        return events

    def has_pending_push_work(self) -> bool:
        return (
            # A failing pool must not keep an idle engine stepping.
            (
                self._lazy_scan_pending
                and not self._lazy_lookup_failures
                and time.monotonic() >= self._lazy_store_retry_at
            )
            or bool(self._pending_finished_stores)
            or bool(self._store_events)
            or self._event_lookup is not None
            or bool(self._pending_event_objects)
        )

    def reset_store(self) -> bool:
        if self._store_events or self._pending_finished_stores:
            return False
        for pending in self._pending_lookups.values():
            pending.future.cancel()
        self._pending_lookups.clear()
        self._load_specs.clear()
        self._pending_loads.clear()
        self._lazy_scan_pending = False
        self._lazy_lookup_failures = 0
        self._lazy_retry_at = 0.0
        self._lazy_store_failures = 0
        self._lazy_store_retry_at = 0.0
        self._lazy_recheck_at = 0.0
        self._lazy_confirmed.clear()
        self._lazy_settled.clear()
        self._lazy_prefix_chains_by_block.clear()
        cleared = True if self.runtime is None else self.runtime.clear()
        if cleared:
            self._touch_pending.clear()
            self._touch_recent.clear()
            self._event_objects.clear()
            self._pending_event_objects.clear()
            if self._event_lookup is not None:
                self._event_lookup.future.cancel()
                self._event_lookup = None
        return cleared

    def close(self) -> None:
        self._lookup_executor.shutdown(wait=True, cancel_futures=True)
        self._pending_lookups.clear()
        if self.runtime is not None:
            self.runtime.close()
