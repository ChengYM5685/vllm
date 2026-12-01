# UMBP MiniMax-M3.1 SSD config "r3b"

How to reproduce the best UMBP point we have for MiniMax-M3.1 with an SSD
tier: TP4 MiniMax-M3.1-Flash (Quark MXFP4) on one MI355X node (4 GPUs used),
AgentX `semianalysis_cc_traces_weka_062126`, concurrency 96, 1 h timed window.

| arm | pool | tok/s/GPU (total) | P90 E2E interactivity tok/s/user | TTFT p50 / p90 | ITL p50 |
|---|---|---|---|---|---|
| **r3b** (this branch) | DRAM 64 GB + SSD 2 TB | **119,604** | 40.3 | 0.37 s / 1.94 s | 10.5 ms |
| reference | DRAM 2 TB, no SSD | 120.9k | | | |

r3b timed window: 13,573 requests, error 0.04 %; prompt tokens: GPU prefix
hit 0.693, UMBP hit 0.255 (DRAM 0.018 + SSD 0.237), recompute 0.052; UMBP
load/store failures 0. Run dir on Crusoe v3-091:
`/mnt/m2m_nobackup/yuecheng/pd1p1d-1123/pd1p1d/runs/AGG1U-1201-0533/c96`
(`A-cmd.txt` = exact engine command, `umbp_entry.sh` = pool launcher).

## Code

| piece | where |
|---|---|
| vLLM | this branch `umbp-m31-ssd-r3b` (github.com/ChengYM5685/vllm) |
| MoRI | branch `umbp-m31-ssd-r3b` of github.com/ChengYM5685/mori, see its `docs/UMBP-M31-SSD-R3B.md` |
| image | `local/vllm-rocm:m31-75bc8cf1-mori-ssdw` = `vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1` (vLLM 0.33.0rc1.dev910+g4fab5a074) with the MoRI wheel of the branch above installed (`pip install --no-deps --force-reinstall amd_mori-*.whl`, version `1.2.6.dev0+g94c7f60f.ssdfix1127ssdw`) |

Branch history on top of `4fab5a0747` (the image's vLLM):

1. `43f4f1c301` backport of upstream `7f079220d1` (#61797, lazy GPU cache offloading).
2. `d7aea3347e` lazy prefix chains also for uniform-type full-attention groups
   (not needed on upstream main, where groups carry their manager class).
3. `01e746a3d3` store_mode + UMBP-diag line; `5c98ad88ff` tests.
4. `5d117f6e62` `touch_gpu_hits` (MORI BatchTouch of GPU prefix hits).
5. r3b overlay commit: range coalescing (`UMBP_COALESCE_RANGES`) and
   `prefetch_on_enqueue` (MORI BatchPrefetch on enqueue); connector forwards
   `on_new_request`.

`lookup_async` and `load_async` are upstream options (already in `4fab5a0747`).

### Running from the image without rebuilding vLLM (what r3b did)

r3b bind-mounted three files of this branch read-only over the image's
package (`/usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/umbp`):

| file in this repo (`vllm/distributed/kv_transfer/kv_connector/v1/umbp/`) | mounted at | md5 |
|---|---|---|
| `scheduler.py` | `umbp/scheduler.py` | `b3fbcc97a0e0cc48b521d1edffb29cce` |
| `runtime/standalone.py` | `umbp/runtime/standalone.py` | `077463f6be11d314fe1c504773a31bd0` |
| `connector.py` | `umbp/connector.py` | `6f4b54a6c42b58a0fb05f43df3310fe3` |

The other UMBP files came from the image (= `4fab5a0747`). On this branch
`runtime/base.py` and `runtime/embedded.py` differ from the image only in the
embedded-mode lookup (`None` = rank unavailable) and a type hint; r3b runs
standalone mode, so they do not change its behaviour.

```bash
U=/usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/umbp
S=$PWD/vllm/distributed/kv_transfer/kv_connector/v1/umbp
-v $S/scheduler.py:$U/scheduler.py:ro \
-v $S/runtime/standalone.py:$U/runtime/standalone.py:ro \
-v $S/connector.py:$U/connector.py:ro
```

## Configuration

### UMBP pool (in the engine container, started before `vllm serve`)

```bash
P=$(python3 -c 'import mori, os; print(os.path.dirname(mori.__file__))')
mkdir -p /tmp/umbp
env UMBP_STANDALONE_ADDRESS=unix:///tmp/umbp/standalone.grpc.sock \
    UMBP_DRAM_CAPACITY=64000000000 UMBP_DRAM_USE_HUGEPAGES=0 UMBP_SSD_ENABLED=0 \
    MORI_UMBP_LOG_LEVEL=INFO \
    UMBP_BACKEND_POLICY=/path/to/policy-r3b.json \
    UMBP_SSD_SEGMENT_SIZE=67108864 \
    UMBP_EMBEDDED_DRAM_PAGE_SIZE=65536 UMBP_DISTRIBUTED_DRAM_PAGE_SIZE=65536 \
    UMBP_SSD_DURABILITY=relaxed UMBP_SSD_DIRECT_IO=1 UMBP_SSD_VERIFY_CRC=1 \
    UMBP_SSD_EVICTED_TRACK_KEYS=2000000 \
    UMBP_DISTRIBUTED_CACHE_REMOTE_FETCHES=0 UMBP_DISTRIBUTED_RANGED_LOCALITY_PREFETCH=0 \
    LD_LIBRARY_PATH=$P:$LD_LIBRARY_PATH \
    $P/umbp_standalone_server unix:///tmp/umbp/standalone.grpc.sock > umbp-pool.log 2>&1 &
# wait for "[StandaloneServer] listening" in umbp-pool.log, then exec vllm serve
```

`UMBP_SSD_EVICTED_TRACK_KEYS` only enables a diagnostic counter. r3b also set
the `UMBP_HBM_COPY_DEBUG*` and `UMBP_RANGED_CALL_DEBUG*` summary loggers
(log only). MoRI's opt-in `UMBP_SSD_STAGING_WRITE_RESERVE_PCT` /
`UMBP_SSD_LOCAL_READ_BUDGET_PCT` were not set (default 0).

`policy-r3b.json`: DRAM 64e9 B hot tier (watermarks 0.95 / 0.9, evicted
objects go to SSD), SSD 2000 GB cold tier (0.95 / 0.9), 1,048,576 staging
slots x 64 KiB = 64 GiB, `path` = 8 comma-separated directories on one XFS
volume, which MoRI runs as one ShardedSsdTier with 8 shards:

```json
{
  "backends": {
    "dram": {"type": "dram", "capacity": "64000000000B"},
    "ssd": {"type": "ssd", "capacity": "2000000000000B",
            "path": "/ssd/s0,/ssd/s1,/ssd/s2,/ssd/s3,/ssd/s4,/ssd/s5,/ssd/s6,/ssd/s7",
            "staging_slots": 1048576}
  },
  "tiers": [
    {"name": "hot", "backends": {"dram": 1}, "offload_to": ["ssd"],
     "offload_trigger": "on_evict", "high_watermark": 0.95, "low_watermark": 0.9},
    {"name": "cold", "backends": {"ssd": 1},
     "high_watermark": 0.95, "low_watermark": 0.9}
  ]
}
```

Use fresh (empty) SSD directories for every run.

### Engine environment

```bash
VLLM_KV_CACHE_LAYOUT=BLHNC      # block-outer KV layout, lets the coalescing make 1 range per key
UMBP_COALESCE_RANGES=1          # default on; 0 = one range per layer
VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1
DEBUG_HIP_DYNAMIC_QUEUES=0 DEBUG_HIP_IGNORE_STREAM_PRIORITY=0
PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_HTTP_TIMEOUT_KEEP_ALIVE=900
```

### Engine command

```bash
vllm serve MiniMax-M3.1-Flash-Quark-MXFP4 --port 8100 --served-model-name m \
  --tensor-parallel-size 4 --gpu-memory-utilization 0.88 \
  --language-model-only --trust-remote-code \
  --reasoning-parser minimax_m3 --tool-call-parser minimax_m3 --enable-auto-tool-choice \
  --block-size 128 --kv-cache-dtype nvfp4 \
  --attention-config '{"indexer_kv_dtype":"nvfp4","indexer_decode_cp":true}' \
  --moe-backend aiter --disable-hybrid-kv-cache-manager --enable-prefix-caching \
  --max-model-len 1048576 --max-num-batched-tokens 32768 \
  --compilation-config '{"max_cudagraph_capture_size":2048}' \
  --renderer-num-workers 8 --enable-prompt-tokens-details --disable-uvicorn-access-log \
  --speculative-config '{"method":"dspark","num_speculative_tokens":3,"attention_backend":"TRITON_ATTN","kv_cache_dtype":"fp8","draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":2.88}' \
  --max-num-seqs 192 --enable-batch-sharded-sampling \
  --enable-dbo --dbo-prefill-token-threshold 16384 --dbo-decode-token-threshold 32768 \
  --kv-transfer-config '{"kv_connector":"UMBPStoreConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"mode":"standalone","endpoint":"unix:///tmp/umbp/standalone.grpc.sock","lazy_offload":true,"lookup_async":true,"load_async":true,"touch_gpu_hits":true,"prefetch_on_enqueue":true}}'
```

UMBP options used:

| option | effect |
|---|---|
| `lazy_offload` | store reusable blocks picked from the GPU free queue instead of eagerly after every forward step (#61797) |
| `lookup_async` | pool lookup off the scheduler thread; the request waits for it (upstream, default false) |
| `load_async` | load in the background while the request waits (upstream, default true) |
| `touch_gpu_hits` | BatchTouch the pool keys of GPU prefix hits so the pool keeps them hot |
| `prefetch_on_enqueue` | BatchPrefetch a queued request's keys so SSD objects are staged in DRAM before its lookup / load |

### Benchmark

```bash
agentx profile --url http://127.0.0.1:8100 --model m \
  --tokenizer MiniMax-M3.1-Flash-Quark-MXFP4 --tokenizer-trust-remote-code \
  --concurrency 96 --benchmark-duration 3600 \
  --server-metrics http://127.0.0.1:8100/metrics \
  --public-dataset semianalysis_cc_traces_weka_062126
```

## One-shot launch script

`docs/run_umbp_m31_r3b.sh` does all three steps (policy JSON, UMBP pool, vllm serve):

```bash
MODEL=/path/to/MiniMax-M3.1-Flash-Quark-MXFP4 SSD_DIR=/path/on/xfs bash docs/run_umbp_m31_r3b.sh
```

Set `BENCH=1` to reproduce the InferenceX AgentX numbers (fixed synthetic acceptance 2.88). Other knobs (GPUS, PORT, MAX_NUM_SEQS, GPU_MEM, DRAM/SSD sizes, shards, staging, segment) are listed at the top of the script.
