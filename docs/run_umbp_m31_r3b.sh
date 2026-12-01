#!/bin/bash
# MiniMax-M3.1 single-node TP4 with UMBP: DRAM 64 GB + SSD 2 TB ("r3b": c96 119.6k tok/s/GPU on MI355X).
# Needs vLLM + MoRI from the branches umbp-m31-ssd-r3b (ChengYM5685/vllm, ChengYM5685/mori).
# Run inside the serving container. Steps: 1) policy JSON  2) UMBP pool (background, wait until listening)  3) vllm serve.
#
# Usage:  MODEL=/path/to/MiniMax-M3.1-Flash-Quark-MXFP4 SSD_DIR=/path/on/xfs bash run_umbp_m31_r3b.sh
# Optional env (defaults in brackets):
#   GPUS [0,1,2,3]  PORT [8100]  MAX_NUM_SEQS [192 = 2 x concurrency 96]  GPU_MEM [0.88]
#   DRAM_BYTES [64000000000]  SSD_BYTES [2000000000000]  SSD_SHARDS [8]  STAGING_SLOTS [1048576 = 64 GiB of 64 KiB]
#   SEGMENT_BYTES [67108864 = 64 MiB]  BENCH [0; 1 = fixed synthetic acceptance 2.88 as in the InferenceX AgentX runs]
set -euo pipefail
: "${MODEL:?set MODEL}"; : "${SSD_DIR:?set SSD_DIR (empty dir on one XFS disk, ~SSD_BYTES free)}"
GPUS=${GPUS:-0,1,2,3}; PORT=${PORT:-8100}; MAX_NUM_SEQS=${MAX_NUM_SEQS:-192}; GPU_MEM=${GPU_MEM:-0.88}
DRAM_BYTES=${DRAM_BYTES:-64000000000}; SSD_BYTES=${SSD_BYTES:-2000000000000}; SSD_SHARDS=${SSD_SHARDS:-8}
STAGING_SLOTS=${STAGING_SLOTS:-1048576}; SEGMENT_BYTES=${SEGMENT_BYTES:-67108864}; BENCH=${BENCH:-0}
EP=unix:///tmp/umbp/standalone.grpc.sock; POLICY=/tmp/umbp-policy.json; POOL_LOG=${POOL_LOG:-/tmp/umbp-pool.log}

# 1) policy: DRAM hot tier -> SSD cold tier; several dirs on one disk = several SSD write rings (ShardedSsdTier)
paths=$(for i in $(seq 0 $((SSD_SHARDS-1))); do mkdir -p "$SSD_DIR/s$i"; printf '%s/s%d,' "$SSD_DIR" "$i"; done); paths=${paths%,}
cat > $POLICY <<EOF
{"backends":{
  "dram":{"type":"dram","capacity":"${DRAM_BYTES}B"},
  "ssd":{"type":"ssd","capacity":"${SSD_BYTES}B","staging_slots":${STAGING_SLOTS},"path":"$paths"}},
 "tiers":[
  {"name":"hot","backends":{"dram":1},"offload_to":["ssd"],"offload_trigger":"on_evict","high_watermark":0.95,"low_watermark":0.9},
  {"name":"cold","backends":{"ssd":1},"high_watermark":0.95,"low_watermark":0.9}]}
EOF

# 2) UMBP standalone pool
export ROCR_VISIBLE_DEVICES=$GPUS
P=$(python3 -c 'import mori,os;print(os.path.dirname(mori.__file__))')
mkdir -p /tmp/umbp
env UMBP_STANDALONE_ADDRESS=$EP UMBP_DRAM_CAPACITY=$DRAM_BYTES UMBP_DRAM_USE_HUGEPAGES=0 UMBP_SSD_ENABLED=0 \
    UMBP_BACKEND_POLICY=$POLICY UMBP_SSD_SEGMENT_SIZE=$SEGMENT_BYTES \
    UMBP_EMBEDDED_DRAM_PAGE_SIZE=65536 UMBP_DISTRIBUTED_DRAM_PAGE_SIZE=65536 \
    UMBP_SSD_DURABILITY=relaxed UMBP_SSD_DIRECT_IO=1 UMBP_SSD_VERIFY_CRC=1 \
    UMBP_DISTRIBUTED_CACHE_REMOTE_FETCHES=0 UMBP_DISTRIBUTED_RANGED_LOCALITY_PREFETCH=0 \
    LD_LIBRARY_PATH=$P:${LD_LIBRARY_PATH:-} \
    $P/umbp_standalone_server $EP > $POOL_LOG 2>&1 &
pool=$!
for i in $(seq 600); do
  grep -q '\[StandaloneServer\] listening' $POOL_LOG 2>/dev/null && break
  kill -0 $pool 2>/dev/null || { echo "UMBP pool died, see $POOL_LOG"; tail -n 20 $POOL_LOG; exit 1; }
  sleep 1
done
grep -q '\[StandaloneServer\] listening' $POOL_LOG || { echo "UMBP pool not listening after 600 s"; kill $pool; exit 1; }
echo "UMBP pool listening (pid $pool, log $POOL_LOG)"

# 3) vLLM (official M3.1 recipe flags; changed: --gpu-memory-utilization, --kv-transfer-config, VLLM_KV_CACHE_LAYOUT)
export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0 \
       VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
       DEBUG_HIP_DYNAMIC_QUEUES=0 DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 PYTHONHASHSEED=0 \
       VLLM_KV_CACHE_LAYOUT=BLHNC UMBP_COALESCE_RANGES=1
SPEC='{"method":"dspark","num_speculative_tokens":3,"attention_backend":"TRITON_ATTN","kv_cache_dtype":"fp8"}'
[ "$BENCH" = 1 ] && SPEC='{"method":"dspark","num_speculative_tokens":3,"attention_backend":"TRITON_ATTN","kv_cache_dtype":"fp8","draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":2.88}'
KVT='{"kv_connector":"UMBPStoreConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"mode":"standalone","endpoint":"'$EP'","lazy_offload":true,"lookup_async":true,"load_async":true,"touch_gpu_hits":true,"prefetch_on_enqueue":true}}'
exec vllm serve "$MODEL" --host 0.0.0.0 --port $PORT --served-model-name m \
  --tensor-parallel-size 4 --gpu-memory-utilization $GPU_MEM \
  --language-model-only --trust-remote-code \
  --reasoning-parser minimax_m3 --tool-call-parser minimax_m3 --enable-auto-tool-choice \
  --block-size 128 --kv-cache-dtype nvfp4 \
  --attention-config '{"indexer_kv_dtype":"nvfp4","indexer_decode_cp":true}' \
  --moe-backend aiter --disable-hybrid-kv-cache-manager --enable-prefix-caching \
  --max-model-len 1048576 --max-num-batched-tokens 32768 \
  --compilation-config '{"max_cudagraph_capture_size":2048}' \
  --renderer-num-workers 8 --enable-prompt-tokens-details --disable-uvicorn-access-log \
  --speculative-config "$SPEC" \
  --max-num-seqs $MAX_NUM_SEQS --enable-batch-sharded-sampling \
  --enable-dbo --dbo-prefill-token-threshold 16384 --dbo-decode-token-threshold 32768 \
  --kv-transfer-config "$KVT"
