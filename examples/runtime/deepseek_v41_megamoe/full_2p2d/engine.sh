#!/usr/bin/env bash
set -euo pipefail
role=${1:?usage: engine.sh prefill | decode NODE_RANK}
shift
here=$(cd -- "$(dirname -- "$0")" && pwd)
: "${MODEL_PATH:?set the DeepSeek-V4.1-Flash checkpoint directory}"
: "${SGLANG_FULL_ROOT:?set the legacy FULL generation directory}"
: "${SGLANG_FULL_PACK_ROOT:?set the packed FULL generation directory}"
: "${SGLANG_FULL_MOUNT:?set the canonical 3FS mount}"
: "${SGLANG_FULL_READ_MOUNTS:?set the colon-separated 3FS client mounts}"
: "${SGLANG_FULL_META_URL:?set the FULL metadata service URL}"
: "${SGLANG_FULL_META_KEY_FILE:?set the FULL client key file}"
: "${SGLANG_SWA_HOST_LAYOUT:?set the provisioned model layout identifier}"
# The H20 serving image uses the CUDA compatibility driver with its CUDA 13 wheel.
if [[ -d /usr/local/cuda/compat ]]; then
    export LD_LIBRARY_PATH="/usr/local/cuda/compat:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
devices=${RDMA_DEVICES:-mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8}
export SGLANG_PLUGINS="${SGLANG_PLUGINS:-iaas_kernels}"
export IAAS_KERNELS_SM90_FP4_USE_RS=1 SGLANG_DSV4_FP4_EXPERTS=1
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared
export SGLANG_DSV41_ENGRAM_HOST_TABLE_PIN=1 SGLANG_ENABLE_DSV41_ENGRAM_EMBED_PREFETCH=1
export SGLANG_DSV41_MEGAMOE_REDUCE_SCATTER=0 SGLANG_YOCO_PREFILL_KEEP=135 SGLANG_YOCO_ROLE="$role"
export SGLANG_OPT_DSV41_SM90_PREFIX_LOGITS=1 SGLANG_OPT_DSV41_SM90_WO_A=1
export SGLANG_OPT_DSV41_SM90_GROUPED_INDEXER=1 SGLANG_OPT_DSV41_SM90_LENGTH_AWARE_INDEXER=1
export SGLANG_OPT_DSV41_SM90_COMPACT_CANDIDATES=1 SGLANG_OPT_DSV41_SM90_FUSED_MHC=1
export MC_SLICE_SIZE=262144 MC_NUM_QP_PER_EP=2 MC_WORKERS_PER_CTX=2
export GLOO_SOCKET_IFNAME="${CONTROL_INTERFACE:-eth0}" NCCL_SOCKET_IFNAME="${CONTROL_INTERFACE:-eth0}"
export NCCL_IB_HCA="$devices" NCCL_IB_GID_INDEX="${RDMA_GID_INDEX:-3}"
export SGLANG_SWA_HOST_URL="${SGLANG_SWA_HOST_URL:-http://127.0.0.1:19765}"
export SGLANG_FULL_GROUP_READY=1 SGLANG_FULL_WRITE_BATCH=8
unset SGLANG_DECODE_BORROW_DIR SGLANG_SIMULATE_ACC_LEN SGLANG_H20_EP16_REPLICAS SGLANG_H20_PREFILL_R8_LAYOUT
export SGLANG_DSPARK_HISTORY_PROPOSALS=0
common=(--trust-remote-code --model-path "$MODEL_PATH" --served-model-name DeepSeek-V4.1-Flash
    --host "${ENGINE_BIND:-0.0.0.0}" --disaggregation-mode "$role" --disaggregation-transfer-backend mooncake
    --disaggregation-bootstrap-port 8998 --disaggregation-ib-device "$devices"
    --pp-size 1 --attn-cp-size 1 --enable-dp-attention --enable-dp-lm-head
    --attention-backend dsv4 --moe-runner-backend deep_gemm --moe-a2a-backend megamoe
    --speculative-moe-runner-backend deep_gemm --speculative-moe-a2a-backend megamoe
    --disable-shared-experts-fusion --moe-dense-tp-size 1 --fp8-gemm-backend humming
    --speculative-algorithm DSPARK --speculative-dspark-block-size 6 --page-size 256
    --kv-cache-dtype fp8_e4m3 --enable-metrics --enable-cache-report --tokenizer-worker-num 8
    --reasoning-parser auto --tool-call-parser auto --cuda-graph-backend-prefill disabled
    --enable-decoder-swa-bounded-replay)
case "$role" in
  prefill)
    export SGLANG_H20_PREFILL_R8_LAYOUT="$here/prefill-r8.json"
    export SGLANG_LPLB_BLOCK_SIZE=64 SGLANG_LPLB_BLOCK_PLANNER_VARIANT=warp SGLANG_LPLB_BLOCK_FAST=1 WAN22_PLAN_LOOP=1
    export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_FULL_H2D=rn SGLANG_OPT_DSV41_SM90_PREFILL_INDEXER=1
    export SGLANG_PREFILL_ROUTE_POLICY="${SGLANG_PREFILL_ROUTE_POLICY:-$here/prefill-policy}"
    export SGLANG_PREFILL_CALIBRATION="$here/../full_1p2d/prefill_h20.json"
    export SGLANG_H20_DP_PREFILL_BUDGET_MS="${SGLANG_H20_DP_PREFILL_BUDGET_MS:-500}"
    export SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8192
    storage='{"backend_name":"full256","module_path":"sglang.srt.mem_cache.storage.hf3fs.full_slot_reader","class_name":"FullPageReader","interface_v1":1,"prefetch_threshold":256}'
    opts=(--tp-size 8 --dp-size 8 --ep-size 8 --port "${PREFILL_PORT:-30000}" --mem-fraction-static 0.85
        --max-running-requests 256 --chunked-prefill-size 8192 --max-prefill-tokens 16384
        --disable-overlap-schedule --load-balance-method prefill_work --enable-encoder-swa-bounded-replay
        --enable-hierarchical-cache --hicache-host-memory-mode buffer_only --hicache-ratio 0.25
        --hicache-mem-layout page_first --hicache-io-backend kernel --hicache-storage-backend dynamic
        --hicache-storage-backend-extra-config "$storage" --hicache-storage-prefetch-policy wait_complete)
    ;;
  decode)
    rank=${1:?pass 0 on the first Decode node or 1 on the second}; shift
    [[ $rank == 0 || $rank == 1 ]] || { echo "Decode node rank must be 0 or 1" >&2; exit 2; }
    extra=${DECODE_REPLICAS:-3}
    [[ $extra =~ ^[123]$ ]] || { echo "DECODE_REPLICAS must be 1, 2 or 3" >&2; exit 2; }
    source "${IAAS_RDMA_PROFILE:-/opt/sglang/share/iaas-kernels/rdma-fp4.env}"
    export NVSHMEM_IBGDA_NUM_RC_PER_PE=$((25 + extra)) NVSHMEM_IB_GID_INDEX="$NCCL_IB_GID_INDEX"
    export NVSHMEM_ENABLE_NIC_PE_MAPPING=1
    IFS=',' read -r -a hcas <<< "$devices"
    [[ ${#hcas[@]} == 8 ]] || { echo "Set RDMA_DEVICES to eight local GPU-facing HCAs in rank order" >&2; exit 2; }
    printf -v mapping '%s:1:1,' "${hcas[@]}"
    export NVSHMEM_HCA_PE_MAPPING="${mapping%,}"
    export SGLANG_H20_EP16_REPLICAS="$extra" SGLANG_H20_EP16_LAYOUT="$here/decode-r$extra.json"
    export SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=256 SGLANG_DSPARK_HISTORY_PROPOSALS=1
    export SGLANG_DUALPATH_CONTROL="$here/decode-policy" SGLANG_ATTENTION_CALIBRATION="$here/attention-calibration.json"
    export SGLANG_RAGGED_VERIFY_MODE=compact SGLANG_DSV41_DECODE_FULL_REUSE=1 SGLANG_FULL_ASYNC=rdma SGLANG_FULL_QUEUE_PAGES=8192
    opts=(--tp-size 16 --dp-size 16 --ep-size 16 --nnodes 2 --node-rank "$rank"
        --dist-init-addr "${DECODE_HEAD:?set the first Decode host address}:30178" --megamoe-transport rdma
        --port "${DECODE_PORT:-30168}" --mem-fraction-static 0.80 --max-running-requests 512
        --cuda-graph-max-bs-decode 32 --load-balance-method decode_dualpath
        --disaggregation-decode-enable-radix-cache --speculative-dspark-align-verify-tokens-to-graph-tier
        --speculative-dspark-sps-table-path "$here/../dspark_sps_b6_16k_h20.json"
        --json-model-override-args '{"vision_n_layers":0}')
    ;;
  *) echo "Expected prefill or decode" >&2; exit 2 ;;
esac
exec "${PYTHON:-python3}" -m sglang.launch_server "${common[@]}" "${opts[@]}" "$@"
