#!/usr/bin/env bash
# Supply the model, SM90 plugin, Mooncake device list and listening addresses as normal SGLang arguments.
set -euo pipefail
role=${1:?expected prefill or decode}
shift
example_dir=$(cd -- "$(dirname -- "$0")" && pwd)
: "${SGLANG_FULL_ROOT:?set the five-file generation directory}"
: "${SGLANG_FULL_PACK_ROOT:?set the packed generation directory}"
: "${SGLANG_FULL_READ_MOUNTS:?set colon-separated 3FS client mountpoints}"
: "${SGLANG_FULL_META_URL:?set the shared FULL directory URL}"
: "${SGLANG_FULL_META_KEY_FILE:?set the shared FULL directory key file}"
: "${SGLANG_SWA_HOST_LAYOUT:?set the model and layout identifier used during provision}"
export SGLANG_YOCO_PREFILL_KEEP=133 SGLANG_YOCO_ROLE="$role"
export SGLANG_SWA_HOST_URL="${SGLANG_SWA_HOST_URL:-http://127.0.0.1:19765}"
export SGLANG_FULL_GROUP_READY=1 SGLANG_FULL_WRITE_BATCH=8
common=(--disaggregation-mode "$role" --disaggregation-transfer-backend mooncake
        --tp-size 8 --dp-size 8 --ep-size 8 --enable-dp-attention --enable-dp-lm-head
        --page-size 256 --kv-cache-dtype fp8_e4m3 --speculative-algorithm DSPARK
        --speculative-dspark-block-size 4 --moe-a2a-backend megamoe
        --cuda-graph-backend-prefill disabled --enable-decoder-swa-bounded-replay --enable-cache-report)
case "$role" in
  prefill)
    : "${SGLANG_PREFILL_ROUTE_POLICY:?set the Prefill policy file path}"
    export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_FULL_H2D=rn
    export SGLANG_PREFILL_CALIBRATION="${SGLANG_PREFILL_CALIBRATION:-$example_dir/prefill_h20.json}"
    export SGLANG_H20_DP_PREFILL_BUDGET_MS="${SGLANG_H20_DP_PREFILL_BUDGET_MS:-500}"
    storage='{"backend_name":"full256","module_path":"sglang.srt.mem_cache.storage.hf3fs.full_slot_reader","class_name":"FullPageReader","interface_v1":1,"prefetch_threshold":256}'
    opts=(--load-balance-method prefill_work --enable-encoder-swa-bounded-replay --chunked-prefill-size 8192
          --enable-hierarchical-cache --hicache-host-memory-mode buffer_only --hicache-ratio 0.25
          --hicache-mem-layout page_first --hicache-io-backend kernel --hicache-storage-backend dynamic
          --hicache-storage-backend-extra-config "$storage" --hicache-storage-prefetch-policy wait_complete)
    ;;
  decode)
    : "${SGLANG_DUALPATH_CONTROL:?set the Decode policy file path}"
    export SGLANG_RAGGED_VERIFY_MODE=compact SGLANG_FULL_ASYNC=rdma SGLANG_FULL_QUEUE_PAGES=8192
    export SGLANG_OPT_DSV41_SM90_GROUPED_INDEXER=1 SGLANG_OPT_DSV41_SM90_LENGTH_AWARE_INDEXER=1
    export SGLANG_OPT_DSV41_SM90_COMPACT_CANDIDATES=1
    opts=(--load-balance-method decode_dualpath --speculative-dspark-align-verify-tokens-to-graph-tier
          --speculative-dspark-sps-table-path "$example_dir/dspark_sps_b4_h20.json")
    if [[ -n "${SGLANG_DECODE_BORROW_DIR:-}" ]]; then
      export SGLANG_DSV41_DECODE_FULL_REUSE=1 SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8192
      opts+=(--disaggregation-decode-enable-radix-cache --enable-encoder-swa-bounded-replay
             --chunked-prefill-size 65536 --max-running-requests 256)
    else
      opts+=(--max-running-requests 120)
    fi
    ;;
  *) echo 'Expected prefill or decode' >&2; exit 2 ;;
esac
exec python3 -m sglang.launch_server "${common[@]}" "${opts[@]}" "$@"
