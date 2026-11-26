#!/usr/bin/env bash
set -euo pipefail
role=${1:?expected prefill-worker, decode-worker, router, front or budget}
here=$(cd -- "$(dirname -- "$0")" && pwd)
python=${PYTHON:-python3}
: "${DECODE_HEAD:?set the first Decode host IPv4 address}"
case "$role" in
  budget)
    exec "$python" - "$DECODE_HEAD" "${DECODE_PORT:-30168}" <<'PY'
import json
import sys
from urllib.request import ProxyHandler, Request, build_opener

url = f"http://{sys.argv[1]}:{sys.argv[2]}/set_internal_state"
payload = json.dumps({"server_args": {"dspark_force_budget_frac": 0.50}}).encode()
req = Request(url, payload, {"Content-Type": "application/json"})
with build_opener(ProxyHandler({})).open(req, timeout=60) as response:
    replies = json.load(response)
if not isinstance(replies, list) or len(replies) != 16 or not all(
    (item.get("updated") is True if isinstance(item, dict) else item is True)
    for item in replies
):
    raise SystemExit(f"Decode budget acknowledgement failed: {replies!r}")
print("All 16 Decode ranks acknowledged DSpark budget 0.50")
PY
    ;;
  router)
    exec "$python" -m sglang_router.launch_router --pd-disaggregation \
      --prefill "http://${PREFILL_A:?}:18272" 8998 --prefill "http://${PREFILL_B:?}:18272" 8998 \
      --decode "http://$DECODE_HEAD:18272" --host "$DECODE_HEAD" --port 18288 --prometheus-port 18289 \
      --policy round_robin --prefill-policy cache_aware --decode-policy round_robin \
      --cache-threshold 0.35 --balance-abs-threshold 6 --balance-rel-threshold 1.30 \
      --max-tree-size 67108864 --disable-circuit-breaker
    ;;
  prefill-worker|decode-worker)
    port=${PREFILL_PORT:-30000}
    if [[ $role == decode-worker ]]; then port=${DECODE_PORT:-30168}; fi
    exec "$python" "$here/ingress.py" worker --destination "http://${LOCAL_ENGINE_HOST:-127.0.0.1}:$port" \
      --bind "${ADAPTER_BIND:?set this worker IPv4 address}" --port 18272 --workers 4 \
      --allowed-peer "$DECODE_HEAD" --allowed-peer 127.0.0.1 --key-file "${WIRE_KEY_FILE:?}"
    ;;
  front)
    IFS=',' read -r -a clients <<< "${CLIENT_IPS:?set allowed client IPv4 addresses separated by commas}"
    peers=()
    for client in "${clients[@]}"; do peers+=(--allowed-peer "$client"); done
    exec "$python" "$here/ingress.py" front --destination "http://$DECODE_HEAD:18288" \
      --bind "${FRONT_BIND:?}" --port 28368 --workers 16 "${peers[@]}" \
      --tokenizer-path "${MODEL_PATH:?}/tokenizer.json" --key-file "${WIRE_KEY_FILE:?}"
    ;;
  *) echo "Unknown role: $role" >&2; exit 2 ;;
esac
