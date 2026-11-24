# H20 disaggregated serving with shared FULL pages and SWA snapshots

This example uses one eight-GPU Prefill group and two independent eight-GPU Decode groups for DeepSeek-V4.1. Each group runs TP8, EP8 and eight attention DP ranks. All three use the same weights, model layout identifier and FULL directory. Each Decode group owns its own load reservations and optional Prefill admission database.

## Install and initialize the FULL store

Install the serving environment and MegaMoE plugin described in the [model recipe](../README.md). Build the 3FS batch binding from the matching [3FS feature branch](https://github.com/qiushixiaoyu/3FS/tree/feature_sglang_3fs/src/lib/py/batch). Install its header into the same SDK prefix as the deployed 3FS client. The SDK must provide `include/hf3fs_batch.h`, `include/hf3fs_usrbio.h` and `lib/libhf3fs_api_shared.so`. From the SGLang checkout, build the packed codec for the Python interpreter used by the engines.

```sh
cmake -S python/sglang/srt/mem_cache/storage/hf3fs/native -B build/full-pack \
  -DHF3FS_API_ROOT="$HF3FS_API_ROOT" -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)" \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build/full-pack -j
export PYTHONPATH="$PWD/build/full-pack:$BATCH_BUILD_DIR${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'import hf3fs_py_batch, hf3fs_full_pack'
```

Choose a new namespace under the canonical 3FS mount and a new local durable state directory on the metadata owner. Size `PAGE_COUNT` against the storage budget and replication factor. Each 1 MiB chunk holds up to two 412 KiB records, each representing 256 tokens. Set `SGLANG_SWA_HOST_LAYOUT` to a stable identifier for the model weights and KV layout.

```sh
python3 -m sglang.srt.mem_cache.storage.hf3fs.full_provision \
  --root "$FULL_NAMESPACE" --state "$SGLANG_FULL_META_STATE_DIR" \
  --pages "$PAGE_COUNT" --model-layout "$SGLANG_SWA_HOST_LAYOUT"
export SGLANG_FULL_ROOT="$FULL_NAMESPACE/legacy"
export SGLANG_FULL_PACK_ROOT="$FULL_NAMESPACE/packed"
```

On the metadata owner, set `SGLANG_FULL_META_KEY_FILE` to a private file with a shared random secret of at least 32 characters. Start one directory process with `FULL_META_BIND` set to its private service address. Give the clients the same key and `SGLANG_FULL_META_URL` pointing to that address on port 19876. On each engine host, set `SGLANG_FULL_MOUNT` to the canonical mount and `SGLANG_FULL_READ_MOUNTS` to a colon-separated list of distinct local mounts of the same filesystem and generations.

```sh
python3 -m sglang.srt.mem_cache.storage.hf3fs.full_metadata_server
```

For an existing deployment with a compatible SQLite directory, reopen its database and original manifests together. For an offline import from the two versioned FDB generations, drain the source writers, readers and collectors, set both generation roots and `SGLANG_FULL_FDB_CLUSTER`, then run `python3 -m sglang.srt.mem_cache.storage.hf3fs.full_import_fdb "$SGLANG_FULL_META_STATE_DIR/directory.sqlite"`. The importer checks the generation manifests, source lease state, watermark and row digests before publishing a new database file. Keep the old clients stopped and run `python3 -m sglang.srt.mem_cache.storage.hf3fs.full_fence_fdb "$SGLANG_FULL_META_STATE_DIR/directory.sqlite"` to fence both FDB allocator manifests before starting the new service.

FULL entries expire 72 hours after publication in a fresh namespace. Reads acquire a slot lease, and a successful lookup leaves the deadline unchanged. Readers holding an expired publication can complete while new lookups miss or acquire a newer publication. After an unexpected directory restart, prior slots that might still have readers stay fenced. Once **all** old native I/O and P/D clients have drained and the metadata process has stopped, run `python3 -m sglang.srt.mem_cache.storage.hf3fs.full_resume_reuse "$SGLANG_FULL_META_STATE_DIR/directory.sqlite" --confirmed-all-old-io-drained` and restart the directory. Outstanding write reservations stay fenced.

## Start SWA agents and the engines

Start a Mooncake store master on the designated directory node. Configure each agent with the same `SGLANG_SWA_NODES` JSON map of node names to distinct IPv4 addresses, `SGLANG_SWA_DIRECTORY_NODE`, `SGLANG_SWA_MASTER` as host:port, and `SGLANG_SWA_KEY_FILE` with the shared agent key. Set `SGLANG_SWA_RDMA_DEVICES` to the host's comma-separated HCA list and `SGLANG_SWA_STATE_DIR` to a durable directory local to each agent. The master defaults to port 19761. Start the directory owner's agent first.

```sh
python3 -m sglang.srt.mem_cache.storage.swa_pool.service "$NODE_NAME"
```

Engines reach their local agent at `http://127.0.0.1:19765`. A published snapshot lives for 180 seconds. A reader pins one immutable generation and releases it after transfer. A cache miss uses the bounded SWA replay path.

Run `engine.sh prefill` once and `engine.sh decode` on each Decode host. Append your engine's model path, draft model path, plugin and graph settings, Mooncake interfaces, bootstrap port and listen address as normal SGLang arguments. The launcher sets the role-specific FULL backend, B4 replay width and Dispatch policy. The supplied SPS and cost coefficients were fitted for H20. For Prefill set `SGLANG_PREFILL_ROUTE_POLICY` to a local file containing `affinity` or `tail_peak`. On Decode set `SGLANG_DUALPATH_CONTROL` to a local file containing `dualpath`. The H2D path expects a registered P/D GPU region and a local RDMA interface per GPU, by default `mlx5_1` through `mlx5_8`.

## Route one Prefill group to two Decode groups

```sh
python3 -m sglang_router.launch_router --pd-disaggregation \
  --prefill "$PREFILL_URL" "$BOOTSTRAP_PORT" \
  --decode "$DECODE1_URL" --decode "$DECODE2_URL" \
  --host "$ROUTER_BIND" --port 8080 --policy round_robin
```

For optional local Prefill on Decode, set `SGLANG_DECODE_BORROW_DIR` on each Decode host to a short, host-local control directory shared by that engine and its gateway. Use a fresh directory when starting a new group. Set `SGLANG_BORROW_PREFILL_URL`, `SGLANG_BORROW_DECODE_URL` and `BORROW_BASE_PD` to the Prefill endpoint, that host's Decode endpoint and the native router respectively. Give the gateways the same FULL configuration and `SGLANG_YOCO_PREFILL_KEEP=133` as the engines. Set `SGLANG_BORROW_ALLOWED_CLIENTS` to the front proxy's source IP and any other permitted clients, comma-separated. Start each gateway before its Decode engine so its local control schema exists.

```sh
mkdir -p -m 700 "$SGLANG_DECODE_BORROW_DIR"
printf '0.18\n' > "$SGLANG_DECODE_BORROW_DIR/duty"
python3 -m sglang.srt.managers.borrow_gateway --directory "$SGLANG_DECODE_BORROW_DIR" \
  --calibration "$EXAMPLE_DIR/borrow_h20.json" --host "$DECODE_BIND" --port 18086
```

The duty file supplies the fraction of eligible time available for borrowed groups. Zero closes admission. Eligible requests are gated on Prefill pressure, Decode load, worker-confirmed prefix coverage and the predicted eight-rank group time. A request accepted by a group completes on that Decode instance. Run the front proxy at the client-facing address to distribute requests across the two independent gateways.

```sh
python3 "$EXAMPLE_DIR/front.py" --host "$FRONT_BIND" --allow-client "$CLIENT_IP" \
  --assist-url "$GATEWAY1_URL" --assist-url "$GATEWAY2_URL"
```
