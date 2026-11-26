# H20 2P2D with DeepSeek-V4.1-Flash and shared FULL KV

Two independent eight-GPU Prefill groups serve one sixteen-GPU Decode group.
The C288 configuration uses FP8 KV, FP4 routed experts, DSpark B6, a 135-token
SWA transfer window, and native target verification. Decode retains its local
FULL prefix cache and writes FULL pages to 3FS. Both Prefill groups read the
same FULL generations. The two Decode hosts must launch the same revision,
replica count, seed and checkpoint.

| Host in the reference run | Engine | Other processes |
|---|---|---|
| COMM5 | Prefill DP8/EP8 | Prefill worker adapter |
| COMM154 | Prefill DP8/EP8 | Prefill worker adapter |
| COMM6 | Decode DP16/EP16, node 0 | Decode worker adapter and P/D router |
| COMM84 | Decode DP16/EP16, node 1 | Recipe front end |

## Environment

Use the [SM90 model environment](../README.md) with the iaas-kernels revision
in this checkout's Docker lock, the SGLang Rust HTTP router, the same checkpoint
on all four hosts and eight H20s per host. The pinned provider supplies the
FP4 RS and RDMA implementation. Each Decode node needs its matching
`rdma-fp4.env`, NVSHMEM device archive, CUDA toolkit and eight GPU-facing RDMA
interfaces. The process needs sufficient locked memory for host Engram tables
and RNIC transfers. The example targets the model's 384 target and 128 draft
routed experts.

Use the [FULL and SWA setup](../full_1p2d/README.md#install-and-initialize-the-full-store)
to build the two native client modules, provision a fresh namespace if needed,
and start the FULL metadata service, Mooncake store master and local SWA agents.
The reference storage layout has four storage nodes, twelve disks and 36
single-replica chains. Compatible existing generations can be opened with their
original directory and model-layout identifier. All four clients must resolve
the same FULL roots. The read-mount list contains distinct local mounts of that
filesystem. Install `deepseek-recipe==0.2.0` in the front-end environment.

Run the following in the repository root in each process environment. Replace
the example paths with the provisioned paths. The host variables for the
adapters are IPv4 addresses. Supply the same private wire key file on the front
and the three adapters. In a private directory, generate it with `(umask 077 && openssl rand 32 > wire.key)`
and distribute it privately. The FULL metadata key is the one used
by the metadata service.

```bash
export RECIPE="$PWD/examples/runtime/deepseek_v41_megamoe/full_2p2d"
export MODEL_PATH=/models/DeepSeek-V4.1-Flash
export PREFILL_A="$(getent ahostsv4 COMM5 | awk 'NR==1 {print $1}')"
export PREFILL_B="$(getent ahostsv4 COMM154 | awk 'NR==1 {print $1}')"
export DECODE_HEAD="$(getent ahostsv4 COMM6 | awk 'NR==1 {print $1}')"
export FRONT_BIND="$(getent ahostsv4 COMM84 | awk 'NR==1 {print $1}')"
export CLIENT_IPS="$PREFILL_A,127.0.0.1"  # change to the replay client's source IP
export WIRE_KEY_FILE=/private/sglang/wire.key
export SGLANG_FULL_META_KEY_FILE=/private/sglang/full-meta.key
export SGLANG_FULL_META_URL="http://$PREFILL_A:19876"
export SGLANG_FULL_MOUNT=/mnt/3fs
export SGLANG_FULL_ROOT=/mnt/3fs/model-kv/legacy
export SGLANG_FULL_PACK_ROOT=/mnt/3fs/model-kv/packed
export SGLANG_FULL_READ_MOUNTS=/mnt/3fs:/mnt/3fs-r1:/mnt/3fs-r2:/mnt/3fs-r3
export SGLANG_SWA_HOST_LAYOUT=your-provisioned-model-layout
export SGLANG_SWA_HOST_URL=http://127.0.0.1:19765
```

`RDMA_DEVICES` defaults to `mlx5_1,...,mlx5_8` in local GPU order.
`RDMA_GID_INDEX` defaults to 3 and `CONTROL_INTERFACE` to `eth0`. Set them
per host for the actual fabric. `PYTHON` can point at the serving interpreter.
The engines use the H20 calibration and SPS tables shipped in this checkout.

## Start the services

Run each line on its indicated host as a separate foreground process under
your process manager. Start both Decode ranks together. Wait for each native
HTTP engine to become healthy, apply the budget on the Decode head, then start
the adapters, router and front. Budget acknowledgement must cover all 16 ranks.
Reapply it after each Decode restart.

```bash
# COMM5 and COMM154, once on each
"$RECIPE/engine.sh" prefill

# COMM6
"$RECIPE/engine.sh" decode 0
# COMM84
"$RECIPE/engine.sh" decode 1

# COMM6, after the Decode group is ready
"$RECIPE/routing.sh" budget

# COMM5
ADAPTER_BIND="$PREFILL_A" "$RECIPE/routing.sh" prefill-worker
# COMM154
ADAPTER_BIND="$PREFILL_B" "$RECIPE/routing.sh" prefill-worker
# COMM6, two processes
ADAPTER_BIND="$DECODE_HEAD" "$RECIPE/routing.sh" decode-worker
"$RECIPE/routing.sh" router
# COMM84
"$RECIPE/routing.sh" front
```

The front listens on port 28368. It encodes supported requests with Recipe
and signs the token bytes so the router can match actual prefixes across
the two Prefill groups. A worker validates the signature before forwarding
the IDs to its local engine. The router has two physical Prefill destinations
and one logical Decode destination. The Decode controller places requests
across its 16 ranks using the supplied attention-cost calibration.

## Check the deployment

From an allowed replay client, check the three registered destinations and
send a deterministic, streaming model request. On the individual engine
endpoints, `/get_server_info` reports `attn_dp_size`, `ep_size`,
`speculative_dspark_block_size` and `speculative_num_draft_tokens`.
Expected values are 8/8 on each Prefill, 16/16 on Decode and 6/7 for DSpark.
The Decode logs report each rank's loaded physical slots. At R3 the 40 target
layers have 27 slots per rank and the three draft layers have 11.

```bash
curl -fsS "http://$FRONT_BIND:28368/workers"
curl -fsS -N "http://$FRONT_BIND:28368/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash","prompt":"The capital of France is","temperature":0,"max_tokens":12,"stream":true}'
```

The Prefill planner and IPC migration code are adapted from
[SGLang PR 863 at 31157e12aa](https://github.com/bytedance-iaas/sglang/pull/863/commits/31157e12aafb109cdfe78fce8949888a94212dc2).
The Decode layout policy uses [DeepInfer revision 774ce244](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/eplb/policy.py).

Both Prefill groups load the checked-in R8 layout. K1 migration applies to
layers 0–19. Decode defaults to the checked-in R3 seed and updates expert
placement every 10,000 steps using the preceding 1,000 steps. Set
`DECODE_REPLICAS=1` or `2` on **both** Decode nodes to select the matching
seed. The B6 history proposals and 0.50 native verification budget reproduce
the measured setting. The launchers disable Decode assistance for Prefill.

For the C288 comparison, use the same Open-SWE source sessions, request lengths,
cache warm-up and arrival driver. Replay 288 lanes for 600 seconds. Score
requests completed in seconds [120, 480) and divide their token counts by 360.
The reference deployment measured 19,704 output tokens/s, mean TTFT 2.211 s
and mean TPOT 9.759 ms. These are historical comparison values.
