"""Physical expert-row placement and Block-LPLB at the FP4 RS provider boundary."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from sglang.srt.distributed.parallel_state import get_moe_ep_group

import os


def k1_for_layer(layer):
    return 0 <= layer < 20


metadata = None
layouts = None


def initialize(rank, device):
    global metadata, layouts
    if metadata is not None:
        return
    from sglang.srt.eplb.cpu_metadata_reuse import CpuMetadataMirror

    layouts = json.loads(Path(os.environ["SGLANG_H20_PREFILL_R8_LAYOUT"]).read_text())
    physical = torch.tensor(layouts, dtype=torch.int64)
    assert physical.shape == (40, 392)
    logical = torch.empty((40, 384, 9), dtype=torch.int64)
    valid = torch.empty((40, 384), dtype=torch.int64)
    for i, layer in enumerate(layouts):
        mirror = CpuMetadataMirror(physical[i], logical[i], rank, 8)
        _, _, valid[i] = mirror.update(layer)
    metadata = SimpleNamespace(
        ep_size=8,
        physical_to_logical_map_cpu=physical,
        physical_to_logical_map=physical.to(device),
        logical_to_all_physical_map_cpu=logical,
        logical_to_all_physical_map=logical.to(device),
        logical_to_all_physical_map_num_valid=valid.to(device),
    )


@torch.no_grad()
def _prepare(backend, layer):
    if backend.ready:
        return
    cfg = backend.config
    assert cfg.num_experts == 384 and cfg.num_local_experts == 48 and backend.fp4
    group = get_moe_ep_group().device_group
    rank = dist.get_rank(group)
    assert dist.get_world_size(group) == 8
    device = layer.w13_weight.device
    initialize(rank, device)
    layout = layouts[cfg.layer_id]
    source = [index % 48 for index in layout if index // 48 == rank]
    target = layout[rank * 49 : (rank + 1) * 49]
    dst = sorted(range(49), key=lambda slot: target[slot] // 48)
    send = [
        sum(expert // 48 == rank for expert in layout[d * 49 : (d + 1) * 49])
        for d in range(8)
    ]
    recv = [sum(expert // 48 == s for expert in target) for s in range(8)]
    src = torch.tensor(source, dtype=torch.int64, device=device)
    scatter = torch.tensor(dst, dtype=torch.int64, device=device)
    names = [
        "w13_weight",
        "w2_weight",
        "w13_" + backend.scale_suffix,
        "w2_" + backend.scale_suffix,
    ]
    for name in names:
        param = getattr(layer, name)
        raw = param.detach()
        assert raw.shape[0] == 48 and raw.is_contiguous()
        # Byte views also support UE8M0, for which PyTorch lacks some index kernels.
        rows = raw.view(torch.uint8).reshape(48, -1)
        tx = rows.index_select(0, src)
        received = rows.new_empty((49, rows.shape[1]))
        dist.all_to_all_single(received, tx, recv, send, group=group)
        expanded = rows.new_empty(received.shape)
        expanded.index_copy_(0, scatter, received)
        # Check every byte, including scale tensors. Compare each destination with its
        # original checkpoint row by returning data in the reverse communication order.
        back = rows.new_empty(tx.shape)
        dist.all_to_all_single(
            back, expanded.index_select(0, scatter), send, recv, group=group
        )
        assert torch.equal(tx, back), (rank, cfg.layer_id, name)
        param.data = expanded.view(raw.dtype).reshape((49, *raw.shape[1:]))
        del raw, rows, tx, received, expanded, back
    backend.config = replace(cfg, num_experts=392, num_local_experts=49)
    backend.prepare_weights(layer)
    print(f"R8_BYTES_OK rank={rank} layer={cfg.layer_id} tensors=4", flush=True)


# Keep staging allocations from splitting the weight-loading allocator segments.
# The four tensors actually read by RS are copied to a dedicated packed-weight pool.
scratch_pool = None
packed_pool = None
prepared_layers = set()


@torch.no_grad()
def prepare(backend, layer):
    global scratch_pool, packed_pool
    if backend.ready:
        return
    if scratch_pool is None:
        scratch_pool = torch.cuda.MemPool()
        packed_pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(scratch_pool):
        _prepare(backend, layer)
    names = (
        "w13_weight",
        "w13_" + backend.scale_suffix,
        "w2_weight",
        "w2_" + backend.scale_suffix,
    )
    old = (*layer.mega_l1_weights, *layer.mega_l2_weights)
    with torch.cuda.use_mem_pool(packed_pool):
        new = tuple(t.clone(memory_format=torch.preserve_format) for t in old)
    for name, t in zip(names, new):
        getattr(layer, name).data = t
    layer.mega_l1_weights, layer.mega_l2_weights = new[:2], new[2:]
    del old
    prepared_layers.add(backend.config.layer_id)
    if len(prepared_layers) == 40:
        torch.cuda.synchronize()
        scratch_pool = None
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        print(
            "R8_ALLOC bytes allocated/reserved/free",
            torch.cuda.memory_allocated(),
            torch.cuda.memory_reserved(),
            torch.cuda.mem_get_info()[0],
            flush=True,
        )


def route_and_run(moe, backend, hidden, topk):
    from sglang.srt.eplb import block_dispatch

    group = get_moe_ep_group()
    l = moe.layer_id
    logical = topk.topk_ids
    from sglang.kernels.ops.lplb.initial_route import initial_route

    info = SimpleNamespace(
        num_physical_experts=392,
        rank_invariant=False,
        partial_logical_to_all_physical_map=metadata.logical_to_all_physical_map[l],
        partial_logical_to_all_physical_map_num_valid=metadata.logical_to_all_physical_map_num_valid[
            l
        ],
        source_rank_offset=group.rank_in_group,
    )
    ids = initial_route(logical, info)
    physical = block_dispatch.global_block_route(ids, l, group.device_group)
    state = None
    shared = None
    if k1_for_layer(l):
        from sglang.srt.eplb.migration import state_for

        state = state_for(moe, metadata, group)
        state.begin(metadata)
        _, shared = moe._forward_shared_experts(hidden)
        counts, quota = block_dispatch._LAST_CURRENT.pop(l)
        physical = state.enqueue(metadata, counts, quota, physical)
    y = backend.forward(
        moe.experts,
        hidden,
        SimpleNamespace(topk_ids=physical, topk_weights=topk.topk_weights),
    )
    if state is not None:
        state.finish()
    if shared is not None:
        y.add_(shared)
    return y
