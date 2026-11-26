"""DeepInfer placement integrated into the EP16 FP4 RS provider; graph-visible addresses stay fixed."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import time

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from .placement import lookup, transport_plan

import os
import logging

logger = logging.getLogger(__name__)
WINDOW = 1000
PERIOD = 10000
state = None


@triton.jit
def remap_kernel(
    ids,
    table,
    out,
    n,
    K: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    E: tl.constexpr,
    M: tl.constexpr,
    R: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    token = i // K
    logical = tl.load(ids + token * S0 + (i % K) * S1, mask=i < n, other=-1)
    valid = (logical >= 0) & (logical < E)
    base = table + logical * M
    copies = tl.load(base, mask=valid, other=1)
    duplicate = (R + token * 23333) % copies
    physical = tl.load(base + 1 + duplicate, mask=valid, other=-1)
    tl.store(out + i, physical, mask=i < n)


def remap(ids, table, rank):
    n = ids.numel()
    out = torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    if n:
        remap_kernel[(triton.cdiv(n, 128),)](
            ids,
            table,
            out,
            n,
            ids.shape[-1],
            *ids.stride(),
            *table.shape,
            rank,
            128,
            num_warps=4,
        )
    return out


def check_remap(layout, logical_count, table, rank, ordered=None):
    # Exercise actual Triton routing, including sentinels, strided top-k IDs and replica rotation.
    expected = [[] for _ in range(logical_count)]
    for slot, expert in enumerate(layout):
        expected[expert].append(slot)
    if ordered is not None:
        positions = {slot: index for index, slot in enumerate(ordered)}
        for slots in expected:
            slots.sort(key=positions.__getitem__)
    tokens = max(len(s) for s in expected)
    ids = torch.arange(-1, logical_count + 1, device=table.device, dtype=torch.int32)
    ids = ids[:, None].repeat(1, tokens).T
    reference = [
        [-1, *[slots[(rank + token * 23333) % len(slots)] for slots in expected], -1]
        for token in range(tokens)
    ]
    assert remap(ids, table, rank).tolist() == reference


def byte_rows(t):
    # Scales can be N-major within each expert. Move the actual packed bytes in storage order.
    stride = t.stride(0)
    assert (
        t.ndim >= 2 and stride == t[0].numel() and t.shape[0] * stride == t.numel()
    ), (t.shape, t.stride())
    return t.as_strided((t.shape[0], stride), (stride, 1)).view(torch.uint8)


def move(group, old, new, tensors, initial):
    rank = dist.get_rank(group)
    src, dst, send, recv = transport_plan(old, new, rank)
    device = tensors[0].device
    si = torch.tensor(src, dtype=torch.long, device=device)
    di = torch.tensor(dst, dtype=torch.long, device=device)
    capacity = len(new) // 16

    def exchange(rows):
        sent = rows.index_select(0, si)
        received = rows.new_empty((capacity, *rows.shape[1:]))
        dist.all_to_all_single(received, sent, recv, send, group=group)
        return sent, received

    # Test the exact rank/split/slot order with logical IDs at every publication.
    ids = torch.tensor(
        old[rank * (len(old) // 16) : (rank + 1) * (len(old) // 16)], device=device
    )
    _, arrived = exchange(ids)
    result = torch.empty_like(arrived).index_copy_(0, di, arrived)
    assert result.tolist() == new[rank * capacity : (rank + 1) * capacity]
    for t in tensors:
        rows = byte_rows(t)
        sent, received = exchange(rows)
        if initial:
            dst_tensor = t.new_empty((capacity, *t.shape[1:]))
            assert t.is_contiguous()
        else:
            dst_tensor = t
        target = byte_rows(dst_tensor)
        target.index_copy_(0, di, received)
        if initial:
            back = torch.empty_like(sent)
            dist.all_to_all_single(
                back, target.index_select(0, di), send, recv, group=group
            )
            assert torch.equal(back, sent)
            t.data = dst_tensor


class State:
    def __init__(self, group, device):
        self.group = group
        self.rank = dist.get_rank(group)
        self.extra = int(os.environ["SGLANG_H20_EP16_REPLICAS"])
        if self.extra not in (1, 2, 3) or dist.get_world_size(group) != 16:
            raise ValueError(
                "DeepInfer SM90 requires EP16 and 1, 2 or 3 extra experts per rank"
            )
        self.cap = 24 + self.extra
        self.counts = torch.zeros((43, self.cap), dtype=torch.int32, device=device)
        self.window = torch.empty(
            (WINDOW, 43, self.cap), dtype=torch.int32, device=device
        )
        self.entries = {}
        self.steps = 0
        self.started = False
        self.sequence = 0
        seed_path = Path(os.environ["SGLANG_H20_EP16_LAYOUT"])
        seed = json.loads(seed_path.read_bytes())
        self.initial = seed["layouts"] if isinstance(seed, dict) else seed
        self.order = seed.get("order") if isinstance(seed, dict) else None
        if len(self.initial) != 43 or (
            self.order is not None and len(self.order) != 43
        ):
            raise ValueError("Expected 40 target and 3 draft layer layouts")

    def event(self, kind, **fields):
        logger.info(
            "DeepInfer rank=%s step=%s event=%s %s", self.rank, self.steps, kind, fields
        )

    def plan(self, counts, extra):
        from .deepinfer_policy import rebalance_experts_global

        layouts = []
        order = []
        for start, end, experts in ((0, 40, 384), (40, 43, 128)):
            physical = experts + extra * 16
            # Work in bounded groups of layers. The policy is layer-independent.
            for first in range(start, end, 4):
                last = min(first + 4, end)
                result, routes, _ = rebalance_experts_global(
                    counts[:, first:last, :experts], physical, physical // 16
                )
                layouts.extend(result.cpu().tolist())
                for layer in routes.cpu():
                    order.append(layer[layer >= 0].tolist())
        return layouts, order

    def report(self):
        # Histograms from the native receive counter, after physical dispatch.
        local = self.window.sum(-1, dtype=torch.int32).contiguous()
        all_ranks = local.new_empty((16 * WINDOW, 43))
        dist.all_gather_into_tensor(all_ranks, local, group=self.group)
        if self.extra:
            slot_counts = self.window.sum(0, dtype=torch.int64).contiguous()
            gathered = slot_counts.new_empty((16 * 43, self.cap))
            dist.all_gather_into_tensor(gathered, slot_counts, group=self.group)
            if self.rank == 0:
                counts = gathered.view(16, 43, self.cap).cpu()
                for name, first, last in [("target", 0, 40), ("draft", 40, 43)]:
                    routed = 0
                    extra_work = 0
                    active = 0
                    for layer in range(first, last):
                        layout = self.entries[layer][0]
                        cap = len(layout) // 16
                        received = counts[:, layer, :cap].reshape(-1).tolist()
                        seen = set()
                        for logical, n in zip(layout, received):
                            routed += n
                            if logical in seen:
                                extra_work += n
                                active += int(n > 0)
                            seen.add(logical)
                    self.event(
                        "replicas",
                        model=name,
                        additional_slots=(last - first) * 16 * self.extra,
                        active_additional_slots=active,
                        additional_assignments=extra_work,
                        total_assignments=routed,
                    )
        if self.rank == 0:
            ranks = all_ranks.view(16, WINDOW, 43)
            for name, sl in [("target", slice(0, 40)), ("draft", slice(40, 43))]:
                x = ranks[:, :, sl].float()
                mean = x.mean(0)
                peak = x.amax(0)
                active = mean > 0
                if not bool(active.any()):
                    continue
                ratio = peak[active] / mean[active]
                self.event(
                    "balance",
                    model=name,
                    ratio=(peak.sum() / mean.sum()).item(),
                    p95=torch.quantile(ratio, 0.95).item(),
                    tokens=int(x.sum().item()),
                    per_rank=x.sum((1, 2)).tolist(),
                )

    def rearrange(self):
        start = time.monotonic()
        device = self.counts.device
        logical = torch.zeros((WINDOW, 43, 384), dtype=torch.int32, device=device)
        for i, (layout, _, _) in self.entries.items():
            cap = len(layout) // 16
            owned = torch.tensor(
                layout[self.rank * cap : (self.rank + 1) * cap], device=device
            )
            logical[:, i, :].scatter_add_(
                1, owned.expand(WINDOW, cap), self.window[:, i, :cap]
            )
        dist.reduce(logical, dst=0, group=self.group)
        plan = self.plan(logical, self.extra) if self.rank == 0 else None
        # Broadcast one map to every rank, and use the same layer ordering for all sends.
        width = 384 + 16 * self.extra
        data = torch.full((2, 43, width), -1, dtype=torch.int32, device=device)
        if self.rank == 0:
            for k, rows in enumerate(plan):
                for i, m in enumerate(rows):
                    data[k, i, : len(m)] = torch.tensor(m, device=device)
        dist.broadcast(data, src=0, group=self.group)
        as_cpu = data.cpu().tolist()
        changed = 0
        for i in range(43):
            old, backend, layer = self.entries[i]
            new = as_cpu[0][i][: len(old)]
            order = as_cpu[1][i][: len(old)]
            if old != new:
                changed += sum(x != y for x, y in zip(old, new))
                move(
                    self.group,
                    old,
                    new,
                    [*layer.mega_l1_weights, *layer.mega_l2_weights],
                    False,
                )
                self.entries[i] = (new, backend, layer)
            backend.replica_map.copy_(
                torch.tensor(
                    lookup(new, backend.logical, self.extra, order),
                    dtype=torch.int32,
                    device=device,
                )
            )
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        self.sequence += 1
        self.event(
            "published",
            epoch=self.sequence,
            changed_slots=changed,
            seconds=time.monotonic() - start,
        )

    def tick(self):
        if len(self.entries) != 43 or torch.cuda.is_current_stream_capturing():
            return
        if not self.started:
            self.counts.zero_()
            self.started = True
            return
        self.window[self.steps % WINDOW].copy_(self.counts)
        self.counts.zero_()
        self.steps += 1
        if self.steps % WINDOW == 0:
            # Fence all rank-local weight users, including captured graphs, before aggregation/migration.
            torch.cuda.synchronize()
            self.report()
            if self.steps % PERIOD == 0:
                self.rearrange()


@torch.no_grad()
def prepare_weights(backend, layer):
    global state
    if backend.ready:
        return
    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    group = get_moe_ep_group().device_group
    if state is None:
        state = State(group, layer.w13_weight.device)
    cfg = backend.config
    if not backend.fp4 or backend.transport != "rdma":
        raise ValueError("H20 EP16 placement requires the FP4 RDMA provider")
    backend.logical = cfg.num_experts
    assert (backend.logical, cfg.top_k) in ((384, 6), (128, 3))
    idx = layer.layer_id + (40 if backend.logical == 128 else 0)
    assert idx not in state.entries
    new = state.initial[idx]
    assert len(new) == backend.logical + 16 * state.extra and set(new) == set(
        range(backend.logical)
    )
    weights = [
        getattr(layer, n)
        for n in (
            "w13_weight",
            "w2_weight",
            "w13_" + backend.scale_suffix,
            "w2_" + backend.scale_suffix,
        )
    ]
    move(group, list(range(backend.logical)), new, weights, True)
    backend.config = copy.copy(cfg)
    backend.config.num_experts = len(new)
    backend.config.num_local_experts = len(new) // 16
    order = state.order[idx] if state.order is not None else None
    backend.replica_map = torch.tensor(
        lookup(new, backend.logical, state.extra, order),
        dtype=torch.int32,
        device=weights[0].device,
    )
    check_remap(new, backend.logical, backend.replica_map, state.rank, order)
    backend.prepare_weights(layer)
    assert backend.buffer.protocol == "dense-v3"
    # Each layer owns a destination slice shared by eager and captured operator calls.
    backend.kernels = SimpleNamespace(
        mega_moe_pre_dispatch_sm90=backend.kernels.mega_moe_pre_dispatch_sm90,
        fp8_fp4_mega_moe=partial(
            backend.kernels.fp8_fp4_mega_moe,
            cumulative_local_expert_recv_stats=state.counts[idx, : len(new) // 16],
        ),
    )
    state.entries[idx] = (new, backend, layer)
    if len(state.entries) == 43:
        state.event(
            "loaded",
            local_slots=[len(state.entries[i][0]) // 16 for i in range(43)],
            transport=backend.transport,
            protocol=backend.buffer.protocol,
        )
    logger.debug("Prepared DeepInfer layer %d on rank %d", idx, state.rank)


def route(backend, topk):
    ids = remap(topk.topk_ids, backend.replica_map, state.rank)
    return SimpleNamespace(topk_ids=ids, topk_weights=topk.topk_weights)


def advance():
    if state is not None:
        state.tick()
