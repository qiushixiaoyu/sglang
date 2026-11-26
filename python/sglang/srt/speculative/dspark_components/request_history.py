"""Request-local alternatives to six DSpark tokens, always passed through target verification."""

from array import array
import weakref

import numpy as np
import torch
import triton
import triton.language as tl


CAPACITY = 32768
MATCH = 12


@triton.jit
def _matches(
    ring,
    limits,
    slots,
    expected,
    prefixes,
    anchors,
    matches,
    ANCHOR_STRIDE: tl.constexpr,
    CAP: tl.constexpr,
    N: tl.constexpr,
    TILE: tl.constexpr,
    TILES: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    slot = tl.load(expected + row).to(tl.int64)
    prefix = tl.load(prefixes + row).to(tl.int32)
    low = tl.load(limits + 2 * slot)
    known = tl.load(limits + 2 * slot + 1)
    source = low + N + tile * TILE + tl.arange(0, TILE)
    valid = (
        (slot == tl.load(slots + row))
        & (known == prefix)
        & (low >= 0)
        & (prefix - low >= N)
    )
    active = valid & (source <= prefix)
    base = ring + slot * CAP
    same = active & (
        tl.load(base + ((source - 1) & (CAP - 1)), mask=active, other=-1)
        == tl.load(anchors + row * ANCHOR_STRIDE)
    )
    for j in tl.static_range(2, N + 1):
        target = tl.load(base + ((prefix + 1 - j) & (CAP - 1)), mask=valid, other=-1)
        previous = tl.load(base + ((source - j) & (CAP - 1)), mask=same, other=-2)
        same = same & (previous == target)
    best = tl.max(tl.where(same, source, -1), 0)
    tl.store(matches + row * TILES + tile, best)


@triton.jit
def _choose(
    ring,
    expected,
    prefixes,
    anchors,
    native,
    matches,
    result,
    stats,
    ANCHOR_STRIDE: tl.constexpr,
    NATIVE_STRIDE: tl.constexpr,
    CAP: tl.constexpr,
    TILES: tl.constexpr,
    WIDTH: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    best = tl.max(tl.load(matches + row * TILES + tl.arange(0, TILES)), 0)
    slot = tl.load(expected + row).to(tl.int64)
    prefix = tl.load(prefixes + row).to(tl.int32)
    j = tl.arange(0, OUT_BLOCK)
    actual = tl.load(native + row * NATIVE_STRIDE + j, mask=j < WIDTH, other=0)
    # A source may overlap the present suffix. Repeat only its known period.
    pos = best + j % tl.maximum(prefix + 1 - best, 1)
    past = tl.load(
        ring + slot * CAP + (pos & (CAP - 1)),
        mask=(best >= 0) & (pos < prefix),
        other=0,
    )
    proposed = tl.where(pos == prefix, tl.load(anchors + row * ANCHOR_STRIDE), past)
    tl.store(
        result + row * WIDTH + j, tl.where(best >= 0, proposed, actual), mask=j < WIDTH
    )
    tl.atomic_add(stats, 1, sem="relaxed")
    tl.atomic_add(stats + 1, (best >= 0).to(tl.int32), sem="relaxed")
    changed = tl.sum(((best >= 0) & (j < WIDTH) & (actual != proposed)).to(tl.int32), 0)
    tl.atomic_add(stats + 2, changed, sem="relaxed")


@triton.jit
def _commit(
    ring,
    limits,
    slots,
    expected,
    prefixes,
    ids,
    advance,
    CAP: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(expected + row).to(tl.int64)
    prefix = tl.load(prefixes + row).to(tl.int32)
    low = tl.load(limits + 2 * slot)
    known = tl.load(limits + 2 * slot + 1)
    n = tl.load(advance + row).to(tl.int32)
    valid = (
        (slot == tl.load(slots + row))
        & (low >= 0)
        & (known == prefix)
        & (n >= 1)
        & (n <= WIDTH)
    )
    j = tl.arange(0, BLOCK)
    mask = valid & (j < n)
    tl.store(
        ring + slot * CAP + ((prefix + j) & (CAP - 1)),
        tl.load(ids + row * STRIDE + j, mask=mask, other=0),
        mask=mask,
    )
    tl.store(limits + 2 * slot, tl.maximum(low, prefix + n - CAP), mask=valid)
    tl.store(limits + 2 * slot + 1, prefix + n, mask=valid)


class History:
    def __init__(self, rows, device, capacity=CAPACITY):
        self.capacity = capacity
        assert capacity >= 256 and capacity & (capacity - 1) == 0
        self.ring = torch.empty((rows, capacity), dtype=torch.int32, device=device)
        self.limits = torch.full((rows, 2), -1, dtype=torch.int32, device=device)
        self.stats = torch.zeros(3, dtype=torch.int64, device=device)
        self.owners = [None] * rows
        self.last_slots = None
        self.expected = None

    def seed(self, req):
        slot = req.kv.req_pool_idx
        if slot is None or not 0 <= slot < len(self.owners):
            return
        self.owners[slot] = None
        if any(
            getattr(req, k, None) is not None
            for k in (
                "input_embeds",
                "multimodal_inputs",
                "mm_inputs",
                "lora_id",
                "positional_embed_overrides",
            )
        ):
            return
        # The token sampled on Prefill is the first Decode anchor.
        outputs = req.output_ids
        prompt = req.origin_input_ids
        if (
            not isinstance(prompt, (tuple, list, array))
            or not isinstance(outputs, (tuple, list, array))
            or not prompt
            or not outputs
        ):
            return
        if any(
            isinstance(tokens, array) and tokens.typecode not in "bBhHiIlLqQ"
            for tokens in (prompt, outputs)
        ):
            return
        end = len(prompt) + len(outputs) - 1
        low = max(0, end - self.capacity)
        # PREBUILT and the first verify share the engine's stream dependency.
        # Stage integer arrays without expanding a long prompt to Python ints.
        # PyTorch keeps pinned storage busy until the asynchronous copies finish.
        values = torch.empty(end - low, dtype=torch.int32, pin_memory=True)
        copied = 0
        for tokens, start, stop in (
            (prompt, min(low, len(prompt)), len(prompt)),
            (outputs, max(0, low - len(prompt)), len(outputs) - 1),
        ):
            if start == stop:
                continue
            part = (
                np.asarray(tokens)[start:stop]
                if isinstance(tokens, array)
                else np.asarray(tokens[start:stop])
            )
            size = stop - start
            values[copied : copied + size].copy_(torch.from_numpy(part))
            copied += size
        assert copied == end - low
        offset = low % self.capacity
        n = min(copied, self.capacity - offset)
        self.ring[slot, offset : offset + n].copy_(values[:n], non_blocking=True)
        if n != copied:
            self.ring[slot, : copied - n].copy_(values[n:], non_blocking=True)
        self.limits[slot, 0].fill_(low)
        self.limits[slot, 1].fill_(end)
        self.owners[slot] = weakref.ref(req)

    def owns(self, batch):
        if not batch.reqs or len(batch.reqs) != len(batch.seq_lens):
            return False
        keys = []
        for req in batch.reqs:
            slot = req.kv.req_pool_idx
            ref = (
                self.owners[slot]
                if slot is not None and 0 <= slot < len(self.owners)
                else None
            )
            if ref is None or ref() is not req:
                return False
            keys.append(slot)
        key = tuple(keys)
        if self.last_slots != key:
            self.expected = torch.tensor(keys, dtype=torch.int32, pin_memory=True).to(
                self.ring.device, non_blocking=True
            )
            self.last_slots = key
        return True

    def choose(self, slots, prefixes, anchors, native):
        bs, width = native.shape
        assert (
            slots.is_contiguous() and prefixes.is_contiguous() and native.stride(1) == 1
        )
        assert (
            anchors.ndim == 1
            and slots.numel() == prefixes.numel() == anchors.numel() == bs
        )
        tiles = self.capacity // 256
        matches = torch.empty((bs, tiles), dtype=torch.int32, device=native.device)
        result = torch.empty((bs, width), dtype=native.dtype, device=native.device)
        _matches[(bs, tiles)](
            self.ring,
            self.limits,
            slots,
            self.expected,
            prefixes,
            anchors,
            matches,
            anchors.stride(0),
            self.capacity,
            MATCH,
            256,
            tiles,
        )
        _choose[(bs,)](
            self.ring,
            self.expected,
            prefixes,
            anchors,
            native,
            matches,
            result,
            self.stats,
            anchors.stride(0),
            native.stride(0),
            self.capacity,
            tiles,
            width,
            triton.next_power_of_2(width),
        )
        return result

    def commit(self, slots, prefixes, ids, advance):
        assert (
            ids.stride(1) == 1
            and advance.is_contiguous()
            and slots.is_contiguous()
            and prefixes.is_contiguous()
        )
        bs, width = ids.shape
        _commit[(bs,)](
            self.ring,
            self.limits,
            slots,
            self.expected,
            prefixes,
            ids,
            advance,
            self.capacity,
            width,
            ids.stride(0),
            triton.next_power_of_2(width),
        )


def seed_prebuilt(hasher, batch):
    history = getattr(hasher, "_dspark_request_history", None)
    if history is None:
        history = History(hasher.history.shape[0], hasher.history.device)
        hasher._dspark_request_history = history
    for req in batch.reqs:
        history.seed(req)
