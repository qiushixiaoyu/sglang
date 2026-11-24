"""Forecast first assignment through the last real tail row of each request."""
import hashlib
import math
import os
import time
import zlib
from collections import deque
from itertools import groupby
from pathlib import Path

import msgspec

from sglang.srt.managers.scheduler_components.h20_prefill_quota import H20PrefillQuota
from sglang.srt.model_executor.yoco_prefill import KEEP, chunk_rows

PAGE = 256
ROWS = 8192
BUDGET_MS = 500.0
EMPTY = (ROWS, BUDGET_MS - 12.5269723, 0)
MAX_AGE = 2.0
ROUND = 0


def place(slots, length, prefix, replay, start=0):
    """Only touch a private calendar. Rounds are allocated as necessary."""
    hits = []
    index = max(0, start)
    while prefix < length:
        if index >= len(slots):
            slots.extend([EMPTY] * (index + 1 - len(slots)))
        rows, ms, count = slots[index]
        pending = length - prefix
        cap = min(rows - replay, pending)
        if cap > 0 and ms > 0:
            quota = H20PrefillQuota(BUDGET_MS, PAGE)
            quota.remaining_ms = ms
            quota.empty = rows == ROWS
            new = min(cap, quota.limit(cap, prefix, pending, replay))
            if new < pending:
                new = (prefix + new) // PAGE * PAGE - prefix
            if new > 0:
                _, valid = chunk_rows(length, prefix - replay, prefix + new, keep=KEEP)
                if valid:
                    hits.append(index)
                quota.charge(prefix, new, replay, total=length)
                prefix += new
                left = rows - new - replay if prefix == length else 0
                slots[index] = (left, quota.remaining_ms if left else 0.0, count + bool(valid))
                replay = 0
            elif slots[index] == EMPTY:
                raise ValueError("request cannot advance in an empty Prefill round")
        index += 1
    return hits


def history(length, prefix, fresh):
    return min(prefix, KEEP) if fresh and 0 < length-prefix < KEEP else 0


def forecast(scheduler):
    slots = []
    carry = scheduler.chunked_req
    waiting = scheduler.waiting_queue
    staged = getattr(scheduler.tree_cache, "ongoing_prefetch", {})
    ready, delayed = [], []
    for req in waiting:
        if req is carry:
            continue
        (delayed if req.pending_bootstrap or req.cache_request_handle in staged else ready).append(req)
    seen = {id(req) for req in waiting}
    delayed.extend(req for req in scheduler.disagg_prefill_bootstrap_queue.queue
                   if req is not carry and id(req) not in seen)
    first_open = 0
    for group, delay in (((carry,) if carry is not None else (), 0), (ready, 0), (delayed, 1)):
        for req in group:
            length = len(req.origin_input_ids)
            prefix = max(getattr(req, "route_prefix", 0), req.prefix_len)
            if req is carry:
                prefix = max(req.prefix_len, req.extend_end)
            if prefix >= length:
                continue
            fresh = req is not carry and (req.kv.req_pool_idx is None or req.is_retracted)
            place(slots, length, prefix, history(length, prefix, fresh), max(delay, first_open))
            while first_open < len(slots) and slots[first_open][0] == 0:
                first_open += 1
    return slots


def sidecar(rank):
    return Path(os.environ["SGLANG_PREFILL_ROUTE_POLICY"]).with_name(f"forecast-{rank}.bin")


def pack(slots, rank):
    # Preserve closed rounds and their true counts. Long contiguous full chunks
    # compress to a single run. Large exceptional messages use the local shared
    # directory so the fixed telemetry mailbox cannot truncate the forecast.
    runs = [(sum(1 for _ in group), slot) for slot, group in groupby(slots)]
    raw = msgspec.msgpack.encode(runs)
    if len(raw) <= 4096:
        return b"I" + raw
    packed = zlib.compress(raw, 1)
    if len(packed) <= 4096:
        return b"Z" + packed
    dest = sidecar(rank)
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(packed)
    os.replace(tmp, dest)
    return b"F" + hashlib.sha256(packed).digest()


def unpack(blob, rank):
    tag, data = blob[:1], blob[1:]
    if tag == b"F":
        try:
            packed = sidecar(rank).read_bytes()
        except OSError:
            return None
        if hashlib.sha256(packed).digest() != data:
            return None
        data = zlib.decompress(packed)
    elif tag == b"Z":
        data = zlib.decompress(data)
    elif tag != b"I":
        return None
    return [tuple(slot) for count, slot in msgspec.msgpack.decode(data) for _ in range(count)]


class Ledger:
    def __init__(self):
        self.base = 0
        self.stamp = 0.0
        self.slots = []
        self.pending = deque()

    def trial(self, length, prefix, ready_at, first, now):
        slots = self.slots.copy()
        # 500 ms is the time-budget approximation for the disk readiness hint.
        delay = max(0, math.ceil((ready_at - now) * 1000 / BUDGET_MS) - 1)
        start = max(0, first - self.base) + delay
        hits = place(slots, length, prefix, history(length, prefix, True), start)
        return slots, hits

    def snapshot(self, base, stamp, slots, ack):
        if stamp <= self.stamp:
            return
        self.base, self.stamp = base, stamp
        while self.pending and self.pending[0][0] <= ack:
            self.pending.popleft()
        if slots is None:
            self.base, self.slots = 0, []
            return
        self.slots = slots.copy()
        now = time.monotonic()
        for _, length, prefix, ready_at, first in self.pending:
            self.slots, _ = self.trial(length, prefix, ready_at, first, now)

    def reserve(self, seq, length, prefix, ready_at, first, result=None):
        self.pending.append((seq, length, prefix, ready_at, first))
        if self.base:
            self.slots = result if result is not None else self.trial(length, prefix, ready_at, first, time.monotonic())[0]


def select(ranks, predictions, original, length, durable, now, read_rate):
    peers = [i for i, prediction in predictions.items() if not prediction[0]]
    if len(peers) < 2 or length <= 0:
        return original, 0, None, "capacity", (len(peers), 0, 0, 0, 0)
    plans = [ranks[i].tail for i in peers]
    if any(not p.base or not 0 <= now-p.stamp <= MAX_AGE for p in plans):
        return original, 0, None, "stale", (len(peers), 0, 0, 0, 0)
    first = max(plan.base for plan in plans)
    trials = {}
    farthest = 0
    for rank in peers:
        p = predictions[rank]
        ledger = ranks[rank].tail
        ready = now + max(0, durable-p[5]) / read_rate / 1000
        slots, hits = ledger.trial(length, p[3], ready, first, now)
        peak = max(slots[index][2] for index in hits)
        depth = ledger.base + hits[-1] - first + 1
        farthest = max(farthest, depth)
        trials[rank] = (peak, slots, depth)
    best = min(peers, key=lambda i: (trials[i][0], *predictions[i][1:3]))
    peak, slots, depth = trials[best]
    diag = (len(peers), depth, farthest, peak, trials[original][0])
    return best, first, slots, "switch" if best != original else "affinity", diag
