"""First assignment only. Predictions are hints; workers retain KV admission authority."""
import logging
import os
import time
from collections import OrderedDict, deque
from functools import lru_cache
from pathlib import Path

import base64
from sglang.srt.managers import tail_plan, prefill_admission_trace as audit
from sglang.srt.model_executor.yoco_prefill import KEEP
from sglang.srt.managers.scheduler_components.h20_prefill_quota import H20PrefillQuota, chunk_cost_ms

logger = logging.getLogger(__name__)
PAGE = 256
CHUNK = 8192
from sglang.srt.managers import prefill_calibration as calibration
HINT_TTL = 180.
MAX_HINT_PAGES = 16384


def work_ms(length, prefix, *, fresh=True):
    cfg = calibration.current()
    return _work_ms(length, prefix, fresh, calibration.revision() if cfg is not None else None)

@lru_cache(maxsize=8192)
def _work_ms(length, prefix, fresh, revision):
    prefix = min(max(0, prefix), max(0, length-1))
    left = length-prefix
    # A fresh hit with a short terminal suffix always folds history. An
    # ongoing chunk already owns that history in the request window.
    replay = min(prefix, KEEP) if fresh and 0 < left < KEEP else 0
    cost = 0.
    while left:
        rows = min(CHUNK,left)
        budget = float(os.getenv("SGLANG_H20_DP_PREFILL_BUDGET_MS", "0"))
        if revision is not None and budget > 0:
            reserve = min(prefix, KEEP or 128) if fresh else 0
            cap = min(CHUNK-reserve, left)
            quota = H20PrefillQuota(budget, PAGE)
            rows = min(left, quota.limit(cap, prefix, left, reserve))
            if rows < left:
                rows = max(1, (prefix+rows)//PAGE*PAGE-prefix)
        cost += calibration.overhead() + chunk_cost_ms(length,prefix,rows,replay)
        replay = 0
        fresh = False
        prefix += rows
        left -= rows
    return cost


def affinity_key(prediction):
    full, score, rotation, _, _, _, queue = prediction
    return full, score, queue, rotation


class WorkerRoutes:
    def __init__(self):
        self.received = 0
        self.completed = deque(maxlen=64)
        self.last_recorded = None
        policy = os.getenv("SGLANG_PREFILL_ROUTE_POLICY")
        self.policy_file = Path(policy) if policy else None

    def snapshot(self, scheduler, load):
        queued = {}
        for req in scheduler.disagg_prefill_bootstrap_queue.queue:
            queued[id(req)] = req
        for req in scheduler.waiting_queue:
            queued[id(req)] = req
        if scheduler.chunked_req is not None:
            queued[id(scheduler.chunked_req)] = scheduler.chunked_req
        backlog = 0.
        for req in queued.values():
            prefix = max(getattr(req,"route_prefix",0),req.prefix_len)
            backlog += work_ms(len(req.origin_input_ids),prefix, fresh=req.kv.req_pool_idx is None or req.is_retracted)
        load.prefill_route_ack = self.received
        load.prefill_route_work_ms = backlog
        load.prefill_route_done = list(self.completed)
        if not self.policy_file or not self.policy_file.is_file() or self.policy_file.read_text().strip() != "tail_peak":
            return
        now = time.monotonic()
        base = tail_plan.ROUND + 1
        # Acknowledgements and queue contents must belong to the same forecast.
        # Idle refreshes also need to advance the timestamp.
        slots = tail_plan.forecast(scheduler)
        load.prefill_tail_base = base
        load.prefill_tail_stamp = now
        load.prefill_tail_slots = base64.b64encode(tail_plan.pack(slots, load.dp_rank)).decode("ascii")
        counts = tuple(s[2] for s in slots[:4])  # Log preview only. Selection uses every round.
        signature = (base, self.received, counts)
        if self.last_recorded != signature:
            logger.info("TAIL_FORECAST rank=%d base=%d ack=%d counts=%s", load.dp_rank, base, self.received, ",".join(map(str,counts)))
            self.last_recorded = signature


class Rank:
    def __init__(self):
        self.seq = 0
        # Controller-to-worker reservations are advisory. Bound memory even if
        # the telemetry channel stops delivering acknowledgements.
        self.in_transit = deque(maxlen=4096)
        self.pending_keys = OrderedDict()
        self.hints = OrderedDict()
        self.timestamp = 0.
        self.backlog = 0.
        self.count = 0
        self.limit = 32
        self.tail = tail_plan.Ledger()

    def snapshot(self, snap, now):
        if snap.timestamp <= self.timestamp:
            return
        self.timestamp = snap.timestamp
        if snap.prefill_tail_slots is not None:
            self.tail.snapshot(snap.prefill_tail_base, snap.prefill_tail_stamp,
                               tail_plan.unpack(base64.b64decode(snap.prefill_tail_slots), snap.dp_rank), snap.prefill_route_ack)
        elif self.tail.base or self.tail.pending:
            self.tail = tail_plan.Ledger()
        self.backlog = snap.prefill_route_work_ms
        self.count = snap.num_waiting_reqs + snap.num_running_reqs
        self.limit = snap.max_running_requests or 32
        while self.in_transit and self.in_transit[0][0] <= snap.prefill_route_ack:
            self.in_transit.popleft()
        for seq in snap.prefill_route_done or ():
            for key in self.pending_keys.pop(seq, ()):
                self.hints[key] = now
                self.hints.move_to_end(key)
        while self.hints and (len(self.hints)>MAX_HINT_PAGES or
                              now-next(iter(self.hints.values()))>HINT_TTL):
            self.hints.popitem(last=False)

    def hbm_prefix(self, keys, now):
        for i in range(len(keys)-1,-1,-1):
            if now-self.hints.get(keys[i],-1e20) <= HINT_TTL:
                return (i+1)*PAGE
        return 0

    def reserve(self, seq, cost, keys):
        self.seq = seq
        self.in_transit.append((seq,cost))
        if keys:
            self.pending_keys[seq]=keys
            while len(self.pending_keys)>128:
                self.pending_keys.popitem(last=False)


class PrefillRoutes:
    def __init__(self, size):
        self.ranks = [Rank() for _ in range(size)]
        self.next_rank = 0
        policy_path = os.environ.get("SGLANG_PREFILL_ROUTE_POLICY")
        self.control = Path(policy_path) if policy_path else None
        self.warn_control_at = 0.
        self.mode = "affinity"
        self.refresh_at = 0.
        self.read_held = [[] for _ in self.ranks]
        self.index = None
        self.retry_storage_at = 0.

    def refresh(self, reader, now):
        if now < self.refresh_at:
            return
        self.refresh_at = now+.02
        if self.control is not None:
            try:
                mode = self.control.read_text().strip()
                if mode not in ("room","load","affinity","tail_peak"):
                    raise ValueError("unrecognized Prefill policy")
                self.mode = mode
            except (OSError, ValueError) as exc:
                if now >= self.warn_control_at:
                    logger.warning("Keeping Prefill routing policy %s: %s", self.mode, exc)
                    self.warn_control_at = now+60
        for snap in reader.read_all():
            self.ranks[snap.dp_rank].snapshot(snap,now)

    def durable_prefix(self, keys, now):
        self.legacy_pages = []
        if not keys or now<self.retry_storage_at:
            return 0
        try:
            if os.getenv("SGLANG_FULL_PACK_ROOT"):
                if self.index is None:
                    from sglang.srt.mem_cache.storage.hf3fs.full_meta_client import Catalog
                    from sglang.srt.mem_cache.storage.hf3fs.full_page_store import load_layout
                    self.index = Catalog(load_layout(Path(os.environ["SGLANG_FULL_ROOT"])))
                entries, legacy = self.index.sources(keys, timeout=0.015)
                self.legacy_pages = [0]
                for entry, old in zip(entries, legacy, strict=True):
                    if entry is None:
                        break
                    self.legacy_pages.append(self.legacy_pages[-1] + int(old))
            else:
                if self.index is None:
                    from sglang.srt.mem_cache.storage.hf3fs.full_page_index import PageIndex
                    from sglang.srt.mem_cache.storage.hf3fs.full_page_store import load_layout
                    self.index = PageIndex(load_layout(Path(os.environ["SGLANG_FULL_ROOT"])))
                # The controller cannot wait for a storage retry during dispatch.
                tr = self.index.db.create_transaction()
                tr.options.set_timeout(15)
                entries = self.index._entries(tr,keys)
            return next((i for i,v in enumerate(entries) if v is None),len(entries))*PAGE
        except Exception as exc:
            self.retry_storage_at = now+1
            logger.warning("Prefill routing FULL hint unavailable: %s",type(exc).__name__)
            return 0

    def dispatch(self, controller, req, send):
        now = time.monotonic()
        self.refresh(controller.load_snapshot_reader,now)
        available = [i for i in controller._active_workers if controller.status[i]]
        if not available:
            raise RuntimeError("No healthy Prefill rank")
        forced = req.routed_dp_rank
        peer = getattr(req,"disagg_prefill_dp_rank",None)
        if forced is not None and peer is not None and forced!=peer:
            raise ValueError("Conflicting explicit Prefill ranks")
        if forced is None:
            forced = peer
        ids = req.input_ids
        embeds = getattr(req,"input_embeds",None)
        length = len(ids) if ids is not None else (len(embeds) if embeds is not None else 0)
        plain = ids is not None and all(getattr(req,k,None) is None for k in (
            "input_embeds","mm_inputs","session_params","session_id","lora_id","positional_embed_overrides"))
        if not plain and forced is None and req.bootstrap_room is not None:
            forced = req.bootstrap_room % len(self.ranks)
        keys = []
        if plain and self.mode in ("affinity","tail_peak") and length>PAGE:
            from sglang.srt.mem_cache.utils import get_hash_str, storage_namespace_seed
            n = (length-1)//PAGE*PAGE
            keys = get_hash_str(ids[:n], storage_namespace_seed(req.extra_key,req.cache_salt or None),page_size=PAGE)
        durable = self.durable_prefix(keys,now)
        from . import rolling_cost as rc
        predictions = {}
        read_predictions = {}
        for i in available:
            r = self.ranks[i]
            hbm = r.hbm_prefix(keys,now)
            prefix = max(durable,hbm)
            compute = work_ms(length,prefix)
            missing = max(0, durable-hbm)
            read = calibration.restore_ms(missing)
            packed = 0
            if missing and self.legacy_pages:
                legacy = self.legacy_pages[-1] - self.legacy_pages[hbm//PAGE]
                packed = missing//PAGE - legacy
                held = self.read_held[i]
                held[:] = [v for v in held if now < v.issued + v.duration / 1000]
                if legacy:
                    read = 4.564063708980091 + 2.4591225532290215 * legacy * PAGE / 1024
                    if packed:
                        read += rc.prefill(packed) - 3.6657490685
                    packed = 0
                else:
                    read = rc.shared(packed, held, now, rc.prefill)
            read_predictions[i] = read, packed
            queue = r.backlog + sum(v for _,v in r.in_transit)
            score = max(queue,read)+compute
            full = r.count+len(r.in_transit)>=r.limit
            predictions[i] = (full,score,(i-self.next_rank)%len(self.ranks),prefix,compute,hbm,queue)
        if forced is not None:
            if forced not in predictions:
                raise ValueError(f"Inactive Prefill rank {forced}")
            target = forced
        elif self.mode=="room" and req.bootstrap_room is not None and req.bootstrap_room%len(self.ranks) in predictions:
            target = req.bootstrap_room%len(self.ranks)
        else:
            target = min(available,key=lambda i:predictions[i][:3])
        rotation_winner = target
        if forced is None and self.mode == "affinity":
            target = min(available, key=lambda i: affinity_key(predictions[i]))
        original = target
        first = 0
        placed = None
        diagnostics = (0, 0, 0, 0, 0)
        reason = "baseline" if forced is None else "forced"
        if forced is None and plain and self.mode == "tail_peak":
            target, first, placed, reason, diagnostics = tail_plan.select(
                self.ranks, predictions, original, length, durable, time.monotonic(), calibration.rate())
        _,score,_,prefix,cost,hbm,queue = predictions[target]
        r = self.ranks[target]
        seq = r.seq+1
        req.prefill_route_seq = seq
        req.prefill_route_prefix = prefix
        if audit.enabled():
            candidates = []
            for rank, (at_capacity, finish_ms, rotation, _, compute_ms, hint, queue_ms) in predictions.items():
                state = self.ranks[rank]
                candidates.append(dict(rank=rank, full=at_capacity, count=state.count,
                    limit=state.limit, pending=len(state.in_transit), snapshot_s=state.timestamp,
                    backlog_ms=state.backlog, queue_ms=queue_ms, hbm=hint,
                    read_ms=read_predictions[rank][0], compute_ms=compute_ms,
                    score_ms=finish_ms, rotation=rotation))
            audit.emit("dispatch", rid=req.rid, seq=seq, rank=target, original=rotation_winner,
                       forced=forced is not None, length=length, durable=durable, cards=candidates)
        send(controller.workers[target],req)
        read_ms, packed = read_predictions[target]
        if packed:
            self.read_held[target].append(rc.Reservation(packed, time.monotonic(), read_ms))
        r.reserve(seq,cost,keys)
        ready_at = time.monotonic() + read_ms/1000
        if self.mode == "tail_peak":
            r.tail.reserve(seq,length,prefix,ready_at,first,placed)
        logger.info("TAIL_ROUTE policy=%s rank=%d seq=%d original=%d reason=%s extra_ms=%.3f cpu_us=%.1f peers=%d depth=%d farthest=%d peak=%d original_peak=%d",
                    self.mode,target,seq,original,reason,score-predictions[original][1],(time.monotonic()-now)*1e6,*diagnostics)
        self.next_rank = (target+1)%len(self.ranks)
        logger.info("PREFILL_ASSIGN policy=%s rank=%d seq=%d forced=%d tokens=%d hbm=%d full=%d queue_ms=%.1f score_ms=%.1f",
                    self.mode,target,seq,forced is not None,length,hbm,durable,queue,score)
