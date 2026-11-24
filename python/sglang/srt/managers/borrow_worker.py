"""Stage local Prefill while Decode runs. Only a globally announced epoch can execute."""

import logging
import os
import time
from http import HTTPStatus
from pathlib import Path

import torch
import torch.distributed as dist

from sglang.srt.disaggregation.utils import prepare_abort
from sglang.srt.managers.borrow_control import Control, KEEP, PAGE
from sglang.srt.managers.schedule_batch import FINISH_ABORT, ScheduleBatch
from sglang.srt.managers.scheduler_components.metrics_reporter import PrefillStats
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.observability.metrics_collector import QueueCount
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)
worker = None


class BorrowWorker:
    def __init__(self, scheduler):
        global worker
        if scheduler.enable_hicache_storage or scheduler.enable_hierarchical_cache:
            raise ValueError("Local Decode Prefill requires a device-only prefix cache")
        self.s = scheduler
        self.rank = get_parallel().dp_rank
        self.directory = Path(os.environ["SGLANG_DECODE_BORROW_DIR"])
        self.control = Control(self.directory)
        from .borrow_restore import BorrowRestore

        self.restore = BorrowRestore(scheduler, self.rank)
        self.pending = {}
        self.held = {}
        self.epoch = 0
        self.poll_at = 0.0
        self.executing = False
        worker = self

    def announce(self):
        if self.rank != 0 or self.executing or self.epoch:
            return 0
        now = time.monotonic()
        if now < self.poll_at:
            return 0
        self.poll_at = now + 0.003
        if self.control.db.execute(
            "SELECT 1 FROM groups WHERE state='sealed' LIMIT 1"
        ).fetchone():
            return self.control.claim(now)
        return 0

    def reject(self, req, reason, allocated=False, owns_offer=True):
        if owns_offer:
            self.control.cancel(req.rid)
        if allocated:
            release_kv_cache(req, self.s.tree_cache, checkpoint=False)
        elif req.lock is not None:
            self.s.tree_cache.unlock(req.lock)
            req.lock = None
        prepare_abort(req, reason, status_code=HTTPStatus.SERVICE_UNAVAILABLE)
        self.s.output_streamer.stream_output([req], req.return_logprob)

    def offer(self, req):
        ticket = self.control.ticket(req.rid)
        n = len(req.origin_input_ids)
        if (
            not ticket
            or ticket["rank"] != self.rank
            or ticket["n"] != n
            or ticket["phase"] != "open"
            or ticket["state"] != "offered"
            or ticket["deadline"] <= time.monotonic()
            or req.rid in self.held
            or not self.control.begin_prepare(req.rid, self.rank, n)
        ):
            self.reject(req, "local Prefill ticket unavailable", owns_offer=False)
            return
        s = self.s
        queue = s.disagg_decode_prealloc_queue
        req.init_next_round_input(s.tree_cache)
        hit = req.prefix_len
        req.lock = s.tree_cache.lock(req.last_node)
        occupied = queue._active_req_count()
        full = ((n - hit + PAGE - 1) // PAGE + 1) * PAGE
        durable = ticket["durable"]
        assert 0 <= durable < n and durable % PAGE == 0
        planned = max(hit, durable)
        rows = n - planned + min(KEEP, planned)
        for rid, (r, _) in self.held.items():
            prefix = self.pending[rid][1] if rid in self.pending else r.prefix_len
            rows += len(r.origin_input_ids) - prefix + min(KEEP, prefix)
        if (
            s.req_to_token_pool.available_size() <= 0
            or occupied >= s.max_running_requests
            or full > queue._allocatable_token_budgets()
            or rows > min(s.max_prefill_tokens, s.chunked_prefill_size)
        ):
            self.reject(req, "local Prefill capacity")
            return
        indices = s.tree_cache.prefix_device_indices(req) if hit else None
        loc = queue._pre_alloc(req, indices, hit, hit)
        req.kv.cache_protected_len = hit
        req.local_prefill_ticket = ticket["gid"]
        if planned > hit:
            f = self.restore.submit(req, loc, hit, planned, ticket["deadline"])
            self.held[req.rid] = (req, loc)
            self.pending[req.rid] = (f, planned)
            return
        if not self.control.ready(req.rid, self.rank, n, hit):
            self.reject(req, "local Prefill admission expired", allocated=True)
            return
        self.held[req.rid] = (req, loc)
        logger.info(
            "BORROW_READY rank=%d group=%d input=%d hbm=%d",
            self.rank,
            ticket["gid"],
            n,
            hit,
        )

    def reap(self, abort=None):
        now = time.monotonic()
        for rid, (req, loc) in tuple(self.held.items()):
            ticket = self.control.ticket(rid)
            abort_requested = abort is not None and (
                abort.abort_all or rid.startswith(abort.rid)
            )
            if rid in self.pending:
                future, planned = self.pending[rid]
                if abort_requested:
                    self.control.cancel(rid)
                if not future.done():
                    continue
                del self.pending[rid]
                got = future.result()
                hbm = req.prefix_len
                _, loc = self.held[rid]
                if (
                    got != planned - hbm
                    or abort_requested
                    or ticket is None
                    or not self.control.ready(
                        rid, self.rank, len(req.origin_input_ids), planned
                    )
                ):
                    del self.held[rid]
                    self.reject(
                        req, "FULL read incomplete or ticket expired", allocated=True
                    )
                    continue
                req.storage_hit_start = hbm
                req.storage_hit_length = got
                req.prefix_len = planned
                self.held[rid] = (req, loc[got:])
            expired = (
                ticket is not None
                and ticket["phase"] == "open"
                and ticket["deadline"] + 0.05 < now
            )
            if abort_requested or expired:
                cancelled = self.control.cancel(rid)
                ticket = self.control.ticket(rid)
                if abort_requested and not cancelled:
                    req.to_finish = FINISH_ABORT("cancelled during local Prefill")
            if (
                ticket is None
                or ticket["state"] == "cancelled"
                or ticket["phase"] in ("failed", "cancelled")
            ):
                del self.held[rid]
                self.reject(req, "local Prefill reservation released", allocated=True)

    def run(self, drain_last=None):
        self.reap()
        gid = self.epoch
        if not gid:
            return False
        self.executing = True
        self.epoch = 0
        start = time.monotonic()
        s = self.s
        try:
            if drain_last and s.last_batch is not None:
                drain_last()
            s.last_batch = None
            rids = self.control.members(gid, self.rank)
            vote = torch.tensor([int(all(rid in self.held for rid in rids))])
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=s.tp_cpu_group)
            if not vote.item():
                if self.rank == 0:
                    self.control.finish(gid, "failed", time.monotonic())
                self.reap()
                return True
            batch = None
            if rids:
                rows = [self.held.pop(rid) for rid in rids]
                reqs = [r for r, _ in rows]
                batch = ScheduleBatch.init_new(
                    reqs,
                    s.req_to_token_pool,
                    s.token_to_kv_pool_allocator,
                    s.tree_cache,
                    s.model_config,
                    s.enable_overlap,
                    s.spec_algorithm,
                )
                slots = torch.tensor(
                    [r.kv.req_pool_idx for r in reqs], dtype=torch.int64
                )
                batch.prepare_for_extend(
                    reserved=(
                        torch.cat([loc for _, loc in rows]),
                        slots.to(s.device),
                        slots,
                    )
                )
                batch.contains_last_prefill_chunk = True
                batch.prefill_stats = PrefillStats(
                    sum(r.extend_len for r in reqs),
                    sum(r.prefix_len for r in reqs),
                    0,
                    QueueCount.from_reqs(
                        s.running_batch.reqs, s.enable_priority_scheduling
                    ),
                    len(reqs),
                    log_device_hit_tokens=sum(r.prefix_len for r in reqs),
                    log_replay_tokens=sum(min(KEEP, r.prefix_len) for r in reqs),
                )
            batch = s.dp_attn_adapter.maybe_prepare_mlp_sync_batch(batch)
            batch = s.ngram_embedding_manager.prepare_for_forward(
                batch, chunked_req=None
            )
            s.cur_batch_for_debug = batch
            from sglang.srt.managers import borrow_experts

            profile = (self.directory / f"profile-{gid}").exists()
            if profile:
                borrow_experts.start()
            result = s.run_batch(batch)
            if s.enable_overlap:
                s._apply_war_barrier()
                s.launch_batch_sample_if_needed(result, batch)
            s.process_batch_result(batch, result)
            if rids:
                for req in batch.reqs:
                    if req.storage_hit_length != req.cached_tokens_storage:
                        raise RuntimeError(
                            f"Local Prefill storage accounting mismatch for {req.rid}"
                        )
                batch.filter_batch()
                s.running_batch.filter_batch()
                if not batch.is_empty():
                    if s.running_batch.is_empty():
                        s.running_batch = batch
                    else:
                        s.running_batch.merge_batch(batch)
            torch.cuda.synchronize()
            dist.barrier(group=s.tp_cpu_group)
            end = time.monotonic()
            if profile:
                borrow_experts.collect(
                    s.device,
                    get_parallel().moe_ep_group.device_group,
                    s.model_config.hf_text_config.n_routed_experts,
                    gid,
                    self.rank,
                )
            if self.rank == 0:
                self.control.finish(gid, "done", end)
            logger.info(
                "BORROW_STEP group=%d rank=%d requests=%d start=%.9f end=%.9f ms=%.2f",
                gid,
                self.rank,
                len(rids),
                start,
                end,
                (end - start) * 1000,
            )
            return True
        finally:
            self.executing = False
