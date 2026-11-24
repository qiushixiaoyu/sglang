"""Bounded Decode FULL writeback. Only the scheduler thread touches the allocator."""

from collections import Counter, deque
from dataclasses import dataclass, field
import logging
import mmap
import os
from pathlib import Path
import queue
import threading
import time

import numpy as np
import torch

from .full_page_store import COMPONENTS, PAGE, FullPages

logger = logging.getLogger(__name__)
PAGE_BYTES = sum(f.payload for f in COMPONENTS)
BATCH = 8


class PagePins:
    """Scheduler-owned pins. A logically freed page returns to the free list after DMA."""

    def __init__(self, allocator):
        self.allocator = allocator
        self.refs = Counter()
        self.deferred = set()
        self.done = queue.SimpleQueue()

    def filter_free(self, ids):
        if not self.refs:
            return ids
        released = []
        for row in torch.cat(ids).tolist():
            if self.refs.get(row):
                if row in self.deferred:
                    raise RuntimeError("FULL page freed twice")
                self.deferred.add(row)
            else:
                released.append(row)
        return (
            torch.tensor(released, device=self.allocator.device, dtype=ids[0].dtype),
        )

    def reap(self):
        reusable = []
        while not self.done.empty():
            for row in self.done.get():
                assert self.refs[row] > 0
                self.refs[row] -= 1
                if not self.refs[row]:
                    del self.refs[row]
                    if row in self.deferred:
                        self.deferred.remove(row)
                        reusable.append(row)
        if reusable:
            self.allocator._release_page_ids(
                torch.tensor(reusable, device=self.allocator.device)
            )


@dataclass
class Ticket:
    key: str
    row: int
    boundary: int
    ready: object
    queued: float = field(default_factory=time.monotonic)
    result: object = None
    host: object = None
    early: bool = False
    gate: object = None
    copied_at: float = 0.0


class Progress:
    """Only ordered successes advance confirmed. Failed entries can be resubmitted."""

    def __init__(self, seed):
        self.confirmed = self.submitted = 0
        self.base = self.tail = seed
        self.tickets = deque()

    def advance(self):
        while self.tickets and self.tickets[0].result is True:
            self.base = self.tickets.popleft().key
            self.confirmed += 1
        if self.tickets and self.tickets[0].result is False:
            self.tickets.clear()
            self.submitted, self.tail = self.confirmed, self.base


class HostSlabs:
    """A registered destination never returns to the free list before storage completion."""

    def __init__(self, views, device, count, mode, peer=None):
        self.buffers = []
        self.available = queue.Queue()
        self.segments = []
        self.engine = None
        if mode == "rdma":
            from mooncake.engine import TransferEngine
            import ctypes
            import ctypes.util

            self.cudart = ctypes.CDLL(
                ctypes.util.find_library("cudart") or "libcudart.so.13"
            )
            ordering, options = ctypes.c_int(), ctypes.c_int()
            for attr, value in ((118, ordering), (117, options)):
                if self.cudart.cudaDeviceGetAttribute(
                    ctypes.byref(value), attr, device
                ):
                    raise OSError("cannot query GPU RDMA ordering")
            self.flush_inbound = ordering.value < 200
            if self.flush_inbound and not options.value & 1:
                raise RuntimeError("FULL RDMA requires all-device inbound visibility")
            self.peer = peer.get_session_id()
            self.engine = TransferEngine()
            nic = os.environ.get("SGLANG_FULL_NIC_PREFIX", "mlx5_") + str(device + 1)
            try:
                if self.engine.initialize(peer.hostname, "P2PHANDSHAKE", "rdma", nic):
                    raise OSError("FULL local RDMA initialization failed")
            finally:
                torch.cuda.set_device(device)
            logger.info(
                "FULL local RDMA gpu=%s nic=%s source_peer=%s", device, nic, self.peer
            )
        pos = 0
        for component in COMPONENTS:
            start = pos
            for buf in views[component.name]:
                if not buf.is_contiguous():
                    raise ValueError("FULL source must be physically contiguous")
                length = buf[0].nbytes
                self.segments.append((buf, pos, length))
                pos += length
            assert pos - start == component.payload
        for i in range(count):
            mapping = mmap.mmap(-1, BATCH * PAGE_BYTES)
            buf = np.frombuffer(mapping, dtype=np.uint8).reshape(BATCH, PAGE_BYTES)
            self.buffers.append(buf)
            if self.engine and self.engine.register_memory(buf.ctypes.data, buf.nbytes):
                raise OSError("FULL host slab registration failed")
            self.available.put(i)

    def copy(self, idx, tasks):
        dst = self.buffers[idx]
        for event in {t.ready for t in tasks if t.ready is not None}:
            event.synchronize()
        if self.engine:
            if self.flush_inbound and self.cudart.cudaDeviceFlushGPUDirectRDMAWrites(
                0, 200
            ):
                raise OSError(
                    "cannot order inbound GPUDirect writes before local RNIC read"
                )
            local, remote, lengths = [], [], []
            for i, task in enumerate(tasks):
                for buf, off, size in self.segments:
                    local.append(dst.ctypes.data + i * PAGE_BYTES + off)
                    remote.append(buf.data_ptr() + task.row * size)
                    lengths.append(size)
            traced = [(t.gate.trace_nonce, t.boundary // PAGE - 1) for t in tasks
                      if t.gate is not None and t.gate.trace_nonce]
            started = time.time_ns() if traced else 0
            rc = self.engine.batch_transfer_sync_read(
                self.peer, local, remote, lengths, transport_hint="rdma"
            )
            if rc:
                raise OSError(f"FULL local RDMA completion unknown rc={rc}")
            if traced:
                ended = time.time_ns()
                for nonce, page in traced:
                    logger.info("FULL overlap read %s %d %d %d", nonce, page, started, ended)
        else:
            rows = torch.tensor(
                [t.row for t in tasks], device=self.segments[0][0].device
            )
            for buf, off, size in self.segments:
                dst[: len(tasks), off : off + size] = (
                    buf.index_select(0, rows)
                    .view(torch.uint8)
                    .reshape(len(tasks), size)
                    .cpu()
                    .numpy()
                )
        pages = [{} for t in tasks]
        off = 0
        for f in COMPONENTS:
            for i, page in enumerate(pages):
                page[f.name] = dst[i, off : off + f.payload]
            off += f.payload
        return pages


class AsyncWriter:
    def __init__(self, processor, views, mode, root):
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

        self.mode, self.root = mode, root
        self.device = torch.cuda.current_device()
        self.views = views
        self.rows = min(b.shape[0] for bufs in views.values() for b in bufs)
        if mode == "rdma":
            kv = processor.token_to_kv_pool_allocator.get_kvcache()
            ptrs, lengths, items = kv.get_contiguous_buf_infos()
            registered = dict(zip(ptrs, zip(lengths, items)))
            for buffers in views.values():
                for buf in buffers:
                    length, item = registered.get(buf.data_ptr(), (0, 0))
                    if length < buf.nbytes or item != buf[0].nbytes:
                        raise RuntimeError("FULL view differs from the registered P/D region")
        self.limit = int(
            os.environ.get(
                "SGLANG_FULL_QUEUE_PAGES", "4096" if mode != "host" else "512"
            )
        )
        self.slab_count = int(os.environ.get("SGLANG_FULL_HOST_BATCHES", "16"))
        assert (
            mode in ("host", "cuda", "rdma")
            and self.limit >= BATCH
            and self.slab_count > 0
        )
        allocator = processor.token_to_kv_pool_allocator
        alloc = getattr(allocator, "full_attn_allocator", allocator)
        if type(alloc) is not PagedTokenToKVPoolAllocator or alloc.page_size != PAGE:
            raise ValueError(f"unsupported FULL allocator {type(alloc)}")
        self.pins = PagePins(alloc)
        alloc.full_write_pins = self.pins
        self.lock = threading.Lock()
        self.active = {}
        self.metrics = Counter()
        self.quarantine = []
        self.copy_queue = queue.Queue()
        self.store_queue = queue.Queue(self.slab_count)
        self.store = FullPages.open(root, True)
        self.slabs = None
        if mode != "host":
            from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
                get_mooncake_transfer_engine,
            )

            self.slabs = HostSlabs(
                views,
                self.device,
                self.slab_count,
                mode,
                get_mooncake_transfer_engine(),
            )
        self.closed = False
        self.state_dir = os.environ.get("SGLANG_FULL_STATS_DIR")
        self.last_report = 0
        self.last_snapshot = None
        threading.Thread(target=self._prepare, daemon=True, name="full-export").start()
        threading.Thread(target=self._persist, daemon=True, name="full-publish").start()

    def update(self, **metrics):
        with self.lock:
            self.metrics.update(metrics)

    def poll(self):
        self.pins.reap()
        if not self.state_dir or time.monotonic() - self.last_report < 0.5:
            return
        import json

        self.last_report = time.monotonic()
        try:
            probe = (Path(self.state_dir) / "probe").stat().st_mtime_ns
        except FileNotFoundError:
            probe = 0
        with self.lock:
            state = dict(
                self.metrics,
                probe=probe,
                queue_capacity=self.limit,
                pending=len(self.active),
                closed=self.closed,
                pins=sum(self.pins.refs.values()),
                held=len(self.pins.deferred),
                mode=self.mode,
            )
        if state != self.last_snapshot:
            dest = Path(self.state_dir) / f"full-{self.device}.json"
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(state, pid=os.getpid())))
            tmp.replace(dest)
            self.last_snapshot = state

    def submit(self, req, processor, count, early=False, generated=False, forward_ready=None):
        from sglang.srt.mem_cache.utils import get_hash_str, storage_namespace_seed
        from .full_page_backend import _export_pages

        progress = getattr(req, "_full_progress", None)
        if progress is None:
            progress = req._full_progress = Progress(
                storage_namespace_seed(req.extra_key, req.cache_salt)
            )
        progress.advance()
        req._full_pages_written = progress.confirmed
        base = progress.submitted
        if req.finished() and not getattr(req, "_full_final_counted", False):
            req._full_final_counted = True
            self.update(final_requests=1, final_pages=count)
        if base >= count:
            return
        with self.lock:
            room = 0 if self.closed else self.limit - len(self.active)
        end = min(count, base + room)
        if end < count:
            self.update(deferred_offers=1)
            if req.finished():
                self.update(unsubmitted_final=count - end)
        if end <= base:
            return
        lo, hi = base * PAGE, end * PAGE
        prompt = req.origin_input_ids
        tokens = list(prompt[lo:hi])
        if hi > len(prompt):
            tokens.extend(
                req.output_ids_through_stop[max(0, lo - len(prompt)) : hi - len(prompt)]
            )
        assert len(tokens) == hi - lo
        keys = get_hash_str(tokens, progress.tail, page_size=PAGE)
        table = processor.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        with self.lock:
            tickets = [self.active.get(k) for k in keys]
        fresh = [i for i, t in enumerate(tickets) if t is None]
        if fresh:
            # Completed pages are immutable and the paged allocator guarantees contiguous token slots.
            # Capture page IDs now. No worker follows a request row after this return.
            starts = table[lo:hi:PAGE].tolist()
            assert all(0 < p < self.rows * PAGE and p % PAGE == 0 for p in starts)
            if generated:
                # Overlap uses the result D2H event, which depends on the forward stream.
                # Non-overlap can omit copy_done. Fence the owning stream explicitly then.
                if forward_ready is None:
                    forward_ready = torch.cuda.Event()
                    forward_ready.record(processor.tp_worker.model_runner.forward_stream)
                torch.cuda.current_stream().wait_event(forward_ready)
            event = None
            if self.mode != "host":
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream())
            new = []
            for i in fresh:
                t = tickets[i] = Ticket(
                    keys[i],
                    starts[i] // PAGE,
                    (base + i + 1) * PAGE,
                    event,
                    early=early,
                    gate=getattr(req, "_full_gate", None) if early else None,
                )
                new.append(t)
            if self.mode == "host":
                for i in range(0, len(fresh), BATCH):
                    group = fresh[i : i + BATCH]
                    pages = _export_pages(table, self.views, [base + j for j in group])
                    for j, data in zip(group, pages):
                        tickets[j].host = data
            else:
                self.pins.refs.update(t.row for t in new)
            with self.lock:
                self.active.update((t.key, t) for t in new)
                self.metrics["offered_unique"] += len(new)
                self.metrics["early_offered"] += len(new) if early else 0
                self.metrics["peak_pending"] = max(
                    self.metrics["peak_pending"], len(self.active)
                )
            self.copy_queue.put(new)
        progress.tickets.extend(tickets)
        progress.submitted = end
        progress.tail = keys[-1]

    def _release_sources(self, tasks):
        if self.mode != "host" and tasks:
            self.pins.done.put([t.row for t in tasks])
            now = time.monotonic()
            self.update(
                pin_us=sum(int(1e6 * (now - t.queued)) for t in tasks),
                released=len(tasks),
            )

    def _finish(self, tasks, success):
        with self.lock:
            for t in tasks:
                self.active.pop(t.key)
                t.host = None
                t.result = success
            self.metrics["completed" if success else "failed"] += len(tasks)

    def _prepare(self):
        torch.cuda.set_device(self.device)
        backlog = deque()
        while True:
            if not backlog:
                backlog.extend(self.copy_queue.get())
            while len(backlog) < 64:
                try:
                    backlog.extend(self.copy_queue.get_nowait())
                except queue.Empty:
                    break
            tasks = [backlog.popleft() for _ in range(min(64, len(backlog)))]
            if self.closed:
                self._release_sources(tasks)
                self._finish(tasks, False)
                continue
            try:
                slots = self.store.index.lookup([t.key for t in tasks])
                assert len(slots) == len(tasks)
            except Exception:
                logger.exception("FULL async lookup failed")
                self._release_sources(tasks)
                self._finish(tasks, False)
                continue
            hits = [t for t, s in zip(tasks, slots) if s is not None]
            self._release_sources(hits)
            self._finish(hits, True)
            if hits:
                self.update(existing=len(hits))
            missing = [t for t, s in zip(tasks, slots) if s is None]
            for i in range(0, len(missing), BATCH):
                group = missing[i : i + BATCH]
                idx = None
                try:
                    if self.closed:
                        self._release_sources(group)
                        self._finish(group, False)
                        continue
                    if self.mode == "host":
                        pages = [t.host for t in group]
                    else:
                        while idx is None and not self.closed:
                            try:
                                idx = self.slabs.available.get(timeout=0.2)
                            except queue.Empty:
                                pass
                        if idx is None:
                            self._release_sources(group)
                            self._finish(group, False)
                            continue
                        pages = self.slabs.copy(idx, group)
                        self._release_sources(group)
                    copied_at = time.monotonic()
                    for t in group:
                        t.copied_at = copied_at
                    self.store_queue.put((group, idx, pages))
                    self.update(
                        copied=len(group), early_copied=sum(t.early for t in group)
                    )
                except Exception:
                    # An unknown DMA completion must fence both sides, even if the request ended.
                    self.quarantine.append((idx, group))
                    with self.lock:
                        self.closed = True
                    self.update(quarantined=len(group))
                    logger.exception("FULL async copy quarantined")
                    self._finish(group, False)
                    remainder = missing[i + BATCH :]
                    self._release_sources(remainder)
                    self._finish(remainder, False)
                    break

    def _persist(self):
        while True:
            group, idx, pages = self.store_queue.get()
            try:
                eligible = []
                for i, task in enumerate(group):
                    gate = task.gate
                    if gate is not None and not gate.wait():
                        self._finish([task], False)
                        self.update(cancelled_early=1)
                    else:
                        eligible.append(i)
                        if (
                            gate
                            and gate.last_arrival
                            and task.copied_at < gate.last_arrival
                        ):
                            self.update(copied_before_last_group=1)
                group = [group[i] for i in eligible]
                pages = [pages[i] for i in eligible]
                if not group:
                    continue
                keys = [t.key for t in group]
                for attempt in range(3):
                    try:
                        written = self.store.write_batch(keys, pages)
                        assert len(written) == len(group)
                        break
                    except Exception:
                        self.update(write_errors=1)
                        # Keep failed native rings alive. Retry with new rings and fresh reservations.
                        self.quarantine.append((self.store, idx, pages))
                        # A native exception may leave an operation referencing its host slab.
                        # Keep both rings and immutable input alive and retry from private copies.
                        idx = None
                        pages = [
                            {name: np.copy(data) for name, data in page.items()}
                            for page in pages
                        ]
                        if len(self.quarantine) >= self.slab_count:
                            with self.lock:
                                self.closed = True
                            raise
                        if attempt == 2:
                            raise
                        self.store = FullPages.open(self.root, True)
                for t, created in zip(group, written):
                    if created:
                        logger.info(
                            "FULL Decode committed boundary=%d key=%s",
                            t.boundary,
                            t.key,
                        )
                self.update(published=sum(written), raced=len(group) - sum(written))
                self._finish(group, True)
            except Exception:
                self.quarantine.append((idx, pages))
                idx = None
                with self.lock:
                    self.closed = True
                self._finish(group, False)
                logger.exception("FULL async storage writes fenced")
            finally:
                if idx is not None:
                    self.slabs.available.put(idx)
