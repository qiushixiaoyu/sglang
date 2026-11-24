"""Keep FULL windows moving across batches; publish native progress in ingress order."""

import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from queue import Empty
from threading import Condition, Lock

from .full_window_queue import WINDOW

LOG = logging.getLogger(__name__)


def read_windows(store, op, rows, batch, progress):
    keys = op.hash_value
    n = len(keys)
    if not n:
        return 0
    if batch % WINDOW:
        raise ValueError("Invalid FULL acknowledgement interval")
    lock = Lock()
    next_start = contiguous = announced = 0
    halted = False
    finished = {}

    def pump():
        nonlocal next_start, contiguous, announced, halted
        while True:
            with lock:
                if halted or next_start >= n or op.is_terminated():
                    return
                start = next_start
                end = next_start = min(start + WINDOW, n)
            try:
                count = store.read_into(keys[start:end], rows[start:end])
                if not 0 <= count <= end - start:
                    raise OSError("Invalid FULL page count")
            except Exception:
                LOG.exception("FULL window read failed at page %d", start)
                count = 0
            with lock:
                if count != end - start:
                    halted = True
                finished[start] = count
                while contiguous in finished:
                    length = finished.pop(contiguous)
                    expected = min(WINDOW, n - contiguous)
                    contiguous += length
                    if length != expected:
                        break
                while announced + batch <= contiguous:
                    announced += batch
                    progress(announced)

    if n <= WINDOW:
        pump()
    else:
        jobs = []
        try:
            for _ in range(min(len(store.readers), (n + WINDOW - 1) // WINDOW)):
                jobs.append(store.pool.submit(pump))
        finally:
            wait(jobs)
        for job in jobs:
            job.result()
    # Even an early miss/cancel must emit one ACK per original logical batch.
    while announced < n:
        announced = min(announced + batch, n)
        progress(min(announced, contiguous))
    if contiguous:
        LOG.info(
            "FULL pack read pages=%d payload_bytes=%d first_key=%s",
            contiguous,
            contiguous * sum(view.nbytes for view in rows[0].values()),
            keys[0],
        )
    return contiguous


class OrderedAcks:
    """Collectives must see the same operation and ACK order on all ranks."""

    def __init__(self, target):
        self.target = target
        self.condition = Condition()
        self.slots = deque()

    def register(self, capacity):
        with self.condition:
            self.condition.wait_for(lambda: len(self.slots) < capacity)
            slot = AckSlot(self)
            self.slots.append(slot)
            return slot


class AckSlot:
    def __init__(self, owner):
        self.owner = owner
        self.pending = deque()
        self.done = False
        self.batches = 0
        self.tokens = 0
        self.sidecars_done = False

    def put(self, ack):
        with self.owner.condition:
            if ack.completed_tokens is not None:
                self.batches += 1
                self.tokens = ack.completed_tokens
            if ack.pool_hits is not None:
                self.sidecars_done = True
            self.pending.append(ack)
            self.done = bool(ack.completed_req)
            slots = self.owner.slots
            while slots:
                head = slots[0]
                while head.pending:
                    self.owner.target.put(head.pending.popleft())
                if not head.done:
                    break
                slots.popleft()
                self.owner.condition.notify_all()


def dispatch(controller, ack_class, capacity):
    ordered = OrderedAcks(controller.prefetch_sync_queue)
    LOG.info(
        "FULL cross-batch prefetch enabled windows=%d max_operations=%d",
        capacity,
        capacity,
    )

    def run(op, slot):
        op._full_ack_sink = slot
        try:
            # Retain the hybrid controller's pool layout lease, sidecars, traces and timing.
            controller._page_transfer(op)
        except Exception:
            LOG.exception("FULL prefetch failed for %s", op.request_id)
            batch = controller.storage_backend.prefetch_read_batch_pages
            expected = (len(op.hash_value) + batch - 1) // batch
            while slot.batches < expected:
                slot.put(
                    ack_class(
                        rid=op.request_id, operation=op, completed_tokens=slot.tokens
                    )
                )
            if (
                hasattr(controller, "_page_transfer_sidecar")
                and op.pool_transfers is not None
                and not slot.sidecars_done
            ):
                slot.put(ack_class(rid=op.request_id, operation=op, pool_hits={}))
        finally:
            del op._full_ack_sink
            slot.put(ack_class(rid=op.request_id, operation=op, completed_req=True))

    with ThreadPoolExecutor(capacity, thread_name_prefix="full-prefetch") as operations:
        while not controller.storage_stop_event.is_set():
            try:
                op = controller.prefetch_buffer.get(timeout=0.1)
            except Empty:
                continue
            if op is not None:
                slot = ordered.register(capacity)
                operations.submit(run, op, slot)
