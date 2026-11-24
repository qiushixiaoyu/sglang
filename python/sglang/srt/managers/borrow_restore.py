"""Read up to eight FULL windows into fixed pinned banks and publish each request after GPUDirect completion."""

import ctypes
import ctypes.util
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
import torch

from sglang.srt.mem_cache.storage.hf3fs.full_rolling_reader import open_reader
from sglang.srt.mem_cache.storage.hf3fs.full_window_queue import WINDOW
from .borrow_restore_windows import RestoreWindows
from sglang.srt.mem_cache.storage.hf3fs.full_page_store import COMPONENTS, PAGE
from sglang.srt.mem_cache.utils import get_hash_str, storage_namespace_seed

log = logging.getLogger(__name__)


class Staging:
    def __init__(self, dev, store, peer, views):
        from mooncake.engine import TransferEngine

        self.dev, self.store = dev, store
        self.peer = peer.get_session_id()
        self.engine = TransferEngine()
        self.send_lock = threading.Lock()
        torch.cuda.set_device(dev)
        if self.engine.initialize(
            peer.hostname,
            "P2PHANDSHAKE",
            "rdma",
            os.getenv("SGLANG_FULL_NIC_PREFIX", "mlx5_") + str(dev + 1),
        ):
            raise RuntimeError("Cannot initialize FULL inbound RNIC")
        self.lib = ctypes.CDLL(ctypes.util.find_library("cudart") or "libcudart.so.13")
        ordering = ctypes.c_int()
        if self.lib.cudaDeviceGetAttribute(ctypes.byref(ordering), 118, dev):
            raise RuntimeError("Cannot query GPUDirect ordering")
        self.flush = ordering.value < 100
        banks = len(store.readers)
        self.buffers = {}
        self.segments = []
        tables = {}
        for spec in COMPONENTS:
            buf = torch.empty(
                (banks * WINDOW, spec.payload), dtype=torch.uint8, pin_memory=True
            )
            if self.engine.register_memory(buf.data_ptr(), buf.numel()):
                raise RuntimeError("Cannot register FULL staging")
            self.buffers[spec.name] = buf
            tables[spec.name] = buf.numpy()
            offset = 0
            for gpu in views[spec.name]:
                size = gpu[0].nbytes
                if not gpu.is_contiguous() or gpu.device.index != dev:
                    raise ValueError(f"Invalid GPU buffer for {spec.name}")
                self.segments.append((buf.data_ptr() + offset, spec.payload, gpu, size))
                offset += size
            if offset != spec.payload:
                raise ValueError(f"Incorrect FULL geometry for {spec.name}")
        self.rows = [
            [
                {n: table[i].view() for n, table in tables.items()}
                for i in range(lane * WINDOW, (lane + 1) * WINDOW)
            ]
            for lane in range(banks)
        ]
        self.max_row = min(len(gpu) for _, _, gpu, _ in self.segments)
        self.bank_indices = [
            np.arange(i * WINDOW, (i + 1) * WINDOW, dtype=np.int64)
            for i in range(banks)
        ]

    def read(self, lane, keys):
        try:
            return self.store.readers[lane].read_into(
                keys, self.rows[lane][: len(keys)]
            )
        except BaseException:
            log.exception("Uncertain FULL disk completion")
            os._exit(90)

    def transfer(self, lane, keys, targets):
        rows = np.asarray(targets, dtype=np.int64)
        if np.any(rows <= 0) or np.any(rows >= self.max_row):
            raise ValueError("Invalid FULL destination row")
        count = self.read(lane, keys)
        if not count:
            return 0
        src, dst, sizes = [], [], []
        indices = self.bank_indices[lane][:count]
        for base, stride, gpu, size in self.segments:
            src.extend((base + indices * stride).tolist())
            dst.extend((gpu.data_ptr() + rows[:count] * size).tolist())
            sizes.extend([size] * count)
        with self.send_lock:
            try:
                torch.cuda.set_device(self.dev)
                if self.engine.batch_transfer_sync_write(
                    self.peer, src, dst, sizes, transport_hint="rdma"
                ):
                    raise RuntimeError("Unknown FULL transfer completion")
                if self.flush and self.lib.cudaDeviceFlushGPUDirectRDMAWrites(0, 100):
                    raise RuntimeError("FULL write not visible to GPU")
            except BaseException:
                log.exception("Uncertain FULL RNIC completion")
                os._exit(91)
        return count


class BorrowRestore:
    def __init__(self, scheduler, rank):
        self.rank, self.dev = rank, torch.cuda.current_device()
        self.pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
        self.prepare = ThreadPoolExecutor(1, thread_name_prefix="decode-full-prepare")
        self.init = self.prepare.submit(self.initialize)

    def initialize(self):
        from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
            get_mooncake_transfer_engine,
        )
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
            dsv4_low_ratio_regions,
        )

        torch.cuda.set_device(self.dev)
        views = {
            name.value: buffers
            for name, _, buffers, _ in dsv4_low_ratio_regions(self.pool, PAGE)
        }
        self.store = open_reader(self.rank)
        self.stage = Staging(
            self.dev, self.store, get_mooncake_transfer_engine(), views
        )
        self.windows = RestoreWindows(
            WINDOW, len(self.store.readers), self.stage.transfer
        )
        log.info(
            "BORROW_READER rank=%d mounts=4 windows=8 window_pages=128 pinned_pages=1024",
            self.rank,
        )

    def submit(self, req, loc, start, end, deadline):
        if not 0 <= start < end or start % PAGE or end % PAGE or len(loc) < end - start:
            raise ValueError("Invalid FULL restore span")
        pages = loc[: end - start : PAGE].contiguous()
        event = torch.cuda.Event()
        event.record()
        ready = Future()
        ready.set_running_or_notify_cancel()

        def prepare():
            try:
                self.init.result()
                event.synchronize()
                physical = pages.tolist()
                if any(p <= 0 or p % PAGE for p in physical):
                    raise ValueError("Unaligned FULL destination")
                seed = storage_namespace_seed(req.extra_key, req.cache_salt)
                keys = get_hash_str(req.origin_input_ids[:end], seed, page_size=PAGE)[
                    start // PAGE :
                ]
                job = self.windows.submit(keys, [p // PAGE for p in physical], deadline)
                job.add_done_callback(finish)
            except Exception as exc:
                ready.set_exception(exc)

        began = time.monotonic()

        def finish(job):
            try:
                count = job.result()
                log.info(
                    "BORROW_RESTORE rank=%d rid=%s pages=%d want=%d ready_ms=%.3f",
                    self.rank,
                    req.rid,
                    count,
                    (end - start) // PAGE,
                    (time.monotonic() - began) * 1000,
                )
                ready.set_result(count * PAGE)
            except Exception as exc:
                ready.set_exception(exc)

        self.prepare.submit(prepare)
        return ready
