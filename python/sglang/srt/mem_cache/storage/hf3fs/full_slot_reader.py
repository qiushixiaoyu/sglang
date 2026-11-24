"""Read a FULL pack directly into the registered component slots of the logical KV pool."""

import logging
from threading import RLock

import torch
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.storage.hf3fs.full_page_store import COMPONENTS, PAGE

from .full_cross_batch import dispatch, read_windows
from .full_rolling_reader import FullPageReader as WindowReader

LOG = logging.getLogger(__name__)
NAMES = tuple(PoolName(c.name) for c in COMPONENTS)
NAME_SET = frozenset(NAMES)
PAGE_BYTES = sum(c.payload for c in COMPONENTS)


class FullPageReader(WindowReader):
    def __init__(self, storage_config, kwargs):
        super().__init__(storage_config, kwargs)
        self._layout_lock = RLock()
        self._buffers = ()
        self._slots = None

    def _refresh_slots(self):
        """Called with the layout lock held. A row owns views of its backing tensors."""
        pools = [self.registered_pools[name] for name in NAMES]
        buffers = tuple(pool.kv_buffer for pool in pools)
        if self._slots is not None and all(
            buf is old for buf, old in zip(buffers, self._buffers)
        ):
            return self._slots
        self._buffers, self._slots = (), None
        tables = {}
        for spec, pool, buf in zip(COMPONENTS, pools, buffers):
            if (
                pool.layout != "page_first"
                or not pool.page_aligned_only
                or pool.slot_page_size != PAGE
                or not isinstance(buf, torch.Tensor)
                or buf.device.type != "cpu"
                or not buf.is_pinned()
                or not buf.is_contiguous()
                or buf.ndim < 2
                or buf.shape[0] == 0
            ):
                return None  # Let the existing general reader handle other layouts.
            table = buf.detach().view(torch.uint8).view(buf.shape[0], -1).numpy()
            if table.shape[1] != spec.payload:
                raise ValueError(
                    f"Unexpected FULL host row size for {spec.name}: {table.shape[1]}"
                )
            tables[spec.name] = table
        num_slots = min(len(table) for table in tables.values())
        slots = [
            {name: table[i] for name, table in tables.items()} for i in range(num_slots)
        ]
        self._buffers, self._slots = buffers, slots
        LOG.info(
            "FULL registered pinned host views slots=%d components=%d",
            num_slots,
            len(tables),
        )
        return slots

    def register_mem_host_pool_v2(self, host_pool, host_pool_name):
        with self._layout_lock:
            super().register_mem_host_pool_v2(host_pool, host_pool_name)
            if host_pool_name in NAMES:
                self._buffers, self._slots = (), None
                if all(name in self.registered_pools for name in NAMES):
                    self._refresh_slots()

    def destination_rows(self, keys, host_indices, transfers):
        # These four KV-derived components together are the entire logical main KV page.
        if len(transfers) != len(NAMES) or {t.name for t in transfers} != NAME_SET:
            return NotImplemented
        if host_indices.ndim != 1 or host_indices.numel() != len(keys) * PAGE:
            raise ValueError("Invalid FULL host indices")
        with self._layout_lock:
            slots = self._refresh_slots()
        if slots is None:
            return NotImplemented
        rows = []
        for offset in host_indices[::PAGE].tolist():
            slot, remainder = divmod(offset, PAGE)
            if remainder or not 0 <= slot < len(slots):
                raise ValueError(f"Invalid FULL host page offset: {offset}")
            rows.append(slots[slot])
        return rows

    def read_across_batches(self, operation, transfers, progress):
        if not operation.hash_value:
            return 0
        rows = self.destination_rows(
            operation.hash_value, operation.host_indices, transfers
        )
        if rows is NotImplemented:
            return NotImplemented
        return read_windows(
            self.store, operation, rows, self.prefetch_read_batch_pages, progress
        )

    def serve_prefetch_queue(self, controller, ack_class):
        return dispatch(controller, ack_class, len(self.store.readers))

    def read_kv_derived_batch(self, keys, host_indices, transfers):
        rows = self.destination_rows(keys, host_indices, transfers)
        if rows is NotImplemented:
            return NotImplemented
        try:
            count = self.store.read_into(keys, rows)
        except Exception:
            LOG.exception("FULL pack read failed")
            return 0
        if not 0 <= count <= len(keys):
            raise RuntimeError("Invalid FULL completion count")
        if count:
            LOG.info(
                "FULL pack read pages=%d payload_bytes=%d first_key=%s",
                count,
                count * PAGE_BYTES,
                keys[0],
            )
        return count
