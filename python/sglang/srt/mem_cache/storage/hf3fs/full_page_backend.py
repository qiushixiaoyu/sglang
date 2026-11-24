"""Read committed FULL pages through HiCache and publish accepted pages on Decode."""

import logging
import os
import time
from functools import lru_cache

import torch
from sglang.srt.mem_cache.hicache_storage import HiCacheStorage, PoolTransferResult
from sglang.srt.mem_cache.utils import get_hash_str, storage_namespace_seed

from .full_page_store import COMPONENTS, PAGE, FullPages

logger = logging.getLogger(__name__)
NAMES = {f.name for f in COMPONENTS}


class FullPageReader(HiCacheStorage):
    read_only = True

    def __init__(self, storage_config, kwargs):
        self.store = FullPages.open(os.environ["SGLANG_FULL_ROOT"], False)
        self.registered_pools = {}

    def register_mem_host_pool_v2(self, host_pool, host_pool_name):
        if host_pool_name.value in NAMES:
            f = next(f for f in COMPONENTS if f.name == host_pool_name.value)
            sample = host_pool.get_dummy_flat_data_page()
            if sample.numel() * sample.element_size() != f.payload:
                raise ValueError(f"FULL reader layout mismatch for {f.name}")
        super().register_mem_host_pool_v2(host_pool, host_pool_name)

    def batch_exists(self, keys, extra_info=None):
        count = 0
        for i in range(0, len(keys), 128):
            try:
                slots = self.store.index.lookup(keys[i : i + 128])
            except Exception:
                logger.exception("FULL index lookup failed after %d pages", count)
                return count
            for slot in slots:
                if slot is None:
                    return count
                count += 1
        return count

    def exists(self, key):
        return self.batch_exists([key]) == 1

    def batch_exists_v2(self, keys, pool_transfers=None, extra_info=None):
        names = {t.name.value for t in pool_transfers or ()}
        n = self.batch_exists(keys) if names == NAMES else 0
        return PoolTransferResult(n, {t.name: n for t in pool_transfers or ()})

    def batch_get_v1(self, keys, host_indices, extra_info=None):
        # The primary host pool is logical. Marker and payload bytes are verified
        # together below, before the controller can count any page as completed.
        count = self.batch_exists(keys, extra_info)
        return [i < count for i in range(len(keys))]

    def batch_get_v2(self, transfers, extra_info=None):
        by_name = {t.name.value: t for t in transfers}
        result = {t.name: [False] * len(t.keys) for t in transfers}
        if set(by_name) != NAMES:
            return result
        keys = list(transfers[0].keys)
        if any(
            list(t.keys) != keys or len(t.host_indices) != len(keys) * PAGE
            for t in transfers
        ):
            return result
        locations = {t.name: t.host_indices[::PAGE].tolist() for t in transfers}
        for start in range(0, len(keys), 8):
            try:
                pages = self.store.read(keys[start : start + 8])
            except Exception as e:
                logger.warning("FULL read incomplete after %d pages: %s", start, e)
                break
            for i, page in enumerate(pages, start):
                for t in transfers:
                    pool = self.registered_pools[t.name]
                    pool.set_from_flat_data_page(
                        locations[t.name][i],
                        torch.frombuffer(page[t.name.value], dtype=torch.uint8),
                    )
                for t in transfers:
                    result[t.name][i] = True
            if pages:
                logger.info(
                    "FULL 3FS verified read pages=%d payload_bytes=%d first_key=%s",
                    len(pages),
                    len(pages) * sum(f.payload for f in COMPONENTS),
                    keys[start],
                )
            if len(pages) < min(8, len(keys) - start):
                break
        return result

    def get(self, *args, **kwargs):
        raise NotImplementedError("FULL reads require four component pools")

    batch_get = get

    def set(self, *args, **kwargs):
        raise PermissionError("FULL Prefill backend is read-only")

    batch_set = batch_set_v1 = batch_set_v2 = set

    def close(self):
        self.store.close()


@lru_cache(maxsize=1)
def _writer(root):
    return FullPages.open(root, True)


def write_committed_full(req, processor):
    root = os.environ.get("SGLANG_FULL_ROOT")
    if not root or req.kv.req_pool_idx is None:
        return
    end = min(
        req.owned_kv_len(),
        max(
            len(req.origin_input_ids),
            len(req.origin_input_ids) + len(req.output_ids_through_stop) - 1,
        ),
    )
    count = end // PAGE
    first = getattr(req, "_full_pages_written", 0)
    if first >= count or time.monotonic() < getattr(req, "_full_retry_at", 0):
        return
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
        dsv4_low_ratio_regions,
    )

    try:
        writer = _writer(root)
        pool = processor.token_to_kv_pool_allocator.get_kvcache()
        if not hasattr(pool, "_full_export_views"):
            views = {
                name.value: buffers
                for name, _, buffers, _ in dsv4_low_ratio_regions(pool, PAGE)
            }
            if set(views) != NAMES:
                raise ValueError("expected the four H20 FULL component pools")
            for f in COMPONENTS:
                if sum(b[0].nbytes for b in views[f.name]) != f.payload:
                    raise ValueError(f"FULL writer geometry mismatch for {f.name}")
            pool._full_export_views = views
        seed = (
            req._full_last_hash
            if first
            else storage_namespace_seed(req.extra_key, req.cache_salt)
        )
        lo, hi = first * PAGE, count * PAGE
        ids = req.origin_input_ids
        tokens = list(ids[lo:hi])
        if hi > len(ids):
            tokens.extend(
                req.output_ids_through_stop[max(0, lo - len(ids)) : hi - len(ids)]
            )
        keys = get_hash_str(tokens, seed, page_size=PAGE)
        table = processor.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        # Only the completed logical pages may be read before the allocator releases them.
        for start in range(0, len(keys), 64):
            batch = keys[start : start + 64]
            slots = writer.index.lookup(batch)
            for i, (key, existing) in enumerate(zip(batch, slots), first + start):
                if existing is None:
                    loc = table[i * PAGE : (i + 1) * PAGE].long()
                    if not torch.equal(
                        loc, loc[0] + torch.arange(PAGE, device=loc.device)
                    ):
                        raise ValueError("FULL GPU page is not contiguous")
                    base = int(loc[0])
                    if base <= 0 or base % PAGE:
                        raise ValueError("FULL GPU page is not aligned")
                    row = base // PAGE
                    data = {
                        name: torch.cat(
                            [b[row].view(torch.uint8).reshape(-1) for b in bufs]
                        )
                        .cpu()
                        .numpy()
                        for name, bufs in pool._full_export_views.items()
                    }
                    if writer.write(key, data):
                        logger.info(
                            "FULL Decode committed boundary=%d key=%s",
                            (i + 1) * PAGE,
                            key,
                        )
                req._full_pages_written = i + 1
                req._full_last_hash = key
    except Exception:
        req._full_retry_at = time.monotonic() + 1
        logger.exception(
            "FULL Decode write incomplete; cached prefix stops at page %d",
            getattr(req, "_full_pages_written", 0),
        )
