"""Versioned FULL pack storage. Old five-file publications remain readable."""

import json
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from sglang.srt.mem_cache.storage.hf3fs.full_page_store import COMPONENTS, load_layout

from .full_meta_client import Catalog

SIZE = 421888
CHUNK = 1048576
NAMES = tuple(c.name for c in COMPONENTS)
FORMAT = "sglang-full256-pack-v2"


def offset(slot):
    return slot // 2 * CHUNK + slot % 2 * SIZE


def manifest(root, legacy):
    cfg = json.loads((root / "pack.json").read_text())
    st = (root / "full.pack").stat()
    if (
        cfg["format"] != FORMAT
        or cfg["model_layout"] != legacy["model_layout"]
        or cfg["legacy_generation"] != legacy["generation"]
        or cfg["pages"] <= 0
        or cfg["file"] != [st.st_ino, st.st_size]
        or st.st_size != (cfg["pages"] + 1) // 2 * CHUNK
    ):
        raise ValueError("FULL pack geometry or generation mismatch")
    return cfg


class PackedPages:
    def __init__(self, root, writable, legacy_factory, *, read_pack_root=None):
        from hf3fs_full_pack import Batch, Buffers

        self.buffers = Buffers
        legacy = load_layout(root)
        if legacy["model_layout"] != os.environ["SGLANG_SWA_HOST_LAYOUT"]:
            raise ValueError("FULL storage model/layout namespace differs from worker")
        pack_root = read_pack_root or Path(os.environ["SGLANG_FULL_PACK_ROOT"])
        self.index = Catalog(legacy, pack_root)
        self.writable = writable
        self.debug = os.getenv("SGLANG_FULL_PACK_DEBUG") == "1"
        self.lanes = 1 if writable else int(os.getenv("SGLANG_FULL_PACK_LANES", "4"))
        if self.lanes not in (1, 4):
            raise ValueError("expected one or four pack lanes")
        self.read_depth = self.lanes * 32
        self.workers = (
            ThreadPoolExecutor(self.lanes, thread_name_prefix="full-pack")
            if self.lanes > 1
            else None
        )
        self.old = None
        self.legacy_factory = legacy_factory
        cfg = self.index.config
        self.rings = []
        try:
            for _ in range(self.lanes):
                self.rings.append(
                    Batch(
                        str(pack_root / "full.pack"),
                        cfg["file"][1],
                        SIZE,
                        8 if writable else 32,
                        not writable,
                        0,
                    )
                )
        except BaseException:
            self.close()
            raise

    def write_batch(self, keys, pages):
        if not self.writable:
            raise PermissionError("read-only FULL storage")
        if (
            not 1 <= len(keys) <= 8
            or len(set(keys)) != len(keys)
            or len(keys) != len(pages)
        ):
            raise ValueError("invalid batch")
        raw = [bytes.fromhex(k) for k in keys]
        if any(len(k) != 32 for k in raw):
            raise ValueError("invalid prefix key")
        values = []
        for page in pages:
            for component in COMPONENTS:
                value = page[component.name]
                if memoryview(value).nbytes != component.payload:
                    raise ValueError(f"Invalid FULL component size for {component.name}")
                values.append(value)
        buffers = self.buffers(values)
        ix = self.index.pack
        reservations = ix.reserve_batch(len(keys))
        sizes = self.rings[0].io(
            [offset(i) for i, _ in reservations], buffers, raw, self.debug
        )
        if len(sizes) != len(keys):
            raise OSError("unconfirmed pack writes; reservations retained")
        if any(size != SIZE for size in sizes):
            for slot, token in reservations:
                ix.discard(slot, token)
            raise OSError("short pack write")
        return ix.publish_batch(keys, reservations)

    def write(self, key, payloads):
        if self.index.lookup([key])[0] is not None:
            return False
        return self.write_batch([key], [payloads])[0]

    def _read_slots(self, slots, keys, rows):
        """Consume only caller-owned, ordered slots; finish all lanes before returning."""

        def lane(ring, start, end):
            return ring.io(
                [offset(s) for s in slots[start:end]],
                self.buffers([page[n] for page in rows[start:end] for n in NAMES]),
                [bytes.fromhex(k) for k in keys[start:end]],
                self.debug,
            )

        width = (len(slots) + self.lanes - 1) // self.lanes
        spans = [(i, min(i + width, len(slots))) for i in range(0, len(slots), width)]
        if self.workers is None:
            counts = lane(self.rings[0], *spans[0])
        else:
            jobs = []
            try:
                for ring, (i, j) in zip(self.rings, spans):
                    jobs.append(self.workers.submit(lane, ring, i, j))
                counts = [v for job in jobs for v in job.result()]
            finally:
                wait(jobs)
        if len(counts) != len(slots):
            raise OSError("unconfirmed pack reads")
        unchecked = counts.count(SIZE + 1)
        if unchecked:
            logging.getLogger(__name__).info(
                "FULL pack debug: %d pages have no payload digest", unchecked
            )
        return next(
            (i for i, v in enumerate(counts) if v not in (SIZE, SIZE + 1)), len(counts)
        )

    def read_into(self, keys, rows):
        if self.writable or len(keys) != len(rows) or len(keys) > self.read_depth:
            raise ValueError("invalid FULL host window")
        if not keys:
            return 0
        ticket = uuid.uuid4().bytes
        ix = self.index.pack
        slots = ix.acquire(keys, ticket)
        pos = 0
        while pos < len(keys):
            packed = slots[pos] >= 0
            end = next(
                (i for i in range(pos + 1, len(keys)) if (slots[i] >= 0) != packed),
                len(keys),
            )
            if packed:
                # An uncertain native completion deliberately keeps its source fenced.
                count = self._read_slots(slots[pos:end], keys[pos:end], rows[pos:end])
            else:
                if self.old is None:
                    self.old = self.legacy_factory()
                restored = self.old.read(keys[pos:end])
                count = len(restored)
                for row, page in zip(rows[pos:end], restored):
                    for n in NAMES:
                        memoryview(row[n]).cast("B")[:] = page[n]
            pos += count
            if pos != end:
                break
        ix.release(ticket)
        return pos

    def read(self, keys):
        pages = []
        for start in range(0, len(keys), self.read_depth):
            batch = keys[start : start + self.read_depth]
            rows = [{c.name: bytearray(c.payload) for c in COMPONENTS} for _ in batch]
            count = self.read_into(batch, rows)
            pages.extend(rows[:count])
            if count < len(batch):
                break
        return pages

    def close(self):
        if self.workers:
            self.workers.shutdown(wait=True)
        for ring in self.rings:
            ring.close()
        if self.old:
            self.old.close()
