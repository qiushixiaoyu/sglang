"""Immutable four-component FULL pages with a shared slot and a last-written marker."""

from concurrent.futures import ThreadPoolExecutor, wait
import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

CHUNK = 1 << 20
PAGE = 256


@dataclass(frozen=True)
class FileLayout:
    name: str
    payload: int
    stride: int

    @property
    def io_bytes(self):
        return (self.payload + 4095) // 4096 * 4096

    @property
    def per_chunk(self):
        return CHUNK // self.stride

    def offset(self, slot):
        block, position = divmod(slot, self.per_chunk)
        return block * CHUNK + position * self.stride

    def file_bytes(self, pages):
        return (pages + self.per_chunk - 1) // self.per_chunk * CHUNK


COMPONENTS = (
    FileLayout("deepseek_v4_c1", 149760, 148 * 1024),
    FileLayout("deepseek_v4_c2", 224640, 256 * 1024),
    FileLayout("deepseek_v4_c1_indexer", 17408, 20 * 1024),
    FileLayout("deepseek_v4_c2_indexer", 26112, 28 * 1024),
)
MARKER = FileLayout("complete", 4096, 4096)
FILES = COMPONENTS + (MARKER,)


def plan_capacity(disks):
    """Even placement over three disks per host; skew and in-flight I/O may hit the guard early."""
    if len(disks) != 6:
        raise ValueError("need both hosts' three disk reports")
    limits = []
    for d in disks:
        budget, used, free = (
            d[k] for k in ("budget_bytes", "allocated_bytes", "free_bytes")
        )
        if budget <= 0 or used < 0 or free < 0:
            raise ValueError("invalid disk report")
        limits.append(
            max(0, min((9 * budget - 1) // 10 - used, free - 128 * 2**30 - 1))
        )
    available = 3 * min(limits)
    low, high = 0, available // sum(f.payload for f in FILES) + 1
    while low + 1 < high:
        mid = (low + high) // 2
        if sum(f.file_bytes(mid) for f in FILES) <= available:
            low = mid
        else:
            high = mid
    return low


def load_layout(root):
    root = Path(root)
    manifest = json.loads((root / "layout.json").read_text())
    if manifest["format"] != "sglang-h20-full256-v1" or manifest["pages"] <= 0:
        raise ValueError("unrecognized FULL storage layout")
    if uuid.UUID(hex=manifest["generation"]).hex != manifest["generation"]:
        raise ValueError("invalid FULL storage generation")
    for f in FILES:
        st = (root / f.name).stat()
        if [st.st_ino, st.st_size] != manifest["files"][
            f.name
        ] or st.st_size != f.file_bytes(manifest["pages"]):
            raise RuntimeError(f"FULL file changed: {f.name}")
    return manifest


def marker(key, payloads):
    return (
        b"FULLv1\0\0"
        + bytes.fromhex(key)
        + b"".join(hashlib.sha256(payloads[f.name]).digest() for f in COMPONENTS)
    ).ljust(4096, b"\0")


class FullCapacityError(OSError):
    pass


class FullPages:
    def __init__(self, root, index, writable, rings):
        self.root, self.index, self.writable, self.rings = root, index, writable, rings
        self.read_workers = None
        self.read_depth = 8

    @classmethod
    def open(cls, root, writable):
        if os.getenv("SGLANG_FULL_PACK_ROOT"):
            from .full_pack import PackedPages
            return PackedPages(root, writable, lambda: cls.open_legacy(root, False))
        return cls.open_legacy(root, writable)

    @classmethod
    def open_legacy(cls, root, writable):
        from hf3fs_py_batch import Batch, Buffers

        if os.getenv("SGLANG_FULL_PACK_ROOT"):
            if writable:
                raise ValueError("Archived FULL generations are read-only")
            from .full_meta_client import Index as PageIndex
        else:
            from .full_page_index import PageIndex

        root = Path(root)
        config = load_layout(root)
        if config["model_layout"] != os.environ["SGLANG_SWA_HOST_LAYOUT"]:
            raise ValueError("FULL storage model/layout namespace differs from worker")
        index = PageIndex(config)
        depth = 8 if writable else int(os.getenv("SGLANG_FULL_READ_DEPTH", "8"))
        if depth not in (8, 16, 32, 64):
            raise ValueError("unsupported FULL read depth")
        rings = {}
        try:
            for f in FILES:
                ring = Batch(
                    str(root / f.name),
                    f.file_bytes(config["pages"]),
                    f.io_bytes,
                    depth,
                    not writable,
                    f.payload,
                    existing_only=True,
                )
                rings[f.name] = ring
        except BaseException:
            for ring in rings.values():
                ring.close()
            raise
        store = cls(root, index, writable, rings)
        store.read_depth = depth
        store.read_workers = None
        if not writable and os.getenv("SGLANG_FULL_PARALLEL_READ") == "1":
            store.read_workers = ThreadPoolExecutor(max_workers=len(FILES), thread_name_prefix="full-read")
        store.buffers = Buffers
        return store

    def _io(self, f, slots, buffers):
        return self.rings[f.name].io(
            [f.offset(i) for i in slots], self.buffers(buffers)
        )

    def write(self, key, payloads):
        if not self.writable:
            raise PermissionError("Prefill is a read-only consumer")
        if len(bytes.fromhex(key)) != 32 or set(payloads) != {
            f.name for f in COMPONENTS
        }:
            raise ValueError("invalid FULL key or component set")
        if any(memoryview(payloads[f.name]).nbytes != f.payload for f in COMPONENTS):
            raise ValueError("invalid FULL component length")
        if self.index.lookup([key])[0] is not None:
            return False
        slot, token = self.index.reserve()
        # Returned CQEs (including a short one) have been drained. A native
        # exception may leave I/O outstanding: retain that reservation on disk.
        for f in FILES:
            value = marker(key, payloads) if f == MARKER else payloads[f.name]
            if self._io(f, [slot], [value]) != [f.payload]:
                self.index.discard(slot, token)
                raise OSError(f"incomplete write: {f.name}")
        return self.index.publish(key, slot, token)

    def write_batch(self, keys, pages):
        """Write up to eight independent immutable pages, publishing only after every CQE."""

        if not self.writable:
            raise PermissionError("Prefill is a read-only consumer")
        raw_keys = [bytes.fromhex(k) for k in keys]
        if not 1 <= len(keys) <= 8 or len(keys) != len(pages) or len(set(raw_keys)) != len(keys):
            raise ValueError("invalid FULL batch size or duplicate keys")
        component_names = {f.name for f in COMPONENTS}
        for key, page in zip(raw_keys, pages):
            if len(key) != 32 or set(page) != component_names:
                raise ValueError("invalid FULL key or components")
            if any(memoryview(page[f.name]).nbytes != f.payload for f in COMPONENTS):
                raise ValueError("invalid FULL component length")
        # The caller has already checked that these keys are missing. A competing
        # publisher can still win; publish_batch resolves that race transactionally.
        seals = [marker(k, page) for k, page in zip(keys, pages)]
        try:
            reservations = self.index.reserve_batch(len(keys))
        except FullCapacityError:
            # Close to capacity, retain single-page prefix progress.
            return [self.write(k, page) for k, page in zip(keys, pages)]
        slots = [slot for slot, _ in reservations]
        for f in FILES:
            values = seals if f == MARKER else [page[f.name] for page in pages]
            counts = self._io(f, slots, values)
            if len(counts) != len(slots):
                raise OSError(f"unconfirmed FULL completions: {f.name}")
            if any(n != f.payload for n in counts):
                # All CQEs are present; earlier component calls also drained.
                # An exception from _io instead leaves the reservations fenced.
                for slot, token in reservations:
                    self.index.discard(slot, token)
                raise OSError(f"incomplete write: {f.name}")
        return self.index.publish_batch(keys, reservations)

    def _read_component(self, component, slots):
        values = [bytearray(component.payload) for _ in slots]
        counts = self._io(component, slots, values)
        if len(counts) != len(slots):
            raise OSError("missing read completions")
        hashes = None if component == MARKER else [hashlib.sha256(value).digest() for value in values]
        return counts, values, hashes

    def _parallel_read(self, keys, before):
        slots = [entry.slot for entry in before]
        futures = {}
        try:
            for component in FILES:
                futures[component] = self.read_workers.submit(self._read_component, component, slots)
            columns = {component: job.result() for component, job in futures.items()}
        finally:
            wait(futures.values())
        after = self.index.entries(keys)
        pages = []
        for i, key in enumerate(keys):
            if before[i] != after[i] or any(columns[f][0][i] != f.payload for f in FILES):
                break
            seal = b"FULLv1\0\0" + bytes.fromhex(key) + b"".join(columns[f][2][i] for f in COMPONENTS)
            if columns[MARKER][1][i] != seal.ljust(MARKER.payload, b"\0"):
                break
            pages.append({f.name: columns[f][1][i] for f in COMPONENTS})
        return pages

    def read(self, keys):
        """Return whole pages only; callers stop their prefix at the first failure."""
        if self.writable:
            raise PermissionError("writer has no read rings")
        result = []
        for start in range(0, len(keys), self.read_depth):
            batch = keys[start : start + self.read_depth]
            before = self.index.entries(batch)
            indices = [entry.slot if entry else None for entry in before]
            n = next((i for i, s in enumerate(indices) if s is None), len(indices))
            if n and self.read_workers is not None:
                good = self._parallel_read(batch[:n], before[:n])
                result.extend(good)
                if len(good) < len(batch):
                    break
                continue
            if n:
                pages = [{} for _ in range(n)]
                valid = [True] * n
                for f in FILES:
                    values = [bytearray(f.payload) for _ in range(n)]
                    counts = self._io(f, indices[:n], values)
                    if len(counts) != n:
                        raise OSError("missing read completions")
                    for i, (size, value) in enumerate(zip(counts, values)):
                        valid[i] &= size == f.payload
                        pages[i][f.name] = value
                # Buffers are now private CPU copies. Recheck the publication ID
                # and TTL after I/O, including same-key, same-slot ABA reuse.
                after = self.index.entries(batch[:n])
                for i, page in enumerate(pages):
                    if before[i] != after[i]:
                        return result
                    seal = page.pop(MARKER.name)
                    if not valid[i] or seal != marker(batch[i], page):
                        return result
                    result.append(page)
            if n < len(batch):
                break
        return result

    def close(self):
        if self.read_workers is not None:
            self.read_workers.shutdown(wait=True)
        for ring in self.rings.values():
            ring.close()
