"""Same eight rolling windows as Prefill, using only Decode's dedicated read mounts."""

import os
from pathlib import Path

from .full_window_queue import WindowQueue


class DecodeReader(WindowQueue):
    writable = False

    def read(self, keys):
        # Existing generic HiCache clients request owned byte buffers.
        from sglang.srt.mem_cache.storage.hf3fs.full_page_store import COMPONENTS

        result = []
        for start in range(0, len(keys), self.read_depth):
            batch = keys[start : start + self.read_depth]
            rows = [{c.name: bytearray(c.payload) for c in COMPONENTS} for _ in batch]
            count = self.read_into(batch, rows)
            result.extend(rows[:count])
            if count < len(batch):
                break
        return result


def open_reader(rank):
    from .full_pack import PackedPages, manifest
    from .full_page_store import FullPages, load_layout

    canonical = Path(os.environ.get("SGLANG_FULL_MOUNT", "/mnt/3fs"))
    mounts = [
        Path(s) for s in os.environ["SGLANG_FULL_READ_MOUNTS"].split(os.pathsep) if s
    ]
    if not mounts or len(set(mounts)) != len(mounts) or not 0 <= rank < 8:
        raise ValueError(
            "Expected unique read mounts and an attention DP rank in [0, 7]"
        )
    pack = Path(os.environ["SGLANG_FULL_PACK_ROOT"]).relative_to(canonical)
    old = Path(os.environ["SGLANG_FULL_ROOT"]).relative_to(canonical)
    readers = []
    try:
        for mount in mounts:
            if not mount.is_mount():
                raise OSError(f"Missing FULL read mount {mount}")
            manifest(mount / pack, load_layout(mount / old))
        for index in range(8):
            mount = mounts[(rank + index) % len(mounts)]
            old_root = mount / old
            readers.append(
                PackedPages(
                    old_root,
                    False,
                    lambda root=old_root: FullPages.open_legacy(root, False),
                    read_pack_root=mount / pack,
                )
            )
        return DecodeReader(readers)
    except BaseException:
        for reader in readers:
            reader.close()
        raise


from .full_page_backend import FullPageReader as BaseReader


class FullPageReader(BaseReader):
    prefetch_read_batch_pages = 2048

    def __init__(self, storage_config, kwargs):
        self.store = open_reader(storage_config.dp_rank)
        self.registered_pools = {}
