"""Fence both old allocator manifests once all original workers and collectors have stopped."""

import argparse
import json
import os
from pathlib import Path
import sqlite3
import fdb

fdb.api_version(730)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    file = parser.parse_args().database.resolve(strict=True)
    db = fdb.open(os.environ["SGLANG_FULL_FDB_CLUSTER"])
    cfg = sqlite3.connect(file.as_uri() + "?mode=ro", uri=True)
    configs = [
        (g, json.loads(c)) for g, c in cfg.execute("SELECT gen,manifest FROM config")
    ]
    cfg.close()
    if len(configs) != 2:
        raise ValueError("Expected two imported generations")

    @fdb.transactional
    def fence(tr):
        for generation, obj in configs:
            base = b"SGLANG-FULL256-V1\0" + bytes.fromhex(generation)
            k = base + b"m"
            normal = (
                b"FULL-TTL-v2\0"
                + json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
            )
            guarded = b"FULL-MIGRATED-SGLANG-METADATA-v1\0" + normal
            value = tr[k].value
            if value == guarded:
                continue
            if value != normal:
                raise RuntimeError("old generation manifest mismatch")
            if any(
                list(tr.get_range_startswith(base + t, limit=1))
                for t in (b"L", b"p", b"q")
            ):
                raise RuntimeError("old reader not drained")
            tr[k] = guarded

    fence(db)
    print(
        "both original allocator manifests fenced; all original slot records preserved"
    )


if __name__ == "__main__":
    main()
