"""Create a fresh, generation-bound FULL pack and a local metadata database."""

import argparse
import json
import os
import sqlite3
import uuid
from pathlib import Path

from .full_directory import SCHEMA
from .full_page_store import CHUNK, FILES, PAGE


def sparse(path, length):
    with path.open("xb") as stream:
        stream.truncate(length)
        return [os.fstat(stream.fileno()).st_ino, length]


def provision(root, state, pages, layout):
    if pages <= 0 or not layout:
        raise ValueError("Positive page count and a model layout identifier required")
    # Both must be new. Never initialize an empty directory against existing KV.
    root.mkdir(mode=0o700)
    state.mkdir(mode=0o700)
    legacy_root = root / "legacy"
    pack_root = root / "packed"
    legacy_root.mkdir(mode=0o700)
    pack_root.mkdir(mode=0o700)
    legacy = dict(
        format="sglang-h20-full256-v1",
        generation=uuid.uuid4().hex,
        pages=1,
        model_layout=layout,
        page_tokens=PAGE,
        files={f.name: sparse(legacy_root / f.name, f.file_bytes(1)) for f in FILES},
    )
    packed = dict(
        format="sglang-full256-pack-v2",
        generation=uuid.uuid4().hex,
        pages=pages,
        model_layout=layout,
        legacy_generation=legacy["generation"],
        file=sparse(pack_root / "full.pack", (pages + 1) // 2 * CHUNK),
    )
    (legacy_root / "layout.json").write_text(json.dumps(legacy))
    (pack_root / "pack.json").write_text(json.dumps(packed))
    db = sqlite3.connect(state / "directory.sqlite")
    try:
        db.executescript(SCHEMA)
        with db:
            db.executemany(
                "INSERT INTO config VALUES(?,?,0,?)",
                [
                    (cfg["generation"], json.dumps(cfg), 72 * 3600 * 1000)
                    for cfg in (legacy, packed)
                ],
            )
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="New directory under the mounted 3FS filesystem",
    )
    parser.add_argument(
        "--state",
        required=True,
        type=Path,
        help="New directory on local durable storage",
    )
    parser.add_argument("--pages", required=True, type=int)
    parser.add_argument("--model-layout", required=True)
    args = parser.parse_args()
    raw = Path("/proc/self/mountinfo").read_text().splitlines()
    matches = [
        line.split(" - ", 1)
        for line in raw
        if args.root.resolve().is_relative_to(Path(line.split()[4]))
    ]
    if (
        not matches
        or "3fs"
        not in " ".join(
            max(matches, key=lambda m: len(m[0].split()[4]))[1].split()[:2]
        ).lower()
    ):
        parser.error("--root must lie within a mounted 3FS filesystem")
    provision(args.root, args.state, args.pages, args.model_layout)
