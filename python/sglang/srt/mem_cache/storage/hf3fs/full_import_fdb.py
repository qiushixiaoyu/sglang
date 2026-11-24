"""Offline import of both FDB generations to the metadata server's local state."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from .full_directory import SCHEMA
from .full_pack import manifest
from .full_page_index import PageIndex, Entry, U64
from .full_page_store import load_layout


def scan(db, prefix):
    start = prefix
    while True:
        # Separate bounded transactions are safe after the writers and collectors have drained.
        chunk = list(db.get_range(start, prefix + b"\xff" * 64, limit=2048))
        if not chunk:
            return
        for item in chunk:
            yield item.key[len(prefix) :], item.value
        start = chunk[-1].key + b"\0"


def rows(ix, tag):
    for key, data in scan(ix.db, ix.base + tag):
        if tag == b"k":
            e = Entry.decode(data)
            yield e.slot, "live", key.hex(), e.deadline, e.publication.hex()
        elif tag == b"f":
            yield U64.unpack(key)[0], "free", None, None, None
        else:
            yield U64.unpack(data)[0], "pending", None, None, key.hex()


def transfer(dest):
    legacy = load_layout(os.environ["SGLANG_FULL_ROOT"])
    packed = manifest(Path(os.environ["SGLANG_FULL_PACK_ROOT"]), legacy)
    with dest:
        for cfg in (legacy, packed):
            ix = PageIndex(cfg)
            for suffix in (b"L", b"p", b"q"):
                if list(ix.db.get_range_startswith(ix.base + suffix, limit=1)):
                    raise RuntimeError(f"source still has {suffix!r} lease state")
            high = U64.unpack(ix.db[ix.base + b"N"])[0]
            gen = cfg["generation"]
            dest.execute(
                "INSERT INTO config VALUES(?,?,?,?)",
                (gen, json.dumps(cfg, sort_keys=True), high, ix.ttl_ms),
            )
            for tag, state, order in (
                (b"k", "live", "k"),
                (b"f", "free", "s"),
                (b"w", "pending", "pub"),
            ):
                digest = hashlib.sha256()
                n = 0
                block = []
                for row in rows(ix, tag):
                    if not 0 <= row[0] < high:
                        raise ValueError("slot outside source watermark")
                    digest.update(
                        json.dumps(row, separators=(",", ":")).encode() + b"\n"
                    )
                    block.append((gen, *row))
                    n += 1
                    if len(block) == 2048:
                        dest.executemany(
                            "INSERT INTO slots(gen,s,state,k,deadline,pub) VALUES(?,?,?,?,?,?)",
                            block,
                        )
                        block.clear()
                dest.executemany(
                    "INSERT INTO slots(gen,s,state,k,deadline,pub) VALUES(?,?,?,?,?,?)",
                    block,
                )
                actual = hashlib.sha256()
                for row in dest.execute(
                    "SELECT s,state,k,deadline,pub FROM slots WHERE gen=? AND state=? ORDER BY "
                    + order,
                    (gen, state),
                ):
                    actual.update(
                        json.dumps(row, separators=(",", ":")).encode() + b"\n"
                    )
                if actual.digest() != digest.digest():
                    raise ValueError("Imported rows differ from source")
                print(
                    json.dumps(
                        dict(
                            generation=gen,
                            state=state,
                            count=n,
                            watermark=high,
                            ttl_ms=ix.ttl_ms,
                            sha256=digest.hexdigest(),
                        )
                    ),
                    flush=True,
                )
            if (
                dest.execute(
                    "SELECT count(*) FROM slots WHERE gen=?", (gen,)
                ).fetchone()[0]
                > high
            ):
                raise ValueError("Invalid slot watermark")
    if dest.execute("PRAGMA integrity_check").fetchone() != ("ok",):
        raise ValueError("Invalid imported database")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    a = parser.parse_args()
    final = a.database
    if final.exists():
        raise FileExistsError(final)
    final.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    fd, name = tempfile.mkstemp(
        dir=final.parent, prefix=final.name + ".", suffix=".tmp"
    )
    os.close(fd)
    tmp = Path(name)
    con = sqlite3.connect(tmp)
    try:
        con.executescript(SCHEMA)
        transfer(con)
        con.close()
        os.link(tmp, final)
        fd = os.open(final.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        con.close()
        tmp.unlink(missing_ok=True)
