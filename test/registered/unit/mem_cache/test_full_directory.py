import json
import sqlite3
from sglang.srt.mem_cache.storage.hf3fs.full_directory import Directory, SCHEMA
from sglang.srt.mem_cache.storage.hf3fs.rank_metadata import RankMetadata


def test_full_page_lifecycle():
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    p = "pack"
    l = "legacy"
    with db:
        for gen, cfg in (
            (p, dict(format="sglang-full256-pack-v2", pages=2)),
            (l, dict(pages=2)),
        ):
            db.execute("INSERT INTO config VALUES(?,?,0,1000)", (gen, json.dumps(cfg)))
    t = [2000]
    clock = lambda: t[0]

    def start():
        return Directory(db, RankMetadata, clock)

    d = start()
    assert d.reserve(p, ["x", "y"]) == [0, 1]
    assert d.reserve(p, ["x", "y"]) == [0, 1]
    assert d.entries(p, ["a"]) == [None]
    assert d.publish(p, ["a"], [(0, "x")]) == [True]
    assert d.publish(p, ["a"], [(0, "x")]) == [True]
    assert d.publish(p, ["a"], [(1, "y")]) == [False]
    assert d.acquire(p, ["a"], "r") == d.acquire(p, ["a"], "r2") == [0]
    assert d.acquire(p, ["a"], "r") == [0]
    t[0] += 1001
    assert d.entries(p, ["a"]) == [None]
    assert d.collect() == 1
    assert d.reserve(p, ["z"]) == [1]
    d.release(p, "r")
    d.release(p, "r")
    d.collect()
    try:
        d.reserve(p, ["q"])
        raise AssertionError("reused leased slot")
    except OverflowError:
        pass
    d.release(p, "r2")
    d.collect()
    assert d.reserve(p, ["q"]) == [0]
    assert d.publish(p, ["b"], [(0, "q")]) == [True]
    d.acquire(p, ["b"], "outstanding")
    d = start()
    assert d.entries(p, ["b"])[0][0] == 0
    t[0] += 1001
    d.collect()
    d.release(p, "outstanding")
    d.discard(p, 1, "invalid")
    try:
        d.reserve(p, ["next"])
        raise AssertionError("unsafe reuse after metadata restart")
    except OverflowError:
        pass
    d.discard(p, 1, "z")
    assert d.reserve(p, ["next"]) == [1]
