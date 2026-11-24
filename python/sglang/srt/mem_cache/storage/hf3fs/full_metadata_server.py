"""One shared SGLang RankMetadata directory, serialized on one event loop."""

import asyncio
import fcntl
import os
import secrets
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

import orjson
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import ORJSONResponse

from .full_directory import Directory
from .rank_metadata import RankMetadata

root = Path(os.environ["SGLANG_FULL_META_STATE_DIR"])
file = Path(os.getenv("FULL_META_DB", root / "directory.sqlite"))
if not file.is_file():
    raise RuntimeError(
        "missing imported metadata; refusing to create an empty directory"
    )
owner = open(str(file) + ".lock", "a")
fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
db = sqlite3.connect(file, timeout=10)
db.execute("PRAGMA journal_mode=WAL")
db.execute("PRAGMA synchronous=FULL")
directory = Directory(db, RankMetadata)
auth = Path(os.environ["SGLANG_FULL_META_KEY_FILE"]).read_text().strip()
if len(auth) < 32:
    raise ValueError("Metadata key must have at least 32 characters")
(pack,) = [
    k
    for k, (cfg, _) in directory.layout.items()
    if cfg.get("format") == "sglang-full256-pack-v2"
]
legacy = directory.layout[pack][0]["legacy_generation"]
assert legacy in directory.layout


def ids(vals, size, limit):
    if (
        not isinstance(vals, list)
        or len(vals) > limit
        or any(
            not isinstance(v, str)
            or len(v) != size
            or len(bytes.fromhex(v)) != size // 2
            for v in vals
        )
    ):
        raise ValueError("invalid identifiers")


@asynccontextmanager
async def lifespan(app):
    async def reap():
        while True:
            try:
                n = directory.collect()
            except Exception:
                import logging

                logging.exception("FULL expiry failed")
                n = 0
            await asyncio.sleep(0.02 if n >= 512 else 1)

    task = asyncio.create_task(reap())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.post("/v1/{op}")
async def call(op: str, request: Request):
    if not secrets.compare_digest(request.headers.get("x-full-key", ""), auth):
        raise HTTPException(403)
    try:
        a = orjson.loads(await request.body())
        if op == "status":
            return ORJSONResponse(directory.status())
        gen = a["gen"]
        if gen not in directory.layout:
            raise ValueError("unknown FULL file generation")
        if op == "check":
            if directory.layout[gen][0] != a["manifest"]:
                raise ValueError("FULL manifest mismatch")
            return ORJSONResponse(True)
        directory.calls[op] += 1
        keys = a.get("keys", [])
        ids(keys, 64, 65536)
        if op in ("acquire", "release"):
            ids([a["ticket"]], 32, 1)
        if op == "sources":
            entries = directory.entries(pack, keys)
            missing = [i for i, e in enumerate(entries) if e is None]
            flags = [e is None for e in entries]
            for i, e in zip(
                missing, directory.entries(legacy, [keys[i] for i in missing])
            ):
                entries[i] = e
            val = [entries, flags]
        elif op == "entries":
            val = directory.entries(gen, keys)
        elif op == "acquire":
            val = directory.acquire(gen, keys, a["ticket"])
        elif op == "release":
            val = directory.release(gen, a["ticket"])
        elif op in ("reserve", "discard", "publish"):
            if gen != pack:
                raise ValueError("read-only legacy generation")
            if op == "reserve":
                tokens = a["tokens"]
                ids(tokens, 32, 8)
                if not tokens or len(set(tokens)) != len(tokens):
                    raise ValueError("invalid reservations")
                val = directory.reserve(gen, tokens)
            elif op == "publish":
                res = a["reservations"]
                ids([t for s, t in res], 32, 8)
                if (
                    not 1 <= len(keys) == len(res) <= 8
                    or len(set(keys)) != len(keys)
                    or len({s for s, t in res}) != len(res)
                ):
                    raise ValueError("invalid FULL publish batch")
                val = directory.publish(gen, keys, res)
            else:
                ids([a["token"]], 32, 1)
                val = directory.discard(gen, a["slot"], a["token"])
        else:
            raise HTTPException(404)
        return ORJSONResponse(val)
    except (KeyError, ValueError, TypeError) as e:
        raise HTTPException(400, detail=str(e)) from e
    except OverflowError as e:
        raise HTTPException(507, detail=str(e)) from e


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("FULL_META_BIND", "127.0.0.1"),
        port=int(os.getenv("FULL_META_PORT", "19876")),
        access_log=False,
        log_level="warning",
    )
