"""Client used by the router, pack reader/writer and archived five-file reader."""

import os
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

import orjson
import requests

local = threading.local()


def rpc(op, gen=None, timeout=5, **data):
    if not hasattr(local, "session") or local.pid != os.getpid():
        local.session = requests.Session()
        local.session.trust_env = False
        local.session.headers.update(
            {
                "x-full-key": Path(os.environ["SGLANG_FULL_META_KEY_FILE"])
                .read_text()
                .strip(),
                "content-type": "application/json",
            }
        )
        local.pid = os.getpid()
    resp = local.session.post(
        os.getenv("SGLANG_FULL_META_URL", "http://127.0.0.1:19876") + "/v1/" + op,
        data=orjson.dumps(dict(gen=gen, **data)),
        timeout=timeout,
    )
    if resp.status_code == 507:
        from .full_page_store import FullCapacityError

        raise FullCapacityError("No reusable FULL slots")
    resp.raise_for_status()
    return orjson.loads(resp.content)


@dataclass(frozen=True)
class Entry:
    slot: int
    deadline: int
    publication: bytes


class Index:
    def __init__(self, cfg):
        self.gen = cfg["generation"]
        self.cap = cfg["pages"]
        rpc("check", self.gen, manifest=cfg)

    def entries(self, keys):
        return [
            Entry(e[0], e[1], bytes.fromhex(e[2])) if e else None
            for e in rpc("entries", self.gen, keys=keys)
        ]

    def lookup(self, keys):
        return [e.slot if e else None for e in self.entries(keys)]

    def acquire(self, keys, ticket):
        return rpc("acquire", self.gen, keys=keys, ticket=ticket.hex())

    def release(self, ticket):
        return rpc("release", self.gen, ticket=ticket.hex())

    def reserve_batch(self, count):
        tokens = [uuid.uuid4().hex for _ in range(count)]
        return [
            (s, bytes.fromhex(t))
            for s, t in zip(
                rpc("reserve", self.gen, tokens=tokens), tokens, strict=True
            )
        ]

    def publish_batch(self, keys, reservations):
        return rpc(
            "publish",
            self.gen,
            keys=keys,
            reservations=[[s, t.hex()] for s, t in reservations],
        )

    def discard(self, s, t):
        return rpc("discard", self.gen, slot=s, token=t.hex())


class Catalog:
    def __init__(self, legacy, pack_root=None):
        from .full_pack import manifest

        self.config = manifest(
            pack_root or Path(os.environ["SGLANG_FULL_PACK_ROOT"]), legacy
        )
        self.pack = Index(self.config)
        self.old = Index(legacy)

    def sources(self, keys, timeout=5):
        return rpc("sources", self.pack.gen, keys=keys, timeout=timeout)

    def lookup(self, keys):
        entries, _ = self.sources(keys)
        return [e[0] if e else None for e in entries]
