"""FDB metadata for fixed-lifetime FULL pages. A publication ID fences slot reuse."""

import json
import os
import struct
import time
import uuid
from dataclasses import dataclass

import fdb

fdb.api_version(730)

TTL_SECONDS = 3 * 24 * 60 * 60
U64 = struct.Struct(">Q")
RECORD = struct.Struct(">QQ16s")


def now_ms():
    return time.time_ns() // 1_000_000


@dataclass(frozen=True)
class Entry:
    slot: int
    deadline: int
    publication: bytes

    def encode(self):
        return RECORD.pack(self.slot, self.deadline, self.publication)

    @classmethod
    def decode(cls, value):
        return cls(*RECORD.unpack(value))


class PageIndex:
    def __init__(self, manifest, *, provision=False, migrate=False, ttl_seconds=TTL_SECONDS):
        if not 1 <= ttl_seconds <= TTL_SECONDS:
            raise ValueError("invalid FULL TTL")
        self.db = fdb.open(os.environ["SGLANG_FULL_FDB_CLUSTER"])
        self.db.options.set_transaction_timeout(5000)
        self.db.options.set_transaction_retry_limit(8)
        self.base = b"SGLANG-FULL256-V1\0" + bytes.fromhex(manifest["generation"])
        self.cap = manifest["pages"]
        encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        self.ttl_ms = self._open(self.db, encoded, provision, migrate, ttl_seconds * 1000)
        if migrate:
            while self._migrate_batch(self.db):
                pass

    @fdb.transactional
    def _open(self, tr, manifest, provision, migrate, ttl):
        meta, old, high = (self.base + k for k in (b"m", b"n", b"N"))
        config, cursor = self.base + b"T", self.base + b"M"
        stored = tr[meta].value
        versioned = b"FULL-TTL-v2\0" + manifest
        if stored == versioned:
            if tr[high].value is None or tr[config].value is None:
                raise RuntimeError("missing FULL TTL index or allocation watermark")
            if tr[cursor].value is not None and not migrate:
                raise RuntimeError("unfinished FULL TTL migration")
            return U64.unpack(tr[config].value)[0]
        if provision and stored is None and tr[old].value is None and tr[high].value is None:
            tr[high] = U64.pack(0)
        elif migrate and stored == manifest and tr[old].value is not None:
            # Old processes must first drain. Removing the old watermark also
            # prevents an accidentally restarted v1 writer from allocating.
            tr[high] = tr[old].value
            del tr[old]
            tr[cursor] = b""
            tr[self.base + b"D"] = U64.pack(now_ms() + ttl)
        else:
            raise RuntimeError("missing/incompatible FULL generation or offline migration required")
        tr[meta] = versioned
        tr[config] = U64.pack(ttl)
        return ttl

    def _expiry(self, entry):
        return self.base + b"e" + U64.pack(entry.deadline) + U64.pack(entry.slot)

    @fdb.transactional
    def _migrate_batch(self, tr):
        cursor = self.base + b"M"
        after = tr[cursor].value
        if after is None:
            return False
        prefix = self.base + b"k"
        rows = list(tr.get_range(after or prefix, prefix + b"\xff"*33, limit=128))
        if not rows:
            del tr[cursor]
            return False
        deadline = U64.unpack(tr[self.base + b"D"].value)[0]
        for row in rows:
            slot = U64.unpack(row.value)[0]
            if slot >= self.cap:
                raise ValueError("legacy FULL slot outside files")
            key = row.key[len(prefix):]
            entry = Entry(slot, deadline, uuid.uuid4().bytes)
            tr[row.key] = entry.encode()
            tr[self._expiry(entry)] = key
        tr[cursor] = rows[-1].key + b"\0"
        return True

    @fdb.transactional
    def _entries(self, tr, keys):
        values = [tr.snapshot[self.base + b"k" + bytes.fromhex(k)] for k in keys]
        entries = [Entry.decode(v.value) if v.value is not None else None for v in values]
        now = now_ms()
        return [e if e and e.deadline > now else None for e in entries]

    def entries(self, keys):
        return self._entries(self.db, keys)

    def lookup(self, keys):
        return [e.slot if e else None for e in self.entries(keys)]

    def _retire(self, tr, key, entry):
        del tr[self.base + b"k" + key]
        del tr[self._expiry(entry)]
        tr[self.base + b"f" + U64.pack(entry.slot)] = b""

    def _collect(self, tr, limit):
        prefix = self.base + b"e"
        until = prefix + U64.pack(now_ms()+1)
        # Regular range and key reads serialize this with competing collectors
        # and a same-key replacement. Ranges never scan live pages.
        rows = list(tr.get_range(prefix, until, limit=limit))
        for row in rows:
            raw = tr[self.base + b"k" + row.value].value
            if raw is None or self._expiry(Entry.decode(raw)) != row.key:
                raise RuntimeError("FULL expiry queue and live index disagree")
            self._retire(tr, row.value, Entry.decode(raw))
        return len(rows)

    @fdb.transactional
    def _reap(self, tr, limit):
        return self._collect(tr, limit)

    def reap(self, limit=128):
        if not 1 <= limit <= 512:
            raise ValueError("FULL GC batch must be 1..512")
        return self._reap(self.db, limit)

    @fdb.transactional
    def _reserve(self, tr, token):
        pending = self.base + b"w" + token
        reserved = tr[pending].value
        if reserved is not None:
            return U64.unpack(reserved)[0]
        free = self.base + b"f"
        available = list(tr.get_range_startswith(free, limit=1))
        if available:
            slot = available[0].key[len(free):]
            del tr[available[0].key]
        else:
            high = self.base + b"N"
            next_slot = U64.unpack(tr[high].value)[0]
            if next_slot >= self.cap:
                if not self._collect(tr, 1):
                    raise OSError("FULL capacity reached with no reusable slots")
                first = next(iter(tr.get_range_startswith(free, limit=1)))
                slot = first.key[len(free):]
                del tr[first.key]
            else:
                slot = U64.pack(next_slot)
                tr[high] = U64.pack(next_slot + 1)
        tr[pending] = slot
        return U64.unpack(slot)[0]

    def reserve(self):
        token = uuid.uuid4().bytes
        return self._reserve(self.db, token), token

    @fdb.transactional
    def _discard(self, tr, slot, token):
        pending = self.base + b"w" + token
        if tr[pending].value == U64.pack(slot):
            del tr[pending]
            tr[self.base + b"f" + U64.pack(slot)] = b""

    def discard(self, slot, token):
        """Caller has proved that all writes to this slot finished."""
        self._discard(self.db, slot, token)

    @fdb.transactional
    def _publish(self, tr, key, slot, token):
        live, pending = self.base + b"k" + key, self.base + b"w" + token
        previous = tr[live].value
        old = Entry.decode(previous) if previous is not None else None
        if tr[pending].value != U64.pack(slot):
            # A commit_unknown_result retry may see the reservation already consumed.
            return old is not None and old.publication == token
        now = now_ms()
        del tr[pending]
        if old is not None:
            if old.deadline > now:
                tr[self.base + b"f" + U64.pack(slot)] = b""
                return False
            self._retire(tr, key, old)
        entry = Entry(slot, now + self.ttl_ms, token)
        tr[live] = entry.encode()
        tr[self._expiry(entry)] = key
        return True

    def publish(self, key, slot, token):
        return self._publish(self.db, bytes.fromhex(key), slot, token)
