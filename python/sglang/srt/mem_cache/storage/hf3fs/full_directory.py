"""Shared SGLang FULL directory. Lookup, acquire and release operate in RAM."""

import json
import time
import uuid
from collections import Counter, deque

SCHEMA = """
CREATE TABLE config(gen TEXT PRIMARY KEY, manifest TEXT NOT NULL, high INTEGER NOT NULL, ttl INTEGER NOT NULL);
CREATE TABLE state(id INTEGER PRIMARY KEY CHECK(id=1), boot INTEGER NOT NULL, drained INTEGER NOT NULL);
INSERT INTO state VALUES(1,0,1);
CREATE TABLE slots(gen TEXT NOT NULL, s INTEGER NOT NULL, state TEXT NOT NULL,
                   k TEXT, deadline INTEGER, pub TEXT, era INTEGER NOT NULL DEFAULT 0,
                   PRIMARY KEY(gen,s), UNIQUE(gen,k)) WITHOUT ROWID;
CREATE INDEX waiting ON slots(gen,state,s);
CREATE INDEX pending_tokens ON slots(gen,pub) WHERE state='pending';
CREATE INDEX expiring ON slots(deadline) WHERE state='live';
"""


def clock_ms():
    return time.time_ns() // 1_000_000


class Directory:
    def __init__(self, db, rank_type, clock=clock_ms):
        self.db = db
        self.clock = clock
        self.layout = {}
        self.tables = {}
        self.details = {}
        self.readers = Counter()
        self.tickets = {}
        self.releasable = deque()
        self.calls = Counter()
        self.instance = uuid.uuid4().hex
        prev, drained = db.execute("SELECT boot,drained FROM state").fetchone()
        self.era = prev + 1
        self.fence = 0 if drained else self.era
        with db:
            if drained:
                db.execute("UPDATE slots SET state='free' WHERE state='held'")
            db.execute("UPDATE state SET boot=?,drained=0", (self.era,))
        for gen, raw, high, ttl in db.execute("SELECT * FROM config"):
            cfg = json.loads(raw)
            self.layout[gen] = (cfg, ttl)
            self.tables[gen] = rank_type(0)
            for slot, key, deadline, pub in db.execute(
                "SELECT s,k,deadline,pub FROM slots WHERE gen=? AND state='live'",
                (gen,),
            ):
                self.tables[gen].key_to_index[key] = slot
                self.details[gen, slot] = (deadline, pub)
        if len(self.layout) != 2:
            raise RuntimeError("expected the packed and legacy FULL generations")

    def entries(self, gen, keys):
        now = self.clock()
        found = self.tables[gen].get_page_indices(keys)
        result = []
        for slot in found:
            detail = self.details.get((gen, slot))
            result.append(
                [slot, *detail] if detail is not None and detail[0] > now else None
            )
        return result

    def acquire(self, gen, keys, ticket):
        identity = (gen, ticket)
        if identity in self.tickets:
            saved_keys, slots = self.tickets[identity]
            if saved_keys != keys:
                raise ValueError("read ticket reused for different keys")
            return slots
        slots = [e[0] if e is not None else -1 for e in self.entries(gen, keys)]
        self.tickets[identity] = (keys, slots)
        self.readers.update((gen, s) for s in set(slots) if s >= 0)
        return slots

    def release(self, gen, ticket):
        held = self.tickets.pop((gen, ticket), None)
        if held:
            for s in set(held[1]):
                if s < 0:
                    continue
                key = (gen, s)
                self.readers[key] -= 1
                if not self.readers[key]:
                    del self.readers[key]
                    if key not in self.details:
                        self.releasable.append(key)
        return True

    def reserve(self, gen, tokens):
        cfg = self.layout[gen][0]
        if cfg.get("format") != "sglang-full256-pack-v2":
            raise ValueError("legacy generation is read only")
        pending = dict(
            self.db.execute(
                "SELECT pub,s FROM slots WHERE gen=? AND state='pending' AND pub IN ("
                + ",".join("?" for _ in tokens)
                + ")",
                (gen, *tokens),
            )
        )
        if pending:
            if len(pending) != len(tokens):
                raise ValueError("partial reservation retry")
            return [pending[t] for t in tokens]
        with self.db:
            slots = [
                r[0]
                for r in self.db.execute(
                    "SELECT s FROM slots WHERE gen=? AND state='free' LIMIT ?",
                    (gen, len(tokens)),
                )
            ]
            high = self.db.execute(
                "SELECT high FROM config WHERE gen=?", (gen,)
            ).fetchone()[0]
            end = high + len(tokens) - len(slots)
            if end > cfg["pages"]:
                raise OverflowError("no available FULL slots")
            slots.extend(range(high, end))
            self.db.execute("UPDATE config SET high=? WHERE gen=?", (end, gen))
            self.db.executemany(
                "INSERT OR REPLACE INTO slots(gen,s,state,pub,era) VALUES(?,?,'pending',?,?)",
                [(gen, s, t, self.era) for s, t in zip(slots, tokens)],
            )
        return slots

    def discard(self, gen, slot, token):
        with self.db:
            self.db.execute(
                "UPDATE slots SET state='free',pub=NULL WHERE gen=? AND s=? AND state='pending' AND pub=?",
                (gen, slot, token),
            )
        return True

    def retire(self, gen, s):
        era = self.db.execute(
            "SELECT era FROM slots WHERE gen=? AND s=?", (gen, s)
        ).fetchone()[0]
        state = "held" if self.readers[gen, s] or era < self.fence else "free"
        self.db.execute(
            "UPDATE slots SET state=?,k=NULL,deadline=NULL,pub=NULL WHERE gen=? AND s=?",
            (state, gen, s),
        )

    def publish(self, gen, keys, reservations):
        now = self.clock()
        deadline = now + self.layout[gen][1]
        changes = []
        result = []
        with self.db:
            for k, (s, t) in zip(keys, reservations, strict=True):
                previous = self.tables[gen].key_to_index.get(k)
                info = self.details.get((gen, previous))
                row = self.db.execute(
                    "SELECT state,pub FROM slots WHERE gen=? AND s=?", (gen, s)
                ).fetchone()
                if row != ("pending", t):
                    result.append(bool(info and previous == s and info[1] == t))
                    continue
                if info and info[0] > now:
                    self.db.execute(
                        "UPDATE slots SET state='free',pub=NULL WHERE gen=? AND s=?",
                        (gen, s),
                    )
                    result.append(False)
                    continue
                if previous is not None:
                    self.retire(gen, previous)
                self.db.execute(
                    "UPDATE slots SET state='live',k=?,deadline=?,era=? WHERE gen=? AND s=?",
                    (k, deadline, self.era, gen, s),
                )
                changes.append((k, s, t, previous))
                result.append(True)
        for k, s, t, previous in changes:
            if previous is not None:
                del self.details[gen, previous]
            self.details[gen, s] = (deadline, t)
            self.tables[gen].confirm_write([(k, s)], [])
        return result

    def collect(self, limit=512):
        expired = list(
            self.db.execute(
                "SELECT gen,s,k FROM slots WHERE state='live' AND deadline<=? "
                "ORDER BY deadline LIMIT ?",
                (self.clock(), limit),
            )
        )
        with self.db:
            for _ in range(min(len(self.releasable), limit)):
                gen, s = self.releasable.popleft()
                if not self.readers[gen, s]:
                    self.db.execute(
                        "UPDATE slots SET state='free' WHERE gen=? AND s=? AND state='held' AND era>=?",
                        (gen, s, self.fence),
                    )
            for gen, s, k in expired:
                self.retire(gen, s)
        for gen, s, k in expired:
            del self.tables[gen].key_to_index[k]
            del self.details[gen, s]
        return len(expired)

    def status(self):
        return dict(
            instance=self.instance,
            boot=self.era,
            prior_slots_fenced=bool(self.fence),
            generations={g: len(t.key_to_index) for g, t in self.tables.items()},
            leases=len(self.tickets),
            pinned_slots=len(self.readers),
            calls=dict(self.calls),
        )
