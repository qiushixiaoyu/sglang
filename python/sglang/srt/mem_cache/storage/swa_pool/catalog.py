"""Shared snapshot directory. A transaction decides visibility and grants a read pin."""

import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager

HEX = re.compile(r"[0-9a-f]{64}")
MAX_SIZE = 8 * 1024 * 1024


def validate_key(key):
    schema, boundary, prefix = key.split("/")
    if not HEX.fullmatch(schema) or not HEX.fullmatch(prefix):
        raise ValueError(
            "expected layout and prefix digests as 64 lowercase hex characters"
        )
    if not re.fullmatch(r"[1-9][0-9]{0,9}", boundary) or int(boundary) % 256:
        raise ValueError("snapshot boundary must be a positive multiple of 256")
    return key


class Catalog:
    def __init__(self, path, nodes, ttl=180):
        self.nodes = frozenset(nodes)
        self.ttl = ttl
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS agents(node TEXT PRIMARY KEY, epoch TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS snapshots(
                gen TEXT PRIMARY KEY, logical TEXT NOT NULL, owner TEXT NOT NULL,
                epoch TEXT NOT NULL, size INTEGER NOT NULL, digest TEXT NOT NULL,
                status TEXT NOT NULL, expires REAL);
            CREATE UNIQUE INDEX IF NOT EXISTS live_key ON snapshots(logical)
                WHERE status IN ('writing','ready');
            CREATE INDEX IF NOT EXISTS deadlines ON snapshots(status,expires);
            CREATE TABLE IF NOT EXISTS pins(
                ticket TEXT PRIMARY KEY, gen TEXT NOT NULL, node TEXT NOT NULL, epoch TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS pins_gen ON pins(gen);
        """)

    @contextmanager
    def transaction(self):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def join(self, node, epoch):
        if node not in self.nodes or not re.fullmatch("[0-9a-f]{32}", epoch):
            raise ValueError("invalid agent identity")
        # A per-node process lock excludes an older sidecar on the same machine.
        with self.transaction() as db:
            db.execute("INSERT OR REPLACE INTO agents VALUES (?,?)", (node, epoch))
            db.execute(
                "UPDATE snapshots SET status='retired' WHERE owner=? AND epoch<>?",
                (node, epoch),
            )
            db.execute("DELETE FROM pins WHERE node=? AND epoch<>?", (node, epoch))
        return {"joined": node}

    def operation(self, op, node, epoch, data):
        if op == "join":
            return self.join(node, epoch)
        with self.transaction() as db:
            if not db.execute(
                "SELECT 1 FROM agents WHERE node=? AND epoch=?", (node, epoch)
            ).fetchone():
                raise ValueError("unregistered agent session")
            now = time.time()
            db.execute(
                "UPDATE snapshots SET status='retired' WHERE status='ready' AND expires<=?",
                (now,),
            )
            if op in ("reserve", "acquire"):
                key = validate_key(data["key"])
                row = db.execute(
                    "SELECT * FROM snapshots WHERE logical=? AND status IN ('ready','writing')",
                    (key,),
                ).fetchone()
                if op == "reserve":
                    length, digest = data["size"], data["digest"]
                    if (
                        not isinstance(length, int)
                        or not 0 < length <= MAX_SIZE
                        or not HEX.fullmatch(digest)
                    ):
                        raise ValueError("invalid snapshot size or digest")
                    if row:
                        if row["size"] != length or row["digest"] != digest:
                            return {"result": "conflict"}
                        return dict(
                            result="exists" if row["status"] == "ready" else "busy",
                            **dict(row),
                        )
                    gen = uuid.uuid4().hex
                    db.execute(
                        "INSERT INTO snapshots VALUES(?,?,?,?,?,?,'writing',NULL)",
                        (gen, key, node, epoch, length, digest),
                    )
                    return {"result": "reserved", "gen": gen}
                if not row or row["status"] != "ready":
                    return {"result": "miss"}
                ticket = uuid.uuid4().hex
                db.execute(
                    "INSERT INTO pins VALUES(?,?,?,?)",
                    (ticket, row["gen"], node, epoch),
                )
                return dict(result="hit", ticket=ticket, **dict(row))
            if op in ("commit", "abort"):
                gen = data["gen"]
                row = db.execute(
                    "SELECT * FROM snapshots WHERE gen=? AND owner=? AND epoch=?",
                    (gen, node, epoch),
                ).fetchone()
                if not row:
                    return {"result": "obsolete"}
                if op == "commit":
                    if row["status"] == "ready":
                        return dict(result="published", **dict(row))
                    if row["status"] != "writing":
                        return {"result": "obsolete"}
                    expires = now + self.ttl
                    db.execute(
                        "UPDATE snapshots SET status='ready', expires=? WHERE gen=?",
                        (expires, gen),
                    )
                    return {
                        "result": "published",
                        "expires": expires,
                        "gen": gen,
                        "owner": node,
                    }
                db.execute(
                    "UPDATE snapshots SET status='retired' WHERE gen=? AND status='writing'",
                    (gen,),
                )
                return {"result": "aborted"}
            if op == "inspect":
                gen = data["gen"]
                state = db.execute(
                    "SELECT status FROM snapshots WHERE gen=?", (gen,)
                ).fetchone()
                pins = db.execute(
                    "SELECT count(*) FROM pins WHERE gen=?", (gen,)
                ).fetchone()[0]
                return {"status": state[0] if state else "absent", "pins": pins}
            if op == "release":
                # Keep release idempotent and scoped to the holder and immutable generation.
                own = (data["ticket"], data["gen"], node, epoch)
                removed = db.execute(
                    "DELETE FROM pins WHERE ticket=? AND gen=? AND node=? AND epoch=?",
                    own,
                ).rowcount
                if removed and data.get("invalid") is True:
                    db.execute(
                        "UPDATE snapshots SET status='retired' WHERE gen=? AND status='ready'",
                        (data["gen"],),
                    )
                return {"released": bool(removed)}
            raise ValueError("unknown operation")

    def garbage(self):
        with self.transaction() as db:
            db.execute(
                "UPDATE snapshots SET status='retired' WHERE status='ready' AND expires<=?",
                (time.time(),),
            )
            return [
                r[0]
                for r in db.execute("""SELECT gen FROM snapshots WHERE status='retired'
                    AND NOT EXISTS(SELECT 1 FROM pins WHERE pins.gen=snapshots.gen) ORDER BY rowid""")
            ]

    def collected(self, gen):
        with self.transaction() as db:
            db.execute("DELETE FROM snapshots WHERE gen=? AND status='retired'", (gen,))

    def stats(self):
        with self.lock:
            counts = dict(
                self.db.execute("SELECT status,count(*) FROM snapshots GROUP BY status")
            )
            return {
                "states": counts,
                "pins": self.db.execute("SELECT count(*) FROM pins").fetchone()[0],
                "agents": dict(self.db.execute("SELECT node,epoch FROM agents")),
                "ttl": self.ttl,
            }
