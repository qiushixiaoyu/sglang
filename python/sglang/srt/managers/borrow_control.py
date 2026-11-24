"""Single-host control log for the Decode group. KV and tokens never enter this DB."""

import os
import sqlite3
import time
from pathlib import Path
from uuid import uuid4

RANKS = 8
PAGE = 256
KEEP = int(os.environ.get("SGLANG_YOCO_PREFILL_KEEP", "132"))
PLAN_SECONDS = 1.0
BUDGET_MS = 500.0


def open_gate(prefill, decode):
    def ordinary(rows, role, exclusions):
        if len(rows) != RANKS or {r["dp_rank"] for r in rows} != set(range(RANKS)):
            raise ValueError("incomplete DP load snapshot")
        total = 0
        for r in rows:
            disagg = r["disaggregation"]
            if disagg["mode"] != role:
                raise ValueError("unexpected P/D role")
            waiting = r["num_waiting_reqs"] - sum(disagg[k] for k in exclusions)
            if waiting < 0:
                raise ValueError("inconsistent waiting counts")
            total += waiting + (r["num_running_reqs"] if role == "decode" else 0)
        return total

    p = ordinary(prefill, "prefill", ["prefill_bootstrap_queue_reqs"])
    d = ordinary(
        decode,
        "decode",
        [
            "decode_prealloc_queue_reqs",
            "decode_transfer_queue_reqs",
            "decode_retracted_queue_reqs",
        ],
    )
    return p > 16 and d < 112


class Control:
    def __init__(self, directory, *, initialize=False):
        path = Path(directory) / "borrow.sqlite"
        self.db = sqlite3.connect(path, timeout=2, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        if initialize:
            os.chmod(path, 0o600)
            self.db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS groups (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, opened REAL NOT NULL,
                    deadline REAL NOT NULL, state TEXT NOT NULL, submitted REAL,
                    started REAL, ended REAL);
                CREATE TABLE IF NOT EXISTS tickets (
                    rid TEXT PRIMARY KEY, gid INTEGER NOT NULL REFERENCES groups(id),
                    rank INTEGER NOT NULL, n INTEGER NOT NULL, hit INTEGER, durable INTEGER NOT NULL DEFAULT 0,
                    state TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS by_group ON tickets(gid,rank,state);
                CREATE INDEX IF NOT EXISTS by_state ON groups(state,id);
            """
            )

            if "durable" not in {
                row[1] for row in self.db.execute("PRAGMA table_info(tickets)")
            }:
                self.db.execute(
                    "ALTER TABLE tickets ADD COLUMN durable INTEGER NOT NULL DEFAULT 0"
                )

    def create(self, now):
        return self.db.execute(
            "INSERT INTO groups(opened,deadline,state) VALUES(?,?,'open')",
            (now, now + PLAN_SECONDS),
        ).lastrowid

    def offer(self, gid, rank, n, now, durable=0):
        if not 0 <= rank < RANKS or n <= 0:
            raise ValueError((rank, n))
        rid = "borrow-" + uuid4().hex
        added = self.db.execute(
            """INSERT INTO tickets(rid,gid,rank,n,durable,state)
            SELECT ?,id,?,?,?,'offered' FROM groups WHERE id=? AND state='open' AND deadline>?""",
            (rid, rank, n, durable, gid, now),
        ).rowcount
        return rid if added else None

    def ticket(self, rid):
        return self.db.execute(
            """SELECT t.*,g.state AS phase,g.deadline FROM tickets t
            JOIN groups g ON t.gid=g.id WHERE rid=?""",
            (rid,),
        ).fetchone()

    def begin_prepare(self, rid, rank, n):
        return (
            self.db.execute(
                """UPDATE tickets SET state='preparing' WHERE rid=?
            AND rank=? AND n=? AND state='offered' AND gid IN
            (SELECT id FROM groups WHERE state='open' AND deadline>?)""",
                (rid, rank, n, time.monotonic()),
            ).rowcount
            == 1
        )

    def ready(self, rid, rank, n, hit):
        return (
            self.db.execute(
                """UPDATE tickets SET state='ready',hit=?
            WHERE rid=? AND rank=? AND n=? AND state='preparing'
            AND gid IN (SELECT id FROM groups WHERE state='open' AND deadline>?)""",
                (hit, rid, rank, n, time.monotonic()),
            ).rowcount
            == 1
        )

    def cancel(self, rid):
        # After seal the group owns the request, including client disconnects.
        return (
            self.db.execute(
                """UPDATE tickets SET state='cancelled' WHERE rid=?
            AND state IN ('offered','preparing','ready') AND gid IN (SELECT id FROM groups WHERE state='open')""",
                (rid,),
            ).rowcount
            == 1
        )

    def seal(self, gid, accepted, now):
        """Atomic cut. A late READY or a cancelled request cannot re-enter."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self.db.executemany(
                """UPDATE tickets SET state='selected'
                WHERE rid=? AND gid=? AND state='ready'
                AND EXISTS (SELECT 1 FROM groups WHERE id=? AND state='open')""",
                [(rid, gid, gid) for rid in accepted],
            )
            self.db.execute(
                """UPDATE tickets SET state='cancelled' WHERE gid=?
                AND state IN ('ready','preparing','offered')""",
                (gid,),
            )
            chosen = self.db.execute(
                "SELECT count(*) FROM tickets WHERE gid=? AND state='selected'", (gid,)
            ).fetchone()[0]
            self.db.execute(
                "UPDATE groups SET state=?,submitted=? WHERE id=? AND state='open'",
                ("sealed" if chosen else "cancelled", now, gid),
            )
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return chosen

    def claim(self, now):
        row = self.db.execute(
            """UPDATE groups SET state='running',started=?
            WHERE id=(SELECT min(id) FROM groups WHERE state='sealed')
            RETURNING id""",
            (now,),
        ).fetchone()
        return row[0] if row else 0

    def members(self, gid, rank):
        return [
            r[0]
            for r in self.db.execute(
                "SELECT rid FROM tickets WHERE gid=? AND rank=? AND state='selected' ORDER BY rowid",
                (gid, rank),
            )
        ]

    def finish(self, gid, state, now):
        assert state in ("done", "failed")
        self.db.execute(
            "UPDATE groups SET state=?,ended=? WHERE id=? AND state='running'",
            (state, now, gid),
        )

    def expire_open(self, now):
        self.db.execute(
            """UPDATE groups SET state='cancelled' WHERE state='open' AND deadline<?""",
            (now,),
        )
