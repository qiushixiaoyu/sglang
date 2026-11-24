"""Estimate both durable history movement and the eight-rank EXTEND occupation."""

import math
import os
import time
from .rolling_cost import decode, prepare, shared
from pathlib import Path

from sglang.srt.mem_cache.storage.hf3fs.full_meta_client import Catalog
from sglang.srt.mem_cache.storage.hf3fs.full_page_store import load_layout
from sglang.srt.managers.borrow_policy import Work, predict
from sglang.srt.managers.borrow_control import BUDGET_MS, PAGE


class Directory:
    def __init__(self):
        self.catalog = Catalog(load_layout(Path(os.environ["SGLANG_FULL_ROOT"])))

    def coverage(self, keys):
        if not keys:
            return []
        entries, legacy = self.catalog.sources(keys, timeout=0.08)
        if len(entries) != len(keys) or len(legacy) != len(keys):
            raise ValueError("Invalid durable prefix response")
        return [
            False if entry is not None and not flag else None
            for entry, flag in zip(entries, legacy)
        ]


def destination(states, assigned, n, coverage, calib, remaining_ms):
    best = None
    for rank, (active, ctx, free, swa, hbm) in states.items():
        stop = hbm // PAGE
        while stop < len(coverage) and coverage[stop] is not None:
            stop += 1
        hit = stop * PAGE
        held = assigned[rank]
        work = Work(n, hit)
        # Storage-restored FULL consumes additional device pages. Keep the whole
        # request allocation reserved until the worker acknowledges ownership.
        if (
            active + len(held) >= calib["max_requests"]
            or sum(w.rows for w, _, _ in held) + work.rows > calib["max_rows"]
            or Work(n, hbm).full + sum(full for _, full, _ in held) > free
            or (1 + len(held)) * 768 > swa
        ):
            continue
        pages = stop - hbm // PAGE
        prep = prepare(hbm // PAGE, pages)
        visible = shared(
            pages,
            (reservation for _, _, reservation in held if reservation),
            time.monotonic(),
            decode,
        )
        read = ready_ms = prep + visible
        if ready_ms >= remaining_ms:
            continue
        group = [[w for w, _, _ in members] for members in assigned]
        group[rank].append(work)
        gpu = predict(group, calib)
        if not math.isfinite(gpu) or gpu > BUDGET_MS:
            continue
        score = (gpu + ready_ms, active + len(held), ctx, rank)
        if best is None or score < best[0]:
            best = (
                score,
                rank,
                hit,
                Work(n, hbm).full,
                read,
                gpu,
                prep,
                visible,
                pages,
            )
    return best
