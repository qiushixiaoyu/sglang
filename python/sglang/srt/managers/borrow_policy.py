"""Whole-group wall-time placement. Calibration coefficients are specific to the profiled H20 Decode group."""

from dataclasses import dataclass
import math

from .borrow_control import BUDGET_MS, KEEP, PAGE


@dataclass(frozen=True)
class Work:
    length: int
    hit: int

    def __post_init__(self):
        if not 0 <= self.hit < self.length or self.hit % PAGE:
            raise ValueError((self.length, self.hit))

    @property
    def rows(self):
        return self.length - self.hit + min(KEEP, self.hit)

    @property
    def full(self):
        return ((self.length - self.hit + PAGE - 1) // PAGE + 1) * PAGE

    @property
    def tail(self):
        return min(KEEP, self.rows)


def features(ranks, calib):
    c = calib["local"]
    local = []
    front = tail = 0
    for requests in ranks:
        cost = 0.0
        for w in requests:
            q, h, t = w.rows / 1024, (w.length - w.rows) / 1024, w.tail / 1024
            cost += (
                c["f_short"] * min(q, 2)
                + c["f_long"] * max(0.0, q - 2)
                + c["f_history"] * h * q
                + c["tail"] * t
                + c["tail_history"] * t * (w.length - w.tail) / 1024
            )
            front += w.rows
            tail += w.tail
        local.append(cost)
    # Per-layer maxima from actual top-k routing histograms of short EXTEND batches.
    busiest = hotspot = 0.0
    for layer, (ep_share, expert_share) in enumerate(calib["expert_shares"]):
        rows = front if layer < 20 else tail
        busiest += rows * ep_share / 1024
        hotspot += rows * expert_share / 1024
    return (1.0, max(local, default=0.0), busiest, hotspot, sum(bool(v) for v in ranks))


def predict(ranks, calib):
    if len(calib["weights"]) != 5:
        raise ValueError("expected five group wall-time coefficients")
    return sum(x * w for x, w in zip(features(ranks, calib), calib["weights"])) + calib["margin_ms"]


def choose(states, assigned, n, calib, *, forced=None):
    if not calib or not calib.get("heldout_count"):
        return None
    if not all(math.isfinite(v) and v >= 0 for v in (*calib["weights"], calib["margin_ms"])):
        raise ValueError("invalid wall-time fit")
    if len(calib["expert_shares"]) != 40 or any(
        not (0 <= expert <= ep <= 1) for ep, expert in calib["expert_shares"]
    ):
        raise ValueError("invalid expert placement distribution")
    candidates = []
    for rank, (count, tokens, full, swa, hit) in states.items():
        if forced is not None and rank != forced:
            continue
        held = assigned[rank]
        work = Work(n, hit)
        if (
            count + len(held) >= calib["max_requests"]
            or work.full + sum(w.full for w in held) > full
            or (1 + len(held)) * 768 > swa
            or work.rows + sum(w.rows for w in held) > calib["max_rows"]
        ):
            continue
        group = [[*group] for group in assigned]
        group[rank].append(work)
        ms = predict(group, calib)
        if math.isfinite(ms) and ms <= BUDGET_MS:
            candidates.append((ms, count + len(held), tokens + sum(w.length for w in held), rank))
    return min(candidates)[-1] if candidates else None
