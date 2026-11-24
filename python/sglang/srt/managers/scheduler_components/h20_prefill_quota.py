"""Per-rank Prefill budget using the COMM5 H20 local non-FFN time fit."""

from math import isfinite
from sglang.srt.managers import prefill_calibration as calibration

from sglang.srt.model_executor import yoco_prefill

from sglang.srt.model_executor import yoco_prefill


def row_cost_ms(history: int, rows: int) -> float:
    q = rows / 1024
    c = history / 1024
    return (
        59.4335868 * min(q, 2)
        + 58.5786042 * max(q - 2, 0)
        + 0.0756300833 * q * c
        + 0.00424685978 * c
    )


def chunk_cost_ms(total, prefix, new, replay):
    history = max(0, prefix - replay)
    cfg = calibration.current()
    if cfg is not None:
        if new + replay <= 0:
            return 0.
        tail = yoco_prefill.chunk_rows(total, history, prefix + new)[0] if yoco_prefill.KEEP else 0
        return calibration.compute(cfg, history, new + replay, tail)
    cost = row_cost_ms(history, new + replay)
    if yoco_prefill.KEEP and new > 0:
        tail, _ = yoco_prefill.chunk_rows(total, history, prefix + new)
        # The old non-FFN fit approximates the 20 full-row layers plus the C1
        # writer. Use its marginal row cost for the 20 query-side layers until
        # both stages have independent hardware calibration.
        ctx = prefix + new - tail
        cost += row_cost_ms(ctx, tail) - row_cost_ms(ctx, 0)
    return cost


class H20PrefillQuota:
    def __init__(self, budget_ms: float, page_size: int):
        if not isfinite(budget_ms) or budget_ms <= 0:
            raise ValueError("H20 prefill budget must be finite and positive")
        self.remaining_ms = budget_ms - calibration.overhead()
        self.page_size = page_size
        self.empty = True

    def limit(self, cap: int, prefix: int, pending: int, replay: int) -> int:
        """Return an additional-token limit. The caller already reserved replay rows."""
        def fits(n):
            return chunk_cost_ms(prefix + pending, prefix, n, replay) <= self.remaining_ms

        if fits(min(cap, pending)):
            return cap
        # Partial chunks must end on an absolute page boundary. Cached prefixes
        # and continuations in this deployment start at page boundaries.
        lo = prefix // self.page_size
        hi = (prefix + min(cap, pending)) // self.page_size
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits(mid * self.page_size - prefix):
                lo = mid
            else:
                hi = mid - 1
        count = max(0, lo * self.page_size - prefix)
        if self.empty and count == 0:
            return min(cap, self.page_size)
        return count

    def charge(self, prefix: int, rows: int, replay: int, total=None) -> None:
        self.remaining_ms -= chunk_cost_ms(prefix + rows if total is None else total, prefix, rows, replay)
        self.empty = False
