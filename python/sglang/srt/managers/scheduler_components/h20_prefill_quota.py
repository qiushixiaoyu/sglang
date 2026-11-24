"""Per-rank Prefill budget using the COMM5 H20 local non-FFN time fit."""

from math import isfinite


def row_cost_ms(history: int, rows: int) -> float:
    q = rows / 1024
    c = history / 1024
    return (
        59.4335868 * min(q, 2)
        + 58.5786042 * max(q - 2, 0)
        + 0.0756300833 * q * c
        + 0.00424685978 * c
    )


class H20PrefillQuota:
    def __init__(self, budget_ms: float, page_size: int):
        if not isfinite(budget_ms) or budget_ms <= 0:
            raise ValueError("H20 prefill budget must be finite and positive")
        self.remaining_ms = budget_ms - 12.5269723
        self.page_size = page_size
        self.empty = True

    def limit(self, cap: int, prefix: int, pending: int, replay: int) -> int:
        """Return an additional-token limit. The caller already reserved replay rows."""
        history = max(0, prefix - replay)

        def fits(n):
            return row_cost_ms(history, n + replay) <= self.remaining_ms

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

    def charge(self, prefix: int, rows: int, replay: int) -> None:
        self.remaining_ms -= row_cost_ms(max(0, prefix - replay), rows + replay)
        self.empty = False
