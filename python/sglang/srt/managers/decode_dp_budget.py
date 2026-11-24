"""Rank-local logical load plus assignments still in transit to the scheduler."""
from dataclasses import dataclass


@dataclass
class DecodeRankBudget:
    count: int = 0
    tokens: int = 0
    sent: int = 0
    sent_tokens: int = 0
    received: int = 0
    received_tokens: int = 0
    timestamp: float = 0.0
    running_limit: int = 0

    def refresh(self, snapshot):
        if snapshot.timestamp <= self.timestamp or snapshot.decode_assigned_reqs is None:
            return
        self.timestamp = snapshot.timestamp
        self.running_limit = snapshot.max_running_requests
        self.count = snapshot.decode_assigned_reqs
        self.tokens = snapshot.decode_logical_tokens
        self.received = snapshot.decode_received_reqs
        self.received_tokens = snapshot.decode_received_prompt_tokens

    def reserve(self, prompt_len):
        self.sent += 1
        self.sent_tokens += prompt_len

    def outstanding(self):
        # Both receipt counters and the live queue totals refer to the same
        # scheduler snapshot. A stale report cannot erase an unreceived send.
        return (
            self.count + self.sent - self.received,
            self.tokens + self.sent_tokens - self.received_tokens,
        )


class DecodeDPBudget:
    def __init__(self, size: int):
        self.ranks = [DecodeRankBudget() for _ in range(size)]
        self.next_rank = 0

    def choose(self, active: list[int], prompt_len: int) -> int:
        if not active:
            raise RuntimeError("No active decode worker")
        loads = {r: self.ranks[r].outstanding() for r in active}
        mean_count = (sum(n for n, _ in loads.values()) + 1) / len(active)
        mean_tokens = max(1, (sum(t for _, t in loads.values()) + prompt_len) / len(active))
        # Increase in normalized sum of squared deviations after placement.
        # The square of the incoming length and both new means are independent
        # of the candidate, so only the two cross terms affect the minimum.
        def score(rank):
            count, tokens = loads[rank]
            return (count / mean_count**2 + tokens * prompt_len / mean_tokens**2,
                    (rank - self.next_rank) % len(self.ranks))
        eligible = [r for r in active if not self.ranks[r].running_limit
                    or loads[r][0] < self.ranks[r].running_limit]
        return min(eligible or active, key=score)

    def record_send(self, rank: int, prompt_len: int):
        self.ranks[rank].reserve(prompt_len)
        self.next_rank = (rank + 1) % len(self.ranks)
