"""Estimate one rank's target-attention time after assigning a new request."""

from functools import lru_cache
import json
import os
from pathlib import Path


@lru_cache(maxsize=1)
def coefficients():
    path = (
        Path(os.environ["SGLANG_ATTENTION_CALIBRATION"])
        if "SGLANG_ATTENTION_CALIBRATION" in os.environ
        else Path(os.environ["SGLANG_DUALPATH_CONTROL"]).with_name(
            "attention-calibration.json"
        )
    )
    model = json.loads(path.read_text())
    assert model["features"] == ["1", "N", "S/16384", "C/16384"]
    weights = tuple(model["coeff"])
    assert (
        len(weights) == 4
        and all(0 <= w < 1000 for w in weights)
        and sum(weights[1:]) > 0
    )
    return weights


def projected(state, length, coef):
    base, seq, history, capped = coef
    return (
        base
        + seq * (state.n + 1)
        + history * (state.tokens + length) / 16384
        + capped * (state.capped + min(length, 16384)) / 16384
    )


def choose(states, length, next_rank, width, allocation, hits=None):
    full, swa = allocation
    peers = [r for r, s in states.items() if s.full >= full and s.swa >= swa]
    if not peers:
        return None, "defer"
    coef = coefficients()
    rank = min(
        peers,
        key=lambda r: (
            projected(states[r], length, coef),
            -(hits or {}).get(r, 0),
            states[r].n,
            (r - next_rank) % width,
        ),
    )
    return rank, "attention"
