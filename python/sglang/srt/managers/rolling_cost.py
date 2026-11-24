"""Calibrated warm single-rank costs in milliseconds, charged only for missing FULL pages."""

from dataclasses import dataclass
from math import isfinite

PAGE = 256
BANK_PAGES = 1024


def prefill(p):
    if p <= 0:
        return 0.0
    return 3.6657490685 + 0.0896989924 * min(p, 128) + 0.04575103095 * max(p - 128, 0)


def decode(p):
    if p <= 0:
        return 0.0
    return (
        3.6145343201
        + 0.09923400083 * min(p, 128)
        + 0.03261238474 * min(max(p - 128, 0), 896)
        + 0.02323658042 * max(p - 1024, 0)
    )


def prepare(hbm, missing):
    # Median of the key-chain scan for an existing HBM prefix, plus the measured
    # coordinate + hash curve for newly read pages. Interpolate at measured sizes.
    if missing <= 0:
        return 0.0
    points = (
        (0, 0.0),
        (4, 0.144),
        (128, 0.675),
        (512, 2.090),
        (2048, 11.288),
        (4096, 18.561),
    )
    for (x, y), (end, value) in zip(points, points[1:]):
        if missing <= end:
            break
    return y + (missing - x) * (value - y) / (end - x) + 0.0028 * hbm


@dataclass(frozen=True)
class Reservation:
    pages: int
    issued: float
    duration: float


def shared(p, reservations, now, cost):
    if not p:
        return 0.0
    # Without live completion counters, estimate remaining work from elapsed
    # reservation time. Only the next eight competing windows can be ahead
    # of a short newcomer. This is an admission estimate, not an I/O guarantee.
    ahead = 0.0
    for r in reservations:
        if r.duration > 0:
            left = max(0.0, min(1.0, 1.0 - 1000 * (now - r.issued) / r.duration))
            ahead += min(r.pages * left, max(p, BANK_PAGES))
    return cost(p + ahead)
