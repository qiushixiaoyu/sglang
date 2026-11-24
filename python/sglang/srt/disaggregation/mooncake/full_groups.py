"""Completion ranges are relative to the registered direct-HBM transfer, scoped by a fresh nonce."""

from secrets import token_hex
import threading
import time


class Gate:
    def __init__(self):
        self.event = threading.Event()
        self.accepted = False
        self.last_arrival = None
        self.trace_nonce = None

    def resolve(self, success):
        if not self.event.is_set():
            self.accepted = success
            self.event.set()

    def wait(self):
        return self.event.wait(timeout=120) and self.accepted


class Receipt:
    def __init__(self, prefix, size):
        self.nonce = token_hex(16).encode("ascii")
        self.prefix = prefix
        self.size = size
        self.seen = bytearray(size)
        self.contiguous = self.offered = prefix
        self.gate = Gate()

    def notify(self, nonce, sender, start, count):
        # Protocol v1 explicitly negotiates DP attention TP1, CP1, PP1 with one
        # real peer. Other layouts keep request-level completion.
        if (
            nonce != self.nonce
            or sender != 0
            or count <= 0
            or start < 0
            or start + count > self.size
        ):
            return
        self.seen[start : start + count] = b"\1" * count
        i = self.contiguous - self.prefix
        while i < self.size and self.seen[i]:
            i += 1
        if i == self.size and self.gate.last_arrival is None:
            self.gate.last_arrival = time.monotonic()
        self.contiguous = self.prefix + i
