"""Local query socket owned by the physical DualPath controller."""

import json
import socket
import time
from pathlib import Path


class HintServer:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.addr = self.directory / "hints"
        self.addr.unlink(missing_ok=True)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind(str(self.addr))
        self.sock.setblocking(False)

    def poll(self, group):
        for _ in range(8):
            try:
                data, addr = self.sock.recvfrom(131072)
            except BlockingIOError:
                return
            if not isinstance(addr, str) or Path(addr).parent != self.directory:
                continue
            try:
                query = json.loads(data)
                n = query["length"]
                keys = query["keys"]
                if n <= 0 or n > 2097152 or len(keys) > (n - 1) // 256:
                    continue
                group.owner.refresh_load_budget()
                states = {}
                now = time.monotonic()
                for r in group.owner._active_workers:
                    ledger = group.ranks[r]
                    state = ledger.state()
                    # PD guard applies to transferred SWA only. A local EXTEND
                    # can rebuild SWA at the last complete FULL boundary.
                    hit = ledger.hints.prefix(keys, n, now, guard=0)
                    states[r] = [state.n, state.tokens, state.full, state.swa, hit]
                self.sock.sendto(json.dumps(states).encode(), addr)
            except (ValueError, KeyError, TypeError, OSError):
                continue
