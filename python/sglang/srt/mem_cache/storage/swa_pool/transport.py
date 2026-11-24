"""Store payloads have immutable generation keys, in a private RDMA-only master."""

import os

from mooncake.store import MooncakeDistributedStore, ReplicateConfig

from .config import DIRECTORY, NODES

MASTER = os.environ.get("SGLANG_SWA_MASTER", NODES[DIRECTORY] + ":19761")
NIC = os.environ["SGLANG_SWA_RDMA_DEVICES"]
SEGMENT_BYTES = int(os.getenv("SGLANG_SWA_SEGMENT_BYTES", "100000000000"))


def physical(gen):
    return "swa-pool-v1/" + gen


class Transport:
    def __init__(self, node):
        self.ip = NODES[node]
        self.store = MooncakeDistributedStore()
        rc = self.store.setup(
            self.ip + ":19764",
            "P2PHANDSHAKE",
            SEGMENT_BYTES,
            64 * 1024 * 1024,
            "rdma",
            NIC,
            MASTER,
        )
        if rc:
            raise RuntimeError(f"Mooncake RDMA setup returned {rc}")
        self.segment = self.store.get_hostname()

    def write(self, gen, payload):
        policy = ReplicateConfig()
        policy.replica_num = 1
        policy.preferred_segments = [self.segment]
        name = physical(gen)
        rc = self.store.put(name, payload, policy)
        if rc:
            raise RuntimeError(f"Mooncake put returned {rc}")
        copies = self.store.get_replica_desc(name)
        if len(copies) != 1 or not copies[0].is_memory_replica():
            raise RuntimeError("expected one DRAM replica")
        endpoint = (
            copies[0].get_memory_descriptor().buffer_descriptor.transport_endpoint
        )
        if endpoint.split(":")[0] != self.ip:
            raise RuntimeError(f"local placement unavailable, observed {endpoint}")
        return endpoint

    def read(self, gen):
        return self.store.get(physical(gen))

    def remove(self, gen):
        key = physical(gen)
        # Presence probes refresh Mooncake's lease, including after a denied
        # removal. Use Remove's terminal status directly to avoid starving GC.
        object_not_found = -704
        rc = self.store.remove(key, False)
        return rc in (0, object_not_found)
