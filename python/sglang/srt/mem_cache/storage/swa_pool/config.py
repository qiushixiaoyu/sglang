"""Shared SWA agents use IPv4 control endpoints and one directory owner."""

import ipaddress
import json
import os
from pathlib import Path

NODES = {
    name: str(ipaddress.IPv4Address(address))
    for name, address in json.loads(os.environ["SGLANG_SWA_NODES"]).items()
}
DIRECTORY = os.environ["SGLANG_SWA_DIRECTORY_NODE"]
if DIRECTORY not in NODES or len(set(NODES.values())) != len(NODES):
    raise ValueError("Expected a directory owner and a unique address per SWA agent")
STATE = Path(os.environ["SGLANG_SWA_STATE_DIR"])
