"""Local binary snapshot API; authenticated inter-node RPC carries metadata only."""

import argparse
import fcntl
import hashlib
import hmac
import json
import logging
import os
import re
import signal
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from .catalog import MAX_SIZE, Catalog, validate_key
from .config import DIRECTORY, NODES, STATE
from .transport import NIC, SEGMENT_BYTES, Transport

DIRECTORY_PORT, LOCAL_PORT = 19763, 19765
HTTP = build_opener(ProxyHandler({}))


class Agent:
    def __init__(self, node):
        self.node, self.epoch = node, uuid.uuid4().hex
        self.secret = Path(os.environ["SGLANG_SWA_KEY_FILE"]).read_text().strip()
        if len(self.secret) < 32:
            raise ValueError("SWA key must be at least 32 characters")
        self.transport = Transport(node)
        self.stopping = threading.Event()
        self.catalog = (
            Catalog(STATE / "catalog.sqlite", NODES) if node == DIRECTORY else None
        )

    def rpc(self, op, fields):
        if self.catalog:
            return self.catalog.operation(op, self.node, self.epoch, fields)
        data = json.dumps(
            dict(node=self.node, epoch=self.epoch, fields=fields)
        ).encode()
        req = Request(
            f"http://{NODES[DIRECTORY]}:{DIRECTORY_PORT}/{op}",
            data=data,
            headers={"Authorization": "Bearer " + self.secret},
        )
        with HTTP.open(req, timeout=8) as resp:
            return json.load(resp)

    def put(self, key, payload):
        info = dict(
            key=key, size=len(payload), digest=hashlib.sha256(payload).hexdigest()
        )
        reserved = self.rpc("reserve", info)
        if reserved["result"] == "exists":
            return 200, {
                "result": "exists",
                "gen": reserved["gen"],
                "owner": reserved["owner"],
                "expires": reserved["expires"],
            }
        if reserved["result"] != "reserved":
            return 409, {"result": reserved["result"]}
        gen = reserved["gen"]
        try:
            endpoint = self.transport.write(gen, payload)
            reply = self.rpc("commit", {"gen": gen})
            if reply["result"] != "published":
                raise RuntimeError("reservation superseded")
        except Exception:
            # Aborting an already-committed generation is a no-op after an uncertain reply.
            self.rpc("abort", {"gen": gen})
            raise
        return 201, dict(reply, endpoint=endpoint)

    def collect(self):
        while not self.stopping.is_set():
            try:
                for gen in self.catalog.garbage():
                    if self.transport.remove(gen):
                        self.catalog.collected(gen)
                        logging.info("collected generation=%s", gen)
            except Exception:
                logging.exception("collection will retry")
            self.stopping.wait(0.5)


class Server(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = False


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def log_message(self, fmt, *args):
        pass

    def body(self, limit):
        size = int(self.headers.get("Content-Length", "-1"))
        if not 0 <= size <= limit:
            raise ValueError("invalid request size")
        data = self.rfile.read(size)
        if len(data) != size:
            raise ValueError("short request body")
        return data

    def reply(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def run_request(self, verb):
        agent = self.server.agent
        try:
            if self.server.directory:
                if not hmac.compare_digest(
                    self.headers.get("Authorization", ""), "Bearer " + agent.secret
                ):
                    return self.reply(403, {})
                if verb != "POST":
                    return self.reply(405, {})
                args = json.loads(self.body(2048))
                if NODES.get(args["node"]) != self.client_address[0]:
                    return self.reply(403, {})
                return self.reply(
                    200,
                    agent.catalog.operation(
                        self.path[1:], args["node"], args["epoch"], args["fields"]
                    ),
                )
            if verb == "GET" and self.path == "/health":
                return self.reply(
                    200,
                    {
                        "node": agent.node,
                        "segment": agent.transport.segment,
                        "segment_bytes": SEGMENT_BYTES,
                        "nic": NIC,
                        "directory": agent.catalog.stats() if agent.catalog else None,
                    },
                )
            # Generation IDs are opaque; diagnostics are available only on loopback.
            if verb == "GET" and self.path.startswith("/v1/record/"):
                gen = self.path.removeprefix("/v1/record/")
                if not re.fullmatch(r"[0-9a-f]{32}", gen):
                    raise ValueError("invalid generation")
                return self.reply(200, agent.rpc("inspect", {"gen": gen}))
            if verb == "GET" and self.path.startswith("/v1/presence/"):
                from .transport import physical

                gen = self.path.removeprefix("/v1/presence/")
                if not re.fullmatch(r"[0-9a-f]{32}", gen):
                    raise ValueError("invalid generation")
                return self.reply(
                    200, {"exists": agent.transport.store.is_exist(physical(gen))}
                )
            if not self.path.startswith("/v1/swa/"):
                return self.reply(404, {})
            key = validate_key(self.path.removeprefix("/v1/swa/"))
            if verb == "PUT":
                return self.reply(*agent.put(key, self.body(MAX_SIZE)))
            if verb != "GET":
                return self.reply(405, {})
            row = agent.rpc("acquire", {"key": key})
            if row["result"] != "hit":
                return self.reply(404, {"result": "miss"})
            invalid = False
            try:
                payload = agent.transport.read(row["gen"])
                if (
                    not payload
                    or len(payload) != row["size"]
                    or hashlib.sha256(payload).hexdigest() != row["digest"]
                ):
                    invalid = True
                    return self.reply(404, {"result": "miss"})
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("X-SWA-Owner", row["owner"])
                self.send_header("X-SWA-Generation", row["gen"])
                self.end_headers()
                self.wfile.write(payload)
            finally:
                agent.rpc(
                    "release",
                    {"gen": row["gen"], "ticket": row["ticket"], "invalid": invalid},
                )
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            logging.warning("client connection interrupted")
        except (ValueError, KeyError, TypeError) as error:
            self.reply(400, {"error": str(error)})
        except Exception:
            logging.exception("request failed")
            self.reply(503, {"error": "snapshot store unavailable"})

    def do_GET(self):
        self.run_request("GET")

    def do_PUT(self):
        self.run_request("PUT")

    def do_POST(self):
        self.run_request("POST")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("node", choices=tuple(NODES))
    node = parser.parse_args().node
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (STATE / "agent.lock").open("a") as process_lock:
        fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        agent = Agent(node)
        directory = None
        gc = None
        try:
            if agent.catalog:
                directory = Server((NODES[node], DIRECTORY_PORT), Handler)
                directory.agent, directory.directory = agent, True
                threading.Thread(target=directory.serve_forever, daemon=True).start()
            agent.rpc("join", {})
            if agent.catalog:
                gc = threading.Thread(
                    target=agent.collect, name="snapshot-gc", daemon=True
                )
                gc.start()
            with Server(("127.0.0.1", LOCAL_PORT), Handler) as local:
                local.agent, local.directory = agent, False

                def stop(signum, frame):
                    threading.Thread(target=local.shutdown, daemon=True).start()

                signal.signal(signal.SIGTERM, stop)
                signal.signal(signal.SIGINT, stop)
                logging.info("ready node=%s segment=%s", node, agent.transport.segment)
                local.serve_forever()
        finally:
            agent.stopping.set()
            if gc:
                gc.join()
            if directory:
                directory.shutdown()
                directory.server_close()
            rc = agent.transport.store.close()
            logging.info("RDMA segment closed rc=%s", rc)


if __name__ == "__main__":
    main()
