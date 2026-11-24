"""Loopback replay ingress. Preserve streamed responses and the native public P/D fallback."""

import argparse
import asyncio
import json
import logging
import math
import os
import socket
import time
from contextlib import suppress
from pathlib import Path
from uuid import uuid4
from .rolling_cost import Reservation

from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector, web
from sglang.srt.managers.borrow_control import Control, PLAN_SECONDS, open_gate
from sglang.srt.managers.borrow_policy import Work, choose, predict

LOG = logging.getLogger("borrow.ingress")
P = os.getenv("SGLANG_BORROW_PREFILL_URL", "http://127.0.0.1:30001").rstrip("/")
D = os.getenv("SGLANG_BORROW_DECODE_URL", "http://127.0.0.1:30000").rstrip("/")
PD = os.environ.get("BORROW_BASE_PD", "http://127.0.0.1:8080")


class Planner:
    def __init__(self, directory, calib, client):
        self.directory = directory
        from .borrow_route_full import Directory

        self.prefix_directory = Directory()
        self.control = Control(directory)
        self.calib = calib
        self.client = client
        self.group = None
        self.lock = asyncio.Lock()
        self.loads = None
        self.poll = None

    async def sample_loads(self):
        async def read(url):
            async with self.client.get(url + "/v1/loads", timeout=0.75) as resp:
                resp.raise_for_status()
                return (await resp.json())["loads"]

        while True:
            try:
                self.loads = (*await asyncio.gather(read(P), read(D)), time.monotonic())
            except (OSError, TimeoutError, ValueError):
                self.loads = None
            except Exception:
                LOG.exception("load snapshot unavailable")
                self.loads = None
            await asyncio.sleep(0.15)

    async def hints(self, n, keys):
        address = self.directory / ("q" + uuid4().hex)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            sock.bind(str(address))
            sock.setblocking(False)
            loop = asyncio.get_running_loop()
            req = json.dumps(
                {"length": n, "keys": keys}, separators=(",", ":")
            ).encode()
            await loop.sock_sendto(sock, req, str(self.directory / "hints"))
            data = await asyncio.wait_for(loop.sock_recv(sock, 8192), 0.05)
            return {int(k): v for k, v in json.loads(data).items()}
        finally:
            sock.close()
            address.unlink(missing_ok=True)

    def eligible_load(self):
        now = time.monotonic()
        if (
            not self.loads
            or now - self.loads[-1] >= 1
            or not open_gate(*self.loads[:2])
        ):
            return False
        if now >= getattr(self, "next_duty_refresh", 0):
            try:
                share = float((self.directory / "duty").read_text().strip())
            except FileNotFoundError:
                share = 1.0
            if not math.isfinite(share) or not 0 <= share <= 1:
                raise ValueError("Expected a borrow duty fraction in [0,1]")
            self.borrow_share = share
            self.next_duty_refresh = now + 1
        share = self.borrow_share
        if share in (0.0, 1.0):
            return share == 1.0
        db = self.control.db
        if db.execute(
            "SELECT 1 FROM groups WHERE state IN ('sealed','running') LIMIT 1"
        ).fetchone():
            return False
        previous = db.execute(
            "SELECT started,ended FROM groups WHERE state='done' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if previous is None:
            return True
        begin, end = previous
        return now >= end + (end - begin) * (1 / share - 1)

    def seal(self, group, reason="deadline"):
        if self.group is not group:
            return
        self.group = None
        group["timer"].cancel()
        ranks = [[] for _ in range(8)]
        accepted = []
        for rid in group["offers"]:
            t = self.control.ticket(rid)
            if t and t["state"] == "ready":
                rank = t["rank"]
                ranks[rank].append(Work(t["n"], t["hit"]))
                if (
                    sum(w.rows for w in ranks[rank]) <= self.calib["max_rows"]
                    and predict(ranks, self.calib) <= 500
                ):
                    accepted.append(rid)
                else:
                    ranks[rank].pop()
        now = time.monotonic()
        if now > group["start"] + PLAN_SECONDS:
            accepted.clear()
        count = self.control.seal(group["id"], accepted, now)
        if count:
            members = [
                [t["rank"], t["n"], t["hit"]]
                for t in (self.control.ticket(rid) for rid in accepted)
                if t["state"] == "selected"
            ]
            LOG.info(
                "BORROW_MEMBERS group=%d rows=%s", group["id"], json.dumps(members)
            )
        LOG.info(
            "borrow submit group=%d accepted=%d offers=%d wait_ms=%.2f reason=%s",
            group["id"],
            count,
            len(group["offers"]),
            1000 * (now - group["start"]),
            reason,
        )

    def seal_if_full(self):
        group = self.group
        if not group or not group["offers"]:
            return
        ranks = [[] for _ in range(8)]
        for rid in group["offers"]:
            t = self.control.ticket(rid)
            if t["state"] != "ready":
                return
            ranks[t["rank"]].append(Work(t["n"], t["hit"]))
        states = {r: [*state[:4], 0] for r, state in group["states"].items()}
        if choose(states, ranks, 1, self.calib) is None:
            self.seal(group, "capacity")

    async def offer(self, body, arrived):
        if not self.calib or not self.group and not self.eligible_load():
            return None
        ids = body.get("input_ids", body.get("prompt", body.get("text")))
        token_request = None
        if "messages" in body:
            messages = body["messages"]
            if (
                not isinstance(messages, list)
                or not messages
                or not all(
                    isinstance(m, dict) and isinstance(m.get("content"), str)
                    for m in messages
                )
            ):
                return None
            token_request = {
                k: body[k]
                for k in (
                    "model",
                    "messages",
                    "chat_template_kwargs",
                    "reasoning_effort",
                    "continue_final_message",
                )
                if k in body
            }
        elif isinstance(ids, str):
            token_request = {
                "prompt": ids,
                "model": body.get("model", "DeepSeek-V4.1-Flash"),
            }
        if token_request is not None:
            async with self.client.post(
                D + "/v1/tokenize", json=token_request, timeout=1
            ) as resp:
                resp.raise_for_status()
                ids = (await resp.json())["tokens"]
        if not isinstance(ids, list) or not ids or type(ids[0]) is not int:
            return None
        n = len(ids)
        end = (n - 1) // 256 * 256
        keys = []
        if end:
            from sglang.srt.mem_cache.utils import get_hash_str, storage_namespace_seed

            seed = storage_namespace_seed(
                body.get("extra_key"), body.get("cache_salt") or None
            )
            keys = get_hash_str(ids[:end], seed, page_size=256)
        states, coverage = await asyncio.gather(
            self.hints(n, keys), asyncio.to_thread(self.prefix_directory.coverage, keys)
        )
        if len(states) != 8:
            return None
        async with self.lock:
            now = time.monotonic()
            g = self.group
            if g and now >= g["start"] + PLAN_SECONDS:
                self.seal(g)
                g = None
            if (
                g is None and not self.eligible_load()
            ) or now >= arrived + PLAN_SECONDS - 0.005:
                return None
            if g and arrived < g["start"]:
                # This earlier request finished tokenization out of order. Joining
                # now would silently extend its own planning deadline.
                return None
            assigned = [[] for _ in range(8)]
            if g:
                for rid, (rank, w, full, read) in g["offers"].items():
                    t = self.control.ticket(rid)
                    if t["state"] in ("ready", "preparing", "offered"):
                        assigned[rank].append(
                            (
                                Work(w.length, t["hit"])
                                if t["state"] == "ready"
                                else w,
                                full,
                                None if t["state"] == "ready" else read,
                            )
                        )
            from .borrow_route_full import destination

            left = 1000 * ((g["start"] if g else arrived) + PLAN_SECONDS - now) - 5
            result = destination(states, assigned, n, coverage, self.calib, left)
            if result is None:
                return None
            _, rank, target, full, read, gpu, _, _, pages = result
            if g is None:
                g = self.group = {
                    "id": self.control.create(arrived),
                    "start": arrived,
                    "offers": {},
                    "states": states,
                }
                g["timer"] = asyncio.get_running_loop().call_at(
                    arrived + PLAN_SECONDS - 0.005, self.seal, g
                )
            rid = self.control.offer(g["id"], rank, n, now, target)
            if not rid:
                return None
            g["offers"][rid] = (
                rank,
                Work(n, target),
                full,
                Reservation(pages, now, read),
            )
            LOG.info(
                "FULL_ROUTE rid=%s rank=%d hbm=%d target=%d read_ms=%.3f gpu_ms=%.3f",
                rid,
                rank,
                states[rank][-1],
                target,
                read,
                gpu,
            )
            return rid, rank


async def route(request):
    arrived = time.monotonic()
    if request.remote not in request.app["allowed_clients"]:
        raise web.HTTPForbidden()
    planner = request.app["planner"]
    body = await request.read()
    path = request.rel_url.path_qs
    local = None
    data = None
    if (
        request.path in ("/v1/completions", "/v1/chat/completions", "/generate")
        and request.method == "POST"
    ):
        try:
            data = json.loads(body)
            unsupported = (
                "rid",
                "routed_dp_rank",
                "data_parallel_rank",
                "session_id",
                "bootstrap_room",
                "bootstrap_host",
                "disagg_prefill_dp_rank",
                "suffix",
                "logprobs",
                "lora_path",
                "input_embeds",
                "response_format",
                "regex",
                "ebnf",
                "json_schema",
                "image_data",
                "video_data",
                "audio_data",
                "session_params",
                "tools",
                "custom_logit_processor",
                "positional_embed_overrides",
            )
            if (
                isinstance(data, dict)
                and all(data.get(k) is None for k in unsupported)
                and not any(
                    k.lower() in ("x-data-parallel-rank", "x-sglang-dp-rank")
                    for k in request.headers
                )
                and data.get("n", 1) == 1
                and data.get("max_tokens", 1) > 0
                and not data.get("echo")
                and not data.get("return_logprob")
                and not data.get("return_hidden_states")
                and isinstance(data.get("sampling_params", {}), dict)
                and data.get("sampling_params", {}).get("n", 1) == 1
                and all(
                    data.get("sampling_params", {}).get(k) is None
                    for k in ("json_schema", "regex", "ebnf", "structural_tag")
                )
            ):
                local = await planner.offer(data, arrived)
        except (
            TimeoutError,
            OSError,
            ClientError,
            KeyError,
            ValueError,
            TypeError,
        ) as e:
            LOG.info("admission unavailable: %s", e)
    client = planner.client
    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower()
        not in (
            "host",
            "content-length",
            "connection",
            "transfer-encoding",
            "accept-encoding",
        )
    }

    async def proxy(url, payload):
        return await client.request(
            request.method,
            url + path,
            data=payload,
            headers={**headers, "Accept-Encoding": "identity"},
            allow_redirects=False,
        )

    resp = None
    try:
        if local:
            rid, rank = local
            payload = json.dumps(dict(data, rid=rid, routed_dp_rank=rank)).encode()
            upstream = asyncio.create_task(proxy(D, payload))
            checked_capacity = False
            try:
                while True:
                    t = planner.control.ticket(rid)
                    if not t:
                        raise RuntimeError("lost local Prefill ticket")
                    if not checked_capacity and t["state"] == "ready":
                        planner.seal_if_full()
                        checked_capacity = True
                    if t["state"] == "cancelled" or t["phase"] in (
                        "failed",
                        "cancelled",
                    ):
                        break
                    if t["phase"] == "done":
                        resp = await upstream
                        break
                    # The leader claims the group before the eight-rank vote.
                    # Keep response ownership here until a successful EXTEND
                    # or an explicit pre-forward failure resolves that vote.
                    if (
                        t["phase"] in ("sealed", "running")
                        and time.monotonic() > t["deadline"] + 30
                    ):
                        raise web.HTTPServiceUnavailable(
                            text="Decode has not confirmed the committed group"
                        )
                    if upstream.done() and not upstream.cancelled():
                        exc = upstream.exception()
                        if (
                            exc is not None or upstream.result().status >= 400
                        ) and planner.control.cancel(rid):
                            break
                    if t["phase"] == "open" and time.monotonic() > t["deadline"] + 0.05:
                        planner.control.cancel(rid)
                    await asyncio.sleep(0.003)
            finally:
                if resp is None:
                    if not upstream.done():
                        upstream.cancel()
                    with suppress(
                        asyncio.CancelledError, OSError, TimeoutError, ClientError
                    ):
                        unused = await upstream
                        unused.close()
        if resp is None:
            resp = await proxy(PD, body)
        out = web.StreamResponse(
            status=resp.status,
            headers={
                k: v
                for k, v in resp.headers.items()
                if k.lower()
                not in ("connection", "transfer-encoding", "content-length")
            },
        )
        await out.prepare(request)
        gaps = []
        first = prev = None
        is_sse = resp.content_type == "text/event-stream"
        stream = resp.content if is_sse else resp.content.iter_any()
        async for chunk in stream:
            await out.write(chunk)
            if is_sse and chunk.startswith(b"data:") and chunk[5:].strip() != b"[DONE]":
                try:
                    event = json.loads(chunk[5:])
                except (ValueError, UnicodeError):
                    continue
                if any(c.get("text") for c in event.get("choices", [])):
                    now = time.monotonic()
                    if first is None:
                        first = now
                    else:
                        gaps.append((prev, now))
                    prev = now
        await out.write_eof()
        if gaps:
            # The DB claim precedes the GPU boundary. Retain only potentially
            # overlapping gaps; use all eight workers' measured spans offline.
            spans = planner.control.db.execute(
                """SELECT id,started,coalesce(ended,?) FROM groups
                WHERE state IN ('running','done') AND started<=?
                AND (ended IS NULL OR ended+0.01>=?)""",
                (prev, prev, first),
            ).fetchall()
            intervals = (
                [
                    (
                        a,
                        b,
                        [
                            gid
                            for gid, start, end in spans
                            if a <= end + 0.01 and b >= start
                        ],
                    )
                    for a, b in gaps
                ]
                if spans
                else []
            )
            intervals = [item for item in intervals if item[2]]
            if intervals:
                LOG.info("BORROW_INTERVALS %s", json.dumps([first, intervals]))
        return out
    finally:
        if resp is not None:
            resp.close()
        if local:
            planner.control.cancel(local[0])


async def app(args):
    root = Path(args.directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    Control(root, initialize=True).db.close()
    calib = json.loads(Path(args.calibration).read_text())
    client = ClientSession(
        connector=TCPConnector(limit=0),
        timeout=ClientTimeout(total=None, sock_connect=3),
        auto_decompress=False,
    )
    planner = Planner(root, calib, client)
    application = web.Application(client_max_size=64 * 1024 * 1024)
    application["planner"] = planner
    application["allowed_clients"] = {
        x.strip()
        for x in os.getenv("SGLANG_BORROW_ALLOWED_CLIENTS", "127.0.0.1,::1").split(",")
    }
    planner.poll = asyncio.create_task(planner.sample_loads())
    application.router.add_route("*", "/{tail:.*}", route)

    async def close(app):
        if planner.group:
            planner.seal(planner.group)
        planner.poll.cancel()
        with suppress(asyncio.CancelledError):
            await planner.poll
        await client.close()
        planner.control.db.close()

    application.on_cleanup.append(close)
    return application


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--port", type=int, default=18085)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    web.run_app(
        app(args),
        host=args.host,
        port=args.port,
        access_log=None,
        handler_cancellation=True,
    )
