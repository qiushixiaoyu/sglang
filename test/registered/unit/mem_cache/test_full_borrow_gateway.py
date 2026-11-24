"""Real HTTP and SQLite. A rejected ticket must fall back exactly once, a committed one never can."""

import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer, TestClient
from sglang.srt.managers import borrow_gateway as gateway
from sglang.srt.managers.borrow_control import Control


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ctrl = Control(self.tmp.name, initialize=True)
        self.addCleanup(self.ctrl.db.close)
        self.client = ClientSession()
        self.addAsyncCleanup(self.client.close)
        with patch("sglang.srt.managers.borrow_route_full.Directory"):
            self.planner = gateway.Planner(Path(self.tmp.name), {}, self.client)
            self.planner.prefix_directory.coverage.return_value = []

        self.planner.control.db.close()
        self.planner.control = self.ctrl
        self.count = {"d": 0, "pd": 0}

        async def serve_d(req):
            self.count["d"] += 1
            body = await req.json()
            rid = body["rid"]
            if self.accept:
                self.ctrl.begin_prepare(rid, 0, 257)
                self.ctrl.ready(rid, 0, 257, 0)
                self.ctrl.seal(self.gid, [rid], time.monotonic())
                self.ctrl.claim(time.monotonic())
                if self.accept == "vote_failed":
                    await asyncio.sleep(0.025)
                    self.ctrl.finish(self.gid, "failed", time.monotonic())
                    return web.Response(status=503)
                self.ctrl.finish(self.gid, "done", time.monotonic())
                return web.Response(
                    body=b"data: first\n\ndata: [DONE]\n\n",
                    content_type="text/event-stream",
                )
            self.ctrl.cancel(rid)
            return web.Response(status=503)

        async def serve_pd(req):
            self.count["pd"] += 1
            self.assertEqual(await req.json(), self.body)
            return web.Response(body=b"standard-pd")

        async def make(handler):
            app = web.Application()
            app.router.add_post("/v1/completions", handler)
            server = TestServer(app)
            await server.start_server()
            self.addAsyncCleanup(server.close)
            return str(server.make_url("")).rstrip("/")

        self.body = dict(prompt=[251] * 257, model="dsv41", max_tokens=4, stream=True)

        async def offer(body, arrived):
            now = time.monotonic()
            self.gid = self.ctrl.create(now)
            return self.ctrl.offer(self.gid, 0, 257, now), 0

        self.planner.offer = offer
        self.patches = patch.multiple(
            gateway, D=await make(serve_d), PD=await make(serve_pd)
        )
        self.patches.start()
        self.addCleanup(self.patches.stop)
        app = web.Application()
        app["planner"] = self.planner
        app["allowed_clients"] = {"127.0.0.1", "::1"}
        app.router.add_post("/v1/completions", gateway.route)
        self.ingress = TestClient(TestServer(app))
        await self.ingress.start_server()
        self.addAsyncCleanup(self.ingress.close)

    async def test_commit(self):
        self.accept = True
        resp = await self.ingress.post("/v1/completions", json=self.body)
        self.assertEqual(await resp.read(), b"data: first\n\ndata: [DONE]\n\n")
        self.assertEqual(self.count, {"d": 1, "pd": 0})

    async def test_reject(self):
        self.accept = False
        resp = await self.ingress.post("/v1/completions", json=self.body)
        self.assertEqual(await resp.read(), b"standard-pd")
        self.assertEqual(self.count, {"d": 1, "pd": 1})

    async def test_failed_worker_vote(self):
        self.accept = "vote_failed"
        resp = await self.ingress.post("/v1/completions", json=self.body)
        self.assertEqual(await resp.read(), b"standard-pd")
        self.assertEqual(self.count, {"d": 1, "pd": 1})

    async def test_ingress_deadline_includes_admission(self):
        now = time.monotonic()
        self.planner.calib = {"enabled": True}
        self.planner.eligible_load = lambda: True

        async def hints(n, keys):
            return {r: [0, 0, 65536, 2048, 0] for r in range(8)}

        self.planner.hints = hints
        self.body["prompt"] = [251] * 200
        with patch(
            "sglang.srt.managers.borrow_route_full.destination",
            return_value=((), 0, 0, 256, 0, 25, 0, 0, 0),
        ):
            late = await gateway.Planner.offer(self.planner, self.body, now - 1.1)
            self.assertIsNone(late)
            self.assertIsNone(self.planner.group)
            rid, _ = await gateway.Planner.offer(self.planner, self.body, now - 0.2)
            self.assertAlmostEqual(self.ctrl.ticket(rid)["deadline"], now + 0.8)
            self.planner.seal(self.planner.group)

    async def test_ready_group_seals_when_every_rank_is_full(self):
        now = time.monotonic()
        gid = self.ctrl.create(now)
        rid = self.ctrl.offer(gid, 0, 257, now)
        self.assertTrue(self.ctrl.begin_prepare(rid, 0, 257))
        self.assertTrue(self.ctrl.ready(rid, 0, 257, 0))
        self.planner.calib = dict(
            local=dict(f_short=1, f_long=1, f_history=0, tail=1, tail_history=0),
            expert_shares=[[0.25, 0.1]] * 40,
            weights=[1, 1, 1, 1, 1],
            heldout_count=1,
            max_rows=1024,
            max_requests=1,
            margin_ms=1,
        )
        self.planner.group = dict(
            id=gid,
            start=now,
            offers={rid: None},
            states={r: [1, 257, 1024, 1024, 0] for r in range(8)},
            timer=asyncio.get_running_loop().call_later(10, lambda: None),
        )
        self.planner.seal_if_full()
        self.assertIsNone(self.planner.group)
        self.assertEqual(self.ctrl.ticket(rid)["phase"], "sealed")

    async def test_already_bound(self):
        self.body["routed_dp_rank"] = 3
        resp = await self.ingress.post("/v1/completions", json=self.body)
        self.assertEqual(await resp.read(), b"standard-pd")
        self.assertEqual(self.count, {"d": 0, "pd": 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
