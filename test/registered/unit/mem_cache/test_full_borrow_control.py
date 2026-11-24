"""Run without a GPU or SGLang native extensions."""

import tempfile
import time
import unittest
from sglang.srt.managers.borrow_control import Control, open_gate
from sglang.srt.managers.borrow_policy import Work, choose, predict


def loads(role, waiting, running=0):
    return [
        dict(
            dp_rank=i,
            num_waiting_reqs=waiting if i == 0 else 0,
            num_running_reqs=running if i == 0 else 0,
            disaggregation=dict(
                mode=role,
                prefill_bootstrap_queue_reqs=0,
                decode_prealloc_queue_reqs=0,
                decode_transfer_queue_reqs=0,
                decode_retracted_queue_reqs=0,
            ),
        )
        for i in range(8)
    ]


class Policy(unittest.TestCase):
    def test_excluded_queues_and_strict_threshold(self):
        p, d = loads("prefill", 18), loads("decode", 5, 110)
        d[0]["disaggregation"].update(
            decode_prealloc_queue_reqs=2,
            decode_transfer_queue_reqs=1,
            decode_retracted_queue_reqs=1,
        )
        self.assertTrue(open_gate(p, d))
        p[0]["disaggregation"]["prefill_bootstrap_queue_reqs"] = 2
        self.assertFalse(open_gate(p, d))
        p[0]["num_waiting_reqs"] += 1
        d[0]["num_running_reqs"] += 1
        self.assertFalse(open_gate(p, d))
        with self.assertRaises(ValueError):
            open_gate(p[:-1], d)

    def test_admission(self):
        cal = dict(
            local=dict(f_short=50, f_long=51, f_history=0.16, tail=57, tail_history=1),
            expert_shares=[[0.2, 0.04]] * 40,
            weights=[1, 1, 1, 1, 1],
            margin_ms=30,
            heldout_count=8,
            max_requests=32,
            max_rows=1024,
        )
        states = {r: [10 - r, 20000, 32768, 16384, 0] for r in range(8)}
        empty = [[] for _ in range(8)]
        states[2][-1] = 8192
        self.assertEqual(choose(states, empty, 8224, cal), 2)
        self.assertEqual(Work(8224, 8192).rows, 164)
        self.assertIsNone(choose(states, empty, 10000, cal))
        self.assertIsNone(choose(states, empty, 8224, dict(cal, margin_ms=501)))
        self.assertIsNone(choose(states, empty, 8224, None))
        states[2][2] = 0
        self.assertIsNone(choose(states, empty, 8224, cal))
        self.assertGreater(
            predict([[Work(512, 0)], *empty[:7]], cal), predict(empty, cal)
        )

    def test_two_process_cut(self):
        with tempfile.TemporaryDirectory() as d:
            c, w = Control(d, initialize=True), Control(d)
            now = time.monotonic()
            g = c.create(now)
            a, b = [c.offer(g, r, 257, now) for r in (0, 4)]
            self.assertFalse(w.begin_prepare(a, 1, 257))
            self.assertTrue(w.begin_prepare(a, 0, 257))
            self.assertFalse(w.begin_prepare(a, 0, 257))
            self.assertTrue(w.begin_prepare(b, 4, 257))
            self.assertFalse(w.ready(a, 1, 257, 0))
            self.assertTrue(w.ready(a, 0, 257, 0))
            self.assertFalse(w.ready(a, 0, 257, 0))
            self.assertTrue(w.ready(b, 4, 257, 256))
            self.assertTrue(w.cancel(a))
            self.assertEqual(c.seal(g, [a, b], now + 0.25), 1)
            self.assertIsNone(c.offer(g, 0, 257, now + 0.5))
            self.assertFalse(c.cancel(b))
            self.assertEqual(w.claim(now + 0.26), g)
            self.assertFalse(w.claim(now + 0.27))
            self.assertEqual(w.members(g, 4), [b])
            w.finish(g, "done", now + 0.3)
            self.assertEqual(c.ticket(b)["phase"], "done")
            c.db.close()
            w.db.close()

    def test_deadline_and_orphan(self):
        with tempfile.TemporaryDirectory() as d:
            c = Control(d, initialize=True)
            now = time.monotonic()
            g = c.create(now - 1.1)
            self.assertIsNone(c.offer(g, 1, 256, now))
            c.expire_open(now)
            self.assertFalse(c.claim(now))
            c.db.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
