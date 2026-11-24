from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock
from types import SimpleNamespace
from sglang.srt.mem_cache.storage.hf3fs.full_window_queue import WindowQueue


def test_rolling_prefix_and_drain():
    lock = Lock()
    rendezvous = Barrier(8, timeout=10)
    hold = Event()
    refilled = Event()
    started = set()

    class Reader:
        index = SimpleNamespace()
        read_depth = 128

        def __init__(self):
            self.busy = self.closed = False

        def read_into(self, keys, rows):
            with lock:
                assert not self.busy and not self.closed
                self.busy = True
                started.add(keys[0])
            try:
                if keys[0] in range(0, 1024, 128):
                    rendezvous.wait()
                if keys[0] == 0:
                    assert hold.wait(10)
                if keys[0] == 1024:
                    refilled.set()
                return len(keys) if keys[0] != 128 else 1
            finally:
                self.busy = False

        def close(self):
            assert not self.busy
            self.closed = True

    readers = [Reader() for _ in range(8)]
    # Use short calls to prove independent calls can occupy every queue at once.
    store = WindowQueue(readers)
    with ThreadPoolExecutor(10) as pool:
        calls = [pool.submit(store.read_into, [128 * i], [None]) for i in range(8)]
        assert pool.submit(store.read_into, [1024], [None]).result(10) == 1
        assert refilled.is_set()
        close = pool.submit(store.close)
        with store.condition:
            assert store.condition.wait_for(lambda: store.closing, 3)
        assert not close.done()
        hold.set()
        assert all(job.result(10) == 1 for job in calls)
        close.result(10)
    assert all(r.closed for r in readers)
    # A missing page in a later window clamps the contiguous result.
    store = WindowQueue([Reader() for _ in range(8)])
    keys = list(range(2048))
    assert store.read_into(keys, keys) == 129
    store.close()
    print(
        "PASS eight independent windows; refill during slow window; close drains; contiguous short read"
    )
