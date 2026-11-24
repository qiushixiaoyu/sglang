"""Roll 128-page windows over independent 3FS readers, with exclusive use of each reader."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Condition

WINDOW = 128


class WindowQueue:
    def __init__(self, readers):
        self.readers = list(readers)
        if not self.readers or any(
            reader.read_depth != WINDOW for reader in self.readers
        ):
            raise ValueError("Expected independent 128-page FULL readers")
        self.index = self.readers[0].index
        self.pool = ThreadPoolExecutor(
            len(self.readers), thread_name_prefix="full-window"
        )
        self.condition = Condition()
        self.available = set(range(len(self.readers)))
        self.active_calls = 0
        self.closing = False
        self.closed = False
        self.read_depth = 2048

    def _read_window(self, keys, rows):
        with self.condition:
            self.condition.wait_for(lambda: self.available)
            lane = min(self.available)
            self.available.remove(lane)
        try:
            count = self.readers[lane].read_into(keys, rows)
            if not 0 <= count <= len(keys):
                raise OSError("Invalid native FULL page count")
            return count
        finally:
            with self.condition:
                self.available.add(lane)
                self.condition.notify_all()

    def read_into(self, keys, rows):
        if len(keys) != len(rows) or len(keys) > self.read_depth:
            raise ValueError("Invalid FULL read span")
        with self.condition:
            if self.closing:
                raise RuntimeError("FULL reader is closed")
            self.active_calls += 1
        try:
            if len(keys) <= WINDOW:
                return self._read_window(keys, rows)
            return self._read_windows(keys, rows)
        finally:
            with self.condition:
                self.active_calls -= 1
                self.condition.notify_all()

    def _read_windows(self, keys, rows):
        pending = {}
        next_start = 0
        confirmed = len(keys)
        try:
            while pending or next_start < confirmed:
                while len(pending) < len(self.readers) and next_start < confirmed:
                    end = min(next_start + WINDOW, len(keys))
                    job = self.pool.submit(
                        self._read_window, keys[next_start:end], rows[next_start:end]
                    )
                    pending[job] = (next_start, end)
                    next_start = end
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for job in finished:
                    start, end = pending.pop(job)
                    count = job.result()
                    if count < end - start:
                        confirmed = min(confirmed, start + count)
        finally:
            # Even windows following a miss can still own a destination buffer.
            wait(pending)
            for job in pending:
                job.result()
        return confirmed

    def close(self):
        with self.condition:
            self.closing = True
            self.condition.wait_for(lambda: self.active_calls == 0)
            if not self.closed:
                self.pool.shutdown(wait=True)
                for reader in self.readers:
                    reader.close()
                self.closed = True
