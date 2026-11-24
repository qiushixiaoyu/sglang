"""Share fixed staging banks between requests; publish only after every issued write drains."""

from __future__ import annotations
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Condition, Thread
from time import monotonic


@dataclass(eq=False)
class Request:
    keys: list
    targets: list
    deadline: float
    future: Future = field(default_factory=Future)
    cursor: int = 0
    inflight: int = 0
    limit: int = field(init=False)
    error: BaseException | None = None

    def __post_init__(self):
        self.limit = len(self.keys)


class RestoreWindows:
    def __init__(self, window, banks, transfer):
        self.window = window
        self.transfer = transfer
        self.queue = deque()
        self.condition = Condition()
        self.closing = False
        self.workers = [
            Thread(
                target=self.work, args=(lane,), daemon=True, name=f"decode-full-{lane}"
            )
            for lane in range(banks)
        ]
        for thread in self.workers:
            thread.start()

    def submit(self, keys, targets, deadline):
        if len(keys) != len(targets):
            raise ValueError("FULL key/target count mismatch")
        request = Request(keys, targets, deadline)
        request.future.set_running_or_notify_cancel()
        with self.condition:
            if self.closing:
                raise RuntimeError("FULL reader closed")
            if keys:
                self.queue.append(request)
                self.condition.notify_all()
            else:
                request.future.set_result(0)
        return request.future

    def work(self, lane):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.queue or self.closing)
                if not self.queue:
                    return
                req = self.queue.popleft()
                start = req.cursor
                end = min(req.limit, start + self.window)
                req.cursor = end
                req.inflight += 1
                if end < req.limit:
                    self.queue.append(req)
            try:
                count = (
                    self.transfer(lane, req.keys[start:end], req.targets[start:end])
                    if monotonic() < req.deadline
                    else 0
                )
                if not 0 <= count <= end - start:
                    raise OSError("Invalid FULL window count")
                error = None
            except BaseException as exc:
                count, error = 0, exc
            with self.condition:
                req.inflight -= 1
                if count < end - start or error is not None:
                    if req.cursor < req.limit:
                        self.queue.remove(req)
                    req.limit = min(req.limit, start + count)
                    req.error = req.error or error
                done = req.inflight == 0 and req.cursor >= req.limit
            if done:
                if req.error is not None:
                    req.future.set_exception(req.error)
                else:
                    req.future.set_result(req.limit)

    def close(self):
        with self.condition:
            self.closing = True
            self.condition.notify_all()
        for worker in self.workers:
            worker.join()
