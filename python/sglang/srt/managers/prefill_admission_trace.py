"""Optional CPU-side events for first-assignment and first-admission analysis."""
import logging
import os
import threading
import time
from pathlib import Path

import orjson

_control = os.getenv("SGLANG_PREFILL_ADMISSION_TRACE")
_next_check = 0.0
_enabled = False
_file = None
_lock = threading.Lock()


def enabled():
    global _enabled, _next_check
    if not _control:
        return False
    now = time.monotonic()
    if now >= _next_check:
        _enabled = os.path.isfile(_control)
        _next_check = now + 0.5
    return _enabled


def emit(event, **fields):
    global _file, _control
    if not enabled():
        return
    row = dict(event=event, ts=time.time(), **fields)
    with _lock:
        try:
            if _file is None:
                path = Path(_control).parent / "run_logs" / f"admission-{os.getpid()}.log"
                _file = path.open("ab", buffering=0)
            _file.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))
        except (OSError, TypeError):
            _control = None
            logging.getLogger(__name__).exception("Disabling Prefill admission trace")


def phase(req, event, **fields):
    if getattr(req, "route_seq", 0) and enabled():
        emit(event, rid=req.rid, seq=req.route_seq, **fields)


def waiting(req, reason):
    if enabled() and not getattr(req, "_route_admitted", False) and getattr(req, "_route_wait", None) != reason:
        req._route_wait = reason
        phase(req, "blocked", reason=reason)
