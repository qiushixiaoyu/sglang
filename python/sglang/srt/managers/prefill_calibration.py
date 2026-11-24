"""Measured local compute costs and verified 3FS-to-host service cost for H20 Prefill."""
import json
import logging
import os
import time
from pathlib import Path

_path = os.environ.get("SGLANG_PREFILL_CALIBRATION")
_sample = os.environ.get("SGLANG_PREFILL_FIT_SAMPLE")
_current = None
_next_check = 0.
_stamp = None


def current():
    global _current, _next_check, _stamp
    if not _path or time.monotonic() < _next_check:
        return _current
    _next_check = time.monotonic() + 1
    path = Path(_path)
    if path.exists():
        stamp = path.stat().st_mtime_ns
        if stamp != _stamp:
            cfg = json.loads(path.read_text())
            required = ('fixed','f_short','f_long','f_history','tail','tail_history','read_fixed','read_per_k')
            if not all(isinstance(cfg[k], (float,int)) and 0 <= cfg[k] < 10000 for k in required) or not cfg['read_per_k']:
                raise ValueError("invalid Prefill calibration")
            _current, _stamp = cfg, stamp
            logging.getLogger(__name__).info("PREFILL_CALIBRATION pid=%d revision=%d fixed_ms=%.3f read_ms_per_k=%.3f",
                                             os.getpid(), stamp, cfg['fixed'], cfg['read_per_k'])
    return _current


def revision():
    return _stamp


def compute(cfg, history, rows, tail):
    q, c, t = rows / 1024, history / 1024, tail / 1024
    return (cfg['f_short']*min(q,2) + cfg['f_long']*max(0,q-2)
            + cfg['f_history']*q*c + cfg['tail']*t
            + cfg['tail_history']*t*(history+rows-tail)/1024)


def overhead():
    cfg = current()
    return cfg['fixed'] if cfg else 12.5269723


def rate():
    cfg = current()
    return 1024/cfg['read_per_k'] if cfg else 160.


def restore_ms(tokens):
    if tokens <= 0:
        return 0.
    cfg = current()
    return cfg['read_fixed'] + tokens/1024*cfg['read_per_k'] if cfg else tokens/160.


def sampling():
    return _sample is not None and os.path.isfile(_sample)


def read_sample(tokens, seconds):
    logging.getLogger(__name__).info("FIT_READ tokens=%d ms=%.4f", tokens, 1000*seconds)
