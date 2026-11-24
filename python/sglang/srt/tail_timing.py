"""Per-target-forward CUDA stream timings. Resolve only on a background thread."""
import json
import os
import queue
import threading
import time
from pathlib import Path

import torch

OUT = Path(os.getenv('SGLANG_PREFILL_FIT_LOG','.'))
SAMPLE = Path(os.getenv("SGLANG_PREFILL_FIT_SAMPLE", "/nonexistent/prefill-fit"))
_pending = queue.SimpleQueue()
_started = False
_seq = 0

def _mark():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event

def _consume(rank, device):
    torch.cuda.set_device(device)
    with (OUT / f'rank-{rank}-{os.getpid()}.jsonl').open('x', buffering=1) as log:
        while True:
            row, marks, local = _pending.get()
            marks[-1].synchronize()
            row['ms'] = [marks[0].elapsed_time(mark) for mark in marks[1:]]
            row['local_pre_moe_ms'] = [pair[0].elapsed_time(pair[1]) if len(pair)==2 else None for pair in local]
            print(json.dumps(row, separators=(',', ':')), file=log)

def begin(batch, rank):
    global _seq, _started
    if not batch.is_extend_in_batch or torch.cuda.is_current_stream_capturing():
        return
    if not _started:
        threading.Thread(target=_consume, args=(rank, torch.cuda.current_device()), daemon=True).start()
        _started = True
    _seq += 1
    row = dict(seq=_seq, rank=rank, wall=time.time(), mode=str(batch.forward_mode),
               chunks=getattr(batch, '_tt_rows', ()), prefill_rows=getattr(batch, '_tt_front', 0))
    from sglang.srt.managers import tail_plan
    row['route_round'] = tail_plan.ROUND
    row['fit_sample'] = SAMPLE.exists()
    if row['fit_sample']:
        row['geometry'] = getattr(batch, '_fit_geometry', ())
    batch._tt_record = (row, [_mark()], [] if row["fit_sample"] or _seq % 8 == 0 else None)

def layer(batch, i):
    rec = getattr(batch, '_tt_record', None)
    if rec is None:
        return
    if i == 21:
        rec[1].append(_mark())
    if rec[2] is not None and (i >= 21 or rec[0]['fit_sample']):
        rec[2].append([rec[1][-1] if i == 21 else _mark()])

def pre_moe(batch, i):
    rec = getattr(batch, '_tt_record', None)
    if rec is not None and rec[2] is not None and (i >= 21 or rec[0]['fit_sample']):
        rec[2][-1].append(_mark())

def layers_done(batch):
    rec = getattr(batch, '_tt_record', None)
    if rec is not None:
        rec[1].append(_mark())

def finish(batch):
    rec = getattr(batch, '_tt_record', None)
    if rec is not None:
        del batch._tt_record
        row, marks, local = rec
        marks.append(_mark())
        row['layout'] = getattr(batch, '_tt_layout', ())
        row['wall_end'] = time.time()
        _pending.put((row, marks, local or []))
