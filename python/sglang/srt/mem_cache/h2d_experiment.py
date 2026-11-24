"""Short-lived measurement controls and GPU-timestamped layer readiness."""
import json
import os
import queue
import threading
import time
from pathlib import Path
import torch
ROOT = os.getenv('SGLANG_FULL_H2D_TRACE_DIR')
samples=queue.Queue()
collector=None

def control():
    if ROOT is None:
        mode = os.getenv('SGLANG_FULL_H2D', 'sm')
        if mode not in ('sm', 'rn'):
            raise ValueError('SGLANG_FULL_H2D must be sm or rn')
        return 'serving', mode, False
    arm, path, probe=(Path(ROOT)/'mode').read_text().split()
    return arm,path,probe=='1'

def emit(kind, **fields):
    if ROOT is None:
        return
    device=torch.cuda.current_device()
    with (Path(ROOT)/'run_logs'/f'gpu-{device}.log').open('a') as log:
        print(json.dumps(dict(kind=kind,rank=device,**fields),separators=(',',':')),file=log)

def start(owner):
    owner.exp_arm,owner.exp_path,owner.exp_timed=control()
    owner.exp_ready={}
    owner.exp_seen=set()
    if owner.exp_timed:
        global collector
        device=torch.cuda.current_device()
        if collector is None:
            def collect():
                torch.cuda.set_device(device)
                while True:
                    arm,idx,arrived,ready=samples.get()
                    while not (arrived.query() and ready.query()):
                        time.sleep(.002)
                    dt=arrived.elapsed_time(ready)
                    emit('wait',arm=arm,layer=idx,signed_ms=dt)
            collector=threading.Thread(target=collect,daemon=True)
            collector.start()

def complete(owner,idx):
    if getattr(owner,'exp_timed',False):
        # Use the same dependency event for measurement and the actual GPU wait.
        ready=torch.cuda.Event(enable_timing=True)
        owner.load_events[idx]=ready
        owner.exp_ready[idx]=ready

def first_use(owner,idx):
    if not getattr(owner,'exp_timed',False) or idx not in owner.exp_ready:
        return
    stream=torch.cuda.current_stream()
    key=(idx,stream.cuda_stream)
    if key not in owner.exp_seen and not torch.cuda.is_current_stream_capturing():
        owner.exp_seen.add(key)
        arrived=torch.cuda.Event(enable_timing=True)
        arrived.record(stream)
        samples.put((owner.exp_arm,idx,arrived,owner.exp_ready[idx]))
