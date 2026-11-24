"""Use the existing P/D destination MR. Each layer releases its original CUDA dependency."""
import ctypes
import ctypes.util
import os
import queue
import threading
import traceback
import mmap

import torch
from sglang.srt.mem_cache import h2d_experiment as trace
from sglang.srt.mem_cache.storage.hf3fs.full_page_store import COMPONENTS
from sglang.srt.multimodal.transport.memory_pool import stream_wait_value32

names={f.name for f in COMPONENTS}

def is_full(t):
    return str(getattr(t.host_pool,'pool_name','')).split('.')[-1].lower() in names

def rows_to_host(indices,page):
    assert indices.numel()%page==0
    first=indices.reshape(-1,page)[:,0].contiguous()
    out=torch.empty(first.shape,dtype=first.dtype,device='cpu',pin_memory=True)
    out.copy_(first,non_blocking=True)
    return out

class Sender:
    def __init__(self,device):
        self.device=device
        self.engine=None
        self.registered={}
        self.queue=queue.Queue()
        threading.Thread(target=self.work,daemon=True,name='FULL-H2D-RNIC').start()

    def init(self):
        from mooncake.engine import TransferEngine
        from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import get_mooncake_transfer_engine
        peer=get_mooncake_transfer_engine()
        self.peer=peer.get_session_id()
        self.engine=TransferEngine()
        nic = os.getenv("SGLANG_FULL_NIC_PREFIX", "mlx5_") + str(self.device + 1)
        if self.engine.initialize(peer.hostname,'P2PHANDSHAKE','rdma',nic):
            raise RuntimeError('local RNIC initialization failed')
        torch.cuda.set_device(self.device)
        self.lib=ctypes.CDLL(ctypes.util.find_library('cudart') or 'libcudart.so.13')
        ordering=ctypes.c_int()
        assert self.lib.cudaDeviceGetAttribute(ctypes.byref(ordering),118,self.device)==0
        self.flush=ordering.value<100
        if self.flush:
            options=ctypes.c_int()
            assert self.lib.cudaDeviceGetAttribute(ctypes.byref(options),117,self.device)==0 and options.value&1
        trace.emit('init',nic=nic,ordering=ordering.value)

    def register(self,pool,page):
        # Keep bounded, nonoverlapping windows of the original host pool alive.
        start=page//32*32
        data=pool.kv_buffer
        row_bytes=data.stride(0)*data.element_size()
        ptr=data.data_ptr()+start*row_bytes
        if ptr not in self.registered:
            count=min(32,len(data)-start)
            if self.engine.register_memory(ptr,count*row_bytes):
                raise RuntimeError('host page-window registration failed')
            self.registered[ptr]=data

    def work(self):
        torch.cuda.set_device(self.device)
        side=torch.cuda.Stream()
        with torch.cuda.stream(side):
            while True:
                job=self.queue.get()
                try:
                    self.transfer(*job)
                except BaseException:
                    traceback.print_exc()
                    # Fail the worker. A failed CQ cannot safely release these pages.
                    os._exit(91)
                finally:
                    del job

    def transfer(self,ready,gate,components,regions,arm,check):
        from sglang.srt.managers import prefill_calibration as calibration
        from time import perf_counter
        measured = calibration.sampling()
        ready.synchronize()
        started = perf_counter() if measured else None
        first = None
        if self.engine is None:
            self.init()
        resolved=[]
        for t,h,d in components:
            p=t.host_pool
            scale=p.slot_page_size
            pairs=[]
            for a,b in zip(h.tolist(),d.tolist(),strict=True):
                assert a%scale==0 and b%scale==0
                a,b=a//scale,b//scale
                assert 0<=a<p.num_host_pages
                self.register(p,a)
                pairs.append((a,b))
            resolved.append((p,pairs))
        total=0
        verified=0
        for layer,entries in regions:
            src=[];dst=[];sizes=[]
            for i,local in entries:
                p,pairs=resolved[i]
                buf=p.device_buffers[local]
                hbuf=p.kv_buffer
                n=p.item_bytes
                assert hbuf.is_contiguous() and buf.is_contiguous() and buf[0].nbytes==n
                for a,b in pairs:
                    assert 0<=b<len(buf)
                    src.append(hbuf.data_ptr()+(a*p.layer_num+local)*n)
                    dst.append(buf.data_ptr()+b*n)
                    sizes.append(n)
            if self.engine.batch_transfer_sync_write(self.peer,src,dst,sizes,transport_hint='rdma'):
                raise RuntimeError('unknown local RDMA completion')
            if self.flush and self.lib.cudaDeviceFlushGPUDirectRDMAWrites(0,100):
                raise RuntimeError('inbound RDMA visibility failed')
            if check:
                if not hasattr(self,'readback'):
                    self.readback=mmap.mmap(-1,4<<20)
                    self.check_ptr=ctypes.addressof(ctypes.c_char.from_buffer(self.readback))
                    if self.engine.register_memory(self.check_ptr,len(self.readback)):
                        raise RuntimeError('readback registration failed')
                start=0
                while start<len(dst):
                    offsets=[]
                    size=0
                    end=start
                    while end<len(dst) and size+sizes[end]<=len(self.readback):
                        offsets.append(self.check_ptr+size)
                        size+=sizes[end]
                        end+=1
                    assert end>start
                    if self.engine.batch_transfer_sync_read(self.peer,offsets,dst[start:end],sizes[start:end],transport_hint='rdma'):
                        raise RuntimeError('unknown verification read completion')
                    for ptr,original,nbytes in zip(offsets,src[start:end],sizes[start:end]):
                        if ctypes.string_at(ptr,nbytes)!=ctypes.string_at(original,nbytes):
                            raise RuntimeError('restored FULL bytes differ from host')
                    verified+=size
                    start=end
            total+=sum(sizes)
            # An aligned 32-bit store on the x86 host releases this layer on the CUDA stream.
            # GPUs with weaker inbound ordering have already completed the owner-scope flush.
            ctypes.c_uint32.from_address(gate.data_ptr()).value=layer+1
            if measured and first is None:
                first = perf_counter()
        if measured and first is not None:
            import logging
            logging.getLogger(__name__).info("FIT_RNIC bytes=%d first_ms=%.4f last_ms=%.4f",total,1000*(first-started),1000*(perf_counter()-started))
        trace.emit('rdma',arm=arm,bytes=total,verified=verified,layers=len(regions))

def begin(engine,transfers,count,arm,check):
    full=[t for t in transfers if is_full(t)]
    if not full:
        raise RuntimeError('expected FULL pools: '+repr([getattr(t.host_pool,'pool_name',None) for t in transfers]))
    dev=torch.cuda.current_device()
    if not hasattr(engine,'full_sender'):
        engine.full_sender=Sender(dev)
    # Retain mapped words until the last wait on this stream has completed.
    if not hasattr(engine,'h2d_gates'):engine.h2d_gates=[]
    engine.h2d_gates=[(g,e) for g,e in engine.h2d_gates if not e.query()]
    gate=torch.zeros(1,dtype=torch.int32,pin_memory=True)
    lib=ctypes.CDLL(ctypes.util.find_library('cudart') or 'libcudart.so.13')
    alias=ctypes.c_void_p()
    rc=lib.cudaHostGetDevicePointer(ctypes.byref(alias),ctypes.c_void_p(gate.data_ptr()),0)
    if rc or not alias.value: raise RuntimeError(f'cannot map H2D gate: {rc}')
    data=[]
    regions={}
    for i,t in enumerate(full):
        p=t.host_pool
        assert p.layout=='page_first' and p.page_aligned_only and p.kv_buffer.is_pinned()
        h=rows_to_host(t.host_indices,p.slot_page_size)
        d=rows_to_host(t.device_indices,p.slot_page_size)
        data.append((t,h,d))
        for layer in range(count):
            local=t.layer_mapper(layer) if t.layer_mapper else layer if layer < p.layer_num else None
            if local is not None: regions.setdefault(layer,[]).append((i,local))
    assert regions and set(str(t.host_pool.pool_name).split('.')[-1].lower() for t in full)==names
    ready=torch.cuda.Event()
    ready.record()
    engine.full_sender.queue.put((ready,gate,data,sorted(regions.items()),arm,check))
    return gate,alias.value,regions,[t for t in transfers if not is_full(t)]
