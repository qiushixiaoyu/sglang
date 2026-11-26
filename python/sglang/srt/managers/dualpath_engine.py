"""Controller FIFO with a bounded event-loop drain; rank ownership stays native."""
import logging,os,time
from collections import deque
from sglang.srt.managers.decode_affinity import input_keys
from pathlib import Path
from sglang.srt.managers.dualpath_policy import Ledger,window,place,cost
from sglang.srt.managers.attention_policy import choose
from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
log=logging.getLogger(__name__)
class DPGroup:
    def __init__(self,owner):
        self.owner=owner
        self.ranks=[Ledger() for _ in range(owner.max_dp_size)]
        self.fifo=deque();self.next=0;self.retry=0;self.mode=None;self.poll_at=0
        self.sequence = 0
        self.path=Path(os.environ['SGLANG_DUALPATH_CONTROL'])
        self.borrow_hints = None
        if directory := os.environ.get("SGLANG_DECODE_BORROW_DIR"):
            from sglang.srt.managers.borrow_hint import HintServer
            self.borrow_hints = HintServer(directory)
    def control(self):
        if time.monotonic()>=self.poll_at:
            v=self.path.read_text().strip()
            assert v in ('rr','dualpath','dualpath_hbm','attention')
            if v!=self.mode:
                assert not self.fifo
                self.mode=v
                log.warning('DECODE_POLICY %s',v)
            self.poll_at=time.monotonic()+.25
        return self.mode
    def send(self,req,rank,n,why,threshold=0,keys=None,parent=None,predicted=0):
        from sglang.srt.managers.data_parallel_controller import sock_send
        req.decode_reservation_tokens=n
        self.sequence += 1
        if keys is not None:
            req.decode_affinity_seq = self.sequence
            req.decode_affinity_parent = parent
            req.decode_affinity_predicted = predicted
        sock_send(self.owner.workers[rank],req)
        self.ranks[rank].hints.track(self.sequence, keys)
        self.ranks[rank].add(n);self.next=(rank+1)%len(self.ranks)
        log.info('DUALPATH_ROUTE mode=%s rank=%d prompt=%d branch=%s threshold=%.1f',self.mode,rank,n,why,threshold)
    def submit(self,req):
        if not isinstance(req,TokenizedGenerateReqInput):return self.owner.round_robin_scheduler(req)
        n=len(req.input_ids if req.input_ids is not None else req.input_embeds)
        mode=self.control()
        if req.routed_dp_rank is not None:
            force=req.routed_dp_rank
            if force not in self.owner._active_workers:raise ValueError('inactive requested rank')
            if mode == "dualpath_hbm" or self.borrow_hints is not None:
                keys, parent = input_keys(req)
                self.send(req,force,n,'forced',keys=keys,parent=parent)
            else:
                self.send(req,force,n,'forced')
            return
        if mode=='rr':
            active=self.owner._active_workers
            rank=active[self.owner.round_robin_counter%len(active)]
            self.owner.round_robin_counter=(self.owner.round_robin_counter+1)%len(active)
            self.send(req,rank,n,'rr');return
        keys,parent = input_keys(req) if mode == "dualpath_hbm" or self.borrow_hints is not None else (None,None)
        self.fifo.append((req,n,keys,parent))
    def flush(self):
        if self.borrow_hints is not None:
            self.borrow_hints.poll(self)
        if not self.fifo or time.monotonic()<self.retry:return
        self.owner.refresh_load_budget()
        states={r:self.ranks[r].state() for r in self.owner._active_workers}
        if not states:return
        count,z=window(states,(item[1] for item in self.fifo))
        for i in range(count):
            req,n,keys,parent=self.fifo[0]
            now = time.monotonic()
            hits = {r:self.ranks[r].hints.prefix(keys,n,now) for r in states} if keys and self.mode == "dualpath_hbm" else {}
            if self.mode == "attention":
                r,why=choose(states,n,self.next,len(self.ranks),cost(n))
            else:
                r,why=place(states,n,z,self.next,len(self.ranks),hits)
            if r is None:break
            self.send(req,r,n,why,z/(100*len(states)),keys,parent,hits.get(r,0));self.fifo.popleft()
            states[r]=self.ranks[r].state()
        self.retry=time.monotonic()+.003 if self.fifo else 0
    def cancel(self,obj):
        # Hand pending requests to a worker immediately before broadcasting the abort.
        # ZMQ per-worker FIFO preserves order and native cancellation/PD cleanup.
        kept=deque()
        for req,n,keys,parent in self.fifo:
            if obj.abort_all or req.rid.startswith(obj.rid):
                active=self.owner._active_workers
                self.send(req,active[0],n,'cancel')
            else:kept.append((req,n,keys,parent))
        self.fifo=kept
