"""Within-group DualPath placement; budgets are in allocator token slots, not bytes."""
from collections import deque
from dataclasses import dataclass

def cost(n):
    # This deployment uses 256-token FULL pages and a 128-token sliding window.
    # One extra page for decode growth, up to two pages for the unaligned tail.
    full=((max(n,1)+255)//256+1)*256
    return full,min(full,768)

@dataclass
class Rank:
    n:int=0
    tokens:int=0
    full:int=0
    swa:int=0
    capped:int=0

def window(states,lengths):
    """Head prefix admissible if all free slots were pooled (no fragmentation)."""
    f=sum(max(0,s.full) for s in states.values())
    w=sum(max(0,s.swa) for s in states.values())
    total=0; count=0
    for n in lengths:
        cf,cw=cost(n)
        if cf>f or cw>w:break
        total+=n;count+=1;f-=cf;w-=cw
    # Compare candidate projected tokens * 100 * nr against this unrounded numerator.
    return count,105*(sum(s.tokens for s in states.values())+total)

def place(states,n,z,next_rank,rank_count,hits=None):
    f,w=cost(n)
    fit=[r for r,s in states.items() if s.full>=f and s.swa>=w]
    if not fit:return None,'defer'
    low=[r for r in fit if 100*len(states)*(states[r].tokens+n)<=z]
    # Distinguish ties; no secondary heuristic beyond rotation.
    rank=min(low or fit,key=lambda r: (states[r].n if low else states[r].tokens,(r-next_rank)%rank_count))
    if low and hits:
        fewest = states[rank].n
        peers = [i for i in low if states[i].n <= fewest+1]
        selected = min(peers, key=lambda i: (-hits.get(i,0), states[i].n, (i-next_rank)%rank_count))
        if selected != rank:
            return selected, "hbm"
    return rank,'low_seq' if low else 'min_tokens'

class Ledger:
    def __init__(self):
        self.sent=0
        self.receipts=deque()
        self.snap=None
        from sglang.srt.managers.decode_affinity import Hints
        self.hints = Hints()
    def update(self,s):
        if self.snap is not None and s.timestamp <= self.snap.timestamp:return
        if s.decode_assigned_reqs is None:return
        if s.dk_epoch:
            import time
            if self.hints.epoch is not None and self.hints.epoch != s.dk_epoch:
                self.receipts.clear()
                self.sent = s.decode_received_reqs
            self.hints.update(s,time.monotonic())
        assert 0<=s.decode_received_reqs<=self.sent
        self.snap=s
        while self.receipts and self.receipts[0][0]<=s.decode_received_reqs:self.receipts.popleft()
    def add(self,n):
        self.sent+=1;self.receipts.append((self.sent,n))
    def state(self):
        s=self.snap
        if s is None:return Rank()
        ns=[n for _,n in self.receipts]
        costs=[cost(n) for n in ns]
        return Rank(s.decode_assigned_reqs+len(ns),s.decode_logical_tokens+sum(ns),
                    max(0,s.dp_full_free-sum(f for f,_ in costs)),max(0,s.dp_swa_free-sum(w for _,w in costs)),
                    (s.decode_capped_tokens if getattr(s, "decode_capped_tokens", None) is not None
                     else min(s.decode_logical_tokens, s.decode_assigned_reqs * 16384))
                    + sum(min(n, 16384) for n in ns))
