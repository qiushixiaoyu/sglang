"""Worker-confirmed HBM hints for the first Decode assignment in one DP group."""
from collections import OrderedDict, deque
from uuid import uuid4

PAGE = 256
TTL = 180.0
MAX_KEYS = 16384
MAX_PENDING = 256


def input_keys(req):
    if req.input_ids is None or any(getattr(req, name, None) is not None for name in
            ("input_embeds", "mm_inputs", "session_id", "session_params", "lora_id", "positional_embed_overrides")):
        return None, None
    from sglang.srt.mem_cache.utils import get_hash_str, storage_namespace_seed
    seed = storage_namespace_seed(req.extra_key, req.cache_salt or None)
    end = len(req.input_ids) // PAGE * PAGE
    keys = get_hash_str(req.input_ids[:end], seed, page_size=PAGE) if end else []
    return keys, keys[-1] if keys else seed


class Feedback:
    """Worker-local bounded replay of completion events for the SHM snapshot."""
    def __init__(self):
        self.epoch = uuid4().hex
        self.version = 0
        self.events = deque()
        self.size = 0

    def report(self, req):
        # The radix checkpoint has already installed and matched these device rows.
        length = min(req.kv.cache_protected_len, req.kv.cache_inserted_len)
        count = length // PAGE
        start = len(req.origin_input_ids) // PAGE * PAGE
        extra = []
        if count * PAGE > start:
            from sglang.srt.mem_cache.utils import get_hash_str
            # Hints beyond this bounded optional suffix may be rediscovered on a later request.
            end = min(count*PAGE, start+16*PAGE)
            extra = get_hash_str(req.full_untruncated_fill_ids[start:end], req.decode_affinity_parent, page_size=PAGE)
        self.version += 1
        event = (self.version, req.decode_affinity_seq, min(count, start//PAGE), extra)
        self.events.append(event)
        self.size += 64+68*len(extra)
        while self.size > 6000 or len(self.events) > 64:
            self.size -= 64+68*len(self.events.popleft()[3])


feedback = Feedback()


class Hints:
    def __init__(self):
        self.epoch = None
        self.version = 0
        self.guard = 0
        self.pages = OrderedDict()
        self.pending = OrderedDict()

    def track(self, seq, keys):
        if keys is not None:
            self.pending[seq] = keys
            if len(self.pending) > MAX_PENDING:
                self.pending.popitem(last=False)

    def update(self, snap, now):
        if snap.dk_epoch != self.epoch:
            if self.epoch is not None:
                self.pending.clear()
            self.pages.clear()
            self.version = 0
            self.epoch = snap.dk_epoch
        self.guard = snap.dk_guard
        for version, seq, count, extra in snap.dk_done or ():
            if version <= self.version:
                continue
            keys = self.pending.pop(seq, None)
            if keys is not None:
                for key in (*keys[:count], *extra):
                    self.pages[key] = now
                    self.pages.move_to_end(key)
            self.version = version
        while self.pages and (len(self.pages)>MAX_KEYS or now-next(iter(self.pages.values()))>TTL):
            self.pages.popitem(last=False)

    def prefix(self, keys, length, now, *, guard=None):
        # A chained digest is proof of a common token prefix, but only a hint
        # of current residency. Worker match+lock is authoritative.
        limit = max(0,length-1-(self.guard if guard is None else guard))//PAGE
        for i in range(min(len(keys),limit)-1,-1,-1):
            if now-self.pages.get(keys[i],float("-inf"))<=TTL:
                return (i+1)*PAGE
        return 0
