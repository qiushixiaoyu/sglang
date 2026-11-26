"""Byte-exact tests of lookup, fallback, accepted rows, and recycled request slots on an H20."""

from array import array
import json
from types import SimpleNamespace

import torch

from sglang.srt.speculative.dspark_components.request_history import History, MATCH


class Request:
    def __init__(self, slot, prompt, anchor):
        self.kv = SimpleNamespace(req_pool_idx=slot)
        self.origin_input_ids = array("q", prompt)
        self.output_ids = array("q", [anchor])


def predict(prompt, anchor, native, capacity):
    seq = prompt + [anchor]
    low = max(0, len(prompt) - capacity)
    end = len(seq)
    for source in range(end - 1, low + MATCH - 1, -1):
        if seq[source - MATCH : source] == seq[end - MATCH :]:
            return [seq[source + j % (end - source)] for j in range(len(native))]
    return native


def main():
    capacity = 512
    h = History(24, "cuda", capacity)
    patterns = [list(range(64)), [11], [1, 7, 19, 13], list(range(29))]
    steps = 0
    checked = 0
    for length in (1, 11, 12, 13, 127, 508, 512, 513, 531, 2200):
        reqs = []
        known = []
        for i, pattern in enumerate(patterns):
            prompt = (pattern * ((length + 1) // len(pattern) + 1))[:length]
            anchor = pattern[length % len(pattern)]
            req = Request(13 - 3 * i, prompt, anchor)
            reqs.append(req)
            known.append(prompt.copy())
            h.seed(req)
        seq = torch.tensor([length] * 4, device="cuda", dtype=torch.int32)
        slots = torch.tensor(
            [r.kv.req_pool_idx for r in reqs], device="cuda", dtype=torch.int64
        )
        batch = SimpleNamespace(reqs=reqs, seq_lens=seq)
        assert h.owns(batch)
        anchors = torch.tensor([[r.output_ids[-1], 0] for r in reqs], device="cuda")[
            :, 0
        ]
        for turn in range(4):
            raw = torch.arange(32, device="cuda").reshape(4, 8)[:, 1:7] + 500
            expected = [
                predict(p, a, n, capacity)
                for p, a, n in zip(known, anchors.tolist(), raw.tolist())
            ]
            out = h.choose(slots, seq, anchors, raw)
            assert out.tolist() == expected
            checked += out.numel()
            steps += 1
            wrong = slots.flip(0)
            assert torch.equal(h.choose(wrong, seq, anchors, raw), raw)
            accepted = torch.cat([anchors[:, None], out], dim=1)
            n = torch.tensor([1, 7, 4, 2], dtype=torch.int32, device="cuda")
            old = h.limits.clone()
            h.commit(wrong, seq, accepted, n)
            assert torch.equal(old, h.limits)
            h.commit(slots, seq, accepted, n)
            for i, tokens in enumerate(accepted.tolist()):
                known[i].extend(tokens[: int(n[i])])
                lo, end = h.limits[slots[i]].tolist()
                assert end == len(known[i]) and lo == max(0, end - capacity)
                offsets = torch.arange(lo, end, device="cuda") % capacity
                assert h.ring[slots[i], offsets].tolist() == known[i][lo:end]
            seq = seq + n
            anchors = (
                out[:, 0] if turn == 0 else torch.tensor([41, 11, 1, 3], device="cuda")
            )
        recycled = Request(reqs[0].kv.req_pool_idx, [111, 222], 123)
        h.seed(recycled)
        assert not h.owns(batch)
        new_batch = SimpleNamespace(reqs=[recycled], seq_lens=torch.tensor([2]))
        assert h.owns(new_batch)
        x = torch.tensor([[4, 5, 6, 7, 8, 9]], device="cuda")
        assert torch.equal(
            h.choose(
                slots[:1],
                torch.tensor([2], device="cuda"),
                torch.tensor([123], device="cuda"),
                x,
            ),
            x,
        )
    print(
        json.dumps(
            dict(
                steps=steps,
                compared_tokens=checked,
                stats=h.stats.tolist(),
                device=torch.cuda.get_device_name(),
                result="pass",
            )
        )
    )


if __name__ == "__main__":
    main()
