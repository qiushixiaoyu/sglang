"""Run with torchrun on two nodes to validate shared Engram host tables.

Each node loads different deterministic weights, proving that its memfd is
local and contains all rows, including rows outside that node's TP shard.
"""

import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.layers.engram import EngramEmbedding


class CPUGroup:
    def __init__(self):
        self.rank_in_group = dist.get_rank()
        self.world_size = dist.get_world_size()

    def all_gather_object(self, value):
        values = [None] * self.world_size
        dist.all_gather_object(values, value)
        return values

    def barrier(self):
        dist.barrier()


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    local_size = int(os.environ["LOCAL_WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    group = CPUGroup()
    node = int(os.environ["GROUP_RANK"])
    parallel = SimpleNamespace(
        tp_size=group.world_size, tp_rank=group.rank_in_group, tp_group=group
    )
    for rows in (17, 2049):
        dim = 256
        weight = ((torch.arange(rows * dim).reshape(rows, dim) % 15) + node).to(
            torch.float8_e4m3fn
        )
        scale = torch.full((rows, dim // 32), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
        with (
            envs.SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE.override(True),
            envs.SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT.override("shared"),
            patch("sglang.srt.layers.engram.get_parallel", return_value=parallel),
        ):
            embed = EngramEmbedding(rows, dim, layer_id=rows)
            assert embed.host_table.local_size == local_size
            assert embed.host_table.local_rank == local_rank
            embed.weight.weight_loader(embed.weight, weight)
            embed.scale.weight_loader(embed.scale, scale)
            embed.finish_load("multinode-shared-test")
            assert torch.equal(embed.weight.view(torch.uint8), weight.view(torch.uint8))
            assert torch.equal(embed.scale.view(torch.uint8), scale.view(torch.uint8))
            # Verify every row through the actual mapped-host GPU gather kernel.
            ids = torch.arange(rows, device="cuda", dtype=torch.int64).view(-1, 1)
            expected = weight.to(torch.bfloat16).unsqueeze(1)
            actual = embed(ids)
            assert torch.equal(actual.cpu(), expected)
            stream, ready = torch.cuda.Stream(), torch.cuda.Event()
            prefetched = embed.prefetch(ids, stream, ready)
            torch.cuda.current_stream().wait_event(ready)
            assert torch.equal(prefetched.cpu(), expected)
            dist.barrier()
            torch.cuda.synchronize()
            assert (
                int(
                    torch.cuda.cudart().cudaHostUnregister(
                        embed.host_table.bytes.data_ptr()
                    )
                )
                == 0
            )
            embed.host_table.registered = False
            print(
                json.dumps(
                    {
                        "rank": group.rank_in_group,
                        "node": node,
                        "rows": rows,
                        "passed": True,
                    }
                ),
                flush=True,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
