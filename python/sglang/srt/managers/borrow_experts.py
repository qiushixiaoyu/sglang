"""Calibration-only observation; regular serving never retains routing tensors."""

import logging
import torch
import torch.distributed as dist

_active = None


def start():
    global _active
    _active = {}


def record(layer, topk):
    if _active is not None:
        _active[layer] = topk.detach()


def collect(device, ep_group, experts, epoch, rank):
    global _active
    if _active is None:
        return
    active, _active = _active, None
    hist = torch.zeros((40, experts + 1), device=device, dtype=torch.int64)
    for layer, topk in active.items():
        if 0 <= layer < 40:
            ids = topk.flatten().long()
            ids = torch.where((ids >= 0) & (ids < experts), ids, experts)
            hist[layer].scatter_add_(0, ids, torch.ones_like(ids))
    dist.all_reduce(hist, group=ep_group)
    if rank == 0:
        values = hist[:, :experts].cpu()
        counts = values.sum(1).clamp_min(1)
        by_ep = values.reshape(40, 8, -1).sum(2)
        shares = torch.stack((by_ep.max(1).values / counts, values.max(1).values / counts), dim=1)
        logging.getLogger(__name__).info(
            "BORROW_EXPERTS group=%d shares=%s", epoch, shares.tolist()
        )
