"""Prime the existing Prefill BF16 WO_A contractions before accepting P/D traffic."""
import logging
import time

import torch


@torch.inference_mode()
def warm(model):
    shapes = set()
    start = time.monotonic()
    for module in model.modules():
        wo_a = getattr(module, "wo_a", None)
        weight = getattr(wo_a, "weight", None)
        if weight is None or weight.dtype != torch.bfloat16 or not weight.is_cuda:
            continue
        groups = getattr(module, "n_local_groups", None)
        width = getattr(module, "o_lora_rank", None)
        if groups is None or width is None:
            continue
        w = weight.view(groups, width, -1)
        shape = tuple(w.shape)
        if shape in shapes:
            continue
        shapes.add(shape)
        x = torch.zeros(8192, groups, w.shape[-1], dtype=w.dtype, device=w.device)
        # Same contraction and same live weight layout as MQALayer. Prime every
        # possible local row count, including shortened tails and padding sizes.
        for rows in range(8192, 0, -1):
            torch.einsum("tgd,grd->tgr", x[:rows], w)
            if rows % 256 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        del x
    if not shapes:
        raise RuntimeError("Prefill BF16 WO_A weights not found for warmup")
    torch.cuda.empty_cache()
    logging.getLogger(__name__).info("PREFILL_WO_A_WARM shapes=%s rows=1..8192 seconds=%.2f",
                                     sorted(shapes), time.monotonic()-start)
