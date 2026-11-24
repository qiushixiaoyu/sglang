"""Host snapshots for the H20 V4 request-window and paged P/D layouts."""
import hashlib
import json
import logging
import os
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

import torch

from sglang.srt.model_executor import yoco_prefill
from sglang.srt.mem_cache.utils import get_hash_str, storage_namespace_seed

logger = logging.getLogger(__name__)
URL = os.environ.get("SGLANG_SWA_HOST_URL")
HTTP = build_opener(ProxyHandler({}))
WINDOW, PAGE = 128, 256


def schema(pool, layers):
    layout = pool.get_swa_key_layout()
    assert layout.value == "v4" and pool.get_swa_key_page_size() == PAGE
    label = f"{os.environ['SGLANG_SWA_HOST_LAYOUT']}/{layout.value}/{PAGE}/{WINDOW}/{layers}/target-v1"
    return hashlib.sha256(label.encode()).hexdigest()


def address(pool, req, tokens, boundary, layers):
    seed = storage_namespace_seed(req.extra_key, req.cache_salt)
    hashes = get_hash_str(tokens[:boundary], seed, page_size=PAGE)
    return f"{URL}/v1/swa/{schema(pool, layers)}/{boundary}/{hashes[-1]}"


def read_rows(buffer, loc, layout):
    page, row = loc // PAGE, loc % PAGE
    data, scale = layout.data_bytes, layout.scale_bytes
    return torch.cat((
        buffer[:, :PAGE * data].reshape(-1, PAGE, data)[page, row],
        buffer[:, PAGE * data:PAGE * (data + scale)].reshape(-1, PAGE, scale)[page, row],
    ), dim=1)


def write_rows(buffer, loc, layout, tensor):
    page, row = loc // PAGE, loc % PAGE
    data, scale = layout.data_bytes, layout.scale_bytes
    buffer[:, :PAGE * data].view(-1, PAGE, data)[page, row] = tensor[:, :data]
    buffer[:, PAGE * data:PAGE * (data + scale)].view(-1, PAGE, scale)[page, row] = tensor[:, data:]


def put(pool, req, tokens, boundary, tensor, role):
    raw = tensor.contiguous().cpu().numpy().tobytes()
    url = address(pool, req, tokens, boundary, tensor.shape[0])
    try:
        with HTTP.open(Request(url, data=raw, method="PUT"), timeout=2) as response:
            info = json.load(response)
        logger.info("swa_host publish role=%s boundary=%d bytes=%d owner=%s result=%s",
                    role, boundary, len(raw), info["owner"], info["result"])
    except (OSError, URLError, ValueError) as exc:
        logger.warning("swa_host publish skipped role=%s boundary=%d error=%s", role, boundary, exc)


def prepare_restore(batch, runner):
    # Resolve hits before the DP row-count collective. GPU installation completes
    # on this scheduler stream before any consuming forward is issued.
    if not URL or getattr(batch, "_swa_host_planned", False):
        return
    batch._swa_host_planned = True
    if not batch.forward_mode.is_extend_without_speculative() or not batch.encoder_swa_reset:
        return
    pool = runner.token_to_kv_pool
    win = pool.request_window
    if win is None:
        return
    layers = yoco_prefill.early_layers(runner.model_config.hf_config)
    for i, (req, reset, b, n) in enumerate(zip(batch.reqs, batch.encoder_swa_reset, batch.prefix_lens, batch.extend_lens)):
        if getattr(req, "local_prefill_ticket", None):
            # Local admission includes the full replay. Never block the shared
            # Decode boundary on a remote snapshot lookup.
            continue
        if not reset or not b or b % PAGE:
            continue
        # An early-layer snapshot alone cannot populate the decoder's transferred
        # historical tail when the new suffix has fewer than one window of rows.
        if n < (yoco_prefill.KEEP or WINDOW):
            logger.info("swa_host folded reason=short_tail boundary=%d suffix=%d", b, n)
            continue
        url = address(pool, req, req.full_untruncated_fill_ids, b, layers)
        size = layers * WINDOW * pool.get_swa_key_bytes_per_token()
        try:
            with HTTP.open(url, timeout=2) as response:
                owner = response.headers["X-SWA-Owner"]
                raw = response.read(size + 1)
            if len(raw) != size:
                raise ValueError("SWA snapshot length mismatch")
        except (OSError, URLError, ValueError) as exc:
            logger.info("swa_host folded boundary=%d suffix=%d error=%s", b, n, exc)
            continue
        slot = batch.req_pool_indices[i:i + 1]
        positions = torch.arange(b-WINDOW, b, device=win.tags.device)
        loc = win.row_loc(slot, positions)
        incoming = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(win.tags.device).view(layers, WINDOW, -1)
        win.reset(slot)
        for layer in range(layers):
            write_rows(win.state.kv_buffer[layer], loc, pool.get_swa_key_layout(), incoming[layer])
        win.tags[:layers, loc] = positions
        batch.encoder_swa_reset[i] = False
        if getattr(batch, "prefill_stats", None) is not None:
            batch.prefill_stats.log_replay_tokens -= min(b, yoco_prefill.KEEP or WINDOW)
        logger.info("swa_host restored boundary=%d owner=%s bytes=%d suffix=%d", b, owner, size, n)


def plan_captures(batch, runner, scheduled_prefixes):
    pool = runner.token_to_kv_pool
    win = pool.request_window
    if not URL or win is None or not batch.forward_mode.is_extend_without_speculative():
        return
    layers = yoco_prefill.early_layers(runner.model_config.hf_config)
    plan = []
    offset = 0
    # Early layer workspace: the history for each request, then all extend rows.
    history = len(batch.reqs) * WINDOW
    for i, (req, start, n) in enumerate(zip(batch.reqs, batch.prefix_lens, batch.extend_lens)):
        b = (start + n) // PAGE * PAGE
        if b > scheduled_prefixes[i]:
            pos = torch.arange(b-WINDOW, b, device=win.tags.device)
            loc = torch.where(pos < start, i * WINDOW + pos - (start-WINDOW),
                              history + offset + pos - start)
            tensor = torch.empty((layers, WINDOW, pool.get_swa_key_bytes_per_token()),
                                 device=win.tags.device, dtype=torch.uint8)
            plan.append((req, b, loc, tensor))
        offset += n
    win.snapshot_plan = plan


def capture_layer(win, layer):
    for req, boundary, loc, tensor in getattr(win, "snapshot_plan", ()):
        if layer < tensor.shape[0]:
            tensor[layer].copy_(read_rows(win.workspace.kv_buffer[0], loc, win.state.kv_layout))
            if layer == tensor.shape[0] - 1:
                req._swa_host_candidate = (boundary, tensor)


def publish_prefill(req, pool):
    candidate = getattr(req, "_swa_host_candidate", None)
    if candidate is not None:
        boundary, tensor = candidate
        put(pool, req, req.origin_input_ids, boundary, tensor, "prefill")
        req._swa_host_candidate = None


def observe_decode(req, processor):
    if not URL or not req.output_ids or req.kv.req_pool_idx is None:
        return
    pool = processor.token_to_kv_pool_allocator.get_kvcache()
    committed = min(req.owned_kv_len(), len(req.origin_input_ids) + len(req.output_ids) - 1)
    b = committed // PAGE * PAGE
    old = getattr(req, "_swa_decode_boundary", (len(req.origin_input_ids) // PAGE) * PAGE)
    if b > old:
        layers = yoco_prefill.early_layers(processor.model_config.hf_config)
        window = getattr(pool, "request_window", None)
        if window is None:
            slots = processor.req_to_token_pool.req_to_token[req.kv.req_pool_idx, b-WINDOW:b].long()
            loc = pool.translate_loc_from_full_to_swa(slots).long()
            valid = torch.all(loc > 0)
            buffers = pool.swa_kv_pool.kv_buffer
        else:
            positions = torch.arange(b-WINDOW, b, device=window.tags.device)
            loc = window.row_loc(req.kv.req_pool_idx, positions)
            valid = torch.all(window.tags[:layers, loc] == positions)
            buffers = window.state.kv_buffer
        if valid.item():
            tensor = torch.stack([read_rows(buf, loc, pool.kv_layout)
                                  for buf in buffers[:layers]])
            req._swa_decode_candidate = (b, tensor)
            req._swa_decode_boundary = b
    if req.finished() and (candidate := getattr(req, "_swa_decode_candidate", None)):
        b, tensor = candidate
        tokens = list(req.origin_input_ids) + list(req.output_ids_through_stop)
        if len(tokens) >= b:
            put(pool, req, tokens, b, tensor, "decode")
        req._swa_decode_candidate = None
