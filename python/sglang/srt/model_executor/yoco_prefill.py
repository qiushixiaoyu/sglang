"""DeepSeek V4.1 compact consumer Prefill on the H20 P/D path."""
import os

# Both roles must select the same snapshot schema and transfer window.
KEEP = int(os.environ.get("SGLANG_YOCO_PREFILL_KEEP", "0"))
if KEEP not in (0, 132, 133, 134, 135):
    raise ValueError("Expected a disabled window or 128 SWA tokens plus B3/B4/B5/B6 and one boundary token")


BORROW = os.environ.get("SGLANG_DECODE_BORROW_DIR") is not None
COMPACT = bool(KEEP) and (os.environ.get("SGLANG_YOCO_ROLE") == "prefill" or BORROW)

def chunk_rows(prompt_length, start, end, keep=KEEP):
    """Return (query rows, real query rows) for a nonempty half-open chunk."""
    if not 0 <= start < end <= prompt_length or keep <= 0:
        raise ValueError((prompt_length, start, end, keep))
    real = max(0, end - max(start, prompt_length - keep))
    return max(real, 1), real


def early_layers(config):
    boundary = max(config.kv_source_layer_ids)
    return boundary if KEEP else boundary + 1
