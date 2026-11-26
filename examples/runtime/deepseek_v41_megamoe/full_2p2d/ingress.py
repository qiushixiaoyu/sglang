"""Encode DeepSeek text once at ingress and forward it to both P/D roles."""

import argparse
from array import array
import base64
import hashlib
import hmac
import sys
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import multiprocessing
import os
from pathlib import Path
import signal

import aiohttp
from aiohttp import web
from multidict import CIMultiDict
import orjson

MODEL = "DeepSeek-V4.1-Flash"
FIELDS = {
    "model",
    "prompt",
    "max_tokens",
    "temperature",
    "ignore_eos",
    "cache_salt",
    "stream",
    "stream_options",
    "return_token_ids",
    "routed_dp_rank",
    "disagg_prefill_dp_rank",
}
CHAT_FIELDS = (FIELDS - {"prompt"}) | {
    "messages",
    "tools",
    "tool_choice",
    "thinking",
    "reasoning_effort",
    "chat_template_kwargs",
    "stop",
    "top_p",
    "seed",
    "return_prompt_token_ids",
}
HOP = {
    "host",
    "content-length",
    "connection",
    "proxy-connection",
    "transfer-encoding",
    "upgrade",
    "keep-alive",
    "te",
    "trailer",
}


WIRE_PREFIX = "sgl-ep16-ids-v2."
# The native HTTP router round-trips chat_template_kwargs, but not top-level input_ids.
CHAT_WIRE_IDS = "_sglang_recipe_wire_ids"


def sign_ids(ids, key):
    packed = array("I", ids)
    if packed.itemsize != 4 or sys.byteorder != "little":
        raise RuntimeError("The token wire format requires little-endian uint32")
    payload = base64.b64encode(packed)
    signature = hmac.digest(key, payload, hashlib.sha256).hex()
    return WIRE_PREFIX + payload.decode("ascii") + "." + signature


def unpack_signed_ids(key, value):
    if not isinstance(value, str) or not value.startswith(WIRE_PREFIX):
        return None
    payload, dot, signature = value[len(WIRE_PREFIX) :].rpartition(".")
    if (
        not dot
        or not payload.isascii()
        or not signature.isascii()
        or len(signature) != 64
    ):
        return None
    if not hmac.compare_digest(
        hmac.digest(key, payload.encode("ascii"), hashlib.sha256).hex(), signature
    ):
        return None
    try:
        packed = array("I")
        packed.frombytes(base64.b64decode(payload, validate=True))
    except ValueError:
        return None
    return packed


def decode_body(key, raw):
    try:
        body = orjson.loads(raw)
    except orjson.JSONDecodeError:
        return raw
    if not isinstance(body, dict) or body.get("model") != MODEL:
        return raw
    packed = unpack_signed_ids(key, body.get("prompt"))
    if packed is None:
        return raw
    body["prompt"] = packed.tolist()
    return orjson.dumps(body)


def encode_body(tokenizer, raw, key=None):
    """Compatibility entry point for callers supplying a Hugging Face tokenizer."""
    return encode_text_body(
        lambda text: tokenizer.encode(text, add_special_tokens=True).ids, raw, key
    )


def encode_text_body(encode, raw, key=None):
    try:
        body = orjson.loads(raw)
    except orjson.JSONDecodeError:
        return raw
    if (
        not isinstance(body, dict)
        or body.get("model") != MODEL
        or not isinstance(body.get("prompt"), str)
        or not body["prompt"]
        or not body.keys() <= FIELDS
    ):
        return raw
    ids = encode(body["prompt"])
    if not ids:
        return raw
    body["prompt"] = ids if key is None else sign_ids(ids, key)
    return orjson.dumps(body)


def encode_chat_body(encoder, raw, key):
    import deepseek_recipe as recipe

    try:
        body = orjson.loads(raw)
    except orjson.JSONDecodeError:
        return raw
    if not isinstance(body, dict) or body.get("model") != MODEL:
        return raw
    kwargs = body.get("chat_template_kwargs", {})
    if isinstance(kwargs, dict) and CHAT_WIRE_IDS in kwargs:
        # The internal envelope may only originate at this ingress.
        del kwargs[CHAT_WIRE_IDS]
        raw = orjson.dumps(body)
    if not isinstance(kwargs, dict) or kwargs.keys() - {"thinking"}:
        return raw
    messages = body.get("messages")
    if (
        not isinstance(messages, list)
        or not messages
        or body.get("input_ids") is not None
        or any(
            not isinstance(m, dict)
            or not isinstance(m.get("content", ""), (str, type(None)))
            for m in messages
        )
    ):
        return raw
    # Preserve native handling for template overrides, multimodal requests, LoRAs, etc.
    if body.keys() - CHAT_FIELDS:
        return raw
    thinking = body.get("thinking")
    if thinking is None:
        default = os.environ.get("SGLANG_DEFAULT_THINKING", "false").lower() in (
            "true",
            "1",
        )
        enabled = kwargs.get("thinking", default)
        if not isinstance(enabled, bool):
            return raw
        thinking = {"type": "enabled" if enabled else "disabled"}
    if not isinstance(thinking, dict) or thinking.get("type") not in (
        "enabled",
        "disabled",
    ):
        return raw
    enabled = thinking["type"] == "enabled"
    if "thinking" in kwargs and kwargs["thinking"] is not enabled:
        return raw
    fields = {
        k: body[k]
        for k in ("model", "messages", "tools", "tool_choice", "reasoning_effort")
        if k in body
    }
    try:
        conversation = recipe.ChatCompletionRequest(
            dict(fields, thinking=thinking)
        ).convert(recipe.ConversionOptions())
        ids = encoder.encode(conversation.conversation)
    except (ValueError, RuntimeError, recipe.ConversionError):
        # Let the native API apply its normal validation and error response.
        return raw
    body["chat_template_kwargs"] = dict(kwargs, thinking=enabled)
    body["chat_template_kwargs"][CHAT_WIRE_IDS] = sign_ids(ids, key)
    return orjson.dumps(body)


def decode_chat_body(key, raw):
    try:
        body = orjson.loads(raw)
    except orjson.JSONDecodeError:
        return raw
    if not isinstance(body, dict) or body.get("model") != MODEL:
        return raw
    kwargs = body.get("chat_template_kwargs")
    if not isinstance(kwargs, dict) or CHAT_WIRE_IDS not in kwargs:
        return raw
    ids = unpack_signed_ids(key, kwargs.pop(CHAT_WIRE_IDS))
    if ids is not None:
        body["input_ids"] = ids.tolist()
    return orjson.dumps(body)


def headers(items):
    connection = {x.strip().lower() for x in items.get("connection", "").split(",")}
    omit = HOP | connection
    return CIMultiDict((k, v) for k, v in items.items() if k.lower() not in omit)


async def server(args, transform, chat_transform=None):
    async def session(app):
        app["client"] = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0),
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=6),
            auto_decompress=False,
        )
        pool = ThreadPoolExecutor(1)
        app["encoder"] = pool
        try:
            yield
        finally:
            await app["client"].close()
            pool.shutdown()

    async def route(request):
        if request.remote not in args.allowed_peer:
            raise web.HTTPForbidden()
        raw = await request.read()
        action = {
            "/v1/completions": transform,
            "/v1/chat/completions": chat_transform,
        }.get(request.path)
        if action is not None and request.method == "POST" and not request.query_string:
            if (
                not request.headers.get("Content-Encoding")
                and request.content_type == "application/json"
            ):
                raw = await asyncio.get_running_loop().run_in_executor(
                    request.app["encoder"], action, raw
                )
        async with request.app["client"].request(
            request.method,
            args.destination + request.rel_url.path_qs,
            headers=headers(request.headers),
            data=raw,
            allow_redirects=False,
        ) as source:
            response = web.StreamResponse(
                status=source.status, headers=headers(source.headers)
            )
            await response.prepare(request)
            async for data in source.content.iter_any():
                await response.write(data)
            await response.write_eof()
            return response

    app = web.Application(
        client_max_size=64 * 1024 * 1024, handler_args={"auto_decompress": False}
    )
    app.cleanup_ctx.append(session)
    app.router.add_route("*", "/{path:.*}", route)
    return app


def worker(args, transform, chat_transform=None, cpu=None):
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    web.run_app(
        server(args, transform, chat_transform),
        host=args.bind,
        port=args.port,
        reuse_port=True,
        access_log=None,
        handler_cancellation=True,
        print=None,
        shutdown_timeout=25,
    )


def encoder_cpus():
    if not hasattr(os, "sched_getaffinity"):
        return []
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        siblings = Path(
            f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        )
        core = siblings.read_text().strip() if siblings.exists() else str(cpu)
        cores.setdefault(core, cpu)
    return list(cores.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("front", "worker"))
    parser.add_argument("--destination", required=True)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--allowed-peer", action="append", required=True)
    parser.add_argument("--key-file", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tokenizer-path", type=Path)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("workers must be between 1 and 32")
    key = args.key_file.read_bytes()
    if len(key) < 32:
        parser.error("use a shared key containing at least 32 random bytes")
    if sys.byteorder != "little" or array("I").itemsize != 4:
        parser.error("wire format requires little-endian uint32")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["RAYON_NUM_THREADS"] = "1"
    cpus = []
    if args.role == "worker":
        transform = partial(decode_body, key)
        chat_transform = partial(decode_chat_body, key)
    else:
        if args.tokenizer_path is None:
            parser.error("front requires --tokenizer-path")
        import deepseek_recipe as recipe

        tokenizer = recipe.Tokenizer.from_file(str(args.tokenizer_path))
        transform = partial(encode_text_body, tokenizer.encode, key=key)
        encoder = recipe.DeepseekV41Encoding().with_tokenizer(tokenizer)
        chat_transform = partial(encode_chat_body, encoder, key=key)
        cpus = encoder_cpus()
    ctx = multiprocessing.get_context("fork")
    workers = [
        ctx.Process(
            target=worker,
            args=(
                args,
                transform,
                chat_transform,
                cpus[i % len(cpus)] if cpus else None,
            ),
        )
        for i in range(args.workers)
    ]

    def stop(*_):
        for child in workers:
            if child.pid and child.is_alive():
                child.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for child in workers:
            child.start()
        # A failing worker must take down the pool rather than silently halve capacity.
        from multiprocessing.connection import wait

        wait([child.sentinel for child in workers])
    finally:
        stop()
        for child in workers:
            if child.pid:
                child.join()
    raise SystemExit(
        int(any(child.exitcode not in (0, -signal.SIGTERM) for child in workers))
    )


if __name__ == "__main__":
    main()
