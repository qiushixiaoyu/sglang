"""Send successive requests to the two independent Decode-local admission planners."""

import argparse
import itertools
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector
from multidict import CIMultiDict
from urllib.parse import urlsplit

skip = {
    "host",
    "content-length",
    "connection",
    "proxy-connection",
    "keep-alive",
    "transfer-encoding",
    "upgrade",
    "te",
    "trailer",
}


async def route(request):
    if request.remote not in request.app["clients"]:
        raise web.HTTPForbidden()
    host = next(request.app["gateways"])
    body = await request.read()
    headers = CIMultiDict(
        (k, v) for k, v in request.headers.items() if k.lower() not in skip
    )
    async with request.app["client"].request(
        request.method,
        host + request.rel_url.path_qs,
        data=body,
        headers=headers,
        allow_redirects=False,
    ) as src:
        out = web.StreamResponse(
            status=src.status,
            headers=CIMultiDict(
                (k, v) for k, v in src.headers.items() if k.lower() not in skip
            ),
        )
        await out.prepare(request)
        async for chunk in src.content.iter_any():
            await out.write(chunk)
        await out.write_eof()
        return out


async def client(app):
    async with ClientSession(
        connector=TCPConnector(limit=0),
        timeout=ClientTimeout(total=None, sock_connect=5),
        auto_decompress=False,
    ) as c:
        app["client"] = c
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assist-url", action="append", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18085)
    parser.add_argument("--allow-client", action="append", default=["127.0.0.1", "::1"])
    args = parser.parse_args()
    urls = [url.rstrip("/") for url in args.assist_url]
    if any(
        urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).netloc
        for url in urls
    ):
        parser.error("--assist-url requires an absolute HTTP(S) URL")
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app["clients"] = set(args.allow_client)
    app["gateways"] = itertools.cycle(urls)
    app.cleanup_ctx.append(client)
    app.router.add_route("*", "/{rest:.*}", route)
    web.run_app(
        app, host=args.host, port=args.port, access_log=None, handler_cancellation=True
    )


if __name__ == "__main__":
    main()
