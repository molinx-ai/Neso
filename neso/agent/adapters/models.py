"""Transparent forwarding of the upstream OpenAI model list."""

import asyncio

import aiohttp
from aiohttp import web


def install_models_proxy(app, upstream):
    client = None

    async def client_lifetime(app):
        nonlocal client
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10),
                                         cookie_jar=aiohttp.DummyCookieJar(), auto_decompress=False) as client:
            yield

    @web.middleware
    async def upstream_models(request, handler):
        # Slime registers this route as a health probe. Override its behavior
        # without changing the pinned submodule or the separate /healthz route.
        if request.path != "/v1/models" or request.method not in ("GET", "HEAD"):
            return await handler(request)
        headers = {name: request.headers[name] for name in
                   ("Authorization", "Accept", "If-None-Match", "If-Modified-Since") if name in request.headers}
        try:
            async with client.request(request.method, upstream.rstrip("/") + "/v1/models",
                                      params=request.query, headers=headers, allow_redirects=False) as response:
                body = await response.read()
                forwarded = {name: response.headers[name] for name in (
                    "Content-Type", "Content-Encoding", "Cache-Control", "ETag", "Last-Modified",
                    "Retry-After", "WWW-Authenticate", "Location",
                ) if name in response.headers}
                return web.Response(status=response.status, body=body, headers=forwarded)
        except asyncio.TimeoutError:
            raise web.HTTPGatewayTimeout(text="Upstream model list timed out") from None
        except aiohttp.ClientError:
            raise web.HTTPBadGateway(text="Upstream model list unavailable") from None

    app.cleanup_ctx.append(client_lifetime)
    app.middlewares.append(upstream_models)
