"""Codex model metadata and transparent upstream OpenAI model discovery."""

import asyncio

import aiohttp
from aiohttp import web

from . import DEFAULT_REASONING_EFFORT


def model_catalog(context_length, display_name="Neso", *, reasoning_efforts=(DEFAULT_REASONING_EFFORT,)):
    return {"models": [{
        "slug": "Neso",
        "display_name": display_name,
        "description": "MolinX robot model",
        "base_instructions": (
            "You are Neso, a robot assistant. Use the robot MCP tools to observe the environment, "
            "perform the requested task, and verify the result."
        ),
        "default_reasoning_level": DEFAULT_REASONING_EFFORT,
        "supported_reasoning_levels": [
            {"effort": effort, "description": f"{effort.capitalize()} reasoning effort"}
            for effort in reasoning_efforts
        ],
        "shell_type": "shell_command",
        "visibility": "list",
        "supported_in_api": True,
        "priority": 0,
        "support_verbosity": False,
        "supports_reasoning_summaries": False,
        "input_modalities": ["text", "image"],
        "context_window": context_length,
        "truncation_policy": {"mode": "tokens", "limit": 10000},
        "experimental_supported_tools": [],
    }]}


def upstream_model_name(payload):
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return "Neso"
    # SGLang lists its base model and may also list LoRA adapters. Only the
    # unambiguous base model names this single-backend Codex catalog entry.
    names = {entry["id"].strip() for entry in entries
             if isinstance(entry, dict) and not entry.get("parent")
             and isinstance(entry.get("id"), str) and entry["id"].strip()}
    return next(iter(names)) if len(names) == 1 else "Neso"


def install_model_catalog(app, upstream, context_length, *, reasoning_efforts=(DEFAULT_REASONING_EFFORT,)):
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

    async def codex_models(request):
        display_name = "Neso"
        headers = {"Authorization": request.headers["Authorization"]} if "Authorization" in request.headers else {}
        try:
            async with client.get(upstream.rstrip("/") + "/v1/models", headers=headers,
                                  timeout=aiohttp.ClientTimeout(total=3), allow_redirects=False,
                                  auto_decompress=True) as response:
                if response.status == 200:
                    display_name = upstream_model_name(await response.json(content_type=None))
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            # Discovery remains usable while SGLang is starting or unavailable.
            # Do not retain a stale display name after an upstream change.
            pass
        return web.json_response(model_catalog(context_length, display_name, reasoning_efforts=reasoning_efforts),
                                 headers={"Cache-Control": "no-cache"})

    app.cleanup_ctx.append(client_lifetime)
    app.middlewares.append(upstream_models)
    app.router.add_get("/codex/models", codex_models)
