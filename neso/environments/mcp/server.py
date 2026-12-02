"""HTTP transport and MCP presentation for a worker-owned environment episode."""

from __future__ import annotations

# Adapted from MolinxScale tools/robot_mcp_server.py (Apache-2.0).

import asyncio
import json
import secrets
import socket
from contextlib import asynccontextmanager, contextmanager

import anyio
import jsonschema
import uvicorn
from mcp import types as mcp_types
from mcp.server import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .schemas import (
    INITIALIZATION_REQUIRED, OBSERVATION_TOOLS, ROBODOJO_SERVER_INSTRUCTIONS,
    SERVER_INSTRUCTIONS, tool_definitions,
)

ENVIRONMENT_URI = "robot://environment"


class _HTTPServer(uvicorn.Server):
    async def serve(self, sockets=None):
        try:
            await super().serve(sockets=sockets)
        except SystemExit as exc:
            # Uvicorn startup failure must not stop Ray's actor event loop.
            raise RuntimeError("Robot MCP startup failed; see this actor's Ray logs") from exc

    @contextmanager
    def capture_signals(self):
        yield  # The hosting worker owns process signals.




class MCPServer:
    """Serve one authenticated MCP session, using only explicit worker callbacks."""

    def __init__(self, *, environment, bind_host, token, call_environment, get_environment_info,
                 on_tool_call=None, on_session_end=None):
        self.bind_host, self.token = bind_host, token
        self.call_environment = call_environment
        self.get_environment_info = get_environment_info
        self.on_tool_call = on_tool_call
        self.robodojo = environment.lower() == "robodojo"
        self.closing = False
        self._stop = asyncio.Event()
        self._listener = self._server = self._task = None
        if self.robodojo:
            instructions = ROBODOJO_SERVER_INSTRUCTIONS
            self._resource_description = "Robot type, RGB camera views, units and scene-frame TCP conventions"
        else:
            instructions = SERVER_INSTRUCTIONS
            self._resource_description = "Robot type, RGB camera views, units and base-frame EEF conventions"
        self.protocol = Server(
            f"{environment.lower()}-robot", version="1.0.0",
            on_list_tools=self._list_tools, on_call_tool=self._call_tool,
            on_list_resources=self._list_resources, on_read_resource=self._read_resource,
            instructions=instructions,
        )
        # Requests carry a per-episode bearer token and use a cluster IP.
        self.sessions = StreamableHTTPSessionManager(
            self.protocol, max_sessions=1, session_idle_timeout=None,
            max_request_body_size=8 * 1024 * 1024,
            security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        )
        self.app = Starlette(routes=[Route("/mcp", self, methods=["GET", "POST", "DELETE"])],
                             lifespan=self._lifespan)

    async def start(self, *, port=0):
        """Start serving and return the bound port; native setup belongs to the caller."""
        if self.closing or self._task is not None:
            raise RuntimeError("MCP server already started or closing")
        try:
            self._listener = socket.socket()
            self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._listener.bind((self.bind_host, port))
            self._listener.listen(128)
            self._server = _HTTPServer(uvicorn.Config(self.app, log_level="warning", lifespan="on",
                                                    timeout_graceful_shutdown=None))
            self._task = asyncio.create_task(self._server.serve(sockets=[self._listener]))
            while not self._server.started:
                if self._task.done():
                    await self._task
                    raise RuntimeError("Robot MCP startup failed; see this actor's Ray logs")
                if self.closing:
                    raise RuntimeError("MCP server closed during startup")
                await asyncio.sleep(.05)
            self.check_running()
            return self._listener.getsockname()[1]
        except BaseException:
            await self.close()
            raise

    def check_running(self):
        if self.closing or self._task is None or self._task.done():
            raise RuntimeError("Environment worker HTTP server has stopped")

    async def close(self):
        """End SDK sessions before waiting for Uvicorn's persistent HTTP streams."""
        self.closing = True
        self._stop.set()
        try:
            if self._server is not None:
                self._server.should_exit = True
            if self._task is not None:
                await asyncio.shield(asyncio.gather(self._task, return_exceptions=True))
        finally:
            if self._listener is not None:
                self._listener.close()

    @asynccontextmanager
    async def _lifespan(self, app):
        async with anyio.create_task_group() as sessions:
            await sessions.start(self._run_sessions)
            try:
                yield
            finally:
                self._stop.set()

    async def _run_sessions(self, *, task_status):
        # This separate task lets close() terminate persistent streams before
        # Uvicorn waits for them, without a shutdown deadline.
        async with self.sessions.run():
            task_status.started()
            await self._stop.wait()

    async def __call__(self, scope, receive, send):
        request = Request(scope)
        if not secrets.compare_digest(request.headers.get("authorization", ""), "Bearer " + self.token):
            await JSONResponse({"error": "unauthorized"}, status_code=401)(scope, receive, send)
            return
        if self.closing:
            await JSONResponse({"error": "environment is closing"}, status_code=503)(scope, receive, send)
            return
        await self.sessions.handle_request(scope, receive, send)

    def _require_initialized(self):
        if not self.get_environment_info().get("initialized", False):
            raise RuntimeError(INITIALIZATION_REQUIRED)

    async def _list_tools(self, ctx, params):
        return mcp_types.ListToolsResult(
            tools=[mcp_types.Tool(**definition) for definition in tool_definitions(self.get_environment_info())]
        )

    async def _call_tool(self, ctx, params):
        name, arguments = params.name, params.arguments or {}
        if self.on_tool_call and name in {d["name"] for d in tool_definitions(self.get_environment_info(), for_validation=True)}:
            self.on_tool_call()
        # A disconnected client must not interrupt a physical movement.
        with anyio.CancelScope(shield=True):
            try:
                if name != "init":
                    self._require_initialized()
                definitions = {
                    tool["name"]: tool for tool in tool_definitions(self.get_environment_info(), for_validation=True)
                }
                if name not in definitions:
                    raise ValueError(f"Unknown tool: {name}")
                json.dumps(arguments, allow_nan=False)
                jsonschema.validate(arguments, definitions[name]["inputSchema"])
                result = await self.call_environment(name, arguments)
                # init may discover cameras and coordinate frames; validate against fresh metadata.
                jsonschema.validate(
                    result,
                    {tool["name"]: tool for tool in
                     tool_definitions(self.get_environment_info(), for_validation=True)}[name]["outputSchema"],
                )
                return _tool_result(name, result, digits=4 if self.robodojo else 5)
            except Exception as exc:  # noqa: BLE001 - MCP tool errors must reach the calling client
                message = exc.message if isinstance(exc, jsonschema.ValidationError) else str(exc)
                return mcp_types.CallToolResult(
                    is_error=True, content=[mcp_types.TextContent(type="text", text=message)]
                )

    async def _list_resources(self, ctx, params):
        return mcp_types.ListResourcesResult(resources=[mcp_types.Resource(
            uri=ENVIRONMENT_URI, name="environment",
            description=self._resource_description, mime_type="application/json",
        )])

    async def _read_resource(self, ctx, params):
        self._require_initialized()
        if params.uri != ENVIRONMENT_URI:
            raise ValueError(f"Unknown resource: {params.uri}")
        info = await self.call_environment("get_environment_info", {})
        return mcp_types.ReadResourceResult(contents=[mcp_types.TextResourceContents(
            uri=ENVIRONMENT_URI, text=json.dumps(info, allow_nan=False), mime_type="application/json",
        )])


def _round_state(value, digits=5):
    """Round every public state float, retaining numeric types and precise source feedback."""
    if isinstance(value, dict):
        return {key: _round_state(item, digits) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_state(item, digits) for item in value]
    if isinstance(value, float):
        return round(value, digits) or 0.0
    return value


def _tool_result(name, result, *, digits=5):
    """Format the agent-facing copy; keep precise feedback and raw depth internal."""
    text_result = result
    meta = None
    if name in OBSERVATION_TOOLS:
        observation = result if name == "get_observation" else result["observation"]
        from .control import CAPTURE_KEY, RAW_OBSERVATION_KEY, STEREO_KEY

        capture = observation.get("_meta", {}).get(CAPTURE_KEY)
        if capture is not None:
            meta = {CAPTURE_KEY: capture,
                    RAW_OBSERVATION_KEY: {key: observation[key] for key in ("state", "images")}}
        stereo = observation.get("_meta", {}).get(STEREO_KEY)
        if stereo is not None:
            meta = {**(meta or {}), STEREO_KEY: stereo,
                    RAW_OBSERVATION_KEY: {key: observation[key] for key in ("state", "images")}}
        text_observation = {
            "state": _round_state(observation["state"], digits),
            "images": {
                camera: {key: value for key, value in image.items() if key != "data"}
                for camera, image in observation["images"].items()
                if not (capture or {}).get("rgb_only_receipt") or image["mimeType"] == "image/png"
            },
        }
        text_result = (text_observation if name == "get_observation" else
                       {**result, "observation": text_observation})
        if "feedback" in result:
            feedback = result["feedback"]
            text_result["feedback"] = {**feedback, "arms": _round_state(feedback["arms"], digits)}
    content = [mcp_types.TextContent(type="text", text=json.dumps(text_result, allow_nan=False))]
    if name in OBSERVATION_TOOLS:
        content.extend(
            mcp_types.ImageContent(type="image", data=image["data"], mime_type=image["mimeType"])
            for image in observation["images"].values() if image["mimeType"] == "image/png"
        )
        # Non-null structuredContent shadows image blocks in Codex 0.162.1,
        # even when it is an empty object. Base64 must also stay out of text.
        return mcp_types.CallToolResult(content=content, meta=meta)
    return mcp_types.CallToolResult(content=content, structured_content=result)
