"""Transparent native MCP boundary for the owned enhancement service.

No result processing, policy, model API, or automatic tool-call retry lives here.
The inner service performs enhancements exactly once before returning a result.
"""
import copy
import asyncio
from functools import wraps
import json
import os
from pathlib import Path
import time

from mcp import types
from mcp.server import Server

VERSION = "0.1.0"
from .config import write_private
from .config import digest, wire


def draining_handler(method):
    @wraps(method)
    async def tracked(self, ctx, params):
        request = ctx.request_id
        if self.closing and request not in self._pending:
            raise RuntimeError('Native Plugin is closing; no new tool was forwarded')
        task = asyncio.current_task()
        self._active.add(task)
        self._drained.clear()
        try:
            return await method(self, ctx, params)
        finally:
            self._active.discard(task)
            self._pending.discard(request)
            if not self._active and not self._pending:
                self._drained.set()
    return tracked


class EnhancementBridge:
    def __init__(self, remote, initialized, state, *, drain_timeout=None):
        self.remote = remote
        self.state = Path(state)
        self.front_session = None
        self.sequence = 0
        self.closing = False
        self._active = set()
        self._pending = set()
        self._drained = asyncio.Event()
        self._drained.set()
        self._drain_timeout = drain_timeout or (lambda: 360)
        write_private(self.state / 'upstream_initialize.json',
                      initialized.model_dump(mode='json', by_alias=True, exclude_none=True))
        index=remote.capability_index()
        instructions=(initialized.instructions or '')+'\nEnabled capabilities: '+json.dumps(index['modules'],separators=(',',':'))+'\nChoose tools as needed; plugins do not execute robot actions.'
        self.server = Server('robot-capabilities', version=VERSION,
            instructions=instructions,
            on_list_tools=self.tools, on_call_tool=self.call,
            on_list_resources=self.resources, on_read_resource=self.resource)

    @property
    def active_count(self):
        return len(self._active) + len(self._pending)

    def admit_wire(self, line):
        try:
            value = json.loads(line)
        except ValueError:
            return
        if (isinstance(value, dict) and value.get('method') in {
                'tools/list', 'tools/call', 'resources/list', 'resources/read'}
                and isinstance(value.get('id'), (str, int))):
            self._pending.add(value['id'])
            self._drained.clear()

    def begin_shutdown(self):
        self.closing = True

    async def drain(self):
        self.begin_shutdown()
        await asyncio.wait_for(self._drained.wait(), self._drain_timeout())

    def append(self, filename, record):
        fd = os.open(self.state / filename, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, 'w') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')

    async def notification(self, message):
        if isinstance(message, types.ToolListChangedNotification) and self.front_session is not None:
            await self.front_session.send_tool_list_changed()

    @draining_handler
    async def tools(self, ctx, params):
        self.front_session = ctx.session
        result = await self.remote.list_tools(params=params)
        names = [tool.name for tool in result.tools]
        if len(names) != len(set(names)):
            raise RuntimeError('Duplicate tools in the enhancement-service catalog')
        write_private(self.state / 'tool_catalog.json', wire(result))
        return result

    @draining_handler
    async def call(self, ctx, params):
        self.front_session = ctx.session
        self.sequence += 1
        entry = dict(sequence=self.sequence, native_mcp_request_id=ctx.request_id,
            name=params.name, arguments=copy.deepcopy(params.arguments or {}),
            started_at_ns=time.time_ns())
        self.append('transport_events.jsonl', dict(entry, event='started'))
        started = time.monotonic()
        try:
            result = await self.remote.call_tool(params.name, params.arguments or {},
                                                read_timeout_seconds=self.remote.config['tool_timeout'])
            value = wire(result)
            feedback = value.get('_meta', {}).get('neso/publicFeedback', {})
            entry.update(status='tool_error' if result.is_error else 'returned',
                result_sha256=digest(value),
                upstream_mcp_request_id=feedback.get('request_id'),
                feedback_result_id=feedback.get('result_id'))
            return result
        except BaseException as error:
            entry.update(status='transport_error', error={
                'type': type(error).__name__, 'message': str(error)},
                outcome_unknown=True, automatically_retried=False)
            raise
        finally:
            entry.update(returned_at_ns=time.time_ns(), elapsed_seconds=time.monotonic()-started)
            self.append('transport_calls.jsonl', entry)
            self.append('transport_events.jsonl', dict(entry, event='finished'))

    @draining_handler
    async def resources(self, ctx, params):
        return await self.remote.list_resources(params=params)

    @draining_handler
    async def resource(self, ctx, params):
        return await self.remote.read_resource(str(params.uri),
            meta=params.meta, input_responses=params.input_responses,
            request_state=params.request_state, allow_input_required=True)
