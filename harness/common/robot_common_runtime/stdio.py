"""Native Plugin worker owns enhancement, upstream session and finalization."""
import asyncio
import io
import json
import os
from pathlib import Path
import signal
import sys
import time
import uuid
import hashlib
from contextlib import asynccontextmanager
from .config import read_private, validate, write_private


def error_record(error):
    record = {'type': type(error).__name__, 'message': str(error)}
    if isinstance(error, BaseExceptionGroup):
        record['causes'] = [error_record(cause) for cause in error.exceptions]
    return record


@asynccontextmanager
async def bounded_upstream(factory, endpoint, http, *, remaining, stop, events, timeout_factory):
    """Close the SDK transport in this same task under the remaining deadline.

    Changing HTTP timeout only on a successful export leaves failed drain/export
    paths with the original 420-second DELETE timeout. Always tighten it before
    __aexit__, and retain both the body error and any close failure separately.
    """
    context = factory(endpoint, http_client=http, max_sse_event_size=None)
    streams = await context.__aenter__()
    error_info = (None, None, None)
    try:
        yield streams
    except BaseException as error:
        error_info = sys.exc_info()
        stop('runtime_scope_error')
        events.append(dict(stage='runtime_scope', error_type=type(error).__name__,
                           message=str(error), at_ns=time.time_ns()))
        raise
    finally:
        stop('upstream_scope_exit')
        budget = remaining()
        http.timeout = timeout_factory(budget)
        started = time.monotonic()
        try:
            async with asyncio.timeout(budget):
                await context.__aexit__(*error_info)
        except BaseException as error:
            events.append(dict(stage='upstream_close', error_type=type(error).__name__,
                message=str(error), budget_seconds=budget,
                elapsed_seconds=time.monotonic()-started, at_ns=time.time_ns()))
            raise
        else:
            events.append(dict(stage='upstream_close', complete=True,
                budget_seconds=budget, elapsed_seconds=time.monotonic()-started,
                at_ns=time.time_ns()))


class NativeInput:
    """Delay wire EOF until all already admitted MCP handlers have drained."""
    def __init__(self, reader, transport, bridge, stop):
        self.reader, self.transport, self.bridge, self.stop = reader, transport, bridge, stop

    def __aiter__(self):
        return self.lines()

    async def lines(self):
        while True:
            line = await self.reader.readline()
            if not line:
                self.stop('native_stdin_eof')
                await self.bridge.drain()
                return
            if self.bridge.closing:
                await self.bridge.drain()
                return
            value = line.decode('utf-8', errors='replace')
            self.bridge.admit_wire(value)
            yield value

    def close(self):
        self.transport.close()


class NativeOutput:
    """A departed native client cannot cancel an already forwarded robot action."""
    def __init__(self, fd):
        self.fd = fd
        self.client_disconnected = False
        os.set_blocking(fd, False)

    async def write(self, value):
        if self.client_disconnected or self.fd is None:
            return
        pending = value.encode('utf-8')
        loop = asyncio.get_running_loop()
        while pending:
            try:
                pending = pending[os.write(self.fd, pending):]
            except BlockingIOError:
                future = loop.create_future()
                def writable():
                    if not future.done():
                        future.set_result(None)
                loop.add_writer(self.fd, writable)
                try:
                    await future
                finally:
                    loop.remove_writer(self.fd)
            except (BrokenPipeError, ConnectionResetError):
                self.client_disconnected = True
                return

    async def flush(self):
        return

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


async def run(filename, *, mcp_url=None, owner_fd=None, launcher_pid=None,
              stdio_closed_fd=None, session_id=None):
    data = validate(read_private(filename), mcp_url=mcp_url)
    sid = data.get('session_id') or session_id or 'app-' + uuid.uuid4().hex
    if session_id is not None and sid != session_id:
        raise ValueError('Worker session differs from the native entrypoint')
    state = Path(data['state_dir']) if data.get('session_id') else Path(data['state_dir']) / sid
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Acquire ownership before publishing anything. A duplicate worker must not
    # overwrite the active session's ready/resolved/final report.
    fd = os.open(state / 'owner.lock', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    data = dict(data, session_id=sid, state_dir=str(state))
    root = Path(__file__).resolve().parents[1]
    from .private import runtime_digest
    identity = dict(pid=os.getpid(), worker_pid=os.getpid(), native_entry_pid=launcher_pid,
        launch_file=str(root / 'launch.py'), runtime_root=str(root),
        runtime_sha256=runtime_digest(root), config_file=str(Path(filename).resolve()),
        config_sha256=hashlib.sha256(Path(filename).read_bytes()).hexdigest(),
        session_id=sid, state_dir=str(state),
        lifecycle_owner='plugin-native-stdio', worker_started_at_ns=time.time_ns())
    write_private(state / 'execution.json', identity)
    write_private(state / 'resolved.json', data)
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from mcp.server.stdio import stdio_server
    from .proxy import RobotProxy as URLProxy
    from .bridge import EnhancementBridge
    import httpx2 as httpx
    loop = asyncio.get_running_loop()
    stopped = asyncio.Event()
    reason = None
    shutdown_started = None
    bridge = None
    closed = False
    failure = None
    proxy = None
    recording = None
    output = None
    previous = {}
    cleanup_events = []

    def stop(why):
        nonlocal reason, shutdown_started
        if not stopped.is_set():
            reason, shutdown_started = why, time.monotonic()
            stopped.set()
        if bridge is not None:
            bridge.begin_shutdown()

    def remaining():
        elapsed = time.monotonic() - shutdown_started if shutdown_started is not None else 0
        return max(.001, data.get('shutdown_timeout', 360) - elapsed)

    def owner_closed():
        try:
            chunk = os.read(owner_fd, 1)
        except BlockingIOError:
            return
        if not chunk:
            loop.remove_reader(owner_fd)
            stop('native_entrypoint_closed')

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        previous[sig] = signal.getsignal(sig)
        loop.add_signal_handler(sig, stop, 'signal_' + str(sig))
    if owner_fd is not None:
        os.set_blocking(owner_fd, False)
        loop.add_reader(owner_fd, owner_closed)

    async def notification(message):
        if bridge is not None and not stopped.is_set():
            await bridge.notification(message)

    async def request_hook(request):
        if request.method == 'POST':
            try:
                body = json.loads(request.content)
                if body.get('method') in {'tools/call', 'resources/read'}:
                    event = dict(mcp_request_id=body.get('id'), method=body['method'],
                        params=body.get('params'), sent_at_ns=time.time_ns())
                    with (state / 'upstream_requests.jsonl').open('a') as stream:
                        stream.write(json.dumps(event) + '\n')
            except (ValueError, RuntimeError):
                pass

    async def response_hook(response):
        nonlocal closed
        if response.status_code >= 400:
            cleanup_events.append(dict(stage='upstream_http', method=response.request.method,
                                       status=response.status_code, at_ns=time.time_ns()))
        if response.request.method == 'DELETE':
            closed = response.status_code in (200, 204)

    def notify_stdio_closed():
        nonlocal stdio_closed_fd
        if stdio_closed_fd is not None:
            try:
                os.write(stdio_closed_fd, b'C')
            except BrokenPipeError:
                pass
            finally:
                os.close(stdio_closed_fd)
                stdio_closed_fd = None

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(data['tool_timeout']), trust_env=False,
                headers={'Authorization': 'Bearer ' + data['mcp_token']}, event_hooks={
                'request': [request_hook], 'response': [response_hook]}) as http:
            async with bounded_upstream(streamable_http_client, data['mcp_url'], http,
                    remaining=remaining, stop=stop, events=cleanup_events,
                    timeout_factory=httpx.Timeout) as (read, write):
                async with ClientSession(read, write, message_handler=notification) as remote:
                    async with asyncio.timeout(data['startup_timeout']):
                        initialized = await remote.initialize()
                        await remote.send_ping()
                        proxy = URLProxy(remote, data)
                        await proxy.validate_upstream(initialized)
                    bridge = EnhancementBridge(proxy, initialized, state,
                        drain_timeout=lambda: remaining())
                    if stopped.is_set():
                        bridge.begin_shutdown()
                    write_private(state / 'ready.json', dict(identity, transport='native-owned-stdio',
                        ready_at_ns=time.time_ns()))
                    # Duplicate the wire before diverting ordinary prints. These
                    # are nonblocking asyncio pipes, not uninterruptible threads.
                    input_fd, output_fd = os.dup(0), os.dup(1)
                    null_fd = os.open(os.devnull, os.O_RDONLY)
                    os.dup2(null_fd, 0); os.close(null_fd)
                    os.dup2(2, 1)
                    reader = asyncio.StreamReader(limit=2**31)
                    protocol = asyncio.StreamReaderProtocol(reader)
                    transport, _ = await loop.connect_read_pipe(lambda: protocol,
                                                               io.FileIO(input_fd, 'rb'))
                    incoming = NativeInput(reader, transport, bridge, stop)
                    output = NativeOutput(output_fd)
                    async def keepalive():
                        while True:
                            await asyncio.sleep(30)
                            await remote.send_ping()
                    ping = asyncio.create_task(keepalive())
                    serve = waiter = None
                    try:
                        async with stdio_server(stdin=incoming, stdout=output) as (stdin, stdout):
                            serve = asyncio.create_task(bridge.server.run(stdin, stdout,
                                bridge.server.create_initialization_options()))
                            waiter = asyncio.create_task(stopped.wait())
                            done, _ = await asyncio.wait([serve, waiter, ping],
                                                        return_when=asyncio.FIRST_COMPLETED)
                            if ping in done:
                                await ping
                            if serve in done:
                                await serve
                                stop('native_server_ended')
                            await bridge.drain()
                            incoming.close()
                            if not serve.done():
                                await asyncio.wait_for(asyncio.shield(serve), min(5, remaining()))
                    finally:
                        incoming.close()
                        for task in (serve, waiter, ping):
                            if task is not None:
                                task.cancel()
                        await asyncio.gather(*(task for task in (serve, waiter, ping)
                                               if task is not None), return_exceptions=True)
                        output.close()
                        notify_stdio_closed()
                    # The native pipe closes before private finalization. The
                    # host's EpisodeRecorder owns images and conversations.
                    recording = await asyncio.wait_for(proxy.download_recording(), remaining())
    except BaseException as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        failure = error_record(exc)
    finally:
        notify_stdio_closed()
        if owner_fd is not None:
            loop.remove_reader(owner_fd)
            os.close(owner_fd)
        for sig, handler in previous.items():
            loop.remove_signal_handler(sig)
            signal.signal(sig, handler)
        report = proxy.report(closed, recording) if proxy is not None else None
        if proxy is not None:
            write_private(state / 'auxiliary_calls.json', proxy.aux_calls)
        active = bridge.active_count if bridge is not None else 0
        write_private(state / 'final.json', dict(identity,
            schema='robot-capabilities-final-v1', complete=failure is None and closed and report is not None and active == 0,
            error=failure, report=report, shutdown_reason=reason,
            cleanup_events=cleanup_events,
            shutdown_timeout_seconds=data.get('shutdown_timeout', 360),
            shutdown_elapsed_seconds=(time.monotonic()-shutdown_started if shutdown_started is not None else None),
            active_requests_at_finalize=active,
            native_output_disconnected=bool(output and output.client_disconnected),
            native_delivery_note='Returned native receipts are archived; outputs after client disconnect are not claimed delivered.',
            worker_finished_at_ns=time.time_ns()))
    if failure is not None:
        raise RuntimeError('Native Plugin finalization failed; inspect final.json: ' + str(failure))
    if not closed:
        raise RuntimeError('Upstream MCP session close was not acknowledged')
