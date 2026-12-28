"""Run the adapter for interactive Codex conversations with a Neso Qwen3.8 checkpoint."""

import argparse
import asyncio
import fcntl
import json
import logging
import math
import re
import secrets
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web, ClientSession, ClientTimeout, ClientError, WSCloseCode
from neso.agent.adapters import DEFAULT_REASONING_EFFORT
from neso.agent.adapters.processing import load_tokenizer
from neso.rollout import evaluation_model_settings

from neso.agent.recorder import EpisodeIndexer, EpisodeRecorder


ROLLOUT_SESSION_PREFIX = "neso-rollout-"
logger = logging.getLogger(__name__)


@dataclass
class InteractiveSession:
    thread_id: str
    expires_at: float
    timer: asyncio.TimerHandle | None = None


@contextmanager
def recording_service(directory, adapter):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((directory / ".codex-adapter.lock").open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another Codex adapter is recording in {directory}") from None
        index = EpisodeIndexer(directory)
        stack.callback(index.close)
        recorder = EpisodeRecorder(directory, tokenizer=adapter.tokenizer, reasoning_parser=adapter.reasoning_parser,
                                   episode_indexer=index)
        index.flush()
        adapter.debug_callback = recorder.model_turn
        try:
            yield recorder
        finally:
            adapter.debug_callback = None


def request_thread_id(headers):
    thread_id = headers.get("thread-id")
    if thread_id is None and "x-codex-turn-metadata" in headers:
        try:
            metadata = json.loads(headers["x-codex-turn-metadata"])
        except ValueError:
            raise web.HTTPBadRequest(text="Invalid x-codex-turn-metadata") from None
        if isinstance(metadata, dict):
            thread_id = metadata.get("thread_id")
    if not isinstance(thread_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", thread_id):
        raise web.HTTPBadRequest(text="Each chat requires a valid thread-id")
    return thread_id


def build_app(checkpoint, sglang_url, context_length, *, record_dir=None,
              image_cache_bytes=None, image_preprocess_cache_bytes=None,
              max_new_tokens=16384, temperature=1.0, stop_token_ids=None,
              session_ttl=300, max_context_images=512):
    if type(context_length) is not int or context_length <= 8:
        raise ValueError("context_length must exceed the 8-token reserve")
    max_context_tokens = context_length - 8
    if type(max_context_images) is not int or max_context_images < 1:
        raise ValueError("max_context_images must be a positive integer")
    if not math.isfinite(session_ttl) or session_ttl < 0:
        raise ValueError("session_ttl must be finite and nonnegative")
    from neso.agent.adapters.responses import MultimodalResponsesAdapter
    from neso.agent.adapters.responses_ws import serve_responses
    from neso.agent.adapters.models import install_models_proxy

    run_id = "codex-" + uuid.uuid4().hex

    upstream = sglang_url.rstrip("/").removesuffix("/generate")
    args = SimpleNamespace(
        hf_checkpoint=checkpoint, sglang_context_length=context_length, robot_api_base_url=upstream,
        codex_max_context_images=max_context_images,
        codex_image_cache_bytes=image_cache_bytes,
        codex_image_preprocess_cache_bytes=image_preprocess_cache_bytes,
    )
    adapter = MultimodalResponsesAdapter(
        tokenizer=load_tokenizer(checkpoint, trust_remote_code=True),
        sglang_url=upstream,
        rollout_args=args, reasoning_parser="qwen3", tool_parser="qwen3_coder", resume_after_disconnect=True,
    )
    if stop_token_ids is None:
        eos = getattr(adapter.tokenizer, "eos_token_id", None)
        stop_token_ids = [eos] if isinstance(eos, int) else list(eos or [])
    sampling = {"max_new_tokens": max_new_tokens, "temperature": temperature}
    if stop_token_ids:
        sampling["stop_token_ids"] = stop_token_ids
    recorder = None
    locks = {}
    closing = {}
    interactive_threads = {}
    interactive_sessions = {}
    sockets = {}  # WebSocket -> owning rollout, or None for an interactive connection.
    expiry_tasks = set()

    def finish_recording(sid, reason=None):
        end = reason or ("interactive_session_error" if sid in adapter.turn_failures else "interactive_session_closed")
        recorder.finalize(sid, {"episode_termination": end})

    def open_session(sid, *, thread_id=None, settings=None):
        if recorder is not None:
            recorder.start(sid, task="Codex App / CLI",
                           metadata={"thread_id": thread_id} if thread_id is not None else None)
        adapter.open_session(
            sid, max_context_tokens=max_context_tokens,
            sampling_defaults=settings["sampling_defaults"] if settings else sampling,
            apply_chat_template_kwargs={"reasoning_effort": DEFAULT_REASONING_EFFORT},
        )
        if settings:
            adapter.store[sid].thinking_budget = settings["thinking_budget"]
        if recorder is not None:
            async def complete_tool_turn(tool_results):
                recorder.complete_turn(sid, None, tool_results=tool_results)

            adapter.bind_before_request(sid, complete_tool_turn)
        return asyncio.Lock()

    async def close_session(sid, *, reason=None):
        if sid not in locks:
            return
        if sid not in closing:
            async def cleanup():
                try:
                    # Stop generation before waiting on its request's lock.
                    await adapter.drop_session(sid, wait_timeout=0)
                    async with locks[sid]:
                        if recorder is not None:
                            finish_recording(sid, reason)
                finally:
                    session = interactive_sessions.pop(sid, None)
                    if session is not None:
                        if session.timer is not None:
                            session.timer.cancel()
                        if interactive_threads.get(session.thread_id) == sid:
                            interactive_threads.pop(session.thread_id)
                    adapter.release_environment(sid)
                    locks.pop(sid, None)
                    adapter.closed.discard(sid)
                    adapter._sid_turn_count.pop(sid, None)
                    closing.pop(sid, None)

            closing[sid] = asyncio.create_task(cleanup())
        # A disconnected DELETE client must not interrupt cleanup.
        await asyncio.shield(closing[sid])

    def expire_session(sid):
        async def expire():
            try:
                session = interactive_sessions.get(sid)
                # A request may have renewed the timer after this callback was queued.
                if session is not None and asyncio.get_running_loop().time() >= session.expires_at:
                    await close_session(sid, reason="session_expired")
            except Exception:
                logger.exception("Could not expire interactive session %s", sid)

        task = asyncio.create_task(expire())
        expiry_tasks.add(task)
        task.add_done_callback(expiry_tasks.discard)

    def renew_session(sid, received_at):
        session = interactive_sessions[sid]
        deadline = received_at + session_ttl
        if session_ttl and deadline > session.expires_at:
            session.expires_at = deadline
            if session.timer is not None:
                session.timer.cancel()
            session.timer = asyncio.get_running_loop().call_at(deadline, expire_session, sid)

    async def interactive_session(thread_id, received_at):
        loop = asyncio.get_running_loop()
        while (sid := interactive_threads.get(thread_id)) is not None:
            if sid in closing:
                await asyncio.shield(closing[sid])
            elif loop.time() >= interactive_sessions[sid].expires_at:
                await close_session(sid, reason="session_expired")
            else:
                renew_session(sid, received_at)
                return sid
        # Each retained segment has a fresh ID, including its recording and errors.
        sid = f"{run_id}-{uuid.uuid4().hex}"
        locks[sid] = open_session(sid, thread_id=thread_id)
        session = InteractiveSession(thread_id, loop.time() + session_ttl
                                     if session_ttl else math.inf)
        interactive_sessions[sid] = session
        interactive_threads[thread_id] = sid
        if session_ttl:
            session.timer = loop.call_at(session.expires_at, expire_session, sid)
        return sid

    async def checked_evaluation_settings():
        # Called once by the rollout runner before dispatching its episodes.
        try:
            async with ClientSession(timeout=ClientTimeout(total=10)) as client:
                async with client.get(upstream + "/get_server_info") as response:
                    response.raise_for_status()
                    info = await response.json()
        except (ClientError, asyncio.TimeoutError, ValueError) as exc:
            raise web.HTTPBadGateway(text=f"Cannot inspect SGLang configuration: {exc}") from exc
        server = info.get("server_args", info) if isinstance(info, dict) else {}
        if not isinstance(server, dict):
            raise web.HTTPBadGateway(text="Invalid SGLang server configuration")
        if server.get("enable_strict_thinking") is not True or server.get("grammar_backend") != "xgrammar":
            raise web.HTTPBadRequest(text="LIBERO/RoboDojo thinking budget requires SGLang --enable-strict-thinking "
                                     "--grammar-backend xgrammar")
        settings = evaluation_model_settings()
        if not set(settings["sampling_defaults"]["stop_token_ids"]) <= set(adapter.tokenizer.all_special_ids):
            raise web.HTTPBadRequest(text="Checkpoint stop-token IDs do not match the evaluation baseline")
        return settings

    async def create_rollout_session(request):
        try:
            options = await request.json() if request.can_read_body else {}
        except ValueError:
            raise web.HTTPBadRequest(text="Expected a JSON object") from None
        if not isinstance(options, dict) or options.keys() - {"evaluation"} or options.get("evaluation") not in (None, "libero", "robodojo"):
            raise web.HTTPBadRequest(text="evaluation must be libero, robodojo or omitted")
        settings = evaluation_model_settings() if options.get("evaluation") else None
        sid = ROLLOUT_SESSION_PREFIX + uuid.uuid4().hex
        locks[sid] = open_session(sid, settings=settings)
        return web.json_response({"session_id": sid}, status=201)

    async def delete_rollout_session(request):
        sid = request.match_info["sid"]
        if (not re.fullmatch(ROLLOUT_SESSION_PREFIX + r"[0-9a-f]{32}", sid)
                or not secrets.compare_digest(request.headers.get("Authorization", ""), "Bearer " + sid)):
            raise web.HTTPForbidden(text="A rollout session requires its own bearer token")
        await close_session(sid)
        await asyncio.gather(*(ws.close() for ws, owner in sockets.items() if owner == sid))
        return web.Response(status=204)

    @web.middleware
    async def route_chat(request, handler):
        if request.path != "/v1/responses" or request.method == "GET":
            return await handler(request)
        token = request.headers.get("Authorization", "").removeprefix("Bearer ")
        managed_rollout = token.startswith(ROLLOUT_SESSION_PREFIX)
        thread_id = None if managed_rollout else request_thread_id(request.headers)
        received_at = asyncio.get_running_loop().time()
        while True:
            sid = token if managed_rollout else await interactive_session(thread_id, received_at)
            if sid not in locks or sid in closing:
                if managed_rollout:
                    raise web.HTTPGone(text="Rollout session is closed or unknown")
                continue
            # Slime reads its session ID from the bearer header on the internal request.
            headers = request.headers.copy()
            headers["Authorization"] = f"Bearer {sid}"
            lock = locks[sid]
            async with lock:
                if locks.get(sid) is not lock or sid in closing:
                    if managed_rollout:
                        raise web.HTTPGone(text="Session is closing")
                    # A queued request must acquire the replacement session's lock.
                    continue
                session = interactive_sessions.get(sid)
                if session is not None and asyncio.get_running_loop().time() >= session.expires_at:
                    # Release this lock before draining and rebuilding the expired session.
                    continue
                return await handler(request.clone(headers=headers))

    async def session_lifetime(app):
        nonlocal recorder
        with ExitStack() as services:
            if record_dir:
                recorder = services.enter_context(recording_service(record_dir, adapter))
            try:
                yield
            finally:
                for session in interactive_sessions.values():
                    if session.timer is not None:
                        session.timer.cancel()
                if expiry_tasks:
                    await asyncio.gather(*expiry_tasks)
                results = await asyncio.gather(*(close_session(sid) for sid in list(locks)),
                                               return_exceptions=True)
                for result in results:
                    if isinstance(result, BaseException):
                        raise result

    async def websocket(request):
        token = request.headers.get("Authorization", "").removeprefix("Bearer ")
        rollout = token if token.startswith(ROLLOUT_SESSION_PREFIX) else None
        rollout_lock = locks.get(rollout)
        if rollout is not None and (rollout_lock is None or rollout in closing):
            raise web.HTTPGone(text="Rollout session is closed or unknown")

        ws = web.WebSocketResponse(max_msg_size=request.client_max_size, heartbeat=30.0)
        await ws.prepare(request)
        sid = None

        async def run_turn(body, *, new_chain):
            nonlocal sid
            if rollout_lock is not None:
                # Serialize with POST on the registered session, including its evaluation settings.
                async with rollout_lock:
                    if locks.get(rollout) is not rollout_lock or rollout in closing:
                        return web.json_response({"error": {
                            "type": "invalid_request_error", "code": "session_closed", "message": "Rollout session is closed",
                        }}, status=410)
                    return await adapter.run_turn(request, body, sid=rollout)
            if new_chain:
                # Prompt prefixes, errors and recordings belong to a single response chain.
                if sid is not None:
                    await close_session(sid)
                sid = f"{run_id}-{uuid.uuid4().hex}"
                locks[sid] = open_session(sid)
            return await adapter.run_turn(request, body, sid=sid)

        sockets[ws] = rollout
        try:
            await serve_responses(ws, run_turn)
        finally:
            sockets.pop(ws)
            if sid is not None:
                await close_session(sid)
        return ws

    async def close_sockets(app):
        await asyncio.gather(*(ws.close(code=WSCloseCode.GOING_AWAY) for ws in sockets))

    adapter.app.router.add_get("/v1/responses", websocket, allow_head=False)
    adapter.app.on_shutdown.append(close_sockets)
    adapter.app.middlewares.append(route_chat)
    adapter.app.cleanup_ctx.append(session_lifetime)

    async def inference_info(request):
        import hashlib
        import importlib.metadata
        config_files = ("config.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.jinja")
        fingerprints = {name: hashlib.sha256((Path(checkpoint) / name).read_bytes()).hexdigest()
                        for name in config_files if (Path(checkpoint) / name).is_file()}
        versions = {}
        for name in ("torch", "transformers", "sglang"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
        settings = await checked_evaluation_settings() if request.query.get("evaluation") in ("libero", "robodojo") else None
        return web.json_response({"checkpoint": str(checkpoint), "context_length": context_length,
                                  "max_context_tokens": max_context_tokens,
                                  "sampling_defaults": sampling, "config_sha256": fingerprints,
                                  "default_reasoning_effort": DEFAULT_REASONING_EFFORT,
                                  "supported_reasoning_efforts": adapter.reasoning_efforts,
                                  "session_ttl": session_ttl,
                                  "max_context_images": max_context_images,
                                  "libero_evaluation": settings, "robodojo_evaluation": settings,
                                  "packages": versions})

    adapter.app.router.add_get("/neso/info", inference_info)
    adapter.app.router.add_post("/neso/rollout-sessions", create_rollout_session)
    adapter.app.router.add_delete("/neso/rollout-sessions/{sid}", delete_rollout_session)
    install_models_proxy(adapter.app, upstream)
    return adapter.app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-checkpoint", required=True)
    parser.add_argument("--sglang-url", default="http://127.0.0.1:18000",
                        help="SGLang inference URL (default: %(default)s)")
    parser.add_argument("--context-length", type=int, required=True,
                        help="SGLang context window; the adapter reserves 8 tokens")
    parser.add_argument("--host", default="127.0.0.1", help="Adapter listen address (default: %(default)s)")
    parser.add_argument("--port", type=int, default=18001, help="Adapter listen port (default: %(default)s)")
    parser.add_argument("--record-dir", help="Dedicated interactive Viewer directory")
    parser.add_argument("--session-ttl", type=float, default=300,
                        help="Expire App/CLI sessions after this many seconds without a new request; "
                             "cancels active generation at expiry; "
                             "0 disables expiry (default: %(default)s). Does not expire rollout sessions.")
    parser.add_argument("--max-context-images", type=int, default=512,
                        help="Maximum images in one request, including history, for App/CLI and rollout "
                             "(default: %(default)s)")
    parser.add_argument("--codex-image-cache-bytes", type=int)
    parser.add_argument("--codex-image-preprocess-cache-bytes", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--stop-token-id", type=int, action="append", help="Repeatable; defaults to tokenizer EOS IDs")
    options = parser.parse_args()
    if options.max_context_images < 1:
        parser.error("max-context-images must be positive")
    if options.context_length <= 8:
        parser.error("--context-length must exceed the 8-token reserve")
    if not math.isfinite(options.session_ttl) or options.session_ttl < 0:
        parser.error("session-ttl must be finite and nonnegative")
    if options.max_new_tokens <= 0 or not math.isfinite(options.temperature) or options.temperature < 0:
        parser.error("max-new-tokens must be positive and temperature finite/nonnegative")
    if options.stop_token_id and any(token < 0 for token in options.stop_token_id):
        parser.error("stop-token-id must be nonnegative")

    app = build_app(options.hf_checkpoint, options.sglang_url, options.context_length, record_dir=options.record_dir,
                    image_cache_bytes=options.codex_image_cache_bytes,
                    image_preprocess_cache_bytes=options.codex_image_preprocess_cache_bytes,
                    max_new_tokens=options.max_new_tokens, temperature=options.temperature,
                    stop_token_ids=options.stop_token_id,
                    session_ttl=options.session_ttl, max_context_images=options.max_context_images)
    web.run_app(app, host=options.host, port=options.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
