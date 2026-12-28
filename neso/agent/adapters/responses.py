"""Multimodal extension of the bundled Responses protocol adapter.

The _run_turn override is adapted from slime b2182cc5 (Apache-2.0).
Sampling uses the bundled inference-only generation helper.
Shared multimodal prompt preparation and generation live in adapters.common.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace

from aiohttp import web

from slime.agent.adapters import common as runtime_common
from slime.agent.adapters.common import PromptPrefix, Session
from slime.agent.adapters.responses import ResponsesAdapter
from slime.agent.parsing import parse_model_output

from . import DEFAULT_REASONING_EFFORT
from .processing import supported_reasoning_efforts
from .common import (
    PromptProcessor,
    call_multimodal_generate,
    effective_context_limit,
    multimodal_session_prompt_ids,
)
from ..errors import ModelRequestError, ProtocolError
from ..image_utils import ImageStore

__all__ = ["MultimodalResponsesAdapter"]

CALL_TYPES = ("function_call", "custom_tool_call")
OUTPUT_TYPES = ("function_call_output", "custom_tool_call_output")


def is_compaction_request(body, headers):
    """Read Codex's explicit request kind, independently of prompt text or size.

    The body metadata is canonical; the HTTP header is its compatibility form.
    See openai/codex codex-rs/core/src/responses_metadata.rs.
    """
    key = "x-codex-turn-metadata"
    client_metadata = body.get("client_metadata")
    values = (client_metadata.get(key) if isinstance(client_metadata, dict) else None, headers.get(key))
    for value in values:
        if not isinstance(value, str):
            continue
        try:
            metadata = json.loads(value)
        except ValueError:
            continue
        if isinstance(metadata, dict) and "request_kind" in metadata:
            return metadata["request_kind"] == "compaction"
    return False


def _image(part):
    kind = part.get("type")
    value = part.get("image_url", part.get("image"))
    detail = part.get("detail", "auto")
    if isinstance(value, dict):
        detail = value.get("detail", detail)
        value = value.get("url")
    if kind == "image" and part.get("data"):
        mime = part.get("mimeType", "image/png")
        value = f"data:{mime};base64,{part['data']}"
    if not isinstance(value, str) or not value:
        raise ProtocolError("Image requires image_url or inline MCP image data; file_id is unsupported")
    if detail not in ("auto", "low", "high", "original"):
        raise ProtocolError("Unsupported image detail")
    return {"type": "image", "image": value, "detail": detail}


def recorded_tool_results(items, turn_id, calls, previous_call_ids):
    """Read replies for the last turn without translating the full prompt."""
    if not isinstance(items, list) or not calls:
        return None
    wire_calls = [item for item in items if isinstance(item, dict) and item.get("type") in CALL_TYPES
                  and isinstance(item.get("call_id"), str) and item["call_id"] not in previous_call_ids]
    if len(wire_calls) != len(calls):
        return None
    # Match the final emitted calls, including those with no output yet.
    matched = {}
    for index, (wire, call) in enumerate(zip(wire_calls, calls, strict=True)):
        function = call["function"]
        name = wire.get("name")
        if namespace := wire.get("namespace"):
            name = f"{namespace}.{name}"
        arguments = ({"input": wire.get("input", "")} if wire["type"] == "custom_tool_call"
                     else wire.get("arguments"))
        try:
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
        except ValueError:
            return None
        call_id = wire.get("call_id")
        if (name != function["name"] or (arguments if arguments is not None else {}) != function["arguments"]
                or not isinstance(call_id, str) or not call_id or call_id in matched):
            return None
        matched[call_id] = {**function, "call_index": index}
    replies = []
    for item in items:
        if not isinstance(item, dict) or item.get("type") not in OUTPUT_TYPES:
            continue
        call_id = item.get("call_id")
        if not isinstance(call_id, str) or call_id not in matched:
            continue
        output = item.get("output")
        if isinstance(output, str):
            output = [output]
        if not isinstance(output, list):
            continue
        content = []
        for part in output:
            if isinstance(part, str):
                content.append({"type": "text", "text": part})
            elif isinstance(part, dict):
                kind = part.get("type")
                if kind in ("image", "image_url", "input_image"):
                    try:
                        content.append(_image(part))
                    except ProtocolError:
                        continue
                elif kind in ("text", "input_text", "output_text") and isinstance(part.get("text"), str):
                    content.append({"type": "text", "text": part["text"]})
        replies.append({"role": "tool", "tool_call_id": call_id, **matched.pop(call_id), "content": content})
    return (turn_id, replies) if replies else None


def translate_preserving_images(body, translate):
    """Keep upstream call ordering/namespaces/custom tools and restore images.

    Unique request-local markers cross upstream's text flattener, then become
    typed image parts before any model template is rendered. Never patch globals.
    """
    # Upstream translation reads the request without mutating it. Copy only
    # containers whose image content we replace, not the whole tool/history tree.
    body = dict(body)
    if isinstance(body.get("input"), list):
        body["input"] = [dict(item) for item in body["input"]]
    images = {}
    leading_instructions = True
    for item in body.get("input", []) if isinstance(body.get("input"), list) else []:
        kind = item.get("type", "message")
        role = item.get("role")
        if kind == "message" and role == "developer" and not leading_instructions:
            # Keep later context in order as plain user text before Slime wraps it.
            item["role"] = "user"
        if kind != "reasoning" and (kind != "message" or role not in ("system", "developer")):
            leading_instructions = False
        field = "output" if kind in ("function_call_output", "custom_tool_call_output") else "content"
        content = item.get(field)
        if not isinstance(content, list):
            continue
        replaced = []
        for part in content:
            if isinstance(part, str):
                replaced.append(part)
                continue
            if not isinstance(part, dict):
                raise ProtocolError("Invalid Responses content part")
            if part.get("type") in ("image", "image_url", "input_image"):
                if field == "content" and role != "user":
                    raise ProtocolError("Images are supported only in user/tool observations")
                marker = "__neso_image_" + uuid.uuid4().hex + "__"
                images[marker] = _image(part)
                replaced.append({"type": "input_text", "text": marker})
            elif part.get("type") in ("text", "input_text", "output_text"):
                replaced.append(part)
            else:
                raise ProtocolError("Unsupported content part: " + str(part.get("type")))
        item[field] = replaced
    messages, tools = translate(body)
    if images:
        pattern = re.compile("(" + "|".join(map(re.escape, images)) + ")")
        seen = []
        for message in messages:
            content = message.get("content", "")
            if not isinstance(content, str) or not pattern.search(content):
                continue
            parts = []
            for value in pattern.split(content):
                if value in images:
                    parts.append(images[value])
                    seen.append(value)
                elif value:
                    parts.append({"type": "text", "text": value})
            message["content"] = parts
        if sorted(seen) != sorted(images):
            raise ProtocolError("Upstream Responses translation lost or duplicated an image")
    return messages, tools


def share_image_strings(messages, session):
    """Share exact inline image strings across this session's history snapshots.

    HTTP JSON parsing creates fresh strings each turn; deepcopy preserves them.
    Keep the pool on the Session so finish/drop also release its ownership.
    """
    pool = getattr(session, "_robot_image_strings", None)
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") != "image":
                continue
            value = part["image"]
            if not value.startswith("data:") or ";base64," not in value:
                continue
            if pool is None:
                pool = session._robot_image_strings = {}
            part["image"] = pool.setdefault(value, value)


def wants_sse(request, body):
    return request.method == "POST" and (
        body.get("stream") is True or "text/event-stream" in request.headers.get("Accept", "")
    )


async def respond_error(request, body, error, *, in_tok=0, out_tok=0):
    """Emit only an error, never a completed tool call from a failed response.

    Codex 0.162.1 recognizes context overflow in SSE response.failed, but not in
    HTTP 400. Unknown SSE error codes are retryable, so terminal errors use HTTP
    400 with an explicit code/message instead. Do not disguise them as overload.
    """
    detail = {"type": "server_error" if error.retryable else "invalid_request_error",
              "code": error.code, "message": str(error)}
    stream = wants_sse(request, body)
    typed_stream_error = error.code == "context_length_exceeded" or error.retryable
    if not stream or not typed_stream_error:
        status = 503 if error.retryable else 400
        if error.code == "rate_limit_exceeded":
            status = 429
        return web.json_response({"error": detail}, status=status)
    response = {
        "id": "resp_" + uuid.uuid4().hex, "object": "response", "created_at": int(time.time()),
        "model": body.get("model", "Neso"), "status": "failed",
        "output": [], "error": detail, "incomplete_details": None,
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok,
                  "total_tokens": in_tok + out_tok},
    }
    result = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
    await result.prepare(request)
    for seq, (kind, value) in enumerate((
        ("response.created", {**response, "status": "in_progress", "error": None, "usage": None}),
        ("response.failed", response),
    )):
        event = {"type": kind, "sequence_number": seq, "response": value}
        await result.write(f"event: {kind}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n".encode())
    await result.write_eof()
    return result


class MultimodalResponsesAdapter(ResponsesAdapter):
    """Inherit wire protocol and lifecycle; extend generation and trajectory data."""

    def __init__(self, *, prompt_processor=None, generation_backend=None,
                 resume_after_disconnect: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.resume_after_disconnect = resume_after_disconnect
        self.generation_backend = generation_backend or call_multimodal_generate
        if prompt_processor is None:
            from .processing import load_processor

            checkpoint = self.rollout_args.hf_checkpoint
            processor = load_processor(checkpoint, trust_remote_code=True)
            if processor is None:
                raise ValueError("hf_checkpoint must contain a vision processor")
            prompt_processor = PromptProcessor(
                self.tokenizer, processor, checkpoint,
                max_images=getattr(self.rollout_args, "codex_max_context_images", 512),
                image_cache_bytes=getattr(self.rollout_args, "codex_image_preprocess_cache_bytes", None),
            )
        self.prompt_processor = prompt_processor
        self.reasoning_efforts = supported_reasoning_efforts(self.tokenizer, prompt_processor.processor)
        self.image_store = ImageStore(cache_max_bytes=getattr(self.rollout_args, "codex_image_cache_bytes", None))
        self.environment_bindings = {}
        self.before_request_callbacks = {}
        self.previous_tool_call_ids = {}
        self.turn_counts = {}
        self.turn_failures = {}
        self.turn_finishes = {}
        self.turn_truncations = {}
        self.generated_tokens = {}
        self.response_errors = {}
        self.retry_counts = {}
        # Image processing and tokenization are CPU work.
        # Keep the shared HF processor serial without blocking HTTP
        # responses, backend forwarding or cancellation on the adapter loop.
        self._prompt_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="robot-prompt")
        self.app.on_cleanup.append(self._close_prompt_executor)

    async def _close_prompt_executor(self, app):
        # The upstream app thread has a bounded shutdown wait. Cancel queued
        # work immediately; an already-running, read-only preparation can finish
        # and release its worker without keeping the HTTP loop alive.
        self._prompt_executor.shutdown(wait=False, cancel_futures=True)

    async def _prepare_prompt_async(self, messages, tools_schema, session):
        # Preparation only reads this session. Cancelling a queued future skips
        # it; a running CPU call may finish, but cannot generate or record a turn.
        # Carry the active trace context into the worker.
        return await asyncio.get_running_loop().run_in_executor(
            self._prompt_executor, copy_context().run,
            self._prepare_prompt, messages, tools_schema, session,
        )

    def bind_environment(self, sid, worker):
        self.environment_bindings[sid] = worker

    def bind_before_request(self, sid, callback):
        """Pass the preceding turn's tool results to a callback that may end the session."""
        self.before_request_callbacks[sid] = callback

    def _previous_tool_results(self, sid, items):
        session = self.store.get(sid)
        if session is None or not session.prompt_prefixes:
            return None
        prefix = session.prompt_prefixes[-1]
        return recorded_tool_results(items, prefix.turn.turn_id, prefix.messages[-1].get("tool_calls", []),
                                     self.previous_tool_call_ids.get(sid, frozenset()))

    def release_environment(self, sid):
        self.environment_bindings.pop(sid, None)
        self.before_request_callbacks.pop(sid, None)
        self.previous_tool_call_ids.pop(sid, None)
        self.turn_counts.pop(sid, None)
        self.turn_failures.pop(sid, None)
        self.turn_finishes.pop(sid, None)
        self.turn_truncations.pop(sid, None)
        self.generated_tokens.pop(sid, None)
        self.response_errors.pop(sid, None)
        self.retry_counts.pop(sid, None)

    async def _fail_request(self, request, body, sid, error):
        """Keep recoverable errors pending until a valid response is committed."""
        if error.truncation:
            if sid in self.retry_counts:
                self.retry_counts.pop(sid, None)
                self.turn_failures.pop(sid, None)
            self.turn_truncations[sid] = error.truncation
            # Context compaction may recover with a smaller prompt. Other
            # budget limits are terminal and cannot be fixed by resampling.
            if error.truncation != "context_limit":
                self.response_errors[sid] = error
        else:
            if error.retryable:
                count = self.retry_counts.get(sid, 0) + 1
                self.retry_counts[sid] = count
                if count > 3:
                    error = ModelRequestError("generation_retry_exhausted", str(error))
            self.turn_failures[sid] = f"{error.code}: {error}"
            if not error.retryable:
                self.retry_counts.pop(sid, None)
                self.response_errors[sid] = error
        self.logger.warning("[%s] sid=%s %s: %s", self.log_prefix, sid, error.code, error)
        return await respond_error(request, body, error)

    def _translate(self, body):
        return translate_preserving_images(body, super()._translate)

    def _prepare_prompt(self, messages, tools_schema, session):
        has_images = any(part.get("type") == "image" for msg in messages
                         if isinstance(msg.get("content"), list) for part in msg["content"])
        if not has_images:
            return runtime_common._session_prompt_ids(messages, self.tokenizer, tools=tools_schema, session=session), None
        prompt = self.prompt_processor.prepare(messages, tools_schema, self.image_store,
                                               session.apply_chat_template_kwargs)
        prompt_ids = multimodal_session_prompt_ids(
            messages, tools=tools_schema, session=session, processor=self.prompt_processor, prompt=prompt,
        )
        hashes = [image["sha256"] for image in prompt.image_manifest]
        # The inference transport reads image_data and the small grid only.
        # Retain only grids for prefix comparison; pixel tensors are ephemeral.
        train_inputs = {"image_grid_thw": prompt.train_inputs["image_grid_thw"]}
        return prompt_ids, {
            "image_data": prompt.image_data,
            "train_inputs": train_inputs,
            "image_hashes": hashes,
            "metadata": {"images": prompt.image_manifest, "processor": prompt.fingerprint},
        }

    async def _generate_turn(self, prompt_ids, session, body, *, session_id, multimodal):
        return await self.generation_backend(
            prompt_ids, session, body, adapter=self, session_id=session_id, multimodal=multimodal,
        )

    async def _run_turn(self, request: web.Request) -> web.StreamResponse:
        """One full agent turn: translate -> sglang -> parse -> append -> respond.

        Adapt the pinned upstream pipeline at prompt preparation and generation.
        Completed responses and lifecycle helpers use the inherited methods;
        errors and truncations are mapped explicitly for the Codex client.
        """
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("Responses body must be a JSON object")
        except (ValueError, web.HTTPException) as exc:
            sid = self._session_id(request, {})
            return await self._fail_request(request, {}, sid, ModelRequestError("invalid_request", str(exc)))
        return await self.run_turn(request, body)

    async def run_turn(self, request, body, *, sid=None):
        """Run a decoded POST or WebSocket turn through the same adapter pipeline."""
        reasoning = body.get("reasoning")
        if reasoning is not None and not isinstance(reasoning, dict):
            return await respond_error(request, body, ModelRequestError(
                "invalid_request", "reasoning must be an object"))
        effort = (reasoning or {}).get("effort")
        if effort is None:
            effort = DEFAULT_REASONING_EFFORT
        if effort not in self.reasoning_efforts:
            return await respond_error(request, body, ModelRequestError(
                "invalid_request", f"reasoning.effort must be one of {', '.join(self.reasoning_efforts)}"))
        self._preprocess_body(body)
        if sid is None:
            sid = self._session_id(request, body)
        if sid in self.closed:  # session drained; refuse stragglers
            self.logger.debug("[%s] sid=%s request after session closed", self.log_prefix, sid)
            return await respond_error(request, body, ModelRequestError("session_closed", "Session closed"))
        if sid in self.response_errors:
            return await respond_error(request, body, self.response_errors[sid])
        if sid in self.turn_failures and sid not in self.retry_counts:
            return await respond_error(request, body, ModelRequestError(
                "episode_invalidated", "Episode invalidated by an earlier model request failure"))
        if self.inflight.get(sid):
            self.turn_failures[sid] = "overlapping model requests"
            self.retry_counts.pop(sid, None)
            return await self._fail_request(request, body, sid, ModelRequestError(
                "overlapping_requests", "Only one model request per robot episode may run at a time"))
        tok = self.tokenizer
        s = self.store.setdefault(sid, Session())
        task = asyncio.current_task()
        self.inflight.setdefault(sid, set()).add(task)
        t0 = time.monotonic()
        response = None
        try:
            # The preceding response's tools have returned. Commit that turn
            # with its progress before preparing or generating another response.
            if callback := self.before_request_callbacks.get(sid):
                if await callback(self._previous_tool_results(sid, body.get("input"))):
                    reply = self._build_reply(SimpleNamespace(text="", tool_uses=[]), "stop", [], None)
                    stream = wants_sse(request, body)
                    return await self._respond(request, body, reply, 0, 0, stream)
            if self._check_turn_cap(sid) is not None:
                raise ModelRequestError("model_turn_limit", "Model request budget exhausted", truncation="turn_limit")

            # Complete recording of the preceding tool turn before dropping
            # prefixes. A changed template must not splice in old prompt tokens.
            if s.apply_chat_template_kwargs.get("reasoning_effort") != effort:
                s.prompt_prefixes.clear()
                s.apply_chat_template_kwargs = {**s.apply_chat_template_kwargs, "reasoning_effort": effort}
            translated, tools_schema = self._translate(body)
            share_image_strings(translated, s)
            prompt_ids, multimodal = await self._prepare_prompt_async(translated, tools_schema, s)
            params = runtime_common._sampling_params(
                s, body, max_token_keys=self.max_token_keys, stop_keys=self.stop_keys,
            )
            if int(params["max_new_tokens"]) <= 0:
                raise ModelRequestError("invalid_request", "max_output_tokens must be positive")

            turn = await self._generate_turn(
                prompt_ids, s, body, session_id=sid, multimodal=multimodal,
            )

            if turn.finish_reason not in {"stop", "length"} or (
                not turn.output_ids and turn.finish_reason != "length"
            ):
                raise ProtocolError(f"Incomplete model turn: {turn.finish_reason}, tokens={len(turn.output_ids)}")

            raw_output = tok.decode(turn.output_ids, skip_special_tokens=False) if turn.output_ids else ""
            budget_error = None
            if turn.finish_reason == "length":
                limit = effective_context_limit(self, s)
                context_full = limit is not None and len(prompt_ids) + len(turn.output_ids) >= limit
                budget_error = ModelRequestError(
                    "context_length_exceeded" if context_full else "max_output_tokens",
                    "Effective context window exhausted" if context_full else "Model output token budget exhausted",
                    truncation="context_limit" if context_full else "length",
                )
                # Preserve sampled terminal prefixes; no tool call
                # (even a parseable prefix) from an incomplete turn is emitted.
                reply = runtime_common.Reply({"role": "assistant", "content": raw_output}, "length", None)
                ill_formed = False
            else:
                parsed = parse_model_output(
                    raw_output,
                    tools_schema=tools_schema,
                    tool_parser_name=self.tool_parser,
                    reasoning_parser_name=self.reasoning_parser,
                )
                reply = self._build_reply(parsed, turn.finish_reason, translated, tools_schema)
                ill_formed = parsed.ill_formed
            turn_id = self.turn_counts.get(sid, 0) + 1 if turn.output_ids else -1
            if turn.output_ids:
                self.turn_counts[sid] = turn_id
            # Record explicit system inputs from this request, never infer compaction.
            system_prompts = [item for item in translated if item.get("role") == "system"]
            turn = dataclasses.replace(turn, ill_formed=ill_formed, turn_id=turn_id,
                                       recorded_system_prompts=tuple(system_prompts),
                                       is_compaction=is_compaction_request(body, request.headers))

            in_tok, out_tok = len(prompt_ids), len(turn.output_ids)
            stream = wants_sse(request, body)

            # Flush completion (or an explicit budget error) before staging the recording.
            # A validated truncated prefix is retained for recording without
            # publishing its partial tool calls to the client.
            try:
                if turn.output_ids and (worker := self.environment_bindings.get(sid)):
                    # Bind before any tool call can reach MCP; the worker serializes
                    # the barrier with movements already running in the episode.
                    await worker.begin_turn(turn_id)
                if budget_error:
                    self.turn_truncations[sid] = budget_error.truncation
                    if budget_error.truncation != "context_limit":
                        self.response_errors[sid] = budget_error
                    response = await respond_error(request, body, budget_error, in_tok=in_tok, out_tok=out_tok)
                else:
                    response = await self._respond(request, body, reply, in_tok, out_tok, stream)
            except (ConnectionResetError, asyncio.CancelledError) as e:
                if not self.resume_after_disconnect:
                    self.turn_failures[sid] = "model response did not flush"
                elif turn.output_ids:
                    # The chat can reuse the turn ID reserved for this undelivered response.
                    self.turn_counts[sid] -= 1
                self.logger.warning(
                    "[%s] sid=%s client disconnected before response flush: %s after %.1fs",
                    self.log_prefix,
                    sid,
                    type(e).__name__,
                    time.monotonic() - t0,
                )
                if isinstance(e, asyncio.CancelledError):
                    raise
                return web.Response(status=499, text="client disconnected")

            # Count validated generation before trajectory packing/REALIGN can
            # mask it; prompt, image and tool-response tokens are not generation.
            self.generated_tokens[sid] = self.generated_tokens.get(sid, 0) + out_tok
            self._run_debug_callback(sid, translated, tools_schema, reply.manager_message, turn)

            if not turn.output_ids:
                if sid in self.retry_counts:
                    self.retry_counts.pop(sid, None)
                    self.turn_failures.pop(sid, None)
                return response
            if not budget_error:
                self.turn_truncations.pop(sid, None)

            self.turn_finishes.setdefault(sid, []).append(turn.finish_reason)
            if sid in self.before_request_callbacks and isinstance(body.get("input"), list):
                seen = frozenset(item["call_id"] for item in body["input"] if item.get("type") in CALL_TYPES
                                 and isinstance(item.get("call_id"), str))
                self.previous_tool_call_ids[sid] = self.previous_tool_call_ids.get(sid, frozenset()) | seen
            s.prompt_prefixes.append(
                PromptPrefix(copy.deepcopy(translated + [reply.manager_message]), copy.deepcopy(tools_schema), turn)
            )
            if sid in self.retry_counts:
                self.retry_counts.pop(sid, None)
                self.turn_failures.pop(sid, None)
            return response
        except ModelRequestError as exc:
            return await self._fail_request(request, body, sid, exc)
        except Exception as exc:
            self.logger.exception("[%s] sid=%s model request failed", self.log_prefix, sid)
            error = ModelRequestError("generation_failed", f"{type(exc).__name__}: {str(exc)[:400]}")
            if response is not None:
                # A successful response is already on the wire. Never write a
                # second response or allow replay of tools it may have issued.
                self.turn_failures[sid] = str(error)
                self.response_errors[sid] = error
                self.retry_counts.pop(sid, None)
                return response
            return await self._fail_request(request, body, sid, error)
        except BaseException as exc:
            if not (self.resume_after_disconnect and isinstance(exc, asyncio.CancelledError)):
                self.turn_failures.setdefault(sid, f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self.inflight.get(sid, set()).discard(task)
