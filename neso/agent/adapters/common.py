"""Multimodal extensions to slime.agent.adapters.common.

Prepare image-bearing prompts and preserve sampled token prefixes, then delegate
sampling and interruption recovery to the pinned Slime helper. A turn-local
HTTP transport injects images, applies reasoning budgets and checks accounting.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import hashlib
import json
import threading
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby
from types import MethodType
from typing import TYPE_CHECKING, Any

import aiohttp
from aiohttp import web

from ..errors import ModelRequestError, ProtocolError, upstream_error
from ..image_utils import ImagePreprocessCache, collapse_image_spans, image_token_layout

# Budget and prompt helpers can be imported before the Slime runtime is loaded.
if TYPE_CHECKING:
    from slime.agent.adapters.common import BaseAdapter
    from ..trajectory import MultimodalTurnRecord


def _check_special_mm_tokens(self, text, text_inputs, modalities):
    # Transformers 5.12.1 iterates CPU tensors into scalar tensors before
    # counting. Keep the same validation, but reduce each row in torch.
    import torch
    from transformers.processing_utils import ProcessorMixin

    ids = text_inputs.get("input_ids")
    if (not isinstance(ids, torch.Tensor) or ids.ndim != 2
            or ids.device.type != "cpu" or ids.layout != torch.strided):
        return ProcessorMixin._check_special_mm_tokens(self, text, text_inputs, modalities)

    for modality in modalities:
        token_str = getattr(self, f"{modality}_token", None)
        token_id = getattr(self, f"{modality}_token_id", None)
        if token_str is not None and token_id is not None:
            ids_count = (ids == token_id).sum(dim=-1).tolist()
            text_count = [sample.count(token_str) for sample in text]
            if ids_count != text_count:
                raise ValueError(
                    f"Mismatch in `{modality}` token count between text and `input_ids`. Got ids={ids_count} and text={text_count}. "
                    "Likely due to `truncation='max_length'`. Please disable truncation or increase `max_length`."
                )


def optimize_mm_token_check(processor):
    """Optimize one processor's inherited 5.12.1 check; return whether enabled.

    Custom checks and unverified versions retain their own implementation.
    Install at construction, before the processor is shared with workers.
    """
    check = getattr(processor, "_check_special_mm_tokens", None)
    if getattr(check, "__func__", None) is _check_special_mm_tokens:
        return True
    if getattr(check, "__module__", None) != "transformers.processing_utils":
        return False

    try:
        if version("transformers") != "5.12.1":
            return False
    except PackageNotFoundError:
        return False

    from transformers.processing_utils import ProcessorMixin

    if getattr(check, "__func__", None) is not ProcessorMixin._check_special_mm_tokens:
        return False
    processor._check_special_mm_tokens = MethodType(_check_special_mm_tokens, processor)
    return True


@dataclasses.dataclass
class PreparedPrompt:
    text: str
    input_ids: list[int]
    image_data: list[str]
    train_inputs: dict | None
    image_manifest: list[dict]
    fingerprint: str


class PromptProcessor:
    def __init__(self, tokenizer, processor, checkpoint, *, max_images=512,
                 image_cache_bytes=None):
        if not isinstance(max_images, int) or max_images < 1:
            raise ValueError("max_images must be a positive integer")
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_images = max_images
        self.checkpoint = checkpoint
        self.lock = threading.Lock()
        processor_tokenizer = getattr(processor, "tokenizer", None)
        if processor_tokenizer is not None and processor_tokenizer.get_vocab() != tokenizer.get_vocab():
            raise ProtocolError("Tokenizer and vision processor vocabulary differ")
        optimize_mm_token_check(processor)
        self.image_cache = ImagePreprocessCache(processor, max_bytes=image_cache_bytes)
        self._refresh_fingerprint()

    def _refresh_fingerprint(self):
        image_processor = getattr(self.processor, "image_processor", None)
        info = {"checkpoint": self.checkpoint, "chat_template": getattr(self.processor, "chat_template", None)
                or getattr(self.tokenizer, "chat_template", None),
                "image_processor": image_processor.to_dict() if image_processor else None}
        self.fingerprint = hashlib.sha256(json.dumps(info, sort_keys=True, default=str).encode()).hexdigest()

    def prepare(self, messages, tools, store, template_kwargs=None):
        # HF processors can have mutable state; one shared processor per worker.
        with self.lock:
            self._refresh_fingerprint()
            return self._prepare(messages, tools, store, template_kwargs or {})

    def _prepare(self, messages, tools, store, kwargs):
        if {"tokenize", "add_generation_prompt", "tools", "return_dict"} & kwargs.keys():
            raise ProtocolError("Reserved apply_chat_template kwargs")
        parts = [part for msg in messages if isinstance(msg.get("content"), list)
                 for part in msg["content"] if part.get("type") == "image"]
        if len(parts) > self.max_images:
            raise ProtocolError("Too many images in model context")
        resolved = [store.resolve(part) for part in parts]
        renderer = self.processor or self.tokenizer
        text = renderer.apply_chat_template(messages, tools=tools, tokenize=False,
                                            add_generation_prompt=True, **kwargs)
        if not isinstance(text, str):
            raise ProtocolError("Chat template did not return a string")
        train_inputs = None
        if resolved:
            if self.processor is None:
                raise ProtocolError("Image-bearing request requires a vision processor")
            marker = getattr(self.processor, "image_token", "<|image_pad|>")
            if text.count(marker) != len(resolved):
                raise ProtocolError("Template lost images or included extra image placeholders")
            inputs = self.image_cache.process(text=text, images=[r[0] for r in resolved],
                                              image_hashes=[r[2]["sha256"] for r in resolved])
            ids = inputs["input_ids"][0].tolist()
            excluded = {"input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"}
            train_inputs = {k: v.detach().cpu() for k, v in inputs.items() if k not in excluded}
            if not {"pixel_values", "image_grid_thw"} <= train_inputs.keys():
                raise ProtocolError("First version requires a Qwen-style pixel_values/image_grid_thw processor")
            if len(train_inputs["image_grid_thw"]) != len(resolved):
                raise ProtocolError("Image grid/image count mismatch")
        else:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
        return PreparedPrompt(text, list(ids), [r[1] for r in resolved], train_inputs,
                              [r[2] for r in resolved], self.fingerprint)


def _image_runs(ids, image_id):
    return [sum(1 for _ in run) for token, run in groupby(ids) if token == image_id]


class _ExpandedImageTokenizer:
    """Render anchors without decoding or processing the historical images again.

    HF expands one image placeholder into many tokens. Derive those lengths
    from its actual output, and require an exact reconstruction before exposing
    this tokenizer to slime. Slime still owns history/tool matching, ambiguity
    checks, the end-of-message boundary, and the original-token splice.
    """

    def __init__(self, processor, prompt, session, image_id, runs):
        self.processor, self.prompt, self.session = processor, prompt, session
        self.image_id, self.runs = image_id, runs
        self.all_special_ids = processor.tokenizer.all_special_ids
        self.decode = processor.tokenizer.decode

    def expand(self, ids):
        expanded, image_index = [], 0
        for token in ids:
            if token == self.image_id:
                if image_index == len(self.runs):
                    return []
                expanded.extend([token] * self.runs[image_index])
                image_index += 1
            else:
                expanded.append(token)
        return expanded

    def _same_images(self, turn):
        previous = getattr(turn, "multimodal", None)
        hashes = previous["image_hashes"] if previous else []
        if previous:
            import torch

            if (
                hashes != [image["sha256"] for image in self.prompt.image_manifest[:len(hashes)]]
                or previous["metadata"]["processor"] != self.prompt.fingerprint
                or not torch.equal(previous["train_inputs"]["image_grid_thw"],
                                   self.prompt.train_inputs["image_grid_thw"][:len(hashes)])
            ):
                return False
        # Also reject image tokens generated as text or a changed patch layout.
        return _image_runs(turn.prompt_ids + turn.output_ids, self.image_id) == self.runs[:len(hashes)]

    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt, **kwargs):
        if add_generation_prompt:
            return self.prompt.input_ids
        # Keep every prefix in the official helper's ambiguity check. An unsafe
        # image snapshot makes its anchor unusable, rather than hiding a branch.
        if any(not self._same_images(prefix.turn) for prefix in self.session.prompt_prefixes
               if prefix.messages == messages and prefix.tools == tools):
            return []
        with self.processor.lock:
            text = self.processor.processor.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=False, **kwargs)
            return self.expand(self.processor.tokenizer.encode(text, add_special_tokens=False))


def multimodal_session_prompt_ids(messages, *, tools, session, processor, prompt):
    """Reuse exact sampled tokens only when image expansion and history agree.

    The returned ids are used for inference, then recorded unchanged for
    training. Pixel tensors and grids retain the current context's image order;
    position ids and the generation budget are computed from the final ids by
    the existing model/generation paths. Unsupported expansions keep HF's ids.
    """
    if not session.prompt_prefixes:
        return prompt.input_ids
    marker = getattr(processor.processor, "image_token", "<|image_pad|>")
    marker_ids = processor.tokenizer.encode(marker, add_special_tokens=False)
    if len(marker_ids) != 1:
        return prompt.input_ids
    image_id = marker_ids[0]
    runs = _image_runs(prompt.input_ids, image_id)
    if len(runs) != len(prompt.image_manifest):
        return prompt.input_ids
    tokenizer = _ExpandedImageTokenizer(processor, prompt, session, image_id, runs)
    raw_ids = processor.tokenizer.encode(prompt.text, add_special_tokens=False)
    if tokenizer.expand(raw_ids) != prompt.input_ids:
        return prompt.input_ids
    from slime.agent.adapters import common as runtime_common

    ids = runtime_common._session_prompt_ids(messages, tokenizer, tools=tools, session=session)
    if _image_runs(ids, image_id) != runs:
        return prompt.input_ids
    return ids


class ThinkingBudget:
    """Budget the current assistant's reasoning across native abort/retries.

    SGLang counts generated tokens before ``</think>``; the closing token is
    outside that count. Prompt/history tokens never consume this turn's budget.
    The grammar forces the closing token at the cap, so its output-relative
    index must be excluded from policy loss while its token/logprob is retained.
    """

    def __init__(self, tokenizer, budget: int, prompt_ids):
        if type(budget) is not int or budget < 0:
            raise ValueError("Thinking budget must be a nonnegative integer")
        self.budget = budget
        self.prompt_ids = tuple(prompt_ids) if budget else ()
        if not budget:
            return
        start, self.end_id = [self._token_id(tokenizer, marker) for marker in ("<think>", "</think>")]
        if start == self.end_id:
            raise ValueError("Thinking markers must have distinct token IDs")
        # Previous assistant turns can contain any number of closing markers.
        # Only the open reasoning prefix at the end of THIS prompt matters.
        last_start = next((i for i in range(len(self.prompt_ids) - 1, -1, -1)
                           if self.prompt_ids[i] == start), None)
        if last_start is None or tokenizer.decode(
            self.prompt_ids[last_start + 1:], skip_special_tokens=False,
        ).strip():
            raise ValueError("Thinking budget requires a prompt ending in an open <think> prefix")

    @staticmethod
    def _token_id(tokenizer, marker):
        ids = tokenizer.encode(marker, add_special_tokens=False)
        if (len(ids) != 1 or type(ids[0]) is not int or ids[0] < 0
                or tokenizer.decode(ids, skip_special_tokens=False) != marker):
            raise ValueError(f"Thinking budget requires {marker} to encode as one exact token")
        return ids[0]

    def _continuation(self, payload):
        ids = payload["input_ids"]
        size = len(self.prompt_ids)
        if len(ids) < size or tuple(ids[:size]) != self.prompt_ids:
            raise ValueError("Thinking continuation must preserve the original prompt token prefix")
        return list(ids[size:])

    def _inspect(self, output_ids):
        if any(type(token) is not int or token < 0 for token in output_ids):
            raise ValueError("Thinking accounting requires valid integer output token IDs")
        end = next((i for i, token in enumerate(output_ids) if token == self.end_id), None)
        count = len(output_ids) if end is None else end
        if count > self.budget:
            raise ValueError("SGLang exceeded the thinking budget; native strict reasoning was not enforced")
        return count, end

    def apply(self, payload):
        """Return an HTTP copy with the remaining budget; do not mutate Slime IO."""
        if not self.budget:
            return payload
        count, end = self._inspect(self._continuation(payload))
        sampling = dict(payload["sampling_params"])
        custom = sampling.get("custom_params")
        if custom is not None and not isinstance(custom, dict):
            raise ValueError("Thinking budget requires custom_params to be a JSON object")
        sampling["custom_params"] = {**(custom or {}), "thinking_budget": self.budget - count}
        return {**payload, "sampling_params": sampling, "require_reasoning": end is None}

    def validate_response(self, payload, data):
        """Reject an ineffective grammar before the native sampler accepts tokens."""
        if not self.budget:
            return
        logprobs = (data.get("meta_info") or {}).get("output_token_logprobs")
        if not isinstance(logprobs, list):
            raise ValueError("Thinking accounting requires output_token_logprobs")
        self._inspect(self._continuation(payload) + [entry[1] for entry in logprobs])

    def finish(self, output_ids):
        """Return forced output indices and aggregate metadata for the whole turn."""
        if not self.budget:
            return (), {}
        count, end = self._inspect(output_ids)
        forced = (end,) if end == self.budget else ()
        return forced, {"budget": self.budget, "thinking_tokens": count, "cap_hit": bool(forced)}


def _effective_context_tokens(args, session_limit):
    """Mirror the pinned SGLang helper's reservation for speculative decoding."""
    server = int(getattr(args, "sglang_context_length", 0) or session_limit)
    if server <= 0:
        return session_limit if session_limit > 0 else None
    algorithm = str(getattr(args, "sglang_speculative_algorithm", "") or "").upper()
    if algorithm in {"EAGLE", "EAGLE3", "NEXTN"}:
        topk = int(getattr(args, "sglang_speculative_eagle_topk", 1) or 1)
        steps = int(getattr(args, "sglang_speculative_num_steps", 0) or 0)
        drafts = int(getattr(args, "sglang_speculative_num_draft_tokens", 0) or 0)
        server -= max(topk * steps, drafts)
    return min(session_limit, server) if session_limit > 0 else server


def effective_context_limit(adapter, session):
    return _effective_context_tokens(adapter.rollout_args, session.max_context_tokens)


def resolve_rollout_budget(args, row) -> dict[str, int]:
    """Resolve the experiment defaults and apply non-null per-episode budget overrides."""
    if row is None:
        row = {}
    fields = ("context_window", "compact_token_limit", "max_compactions")
    if not isinstance(row, dict) or row.keys() - set(fields):
        raise ValueError(f"metadata.rollout_budget must be an object with fields from {fields}")
    # Parquet fills missing struct fields with null.
    overrides = {key: value for key, value in row.items() if value is not None}
    for key, value in overrides.items():
        if type(value) is not int or value < (0 if key == "max_compactions" else 1):
            raise ValueError(f"Invalid metadata.rollout_budget.{key}: {value!r}")

    defaults = {"max_compactions": getattr(args, "codex_max_compactions", -1)}
    for key in ("context_window", "compact_token_limit"):
        value = getattr(args, f"codex_{key}", None)
        if value is not None:
            defaults[key] = value
    budget = defaults | overrides
    if not overrides or overrides.keys() == {"max_compactions"}:
        return budget

    session_limit = int(getattr(args, "rollout_max_context_len", 0) or 0)
    model_limits = [cap for cap in (getattr(args, "seq_length", 0), getattr(args, "sglang_context_length", 0))
                    if cap and cap > 0]
    if "context_window" in overrides:
        window = min([overrides["context_window"], *model_limits])
        budget["context_window"] = window
        session_limit = min(session_limit, window) if session_limit > 0 else window
        budget["max_context_tokens"] = session_limit

    limit = _effective_context_tokens(args, session_limit)
    if "context_window" in budget:
        window = budget["context_window"]
        limit = min(window, limit) if limit is not None else window
    if "context_window" in overrides and "compact_token_limit" in defaults and "compact_token_limit" not in overrides:
        # Scale the experiment threshold with the window, including a tighter serving cap.
        threshold = defaults["compact_token_limit"]
        baseline = defaults.get("context_window") or min(model_limits, default=getattr(args, "rollout_max_context_len", 0))
        if baseline:
            scale_to = window if threshold * window // baseline < limit else limit
            threshold = threshold * scale_to // baseline
        budget["compact_token_limit"] = min(max(1, threshold), limit - 1)
    threshold = budget.get("compact_token_limit")
    if threshold is not None and (threshold <= 0 or (limit is not None and threshold >= limit)):
        raise ValueError(f"compact_token_limit must be positive and below the effective context limit {limit}")
    return budget


async def call_multimodal_generate(
    prompt_ids: list[int],
    session: Any,
    body: dict,
    *,
    adapter: BaseAdapter,
    session_id: str | None = None,
    multimodal: dict | None,
) -> MultimodalTurnRecord:
    """Delegate the complete sampling lifecycle to the pinned official helper."""
    from slime.agent.adapters import common as runtime_common
    from ..trajectory import MultimodalTurnRecord, TurnRecord

    snapshot = {k: v for k, v in multimodal.items() if k != "image_data"} if multimodal else None
    budget = getattr(session, "thinking_budget", getattr(adapter.rollout_args, "codex_thinking_budget", 0))
    thinking = ThinkingBudget(adapter.tokenizer, budget, prompt_ids) if budget else None
    async with GenerationTransport(adapter, multimodal, session_id, thinking=thinking) as transport:
        # Concurrent turns share the real adapter, never its temporary URL.
        forwarded = copy.copy(adapter)
        forwarded.sglang_url = transport.url
        try:
            turn = await runtime_common.call_sglang_generate(
                prompt_ids, session, body, adapter=forwarded, session_id=session_id,
            )
        except Exception as exc:
            if transport.error is not None:
                raise transport.error from exc
            if isinstance(exc, (aiohttp.ClientError, asyncio.TimeoutError)):
                raise ModelRequestError(
                    "server_error", f"SGLang transport failed: {type(exc).__name__}", retryable=True,
                ) from exc
            raise
    forced_indices, thinking_metadata = thinking.finish(turn.output_ids) if thinking else ((), None)
    # Keep inference fields only; upstream training/replay metadata must not
    # become part of the retained multimodal history.
    return MultimodalTurnRecord(
        **{field.name: getattr(turn, field.name) for field in dataclasses.fields(TurnRecord)},
        multimodal=snapshot,
        forced_output_indices=forced_indices,
        thinking_budget_metadata=thinking_metadata,
    )


class GenerationTransport:
    """A loopback listener in the adapter process, isolated to one model turn.

    No shared adapter URL or global HTTP client is modified. The listener and
    its connections are closed when the official generation call finishes.
    """

    def __init__(self, adapter, multimodal, session_id, *, thinking=None):
        self.upstream = adapter.sglang_url.rstrip("/")
        self.logger = adapter.logger
        self.session_id = session_id
        self.thinking = thinking
        self.images = list(multimodal["image_data"]) if multimodal is not None else None
        self.image_layout = image_token_layout(
            adapter.tokenizer, adapter.prompt_processor.processor,
            multimodal["train_inputs"], len(self.images),
        ) if self.images else None
        self.error = None
        self._handlers = set()
        self._aborts = {}
        self._acquires = {}
        self._sent = set()
        self._completed = set()
        self._cleanups = {}
        self._client = None
        app = web.Application(client_max_size=64 * 1024**2)
        app.router.add_post("/generate", self._generate)
        app.router.add_post("/abort_request", self._abort_request)
        # /workers intentionally returns 404: slime's native abort helper then
        # calls /abort_request, which discovers the real router's workers.
        self._runner = web.AppRunner(app, handler_cancellation=True, access_log=None)

    async def __aenter__(self):
        try:
            self._client = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None))
            await self._runner.setup()
            site = web.TCPSite(self._runner, "127.0.0.1", 0)
            await site.start()
            self.url = f"http://127.0.0.1:{self._runner.addresses[0][1]}"
            return self
        except BaseException:
            await self.__aexit__(None, None, None)
            raise

    async def __aexit__(self, *_):
        # Do not leave a forwarded request running after its caller disappears.
        handlers = list(self._handlers)
        for task in handlers:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*handlers, return_exceptions=True)
        await asyncio.gather(*self._cleanups.values(), return_exceptions=True)
        await asyncio.gather(*self._aborts.values(), return_exceptions=True)
        await self._runner.cleanup()
        if self._client is not None:
            await self._client.close()

    async def _abort(self, rid):
        from slime.agent.adapters import common as runtime_common

        async def abort():
            await runtime_common._abort_sglang_request(self.upstream, rid, self.logger)

        # The client disconnect and slime's explicit abort may arrive together.
        if rid not in self._aborts:
            self._aborts[rid] = asyncio.create_task(abort())
        await asyncio.shield(self._aborts[rid])


    async def _abort_request(self, request):
        payload = await request.json()
        await self._abort(payload["rid"])
        return web.json_response({})

    async def _generate(self, request):
        task = asyncio.current_task()
        self._handlers.add(task)
        rid = None
        try:
            payload = await request.json()
            rid = payload["rid"]
            if self.thinking is not None:
                payload = self.thinking.apply(payload)
            if self.images is not None:
                payload["image_data"] = self.images
            # Retain expanded IDs for context budgets and continuation.
            # Only the HTTP copy uses one placeholder per image. SGLang expands
            # it again while preserving every caller-supplied non-image ID.
            wire_payload = {**payload, "input_ids": collapse_image_spans(
                payload["input_ids"], *self.image_layout,
            )} if self.image_layout else payload
            headers = {"X-SMG-Routing-Key": request.headers["X-SMG-Routing-Key"]} \
                if "X-SMG-Routing-Key" in request.headers else None
            url = self.upstream
            self._sent.add(rid)
            async with self._client.post(f"{url}/generate", json=wire_payload, headers=headers) as response:
                if response.status >= 400:
                    raise upstream_error(response.status, await response.text())
                data = await response.json(content_type=None)
            self._validate(data, payload)
            if self.thinking is not None:
                self.thinking.validate_response(payload, data)
            self._completed.add(rid)
            return web.json_response(data)
        except asyncio.CancelledError:
            if rid is not None:
                await self._abort(rid)
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            if rid is not None:
                await self._abort(rid)
            self.error = ModelRequestError(
                "server_error", f"SGLang transport failed: {type(exc).__name__}", retryable=True,
            )
            return web.Response(status=502, text=str(self.error))
        except ModelRequestError as exc:
            # A gateway timeout or backend failure need not mean decoding
            # stopped. Release this request before Codex resamples it.
            if exc.retryable and rid is not None:
                await self._abort(rid)
            self.error = exc
            return web.Response(status=502, text=str(exc)[:400])
        except Exception as exc:
            # Restore the original exception at the caller instead of hiding a
            # protocol error behind the loopback HTTP status.
            self.error = exc
            return web.Response(status=502, text=str(exc)[:400])
        finally:
            self._handlers.discard(task)

    def _validate(self, data, payload):
        meta = data.get("meta_info") or {}
        reason = meta.get("finish_reason") or {}
        finish = reason.get("type")
        if finish not in {"stop", "length", "abort"}:
            raise ProtocolError(f"Unexpected SGLang finish reason: {reason!r}")
        if finish == "abort" and (reason.get("status_code") or reason.get("err_type")):
            raise upstream_error(reason.get("status_code"), reason)
        # A queued abort can omit prompt accounting and logprobs because no
        # prefill occurred. Leave the abort decision/retry to the official loop.
        empty_abort = (
            finish == "abort" and not data.get("output_ids") and not data.get("text")
            and not meta.get("output_token_logprobs")
            and meta.get("completion_tokens", 0) == 0
            and meta.get("output_token_logprobs_length", 0) == 0
        )
        if empty_abort:
            meta["output_token_logprobs"] = []
            return
        if meta.get("prompt_tokens") != len(payload["input_ids"]):
            raise ProtocolError(
                f"SGLang/HF prompt length mismatch: sid={self.session_id} rid={payload['rid']} "
                f"expected={len(payload['input_ids'])} actual={meta.get('prompt_tokens')} "
                f"finish={finish} completion_tokens={meta.get('completion_tokens')} "
                f"images={len(self.images) if self.images is not None else 0}"
            )
