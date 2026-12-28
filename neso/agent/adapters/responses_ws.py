"""Responses WebSocket transport with a connection-local, non-persistent history."""

import asyncio
import json
import secrets
import time

from aiohttp import WSMsgType


async def send_error(ws, message, *, code="invalid_request", param=None):
    await ws.send_json({"type": "error", "status": 400, "error": {
        "type": "invalid_request_error", "code": code, "param": param, "message": message,
    }})


async def send_response(ws, response):
    """Mirror the pinned Slime SSE events using the IDs in the actual JSON reply."""
    sequence = 0

    async def emit(kind, **data):
        nonlocal sequence
        await ws.send_json({"type": kind, "sequence_number": sequence, **data})
        sequence += 1

    await emit("response.created", response={**response, "status": "in_progress", "output": [], "usage": None})
    for index, item in enumerate(response["output"]):
        common = {"item_id": item["id"], "output_index": index}
        field = "arguments" if item["type"] == "function_call" else "input"
        initial = {**item, "status": "in_progress"}
        if item["type"] == "message":
            initial["content"] = []
        else:
            initial[field] = ""
        await emit("response.output_item.added", output_index=index, item=initial)
        if item["type"] == "message":
            part = item["content"][0]
            await emit("response.content_part.added", **common, content_index=0, part={**part, "text": ""})
            await emit("response.output_text.delta", **common, content_index=0, delta=part["text"])
            await emit("response.output_text.done", **common, content_index=0, text=part["text"])
            await emit("response.content_part.done", **common, content_index=0, part=part)
        else:
            prefix = "response.function_call_arguments" if field == "arguments" else "response.custom_tool_call_input"
            await emit(prefix + ".delta", **common, delta=item[field])
            await emit(prefix + ".done", **common, **{field: item[field]})
        await emit("response.output_item.done", output_index=index, item=item)
    await emit("response." + response["status"], response=response)


async def process_creates(ws, messages, run_turn):
    """Only the latest completed response can be continued without stored responses."""
    last_id, history = None, []
    has_turn = False
    while True:
        message = await messages.get()
        try:
            body = message.json() if message.type == WSMsgType.TEXT else None
        except (ValueError, RecursionError):
            body = None
        del message
        if not isinstance(body, dict) or body.pop("type", None) != "response.create":
            await send_error(ws, "Expected a response.create JSON text message")
            continue
        if "stream_id" in body:
            await send_error(ws, "Named streams are unsupported", param="stream_id")
            continue

        previous = body.pop("previous_response_id", None)
        if previous is not None:
            if not isinstance(previous, str):
                await send_error(ws, "Expected a response ID or null", param="previous_response_id")
                continue
            if previous != last_id:
                await send_error(ws, "Previous response not found on this connection.",
                                 code="previous_response_not_found", param="previous_response_id")
                continue
            # A failed continuation evicts the referenced ID, including on a 4xx.
            last_id = None
            if body.get("conversation") is not None:
                await send_error(ws, "Cannot combine previous_response_id and conversation",
                                 param="previous_response_id")
                continue
        # Only input and the actual wire output carry over. All options are per turn.
        items = body.get("input", [])
        if isinstance(items, str):
            items = [{"role": "user", "content": items}]
        if not isinstance(items, list):
            await send_error(ws, "input must be a string or list", param="input")
            continue
        if previous is not None:
            items = history + items
            body["input"] = items
        else:
            has_turn = False
        last_id, history = None, []
        if body.get("generate") is False:
            # Codex can prime the input before a turn. No model call or trajectory entry.
            if body.get("store") is True:
                await send_error(ws, "Stored responses are unsupported", param="store")
                continue
            response = {
                "id": f"resp_{secrets.token_hex(12)}", "object": "response", "created_at": int(time.time()),
                "model": body.get("model", "slime-actor"), "status": "completed", "output": [],
                "error": None, "incomplete_details": None, "usage": None,
            }
        else:
            result = await run_turn(body, new_chain=not has_turn)
            response = json.loads(result.body)
            if result.status != 200:
                await ws.send_json({"type": "error", "status": result.status, "error": response["error"]})
                continue
            has_turn = True
        await send_response(ws, response)
        if response["status"] == "completed":
            last_id = response["id"]
            history = items + response["output"]


async def serve_responses(ws, run_turn):
    """Read disconnects during generation and serialize creates in arrival order."""
    messages = asyncio.Queue(maxsize=1)
    async with asyncio.TaskGroup() as tasks:
        worker = tasks.create_task(process_creates(ws, messages, run_turn))
        async for message in ws:
            await messages.put(message)
            del message
        worker.cancel()
