"""Shared protocol failures and backend error classification; no runtime imports."""

import json
import re


class ProtocolError(ValueError):
    pass


class ModelRequestError(RuntimeError):
    def __init__(self, code, message, *, retryable=False, truncation=None):
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.truncation = truncation


def upstream_error(status, body):
    """Classify explicit backend errors; unknown rejections remain fatal."""
    try:
        data = json.loads(body) if isinstance(body, str) else body
    except (ValueError, TypeError):
        data = None
    error = data.get("error", data) if isinstance(data, dict) else None
    if not isinstance(error, dict):
        error = {}
    message = str(error.get("message") or body)[:400]
    code = error.get("code") or error.get("err_type")
    # SGLang can report context overflow as HTTP 400 or an abort's message.
    context_overflow = code in {"context_length_exceeded", "ContextWindowExceeded"} or (
        status == 400 and any(re.search(pattern, message, re.IGNORECASE) for pattern in (
            r"(?:input|prompt)\s+(?:token\s+)?length\b.*\bexceed\w*\b.*"
            r"(?:context|maximum|max(?:imum)?\s+(?:allowed\s+)?length)",
            r"The input \(\d+ tokens\) is longer than the model's context length",
            r"Requested token count.*exceeds the model's (?:maximum )?context length",
        ))
    )
    if context_overflow:
        return ModelRequestError("context_length_exceeded", message, truncation="context_limit")
    if status == 429:
        return ModelRequestError("rate_limit_exceeded", message, retryable=True)
    if status in {408, 500, 502, 503, 504}:
        # Codex's server_is_overloaded is terminal without Retry-After. The
        # generic server_error path uses its bounded stream retry/backoff.
        return ModelRequestError("server_error", message, retryable=True)
    return ModelRequestError("generation_rejected", f"SGLang rejected generation ({status}): {message}")
