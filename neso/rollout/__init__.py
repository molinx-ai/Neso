"""Standalone rollout and benchmark evaluation."""

LIBERO_MAX_ACTIONS = 200


def evaluation_model_settings():
    """Shared LIBERO/RoboDojo defaults, scoped to one local-model session."""
    return {
        "sampling_defaults": {"temperature": 1.0, "top_p": 0.95, "top_k": 20,
                              "max_new_tokens": 16384, "stop_token_ids": [248046, 248044]},
        "thinking_budget": 8192,
        "reasoning_effort": "medium",
    }
