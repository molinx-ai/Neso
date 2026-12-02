"""Inference turn snapshots; no loss masks, training samples or replay trees."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TurnRecord:
    prompt_ids: list[int]
    output_ids: list[int]
    finish_reason: str
    output_log_probs: list[float] = field(default_factory=list)
    ill_formed: bool = False


@dataclass(frozen=True)
class MultimodalTurnRecord(TurnRecord):
    multimodal: dict[str, Any] | None = None
    turn_id: int = -1
    forced_output_indices: tuple[int, ...] = ()
    thinking_budget_metadata: dict[str, Any] | None = None
    recorded_system_prompts: tuple[dict[str, Any], ...] = ()
    is_compaction: bool = False
