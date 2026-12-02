"""Execution audit only. Training rewards remain owned by EnvironmentWorker."""
import copy
import json
import time
from dataclasses import dataclass, field

ACTIONS = {"move_by", "move_to", "set_gripper"}


def payload(result):
    if result.structured_content is not None:
        return result.structured_content
    for block in result.content:
        if block.type == "text":
            try:
                return json.loads(block.text)
            except ValueError:
                pass
    return {}


@dataclass
class Episode:
    config: dict
    calls: list = field(default_factory=list)
    initial: list | None = None
    final: list | None = None
    initialized: bool = False
    action_calls: int = 0
    moves: int = 0
    task_success: bool | None = None
    pending_action: bool = False

    def record(self, name, arguments, result, *, info=None, forwarded=True):
        self.calls.append({"name": name, "arguments": copy.deepcopy(arguments), "forwarded": forwarded,
                           "result": result.model_dump(mode="json", by_alias=True, exclude_none=True),
                           **(info or {}), "finished_at_ns": time.time_ns()})
        if result.is_error:
            return
        data = payload(result)
        if name == "init":
            self.initialized = True
        if name not in ACTIONS | {"init", "get_observation"}:
            return
        observation = (result.meta or {}).get("neso/rawObservation")
        if observation is None:
            observation = data if name == "get_observation" else data.get("observation", {})
        position = observation.get("state", {}).get("eef_position")
        if position is not None:
            if self.initial is None:
                self.initial = list(position)
            self.final = list(position)
        if name == "get_observation" and self.pending_action:
            self.calls[-1]["pending_action_resolved_by_fresh_observation"] = True
        if name in ACTIONS | {"get_observation"}:
            self.pending_action = False
        if name in ACTIONS:
            self.moves += 1
            # Current MCP reports task success at the final native step, not latched success.
            self.task_success = data.get("task_success")

    def report(self):
        return {"initialized": self.initialized, "action_calls": self.action_calls,
                "completed_actions": self.moves, "last_task_success": self.task_success,
                "initial_eef_position": self.initial, "final_eef_position": self.final,
                "pending_action": self.pending_action, "reward_source": "EnvironmentWorker.finalize (training only)"}
