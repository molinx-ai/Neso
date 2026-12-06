"""Task metadata and resource configuration without training or simulator imports."""

from __future__ import annotations

import json

ENVIRONMENTS = {"libero": "Libero", "robodojo": "RoboDojo"}


def environment_key(name):
    key = str(name).lower()
    return next((key_name for key_name, display in ENVIRONMENTS.items() if key == display.lower()), key)


def validate_task(data, *, local_mcp=False):
    """Validate metadata.robot and return an independent JSON configuration."""
    if not isinstance(data, dict):
        raise ValueError('metadata.robot must contain environment, init_kwargs and optional reset_kwargs')
    if {"init", "reset"} & data.keys():
        raise ValueError('Rename robot.init/reset to robot.init_kwargs/reset_kwargs')
    name = environment_key(data.get("environment", ""))
    if name not in ENVIRONMENTS:
        raise ValueError(f"Unknown robot environment {name!r}")
    init_kwargs, reset_kwargs = data.get("init_kwargs"), data.get("reset_kwargs", {})
    if (not isinstance(init_kwargs, dict) or not isinstance(reset_kwargs, dict)
            or "task" not in init_kwargs or init_kwargs["task"] is None or init_kwargs["task"] == ""):
        raise ValueError('robot.init_kwargs must specify task; init_kwargs and reset_kwargs must be objects')
    if {"robot_binding", "runtime_binding"} & init_kwargs.keys():
        raise ValueError("Robot bindings are assigned by the runtime, never by task data")
    if "process_reward" in data:
        raise ValueError("Configure reward calculation with --environment-process-reward; "
                         "metadata.robot only describes the task and objective")
    objective = data.get("objective")
    if objective is not None and (not isinstance(objective, str) or not objective.strip()):
        raise ValueError("robot.objective must be a nonempty terminal node id")
    if objective is not None:
        spatial = name == "libero" and str(init_kwargs.get("suite", "libero_spatial")).lower() == "libero_spatial"
        allowed = {"reach", "grasp", "lift", "place"}
        if spatial and objective not in allowed:
            raise ValueError(f"Unknown objective {objective!r}; supported nodes: {sorted(allowed)}")
        if not spatial and (not objective.isascii() or not objective.replace("_", "").isalnum()):
            raise ValueError("Objective must be a task node identifier; availability is checked after reset")
    result = {
        "environment": name,
        "init_kwargs": json.loads(json.dumps(init_kwargs, allow_nan=False)),
        "reset_kwargs": json.loads(json.dumps(reset_kwargs, allow_nan=False)),
        "objective": objective,
    }
    if "max_actions" in data:
        if type(data["max_actions"]) is not int or data["max_actions"] <= 0:
            raise ValueError("robot.max_actions must be a positive integer")
        result["max_actions"] = data["max_actions"]
    if "execution" in data:
        raise ValueError("robot.execution has been removed; put robot_type in init_kwargs")
    if "task_snapshot" in data:
        snapshot = data["task_snapshot"]
        if (not isinstance(snapshot, dict) or set(snapshot) != {"task_id", "payload", "facts"}
                or not isinstance(snapshot["task_id"], str)
                or not isinstance(snapshot["payload"], dict) or not isinstance(snapshot["facts"], dict)):
            raise ValueError("robot.task_snapshot must contain task_id, payload and facts")
        result["task_snapshot"] = json.loads(json.dumps(snapshot, allow_nan=False))
    return result
