"""Single-pickup task definitions using the registered native lift height."""

import math

from .rules.placement import Goal
from .rules.utils import scalar

TASKS = ("general_pickup",)


def bind_pickup_goals(root, index):
    options = {}
    if len(root) != 1 or root[0][0] != "is_lift":
        raise ValueError("Expected the native single lift goal")
    label = root[0][1]["label"]
    required_lift = scalar(root[0][1]["z_threshold"], index)
    if not math.isfinite(required_lift) or required_lift <= 0:
        raise ValueError("Invalid native pickup height")
    options[label] = {"pickup": Goal(None, root, [])}
    return options, required_lift
