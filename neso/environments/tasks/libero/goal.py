"""Goal-suite task definitions, including plate pushing."""

from __future__ import annotations


PUSH_TASK = "push_the_plate_to_the_front_of_the_stove"


def build_task(task, goals, **bindings):
    """Build goal-suite operations, placements and the plate-pushing task."""
    from .common import _build_task_graph

    return _build_task_graph("libero_goal", task, goals, **bindings)
