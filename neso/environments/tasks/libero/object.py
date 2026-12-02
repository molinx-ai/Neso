"""Object-suite task definitions using the shared manipulation graph."""

from __future__ import annotations


def build_task(task, goals, **bindings):
    """Object-suite tasks use the shared manipulation graph without overrides."""
    from .common import _build_task_graph

    return _build_task_graph("libero_object", task, goals, **bindings)
