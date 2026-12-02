"""Shared numeric/fact validation and scene-coordinate readers for LIBERO rules."""

from __future__ import annotations

import math


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _vector(value, size):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"Expected a {size}-element position/quaternion")
    return [_number(v, "position/quaternion") for v in value]


def _value(state, name):
    value = state.facts[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid LIBERO fact {name}")
    return float(value)


def _flag(state, name):
    value = _value(state, name)
    if value not in (0., 1.):
        raise ValueError(f"Expected verified binary fact {name}")
    return bool(value)


def eef_scene_position(environment, arm="left"):
    """Read the EEF in the backend's native world / per-environment scene frame."""
    if arm not in ("left", "right"):
        raise ValueError("arm must be left or right")
    state = environment.get_state()
    return _vector(getattr(state, f"{arm}_arm").eef_position.data[0], 3)


def eef_target_distance(environment, *, target_position, arm="left"):
    """Distance in metres to a fixed simulator-scene point; works across backends."""
    return {"eef_target_distance": math.dist(eef_scene_position(environment, arm), _vector(target_position, 3))}


def libero_object_distance(environment, *, target_body, arm="left"):
    """Distance to an explicitly named MuJoCo body, freshly read after each move.

    target_body is the simulator body name, not a task name or a guessed nearest
    object. Both positions are in scene coordinates; no image rendering is needed.
    """
    target = environment.env.env.sim.data.get_body_xpos(target_body)
    return {"eef_object_distance": math.dist(eef_scene_position(environment, arm), _vector(target, 3))}
