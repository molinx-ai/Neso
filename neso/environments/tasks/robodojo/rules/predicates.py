"""Read native conditions without consuming RewardManager queues or history."""

from copy import copy, deepcopy
import math


def copy_spec(value):
    if isinstance(value, dict):
        return {key: copy_spec(item) for key, item in value.items()}
    if isinstance(value, list):
        return [copy_spec(item) for item in value]
    if isinstance(value, tuple):
        return tuple(copy_spec(item) for item in value)
    return value if callable(value) else deepcopy(value)


def isolated_parser(parser, env_idx=0):
    result = copy(parser)
    result._slime_env_index = env_idx
    result.env = copy(parser.env)
    result.env.success = list(parser.env.success)
    for name in ("pre_state", "robot_origin_endpose", "joint_ratio_transition_state"):
        if hasattr(parser, name):
            setattr(result, name, copy_spec(getattr(parser, name)))
    return result


def check(parser, spec, *, op="or", extra_angle=0.0):
    """Preserve RoboDojo's alternating AND/OR list convention exactly."""
    def leaf(item):
        name, kwargs = item
        kwargs = copy_spec(kwargs)
        kwargs["env_idx"] = getattr(parser, "_slime_env_index", 0)
        for key in ("align_threshold", "threshold"):
            if name in {"is_axis_aligned", "is_axis_up"} and key in kwargs:
                kwargs[key] += extra_angle
        value = float(getattr(parser, name)(kwargs))
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite native predicate: {name}")
        return value
    if isinstance(spec, tuple):
        return leaf(spec) >= 1.0
    if not isinstance(spec, list) or op not in {"and", "or"}:
        raise ValueError("Invalid native condition tree")
    values = [
        check(parser, item, op="and" if op == "or" else "or", extra_angle=extra_angle)
        if isinstance(item, list) else (leaf(item) >= 1. if op == "and" else leaf(item) > 0.)
        for item in spec
    ]
    return all(values) if op == "and" else any(values)


def orientation_error(parser, checks):
    """Minimum extra native angular tolerance, including native projections."""
    def orientations(spec):
        if isinstance(spec, tuple):
            return spec if spec[0] in {"is_axis_aligned", "is_axis_up"} else None
        return [part for item in spec if (part := orientations(item)) is not None]

    selected = [part for item in checks if (part := orientations(item)) is not None]
    if not selected or check(parser, selected, op="and"):
        return 0.0
    low, high = 0.0, 180.0
    for _ in range(10):
        middle = (low + high) / 2
        if check(parser, selected, op="and", extra_angle=middle):
            high = middle
        else:
            low = middle
    return math.radians(high)


def leaves(spec):
    if isinstance(spec, tuple):
        yield spec
    elif isinstance(spec, list):
        for item in spec:
            yield from leaves(item)
    else:
        raise ValueError("Invalid native goal tree")
