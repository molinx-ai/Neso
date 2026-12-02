"""Equation, classification and box-packing task definitions."""

import math

from .rules.predicates import copy_spec

TASKS = ("solve_equation", "classify_objects", "classify_objects_by_language", "pack_objects_into_box")


def equation_bindings(root):
    """Validate the reviewed AND(XY alternatives, X axes, Y axes, home)."""
    if not isinstance(root, list) or len(root) != 4:
        raise ValueError("Unsupported solve_equation native goal structure")
    xy, x_axes, y_axes, home = root
    if not isinstance(home, tuple) or home[0] != "all_robot_back_to_origin":
        raise ValueError("Missing native solve_equation return-to-origin condition")
    if not all(isinstance(group, list) and group for group in (xy, x_axes, y_axes)):
        raise ValueError("Expected nonempty solve_equation alternatives")
    bindings = {}
    for spec in xy:
        if not isinstance(spec, tuple) or spec[0] != "is_AB_xy_distance_within_threshold":
            raise ValueError("Unsupported solve_equation XY predicate")
        args = spec[1]
        label, target = args["label_A"], args["label_B"]
        if (not isinstance(label, str) or not isinstance(target, str) or label in bindings
                or args.get("axis", "world") != "world" or args.get("A_functional_point") is not None
                or not math.isfinite(float(args["threshold"])) or float(args["threshold"]) <= 0):
            raise ValueError("Unsupported/duplicate native equation binding")
        axes = []
        for group in (x_axes, y_axes):
            if any(not isinstance(item, tuple) or item[0] != "is_axis_aligned" for item in group):
                raise ValueError("Unsupported equation orientation alternatives")
            matches = [item for item in group if item[1].get("label_A") == label]
            if len(matches) != 1 or len(group) != len(xy):
                raise ValueError("Equation orientation alternatives differ from XY alternatives")
            axes.append(copy_spec(matches[0]))
        bindings[label] = {"target": target, "xy": copy_spec(spec), "orientation": axes}
    if len({value["target"] for value in bindings.values()}) != 1:
        raise ValueError("Equation alternatives must refer to one missing pad")
    return bindings
