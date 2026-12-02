"""Local task-node progress, completion and partial-goal evaluation."""

from __future__ import annotations

import math

from ...core import NodeValue
from .utils import _flag, _value


# Task-node evaluation and partial goals.

def _place_parameters(state):
    return {"max_xy_distance": max(.03 + _value(state, "placement_distance"),
                                   _value(state, "goal_xy_distance")),
            "require_contact": _flag(state, "placement_contact")}


def _place_goal(state, parameters):
    return (_value(state, "goal_xy_distance") <= parameters["max_xy_distance"]
            and _value(state, "placement_height_delta") >= 0.
            and (not parameters["require_contact"] or _flag(state, "placement_contact")))


def _distance_reach(state, prefix):
    if prefix + "/reach_preparation_quality" in state.facts:
        quality = _value(state, prefix + "/reach_preparation_quality")
        if not 0. <= quality <= 1.:
            raise ValueError("Invalid book preparation quality")
        return NodeValue(quality, _flag(state, prefix + "/reach_preparation_satisfied"))
    distance = _value(state, prefix + "/reach_distance")
    tolerance = _value(state, prefix + "/reach_tolerance")
    scale = _value(state, prefix + "/reach_scale")
    if distance < 0. or tolerance < 0. or scale <= 0.:
        raise ValueError("Invalid LIBERO reach geometry")
    residual = max(0., distance - tolerance)
    distance_progress = max(0., 1. - residual / scale)
    if residual > 0. and distance_progress == 1.:
        distance_progress = math.nextafter(1., 0.)
    return NodeValue(distance_progress, residual == 0.)


def _reach_score(state, prefix, distance):
    # Normalize the 3:1:1 weights over available terms. Some objects have no
    # rotation target and historical fact-only snapshots have no wrist mask.
    weight = 3.
    missing = 3. * (1. - distance.progress)
    satisfied = distance.satisfied
    orientation_key = prefix + "/reach_orientation_quality"
    if orientation_key in state.facts:
        orientation = _value(state, orientation_key)
        if not 0. <= orientation <= 1.:
            raise ValueError("Invalid LIBERO reach orientation quality")
        aligned = _flag(state, prefix + "/reach_orientation_satisfied")
        weight += 1.
        missing += 1. - orientation
        satisfied = satisfied and aligned
    visibility_key = prefix + "/wrist_visible"
    missing_observation = 0.
    if visibility_key in state.facts:
        visible = _flag(state, visibility_key)
        weight += 1.
        missing_observation = float(not visible)
        missing += missing_observation
        satisfied = satisfied and visible
    progress = 1. - missing / weight
    if missing > 0. and progress == 1.:
        progress = math.nextafter(1., 0.)
    return NodeValue(progress, satisfied, certified_progress=1. - missing_observation / weight)


def _goal_reach(state, prefix):
    return _reach_score(state, prefix, _distance_reach(state, prefix))


def _quality(state, prefix, *, release_target=None):
    quality, success = _value(state, prefix + "/quality"), _flag(state, prefix + "/success")
    if release_target is not None:
        # Handle-grasp failure does not prove release: the fingers or palm may
        # still touch the cup body. Check contact with the entire target.
        released = not _flag(state, f"object/{release_target}/gripper_contact")
        quality *= .5 + .5 * released
        success = success and released
    return NodeValue(quality, success)


def _push_reach(state, prefix):
    near = _distance_reach(state, prefix)
    # Finger contact already establishes proximity even when the grip-site
    # center remains outside the body's distance threshold.
    contact = _flag(state, prefix + "/gripper_contact")
    return _reach_score(state, prefix, NodeValue(max(near.progress, float(contact)), near.satisfied or contact))
