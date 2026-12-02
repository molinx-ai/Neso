"""Surface pushing stages for the organize_table keyboard.

Approach shaping uses the reviewed opposite-push-side target; contact and completion require
native forces/support/goal predicates. No grasp or lift credit is fabricated.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .reach import REACH_TOLERANCE, reach_quality
from .utils import array, flag, number, pose

PUSH_WEIGHTS = {"reach": .20, "contact": .20, "push": .60}


@dataclass(frozen=True)
class PushEvaluation:
    reach: float
    contact: float
    push: float
    reached: bool
    contacted: bool
    pushed: bool
    # Preserve physical-fact diagnostics used by checkpoint validation.
    grasp: float = 0.
    lift: float = 0.
    place: float = 0.
    held: bool = False
    lifted: bool = False
    placed: bool = False
    supported_goal: bool = False

    @property
    def progress(self):
        return (.2 * (1. if self.contacted or self.pushed else self.reach)
                + .2 * (1. if self.pushed else self.contact) + .6 * self.push)


class PushPotential:
    def __init__(self, object_id, target_id, *, orientation_required=True):
        self.object_id, self.target_id = object_id, target_id
        self.orientation_required = orientation_required

    def evaluate(self, f):
        if f.get("object_id") != self.object_id or f.get("target_id") != self.target_id:
            raise ValueError("Pushing object/target binding changed")
        if not flag(f, "geometry_verified"):
            raise ValueError("Native pushing geometry required")
        alive = flag(f, "alive")
        left, right = (flag(f, k) for k in ("left_finger_object_contact", "right_finger_object_contact"))
        support = flag(f, "target_support")
        released = flag(f, "fully_released")
        inside, compatible = flag(f, "native_containment"), flag(f, "category_compatible")
        orientation = flag(f, "native_orientation") or not self.orientation_required
        linear = number(f, "object_speed_m_s", 0., 1e6)
        angular = number(f, "object_speed_rad_s", 0., 1e6)
        distance = number(f, "grasp_region_distance_m", 0., 1e6)
        initial_distance = number(f, "initial_grasp_distance_m", 0., 1e6)
        xy = number(f, "target_distance_m", 0., 1e6)
        height = number(f, "target_height_error_m", 0., 1e6)
        angle = number(f, "target_orientation_error_rad", 0., math.pi)
        initial_error = number(f, "initial_push_error", 0., 1e6)
        pose(f.get("object_pose"));pose(f.get("gripper_pose"))
        if released and (left or right):
            raise ValueError("Released keyboard contradicts finger contact")
        on_surface = bool(alive and support and height == 0.)
        contacted = bool(on_surface and (left or right))
        tolerance = number(f, "reach_tolerance_m", 0., 1e6) if "reach_tolerance_m" in f else REACH_TOLERANCE
        reached = bool(alive and distance <= tolerance)
        near = reach_quality(distance, initial_distance, 0., tolerance=tolerance) if alive else 0.
        supported_goal = bool(on_surface and inside and compatible and orientation)
        pushed = bool(supported_goal and released and linear <= .02 and angular <= .15)
        error = xy + height + (.10 * angle if self.orientation_required else 0.)
        improvement = float(np.clip(1.-error/initial_error, 0., 1.)) if initial_error > 1e-9 else float(supported_goal)
        advance = .8 * improvement if on_surface and compatible else 0.
        push = float(advance + .2 * pushed)
        return PushEvaluation(float(near), float(contacted), push, reached, contacted, pushed,
                              place=push, placed=pushed, supported_goal=supported_goal)


def prepare_finger_boxes(runtime, stage):
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    result = {}
    for side, paths in runtime.fingers.items():
        result[side] = []
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            box = cache.ComputeUntransformedBound(prim).ComputeAlignedBox()
            result[side].append((prim.GetName(), array(box.GetMin(), (3,)), array(box.GetMax(), (3,))))
    return result


def finger_box_distance(runtime, label, object_pose, side):
    """Unsigned vertex-to-measured-finger-box distance for approach only."""
    points = Rotation.from_quat(object_pose[3:], scalar_first=True).apply(runtime.meshes[label]) + object_pose[:3]
    robot = runtime.robots[side]
    manager = runtime.env.robot_manager
    distances = []
    for name, lo, hi in runtime.push_finger_boxes[side]:
        measured = array(manager.get_link_pose(robot, name, env_idx_list=[runtime.env_index],
                                              is_relative=True)[runtime.env_index], (7,))
        local = Rotation.from_quat(measured[3:], scalar_first=True).inv().apply(points - measured[:3])
        outside = np.maximum(np.maximum(lo-local, local-hi), 0.)
        distances.append(float(np.linalg.norm(outside, axis=1).min()))
    return min(distances)
