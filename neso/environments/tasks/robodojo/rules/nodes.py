"""Current-state stage potentials and revocable upstream credit."""

from dataclasses import asdict, dataclass
import math
import numpy as np

from .reach import DOWN_TOLERANCE, REACH_TOLERANCE, reach_quality
from .utils import flag, number, pose

PHASE_WEIGHTS = {"reach": .20, "grasp": .20, "lift": .20, "place": .40}
PICKUP_WEIGHTS = {"reach": .5, "grasp": .25, "lift": .25}


@dataclass(frozen=True)
class Evaluation:
    reach: float
    grasp: float
    lift: float
    place: float
    reached: bool
    held: bool
    lifted: bool
    placed: bool
    supported_goal: bool

    def credits(self):
        return {
            "reach": 1. if self.held or self.placed else self.reach,
            "grasp": 1. if self.placed else self.grasp,
            "lift": 1. if self.placed else self.lift,
            "place": self.place,
        }

    @property
    def progress(self):
        return math.fsum(PHASE_WEIGHTS[k] * q for k, q in self.credits().items())


class ObjectPotential:
    """Four separate stages for one reset-bound object and legal destination."""

    def __init__(self, object_id, target_id, *, orientation_required):
        if not object_id or not target_id or type(orientation_required) is not bool:
            raise ValueError("Bind object and target at reset")
        self.object_id, self.target_id = object_id, target_id
        self.orientation_required = orientation_required

    def evaluate(self, f):
        if f.get("object_id") != self.object_id or f.get("target_id") != self.target_id:
            raise ValueError("Object/target binding changed within episode")
        if not flag(f, "geometry_verified"):
            raise ValueError("Calibrated object and target geometry required")
        alive = flag(f, "alive")
        left, right = (flag(f, k) for k in ("left_finger_object_contact", "right_finger_object_contact"))
        width = flag(f, "jaw_width_matches_object")
        affordance = flag(f, "contact_in_grasp_region")
        external = flag(f, "external_contact")
        support, released = flag(f, "target_support"), flag(f, "fully_released")
        contained, compatible = flag(f, "native_containment"), flag(f, "category_compatible")
        orientation = flag(f, "native_orientation") or not self.orientation_required
        terminal = flag(f, "native_task_success")
        linear_speed = number(f, "object_speed_m_s", 0., 1e6)
        angular_speed = number(f, "object_speed_rad_s", 0., 1e6)
        distance = number(f, "grasp_region_distance_m", 0., 1e6)
        initial_distance = number(f, "initial_grasp_distance_m", 0., 1e6)
        down_angle = number(f, "grasp_axis_error_rad", 0., math.pi)
        target_distance = number(f, "target_distance_m", 0., 1e6)
        orientation_error = number(f, "target_orientation_error_rad", 0., math.pi)
        height_error = number(f, "target_height_error_m", 0., 1e6)
        lift_fraction = number(f, "object_lift_fraction")
        pose(f.get("object_pose"))
        pose(f.get("gripper_pose"))
        if released and (left or right):
            raise ValueError("Released contradicts finger contact")

        # Contact grasp is intentionally independent of lifting off the table.
        held = alive and left and right and width and affordance
        supported_goal = alive and compatible and contained and orientation and support
        placed = supported_goal and released and linear_speed <= .02 and angular_speed <= .15
        requires_down = flag(f, "reach_requires_down") if "reach_requires_down" in f else True
        tolerance = number(f, "reach_tolerance_m", 0., 1e6) if "reach_tolerance_m" in f else REACH_TOLERANCE
        reached = alive and distance <= tolerance and (not requires_down or down_angle <= DOWN_TOLERANCE)
        reach = reach_quality(distance, initial_distance, down_angle,
                              orientation_required=requires_down, tolerance=tolerance) if alive else 0.
        grasp = float(held) if held else .25 * bool(alive and (left or right) and affordance)
        lift = lift_fraction if held and not external else 0.
        lifted = bool(held and not external and lift_fraction >= 1.)
        orient = math.exp(-orientation_error / .5) if self.orientation_required else 1.
        alignment = math.exp(-target_distance / .10 - height_error / .05) * orient
        # XY alignment in mid-air is not a placement. Release and terminal
        # credit require legal support, current orientation and low velocity.
        carry = alive and compatible and (held or supported_goal)
        place = .7 * alignment * carry + .2 * placed + .1 * (placed and terminal)
        return Evaluation(float(reach), float(grasp), float(lift), float(place), bool(reached),
                          bool(held), lifted, bool(placed), bool(supported_goal))


def category_assignment_quality(qualities):
    """One-to-one assignment using ALL objects in all three categories."""
    from itertools import permutations

    q = np.asarray(qualities, dtype=float)
    if q.shape != (3, 3) or not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
        raise ValueError("Need measured 3-category by 3-basket quality matrix")
    return max(sum(float(q[i, p[i]]) for i in range(3)) / 3 for p in permutations(range(3)))


def evaluate_fact(runtime, label, measured, side, destination):
    value = runtime.engines[label].evaluate(measured)
    result = dict(asdict(value), progress=value.progress, measured=measured, arm=side,
                  object_id=label, destination=destination)
    if label in getattr(runtime, "push_labels", ()):
        result["operation"] = "push"
    if runtime.name == "general_pickup":
        result["progress"] = sum(PICKUP_WEIGHTS[phase] * credit for phase, credit in (
            ("reach", 1. if value.held else value.reach), ("grasp", value.grasp), ("lift", value.lift)))
    return result


def revoke_support(runtime, fact):
    measured = dict(fact["measured"], target_support=False)
    return evaluate_fact(runtime, fact["object_id"], measured, fact["arm"], fact["destination"])
