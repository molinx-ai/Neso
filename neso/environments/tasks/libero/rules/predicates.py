"""Native success, contact, articulation and placement predicates."""

from __future__ import annotations

from copy import copy, deepcopy
import math

from ...core import goal_quality, outside, proximity
from .geometry import box_centroid
from .reach import reach_distance
from .utils import _number


PLACEMENT_SCALE = .15


# Native contact and goal predicates.

def _finger_groups(gripper):
    geoms = gripper.important_geoms
    return [list(dict.fromkeys([*geoms[side], *geoms[side + "pad"]]))
            for side in ("left_finger", "right_finger")]


def bilateral_grasp(env, object_geoms, *, required_geoms=(), allow_palm=True):
    """Require both fingers, or allow the palm and either finger on the same object.

    Each finger includes its body and pad. Remaining gripper contact geoms form
    the palm group (Panda's hand collision). Palm-only or one-finger-only contact
    is insufficient; lift and support clearance remain separate gates. If a
    contact subset is required, a member of that same valid pair must touch it.
    """
    gripper = env.robots[0].gripper
    groups = _finger_groups(gripper)
    pairs = [groups]
    if allow_palm:
        fingers = set(groups[0]) | set(groups[1])
        palm = [geom for geom in getattr(gripper, "contact_geoms", ()) if geom not in fingers]
        pairs.extend([palm, side] for side in groups if palm)
    return any(env._check_grasp(pair, object_geoms)
               and (not required_geoms or any(env.check_contact(side, required_geoms) for side in pair))
               for pair in pairs)


def workspace_contact(env, obj, geoms, *, supporting=False):
    """Read actual contacts; optionally require an upward-bearing table contact."""
    model, data = env.sim.model, env.sim.data
    target = {model.geom_name2id(name) for name in obj.contact_geoms}
    height = float(data.get_body_xpos(obj.root_body)[2]) if supporting else None
    for contact in data.contact[:data.ncon]:
        if not ((contact.geom1 in target and contact.geom2 in geoms)
                or (contact.geom2 in target and contact.geom1 in geoms)):
            continue
        if not supporting or (abs(float(contact.frame[2])) >= .5 and float(contact.pos[2]) <= height):
            return True
    return False


def robot_collision_geoms(env):
    """Exclude every robot body, including its palm and finger descendants."""
    model = env.sim.model
    roots = {int(model.body_name2id(robot.robot_model.root_body)) for robot in env.robots}
    if not roots or min(roots) <= 0:
        raise ValueError("External support requires valid robot body roots")

    def belongs(body):
        while body:
            if body in roots:
                return True
            body = int(model.body_parentid[body])
        return False

    return frozenset(i for i, body in enumerate(model.geom_bodyid) if belongs(int(body)))


def external_support_contact(env, obj, robot_geoms, *, support_geoms=None, excluded_geoms=()):
    """Current upward-bearing contact with any non-robot geometry.

    MuJoCo's normal points from geom1 toward geom2. Require its direction on
    the object to have z >= 0.5 and the contact point to be no higher than the
    object origin, matching the existing workspace support geometry rule.
    Side brushes, pressure from above and inactive gap contacts are excluded.
    This is a contact-geometry predicate, not a force or duration threshold.
    """
    model, data = env.sim.model, env.sim.data
    target = {int(model.geom_name2id(name)) for name in obj.contact_geoms}
    if not target or min(target) < 0:
        raise ValueError("External support requires valid target collision geometry")
    height = float(data.get_body_xpos(obj.root_body)[2])
    for contact in data.contact[:data.ncon]:
        if contact.efc_address < 0:
            continue
        first, second = int(contact.geom1), int(contact.geom2)
        if first in target and second not in target:
            other, upward = second, -float(contact.frame[2])
        elif second in target and first not in target:
            other, upward = first, float(contact.frame[2])
        else:
            continue
        if support_geoms is not None and other not in support_geoms:
            continue
        if other in robot_geoms or other in excluded_geoms:
            continue
        if upward >= .5 and float(contact.pos[2]) <= height:
            return True
    return False


def native_on_placement(xy_distance, height_delta, contact):
    """Residuals of pinned LIBERO ObjectState.check_ontop, in metres.

    On(object, destination) checks body origins, destination/object contact,
    z_object >= z_destination and strictly xy_distance < .03. Model placement
    sites and gripper contact are deliberately absent from this definition.
    """
    xy_distance = _number(xy_distance, "placement xy distance")
    height_delta = _number(height_delta, "placement height delta")
    if xy_distance < 0 or contact not in (0., 1.):
        raise ValueError("Placement requires nonnegative xy distance and binary target contact")
    xy_error = max(0., xy_distance - .03)
    height_error = max(0., -height_delta)
    return {"goal_xy_distance": xy_distance, "placement_xy_tolerance": .03,
            "placement_xy_error": xy_error, "placement_height_delta": height_delta,
            "placement_height_error": height_error,
            "placement_xy_satisfied": float(xy_distance < .03),
            "placement_height_satisfied": float(height_delta >= 0.),
            "placement_contact": float(contact),
            "placement_native_success": float(contact and xy_distance < .03 and height_delta >= 0.),
            "placement_distance": math.hypot(xy_error, height_error)}


def predicate_environment(env, goals):
    """Isolate predicates that change a stove's visual affordance."""
    names = {
        goal[1]
        for goal in goals
        if goal[0].lower() in {"turnon", "turnoff"}
    }
    if not names:
        return env
    private = copy(env)
    models = {}
    for name in names:
        models[name] = copy(env.get_object(name))
        models[name].object_properties = deepcopy(
            env.get_object(name).object_properties
        )
    private.get_object = lambda name: (
        models[name] if name in models else env.get_object(name)
    )
    private.object_states_dict = {
        name: copy(state) for name, state in env.object_states_dict.items()
    }
    for state in private.object_states_dict.values():
        state.env = private
    return private


def native_success(env):
    return bool(predicate_environment(env, env.parsed_problem["goal_state"])._check_success())


def native_goal_success(env, goal):
    return bool(predicate_environment(env, [goal])._eval_predicate(goal))


def is_drawer_opening(parent, predicate):
    return predicate == "open" and getattr(parent, "category_name", None) in {
        "wooden_cabinet", "white_cabinet"
    }


def drawer_level(target):
    for cabinet in ("wooden_cabinet_", "white_cabinet_"):
        if target.startswith(cabinet):
            return next((level for level in ("top", "middle", "bottom")
                         if target.endswith(f"_{level}_region")), None)
    return None


def articulation_bodies(env, state):
    """Joint bodies of the operation, excluding the enclosing fixed fixture."""
    model = env.sim.model
    joints = [model.joint_name2id(name) for name in env.get_object(state.object_name).joints]
    return {int(model.jnt_bodyid[joint]) for joint in joints if int(model.jnt_type[joint]) in {2, 3}}


def articulation_contact_geoms(env, state, predicate=None):
    """Collision geometry moved by this operation's joints, including child handles.

    Use the pinned LIBERO ObjectState/SiteObjectState joint binding so fixed
    cabinet surfaces and other drawers cannot establish operation contact.
    """
    model = env.sim.model
    parent = env.get_object(getattr(state, "parent_name", state.object_name))
    roots = articulation_bodies(env, state)

    def movable(body):
        while body:
            if body in roots:
                return True
            body = int(model.body_parentid[body])
        return False

    geoms = tuple(name for name in parent.contact_geoms
                  if movable(int(model.geom_bodyid[model.geom_name2id(name)])))
    if not geoms:
        raise ValueError(f"No movable operation collision geometry for {state.object_name!r}")
    if is_drawer_opening(parent, predicate):
        # Reviewed LIBERO assets: each handle has three collision boxes.
        # Filter the joint-bound moving set first, so another drawer never counts.
        handles = {"top": (18, 19, 20), "middle": (29, 30, 31), "bottom": (40, 41, 42)}
        level = drawer_level(state.object_name)
        if level is None:
            raise ValueError(f"Unknown drawer handle for {state.object_name!r}")
        segments = [[name for name in geoms if name.endswith(f"_g{index}")]
                    for index in handles[level]]
        if any(len(names) != 1 for names in segments):
            raise ValueError(f"Missing drawer handle collision geometry for {state.object_name!r}")
        return tuple(names[0] for names in segments)
    return geoms


def articulation_contact_facts(env, grip, geoms, *, fingers_only=False, both_fingers=False):
    """Measure operation reach and actual gripper contact.

    Opening a drawer targets its handle centroid and requires both finger
    groups. A stove switch excludes upward box faces from distance and
    requires either finger group for contact.
    """
    import numpy as np

    model, data = env.sim.model, env.sim.data
    grip = np.asarray(grip)
    distances = []
    handle_centers, handle_sizes = [], []
    for name in geoms:
        index = model.geom_name2id(name)
        rotation = np.asarray(data.get_geom_xmat(name)).reshape(3, 3)
        center = np.asarray(data.get_geom_xpos(name))
        point = rotation.T @ (grip - center)
        size, kind = np.asarray(model.geom_size[index]), int(model.geom_type[index])
        if not np.isfinite(point).all() or not np.isfinite(size).all() or np.any(size < 0):
            raise ValueError("Invalid operation collision geometry")
        if both_fingers:
            if kind != 6:
                raise ValueError("Drawer handle reach requires collision boxes")
            handle_centers.append(center)
            handle_sizes.append(size)
            continue
        if fingers_only and kind == 6:
            axis = int(np.argmax(np.abs(rotation[2])))
            top_sign = np.sign(rotation[2, axis])
            outside_box = np.maximum(np.abs(point) - size, 0.)
            for face_axis in range(3):
                for sign in (-1., 1.):
                    if face_axis == axis and sign == top_sign:
                        continue
                    residual = outside_box.copy()
                    residual[face_axis] = point[face_axis] - sign * size[face_axis]
                    distances.append(float(np.linalg.norm(residual)))
            continue
        if kind == 2:  # sphere
            distance = max(0., float(np.linalg.norm(point)) - size[0])
        elif kind == 3:  # capsule along local Z
            axial = max(0., abs(point[2]) - size[1])
            distance = max(0., math.sqrt(point[0]**2 + point[1]**2 + axial**2) - size[0])
        elif kind == 5:  # cylinder along local Z
            distance = math.hypot(max(0., math.hypot(*point[:2]) - size[0]),
                                  max(0., abs(point[2]) - size[1]))
        elif kind in {4, 6, 7}:  # ellipsoid, box, mesh
            distance = float(np.linalg.norm(np.maximum(np.abs(point) - size, 0.)))
        else:
            raise ValueError(f"Unsupported operation collision shape: {kind}")
        distances.append(float(distance))
    if both_fingers:
        distances.append(float(np.linalg.norm(grip - box_centroid(handle_centers, handle_sizes))))
    if fingers_only or both_fingers:
        contact = articulation_finger_contact(env, geoms, both_fingers=both_fingers)
    else:
        contact = env.check_contact(env.robots[0].gripper, list(geoms))
    return {**reach_distance(min(distances)), "operation_contact": float(contact)}


def articulation_finger_contact(env, geoms, *, both_fingers=False):
    """Check contact on the movable part using either or both finger groups."""
    geoms = list(geoms)
    contacts = (env.check_contact(group, geoms) for group in _finger_groups(env.robots[0].gripper))
    return all(contacts) if both_fingers else any(contacts)


def articulation_quality(env, state, predicate):
    name = state.object_name
    model = env.get_object(name)
    parent = env.get_object(getattr(state, "parent_name", name))
    method = {
        "open": "is_open",
        "close": "is_close",
        "turnon": "turn_on",
        "turnoff": "turn_off",
    }[predicate]
    ranges = parent.object_properties["articulation"][f"default_{predicate}_ranges"]
    if len(ranges) != 2 or not getattr(model, "joints", None):
        raise ValueError(f"Missing articulation ranges/joints for {name!r}")

    def accepts(q):
        # Stove affordance methods also change visualization flags. Test on a
        # private model copy; never perturb the live simulator during shaping.
        private = copy(parent)
        private.object_properties = deepcopy(parent.object_properties)
        return bool(getattr(private, method)(q))

    candidates = [float(v) for v in (*ranges, sum(ranges) / 2)]
    candidates += [v + d for v in candidates[:] for d in (-1e-6, 1e-6)]
    accepted = [v for v in candidates if accepts(v)]
    if not accepted:
        raise ValueError(
            f"Native {predicate} has no accepted value in its configured range"
        )
    qualities = []
    for joint in model.joints:
        address = env.sim.model.get_joint_qpos_addr(joint)
        q = float(env.sim.data.qpos[address])
        if not math.isfinite(q):
            raise ValueError("Nonfinite articulation position")
        if accepts(q):
            qualities.append(1.0)
            continue
        target = min(accepted, key=lambda v: abs(v - q))
        # Find the actual native predicate boundary, including reversed joints.
        rejected = q
        for _ in range(32):
            mid = (rejected + target) / 2
            if accepts(mid):
                target = mid
            else:
                rejected = mid
        index = env.sim.model.joint_name2id(joint)
        low, high = env.sim.model.jnt_range[index]
        span = float(high - low)
        if not math.isfinite(span) or span <= 0:
            raise ValueError("Articulation requires a finite positive joint range")
        qualities.append(proximity(abs(q - target) / span, 0.3))
    return (
        max(qualities)
        if predicate in {"open", "turnon"}
        else sum(qualities) / len(qualities)
    )


def placement_quality(env, predicate, target, destination):
    import numpy as np

    a, b = env.object_states_dict[target], env.object_states_dict[destination]
    pos = np.asarray(a.get_geom_state()["pos"], dtype=float)
    goal = np.asarray(b.get_geom_state()["pos"], dtype=float)
    contact = bool(b.check_contact(a))
    if b.object_state_type == "object":
        if predicate != "on":
            raise ValueError("Object containment requires a reviewed native box rule")
        delta = pos - goal
        metrics = native_on_placement(
            float(np.linalg.norm(delta[:2])), float(delta[2]), float(contact)
        )
        return goal_quality(metrics["placement_distance"], gates=(contact,))
    site = env.object_sites_dict[destination]
    matrix = np.asarray(env.sim.data.get_site_xmat(destination), dtype=float).reshape(
        3, 3
    )
    size = np.asarray(site.size, dtype=float)
    if predicate == "in":
        # Match SiteObject.in_box exactly: abs(R @ size), world-axis box,
        # and the native one-centimetre expansion of its lower Z boundary.
        extent = np.abs(matrix @ size)
        low, high = goal - extent, goal + extent
        low[2] -= 0.01
        residual = outside(pos, low, high)
    else:
        if not hasattr(site, "under"):
            # Pinned SiteObjectState's native On is unconditionally true here.
            return 1.0
        delta = matrix @ (pos - goal)  # Native uses R, not R.T.
        residual = outside(
            delta,
            [-size[0], -size[1], size[2] - 0.005],
            [size[0], size[1], size[2] + 0.10],
        )
        parent = env.get_object(b.parent_name)
        contact = parent is None or bool(
            env.check_contact(parent, env.get_object(target))
        )
    return goal_quality(residual, gates=(contact,))
