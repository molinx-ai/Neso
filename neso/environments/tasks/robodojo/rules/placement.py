"""Native destination geometry, orientation and finishing-joint measurements."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .predicates import check, orientation_error
from .utils import array, interval_error, scalar


@dataclass(frozen=True)
class Goal:
    target: str | None
    checks: list
    orientations: list
    # An object resting on the scene surface (keyboard) has no labelled target.
    surface: bool = False


def bbox_world(layout, label, pose, env_index):
    name = layout.get_instance_name(label=label, env_idx=env_index)
    vertices = array(layout.get_instance_bbox_vertices(inst_name=name, env_idx=env_index))
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4:
        raise ValueError(f"Missing native bounding geometry: {label}")
    return Rotation.from_quat(pose[3:], scalar_first=True).apply(vertices) + pose[:3]


def goal_distance(layout, label, target, *, functional=False, env_idx=0):
    """Distance to the native acceptance region, never a destination centre."""
    from shapely.geometry import Point, Polygon
    from utils.transformer import calc_polygon

    name = layout.get_instance_name(env_idx=env_idx, label=target)
    position = array(layout.get_instance_pose(env_idx=env_idx, label=label)[0], (3,))
    if functional:
        points = layout.get_functional_points(
            tag="box_bottom", type="passive",
            config=layout.get_instance_metadata(env_idx=env_idx, inst_name=name),
            obj_name=name, env_idx=env_idx, ret="list",
        )
        points = array(points)
        if points.shape != (4, 7):
            raise ValueError("Native box_bottom must have four functional points")
        xy = points[:, :2]
        center = xy.mean(axis=0)
        order = np.argsort(np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0]))
        polygon = Polygon(xy[order])
        # Native functional-bbox predicate constrains XY. Actual support and
        # settled object velocity independently gate release and completion.
        z_error = 0.0
    else:
        p, q = layout.get_instance_pose(env_idx=env_idx, label=target)
        vertices = array(layout.get_instance_bbox_vertices(inst_name=name, env_idx=env_idx))
        polygon, low, high = calc_polygon(
            origin_pose=np.r_[array(p), array(q)], origin_bbox_points=vertices,
        )
        z_error = max(float(low - position[2]), float(position[2] - high - .01), 0.)
    if not polygon.is_valid or polygon.area <= 1e-12:
        raise ValueError("Invalid native destination geometry")
    return math.hypot(polygon.distance(Point(*position[:2])), z_error)


def polygon(points):
    from shapely.geometry import Polygon

    xy = np.unique(array(points)[:, :2], axis=0)
    result = Polygon(xy[ConvexHull(xy).vertices])
    if not result.is_valid or result.area < 1e-12:
        raise ValueError("Missing native goal footprint")
    return result


def functional_points(layout, label, tag, kind, index, *, support=False):
    name = layout.get_instance_name(label=label, env_idx=index)
    reader = layout.get_support_points if support else layout.get_functional_points
    result = reader(tag=tag, type=kind, config=layout.get_instance_metadata(inst_name=name, env_idx=index),
                    obj_name=name, env_idx=index, ret="list")
    if support:
        result = result[0]
    result = array(result)
    if result.ndim != 2 or result.shape[1] < 3 or not len(result):
        raise ValueError(f"Missing native functional geometry: {label}/{tag}")
    return result[:, :3]


def geometry(parser, layout, label, goal, poses, index, initial_bottom):
    """Residuals to the same native acceptance sets, in metres/radians."""
    from shapely.geometry import Point

    xy_error = height_error = 0.
    p = poses[label][:3]
    for name, args in goal.checks:
        target = args.get("label_B", goal.target)
        if name == "is_A_in_B":
            vertices = bbox_world(layout, target, poses[target], index)
            xy_error = max(xy_error, polygon(vertices).distance(Point(*p[:2])))
            height_error = max(height_error, float(vertices[:, 2].min()-p[2]), 0.)
        elif name == "is_pointA_in_B_functional_bbox":
            points = functional_points(layout, target, args["B_functional_tag"], args.get("B_type", "passive"), index)
            xy_error = max(xy_error, polygon(points).distance(Point(*p[:2])) - args.get("atol", 1e-6))
        elif name == "is_AB_xy_distance_within_threshold":
            if args.get("A_functional_point") is not None or args.get("axis", "world") != "world":
                raise ValueError("Unaudited native XY reference")
            xy_error = max(xy_error, float(np.linalg.norm(p[:2]-poses[target][:2]))-scalar(args["threshold"], index))
        elif name == "is_A_point_above_B_point_by_z_range":
            a = (functional_points(layout, label, args["A_functional_point"], args.get("A_type", "active"), index)
                 if args.get("A_functional_point") else [p])
            tag = args.get("B_functional_point") or args.get("B_support_point")
            b = (functional_points(layout, target, tag, args.get("B_type", "passive"), index,
                                   support=bool(args.get("B_support_point") and not args.get("B_functional_point")))
                 if tag else [poses[target][:3]])
            error = min(interval_error(float(x[2]-y[2]), args["z_lower"], args["z_upper"]) for x in a for y in b)
            height_error = max(height_error, error)
        elif name == "is_A_up_B":
            height_error = max(height_error, interval_error(float(p[2]-poses[target][2]),
                args.get("z_threshold_min", args.get("z_threshold", .05)), args.get("z_threshold_max") or math.inf))
            xy_error = max(xy_error, polygon(bbox_world(layout, target, poses[target], index)).distance(Point(*p[:2])))
        elif name == "is_A_on_B_bottom":
            a = bbox_world(layout, label, poses[label], index)
            b = bbox_world(layout, target, poses[target], index)
            boundary = polygon(b)
            xy_error = max(xy_error, max(boundary.distance(Point(*xy)) for xy in a[:, :2]))
            height_error = max(height_error, interval_error(float(a[:, 2].min()-b[:, 2].min()),
                args.get("min_z_gap", 0.), args["max_z_gap"]))
        elif name == "is_A_bbox_cover_rect_region":
            boundary = polygon(bbox_world(layout, label, poses[label], index))
            if args.get("rect_points") is not None:
                corners = array(args["rect_points"])[:, :2]
            else:
                x0, y0, x1, y1 = args["rect_bounds"]
                corners = [(x0, y0), (x0, y1), (x1, y0), (x1, y1)]
            xy_error = max(xy_error, max(boundary.distance(Point(*xy)) for xy in corners)-args.get("atol", 1e-6))
        elif name == "is_stacked":
            lower, upper = args["label_list"]
            delta = poses[upper][:3]-poses[lower][:3]
            xy_error = max(xy_error, float(np.linalg.norm(delta[:2]))-scalar(args["xy_threshold"], index))
            height_error = max(height_error, interval_error(float(delta[2]), .005, args.get("z_threshold") or math.inf))
        elif name != "is_lift":
            raise ValueError(f"Unaudited physical goal predicate: {name}")
    if goal.surface:
        bottom = bbox_world(layout, label, poses[label], index)[:, 2].min()
        height_error = max(height_error, abs(float(bottom-initial_bottom))-.005)
    return dict(inside=check(parser, goal.checks, op="and"),
                orientation=check(parser, goal.orientations, op="and"),
                angular_error=orientation_error(parser, goal.orientations),
                distance=max(0., float(xy_error)), height_error=max(0., float(height_error)))


def joint_fraction(parser, spec, index):
    """Read the actual tagged joint limits and position used by native success."""
    name, args = spec
    if name != "is_joint_position_above_ratio":
        raise ValueError("Unsupported terminal joint predicate")
    layout = parser.layout_manager
    inst = layout.get_instance_name(label=args["label"], env_idx=index)
    obj = layout.get_scene_object(inst_name=inst, env_idx=index)
    metadata = layout.get_instance_metadata(inst_name=inst, env_idx=index)
    joints = metadata["passive"]["functional"][args["tag"]]["parent_joint"]
    joints = [joints] if isinstance(joints, str) else joints
    ratios = []
    for joint in joints:
        info = obj.get_joint_info(joint)
        lower, upper, position = (float(info[k]) for k in ("lower", "upper", "position"))
        if not all(math.isfinite(v) for v in (lower, upper, position)) or upper <= lower:
            raise ValueError("Missing finite native joint range")
        ratios.append(float(np.clip((position-lower)/(upper-lower), 0., 1.)))
    if not ratios:
        raise ValueError("Missing tagged native joint")
    return max(ratios)


def equation_goal(parser, layout, binding, label, poses, env_index):
    target = binding["target"]
    distance = max(0., float(np.linalg.norm(poses[label][:2] - poses[target][:2]))
                   - float(binding["xy"][1]["threshold"]))
    # The official XY check alone accepts hovering. Shaping also approaches
    # the current pad top; actual support/release/velocity certify placement.
    bottom = float(bbox_world(layout, label, poses[label], env_index)[:, 2].min())
    top = float(bbox_world(layout, target, poses[target], env_index)[:, 2].max())
    height_error = max(0., abs(bottom - top) - .005)
    return dict(inside=check(parser, binding["xy"]),
                orientation=check(parser, binding["orientation"], op="and"),
                angular_error=orientation_error(parser, binding["orientation"]),
                distance=distance, height_error=height_error)
