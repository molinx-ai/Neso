"""Reach, handle alignment and current transport evidence."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .geometry import (REACH_ANGLE_TOLERANCE_DEG, box_centroid, box_distances,
                       closing_axis_alignment, fit_circle, local_boxes, vertical_bounds)
from .utils import _number, _vector


# Shared thresholds and supported object geometry.

LIFT_HEIGHT = .05


PICKUP_MARGIN = .01

# Distance from Panda grip_site to the palm collision face along the insertion axis.
PANDA_GRIPPER_DEPTH = .03105
REACH_GEOMETRY_VERSION = 3

HANDLE_MUG_CATEGORIES = frozenset({"white_yellow_mug", "porcelain_mug"})


# Reach and transport rules.

def reach_distance(distance):
    return {"reach_distance": float(distance), "reach_tolerance": 0., "reach_scale": .30}


def top_reach(sim, ids, origin, grip):
    bottom, top = vertical_bounds(sim, ids)
    target = np.array(origin, dtype=float, copy=True)
    target[2] = top - min(PANDA_GRIPPER_DEPTH, .5 * (top - bottom))
    return {**reach_distance(np.linalg.norm(grip - target)), "reach_target_z": float(target[2])}


def relative_reach(values, initial):
    """Use the original episode's distance as zero, retaining the near target.

    Measurements without a reference retain the geometry-only defaults (used by
    standalone geometry callers). Runtime bindings always supply a reference.
    An initial point already inside the near tolerance has no distance phase
    left to learn; retain its existing completed-distance semantics.
    """
    result = dict(values)
    if initial is None:
        return result
    distance = _number(values['reach_distance'], 'reach distance')
    tolerance = _number(values['reach_tolerance'], 'reach tolerance')
    initial_distance = _number(initial['reach_distance'], 'initial reach distance')
    if min(distance, tolerance, initial_distance) < 0.:
        raise ValueError('Reach distances and tolerance must be nonnegative')
    scale = initial_distance - tolerance
    if scale <= 0.:
        scale = _number(values['reach_scale'], 'reach scale')
    if scale <= 0.:
        raise ValueError('Reach scale must be positive')
    result.update(reach_scale=scale, reach_initial_distance=initial_distance,
                  reach_zero_distance=tolerance + scale)
    if 'reach_preparation_quality' in values:
        # Book preparation also contains closing potential. Recompute its near
        # component on the calibrated distance interval, then subtract the
        # initial composite potential so the whole initial reach score is zero.
        # Keep the separately measured physical completion flag unchanged.
        near = max(0., 1. - max(0., distance - tolerance) / scale)
        initial_near = max(0., 1. - max(0., initial_distance - tolerance) / scale)
        quality = min(1., values['reach_geometry_validity'] * (
            .25 * near + .75 * values['reach_closing_quality']))
        initial_quality = min(1., initial['reach_geometry_validity'] * (
            .25 * initial_near + .75 * initial['reach_closing_quality']))
        quality = _number(quality, 'book preparation quality')
        initial_quality = _number(initial_quality, 'initial book preparation quality')
        if not 0. <= initial_quality <= 1. or not 0. <= quality <= 1.:
            raise ValueError('Book preparation quality must be in [0, 1]')
        result.update(reach_near_quality=near,
                      reach_preparation_quality=(max(0., (quality - initial_quality) / (1. - initial_quality))
                                                 if initial_quality < 1. else quality),
                      reach_preparation_initial_quality=initial_quality,
                      reach_preparation_unscaled_quality=quality)
    return result


def _handle_geoms(obj, numbers):
    segments = [[name for name in obj.contact_geoms if name.endswith(f"_g{number}")]
                for number in numbers]
    if any(len(names) != 1 for names in segments):
        raise ValueError(f"Missing {obj.category_name} handle collision geometry")
    return tuple(names[0] for names in segments)


def mug_handle_geoms(obj):
    """Return the three handle collision segments of the reviewed LIBERO mugs."""
    if getattr(obj, "category_name", None) not in HANDLE_MUG_CATEGORIES:
        return ()
    # Both assets use g1/g2/g3 for the handle, and g4 onward for walls/base.
    return _handle_geoms(obj, (1, 2, 3))


def moka_handle_geoms(obj):
    """Return the five reviewed black-handle boxes, excluding body/spout/lid."""
    if getattr(obj, "category_name", None) != "moka_pot":
        return ()
    return _handle_geoms(obj, range(11, 16))


@dataclass(frozen=True)
class PickupRegion:
    """Fixed XY neighborhood of the initial object, not a remembered event.

    Two object radii plus a margin separate the current and initial footprints.
    Actual source contact is checked independently, including drawer walls.
    """

    origin_xy: tuple[float, float]
    radius: float

    def __post_init__(self):
        if (len(self.origin_xy) != 2 or not all(math.isfinite(x) for x in self.origin_xy)
                or not math.isfinite(self.radius) or self.radius <= 0):
            raise ValueError("Pickup region requires a finite origin and positive radius")
        object.__setattr__(self, "origin_xy", tuple(float(x) for x in self.origin_xy))

    @classmethod
    def from_object_radius(cls, position, radius):
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Object horizontal radius must be finite and positive")
        return cls(tuple(float(x) for x in position[:2]), 2. * float(radius) + PICKUP_MARGIN)

    def measure(self, position):
        distance = math.dist(self.origin_xy, position[:2])
        if not math.isfinite(distance):
            raise ValueError("Object position must be finite")
        return {"pickup_xy_distance": distance, "pickup_radius": self.radius,
                "outside_pickup_region": float(distance >= self.radius)}


def placement_ready(grasp, supported, height_gain, *, minimum_height=LIFT_HEIGHT):
    """Current carry evidence: grasp, no external support and task lift height."""
    return bool(grasp and not supported and height_gain >= minimum_height)


@dataclass(frozen=True)
class BowlRim:
    """Fit collision-wall edges and measure proximity to the AkitaBlackBowl rim.

    Placement radius / top_site do not describe the mouth. This proximity proxy
    follows the rigid bowl pose; it is not a grasp or success predicate.
    """

    center: np.ndarray  # In the object's root-body frame; opening axis is local Z.
    radius: float
    fit_error: float
    depth: float = 0.

    @property
    def target_center(self):
        return self.center - [0., 0., self.depth]

    @classmethod
    def from_sim(cls, sim, obj):
        category = obj.category_name
        if category == "porcelain_mug":
            walls = _handle_geoms(obj, (4, *range(6, 19)))
            return cls.from_boxes(*local_boxes(sim, obj.root_body, walls), depth=.03, max_gap=.6 * np.pi)
        if category != "akita_black_bowl":
            raise ValueError("Rim reach requires an AkitaBlackBowl or PorcelainMug")
        centers, rotations, sizes = local_boxes(sim, obj.root_body, obj.contact_geoms)
        rim = cls.from_boxes(centers, rotations, sizes)
        half_extents = np.sum(np.abs(rotations[:, 2, :]) * sizes, axis=1)
        height = np.max(centers[:, 2] + half_extents) - np.min(centers[:, 2] - half_extents)
        return cls(rim.center, rim.radius, rim.fit_error, .5 * height)

    @classmethod
    def from_boxes(cls, centers, rotations, sizes, *, depth=0., max_gap=np.pi / 2):
        """Fit upper wall edge midpoints, excluding the lower wall and base."""
        import numpy as np

        centers, rotations, sizes = (np.asarray(x, dtype=float)
                                     for x in (centers, rotations, sizes))
        n = len(centers)
        if (n < 6 or centers.shape != (n, 3) or sizes.shape != (n, 3)
                or rotations.shape != (n, 3, 3)
                or not all(np.isfinite(x).all() for x in (centers, rotations, sizes))
                or np.any(sizes <= 0)):
            raise ValueError("Invalid bowl collision boxes")
        # Follow each box axis with the greatest vertical extent to the middle
        # of its upper edge. Taking all top vertices would bias the radius by
        # the finite tangential width of each wall segment.
        vertical = rotations[:, 2, :]
        axes = np.argmax(np.abs(vertical) * sizes, axis=1)
        rows = np.arange(n)
        edge = centers + (rotations[rows, :, axes]
                          * (np.sign(vertical[rows, axes]) * sizes[rows, axes])[:, None])
        span = float(np.ptp(edge[:, 2]))
        upper = edge[:, 2] >= edge[:, 2].max() - .1 * span
        if (span <= 0 or np.count_nonzero(upper) < 6
                or np.any(axes[upper] == np.argmin(sizes[upper], axis=1))):
            raise ValueError("Cannot identify bowl rim wall edges")
        points = edge[upper]
        xy = points[:, :2]
        center_xy, radius = fit_circle(xy)
        center_z = float(np.mean(points[:, 2]))
        radial_error = np.abs(np.linalg.norm(xy - center_xy, axis=1) - radius)
        height_error = np.abs(points[:, 2] - center_z)
        fit_error = float(np.max(np.hypot(radial_error, height_error)))
        angles = np.sort(np.arctan2(*(xy - center_xy)[:, ::-1].T))
        largest_gap = float(np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi])))
        if fit_error > .05 * radius or largest_gap > max_gap:
            raise ValueError("Bowl collision geometry does not form a complete circular rim")
        return cls(np.r_[center_xy, center_z], radius, fit_error, depth)

    def measure(self, grip_local, *, tolerance_ratio=0., scale_ratio=6.):
        import numpy as np

        tolerance_ratio = _number(tolerance_ratio, "rim_tolerance_ratio")
        scale_ratio = _number(scale_ratio, "rim_scale_ratio")
        if not 0 <= tolerance_ratio <= .25 or scale_ratio <= 0:
            raise ValueError("rim_tolerance_ratio must be in [0, 0.25] and rim_scale_ratio positive")
        relative = np.asarray(_vector(grip_local, 3)) - self.target_center
        radial_error = float(np.linalg.norm(relative[:2])) - self.radius
        distance = math.hypot(radial_error, float(relative[2]))
        return {
            "reach_distance": distance,
            "reach_distance_normalized": distance / self.radius,
            "reach_rim_radius": self.radius,
            "reach_rim_height": float(self.center[2]),
            "reach_ring_height": float(self.target_center[2]),
            "reach_rim_fit_error": self.fit_error,
            "reach_tolerance": tolerance_ratio * self.radius,
            "reach_scale": scale_ratio * self.radius,
        }


@dataclass(frozen=True)
class PlateReach:
    center: np.ndarray
    radius: float

    @classmethod
    def from_sim(cls, sim, obj):
        centers, rotations, sizes = local_boxes(sim, obj.root_body, obj.contact_geoms)
        radial = np.linalg.norm(centers[:, :2], axis=1)
        rim = radial > .5 * radial.max()
        directions = centers[rim, :2] / radial[rim, None]
        alignment = np.einsum("ni,nij->nj", directions, rotations[rim, :2, :])
        axes = np.argmax(np.abs(alignment), axis=1)
        rows = np.arange(len(axes))
        edges = centers[rim] + (rotations[rim][rows, :, axes]
                               * (np.sign(alignment[rows, axes]) * sizes[rim][rows, axes])[:, None])
        xy, radius = fit_circle(np.unique(edges[:, :2], axis=0))
        return cls(np.r_[xy, edges[:, 2].mean()], radius)

    def measure(self, grip_local, destination_local):
        point = np.asarray(grip_local) - self.center
        direction = np.asarray(destination_local)[:2] - self.center[:2]
        radius = self.radius + .01
        radial_distance = np.linalg.norm(point[:2])
        if point[:2] @ direction > 0.:
            # In the near half-plane, the nearest point on the far arc is one
            # of the two diameter endpoints.
            unit = direction / np.linalg.norm(direction)
            tangent = np.array([-unit[1], unit[0]])
            endpoint = math.copysign(radius, point[:2] @ tangent) * tangent
            planar_distance = np.linalg.norm(point[:2] - endpoint)
        else:
            planar_distance = abs(radial_distance - radius)
        return reach_distance(math.hypot(planar_distance, point[2]))


@dataclass(frozen=True)
class _HandleRegion:
    """Shared closing-axis alignment for handles.

    Geometry is stored in the object's local frame, so reach follows its
    current pose. This is only an approach proxy, not a grasp/contact gate.
    """

    centers: np.ndarray
    rotations: np.ndarray
    sizes: np.ndarray
    plane_origin: np.ndarray = field(init=False)
    plane_normal: np.ndarray = field(init=False)

    def __post_init__(self):
        import numpy as np

        for name in ("centers", "rotations", "sizes"):
            object.__setattr__(self, name, np.array(getattr(self, name), dtype=float, copy=True))
        n = len(self.segment_numbers)
        if (self.centers.shape != (n, 3) or self.rotations.shape != (n, 3, 3)
                or self.sizes.shape != (n, 3)
                or not all(np.isfinite(x).all() for x in (self.centers, self.rotations, self.sizes))
                or np.any(self.sizes <= 0)
                or not np.allclose(self.rotations.transpose(0, 2, 1) @ self.rotations, np.eye(3), atol=1e-6)
                or not np.allclose(np.linalg.det(self.rotations), 1., atol=1e-6)):
            raise ValueError("Invalid handle collision boxes")
        # Reviewed segment order defines the plane from the mug's three boxes
        # or the moka handle's upper three boxes (g11/g12/g13).
        normal = np.cross(self.centers[1] - self.centers[0], self.centers[2] - self.centers[0])
        norm = float(np.linalg.norm(normal))
        if not math.isfinite(norm) or norm <= 1e-12:
            raise ValueError("Handle segments must define a plane")
        object.__setattr__(self, "plane_origin", self.centers.mean(axis=0))
        object.__setattr__(self, "plane_normal", normal / norm)

    @classmethod
    def from_sim(cls, sim, obj, **options):

        if getattr(obj, "category_name", None) != cls.category_name:
            raise ValueError(f"{cls.__name__} reach supports only LIBERO {cls.category_name}")
        names = _handle_geoms(obj, cls.segment_numbers)
        return cls(*local_boxes(sim, obj.root_body, names), **options)

    def measure(self, grip_local, closing_axis_local=None, *, angle_tolerance_deg=REACH_ANGLE_TOLERANCE_DEG):
        import numpy as np

        distance = self.distance(np.asarray(_vector(grip_local, 3)))
        values = {**reach_distance(distance), "reach_handle_distance": distance}
        if closing_axis_local is not None:
            alignment, quality, aligned = closing_axis_alignment(
                closing_axis_local, self.plane_normal, tolerance_deg=angle_tolerance_deg)
            values.update(reach_handle_alignment=alignment,
                          reach_handle_angle_deg=math.degrees(math.acos(alignment)),
                          reach_handle_angle_tolerance_deg=float(angle_tolerance_deg),
                          reach_orientation_quality=quality,
                          reach_orientation_satisfied=float(aligned))
        return values


@dataclass(frozen=True)
class MugHandle(_HandleRegion):
    """White/yellow mug handle approach; contact is checked independently."""

    category_name = "white_yellow_mug"
    segment_numbers = (1, 2, 3)
    use_centroid: bool = False

    @property
    def centroid(self):
        return box_centroid(self.centers, self.sizes)

    def distance(self, grip):
        if self.use_centroid:
            return float(np.linalg.norm(grip - self.centroid))
        return float(np.min(box_distances(grip, self.centers, self.rotations, self.sizes)))


class MokaHandle(_HandleRegion):
    """Moka-pot black handle approach; contact is checked independently."""

    category_name = "moka_pot"
    segment_numbers = tuple(range(11, 16))

    def distance(self, grip):
        # The reviewed boxes each have a thickness axis normal to the handle
        # plane. Clamp to their finite intersection with that plane.
        normal = self.rotations.transpose(0, 2, 1) @ self.plane_normal
        axes = np.argmax(np.abs(normal), axis=1)
        rows = np.arange(len(axes))
        if not np.allclose(np.abs(normal[rows, axes]), 1., atol=1e-6):
            raise ValueError("Moka handle boxes must align with the handle midplane")
        offset = (self.plane_origin - self.centers) @ self.plane_normal / normal[rows, axes]
        if np.any(np.abs(offset) > self.sizes[rows, axes]):
            raise ValueError("Moka handle midplane must intersect every handle box")
        plane_distance = float((grip - self.plane_origin) @ self.plane_normal)
        projected = grip - plane_distance * self.plane_normal
        local = np.einsum("ni,nij->nj", projected - self.centers, self.rotations)
        residual = np.maximum(np.abs(local) - self.sizes, 0.)
        residual[rows, axes] = plane_distance
        return float(np.min(np.linalg.norm(residual, axis=1)))


@dataclass(frozen=True)
class MugGraspRegion:
    """Approach either the finite cup-wall boxes or the handle boxes.

    Within L08/L09 mug assets permit wall, handle and mixed grasps. No single
    closing-axis preference applies to all of those contact arrangements.
    The actual contact pair and lift conditions remain independent predicates.
    """

    centers: np.ndarray
    rotations: np.ndarray
    sizes: np.ndarray

    def __post_init__(self):
        import numpy as np

        for name in ("centers", "rotations", "sizes"):
            object.__setattr__(self, name, np.array(getattr(self, name), dtype=float, copy=True))
        n = len(self.centers)
        if (n <= 3 or self.centers.shape != (n, 3) or self.rotations.shape != (n, 3, 3)
                or self.sizes.shape != (n, 3)
                or not all(np.isfinite(x).all() for x in (self.centers, self.rotations, self.sizes))
                or np.any(self.sizes <= 0)
                or not np.allclose(self.rotations.transpose(0, 2, 1) @ self.rotations, np.eye(3), atol=1e-6)
                or not np.allclose(np.linalg.det(self.rotations), 1., atol=1e-6)):
            raise ValueError("Invalid mug grasp-region collision boxes")

    @classmethod
    def from_sim(cls, sim, obj):
        import numpy as np

        category = getattr(obj, "category_name", None)
        if category == "white_yellow_mug":
            walls = range(4, 23)
        elif category == "porcelain_mug":
            walls = (4, *range(6, 19))
        else:
            raise ValueError("Mug grasp regions support WhiteYellowMug and PorcelainMug")
        numbers = (1, 2, 3, *walls)
        names = []
        for number in numbers:
            matching = [name for name in obj.contact_geoms if name.endswith(f"_g{number}")]
            if len(matching) != 1:
                raise ValueError("Missing mug wall or handle collision geometry")
            names.append(matching[0])
        model, data = sim.model, sim.data
        ids = [model.geom_name2id(name) for name in names]
        if (min(ids) < 0 or np.any(model.geom_type[ids] != 6)
                or np.any(model.geom_bodyid[ids] != model.body_name2id(obj.root_body))):
            raise ValueError("Mug grasp regions require rigid box collision geoms on the mug body")
        origin = np.asarray(_vector(data.get_body_xpos(obj.root_body), 3))
        rotation = np.asarray(data.get_body_xmat(obj.root_body), dtype=float).reshape(3, 3)
        return cls((np.asarray(data.geom_xpos)[ids] - origin) @ rotation,
                   rotation.T @ np.asarray(data.geom_xmat)[ids].reshape(-1, 3, 3),
                   np.asarray(model.geom_size)[ids])

    def measure(self, grip_local):
        distances = box_distances(np.asarray(_vector(grip_local, 3)), self.centers, self.rotations, self.sizes)
        handle, wall = float(np.min(distances[:3])), float(np.min(distances[3:]))
        return {**reach_distance(min(handle, wall)), "reach_handle_distance": handle,
                "reach_wall_distance": wall}
