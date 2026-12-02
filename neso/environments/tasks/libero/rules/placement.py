"""Drawer containment and microwave floor-support rules."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

import numpy as np

CONTACT_TOLERANCE = .0015  # MuJoCo's 1 mm margin plus solver tolerance.
CONTAINMENT_TOLERANCE = .0005  # L02 whole-shape containment tolerance.
TOPPLED_DEGREES = 45.
# Match the measured state's float32 precision so exactly 80% does not pass.
MOKA_RELEASE_OPENING = float(np.float32(.8))
TABLETOP_TOPPLE_CATEGORIES = frozenset({"wine_bottle", "white_yellow_mug", "porcelain_mug", "moka_pot"})


def upright_pose(rotation):
    up_z = float(np.asarray(rotation).reshape(3, 3)[2, 2])
    if not math.isfinite(up_z):
        raise ValueError("Nonfinite LIBERO object orientation")
    tilt = math.degrees(math.acos(float(np.clip(up_z, -1., 1.))))
    # Allow equality despite roundoff from the rotation matrix and acos.
    toppled = tilt > TOPPLED_DEGREES + 1e-9
    return {"tilt_deg": tilt, "upright": float(not toppled), "toppled": float(toppled)}


APPROACH_SUM_SCALE = .60  # Four corners, 15 cm per corner.


# Floor-relative placement heights calibrated from the 50 expert demos per task.
# Cabinet contacts are diagnostic; containment and bottom support define placement.
CALIBRATED_DRAWER_HEIGHTS = {
    ('wooden_cabinet', 'top_region'): .085,
    ('white_cabinet', 'bottom_region'): .071,
}


# Convex box geometry.

# Drawer placement uses the complete collision volume in the moving drawer frame.
# Box geometry is compiled once per reset; overlapping solids count only once.
SIGNS = np.array(list(product((-1., 1.), repeat=3)))

FACES = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
         (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))

EPS = 1e-10


def box_faces(center, rotation, size):
    vertices = (SIGNS * size) @ rotation.T + center
    return tuple(vertices[list(face)] for face in FACES)


def clip(faces, normal, offset):
    """Clip a convex polyhedron by n.x <= offset (closed half-space)."""
    if not faces:
        return ()
    vertices = np.concatenate(faces)
    distances = vertices @ normal - offset
    if distances.max() <= EPS:
        return faces
    if distances.min() >= -EPS:
        return ()
    result, cuts = [], []
    for face in faces:
        ds = face @ normal - offset
        polygon = []
        for a, b, da, db in zip(face, np.roll(face, -1, axis=0), ds, np.roll(ds, -1)):
            if da <= EPS:
                polygon.append(a)
            if (da < -EPS and db > EPS) or (da > EPS and db < -EPS):
                point = a + (b - a) * (da / (da - db))
                polygon.append(point)
                cuts.append(point)
            elif abs(da) <= EPS:
                cuts.append(a)
        if len(polygon) >= 3:
            result.append(np.asarray(polygon))
    unique = []
    for p in cuts:
        if not any(np.linalg.norm(p - q) < EPS for q in unique):
            unique.append(p)
    if len(unique) >= 3:
        points = np.asarray(unique)
        center = points.mean(axis=0)
        u = points[0] - center
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        angles = np.arctan2((points - center) @ v, (points - center) @ u)
        result.append(points[np.argsort(angles)])
    return tuple(result)


def volume(faces):
    if not faces:
        return 0.
    center = np.concatenate(faces).mean(axis=0)
    total = 0.
    for face in faces:
        f = face - center
        total += np.abs(np.einsum('ij,ij->i', np.cross(f[1:-1], f[2:]), f[0][None, :])).sum()
    return float(total / 6.)


def planes(center, rotation, size):
    return tuple((sign * rotation[:, i], float(sign * rotation[:, i] @ center + size[i]))
                 for i in range(3) for sign in (-1., 1.))


class CollisionUnion:
    """Disjoint convex decomposition of a union of rigid oriented boxes."""

    def __init__(self, centers, rotations, sizes):
        centers, rotations, sizes = map(lambda a: np.asarray(a, dtype=float), (centers, rotations, sizes))
        n = len(centers)
        if (not n or centers.shape != (n, 3) or sizes.shape != (n, 3)
                or rotations.shape != (n, 3, 3) or not all(np.isfinite(a).all() for a in (centers, rotations, sizes))
                or np.any(sizes <= 0) or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3))):
            raise ValueError('Drawer placement requires finite rigid boxes')
        pieces, previous, vertices = [], [], []
        for center, rotation, size in zip(centers, rotations, sizes):
            solid = box_faces(center, rotation, size)
            vertices.append(np.concatenate(solid))
            pending = [solid]
            for old_planes, old_low, old_high in previous:
                remaining = []
                for fragment in pending:
                    points = np.concatenate(fragment)
                    if np.any(points.max(axis=0) <= old_low + EPS) or np.any(points.min(axis=0) >= old_high - EPS):
                        remaining.append(fragment)
                        continue
                    inside = fragment
                    for normal, offset in old_planes:
                        outside = clip(inside, -normal, -offset)
                        if volume(outside) > 1e-15:
                            remaining.append(outside)
                        inside = clip(inside, normal, offset)
                        if not inside:
                            break
                pending = remaining
                if not pending:
                    break
            pieces.extend(pending)
            points = np.concatenate(solid)
            previous.append((planes(center, rotation, size), points.min(axis=0), points.max(axis=0)))
        self.pieces = tuple(pieces)
        self.volumes = np.array([volume(p) for p in pieces])
        self.face_lengths = tuple(tuple(len(f) for f in p) for p in pieces)
        self.piece_starts = np.cumsum([0] + [sum(lengths) for lengths in self.face_lengths])
        self.piece_vertices = np.concatenate([np.concatenate(p) for p in pieces])
        self.total_volume = math.fsum(self.volumes)
        self.vertices = np.concatenate(vertices)
        self.bottom_z = float(self.vertices[:, 2].min())
        if self.total_volume <= 0:
            raise ValueError('Empty collision volume')

    def fraction(self, rotation, translation, low, high):
        """Exact clipped union volume, up to floating point clipping tolerance."""
        points = self.piece_vertices @ rotation.T + translation
        lows = np.minimum.reduceat(points, self.piece_starts[:-1], axis=0)
        highs = np.maximum.reduceat(points, self.piece_starts[:-1], axis=0)
        outside = np.any(highs <= low, axis=1) | np.any(lows >= high, axis=1)
        inside = np.all(lows >= low, axis=1) & np.all(highs <= high, axis=1)
        result = [float(self.volumes[inside].sum())]
        for index in np.flatnonzero(~outside & ~inside):
            vertices = points[self.piece_starts[index]:self.piece_starts[index + 1]]
            cuts = np.cumsum(self.face_lengths[index])[:-1]
            transformed = tuple(np.split(vertices, cuts))
            for i in range(3):
                normal = np.eye(3)[i]
                transformed = clip(transformed, normal, high[i])
                transformed = clip(transformed, -normal, -low[i])
            result.append(volume(transformed))
        return float(np.clip(math.fsum(result) / self.total_volume, 0., 1.))


def approach_distance(vertices, low, high, opening_z):
    """Sum distances of the four bottom-face corners to the opening rectangle.

    The envelope is axis-aligned in drawer coordinates. Below the opening we
    keep vertical distance zero, so lowering into the drawer loses no credit.
    """
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    corners = np.array([(x, y, lo[2]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    residual = np.maximum(np.maximum(low[:2] - corners[:, :2], corners[:, :2] - high[:2]), 0.)
    return float(np.sqrt((residual ** 2).sum(axis=1) + max(lo[2] - opening_z, 0.) ** 2).sum())


# Placement rules.

def moka_burner_geom(env, stove):
    burners = [name for name in stove.contact_geoms if name.endswith("_collision_burner")]
    if len(burners) != 1:
        raise ValueError("Expected one moka stove burner collision surface")
    burner = env.sim.model.geom_name2id(burners[0])
    if burner < 0:
        raise ValueError("Missing moka stove burner collision geometry")
    return burner


@dataclass(frozen=True)
class MokaBurnerPlacement:
    """L04: released pot with bottom support from the burner surface."""

    body: int
    bottom_geoms: frozenset[int]
    bottom_z: float
    burner: int
    burner_top: float

    @classmethod
    def bind(cls, env, goal):
        _, target, destination = goal
        obj = env.get_object(target)
        stove = env.get_object(env.object_states_dict[destination].parent_name)
        model, data = env.sim.model, env.sim.data
        burner = moka_burner_geom(env, stove)
        body = model.body_name2id(obj.root_body)
        geoms = [model.geom_name2id(name) for name in obj.contact_geoms]
        if (model.geom_type[burner] != 6 or body <= 0 or not geoms
                or any(i < 0 or model.geom_type[i] != 6 or model.geom_bodyid[i] != body for i in geoms)):
            raise ValueError("L04 placement requires the pot's rigid boxes and a box burner")

        rotation = np.asarray(data.body_xmat[body]).reshape(3, 3)
        centers = (np.asarray(data.geom_xpos)[geoms] - data.body_xpos[body]) @ rotation
        rotations = rotation.T @ np.asarray(data.geom_xmat)[geoms].reshape(-1, 3, 3)
        lower_z = centers[:, 2] - (np.abs(rotations[:, 2, :]) * model.geom_size[geoms]).sum(axis=1)
        bottom_z = float(lower_z.min())
        bottom_geoms = frozenset(i for i, z in zip(geoms, lower_z, strict=True)
                                 if abs(z - bottom_z) <= 1e-5)
        return cls(body, bottom_geoms, bottom_z, burner, float(model.geom_size[burner][2]))

    def measure(self, sim, *, native_success, approach, gripper_opening):
        data = sim.data
        position = data.body_xpos[self.body]
        rotation = np.asarray(data.body_xmat[self.body]).reshape(3, 3)
        pose = upright_pose(rotation)
        burner_position = data.geom_xpos[self.burner]
        burner_up = np.asarray(data.geom_xmat[self.burner]).reshape(3, 3)[:, 2]
        supported = False
        for contact in data.contact[:data.ncon]:
            if contact.efc_address < 0:
                continue
            first, second = int(contact.geom1), int(contact.geom2)
            if first == self.burner and second in self.bottom_geoms:
                upward = float(contact.frame[2])
            elif second == self.burner and first in self.bottom_geoms:
                upward = -float(contact.frame[2])
            else:
                continue
            tolerance = CONTACT_TOLERANCE + max(0., -float(contact.dist)) / 2
            pot_z = float((contact.pos - position) @ rotation[:, 2])
            burner_z = float((contact.pos - burner_position) @ burner_up)
            if (upward >= .5 and abs(pot_z - self.bottom_z) <= tolerance
                    and abs(burner_z - self.burner_top) <= tolerance):
                supported = True
                break
        at_destination = bool(native_success and supported and not pose["toppled"])
        placed = at_destination and gripper_opening > MOKA_RELEASE_OPENING
        return {"native_success": float(native_success), **pose,
                "burner_bottom_support": float(supported), "placement_geometry_satisfied": float(at_destination),
                "success": float(placed),
                "quality": 1. if placed else .9 * approach}


@dataclass
class DrawerPlacement:
    body: int
    object_body: int
    object_geoms: frozenset
    cabinet_geoms: frozenset
    floor: int
    shape: CollisionUnion
    low: np.ndarray
    high: np.ndarray
    opening_z: float
    supported_boundary: bool = False

    @classmethod
    def bind(cls, env, goal):
        pred, target, *destination = goal
        if pred.lower() != 'in':
            return None
        state = env.object_states_dict[destination[0]]
        parent = env.get_object(getattr(state, 'parent_name', destination[0]))
        if getattr(parent, 'category_name', None) not in {'wooden_cabinet', 'white_cabinet'}:
            return None
        model, data = env.sim.model, env.sim.data
        site = model.site_name2id(destination[0])
        if site < 0:
            raise ValueError('Missing drawer destination site')
        body = int(model.site_bodyid[site])
        if model.body_jntnum[body] != 1 or model.jnt_type[model.body_jntadr[body]] != 2:
            raise ValueError('Drawer destination must belong to a sliding body')
        origin = np.asarray(data.body_xpos[body])
        rotation = np.asarray(data.body_xmat[body]).reshape(3, 3)
        ids = [model.geom_name2id(name) for name in parent.contact_geoms]
        moving = [i for i in ids if model.geom_bodyid[i] == body]
        if not moving or any(model.geom_type[i] != 6 for i in moving):
            raise ValueError('Drawer requires box walls and floor on the destination site body')

        def bounds(i):
            points = (SIGNS * model.geom_size[i]) @ np.asarray(data.geom_xmat[i]).reshape(3, 3).T
            points = (points + data.geom_xpos[i] - origin) @ rotation
            return points.min(axis=0), points.max(axis=0)

        boxes = {i: bounds(i) for i in moving}
        # Floor spans the cavity in both horizontal directions; handles do not.
        floors = [i for i, (a, b) in boxes.items() if (b - a)[2] < .015
                  and (b - a)[0] > .15 and (b - a)[1] > .12]
        if len(floors) != 1:
            raise ValueError('Cannot uniquely identify drawer floor')
        floor = floors[0]
        a, b = boxes[floor]
        middle = (a + b) / 2
        low, high = a.copy(), b.copy()
        low[2] = b[2]
        walls = []
        for axis in (0, 1):
            other = 1 - axis
            candidates = [(i, lo, hi) for i, (lo, hi) in boxes.items()
                          if hi[2] - lo[2] > .04 and hi[other] - lo[other] > .12
                          and hi[axis] - lo[axis] < .02]
            left = [(i, lo, hi) for i, lo, hi in candidates if hi[axis] < middle[axis]]
            right = [(i, lo, hi) for i, lo, hi in candidates if lo[axis] > middle[axis]]
            if not left or not right:
                raise ValueError('Missing drawer inner walls')
            left_wall = max(left, key=lambda w: w[2][axis])
            right_wall = min(right, key=lambda w: w[1][axis])
            low[axis], high[axis] = left_wall[2][axis], right_wall[1][axis]
            walls.extend((left_wall, right_wall))
        opening = max(hi[2] for _, _, hi in walls)
        # Fixed cabinet shelves supply the default upper bound. Their XY position
        # is irrelevant to this reference because the drawer slides in XY.
        fixed_body = int(model.body_parentid[body])
        ceilings = []
        for i in ids:
            if model.geom_bodyid[i] != fixed_body or model.geom_type[i] != 6:
                continue
            lo, hi = bounds(i)
            if hi[2] - lo[2] < .015 and hi[0] - lo[0] > .15 and hi[1] - lo[1] > .12 and lo[2] > low[2] + .02:
                ceilings.append(lo[2])
        if not ceilings:
            raise ValueError('Missing cabinet ceiling above drawer')
        high[2] = min(ceilings)
        region = '_'.join(destination[0].rsplit('_', 2)[-2:])
        calibrated_height = CALIBRATED_DRAWER_HEIGHTS.get((parent.category_name, region))
        if calibrated_height is not None:
            high[2] = max(high[2], low[2] + calibrated_height)
        if np.any(low >= high):
            raise ValueError('Invalid physical drawer interior')
        obj = env.get_object(target)
        object_body = model.body_name2id(obj.root_body)
        object_ids = [model.geom_name2id(name) for name in obj.contact_geoms]
        if not object_ids or any(model.geom_type[i] != 6 or model.geom_bodyid[i] != object_body for i in object_ids):
            raise ValueError('Drawer payload requires rigid box collision geometry')
        obj_rot = np.asarray(data.body_xmat[object_body]).reshape(3, 3)
        centers = (np.asarray(data.geom_xpos)[object_ids] - data.body_xpos[object_body]) @ obj_rot
        rotations = obj_rot.T @ np.asarray(data.geom_xmat)[object_ids].reshape(-1, 3, 3)
        shape = CollisionUnion(centers, rotations, np.asarray(model.geom_size)[object_ids])
        return cls(body, object_body, frozenset(object_ids), frozenset(ids), floor, shape, low, high, opening)

    def measure(self, sim):
        data = sim.data
        drawer_rot = np.asarray(data.body_xmat[self.body]).reshape(3, 3)
        rotation = drawer_rot.T @ np.asarray(data.body_xmat[self.object_body]).reshape(3, 3)
        translation = (data.body_xpos[self.object_body] - data.body_xpos[self.body]) @ drawer_rot
        vertices = self.shape.vertices @ rotation.T + translation
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        distance = approach_distance(vertices, self.low, self.high, self.opening_z)
        tolerance = CONTAINMENT_TOLERANCE if self.supported_boundary else 0.
        contained = bool(np.all(lo[:2] >= self.low[:2] - tolerance - EPS)
                         and np.all(hi <= self.high + tolerance + EPS)
                         and lo[2] >= self.low[2] - CONTACT_TOLERANCE)
        floor_contact, forbidden = False, False
        for i in range(data.ncon):
            contact = data.contact[i]
            a, b = int(contact.geom1), int(contact.geom2)
            other = b if a in self.object_geoms else a if b in self.object_geoms else -1
            if other not in self.cabinet_geoms:
                continue
            if other != self.floor:
                forbidden |= float(contact.dist) <= 0.
                continue
            point = (np.asarray(contact.pos) - data.body_xpos[self.body]) @ drawer_rot
            normal = np.asarray(contact.frame[:3]) @ drawer_rot
            is_top = (abs(normal[2]) >= .95 and abs(point[2] - self.low[2]) <= CONTACT_TOLERANCE
                      and abs(point[2] - lo[2]) <= CONTACT_TOLERANCE
                      and np.all(point[:2] >= self.low[:2]) and np.all(point[:2] <= self.high[:2]))
            # The object's original bottom, not whichever side is lowest now.
            # In particular an upside-down bowl resting on its rim is not placed.
            object_point = rotation.T @ (point - translation)
            is_bottom = abs(object_point[2] - self.shape.bottom_z) <= CONTACT_TOLERANCE
            floor_contact |= bool(is_top and is_bottom and -CONTACT_TOLERANCE <= float(contact.dist) <= CONTACT_TOLERANCE)
            forbidden |= bool(float(contact.dist) < -CONTACT_TOLERANCE or (float(contact.dist) <= 0 and not is_top))
        # Only floor solver tolerance can extend a contained shape below the box.
        fraction = 1. if contained else self.shape.fraction(rotation, translation, self.low, self.high)
        placed = contained and floor_contact
        support = {}
        if self.supported_boundary:
            # Like microwave placement, current finite-face geometry covers
            # restored-state contact oscillation without remembering past support.
            bottom = self.shape.vertices[np.isclose(
                self.shape.vertices[:, 2], self.shape.bottom_z, atol=EPS, rtol=0.)]
            points = bottom @ rotation.T + translation
            xy = np.maximum(np.maximum(self.low[:2] - points[:, :2],
                                       points[:, :2] - self.high[:2]), 0.)
            support_distance = float(np.min(np.sqrt(
                np.sum(xy ** 2, axis=1) + (points[:, 2] - self.low[2]) ** 2)))
            supported = floor_contact or support_distance <= CONTACT_TOLERANCE + EPS
            placed = contained and supported
            support = {'support_contact': float(supported), 'support_distance': support_distance,
                       'support_tolerance': CONTACT_TOLERANCE,
                       'containment_tolerance': tolerance}
        approach = math.exp(-distance / APPROACH_SUM_SCALE)
        # Cabinet collision is diagnostic only. Preserve the measured insertion
        # fraction and support-based completion regardless of this contact flag.
        insertion = fraction
        return {'approach_distance_sum': distance, 'approach_quality': approach,
                'inside_volume_fraction': fraction, 'insertion_quality': insertion,
                'contained': float(contained), 'floor_contact': float(floor_contact),
                'forbidden_collision': float(forbidden), 'placed': float(placed),
                'quality': .5 * approach + .25 * insertion + .25 * placed,
                'success': float(placed), **support}


@dataclass(frozen=True)
class MicrowaveFloorSupport:
    """Current mug-bottom contact with the finite upper face of the oven floor.

    The 1.5 mm geometric tolerance covers the asset's 1 mm collision margin
    and the small contact-boundary oscillation in restored expert states.
    It does not retain a previously observed contact.
    """

    floor_geom: int
    bottom_geoms: tuple[int, ...]
    tolerance: float = .0015

    @classmethod
    def bind(cls, env, goal):
        pred, target, *destination = goal
        if pred.lower() != "in":
            return None
        obj = env.get_object(target)
        if getattr(obj, "category_name", None) != "white_yellow_mug":
            return None
        state = env.object_states_dict[destination[0]]
        parent = env.get_object(getattr(state, "parent_name", destination[0]))
        if getattr(parent, "category_name", None) != "microwave":
            return None
        model = env.sim.model

        def ids(obj, suffixes):
            names = [[name for name in obj.contact_geoms if name.endswith(suffix)] for suffix in suffixes]
            if any(len(group) != 1 for group in names):
                raise ValueError("Missing microwave floor or mug bottom collision geometry")
            result = tuple(model.geom_name2id(group[0]) for group in names)
            import numpy as np
            if (min(result) < 0 or np.any(model.geom_type[list(result)] != 6)
                    or np.any(model.geom_bodyid[list(result)] != model.body_name2id(obj.root_body))):
                raise ValueError("Microwave support requires rigid box collision geometry")
            return result

        # The lower beveled ring and central flat pieces both support the mug.
        return cls(ids(parent, ("_g7",))[0], ids(obj, tuple(f"_g{i}" for i in range(23, 40))))

    def measure(self, sim):
        import numpy as np

        model, data = sim.model, sim.data
        ids = list(self.bottom_geoms)
        floor_pos = np.asarray(data.geom_xpos[self.floor_geom])
        floor_rot = np.asarray(data.geom_xmat[self.floor_geom]).reshape(3, 3)
        size = np.asarray(model.geom_size[self.floor_geom])
        signs = np.array([[(1 if i & (1 << j) else -1) for j in range(3)] for i in range(8)])
        corners = np.einsum("nkj,nij->nki", signs * np.asarray(model.geom_size)[ids, None, :],
                            np.asarray(data.geom_xmat)[ids].reshape(-1, 3, 3))
        points = (corners + np.asarray(data.geom_xpos)[ids, None, :] - floor_pos) @ floor_rot
        lowest = points[:, :, 2].min(axis=1)
        bottom = np.isclose(points[:, :, 2], lowest[:, None], atol=1e-8, rtol=0.)
        xy = np.maximum(np.abs(points[:, :, :2]) - size[:2], 0.)
        distances = np.sqrt(np.sum(xy * xy, axis=2) + (points[:, :, 2] - size[2]) ** 2)
        distance = float(np.min(np.where(bottom, distances, np.inf)))
        if not math.isfinite(distance):
            raise ValueError("Invalid microwave support geometry")
        native_contact = False
        for index in range(data.ncon):
            contact = data.contact[index]
            a, b = int(contact.geom1), int(contact.geom2)
            other = b if a == self.floor_geom else a if b == self.floor_geom else -1
            if other not in self.bottom_geoms:
                continue
            point = floor_rot.T @ (np.asarray(contact.pos) - floor_pos)
            normal = floor_rot.T @ np.asarray(contact.frame[:3])
            if (point[2] > 0. and abs(point[2] - size[2]) <= self.tolerance + max(0., -float(contact.dist)) / 2
                    and abs(normal[2]) >= .95):
                native_contact = True
                break
        return {"support_contact": float(native_contact or distance <= self.tolerance + 1e-12),
                "support_native_contact": float(native_contact),
                "support_distance": distance, "support_tolerance": self.tolerance}
