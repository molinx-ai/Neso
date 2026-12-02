"""Private, object-specific reach geometry for the four reviewed tasks.

These targets are reward facts, not model observations or grasp certificates.
Coordinates use measured rigid poses; no policy action or image processing runs
here. Other RoboDojo tasks retain their existing approach metric.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .utils import array

TARGET_TASKS = frozenset(("organize_table", "put_bottles_into_dustbin", "stack_bowls", "pack_objects_into_box"))
CENTER_CATEGORIES = frozenset(("mouse", "alarm", "garage", "bottle", "car", "electric_toothbrush", "shoe"))
# User-requested exact match: do not add an epsilon or hidden tolerance.
TARGET_REACH_TOLERANCE = 0.


def transform(points, pose):
    return Rotation.from_quat(pose[3:], scalar_first=True).apply(points) + pose[:3]


@dataclass
class ReachTarget:
    kind: str
    points: np.ndarray
    details: dict

    def measure(self, tcp_position):
        p = array(tcp_position, (3,))
        if self.kind == "bowl_wall_ring":
            a, b = self.points[:, 0], self.points[:, 1]
            edges = b-a
            fraction = np.clip(np.sum((p-a)*edges, axis=1) /
                               np.maximum(np.sum(edges*edges, axis=1), 1e-30), 0., 1.)
            points = a + fraction[:, None]*edges
        else:
            points = self.points.reshape(1, 3)
        distances = np.linalg.norm(points-p, axis=1)
        i = int(np.argmin(distances))
        return float(distances[i]), dict(self.details, kind=self.kind,
                                         nearest_point_scene_m=points[i].tolist())


def horizontal_section(vertices, triangles, z):
    """Exact triangle/plane line segments, including inner/outer bowl walls."""
    faces = vertices[np.asarray(triangles, dtype=int)]
    values = faces[:, :, 2]-z
    faces = faces[(values.min(axis=1) <= 1e-9) & (values.max(axis=1) >= -1e-9)]
    segments = []
    for face in faces:
        hits = []
        for a, b in zip(face, np.roll(face, -1, axis=0)):
            da, db = a[2]-z, b[2]-z
            if abs(da) <= 1e-9:
                hits.append(a)
            if da*db < 0.:
                hits.append(a + da/(da-db)*(b-a))
        if len(hits) < 2:
            continue
        hits = np.unique(np.round(hits, 12), axis=0)
        if len(hits) == 2 and np.linalg.norm(hits[1]-hits[0]) > 1e-10:
            segments.append(hits)
        elif len(hits) == 3:  # A triangle lies in the section plane.
            segments.extend(np.stack((hits, np.roll(hits, -1, axis=0)), axis=1))
    if not segments:
        raise ValueError("Bowl wall has no section at the requested reach height")
    return np.asarray(segments, dtype=float)


def outer_ray_hit(vertices, triangles, origin, direction):
    """Outermost true triangle surface along a ray through the side centre."""
    faces = vertices[np.asarray(triangles, dtype=int)]
    a, e1, e2 = faces[:, 0], faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0]
    h = np.cross(np.broadcast_to(direction, e2.shape), e2)
    determinant = np.sum(e1*h, axis=1)
    keep = np.abs(determinant) > 1e-12
    a, e1, e2, h, determinant = (x[keep] for x in (a, e1, e2, h, determinant))
    s = origin-a
    u = np.sum(s*h, axis=1)/determinant
    q = np.cross(s, e1)
    v = np.sum(q*direction, axis=1)/determinant
    t = np.sum(e2*q, axis=1)/determinant
    hits = t[(u >= -1e-8) & (v >= -1e-8) & (u+v <= 1.+1e-8) & (t >= 0.)]
    if not len(hits):
        raise ValueError("Keyboard central side ray does not intersect its actual surface")
    return origin+float(hits.max())*direction


@dataclass
class TargetGeometry:
    category: str
    vertices: np.ndarray
    triangles: np.ndarray
    palm_depth: float
    com_local: np.ndarray | None = None
    ring: np.ndarray | None = None
    push_goal_xy: np.ndarray | None = None
    initial_push_direction: np.ndarray | None = None

    def target(self, object_pose):
        pose = array(object_pose, (7,))
        if self.category == "hammer":
            p = transform(self.com_local.reshape(1, 3), pose)[0]
            return ReachTarget("physics_center_of_mass", p,
                               dict(com_body_m=self.com_local.tolist()))
        if self.category == "bowl":
            segments = transform(self.ring.reshape(-1, 3), pose).reshape(-1, 2, 3)
            lo, hi = self.vertices[:, 2].min(), self.vertices[:, 2].max()
            return ReachTarget("bowl_wall_ring", segments,
                               dict(depth_below_rim_m=min(.03, float(hi-lo)/2),
                                    section_body_z_m=float(self.ring[0, 0, 2])))
        world = transform(self.vertices, pose)
        lo, hi = world.min(axis=0), world.max(axis=0)
        center = (lo+hi)/2.
        if self.category == "keyboard":
            local_center = (self.vertices.min(axis=0)+self.vertices.max(axis=0))/2.
            body_center = transform(local_center[None], pose)[0]
            direction = np.r_[self.push_goal_xy-body_center[:2], 0.]
            if np.linalg.norm(direction) < 1e-6:
                direction = self.initial_push_direction.copy()
            direction /= np.linalg.norm(direction)
            # Select the side that faces most directly away from the push,
            # then its actual surface centre. An oblique centre-to-goal ray
            # would drift towards an edge instead of selecting a face centre.
            local_away = Rotation.from_quat(pose[3:], scalar_first=True).inv().apply(-direction)
            axis = int(np.argmax(np.abs(local_away[:2])))
            normal = np.zeros(3)
            normal[axis] = 1. if local_away[axis] >= 0. else -1.
            local_point = outer_ray_hit(self.vertices, self.triangles, local_center, normal)
            p = transform(local_point[None], pose)[0]
            return ReachTarget("keyboard_opposite_push_surface", p,
                               dict(push_direction_scene=direction.tolist(), side_normal_body=normal.tolist()))
        if self.category not in CENTER_CATEGORIES:
            raise ValueError(f"No reviewed reach target for category: {self.category}")
        height = float(hi[2]-lo[2])
        depth = min(height/2., self.palm_depth)
        center[2] = hi[2]-depth
        return ReachTarget("center_xy_below_top", center,
                           dict(height_m=height, top_scene_z_m=float(hi[2]),
                                depth_below_top_m=depth, tcp_to_palm_depth_m=self.palm_depth))


def visual_mesh_geometry(obj, initial_pose, env_origin):
    """Merge all visual submeshes, including scale and child transforms."""
    from pxr import Usd, UsdGeom

    prim = obj.stage.GetPrimAtPath(obj.usd_prim_path)
    meshes = [p for p in Usd.PrimRange(prim)
              if p.IsA(UsdGeom.Mesh) and "visual" in str(p.GetPath()).lower()]
    if not meshes:
        raise ValueError(f"Missing visual geometry for reach: {obj.usd_prim_path}")
    cache = UsdGeom.XformCache()
    parts, faces, offset = [], [], 0
    inverse = Rotation.from_quat(initial_pose[3:], scalar_first=True).inv()
    for p in meshes:
        mesh = UsdGeom.Mesh(p)
        points = array(mesh.GetPointsAttr().Get())
        matrix = np.asarray(cache.GetLocalToWorldTransform(p))
        world = points @ matrix[:3, :3] + matrix[3, :3]
        parts.append(inverse.apply(world-env_origin-initial_pose[:3]))
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
        starts = np.cumsum(counts)-counts
        for corner in range(1, int(counts.max())-1):
            selected = starts[counts >= corner+2]
            faces.append(np.stack((indices[selected], indices[selected+corner],
                                   indices[selected+corner+1]), axis=1)+offset)
        offset += len(points)
    return np.concatenate(parts), np.concatenate(faces)


def _stl_points(data):
    count = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else -1
    if 84+50*count == len(data):
        dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
        return np.frombuffer(data, dtype=dtype, offset=84)["vertices"].astype(float).reshape(-1, 3)
    return np.asarray([list(map(float, line.split()[1:])) for line in data.decode("ascii").splitlines()
                       if line.strip().startswith("vertex ")], dtype=float)


@lru_cache(maxsize=4)
def tcp_to_palm_depth(urdf_path, tcp_x):
    """Axial clearance to the front of the actual link6 palm collision mesh."""
    path = Path(urdf_path)
    root = ET.fromstring(path.read_bytes())
    link = next(link for link in root.findall("link") if link.get("name") == "link6")
    parts = []
    for collider in link.findall("collision"):
        mesh = collider.find("geometry/mesh")
        if mesh is None:
            raise ValueError("Expected X5 palm collision mesh")
        points = _stl_points((path.parent/mesh.get("filename")).resolve().read_bytes())
        points *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        origin = collider.find("origin")
        if origin is not None:
            r = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" "))
            points = r.apply(points)+np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        parts.append(points)
    depth = float(tcp_x-np.concatenate(parts)[:, 0].max())
    if not 0. < depth < .2:
        raise ValueError("Invalid measured X5 TCP-to-palm depth")
    return depth


def keyboard_goal_xy(runtime):
    goals = list(runtime.special.options["keyboard"].values())
    if len(goals) != 1:
        raise ValueError("Expected one native keyboard pushing destination")
    for name, args in goals[0].checks:
        if name == "is_A_bbox_cover_rect_region":
            if args.get("rect_points") is not None:
                xy = array(args["rect_points"])[:, :2]
                return (xy.min(axis=0)+xy.max(axis=0))/2.
            x0, y0, x1, y1 = args["rect_bounds"]
            return np.array([(x0+x1)/2., (y0+y1)/2.])
    raise ValueError("Missing native keyboard destination rectangle")


def prepare_reach_targets(runtime):
    if runtime.name not in TARGET_TASKS:
        return {}
    from ....backends.robodojo import X5_TCP_OFFSET

    depths = [tcp_to_palm_depth(str(Path(r.urdf_path).resolve()), X5_TCP_OFFSET[0])
              for r in runtime.robots.values()]
    if not np.allclose(depths, depths[0], atol=1e-7, rtol=0):
        raise ValueError("Reviewed reach geometry requires matching left/right X5 palms")
    origin = array(runtime.env.sim.scene.env_origins[runtime.env_index], (3,))
    targets = {}
    for label, obj in runtime.objects.items():
        vertices, triangles = visual_mesh_geometry(obj, runtime.initial[label], origin)
        category = obj.category_name
        spec = TargetGeometry(category, vertices, triangles, depths[0])
        if category == "hammer":
            # PhysX COM is a body-local offset in metres, already reflecting
            # the simulated collider mass distribution. Never substitute a
            # mesh centroid, AABB midpoint or a default zero on read failure.
            spec.com_local = array(obj.get_com()[0]).reshape(3)
        elif category == "bowl":
            low, high = float(vertices[:, 2].min()), float(vertices[:, 2].max())
            spec.ring = horizontal_section(vertices, triangles, high-min(.03, (high-low)/2.))
        elif category == "keyboard":
            spec.push_goal_xy = keyboard_goal_xy(runtime)
            world = transform(vertices, runtime.initial[label])
            center = (world.min(axis=0)+world.max(axis=0))/2.
            direction = np.r_[spec.push_goal_xy-center[:2], 0.]
            if np.linalg.norm(direction) < 1e-6:
                raise ValueError("No native initial keyboard pushing direction")
            spec.initial_push_direction = direction/np.linalg.norm(direction)
        elif category not in CENTER_CATEGORIES:
            raise ValueError(f"Unaudited reach category in reviewed task: {category}")
        spec.target(runtime.initial[label])  # Fail early on missing target geometry.
        targets[label] = spec
    return targets
