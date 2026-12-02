"""Collision geometry used by LIBERO reach targets."""

import math

import numpy as np

from .utils import _number, _vector


REACH_ANGLE_TOLERANCE_DEG = 15.


def closing_axis_alignment(closing_axis, plane_normal, *, tolerance_deg=REACH_ANGLE_TOLERANCE_DEG):
    """Return the unsigned cosine, rotation score, and alignment predicate."""
    tolerance = _number(tolerance_deg, "reach angle tolerance")
    axis = np.asarray(_vector(closing_axis, 3))
    norm = float(np.linalg.norm(axis))
    if not math.isfinite(norm) or norm <= 1e-12 or not 0. <= tolerance < 90.:
        raise ValueError("Reach alignment requires a nonzero closing axis and tolerance in [0, 90)")
    alignment = min(1., abs(float((axis / norm) @ plane_normal)))
    threshold = math.cos(math.radians(tolerance))
    aligned = alignment >= threshold - 1e-12
    return alignment, 1. if aligned else (alignment / threshold) ** 2, aligned


def collision_ids(model, names):
    ids = np.array([model.geom_name2id(name) for name in names], dtype=int)
    if not len(ids) or np.any(ids < 0):
        raise ValueError("Missing collision geometry for LIBERO reach")
    return ids


def local_boxes(sim, body, names):
    model, data = sim.model, sim.data
    ids = collision_ids(model, names)
    if (np.any(model.geom_type[ids] != 6)
            or np.any(model.geom_bodyid[ids] != model.body_name2id(body))):
        raise ValueError("LIBERO reach requires rigid collision boxes on the target body")
    origin = np.asarray(data.get_body_xpos(body))
    rotation = np.asarray(data.get_body_xmat(body)).reshape(3, 3)
    return ((np.asarray(data.geom_xpos)[ids] - origin) @ rotation,
            rotation.T @ np.asarray(data.geom_xmat)[ids].reshape(-1, 3, 3),
            np.asarray(model.geom_size)[ids])


def vertical_bounds(sim, ids):
    """World Z extrema of the current collision shapes."""
    model, data = sim.model, sim.data
    centers = np.asarray(data.geom_xpos)[ids, 2]
    axes = np.asarray(data.geom_xmat)[ids].reshape(-1, 3, 3)[:, 2, :]
    sizes = np.asarray(model.geom_size)[ids]
    kinds = np.asarray(model.geom_type)[ids]
    extent = np.sum(np.abs(axes) * sizes, axis=1)  # boxes
    low, high = centers - extent, centers + extent
    for i in np.flatnonzero(kinds != 6):
        radius, half_length = sizes[i, :2]
        axis = axes[i]
        kind = kinds[i]
        if kind == 2:  # sphere
            extent = radius
        elif kind == 3:  # capsule
            extent = radius + abs(axis[2]) * half_length
        elif kind == 4:  # ellipsoid
            extent = np.linalg.norm(axis * sizes[i])
        elif kind == 5:  # cylinder
            extent = np.linalg.norm(axis[:2]) * radius + abs(axis[2]) * half_length
        elif kind == 7:  # compiled mesh vertices are in the geom frame
            mesh = model.geom_dataid[ids[i]]
            start = model.mesh_vertadr[mesh]
            stop = start + model.mesh_vertnum[mesh]
            z = centers[i] + np.asarray(model.mesh_vert)[start:stop] @ axis
            low[i], high[i] = z.min(), z.max()
            continue
        else:
            raise ValueError(f"Unsupported LIBERO reach collision shape: {kind}")
        low[i], high[i] = centers[i] - extent, centers[i] + extent
    return float(low.min()), float(high.max())


def box_centroid(centers, sizes):
    """Weight the collision-box centers by their volumes."""
    return np.average(centers, axis=0, weights=np.prod(sizes, axis=1))


def box_distances(point, centers, rotations, sizes):
    local = np.einsum("ni,nij->nj", point - centers, rotations)
    return np.linalg.norm(np.maximum(np.abs(local) - sizes, 0.), axis=1)


def fit_circle(points):
    """Fit a circle to planar edge samples."""
    xy = np.asarray(points)
    offset = xy.mean(axis=0)
    xy = xy - offset
    design = np.column_stack((2 * xy, np.ones(len(xy))))
    solution, _, rank, _ = np.linalg.lstsq(design, np.sum(xy * xy, axis=1), rcond=None)
    center = solution[:2]
    radius_sq = float(solution[2] + center @ center)
    if rank != 3 or not np.isfinite(radius_sq) or radius_sq <= 0:
        raise ValueError("Degenerate LIBERO reach circle")
    return offset + center, float(np.sqrt(radius_sq))
