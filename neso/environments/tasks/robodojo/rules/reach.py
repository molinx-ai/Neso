"""Reset-relative approach quality and distance to native object meshes."""

import math
import numpy as np
from scipy.spatial.transform import Rotation

from .utils import array, number

REACH_TOLERANCE = .015
DOWN_TOLERANCE = math.radians(15.)


def reach_quality(distance, initial_distance, down_angle, *, orientation_required=True,
                  tolerance=REACH_TOLERANCE):
    """Same-arm proximity and TCP +X alignment with scene -Z.

    Like LIBERO, reset distance is zero and the near tolerance is full. A
    reset already near the object retains its completed-distance semantics.
    Sideways/upward tools receive no orientation bonus; yaw is unrestricted.
    """
    for key, value in (("distance", distance), ("initial_distance", initial_distance)):
        number({key: value}, key, 0., 1e6)
    number({"angle": down_angle}, "angle", 0., math.pi)
    number({"tolerance": tolerance}, "tolerance", 0., 1e6)
    scale = initial_distance - tolerance
    if scale <= 0.:
        scale = .06
    near = max(0., 1. - max(0., distance - tolerance) / scale)
    if not orientation_required:
        return near
    down = float(np.clip(math.cos(down_angle) / math.cos(DOWN_TOLERANCE), 0., 1.))
    return near * (.7 + .3 * down)


def surface_distance(local_points, object_pose, finger_positions):
    """Nearest native mesh vertex distance, used only for approach shaping."""
    position, quaternion = object_pose[:3], object_pose[3:]
    points = Rotation.from_quat(quaternion, scalar_first=True).inv().apply(
        array(finger_positions) - position,
    )
    return min(float(np.min(np.linalg.norm(local_points - p, axis=1))) for p in points)
