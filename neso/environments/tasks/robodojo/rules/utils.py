"""Validated scalar, pose and array helpers for physical feedback and replay."""

from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation


def array(value, shape=None):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all() or (shape is not None and result.shape != shape):
        raise ValueError("Missing, nonfinite or malformed RoboDojo feedback")
    return result


def rotation(q):
    q = array(q, (4,))
    if np.linalg.norm(q) < 1e-8:
        raise ValueError("Zero quaternion")
    return Rotation.from_quat(q, scalar_first=True)


def angle(a, b):
    return float((rotation(a).inv() * rotation(b)).magnitude())


def number(facts, key, low=0., high=1.):
    value = facts.get(key)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not low <= value <= high):
        raise ValueError(f"Missing or invalid measured fact: {key}")
    return float(value)


def flag(facts, key):
    value = facts.get(key)
    if type(value) is not bool:
        raise ValueError(f"Missing or invalid physical predicate: {key}")
    return value


def pose(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (7,) or not np.isfinite(a).all():
        raise ValueError("Measured pose must be finite xyz+wxyz")
    if abs(np.linalg.norm(a[3:]) - 1.) > .01:
        raise ValueError("Measured quaternion must be normalized")
    return a


def scalar(value, index):
    return float(value[index] if isinstance(value, (list, tuple)) else value)


def interval_error(value, low, high):
    return max(0., low-value, value-high)
