"""Book reach orientation and category definitions."""

import math

import numpy as np

from .geometry import closing_axis_alignment

BOOK_CATEGORIES = frozenset({"black_book", "yellow_book"})


def book_reach_orientation(sim, collision_ids, closing_axis):
    """Align the fingerpad line to the normal of the book's broad faces."""
    model = sim.model
    boxes = [index for index in collision_ids if model.geom_type[index] == 6]
    if len(boxes) != 1:
        raise ValueError("Black book reach requires one collision box")
    box = boxes[0]
    thickness_axis = int(np.argmin(model.geom_size[box]))
    normal = np.asarray(sim.data.geom_xmat[box]).reshape(3, 3)[:, thickness_axis]
    alignment, quality, aligned = closing_axis_alignment(closing_axis, normal)
    return {"reach_book_angle_deg": math.degrees(math.acos(alignment)),
            "reach_orientation_quality": quality, "reach_orientation_satisfied": float(aligned)}
