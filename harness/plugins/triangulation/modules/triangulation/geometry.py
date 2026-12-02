"""Triangulate a pair of undistorted LIBERO RGB pixels in robot base metres."""
import numpy as np

MIN_RAY_ANGLE_DEG = 2.0
MAX_REPROJECTION_ERROR_PX = 3.0
CAMERAS = ("main", "wrist")


class Rejected(ValueError):
    """A failed measurement with diagnostics but no usable base point."""

    def __init__(self, reason, message, **diagnostics):
        super().__init__(message)
        self.result = dict(valid=False, reason=reason, message=message, **diagnostics)


def camera_ray(name, camera, uv):
    width, height = camera["width"], camera["height"]
    if (len(uv) != 2 or any(type(value) is not int for value in uv)
            or not (0 <= uv[0] < width and 0 <= uv[1] < height)):
        raise Rejected("invalid_pixel", f"{name}: use integer [u,v] inside {width}x{height}")
    K = np.asarray(camera["K"], dtype=float)
    T = np.asarray(camera["T_base_from_optical"], dtype=float)
    if (K.shape != (3, 3) or T.shape != (4, 4)
            or not np.isfinite(K).all() or not np.isfinite(T).all()
            or K[0, 0] <= 0 or K[1, 1] <= 0 or abs(np.linalg.det(K)) < 1e-12
            or not np.allclose(K[2], [0, 0, 1], atol=1e-6)
            or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-5)):
        raise Rejected("invalid_calibration", f"{name}: invalid pinhole or camera pose")
    direction = T[:3, :3] @ np.linalg.solve(K, [*uv, 1.0])
    return K, T, direction / np.linalg.norm(direction)


def triangulate(cameras, main_uv, wrist_uv):
    pixels = (main_uv, wrist_uv)
    views = [camera_ray(name, cameras[name], uv) for name, uv in zip(CAMERAS, pixels)]
    (_, left, a), (_, right, b) = views
    # Use the acute angle between lines; opposite parallel rays are also degenerate.
    angle = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), abs(a @ b))))
    diagnostics = {"ray_angle_deg": angle}
    c1, c2 = left[:3, 3], right[:3, 3]
    distances, _, rank, _ = np.linalg.lstsq(np.column_stack((a, -b)), c2 - c1, rcond=None)
    if rank < 2 or np.array_equal(c1, c2):
        raise Rejected("insufficient_parallax", "Insufficient parallax: parallel rays or coincident camera centers",
                       reference_point_base_m=None, **diagnostics)
    point = (c1 + distances[0] * a + c2 + distances[1] * b) / 2
    if not np.isfinite(point).all():
        raise Rejected("nonfinite_solution", "Could not estimate a finite point", reference_point_base_m=None,
                       **diagnostics)
    xyz = point.tolist()
    if angle < MIN_RAY_ANGLE_DEG:
        raise Rejected("insufficient_parallax", f"Insufficient parallax: ray angle below {MIN_RAY_ANGLE_DEG:g} degrees",
                       reference_point_base_m=xyz, **diagnostics)
    errors = {}
    for name, (K, T, _), uv, distance in zip(CAMERAS, views, pixels, distances):
        optical = T[:3, :3].T @ (point - T[:3, 3])
        if distance <= 0 or optical[2] <= 0:
            raise Rejected("behind_camera", f"Correspondence is behind {name}", reference_point_base_m=xyz,
                           **diagnostics)
        pixel = K @ optical
        error = float(np.linalg.norm(pixel[:2] / pixel[2] - uv))
        if not np.isfinite(error):
            raise Rejected("nonfinite_solution", f"Cannot reproject into {name}", reference_point_base_m=xyz,
                           **diagnostics)
        errors[name] = error
    diagnostics.update(reprojection_errors_px=errors, max_reprojection_error_px=max(errors.values()))
    if max(errors.values()) > MAX_REPROJECTION_ERROR_PX:
        raise Rejected("inconsistent_reprojection", f"Max reprojection error exceeds {MAX_REPROJECTION_ERROR_PX:g} px",
                       reference_point_base_m=xyz, **diagnostics)
    return {"valid": True, "point_base_m": xyz, **diagnostics}
