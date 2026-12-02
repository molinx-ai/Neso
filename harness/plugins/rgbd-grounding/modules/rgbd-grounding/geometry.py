"""Read a calibrated depth pixel from the selected camera."""
import base64
import io

import numpy as np


def measure_pixel(packet, camera_info, u, v):
    width, height = camera_info['width'], camera_info['height']
    if not (0 <= u < width and 0 <= v < height):
        raise ValueError('Pixel outside raw image; use [u,v], top-left origin, u right/v down')
    if (packet.get('mimeType') != 'application/x-npy' or packet.get('unit') != 'm'
            or packet.get('depth_definition') != 'optical_axis'):
        raise ValueError('Measurement requires original optical-axis metric depth')
    depth = np.load(io.BytesIO(base64.b64decode(packet['data'], validate=True)), allow_pickle=False)
    if depth.dtype != np.float32 or depth.shape != (height, width):
        raise ValueError('Depth does not match this camera calibration')

    z = float(depth[v, u])
    if not np.isfinite(z) or not .015 < z < 2.:
        return {'pixel_uv': [u, v], 'status': 'unknown',
                'reason': 'Depth outside reliable (0.015,2)m range'}

    intrinsics = np.asarray(camera_info['K'])
    transform = np.asarray(camera_info['T_base_from_optical'])
    optical_xyz = np.linalg.solve(intrinsics, [u, v, 1.]) * z
    base_point = transform @ np.r_[optical_xyz, 1.]
    if not np.isfinite(base_point).all():
        raise ValueError('Invalid calibrated point')
    return {'pixel_uv': [u, v], 'status': 'measured',
            'point_base_m': [round(float(value), 4) for value in base_point[:3]],
            'optical_depth_m': round(z, 4)}
