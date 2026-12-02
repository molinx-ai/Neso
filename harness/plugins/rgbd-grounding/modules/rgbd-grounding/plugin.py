"""Read selected pixels from the latest sealed capture without changing robot feedback."""
import json
import secrets

from mcp import types
from robot_plugin_sdk import CapabilityPlugin

from .geometry import measure_pixel
from .preview import marked_previews


class Plugin(CapabilityPlugin):
    capability = {
        'version': '11.1.0', 'id': 'rgbd-grounding',
        'description': 'Optional depth at selected visible surface pixels.',
        'requires': ['observation.rgb.v1', 'observation.depth.v1', 'observation.calibration.v1',
                     'robot.state.v1'],
        'provides': ['geometry.surface-pixel.v1'], 'tools': ['measure_surface_points', 'confirm_surface_point'],
        'skills': ['skills/rgbd-grounding/SKILL.md'], 'native_presentation': False,
        'raw_native_receipts': True,
    }

    def __init__(self, context):
        super().__init__(context)
        self.calls = 0
        self.pending = None

    def tools(self):
        robodojo = self.context.task.get('environment') == 'robodojo'
        schema = {
            'type': 'object', 'additionalProperties': False, 'required': ['camera', 'pixel_uv'],
            'properties': {
                'camera': {'type': 'string', 'enum': ['head', 'left_wrist', 'right_wrist'] if robodojo else ['main', 'wrist']},
                'pixel_uv': {'type': 'array', 'items': {'type': 'integer'}, 'minItems': 2, 'maxItems': 2,
                             'description': 'One [u,v] in the original image of the selected camera.'},
            },
        }
        return [
            types.Tool(name='measure_surface_points', input_schema=schema,
                       description='Propose one pixel. Inspect the red ring in the full image and its automatic enlargement '
                       'before confirming for depth. Call again to replace a misplaced point.'),
            types.Tool(name='confirm_surface_point', input_schema={
                'type': 'object', 'additionalProperties': False, 'required': ['point_id'],
                'properties': {'point_id': {'type': 'string', 'minLength': 1}}},
                description='After inspecting the marked preview, confirm its point_id to read point_base_m [X,Y,Z] in metres from the '
                + ('shared scene origin' if robodojo else 'robot base') + ' and optical depth.'),
        ]

    def call(self, name, arguments):
        if name not in self.capability['tools']:
            raise ValueError('Unknown RGB-D tool')
        confirming = name == 'confirm_surface_point'
        if confirming:
            if not self.pending or arguments.get('point_id') != self.pending[0]:
                raise ValueError('Choose and inspect a current point first')
            _, capture_id, camera, u, v = self.pending
        else:
            camera = arguments['camera']
        current = self.context.rgb.require_current(camera=camera)
        if confirming and capture_id != current.observation_id:
            raise ValueError('The marked view has changed; select a point on the new image')
        result = {'camera': camera}
        if camera in ('head', 'left_wrist', 'right_wrist'):
            result['frame'] = 'scene'
        blocks = []
        if confirming:
            meta = self.context.native_observation().meta
            cal = meta['neso/rgbd']
            if cal.get('status') != 'available' or cal.get('observation_id') != current.observation_id:
                raise ValueError('Depth unavailable for this observation')
            packet = meta['neso/rawObservation']['images'][camera + '_depth']
            point = measure_pixel(packet, cal['cameras'][camera], u, v)
            result['measurements'] = [point]
            self.pending = None
        else:
            if set(arguments) != {'camera', 'pixel_uv'}:
                raise ValueError('Supply the camera and one pixel_uv in its original image')
            pixel = arguments['pixel_uv']
            if not isinstance(pixel, list) or len(pixel) != 2 or any(type(value) is not int for value in pixel):
                raise ValueError('Each pixel must be an integer [u,v] pair')
            u, v = pixel
            width, height = current.dimensions[camera]
            if not (0 <= u < width and 0 <= v < height):
                raise ValueError('Pixel outside raw image')
            blocks.extend(marked_previews(current.rgb[camera], u, v))
            point_id = secrets.token_hex(8)
            self.pending = (point_id, current.observation_id, camera, u, v)
            result.update(point_id=point_id, raw_pixel_uv=[u, v], status='awaiting_confirmation')
        self.calls += 1
        return types.CallToolResult(content=[
            types.TextContent(type='text', text=json.dumps(result, separators=(',', ':'), allow_nan=False)),
            *blocks,
        ])

    def report(self):
        return {'local_calls': self.calls}
