"""Adapt historical triangulation to the shared capture; never dispatch actions."""
import base64
from copy import deepcopy

from robot_plugin_sdk import CapabilityPlugin
from .measurement import CAMERAS, TOOL, ViewAttempts, measure, measurement, text_block


class Plugin(CapabilityPlugin):
    capability = {'requires': ['observation.rgb.v1', 'observation.calibration.v1'],
 'provides': ['geometry.triangulated-point.v1'],
 'tools': ['triangulate_point'],
 'skills': ['skills/triangulation/SKILL.md'],
 'native_presentation': True,
 'validates_arguments': True,
 'coordinate_contract': {'main_uv_wrist_uv': 'integer original-image pixels [u,v], '
                                             '0 <= u < width, 0 <= v < height, u right/v down',
                          'point_base_m': 'public action frame, metres (LIBERO base; RoboDojo scene)'},
 'id': 'triangulation',
 'version': '2.2.0',
 'description': 'Triangulate corresponding pixels in two synchronized '
                'RGB views.'}

    def __init__(self, context):
        super().__init__(context)
        if context.options:
            raise ValueError('Triangulation preserves historical settings; no module options')
        self.capture = None
        self.history = ViewAttempts()
        self.wrist_histories = {name: ViewAttempts() for name in ('left_wrist', 'right_wrist')}
        self.calls = 0

    def tools(self):
        tool = TOOL.model_copy(deep=True)
        if self.context.task.get('environment') == 'robodojo':
            tool.input_schema['properties']['wrist_camera'] = {
                'type': 'string', 'enum': ['left_wrist', 'right_wrist'],
                'description': 'RoboDojo only: required in both stages. main_uv uses head; wrist_uv uses this wrist camera.'}
        return [tool]

    def invalidate(self, *, uncertain=False):
        self.capture = None
        if hasattr(self.history, 'pending'):
            self.history.pending = None
        for history in self.wrist_histories.values():
            history.pending = None
        # A fresh ID alone does not establish a new camera view. bind() resets
        # attempt counters only when the actual images or calibration change.

    def observe(self):
        self.invalidate()
        snapshot = self.context.rgb.require_current()
        native = self.context.native_observation()
        meta = native.meta or {}
        calibration = meta.get('neso/stereo', meta.get('neso/rgbd', {}))
        if calibration.get('status') != 'available' or calibration.get('observation_id') != snapshot.observation_id:
            raise ValueError('Current RGB pair has no capture-bound camera calibration')
        names = ('head', 'left_wrist', 'right_wrist') if calibration.get('frame') == 'scene' else CAMERAS
        images = {name: {'mimeType': 'image/png', 'data': base64.b64encode(snapshot.rgb[name]).decode()}
                  for name in names}
        self.capture = {'observation_id': snapshot.observation_id,
                        'cameras': deepcopy(calibration['cameras']), 'images': images}
        if names == CAMERAS:
            self.history.bind(self.capture['cameras'], images)
        else:
            for wrist, history in self.wrist_histories.items():
                pair = self._wrist_pair(wrist)
                history.bind(pair['cameras'], pair['images'])

    def _wrist_pair(self, wrist):
        return {'observation_id': self.capture['observation_id'],
                **{key: {alias: self.capture[key][name] for alias, name in (('main', 'head'), ('wrist', wrist))}
                   for key in ('cameras', 'images')}}

    def present_native(self, name, arguments, result, *, request_id):
        # Preserve the historical camera labels and repeated-view reminder.
        # Only the original RGB blocks are labeled; overlays stay in local tool returns.
        raw = (result.meta or {}).get('neso/rawObservation')
        if raw is not None and not result.is_error:
            names = iter(key for key, image in raw['images'].items() if image['mimeType'] == 'image/png')
            content = []
            for block in result.content:
                if block.type == 'image' and (camera := next(names, None)) is not None:
                    content.append(text_block(f'Camera: {camera}'))
                content.append(block)
            if self.capture and self.history.attempts:
                content.append(text_block(f'Same RGB views and calibration as the previous measurement '
                                          f'({self.history.attempts} attempts). This is not an independent check.'))
            result = result.model_copy(update={'content': content})
        return result.model_copy(update={'meta': None})

    def call(self, name, arguments):
        if name != TOOL.name:
            raise ValueError('Unknown triangulation tool')
        current = self.context.rgb.current
        if current is None or (self.capture and self.capture['observation_id'] != current.observation_id):
            self.invalidate()
        self.calls += 1
        if self.capture and 'head' in self.capture['cameras']:
            wrist = arguments.get('wrist_camera') if isinstance(arguments, dict) else None
            if not isinstance(wrist, str) or wrist not in self.wrist_histories:
                if isinstance(arguments, dict) and arguments.get('mode') == 'guide':
                    for history in self.wrist_histories.values():
                        history.pending = None
                return measurement({'valid': False, 'reason': 'invalid_arguments',
                                    'message': 'For RoboDojo specify wrist_camera=left_wrist or right_wrist in both stages.'})
            args = {key: value for key, value in arguments.items() if key != 'wrist_camera'}
            result = measure(self._wrist_pair(wrist), args, self.wrist_histories[wrist])
            return result.model_copy(update={'content': [*result.content, text_block(
                f'Camera pair: main=head; wrist={wrist}. point_base_m uses the shared scene frame, '
                'in metres, exactly as eef_position and move_to.')]})
        return measure(self.capture, arguments, self.history)

    def report(self):
        return {'local_calls': self.calls,
                'current_observation_id': self.capture['observation_id'] if self.capture else None}
