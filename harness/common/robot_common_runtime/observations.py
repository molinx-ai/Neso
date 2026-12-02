"""One observation identity, immutable RGB views, and private native copies."""
import base64
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import io
import json
from types import MappingProxyType
import uuid
from PIL import Image

RAW_KEY='neso/rawObservation'
CAPTURE_KEY='neso/rgbd'
STEREO_KEY='neso/stereo'


def validate_base_capture(packet, digest, dimensions):
    """Bind RGB pixels to calibration in the current public base frame."""
    import numpy as np

    frame = packet.get('frame', 'base')
    if frame not in ('base', 'scene'):
        raise ValueError('Geometry must use the public robot coordinate frame')
    if packet.get('observation_sha256') != digest:
        raise ValueError('Calibration is not bound to this observation')
    if not isinstance(packet.get('observation_id'), str) or not packet['observation_id']:
        raise ValueError('Missing capture observation_id')
    names = ('head', 'left_wrist', 'right_wrist') if frame == 'scene' else ('main', 'wrist')
    for name in names:
        camera = packet['cameras'][name]
        if (camera['width'], camera['height']) != dimensions[name]:
            raise ValueError('Calibration/RGB dimensions differ')
        if 'T_world_from_optical' in camera:
            raise ValueError('World-frame calibration is incompatible with the public base frame')
        K = np.asarray(camera['K'], dtype=float)
        T = np.asarray(camera['T_base_from_optical'], dtype=float)
        if (K.shape != (3, 3) or T.shape != (4, 4)
                or not np.isfinite(K).all() or not np.isfinite(T).all()
                or abs(np.linalg.det(K)) < 1e-12
                or not np.allclose(T[3], [0, 0, 0, 1], rtol=0, atol=1e-7)
                or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), rtol=0, atol=1e-6)
                or not np.isclose(np.linalg.det(T[:3, :3]), 1, rtol=0, atol=1e-6)):
            raise ValueError('Invalid base-frame camera calibration')


@dataclass(frozen=True)
class RGBSnapshot:
    episode_id: str
    observation_id: str
    sequence: int
    rgb: object
    dimensions: object

    def size(self,camera):return self.dimensions[camera]
    def as_packet(self):
        return {'schema':'neso-rgb-snapshot-v1','available':True,'episode_id':self.episode_id,
                'observation_id':self.observation_id,'sequence':self.sequence,
                'images':{camera:{'mimeType':'image/png','data':base64.b64encode(png).decode()}
                          for camera,png in self.rgb.items()}}


class RGBView:
    """No raw packet, depth, calibration or robot state is exposed by this view."""
    __slots__=('__owner',)
    def __init__(self,owner):self.__owner=owner
    @property
    def current(self):return self.__owner.current
    @property
    def history(self):return tuple(self.__owner.history)
    def require_current(self,observation_id=None,camera=None):
        value=self.current
        if value is None:raise ValueError('Call get_observation first; no current RGB capture')
        if observation_id is not None and observation_id!=value.observation_id:
            raise ValueError('Stale observation_id; use the current capture')
        if camera is not None and camera not in value.rgb:raise ValueError('Camera not present in this capture')
        return value


class Observations:
    def __init__(self,session_id,history=64):
        self.session_id=session_id
        self.current=None
        self.history=deque(maxlen=history)
        self._digests={}
        self._native=None
        self.sequence=0
        self.calibration_error=None
        self.rgb_view=RGBView(self)

    def invalidate(self):
        self.current=None;self._native=None

    def native_copy(self):
        if self.current is None or self._native is None:raise ValueError('No current native observation')
        return self._native.model_copy(deep=True)

    def declared_native_copy(self,requires,result=None):
        """Expose only the native inputs declared by this capability."""
        value = result if result is not None else self.native_copy()
        meta={}
        raw=deepcopy((value.meta or {}).get(RAW_KEY))
        if isinstance(raw,dict):
            if 'robot.state.v1' not in requires:raw.pop('state',None)
            if 'observation.depth.v1' not in requires:
                raw['images']={k:v for k,v in raw.get('images',{}).items() if v.get('mimeType')=='image/png'}
            meta[RAW_KEY]=raw
        calibration = (value.meta or {}).get(CAPTURE_KEY)
        if isinstance(calibration, dict) and 'observation.calibration.v1' in requires:
            meta[CAPTURE_KEY] = {key: deepcopy(calibration[key]) for key in
                                 ('schema', 'status', 'observation_id', 'cameras', 'pixel_convention', 'reason', 'frame')
                                 if key in calibration}
        if 'observation.calibration.v1' in requires and isinstance((value.meta or {}).get(STEREO_KEY), dict):
            stereo=deepcopy(value.meta[STEREO_KEY])
            stereo.pop('observation_sha256', None)
            meta[STEREO_KEY]=stereo
        return value.model_copy(update={'meta':meta,'content':[],'structured_content':None})

    def ingest(self,result):
        raw=(result.meta or {}).get(RAW_KEY)
        if not isinstance(raw,dict):return None
        images=raw.get('images',{})
        rgb={};sizes={}
        for camera,packet in images.items():
            if not isinstance(packet,dict) or packet.get('mimeType')!='image/png':continue
            encoded=packet.get('data')
            if not isinstance(encoded,str) or len(encoded)>24*1024*1024:raise ValueError('Invalid bounded RGB packet')
            png=base64.b64decode(encoded,validate=True)
            with Image.open(io.BytesIO(png)) as image:
                if image.format!='PNG' or max(image.size)>4096:raise ValueError('Invalid RGB image')
                sizes[camera]=image.size;image.verify()
            rgb[camera]=png
        if not rgb:raise ValueError('Observation carries no RGB image')
        calibration=(result.meta or {}).get(CAPTURE_KEY,{})
        canonical=json.dumps({k:raw[k] for k in ('state','images')},sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        digest=hashlib.sha256(canonical).hexdigest()
        bound = False
        self.calibration_error=None
        if calibration.get('schema') == 'neso-rgbd-v1' and calibration.get('status') == 'available':
            try:
                validate_base_capture(calibration, digest, sizes)
                bound = True
            except (KeyError, TypeError, ValueError) as exc:
                self.calibration_error = str(exc)
        stereo=(result.meta or {}).get(STEREO_KEY,{})
        stereo_bound=False
        if stereo.get('status') == 'available':
            try:
                if stereo.get('schema') != 'neso-stereo-v2':
                    raise ValueError('Stereo requires capture-bound base-frame v2 calibration')
                validate_base_capture(stereo, digest, sizes)
                stereo_bound=True
            except (KeyError, TypeError, ValueError) as exc:
                self.calibration_error=str(exc)
        if bound and stereo_bound and (calibration.get('observation_id')!=stereo.get('observation_id')
                                       or calibration.get('cameras')!=stereo.get('cameras')):
            raise ValueError('RGBD and stereo must describe the same capture')
        oid=calibration.get('observation_id') if bound else 'rgb-'+uuid.uuid4().hex
        if stereo_bound:oid=stereo.get('observation_id')
        if not isinstance(oid,str) or not oid:raise ValueError('Invalid capture observation_id')
        if oid in self._digests and self._digests[oid]!=digest:raise ValueError('Upstream reused an observation ID for different pixels/state')
        self.sequence+=1
        snapshot=RGBSnapshot(self.session_id,oid,self.sequence,MappingProxyType(rgb),MappingProxyType(sizes))
        self.history.append(snapshot)
        self._digests={x.observation_id:self._digests.get(x.observation_id,digest) for x in self.history}
        self._digests[oid]=digest
        self.current=snapshot
        self._native=result.model_copy(deep=True)
        # Never hand an unbound packet to a capability, even if its ID happens
        # to match another, valid calibration channel.
        for key, packet, valid in ((CAPTURE_KEY, calibration, bound), (STEREO_KEY, stereo, stereo_bound)):
            if packet.get('status')=='available' and not valid:
                self._native.meta[key]={'status':'unavailable', 'reason':'Calibration capture binding failed'}
        return snapshot
