"""Plugin SDK: per-episode capability views, never a robot execution client."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

RGB_CONTRACT='observation.rgb.v1'
SDK_VERSION=1


@dataclass(frozen=True)
class PluginContext:
    session_id: str
    state_dir: Path
    rgb: object
    task: object
    options: dict
    # Only modules declaring depth/robot inputs receive a copied native packet.
    _native_copy: object = None

    def native_observation(self):
        if self._native_copy is None:raise PermissionError('This capability can access RGB only')
        return self._native_copy()


class CapabilityPlugin:
    """Optional hooks. None may initialize, reset, replay or dispatch robot actions."""
    def __init__(self,context):self.context=context
    def validate_upstream(self,initialized):pass
    def tools(self):return []
    def invalidate(self,*,uncertain=False):pass
    def native_return(self,name,arguments,result,parsed):pass
    def observe(self):
        """Optionally return read-only CallToolResult content for this observation."""
        return None
    def present_native(self,name,arguments,result,*,request_id):return result
    def call(self,name,arguments):raise ValueError('Unknown capability tool')
    def close(self):pass
    def report(self):return {}
