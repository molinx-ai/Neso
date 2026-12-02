"""Raw MCP or explicitly selected geometry capabilities per episode."""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

from ...environments.config import environment_key, validate_task


@dataclass(frozen=True)
class MCPLaunchConfig:
    init_kwargs: tuple[tuple[str, object], ...] = ()
    env_vars: tuple[tuple[str, str], ...] = ()
    bind_host: str | None = None
    public_host: str | None = None
    python_executable: str | None = None
    tool_timeout_sec: float | None = None

    def validate(self):
        json.dumps(dict(self.init_kwargs), allow_nan=False)
        if any(not isinstance(key, str) or not key for key, _ in self.init_kwargs):
            raise ValueError("Pipeline MCP init_kwargs keys must be nonempty strings")
        if {"task", "suite"} & dict(self.init_kwargs).keys():
            raise ValueError("Pipeline must preserve the dataset task and suite")
        if any(not isinstance(key, str) or not key or not isinstance(value, str)
               for key, value in self.env_vars):
            raise ValueError("Pipeline MCP env_vars must contain string pairs")
        for name in ("bind_host", "public_host"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"Pipeline MCP {name} must be a nonempty string")
        if self.python_executable is not None and (
            not isinstance(self.python_executable, str) or not Path(self.python_executable).is_absolute()
        ):
            raise ValueError("Pipeline MCP python_executable must be an absolute path")
        timeout = self.tool_timeout_sec
        if timeout is not None and (type(timeout) not in (int, float) or not math.isfinite(timeout)
                                    or not 0 < timeout <= 3600):
            raise ValueError("Pipeline MCP tool_timeout_sec must be in (0, 3600]")

    def configure_args(self, args, environment):
        overrides = {}
        for field_name, argument in (("bind_host", "environment_bind_host"),
                                     ("public_host", "environment_public_host"),
                                     ("tool_timeout_sec", "codex_tool_timeout_sec"),
                                     ("python_executable", f"environment_{environment}_py_executable")):
            if (value := getattr(self, field_name)) is not None:
                overrides[argument] = value
        if self.env_vars:
            argument = f"environment_{environment}_env_vars"
            overrides[argument] = {**getattr(args, argument, {}), **dict(self.env_vars)}
        if not overrides:
            return args
        configured = copy(args)
        for key, value in overrides.items():
            setattr(configured, key, value)
        return configured


@dataclass(frozen=True)
class PipelineProfile:
    """A named, mutually exclusive profile; raw adds no sensor or plugin overrides."""

    name: str
    mcp: MCPLaunchConfig = field(default_factory=MCPLaunchConfig)

    @property
    def plugin(self):
        return self.name if self.name != "raw" else None

    @property
    def plugins(self):
        if self.name == "rgbd-triangulation":
            return ("rgbd-grounding", "triangulation")
        return (self.plugin,) if self.plugin else ()

    @property
    def modules(self):
        return self.plugins

    @property
    def plugin_options(self):
        return {}

    @property
    def task_context(self):
        return {}

    @property
    def skills(self):
        if self.name == "rgbd-triangulation":
            return tuple(f"$rgbd-triangulation:{name}" for name in self.plugins)
        return (f"${self.plugin}:{self.plugin}",) if self.plugin else ()

    @property
    def capabilities(self):
        if not self.plugin:
            return []
        from .plugins.registry import selection
        return [cap.summary() for cap in selection(self.modules)]

    def validate(self):
        if self.name not in {"raw", "rgbd-grounding", "triangulation", "rgbd-triangulation"}:
            raise ValueError("Select raw, rgbd-grounding, triangulation or rgbd-triangulation")
        self.mcp.validate()
        if self.plugin:
            from .plugins.registry import selection
            selection(self.modules)
        return self

    def supports_environment(self, environment):
        if self.name == "rgbd-triangulation":
            return environment_key(environment) == "robodojo"
        return not self.plugin or environment_key(environment) in {"libero", "robodojo"}

    def configure_task(self, task):
        self.validate()
        configured = deepcopy(task)
        configured["init_kwargs"].update(deepcopy(dict(self.mcp.init_kwargs)))
        if not self.supports_environment(configured["environment"]):
            raise ValueError(f"{self.name} supports LIBERO and RoboDojo only")
        if self.plugin:
            configured["init_kwargs"].update(
                enable_depth="rgbd-grounding" in self.plugins,
                enable_stereo="triangulation" in self.plugins,
            )
        return validate_task(configured)


PIPELINES = {
    "raw": PipelineProfile(name="raw"),
    "rgbd-grounding": PipelineProfile(
        name="rgbd-grounding",
        mcp=MCPLaunchConfig(
            init_kwargs=(("enable_depth", True),),
            env_vars=(("NESO_GEOMETRY_PLUGIN", "rgbd-grounding"),),
        ),
    ),
    # Only the selected episode's simulator receives RGB stereo calibration.
    "triangulation": PipelineProfile(name="triangulation", mcp=MCPLaunchConfig(
        env_vars=(("NESO_GEOMETRY_PLUGIN", "triangulation"),))),
    "rgbd-triangulation": PipelineProfile(name="rgbd-triangulation", mcp=MCPLaunchConfig(
        env_vars=(("NESO_GEOMETRY_PLUGIN", "rgbd-triangulation"),))),
}


def get_pipeline(name):
    if not isinstance(name, str) or name not in PIPELINES:
        raise ValueError(f"Unknown robot pipeline {name!r}; select one of {tuple(PIPELINES)}")
    return PIPELINES[name]




def select_pipeline(metadata):
    """Use the raw profile when the sample omits the pipeline or sets it to null."""
    metadata = metadata or {}
    if "codex_plugin" in metadata:
        raise ValueError("metadata.codex_plugin was removed; select metadata.pipeline instead")
    name = metadata.get("pipeline")
    return get_pipeline("raw" if name is None else name).validate()
