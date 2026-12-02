"""Local simulator adapters; native runtimes are imported only when selected."""

import importlib
import inspect

from ..config import ENVIRONMENTS, environment_key

__all__ = ["build_backend", "load_backend"]


def load_backend(name):
    """Resolve a supported adapter class without starting its simulator."""
    from .base import BaseRobotEnvironment

    key = environment_key(name)
    if key not in ENVIRONMENTS:
        raise ValueError(f"Unknown robot environment {name!r}")
    module = importlib.import_module(f"{__name__}.{key}")
    factory = getattr(module, ENVIRONMENTS[key])
    if not isinstance(factory, type) or not issubclass(factory, BaseRobotEnvironment):
        raise TypeError(f"{name} must be a BaseRobotEnvironment")
    return factory


def build_backend(name, init_kwargs, *, task=None):
    """Create one EEF backend and optionally configure its task objective."""
    import jsonschema
    from ..mcp.metadata import environment_class_info

    factory = load_backend(name)
    metadata = environment_class_info(factory, ENVIRONMENTS[environment_key(name)])
    jsonschema.validate(init_kwargs, metadata["constructor_input_schema"])
    effective = dict(init_kwargs)
    if "action_space" in inspect.signature(factory).parameters:
        effective["action_space"] = "eef"
    environment = factory(**effective)
    if task is not None:
        environment.configure_task(objective=task.get("objective"), task_snapshot=task.get("task_snapshot"))
    return environment
