"""One-action simulator contract and native source-path helpers.

Adapted from MolinxScale's simulator interface (Apache-2.0).
"""

from __future__ import annotations

import ast
import math
import os
import re
import sys
import threading
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Literal

import numpy as np

from .types import RobotState, RotationRepresentation


ActionSpace = Literal["joint", "eef"]
_SIMULATOR_LOCK = threading.RLock()


class StepResultError(RuntimeError):
    """An execution/evaluation failure carrying the actual post-step result."""

    def __init__(self, result):
        self.result = deepcopy(result)
        super().__init__(result["error"])


@contextmanager
def simulator_context(paths=(), *, cwd=None, environment=None):
    """Restore native libraries' cwd, import paths and environment after each call."""
    settings = dict(environment or {})
    if os.environ.get("ACCEPT_NVIDIA_EULA") == "Y":
        settings["OMNI_KIT_ACCEPT_EULA"] = "YES"
    with _SIMULATOR_LOCK:
        previous_cwd, previous_paths = os.getcwd(), list(sys.path)
        previous_environment = {name: os.environ.get(name) for name in settings}
        try:
            if cwd is not None:
                os.chdir(cwd)
            sys.path[:0] = [str(path) for path in paths]
            for name, value in settings.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = str(value)
            yield
        finally:
            os.chdir(previous_cwd)
            sys.path[:] = previous_paths
            for name, value in previous_environment.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def source_root(variable):
    value = os.environ.get(variable)
    if not value:
        raise ValueError(f"Set {variable}")
    return Path(value).expanduser().resolve()


def source_tasks(directory):
    if not directory.is_dir():
        raise FileNotFoundError(f"Task directory not found: {directory}")
    tasks = []
    for path in sorted(directory.glob("*.py")):
        if path.stem.startswith("_") or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", path.stem):
            continue
        try:
            module = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        if any(isinstance(node, ast.ClassDef) and node.name == path.stem for node in module.body):
            tasks.append(path.stem)
    return tasks


class BaseRobotEnvironment:
    realtime = False
    robot_type = None
    image_key_map = {}
    default_action_space = None
    supported_action_spaces = ()

    def build_task_runtime(self):
        """Bind this backend's task graph and observe() reader after reset."""
        raise NotImplementedError(f"{type(self).__name__} does not implement task progress")

    def configure_task(self, *, objective=None, task_snapshot=None):
        """Save episode settings; assemble task objects after native reset."""
        self._task_config = deepcopy({"objective": objective, "task_snapshot": task_snapshot})
        self._task_evaluator = None
        self._task_metrics = None
        self._task_error = None
        self._task_peak_progress = None

    def _build_task_evaluator(self):
        from ..tasks import Snapshot, TaskEvaluator, objective_graph

        runtime = self.build_task_runtime()
        if (snapshot := self._task_config["task_snapshot"]) is not None:
            restore = getattr(runtime, "restore_for_reset", None) or getattr(runtime, "restore", None)
            if restore is None:
                raise ValueError(f"Task snapshots are not implemented for {runtime.task.id}")
            restore(Snapshot(**deepcopy(snapshot)))
        graph = runtime.task
        objective = self._task_config["objective"] or graph.objective or graph.nodes[-1].id
        return TaskEvaluator(runtime, objective_graph(graph, objective))

    @property
    def step_count(self):
        return getattr(self, "_step_count", 0)

    @property
    def task_objective(self):
        evaluator = getattr(self, "_task_evaluator", None)
        return evaluator.objective if evaluator is not None else None

    def get_task_metrics(self):
        """Return the last reset/step result without re-evaluating simulator state."""
        if error := getattr(self, "_task_error", None):
            raise RuntimeError(error)
        if getattr(self, "_task_metrics", None) is None:
            raise RuntimeError("Task progress requires configuration and a successful reset")
        return dict(self._task_metrics)

    def _update_task_result(self, result, *, update_peak=True):
        result.update(metrics=None, state_error=None, step_count=self.step_count,
                      peak_progress=getattr(self, "_task_peak_progress", None))
        evaluator = getattr(self, "_task_evaluator", None)
        if evaluator is None:
            return result
        self._task_metrics = None
        try:
            metrics = evaluator()
            if not isinstance(metrics, dict):
                raise ValueError("Task metrics must be a dict of finite scalars")
            values = {}
            for key, value in metrics.items():
                if hasattr(value, "item"):
                    value = value.item()
                if (not isinstance(key, str) or isinstance(value, bool)
                        or not isinstance(value, (int, float)) or not math.isfinite(value)):
                    raise ValueError(f"Invalid task metric {key!r}")
                values[key] = float(value)
            if values.get("task_success") not in (0., 1.):
                raise ValueError("task_success must be a binary task predicate")
            if "task_progress" in values and not 0 <= values["task_progress"] <= 1:
                raise ValueError("task_progress must be in [0, 1]")
            self._task_metrics = values
            result["metrics"] = dict(values)
            result["objective"] = evaluator.objective
            result["task_success"] = bool(values["task_success"])
            if update_peak:
                self._update_task_peak(result)
        except Exception as exc:
            self._task_error = f"{type(exc).__name__}: {exc}"
            result.update(state_error=self._task_error, error=result["error"] or self._task_error)
            raise StepResultError(result) from exc
        return result

    def _update_task_peak(self, result):
        progress = (result["metrics"] or {}).get("task_progress")
        if progress is not None:
            self._task_peak_progress = max(progress, self._task_peak_progress or 0.)
            result["peak_progress"] = self._task_peak_progress

    @property
    def action_space(self):
        return getattr(self, "_action_space", self.default_action_space)

    def _configure_action_space(self, action_space):
        selected = self.default_action_space if action_space is None else action_space
        if selected not in self.supported_action_spaces:
            raise ValueError(f"Unsupported action space {selected!r}; expected {self.supported_action_spaces}")
        self._action_space = selected

    @property
    def action_dim(self):
        return sum(int(leaf["dim"]) for leaf in self.action_layout)

    @property
    def state_dim(self):
        return sum(int(leaf["dim"]) for leaf in self.state_layout)

    @staticmethod
    def _flatten(value, layout):
        parts = []
        for leaf in layout:
            node = value
            for key in leaf["path"]:
                node = getattr(node, key, None)
            if node is None:
                raise ValueError(f"Missing robot field: {leaf['path']}")
            if leaf["type"] == "Rotation":
                node = node.convert_rotation(RotationRepresentation(leaf["representation"]))
            data = node.to_flat()
            if data.shape != (1, int(leaf["dim"])):
                raise ValueError(f"Robot field {leaf['path']} does not match its layout")
            parts.append(data)
        if not parts:
            raise ValueError("Robot layout cannot be empty")
        with np.errstate(over="ignore", invalid="ignore"):
            flat = np.concatenate(parts, axis=1).astype(np.float32)
        if not np.isfinite(flat).all():
            raise ValueError("Robot action/state must be finite float32 values")
        return flat

    def flatten_action(self, action):
        return self._flatten(action, self.action_layout)

    def flatten_state(self, state):
        return self._flatten(state, self.state_layout)

    def unflatten_state(self, flat):
        values = np.asarray(flat, dtype=np.float32)
        if values.shape == (self.state_dim,):
            values = values[None]
        if values.shape != (1, self.state_dim) or not np.isfinite(values).all():
            raise ValueError(f"Expected one finite state with {self.state_dim} values")
        tree, offset = {}, 0
        for leaf in self.state_layout:
            width = int(leaf["dim"])
            item = {"type": leaf["type"], "data": values[:, offset:offset + width]}
            offset += width
            if leaf["type"] == "Rotation":
                item["representation"] = leaf["representation"]
            else:
                item["allow_relative"] = leaf.get("allow_relative", True)
            target = tree
            for part in leaf["path"][:-1]:
                target = target.setdefault(part, {"type": "Arm"})
            target[leaf["path"][-1]] = item
        return RobotState.from_dict(tree)

    def reset(self, **kwargs):
        self._step_count = 0
        self._task_metrics = self._task_error = None
        self._task_peak_progress = None
        self._task_evaluator = None
        self._reset(**kwargs)
        if getattr(self, "_task_config", None) is not None:
            try:
                self._task_evaluator = self._build_task_evaluator()
            except Exception as exc:
                self._task_error = f"{type(exc).__name__}: {exc}"
                raise
        return self._update_task_result({"error": None, "task_success": False})

    def step(self, action):
        if getattr(self, "_task_config", None) is not None:
            self.get_task_metrics()  # Refuse steps after a failed reset or verifier error.
        flat = self.flatten_action(action)[0]
        self._step_count = self.step_count + 1
        try:
            done, error = self._step(flat)
        except Exception as exc:
            # Preserve valid progress after partial physical execution.
            result = self._update_task_result(
                {"error": f"{type(exc).__name__}: {exc}", "task_success": False})
            raise StepResultError(result) from exc
        return self._update_task_result(
            {"error": error, "task_success": bool(done) if error is None else False})

    def get_observation(self):
        images = self.get_images()
        return {"state": self.get_state().to_dict(), "images": images, "robot_type": self.robot_type}


class SimRobotEnvironment(BaseRobotEnvironment):
    """Physics advances only when the caller submits a step."""
