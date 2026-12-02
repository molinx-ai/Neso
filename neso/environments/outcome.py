"""Native progress-state reading and committed episode recording.

Backends own task evaluation and return metrics with reset/step results.
Outcome only records these facts; rollout computes rewards.
Outcome commits one record per move and exposes snapshot-consistent history.
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from copy import deepcopy

ROBODOJO_EVAL_MAX_ACTIONS = 240


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


class StateReader:
    """Optional offline reader; training reads metrics owned by the backend."""

    def __init__(self, *, reader=None):
        self.reader = reader

    def reset(self, environment):
        if reset := getattr(self.reader, "reset", None):
            reset()
        return self.read(environment)

    def observe_step(self, environment):
        # Stateful verifiers may track contact continuity in simulator time.
        # No rewards, rendering or disk writes occur at this boundary.
        if observe := getattr(self.reader, "observe_step", None):
            return observe(environment)

    def read(self, environment):
        if self.reader is None:
            raise ValueError("State evaluation requires task metadata")
        metrics = self.reader(environment)
        if not isinstance(metrics, dict):
            raise ValueError("Task state reader must return a dict of scalar metrics")
        # Accept scalar numpy/torch values, but never silently flatten vectors.
        result = {}
        for name, value in metrics.items():
            if not isinstance(name, str):
                raise ValueError("Reward metric names must be strings")
            if hasattr(value, "item"):
                value = value.item()
            result[name] = _number(value, f"metric {name}")
        if "task_success" in result:
            if result.get("task_success") not in (0.0, 1.0):
                raise ValueError("task_success must be a binary task predicate")
        if "task_progress" in result and not 0 <= result["task_progress"] <= 1:
            raise ValueError("task_progress must be in [0, 1]")
        return result


class Outcome:
    """Keep committed episode facts and move history in simulator-process memory."""

    def __init__(self, lease_id, *, episode_config=None, reader=None):
        self.task_based = episode_config is not None
        if self.task_based and reader is not None:
            raise ValueError("Task episodes read metrics from their backend")
        self.state = StateReader(reader=reader) if reader is not None else None
        self.is_progress = self.task_based
        self.value = {"lease_id": lease_id, "initialized": False, "task_success": False,
                      "num_steps": 0, "last_action_success": None, "error": None,
                      "state_source": "task" if self.task_based else "reader" if self.state else "native",
                      "metrics": None, "num_moves": 0, "state_error": None,
                      "finalized": False, "terminal_turn_id": None, "ever_task_success": False,
                      "initial_metrics": None, "peak_progress": None, "task_failure": None}
        # Evaluation-only snapshot of the assigned environment configuration.
        # This is returned in the outcome, never through public MCP metadata.
        if episode_config is not None:
            self.value.update(deepcopy(episode_config))
            if (episode_config.get("environment") == "robodojo" and
                    episode_config.get("init_kwargs", {}).get("evaluation") is True):
                self.value["max_actions"] = ROBODOJO_EVAL_MAX_ACTIONS
        self.active_move = None
        self.previous_metrics = None
        self._records = []
        self._last_step_count = 0

    def result(self, *, include_process_rewards=False):
        if self.value["state_error"]:
            raise RuntimeError("Task state evaluation failed: " + self.value["state_error"])
        result = deepcopy(self.value)
        if include_process_rewards:
            result["process_rewards"] = deepcopy(self._records)
        return result

    def history(self, *, start=0, limit=1000):
        """Return an independent page of committed move records."""
        if type(start) is not int or start < 0:
            raise ValueError("start must be a nonnegative record offset")
        if limit is not None and (type(limit) is not int or not 1 <= limit <= 10000):
            raise ValueError("limit must be between 1 and 10000")
        total = len(self._records)
        end = total if limit is None else min(total, start + limit)
        records = deepcopy(self._records[start:end])
        return {"records": records, "next_start": start + len(records), "total": total}

    def reset(self, result, environment=None):
        # Capture the baseline AFTER warmup; reset itself earns no reward.
        self.value.update(initialized=result.get("error") is None, error=result.get("error"), peak_progress=None,
                          task_success=bool(result["task_success"]),
                          ever_task_success=bool(result["task_success"]),
                          state_error=result.get("state_error"), task_failure=result.get("task_failure"))
        if (self.task_based or self.state is not None) and self.value["initialized"]:
            try:
                metrics = deepcopy(result["metrics"]) if self.task_based else self.state.reset(environment)
                if not isinstance(metrics, dict):
                    raise ValueError("Reset must return task metrics")
                self.is_progress = self.task_based or "task_success" in metrics
                self.previous_metrics = metrics
                self.value.update(initial_metrics=deepcopy(metrics), metrics=metrics)
                self._update_peak(result, metrics)
                if self.is_progress:
                    self.value.update(task_success=bool(metrics["task_success"]),
                                      ever_task_success=bool(metrics["task_success"]))
                if self.task_based:
                    self._last_step_count = result["step_count"]
                    self.value.update(objective=result.get("objective"))
            except Exception as exc:
                self.value.update(initialized=False, state_error=f"{type(exc).__name__}: {exc}")
                raise

    def _update_peak(self, result, metrics):
        # The backend accumulates the peak over its task evaluations.
        values = (self.value["peak_progress"], result.get("peak_progress"),
                  (metrics or {}).get("task_progress"))
        valid = [v for v in values if type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1]
        self.value["peak_progress"] = max(valid) if valid else None

    def observe_step(self, result, environment=None):
        """Record execution facts and verifier history; no rewards or disk IO."""
        if self.active_move is not None:
            move = self.active_move
            move["num_steps"] += 1
            if self.state is not None:
                try:
                    self.state.observe_step(environment)
                except Exception as exc:
                    move["state_error"] = f"{type(exc).__name__}: {exc}"
                    raise
            move["task_success"] = bool(result["task_success"])
            move["ever_task_success"] |= move["task_success"]

    @contextmanager
    def move(self, environment, operation, arguments, *, turn_id=None):
        """Record final state once, including partial motion/camera failures."""
        if self.active_move is not None:
            raise RuntimeError("Overlapping environment movements")
        if self.value["finalized"]:
            raise RuntimeError("Episode has been finalized")
        if self.value.get("max_actions") is not None and self.value["num_moves"] >= self.value["max_actions"]:
            raise RuntimeError("Episode action limit reached")
        if self.value["state_error"]:
            raise RuntimeError("Task state evaluation failed: " + self.value["state_error"])
        if not self.value["initialized"]:
            raise RuntimeError("Environment has not been reset")
        move = {"num_steps": 0, "ever_task_success": False,
                "task_success": self.value["task_success"], "turn_id": turn_id}
        self.active_move = move
        started, error = time.monotonic(), None
        try:
            yield move
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            if self.task_based and hasattr(exc, "result"):
                move["outcome"] = exc.result
            raise
        finally:
            try:
                self._finish_move(environment, operation, arguments, move, error, time.monotonic() - started)
            finally:
                self.active_move = None

    def _finish_move(self, environment, operation, arguments, move, error, duration):
        metrics, state_error = None, None
        previous = self.previous_metrics
        result = move.get("outcome", {})
        try:
            if self.task_based:
                end_step = result.get("step_count", self._last_step_count)
                if type(end_step) is not int or end_step < self._last_step_count:
                    raise ValueError("Invalid backend step count")
                move["num_steps"] = end_step - self._last_step_count
                self._last_step_count = end_step
                if result.get("state_error"):
                    raise RuntimeError(result["state_error"])
            if move.get("state_error"):
                raise RuntimeError(move["state_error"])
            # A rejected/pre-execution move earns nothing. Once any native step
            # ran, use the actual final state even if motion or rendering failed.
            if (self.task_based or self.state is not None) and move["num_steps"]:
                metrics = deepcopy(result.get("metrics")) if self.task_based else self.state.read(environment)
                if not isinstance(metrics, dict):
                    raise ValueError("Executed steps must return task metrics")
                self.previous_metrics = metrics
                if self.task_based:
                    move["task_success"] = bool(metrics["task_success"])
        except Exception as exc:
            # Keep an invalid record for diagnosis; result() rejects this entire
            # episode and subsequent movements are blocked before execution.
            state_error = f"{type(exc).__name__}: {exc}"
        start_step = self.value["num_steps"]
        task_success = (bool(metrics["task_success"]) if self.is_progress and metrics is not None
                          else move["task_success"])
        ever_task_success = self.value["ever_task_success"] or move["ever_task_success"] or task_success
        self.value.update(task_success=task_success,
                          ever_task_success=ever_task_success,
                          num_steps=start_step + move["num_steps"],
                          metrics=self.previous_metrics,
                          last_action_success="error" in result and result["error"] is None,
                          error=error or result.get("error"), state_error=state_error,
                          task_failure=self.value["task_failure"] or result.get("task_failure"))
        self._update_peak(result, metrics)
        record = {
            "move_id": self.value["num_moves"] + 1, "operation": operation, "arguments": deepcopy(arguments),
            "turn_id": move["turn_id"],
            "start_step": start_step, "end_step": self.value["num_steps"], "num_steps": move["num_steps"],
            "metrics": metrics, "metrics_before": deepcopy(previous), "task_success": task_success,
            "peak_progress": self.value["peak_progress"],
            "action_success": self.value["last_action_success"],
            "tool_success": error is None and state_error is None and self.value["last_action_success"],
            "error": self.value["error"], "state_error": state_error, "duration_seconds": duration,
            **({"feedback": deepcopy(result["feedback"])} if "feedback" in result else {}),
            **({"task_failure": result["task_failure"]} if result.get("task_failure") else {}),
        }
        self._records.append(deepcopy(record))
        self.value["num_moves"] = len(self._records)
        if state_error:
            raise RuntimeError("Task state evaluation failed: " + state_error)

    def finalize(self, *, turn_id=None, terminal_result=None):
        """Seal task facts once, even if the policy never initialized or moved."""
        if self.active_move is not None:
            raise RuntimeError("Cannot finalize an active movement")
        if self.value["state_error"]:
            raise RuntimeError("Task state evaluation failed: " + self.value["state_error"])
        if self.value["finalized"]:
            return
        if terminal_result is not None:
            if (terminal_result.get("terminal") is not True
                    or type(terminal_result.get("task_success")) not in (bool, int, float)
                    or terminal_result["task_success"] not in (0, 1)
                    or not terminal_result.get("source") or not terminal_result.get("evidence")):
                raise ValueError("Terminal verdict requires success, source and evidence")
            success = bool(terminal_result["task_success"])
            self.value.update(task_success=success, ever_task_success=success,
                              metrics={"task_success": float(success)},
                              terminal_verdict=deepcopy(terminal_result))
        self.value.update(finalized=True, terminal_turn_id=turn_id)


def tracked_factory(factory, outcome, *, track_reset=True):
    """Track native transitions; record metrics at move exit and seal at finalize."""
    class TrackedEnvironment(factory):
        def reset(self, **kwargs):
            result = super().reset(**kwargs)
            if track_reset:
                outcome.reset(result, self)
            return result

        def step(self, action, **kwargs):
            try:
                result = super().step(action, **kwargs)
            except Exception:
                outcome.observe_step({"task_success": False}, self)
                raise
            outcome.observe_step(result, self)
            return result

    TrackedEnvironment.__doc__ = factory.__doc__
    return TrackedEnvironment
