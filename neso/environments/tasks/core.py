"""Simulator-independent task graphs and progress evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import math
from numbers import Real
import random
from typing import Callable, Mapping, Protocol

from .conditions import All, Any, Ref, evaluate, references, restrict, unmet


def unit(value, name="potential"):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return float(value)


def _finite_scale(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("distance scale must be finite")
    return float(value)


def proximity(error, scale=0.15):
    import numpy as np

    error = np.asarray(error, dtype=float)
    scale = _finite_scale(scale)
    if scale <= 0 or not np.isfinite(error).all():
        raise ValueError("Goal residuals must be finite and scale positive")
    return math.exp(-float(np.linalg.norm(error)) / scale)


def outside(value, low=-math.inf, high=math.inf):
    """Distance to a native interval (strict boundaries remain native's job)."""
    import numpy as np

    value = np.asarray(value, dtype=float)
    if not np.isfinite(value).all() or np.any(np.asarray(low) > np.asarray(high)):
        raise ValueError("Invalid native goal interval")
    return np.maximum(
        np.maximum(np.asarray(low) - value, value - np.asarray(high)), 0.0
    )


def goal_quality(error=0.0, *, gates=(), scale=0.15):
    return proximity(error, scale) * math.prod(
        0.5 + 0.5 * unit(float(g), "native gate") for g in gates
    )


@dataclass(frozen=True)
class Snapshot:
    """Physical state and fixed task references, captured together by the runtime."""

    task_id: str
    payload: dict
    facts: dict

    def to_dict(self):
        return json.loads(json.dumps(asdict(self), allow_nan=False))


@dataclass(frozen=True)
class NodeValue:
    progress: float
    satisfied: bool
    eligible: bool = True
    # Credit awarded when downstream evidence certifies this node.
    certified_progress: float = 1.

    def __post_init__(self):
        unit(self.progress, "node progress")
        unit(self.certified_progress, "certified node progress")
        if type(self.satisfied) is not bool or type(self.eligible) is not bool:
            raise ValueError("Node success and eligibility must be booleans")
        if self.satisfied and not self.eligible:
            raise ValueError("A satisfied node must be eligible")


class Runtime(Protocol):
    def capture(self) -> Snapshot: ...
    def restore(self, snapshot: Snapshot) -> None: ...


@dataclass(frozen=True)
class Condition:
    """Unbudgeted fact or logical combination; optionally physically constructible."""

    id: str
    evaluate: Callable[[Snapshot], bool] | Ref | All | Any
    generate: Callable[[Runtime, float, random.Random], None] | None = None


@dataclass(frozen=True)
class Node:
    id: str
    evaluate: Callable[[Snapshot], NodeValue] | Ref | All | Any
    generate: Callable[[Runtime, float, random.Random], None] | None
    describe: Callable[[Snapshot, bool], str]
    # Current-state hard gate, composed centrally with the local rule.
    requires: Ref | All | Any | tuple | str | bool = True
    goal_parameters: Callable[[Snapshot], dict] | None = None
    check_goal: Callable[[Snapshot, dict], bool] | None = None
    progress_values: tuple[float, ...] | None = None
    # Construction/scope dependencies do not require simultaneous completion.
    prepare_after: tuple[str, ...] = ()
    # Explicit evidence for certified credit; never changes satisfaction or gates.
    credit_if: Ref | All | Any | tuple | str | bool = False
    # Adjust the budget contribution after evaluating physical rules.
    adjust_credit: Callable[[Snapshot, str | None, float], float] | None = None


@dataclass(frozen=True)
class TaskGraph:
    id: str
    nodes: tuple[Node, ...]
    weights: Mapping[str, float]
    success: Callable[[Snapshot], bool]
    instruction: str
    groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    conditions: tuple[Condition, ...] = ()
    objective: str | None = None

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Task id must be nonempty")
        definitions = (*self.conditions, *self.nodes)
        ids = [item.id for item in definitions]
        if any(not isinstance(key, str) or not key for key in ids) or len(set(ids)) != len(ids):
            raise ValueError("Node and condition ids must be nonempty and unique")
        known = set(ids)
        node_ids = {node.id for node in self.nodes}
        dependencies = {}
        for item in definitions:
            deps = set() if callable(item.evaluate) else references(item.evaluate)
            if isinstance(item, Node):
                deps |= references(item.requires)
                if not references(item.credit_if) <= known or not set(item.prepare_after) <= node_ids:
                    raise ValueError("Unknown credit or construction dependency")
                if (item.goal_parameters is None) != (item.check_goal is None):
                    raise ValueError("Goal parameters and checker must be supplied together")
                if item.progress_values is not None:
                    levels = tuple(unit(q, "discrete progress") for q in item.progress_values)
                    if not levels or levels != tuple(sorted(set(levels))) or levels[0] != 0. or levels[-1] != 1.:
                        raise ValueError("Discrete progress values must be ordered, unique and include 0 and 1")
            if not deps <= known:
                raise ValueError("Unknown condition dependency")
            dependencies[item.id] = deps
        visited, active = set(), set()

        def visit(key):
            if key in active:
                raise ValueError("Condition dependencies must have no cycles")
            if key in visited:
                return
            active.add(key)
            for parent in dependencies[key]:
                visit(parent)
            active.remove(key)
            visited.add(key)

        for key in ids:
            visit(key)
        seen = set()
        for node in self.nodes:
            if not self.dependencies(node) <= seen:
                raise ValueError("Nodes must be in dependency/construction order (no cycles)")
            seen.add(node.id)
        if not seen or set(self.weights) != seen:
            raise ValueError("Every task node needs exactly one progress budget")
        for weight in self.weights.values():
            unit(weight, "weight")
        if not math.isclose(math.fsum(self.weights.values()), 1.0, abs_tol=1e-12):
            raise ValueError("Progress budgets must sum to one")
        if any(not ids or not set(ids) <= seen for ids in self.groups.values()):
            raise ValueError("Unknown/empty composite view")
        if self.objective is not None and self.objective not in seen:
            raise ValueError("Unknown graph objective")

    def node(self, node_id):
        return next(n for n in self.nodes if n.id == node_id)

    def dependencies(self, node):
        """Task nodes needed for this rule or its physical construction."""
        conditions = {c.id: c for c in self.conditions}
        pending = references(node.requires)
        if not callable(node.evaluate):
            pending |= references(node.evaluate)
        nodes = set(node.prepare_after)
        seen = set()
        while pending:
            key = pending.pop()
            if key in seen:
                continue
            seen.add(key)
            if key in conditions:
                rule = conditions[key].evaluate
                if not callable(rule):
                    pending |= references(rule)
            else:
                nodes.add(key)
        return nodes


@dataclass(frozen=True)
class Progress:
    progress: float
    success: bool
    nodes: dict[str, NodeValue]
    credits: dict[str, float]
    local_nodes: dict[str, NodeValue]
    conditions: dict[str, bool]
    blocked_by: dict[str, tuple[str, ...]]
    certified: tuple[str, ...]


def objective_graph(task: TaskGraph, objective: str | None = None) -> TaskGraph:
    """Scope rules and construction ancestors, without importing downstream evidence."""
    if objective is None:
        return task
    # A conjunction is a zero-budget goal node over existing native objectives.
    # Its components are checked against the actual graph after reset.
    if isinstance(objective, str) and objective not in task.weights and objective.startswith("all___"):
        components = objective.removeprefix("all___").split("___")
        if len(components) < 2 or len(set(components)) != len(components) or not set(components) <= task.weights.keys():
            raise ValueError(f"Unknown composite objective {objective!r} for {task.id}")
        terminal = Node(objective, All(*components), None,
                        lambda state, complete: "Satisfy " + " and ".join(components),
                        prepare_after=tuple(components), progress_values=(0., 1.))
        task = replace(task, nodes=(*task.nodes, terminal), weights={**task.weights, objective: 0.})
    if not isinstance(objective, str) or objective not in task.weights:
        raise ValueError(f"Unknown objective {objective!r} for {task.id}")
    selected = {objective}
    for node in reversed(task.nodes):
        if node.id in selected:
            selected.update(task.dependencies(node))
    allowed = selected | {c.id for c in task.conditions}
    budget = math.fsum(task.weights[key] for key in selected)
    if budget == 0.:
        raise ValueError("Objective scope must have a positive progress budget")
    return replace(task,
                   nodes=tuple(replace(n, credit_if=restrict(n.credit_if, allowed))
                               for n in task.nodes if n.id in selected),
                   conditions=tuple(replace(c, evaluate=restrict(c.evaluate, allowed))
                                    if not callable(c.evaluate) else c for c in task.conditions),
                   weights={k: w / budget for k, w in task.weights.items() if k in selected},
                   objective=objective,
                   groups={k: v for k, v in task.groups.items() if set(v) <= selected})


class _Evaluation:
    """One snapshot, one cached read per rule. Credit is deliberately absent."""

    def __init__(self, task, state):
        self.task, self.state = task, state
        self.definitions = {item.id: item for item in (*task.conditions, *task.nodes)}
        self.nodes, self.local, self.conditions, self.blocked = {}, {}, {}, {}

    def resolve(self, ref):
        definition = self.definitions[ref.id]
        if isinstance(definition, Condition):
            if ref.id not in self.conditions:
                rule = definition.evaluate
                value = rule(self.state) if callable(rule) else evaluate(rule, self.resolve)
                if type(value) is not bool:
                    raise ValueError(f"Condition {ref.id} must return a boolean")
                self.conditions[ref.id] = value
            return self.conditions[ref.id]
        if ref.id not in self.nodes:
            rule = definition.evaluate
            if callable(rule):
                local = rule(self.state)
            else:
                satisfied = evaluate(rule, self.resolve)
                local = NodeValue(float(satisfied), satisfied)
            if not isinstance(local, NodeValue):
                raise ValueError(f"Node {ref.id} must return NodeValue")
            if definition.progress_values is not None and local.progress not in definition.progress_values:
                raise ValueError(f"Node {ref.id} returned progress outside its discrete values")
            eligible = evaluate(definition.requires, self.resolve) and local.eligible
            self.local[ref.id] = local
            self.nodes[ref.id] = NodeValue(local.progress if eligible else 0., local.satisfied and eligible,
                                           eligible, local.certified_progress)
            self.blocked[ref.id] = unmet(definition.requires, self.resolve)
            if not local.eligible:
                self.blocked[ref.id] += (f"{ref.id}.local_eligible",)
        return getattr(self.nodes[ref.id], ref.field)


def compute_progress(task: TaskGraph, state: Snapshot, *, objective: str | None = None) -> Progress:
    """Compose physical conditions, then assign budgets using explicit snapshot evidence."""
    task = objective_graph(task, objective)
    if state.task_id != task.id:
        raise ValueError("Snapshot belongs to another task")
    evaluation = _Evaluation(task, state)
    for node in task.nodes:
        evaluation.resolve(Ref(node.id))
    certified = tuple(node.id for node in task.nodes if evaluate(node.credit_if, evaluation.resolve))
    credits = {key: value.certified_progress if key in certified else value.progress
               for key, value in evaluation.nodes.items()}
    for node in task.nodes:
        if node.adjust_credit is not None:
            credits[node.id] = unit(node.adjust_credit(state, task.objective, credits[node.id]),
                                    f"{node.id} credit")
    success = (evaluation.nodes[task.objective].satisfied if task.objective is not None
               else task.success(state))
    if type(success) is not bool:
        raise ValueError("Root success must be a boolean")
    progress = math.fsum(task.weights[k] * q for k, q in credits.items())
    progress = 1.0 if success else min(progress, math.nextafter(1.0, 0.0))
    return Progress(progress, success, evaluation.nodes, credits, evaluation.local,
                    evaluation.conditions, evaluation.blocked, certified)


class TaskEvaluator:
    """Evaluate an already-built runtime against an explicitly selected graph."""

    def __init__(self, runtime, task):
        if task.id != runtime.task.id:
            raise ValueError("Runtime and evaluation graph belong to different tasks")
        self.runtime = runtime
        self.task = task
        self.objective = task.objective

    def __call__(self):
        state = self.runtime.observe()
        value = compute_progress(self.task, state)
        drawer_metrics = ("approach_distance_sum", "approach_quality", "inside_volume_fraction",
                          "insertion_quality", "contained", "floor_contact", "forbidden_collision", "placed")
        return {"task_progress": value.progress, "task_success": float(value.success),
                **({"native_task_success": state.facts["native_success"]} if "native_success" in state.facts else {}),
                # Preserve measured evidence beside the evaluated rules. The
                # namespace keeps native predicates and physical measurements
                # distinct from objective success and budget credit.
                **{f"fact/{key}": float(val) for key, val in state.facts.items()
                   if isinstance(val, Real) and not isinstance(val, bool) and math.isfinite(val)},
                **{key: val for key, val in state.facts.items()
                   if key.startswith("goal/") and key.rsplit("/", 1)[-1] in drawer_metrics},
                **{key: val for key, val in state.facts.items()
                   if key.startswith("object/") and "/reach_" in key
                   and key.rsplit("/", 1)[0] + "/reach_preparation_quality" in state.facts},
                **{key: state.facts[key] for key in ("height_gain", "grasp_contact", "source_contact")
                   if key in state.facts},
                **{f"{key}_progress": node.progress for key, node in value.nodes.items()},
                **{f"{key}_success": float(node.satisfied) for key, node in value.nodes.items()},
                **{f"{key}_eligible": float(node.eligible) for key, node in value.nodes.items()},
                **{f"{key}_local_progress": node.progress for key, node in value.local_nodes.items()},
                **{f"{key}_local_success": float(node.satisfied) for key, node in value.local_nodes.items()},
                **{f"condition/{key}": float(flag) for key, flag in value.conditions.items()},
                **{f"{key}_credit": credit for key, credit in value.credits.items()}}


class GenerationError(RuntimeError):
    """A runtime physical constructor could not realize the requested state."""
