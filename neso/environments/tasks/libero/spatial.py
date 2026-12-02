"""Spatial task definitions, graph aliases and physical state constructors."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import math

from ..core import All, Any, Condition, GenerationError, NodeValue, Ref, Snapshot, TaskGraph, compute_progress, unit
from .rules.nodes import _place_goal, _place_parameters, _quality
from .rules.predicates import PLACEMENT_SCALE, external_support_contact
from .rules.reach import LIFT_HEIGHT, REACH_GEOMETRY_VERSION, PickupRegion
from .rules.utils import _flag, _number, _value
from .common import LiberoTaskRuntime, _bind_reach_references, _identifier


# Near-plate evidence for pickup credit and source access while lowering.
PLATE_APPROACH_RADIUS = .07
PLATE_RETENTION_MAX_DISTANCE = .10
PLATE_RETENTION_MAX_CREDIT = .60
INITIAL_PLACEMENT_QUALITY = "goal/0/initial_placement_quality"
PLACEMENT_STARTED = "goal/0/placement_started"

# Task catalog and explicit exceptions.

SPATIAL_TASKS = (
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
)


def spatial_task(task: str, goals=None, **bindings) -> TaskGraph:
    """Offline shorthand for Spatial's BDDL goal, using the common builder.

    Simulator runtimes always pass the actual parsed BDDL goals and bindings.
    """
    from .common import libero_task

    if task not in SPATIAL_TASKS:
        raise ValueError(f"Not a supported LIBERO Spatial task: {task!r}")
    return libero_task("libero_spatial", task,
                       [("on", "akita_black_bowl_1", "plate_1")] if goals is None else goals,
                       **bindings)


def _rename_rule(rule, names):
    if isinstance(rule, Ref):
        return Ref(names.get(rule.id, rule.id), rule.field)
    if isinstance(rule, (All, Any)):
        return type(rule)(*(_rename_rule(term, names) for term in rule.terms))
    if isinstance(rule, str):
        return names.get(rule, rule)
    if isinstance(rule, tuple):
        return tuple(_rename_rule(term, names) for term in rule)
    return rule


def _placement_descent(state, target):
    obj = f"object/{target}"
    xy_key = "goal/0/goal_xy_distance"
    # Older fact-only snapshots may omit the plate-relative measurements.
    if not _flag(state, obj + "/grasp_contact") or xy_key not in state.facts:
        return False
    xy = _value(state, xy_key)
    # Approaching the plate must bring the bowl closer to it than to its pickup point.
    if (xy > PLATE_APPROACH_RADIUS or xy >= _value(state, obj + "/pickup_xy_distance")
            or _value(state, "goal/0/placement_height_delta") < 0.):
        return False
    support = "goal/0/non_plate_support_contact"
    if support not in state.facts:
        support = obj + "/external_support_contact"
    return not _flag(state, support)


def _relative_placement(state):
    """Score improvements over reset after pickup from the original support."""
    value = _quality(state, "goal/0")
    if INITIAL_PLACEMENT_QUALITY not in state.facts:
        return NodeValue(1., True) if value.satisfied else value
    if not state.facts.get(PLACEMENT_STARTED):
        # Native success is independent of the placement shaping requirement.
        return NodeValue(0., value.satisfied)
    if value.satisfied:
        return NodeValue(1., True)
    initial = unit(state.facts[INITIAL_PLACEMENT_QUALITY], "initial placement quality")
    progress = (value.progress - initial) / (1. - initial) if value.progress > initial else 0.
    return NodeValue(progress, False)


def _retained_pickup_credit(facts, target):
    if not facts.get("goal/0/plate_support_contact") or facts["goal/0/success"]:
        return 0.
    xy_distance = facts["goal/0/goal_xy_distance"]
    if (xy_distance >= PLATE_RETENTION_MAX_DISTANCE
            or xy_distance >= facts[f"object/{target}/pickup_xy_distance"]):
        return 0.
    max_credit_distance = facts["goal/0/placement_xy_tolerance"]
    t = min(1., (PLATE_RETENTION_MAX_DISTANCE - xy_distance)
            / (PLATE_RETENTION_MAX_DISTANCE - max_credit_distance))
    return PLATE_RETENTION_MAX_CREDIT * t * t * (3. - 2. * t)


def _spatial_construction(graph, goals, source_access):
    """Attach stable public IDs and construction callbacks to the common graph."""
    bowl_id = goals[0][1]
    target = _identifier(bowl_id)
    names = {f"reach_{target}": "reach", f"grasp_{target}": "grasp", f"lift_{target}": "lift",
             "success": "place", f"transport_{target}": "transport",
             f"source_clear_{target}": "source_clear", f"raised_5cm_{target}": "raised_5cm",
             f"external_support_clear_{target}": "external_support_clear",
             f"outside_pickup_region_{target}": "outside_pickup_region",
             "success__native_success": "native_place_success"}
    sites = source_access.get(goals[0][1], ())
    if len(sites) == 1:
        names[f"open_{target}_{_identifier(sites[0])}"] = "access_open"
    task = graph.id.rsplit("/", 1)[-1]
    location = task.removeprefix("pick_up_the_black_bowl_").removesuffix("_and_place_it_on_the_plate")
    bowl = f"the target black bowl (originally {location.replace('_', ' ')})"

    def reach_text(state, complete):
        distance = (_value(state, "reach_tolerance") if complete
                    else _value(state, "reach_distance"))
        ring = f"the ring half a bowl height below the rim of {bowl}"
        if distance == 0.:
            return f"Move the gripper onto {ring}"
        return f"Move the gripper to within {distance:.9g} meters of {ring}"

    def grasp_text(state, complete):
        return f"Grasp {bowl}"

    def lift_text(state, complete):
        return (f"Lift {bowl} at least {LIFT_HEIGHT:g} meters above its initial height "
                "without external support, or place it on the plate")

    def place_text(state, complete):
        if complete:
            return f"Place {bowl} on the plate"
        distance = _place_parameters(state)["max_xy_distance"]
        contact = "Keep it in contact with the plate. " if _flag(state, "placement_contact") else ""
        # Native On measures body origins; use the same accepted geometry, not
        # an unrelated plate site. The full target expression is saved as well.
        return (f"Move {bowl} toward the plate. {contact}Keep the bowl center at least as high as the plate center "
                f"and within {distance:.9g} meters horizontally of it")

    def constructor(name):
        return lambda runtime, progress, rng: runtime.construct(name, progress, rng)

    def pickup_credit(state, objective, current):
        if objective == "place":
            return max(current, _retained_pickup_credit(state.facts, bowl_id))
        return current

    describe = {"reach": reach_text, "grasp": grasp_text, "lift": lift_text, "place": place_text}
    pickup_nodes = {f"reach_{target}", f"grasp_{target}"}
    # Fact-only observations without reset measurements retain the carry gate.
    placement_reference = Condition("placement_reference", lambda s: INITIAL_PLACEMENT_QUALITY in s.facts)
    nodes = tuple(replace(node, id=names.get(node.id, node.id),
                          evaluate=_relative_placement if node.id == "success" else _rename_rule(node.evaluate, names),
                          requires=_rename_rule(Any(placement_reference.id, node.requires)
                                                if node.id == "success" else node.requires, names),
                          credit_if=_rename_rule(node.credit_if, names),
                          adjust_credit=pickup_credit if node.id in pickup_nodes else node.adjust_credit,
                          prepare_after=tuple(names.get(key, key) for key in node.prepare_after),
                          generate=constructor(names[node.id]) if node.id in names and names[node.id] in describe else node.generate,
                          describe=describe.get(names.get(node.id, node.id), node.describe),
                          goal_parameters=_place_parameters if node.id == "success" else node.goal_parameters,
                          check_goal=_place_goal if node.id == "success" else node.check_goal)
                  for node in graph.nodes)
    conditions = tuple(replace(condition, id=names.get(condition.id, condition.id),
                               evaluate=_rename_rule(condition.evaluate, names)) for condition in graph.conditions)
    return replace(graph, nodes=nodes, conditions=(*conditions, placement_reference),
                   weights={names.get(key, key): weight for key, weight in graph.weights.items()},
                   objective="place", groups={"pick": ("reach", "grasp", "lift"),
                                              "full": ("reach", "grasp", "lift", "place")})


class LiberoSpatialRuntime(LiberoTaskRuntime):
    """Use a reset, exclusively owned LIBERO backend in its native interpreter.

    Snapshots include MuJoCo state, OSC state, actuator commands, task references,
    pickup history and the placement baseline. Restore operates on the same
    initialized task/model without reset randomization.
    Do not use this while a rollout is concurrently running.
    """

    _sim_arrays = ("ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat")
    _initial_placement_quality: float | None = None
    _placement_started = False
    _is_reset_observation = True
    _facts = ("reach_distance", "reach_tolerance", "reach_scale", "access_open", "grasp_contact",
              "height_gain", "source_contact", "external_support_contact", "task_success", "placement_distance", "placement_contact",
              "goal_xy_distance", "placement_height_delta", "sim_time",
              "pickup_xy_distance", "pickup_radius", "outside_pickup_region")

    def __init__(self, environment, task, references, *, motion_steps=120):
        if environment.suite != "libero_spatial":
            raise ValueError("This graph currently supports LIBERO Spatial only")
        if type(motion_steps) is not int or motion_steps <= 0:
            raise ValueError("motion_steps must be positive")
        super().__init__(environment, task, references)
        self._lift_targets = (self.target,)
        self.motion_steps = motion_steps
        self._read()
        if self.native.parsed_problem["goal_state"] != [["on", "akita_black_bowl_1", "plate_1"]]:
            # BDDL loaders vary in predicate casing.
            goals = self.native.parsed_problem["goal_state"]
            if len(goals) != 1 or [str(x).lower() for x in goals[0]] != ["on", "akita_black_bowl_1", "plate_1"]:
                raise ValueError("Unexpected Spatial native goal")
        reference = getattr(environment, "task_reference_state", None)
        self.reference_state = (deepcopy(reference) if reference is not None
                                else self.environment.env.get_sim_state().tolist())

    @property
    def native(self):
        return self.environment.env.env

    @property
    def target(self):
        return self.references.goals[0][1]

    @property
    def destination(self):
        return self.references.goals[0][2]

    @property
    def pickup_region(self):
        return self.references.pickup_regions[self.target]

    @pickup_region.setter
    def pickup_region(self, value):
        self.references.pickup_regions[self.target] = value

    def _read(self):
        # Flat aliases keep generation metadata and existing Spatial snapshots
        # readable. All measurements and graph inputs come from the common reader.
        facts = super()._read()
        facts.update({key: facts[f"object/{self.target}/{key}"] for key in (
            "reach_distance", "reach_tolerance", "reach_scale", "access_open", "grasp_contact",
            "height_gain", "source_contact", "external_support_contact", "pickup_xy_distance", "pickup_radius", "outside_pickup_region")})
        facts.update({key: facts[f"goal/0/{key}"] for key in (
            "placement_distance", "placement_contact", "goal_xy_distance", "placement_height_delta")})
        non_plate_support = facts["external_support_contact"]
        plate_support = False
        if non_plate_support and facts["placement_contact"]:
            env = self.native
            plate = env.get_object(self.destination)
            plate_geoms = {env.sim.model.geom_name2id(name) for name in plate.contact_geoms}
            non_plate_support = float(external_support_contact(
                env, env.get_object(self.target), self._robot_geoms, excluded_geoms=plate_geoms))
            # Check the support direction when both the plate and another surface touch the bowl.
            plate_support = not non_plate_support or external_support_contact(
                env, env.get_object(self.target), self._robot_geoms, support_geoms=plate_geoms)
        facts["goal/0/non_plate_support_contact"] = non_plate_support
        facts["goal/0/plate_support_contact"] = float(plate_support)
        facts["task_success"] = facts["goal/0/success"]
        facts["sim_time"] = _number(float(self.native.sim.data.time), "simulator time")
        if facts["goal/0/placement_native_success"] != facts["task_success"]:
            raise ValueError("Placement predicates disagree with native LIBERO success")
        return facts

    def observe(self):
        state = super().observe()
        quality = state.facts.get("goal/0/quality")
        if quality is not None:
            prefix = f"object/{self.target}"
            grasped = _flag(state, prefix + "/grasp_contact")
            if not self._placement_started and grasped and not _flag(state, prefix + "/source_contact"):
                self._placement_started = True
            state.facts[PLACEMENT_STARTED] = float(self._placement_started)
            if self._initial_placement_quality is None:
                self._initial_placement_quality = unit(quality, "initial placement quality")
            if self._is_reset_observation:
                self._is_reset_observation = False
                config = getattr(self.environment, "_task_config", None) or {}
                objective = config.get("objective") or self.task.objective
                # A held placement start inherits lift credit into its baseline.
                if objective == "place" and grasped:
                    self._lift_earned |= frozenset({self.target})
                    state.facts[prefix + "/lift_earned"] = 1.
            state.facts[INITIAL_PLACEMENT_QUALITY] = self._initial_placement_quality
        return state

    def capture(self):
        import numpy as np

        controller = self.native.robots[0].controller
        if any(getattr(controller, name, None) is not None for name in ("interpolator_pos", "interpolator_ori")):
            raise ValueError("Graph snapshots currently require OSC without interpolators")
        # Preserve goals, nullspace posture, gains and cached dynamic arrays.
        # Simulator/model handles and immutable config dictionaries stay bound.
        controller_state = {}
        for name, value in vars(controller).items():
            if isinstance(value, np.ndarray):
                controller_state[name] = {"array": value.tolist(), "dtype": str(value.dtype)}
            elif value is None or isinstance(value, (bool, int, float, str, np.number)):
                controller_state[name] = {"scalar": value.item() if isinstance(value, np.number) else value}
        facts = self.observe().facts
        return Snapshot(self.task.id, {
            "sim_state": self.environment.env.get_sim_state().tolist(),
            "reference_state": deepcopy(self.reference_state),
            "pickup_region": asdict(self.pickup_region),
            "gripper_action": self.native.robots[0].gripper.current_action.tolist(),
            "sim_arrays": {name: getattr(self.native.sim.data, name).tolist() for name in self._sim_arrays},
            "controller": controller_state,
            "clock": {name: getattr(self.native, name) for name in ("timestep", "cur_time", "done")},
            "restored_gripper_target": self.environment.restored_gripper_target,
            "curriculum_progress": deepcopy(self.environment.curriculum_progress),
            "reference_height": self.references.heights[self.target],
            "reach_references": deepcopy(self.references.reach_references),
            "reach_geometry_version": REACH_GEOMETRY_VERSION,
            "lift_earned": self.target in self._lift_earned,
            "placement_started": self._placement_started,
            "initial_placement_quality": self._initial_placement_quality,
        }, facts)

    def episode_reset(self, snapshot):
        if snapshot.task_id != self.task.id:
            raise ValueError("Snapshot belongs to another task")
        return {"init_state": deepcopy(snapshot.payload["sim_state"]),
                "reference_state": deepcopy(snapshot.payload["reference_state"])}

    def restore_for_reset(self, state):
        """Use the restored physical state as the new rollout's placement origin."""
        self.restore(state)
        self._initial_placement_quality = None
        self._is_reset_observation = True

    def restore(self, state):
        import numpy as np

        if state.task_id != self.task.id:
            raise ValueError("Cannot restore a different Spatial task")
        data = deepcopy(state.payload)
        lift_earned = data.get("lift_earned", False)
        if type(lift_earned) is not bool:
            raise ValueError("Snapshot lift history must be a boolean")
        placement_started = data.get("placement_started", False)
        if type(placement_started) is not bool:
            raise ValueError("Snapshot placement history must be a boolean")
        initial_quality = data.get("initial_placement_quality")
        if initial_quality is not None:
            initial_quality = unit(initial_quality, "initial placement quality")
        if "pickup_region" not in data:
            raise ValueError("Snapshot lacks its fixed pickup region; regenerate the task snapshot")
        # Earlier snapshots nested this fixed reference with contact timers.
        # Read that one value; preexisting verifier state is obsolete.
        reference_height = data.get("reference_height")
        if reference_height is None and isinstance(data.get("verifier"), dict):
            reference_height = data["verifier"].get("initial_height")
        if reference_height is None:
            raise ValueError("Snapshot lacks its fixed reference height; regenerate the task snapshot")
        pickup_region = PickupRegion(**data["pickup_region"])
        reference_height = _number(reference_height, "reference height")
        reach_references = data.get('reach_references')
        if reach_references is None or data.get("reach_geometry_version") != REACH_GEOMETRY_VERSION:
            # Older snapshots carry the exact original reference state. Bind
            # reach there before restoring all saved physics/control arrays.
            self.environment.env.set_state(np.asarray(data['reference_state']))
            self.native.sim.forward()
            reach_references = _bind_reach_references(self.environment, self.references)
        # Native flattened state loading preserves the task model and avoids a
        # randomized environment reset. Rebuild observations only after physics
        # and bookkeeping have both been restored.
        self.environment.env.set_state(np.asarray(data["sim_state"]))
        self.native.sim.forward()
        for name, value in data["sim_arrays"].items():
            getattr(self.native.sim.data, name)[:] = value
        for name, value in data["clock"].items():
            setattr(self.native, name, value)
        controller = self.native.robots[0].controller
        for name, value in data["controller"].items():
            setattr(controller, name, np.asarray(value["array"], dtype=value["dtype"])
                    if "array" in value else value["scalar"])
        self.environment.restored_gripper_target = data["restored_gripper_target"]
        self.environment.curriculum_progress = data["curriculum_progress"]
        self.native.robots[0].gripper.current_action = np.array(data["gripper_action"])
        self.environment.env._post_process()
        self.environment.env._update_observables(force=True)
        self.environment._state_cache = None
        self.reference_state = data["reference_state"]
        self.pickup_region = pickup_region
        self.references.heights[self.target] = reference_height
        self.references.reach_references = deepcopy(reach_references)
        self._lift_earned = frozenset({self.target}) if lift_earned else frozenset()
        self._placement_started = placement_started
        self._initial_placement_quality = initial_quality
        self._is_reset_observation = False

    def _positions(self):
        import numpy as np

        obj, destination = self.native.get_object(self.target), self.native.get_object(self.destination)
        data = self.native.sim.data
        site = self.native.robots[0].gripper.important_sites["grip_site"]
        return (np.array(data.get_site_xpos(site)), np.array(data.get_body_xpos(obj.root_body)),
                np.array(data.get_body_xpos(destination.root_body)))

    def _step(self, displacement, gripper):
        import numpy as np

        # Native OSC uses world-frame delta positions scaled by .05m. Holding
        # orientation avoids inventing an unverified IK/teleport grasp state.
        self.environment.env.step(np.r_[np.clip(displacement / .05, -1., 1.), [0., 0., 0.], gripper])
        self.environment._state_cache = None
        self.observe()

    def _move(self, destination, gripper, *, tolerance=.00005):
        import numpy as np

        for _ in range(self.motion_steps):
            grip, _, _ = self._positions()
            delta = destination - grip
            if np.linalg.norm(delta) <= tolerance:
                return
            self._step(delta, gripper)
        raise GenerationError("OSC motion could not reach the node's proposed position")

    def construct(self, node_id, progress, rng):
        """Invert a node rule, execute its proposal, then let the engine verify."""
        import numpy as np

        if node_id in {"grasp", "lift"} and progress not in (0., 1.):
            raise ValueError(f"{node_id} construction requires binary progress (0 or 1)")
        facts = self.observe().facts
        grip, bowl, plate = self._positions()
        if node_id == "reach":
            rim = self.references.rims[self.target]
            obj = self.native.get_object(self.target)
            rotation = np.asarray(self.native.sim.data.get_body_xmat(obj.root_body)).reshape(3, 3)
            # Randomize grasp-side proposals across outer attempts; each attempt
            # is validated against the actual fitted bowl rim.
            angle = rng.uniform(-math.pi, math.pi)
            point = rim.target_center + np.array([rim.radius * math.cos(angle), rim.radius * math.sin(angle), 0.])
            distance = facts["reach_tolerance"] + (1. - progress) * facts["reach_scale"]
            if progress == 1.:
                distance *= .5  # Reach safely inside, rather than at a strict boundary.
            point[2] += distance
            self._move(bowl + rotation @ point, -1.)
        elif node_id == "grasp":
            # Stop at the first matching contact reading, with no dwell time.
            desired = bool(progress)
            for _ in range(self.motion_steps):
                facts = self._read()
                if bool(facts["grasp_contact"]) == desired:
                    return
                self._step(np.zeros(3), 1. if desired else -1.)
            if bool(self._read()["grasp_contact"]) != desired:
                raise GenerationError("Could not establish the requested grasp contact state")
        elif node_id == "lift":
            # Propose physical vertical actions until the shared object-height
            # and contact rule matches. Away from a valid destination, lowering
            # below the threshold or regaining external support clears lift.
            for step in range(self.motion_steps + 1):
                value = compute_progress(self.task, self.observe(), objective="lift").nodes["lift"]
                if not value.eligible:
                    raise GenerationError("Lift requires current valid grasp contact")
                if value.satisfied == bool(progress):
                    return
                if step < self.motion_steps:
                    self._step(np.array([0., 0., .002 if progress else -.002]), 1.)
            raise GenerationError("Could not establish lift without external support or reach a valid destination")
        elif node_id == "place":
            if facts["task_success"]:
                return
            if progress < 1. and not facts[PLACEMENT_STARTED]:
                if progress == 0.:
                    return
                raise GenerationError("Partial placement progress requires grasping clear of the original support")
            if not facts["grasp_contact"]:
                raise GenerationError("Place requires a valid held-object state")
            initial = facts.get(INITIAL_PLACEMENT_QUALITY, 0.)
            if progress < 1. and initial == 1.:
                if progress == 0.:
                    return
                raise GenerationError("No partial placement progress is available from this initial quality")
            quality = initial + (1. - initial) * progress
            contact_required = quality > .5
            multiplier = 1. if contact_required else .5
            residual = -PLACEMENT_SCALE * math.log(max(quality / multiplier, 1e-9))
            dx = 0. if progress == 1. else .03 + residual
            # Keep above the plate while translating; then lower until the
            # native object/plate contact used by the forward rule is observed.
            desired = plate + np.array([dx, 0., max(.08, bowl[2] - plate[2])])
            self._move(grip + desired - bowl, 1.)
            if contact_required:
                for _ in range(self.motion_steps):
                    facts = self._read()
                    if facts["placement_contact"]:
                        return
                    if not facts["grasp_contact"]:
                        raise GenerationError("Lost grasp while approaching the plate")
                    self._step(np.array([0., 0., -.001]), 1.)
                raise GenerationError("Could not establish native plate contact")
        else:
            raise ValueError(f"Unknown Spatial constructor {node_id!r}")


def build_task(task, goals, **bindings):
    """Build Spatial with shared progress rules and its construction hooks."""
    from .common import _build_task_graph, _goals

    goals = _goals(goals)
    if len(goals) != 1 or goals[0][0] != "on":
        raise ValueError("Spatial construction requires one On(object, object) goal")
    target = goals[0][1]
    graph = _build_task_graph("libero_spatial", task, goals, **bindings,
                              placement_descent=lambda state: _placement_descent(state, target))
    return _spatial_construction(graph, goals, bindings.get("source_access") or {})
