"""Shared LIBERO graph templates, BDDL binding and physical fact runtime."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
import re

from ..core import All, Any, Condition, Node, NodeValue, Ref, Snapshot, TaskGraph
from .rules.book import BOOK_CATEGORIES, book_reach_orientation
from .rules.geometry import collision_ids
from .rules.nodes import _goal_reach, _push_reach, _quality
from .rules.placement import (DrawerPlacement, MicrowaveFloorSupport, MokaBurnerPlacement,
                              MOKA_RELEASE_OPENING, TABLETOP_TOPPLE_CATEGORIES, moka_burner_geom, upright_pose)
from .rules.predicates import (
    articulation_bodies,
    articulation_contact_facts,
    articulation_contact_geoms,
    articulation_finger_contact,
    articulation_quality,
    bilateral_grasp,
    drawer_level,
    external_support_contact,
    is_drawer_opening,
    native_goal_success,
    native_on_placement,
    native_success,
    placement_quality,
    robot_collision_geoms,
    workspace_contact,
)
from .rules.reach import (
    BowlRim,
    HANDLE_MUG_CATEGORIES,
    MokaHandle,
    MugGraspRegion,
    MugHandle,
    PickupRegion,
    PlateReach,
    mug_handle_geoms,
    placement_ready,
    relative_reach,
    top_reach,
)
from .rules.utils import _flag, _number, _value, _vector
from .goal import PUSH_TASK
from .long import (
    MUG_HANDLE_CENTROID_TASK,
    TABLE_RELEASE_GOAL,
    TABLE_RELEASE_TASK,
    SETTLED_DRAWER_TASK,
    SETTLED_MOKA_TASK,
    UNORDERED_STOVE_TASK,
    WALL_OR_HANDLE_MUG_TASKS,
    lift_height_for_task,
)


PREDICATES = frozenset({"on", "in", "open", "close", "turnon", "turnoff"})
SWITCH_PREDICATES = frozenset({"turnon", "turnoff"})
PICKUP_TOPPLE_CATEGORIES = TABLETOP_TOPPLE_CATEGORIES | BOOK_CATEGORIES
MOKA_RELEASE_TASKS = frozenset({UNORDERED_STOVE_TASK, SETTLED_MOKA_TASK})
BLACK_BOWL_CATEGORY = "akita_black_bowl"
BILATERAL_GRASP_CATEGORIES = frozenset({
    BLACK_BOWL_CATEGORY,
    "alphabet_soup",
    "bbq_sauce",
    "black_book",
    "butter",
    "chocolate_pudding",
    "cream_cheese",
    "ketchup",
    "milk",
    "orange_juice",
    "salad_dressing",
    "tomato_sauce",
    "wine_bottle",
})


# Task graph definitions.

def _identifier(text):
    return re.sub(r"[^a-zA-Z0-9_]+", "_", str(text)).strip("_").lower()


def _describe(text):
    return lambda state, complete: text


def _goals(goals):
    result = tuple((str(goal[0]).lower(), *goal[1:]) for goal in goals if goal)
    if not result or len(result) != len(goals) or any(
        goal[0] not in PREDICATES or len(goal) != (3 if goal[0] in {"on", "in"} else 2)
        or any(not isinstance(name, str) or not name for name in goal[1:])
        for goal in result
    ):
        raise ValueError("Unsupported/empty LIBERO native goals")
    return result


def _goal_id(index, goal):
    pred, target, *destination = goal
    prefix = f"goal_{index}_{pred}_{_identifier(target)}"
    return prefix + (f"_{_identifier(destination[0])}" if destination else "")


def _stove_switch(target, predicate):
    return predicate in SWITCH_PREDICATES and target.startswith(("flat_stove_", "stove_"))


def _guarded_operation(target, predicate):
    return _stove_switch(target, predicate) or (predicate == "open" and drawer_level(target) is not None)


def guarded_operation_bindings(goals, access, *, drawers_only=False):
    """Yield the actuation node, contact phase prefix, and observation fact prefix."""
    goals = _goals(goals)
    for index, goal in enumerate(goals):
        predicate, target, *destination = goal
        if not destination and _guarded_operation(target, predicate) and (not drawers_only or predicate == "open"):
            phase = _goal_id(index, goal)
            yield ("success" if len(goals) == 1 else phase), phase, f"goal/{index}"
    for target, sites in access.items():
        for site in sites:
            if drawer_level(site):
                node = f"access_{_identifier(target)}_{_identifier(site)}"
                yield node, node, f"access/{target}/{site}"


def _build_task_graph(suite, task, goals, *, source_access=None, access=None, destination_parents=None,
                initially_satisfied=(), handle_targets=None, support_goals=None, drawer_goals=None,
                placement_descent=None):
    """Bind native goals to single-gripper manipulation and operation phases."""
    lift_height = lift_height_for_task(suite, task)
    goals = _goals(goals)
    # Placement objectives require support and release; subsequent operations and the
    # complete benchmark use containment, so transient loss of floor contact
    # during closing does not invalidate the whole task.
    support_goals = set(support_goals) if support_goals is not None else {
        i for i, g in enumerate(goals) if g[0] == "in"
        and g[1].rsplit("_", 1)[0] == "white_yellow_mug"
        and g[2].startswith("microwave_") and g[2].endswith("_heating_region")}
    drawer_goals = set(drawer_goals) if drawer_goals is not None else {
        i for i, g in enumerate(goals) if g[0] == "in"
        and g[2].startswith(("wooden_cabinet_", "white_cabinet_"))
        and g[2].endswith(("_top_region", "_middle_region", "_bottom_region"))}
    settled_drawer_goals = drawer_goals if (suite, task) == SETTLED_DRAWER_TASK else set()
    moka_goals = {i for i, goal in enumerate(goals)
                  if (suite, task) == SETTLED_MOKA_TASK and goal[0] == "on"}
    moka_release_goals = {i for i, goal in enumerate(goals)
                          if (suite, task) in MOKA_RELEASE_TASKS and goal[0] == "on"
                          and goal[1].rsplit("_", 1)[0] == "moka_pot"}
    source_access, access = source_access or {}, access or {}
    destination_parents = destination_parents or {}
    initial = set(initially_satisfied)
    if not initial <= set(range(len(goals))):
        raise ValueError("Unknown initially satisfied goal")
    # Initially completed operations are maintained facts, not paid actions.
    maintained = {i for i in initial if goals[i][0] in {"open", "turnon", "turnoff"}} if any(
        g[0] in {"on", "in"} for g in goals) else set()
    # Opening initially closed access is a full operation, with the same
    # budget as one native operation or a complete pick-and-place branch.
    access_operations = sum(len(sites) for sites in access.values())
    budget = 1. / (len(goals) - len(maintained) + access_operations)
    goal_ids = tuple(_goal_id(i, goal) for i, goal in enumerate(goals)) if len(goals) > 1 else ("success",)
    conditions, nodes, weights, bound = [], [], {}, set()

    def condition(name, rule):
        conditions.append(Condition(name, rule))
        return name

    def add(node, weight):
        nodes.append(node)
        weights[node.id] = weight

    descent = condition("placement_descent", placement_descent) if placement_descent is not None else False

    def add_operation(node_id, phase_id, fact, description, evaluate, ready, *, credit=False, drawer=None, guarded=False):
        reach, contact = phase_id + "_reach", phase_id + "_contact"
        if guarded:
            evaluate = Ref(condition(node_id + "__verified", lambda s, p=fact: _flag(s, p + "/success")))
            completed_credit = Ref(node_id)
            credit = False
        else:
            full = condition(node_id + "__local_full", lambda s, p=fact: _value(s, p + "/quality") == 1.)
            completed_credit = Any(Ref(node_id), All(Ref(node_id, "eligible"), full), credit)
        add(Node(reach, lambda s, p=fact: _goal_reach(s, p), None,
                 _describe(f"Approach the {drawer} drawer handle" if drawer else
                           f"Approach the moving part for {description}"), requires=ready,
                 credit_if=Any(Ref(contact), completed_credit)), budget * .2)
        add(Node(contact, lambda s, p=fact: NodeValue(
                     float(_flag(s, p + "/operation_contact")), _flag(s, p + "/operation_contact")), None,
                 _describe(f"Grasp the {drawer} drawer handle" if drawer else
                           f"Contact the moving part for {description}"), requires=ready,
                 prepare_after=(reach,), progress_values=(0., 1.),
                 credit_if=completed_credit), budget * .1)
        add(Node(node_id, evaluate, None, _describe(description),
                 requires=ready, prepare_after=(contact,), credit_if=credit), budget * .7)

    def belongs(destination, container):
        return destination == container or destination_parents.get(destination) == container

    completed = {i: condition(goal_ids[i] if i in maintained else goal_ids[i] + "__native_success",
                              lambda s, p=f"goal/{i}": _flag(s, p + "/success"))
                 for i in range(len(goals))}
    containment = {i: condition(goal_ids[i] + "__containment", lambda s, p=f"goal/{i}",
                               drawer=i in settled_drawer_goals:
                               _flag(s, p + "/contained" if drawer else
                                     p + "/native_success" if p + "/native_success" in s.facts else p + "/success"))
                   for i in support_goals | settled_drawer_goals}
    final_goals = {i: containment[i] if i in containment else Ref(goal_ids[i]) for i in range(len(goals))}
    targets = tuple(dict.fromkeys(g[1] for g in goals if g[0] in {"on", "in"}))
    # Only L08/L09 permit wall/handle alternatives for mugs, including when
    # graphs are built offline. Moka handles guide reach without gating grasp.
    handle_targets = set(handle_targets) if handle_targets is not None else {
        target for target in targets if target.rsplit("_", 1)[0] in HANDLE_MUG_CATEGORIES
        and (suite, task) not in WALL_OR_HANDLE_MUG_TASKS}
    operation_after = {i: tuple(j for j, placed in enumerate(goals)
                               if placed[0] == {"close": "in", "turnon": "on"}[goal[0]]
                               and belongs(placed[2], goal[1]))
                       for i, goal in enumerate(goals)
                       if goal[0] in {"close", "turnon"} and i not in maintained
                       # L01 allows either order for its two conjunctive goals.
                       and not (goal[0] == "turnon" and (suite, task) == UNORDERED_STOVE_TASK)}
    pickup_operations = {target: tuple(i for i, operation in enumerate(goals)
                                      if operation[0] == "open" and i not in maintained
                                      and any(g[0] in {"on", "in"} and g[1] == target
                                              and belongs(g[2], operation[1]) for g in goals))
                         for target in targets}
    operations = {i for indices in pickup_operations.values() for i in indices}
    maintained_for = {target: All(*(Ref(goal_ids[i]) for i in maintained
                                    if any(g[0] in {"on", "in"} and g[1] == target
                                           and belongs(g[2], goals[i][1]) for g in goals)))
                      for target in targets}

    # Preserve BDDL indices while emitting nodes in physical dependency order.
    order = sorted(range(len(goals)), key=lambda i: 0 if i in operations else
                   2 if operation_after.get(i) else 1)
    for index in order:
        if index in maintained:
            continue
        pred, target, *destination = goals[index]
        node_id, fact = goal_ids[index], f"goal/{index}"
        if not destination:
            if operation_after.get(index):
                ready = All(*(final_goals[j] for j in operation_after[index]))
            else:
                ready = True
            drawer = drawer_level(target) if pred == "open" else None
            description = (f"Open the {drawer} drawer" if drawer
                           else f"{pred.capitalize()} {target} to its native threshold"
                           + (" using a gripper finger on the switch" if _stove_switch(target, pred) else ""))
            add_operation(node_id, _goal_id(index, goals[index]), fact, description,
                          lambda s, p=fact: _quality(s, p), ready, drawer=drawer,
                          guarded=_guarded_operation(target, pred))
            continue

        base, object_fact = _identifier(target), f"object/{target}"
        reach, grasp, lift = f"reach_{base}", f"grasp_{base}", f"lift_{base}"
        transport = f"transport_{base}"
        held_for_placement = Any(transport, descent) if descent else transport
        places = tuple(goal_ids[i] for i, g in enumerate(goals) if g[0] in {"on", "in"} and g[1] == target)
        # Current carrying or a valid destination fills earlier stage budgets.
        # Mere eligibility for partial placement is not pickup evidence.
        place_evidence = tuple(All(Ref(goal_ids[i], "eligible"), Any(completed[i], held_for_placement))
                               for i, g in enumerate(goals) if g[0] in {"on", "in"} and g[1] == target)
        if task == PUSH_TASK:
            add(Node(reach, lambda s, p=object_fact: _push_reach(s, p), None,
                     _describe(f"Approach {target} for pushing"),
                     credit_if=Ref(node_id)), budget * .2)
            add(Node(node_id, lambda s, p=fact: _quality(s, p), None,
                     _describe(f"Move {target} toward {destination[0]}"),
                     prepare_after=(reach,)), budget * .8)
            continue

        access_sites = tuple(access.get(target, ()))
        if target not in bound:
            bound.add(target)
            source_sites = tuple(source_access.get(target, ()))
            opened = {site: condition(f"open_{base}_{_identifier(site)}",
                                     lambda s, key=site: _flag(s, f"open/{key}"))
                      for site in dict.fromkeys((*source_sites, *access_sites))}
            extracted = False
            if source_sites:
                raised_from_source = condition(f"source_extracted_{base}", lambda s, p=object_fact: placement_ready(
                    _flag(s, p + "/grasp_contact"), _flag(s, p + "/external_support_contact"),
                    _value(s, p + "/height_gain"), minimum_height=lift_height))
                extracted = Any(raised_from_source, descent) if descent else raised_from_source
            destination_sites = {g[2] for g in goals if g[0] == "in" and g[1] == target}
            source_only = set(source_sites) - destination_sites
            # Once a payload is physically clear, closing its former container
            # cannot invalidate the current grasp/carry. Destination access and
            # explicit BDDL operation goals remain current hard requirements.
            pickup_ready = All(maintained_for[target],
                               Any(All(*(opened[site] for site in source_sites)), extracted),
                               *(opened[site] for site in access_sites if site not in source_only),
                               *(Ref(goal_ids[i]) for i in pickup_operations[target]))
            reach_ready = All(pickup_ready, *(opened[site] for site in source_sites))
            condition(f"source_clear_{base}",
                      lambda s, p=object_fact: not _flag(s, p + "/source_contact"))
            support_clear = condition(f"external_support_clear_{base}",
                                      lambda s, p=object_fact: not _flag(s, p + "/external_support_contact"))
            raised = condition(f"raised_{lift_height * 100:g}cm_{base}",
                               lambda s, p=object_fact: _value(s, p + "/height_gain") >= lift_height)
            condition(f"outside_pickup_region_{base}",
                      lambda s, p=object_fact: _flag(s, p + "/outside_pickup_region"))
            condition(transport, All(grasp, support_clear, raised))
            # Read physical destination facts, independently of placement's
            # construction ancestor lift. Microwave support and strict drawer
            # predicates remain in completed; release is not required here.
            arrived = condition(f"arrived_{base}", All(
                maintained_for[target],
                *(Ref(goal_ids[i]) for i in pickup_operations[target]),
                Any(*(completed[i] for i, g in enumerate(goals)
                      if g[0] in {"on", "in"} and g[1] == target))))
            branch_budget = budget * len(places)
            for site in access_sites:
                evidence = [Ref(goal_ids[i], "satisfied" if i in drawer_goals else "eligible") for i, g in enumerate(goals)
                            if g[0] == "in" and g[1:] == (target, site)]
                evidence.extend((Ref(reach, "eligible"), Ref(grasp, "eligible"), Ref(lift, "eligible")))
                prefix = f"access/{target}/{site}"
                access_id = f"access_{base}_{_identifier(site)}"
                drawer = drawer_level(site)
                description = f"Open the {drawer} drawer" if drawer else f"Open access to {target} through {site}"
                add_operation(access_id, access_id, prefix, description,
                              lambda s, p=prefix, key=site: NodeValue(
                                  _value(s, p + "/quality"), _flag(s, f"open/{key}")),
                              True, credit=Any(*evidence), drawer=drawer, guarded=drawer is not None)
            access_nodes = tuple(f"access_{base}_{_identifier(site)}" for site in access_sites)
            handle_required = target in handle_targets
            grasp_description = f"Grasp the handle of {target}" if handle_required else f"Grasp {target}"
            handle_description = " while contacting its handle" if handle_required else ""
            add(Node(reach, lambda s, p=object_fact: _goal_reach(s, p), None,
                     _describe(f"Approach {target}"), requires=reach_ready,
                     prepare_after=access_nodes,
                     credit_if=Any(Ref(grasp, "eligible"), Ref(lift, "eligible"), *place_evidence)),
                .2 * branch_budget)
            add(Node(grasp, lambda s, p=object_fact: NodeValue(
                         float(_flag(s, p + "/grasp_contact")), _flag(s, p + "/grasp_contact"),
                         _flag(s, p + "/grasp_contact")), None,
                     _describe(grasp_description),
                     requires=pickup_ready,
                     prepare_after=(reach,), progress_values=(0., 1.),
                     credit_if=Any(Ref(lift, "eligible"), *place_evidence)), .2 * branch_budget)
            # Preserve scoring for historical observations that lack episode evidence.
            descent_credit = All(descent, Any(*(Ref(place, "eligible") for place in places))) if descent else False
            lift_earned = object_fact + "/lift_earned"
            add(Node(lift, Any(transport, arrived), None,
                     _describe(f"Lift {target} {lift_height:g} meters without non-robot support{handle_description}"
                               " or place it at its destination"),
                     requires=Any(grasp, arrived), prepare_after=(grasp,),
                     progress_values=(0., 1.), credit_if=descent_credit,
                     adjust_credit=lambda s, _, current, key=lift_earned: s.facts.get(key, current)),
                .2 * branch_budget)

        destination_open = condition(node_id + "__destination_open",
                                     lambda s, p=fact: _flag(s, p + "/destination_open"))
        destination_nodes = ((f"access_{base}_{_identifier(destination[0])}",)
                             if destination[0] in access_sites else ())
        placement_evidence = completed[index]
        if index in moka_release_goals:
            # A later action can maintain an already placed pot with the gripper closed.
            at_destination = condition(node_id + "__geometry", lambda s, p=fact: _flag(
                         s, p + "/placement_geometry_satisfied" if p + "/placement_geometry_satisfied" in s.facts
                         else p + "/success"))
            add(Node(node_id + "__placed", Ref(at_destination), None, _describe(f"Keep {target} at its destination"),
                     prepare_after=(lift,), progress_values=(0., 1.)), 0.)
            # Keep approach credit when the held pot reaches the native region.
            placement_evidence = Any(completed[index], condition(node_id + "__raw_on",
                lambda s, p=fact: p + "/native_success" in s.facts and _flag(s, p + "/native_success")))
        if (suite, task) == TABLE_RELEASE_TASK and goals[index] == TABLE_RELEASE_GOAL:
            # A displaced carton resting on its destination table still has
            # meaningful location quality after release. Neither this evidence
            # nor its budget credit changes the exact native success predicate.
            supported = condition(node_id + "__destination_support", lambda s, p=fact:
                _flag(s, p + "/destination_support") if p + "/destination_support" in s.facts else False)
            placement_evidence = Any(completed[index], All(f"outside_pickup_region_{base}", supported))
        if index in drawer_goals:
            # Partial insertion alone is location evidence even after release;
            # it does not certify the pickup budgets.
            placement_evidence = Any(completed[index], condition(node_id + "__volume_entered",
                lambda s, p=fact: _value(s, p + "/inside_volume_fraction") > 0.))
        add(Node(node_id, lambda s, p=fact, release=target if index in support_goals else None:
                 _quality(s, p, release_target=release), None,
                 _describe(f"Place {target} with its bottom supported by the burner"
                           if index in moka_goals else
                           f"Place {target} on the stove"
                           if index in moka_release_goals else
                           (f"Place {target} inside {destination[0]} with bottom support")
                           if index in settled_drawer_goals else
                           (f"Place {target} inside {destination[0]}: 50% bottom-face approach, "
                            "25% collision-volume containment, 25% complete placement with floor contact")
                           if index in drawer_goals else f"Place {target} {pred} {destination[0]}"),
                 requires=All(maintained_for[target],
                              *(Ref(goal_ids[i]) for i in pickup_operations[target]),
                              Any(All(held_for_placement, destination_open), placement_evidence)),
                 prepare_after=(lift, *destination_nodes)), budget * .4)

    if len(goals) > 1:
        add(Node("success", All(*(final_goals[i] for i in range(len(goals)))), None, _describe("Satisfy all native task goals"),
                 prepare_after=tuple(n.id for n in nodes), progress_values=(0., 1.)), 0.)
    graph = TaskGraph(f"libero/{suite}/{task}", tuple(nodes), weights,
                     lambda s: all(_flag(s, f"goal/{i}/contained" if i in settled_drawer_goals else
                                        f"goal/{i}/native_success" if i in support_goals
                                        and f"goal/{i}/native_success" in s.facts else f"goal/{i}/success")
                                   for i in range(len(goals))),
                     task.replace("_", " "), conditions=tuple(conditions), objective="success")
    return graph


def libero_task(suite, task, goals, *, source_access=None, access=None, destination_parents=None,
                initially_satisfied=(), handle_targets=None, support_goals=None, drawer_goals=None):
    """Dispatch the four task families to their suite definitions."""
    bindings = dict(source_access=source_access, access=access,
                    destination_parents=destination_parents, initially_satisfied=initially_satisfied,
                    handle_targets=handle_targets, support_goals=support_goals, drawer_goals=drawer_goals)
    if suite == "libero_spatial":
        from .spatial import build_task
    elif suite == "libero_10":
        from .long import build_task
    elif suite == "libero_object":
        from .object import build_task
    elif suite == "libero_goal":
        from .goal import build_task
    else:
        # Preserve the existing generic path, including LIBERO-90 callers.
        return _build_task_graph(suite, task, goals, **bindings)
    return build_task(task, goals, **bindings)



# Runtime observation and Spatial state lifecycle.

def _object_grasp_contact(env, obj, required_geoms):
    category = getattr(obj, "category_name", None)
    return bilateral_grasp(env, obj.contact_geoms, required_geoms=required_geoms,
                           allow_palm=category not in BILATERAL_GRASP_CATEGORIES)


def gripper_closing_axis(env):
    """Read the line between the two actual fingerpads, not a guessed EEF axis."""
    import numpy as np

    model, data = env.sim.model, env.sim.data
    geoms = env.robots[0].gripper.important_geoms
    centers = []
    for side in ("left_fingerpad", "right_fingerpad"):
        ids = [model.geom_name2id(name) for name in geoms[side]]
        if not ids or min(ids) < 0:
            raise ValueError("Reach alignment requires both native fingerpad groups")
        centers.append(np.mean(np.asarray(data.geom_xpos)[ids], axis=0))
    return centers[0] - centers[1]


def workspace_collision_geoms(env):
    """Bind collision IDs under the native workspace body, including unnamed geoms."""
    model = env.sim.model
    # Kitchen BDDL uses main_table or kitchen_table; both native bodies are table.
    root = int(model.body_name2id("table" if env.workspace_name in {"main_table", "kitchen_table"}
                                 else env.workspace_name))
    if root <= 0:
        raise ValueError(f"Missing workspace body for {env.workspace_name!r}")

    def belongs(body):
        while body:
            if body == root:
                return True
            body = int(model.body_parentid[body])
        return False

    geoms = frozenset(index for index, body in enumerate(model.geom_bodyid)
                      if (model.geom_contype[index] or model.geom_conaffinity[index]) and belongs(int(body)))
    if not geoms:
        raise ValueError(f"No workspace collision geometry for {env.workspace_name!r}")
    return geoms


class LiberoTaskRuntime:
    """Read physical facts using an already-built graph and reset references."""

    _lift_earned: frozenset[str] = frozenset()
    _lift_targets: tuple[str, ...] = ()

    def __init__(self, environment, task, references):
        self.environment = environment
        self.task = task
        self.references = references
        self._operation_geoms = {}
        self._operation_states = {}
        self._switch_goals = tuple(
            goal for goal in getattr(references, "goals", ()) if _stove_switch(goal[1], goal[0].lower())
        )
        if task is not None:
            self._lift_targets = tuple(target for target in references.heights
                                       if f"lift_{_identifier(target)}" in task.weights)
            self._lift_height = lift_height_for_task(*task.id.split("/", 2)[1:])
        self._workspace_geoms = None
        self._robot_geoms = None

    def toppled_object(self, graph, metrics=None):
        """Find a toppled object supported by the table or burner without a grasp."""
        for target in self.references.heights:
            category = target.rsplit("_", 1)[0]
            if category not in PICKUP_TOPPLE_CATEGORIES or f"grasp_{_identifier(target)}" not in graph.weights:
                continue
            if metrics is None:
                env = self.environment.env.env
                obj = env.get_object(target)
                if _object_grasp_contact(env, obj, self.references.grasp_handles.get(target, ())):
                    continue
                facts = self._toppling_facts(env, obj, target, category)
            else:
                prefix = f"fact/object/{target}"
                if metrics[prefix + "/grasp_contact"]:
                    continue
                facts = {key: metrics.get(f"{prefix}/{key}", 0.)
                         for key in ("tabletop_toppled", "burner_toppled")}
            if facts["tabletop_toppled"] or facts.get("burner_toppled", 0.):
                return target
        return None

    def _toppling_facts(self, env, obj, target, category):
        import numpy as np

        rotation = np.asarray(env.sim.data.get_body_xmat(obj.root_body)).reshape(3, 3)
        if category in BOOK_CATEGORIES:
            # Measure the change from the book's original pose.
            rotation = rotation @ self.references.book_rotations[target].T
        values = upright_pose(rotation)
        values["workspace_support"] = float(self._workspace_contact(env, obj, active_support=True))
        values["tabletop_toppled"] = values["workspace_support"] * values["toppled"]
        if category == "moka_pot":
            burners = self.references.moka_burners.get(target)
            values["burner_support"] = float(bool(burners) and external_support_contact(
                env, obj, (), support_geoms=burners))
            values["burner_toppled"] = values["burner_support"] * values["toppled"]
        return values

    def _external_support_contact(self, env, obj):
        if self._robot_geoms is None:
            self._robot_geoms = robot_collision_geoms(env)
        return external_support_contact(env, obj, self._robot_geoms)

    def _workspace_contact(self, env, obj, *, supporting=False, active_support=False):
        # The standard kitchen arena has one named tabletop collider. Other
        # native arenas include unnamed colliders on child bodies.
        if env.workspace_name in {"main_table", "kitchen_table"} and not (supporting or active_support):
            return bool(env.check_contact(obj.contact_geoms, "table_collision"))
        if self._workspace_geoms is None:
            self._workspace_geoms = workspace_collision_geoms(env)
        if active_support:
            return external_support_contact(env, obj, (), support_geoms=self._workspace_geoms)
        return workspace_contact(env, obj, self._workspace_geoms, supporting=supporting)

    def _operation_facts(self, env, state, grip, predicate, visible_bodies=None):
        key = (state.object_name, predicate)
        if key not in self._operation_geoms:
            self._operation_geoms[key] = articulation_contact_geoms(env, state, predicate)
        parent = env.get_object(getattr(state, "parent_name", state.object_name))
        drawer_open = is_drawer_opening(parent, predicate)
        values = articulation_contact_facts(env, grip, self._operation_geoms[key],
                                          fingers_only=_stove_switch(state.object_name, predicate),
                                          both_fingers=drawer_open)
        if visible_bodies is not None:
            values["wrist_visible"] = float(not visible_bodies.isdisjoint(articulation_bodies(env, state)))
        initial = getattr(self.references, 'reach_references', {}).get(
            f'operation/{state.object_name}/{predicate}')
        return relative_reach(values, initial)

    def _operation_result(self, state, predicate, native, values, *, maintained=False):
        if not _guarded_operation(state.object_name, predicate):
            return
        native = bool(native)
        values["native_success"] = float(native)
        if not _stove_switch(state.object_name, predicate):
            values["success"] = float(native)
            return
        verified = self._verify_switch(state.object_name, predicate, native, bool(values["operation_contact"]),
                                       maintained=maintained)
        values["success"] = float(verified)
        values["native_quality"] = values["quality"]
        values["quality"] = float(verified)

    def _verify_switch(self, target, predicate, native, contact, *, maintained=False):
        key = (target, predicate)
        # The runtime is rebuilt at reset. The first read can accept an already-on stove.
        previous, verified = self._operation_states.get(key, (native, native and (maintained or predicate == "turnon")))
        verified = native and (verified or (not previous and contact))
        self._operation_states[key] = (native, verified)
        return verified

    def observe_switches(self):
        """Track finger contact at switch transitions between task evaluations."""
        if not self._switch_goals:
            return
        env = self.environment.env.env
        for goal in self._switch_goals:
            target, predicate = goal[1], goal[0].lower()
            native = native_goal_success(env, goal)
            geoms = self._operation_geoms[target, predicate]  # Bound by the reset observation.
            self._verify_switch(target, predicate, native, native and articulation_finger_contact(env, geoms))

    def _object_reach_facts(self, env, target, grip):
        import numpy as np

        references = self.references
        obj = env.get_object(target)
        pos = np.asarray(env.sim.data.get_body_xpos(obj.root_body))
        if target in references.top_reaches:
            ids = references.top_reaches[target]
            values = top_reach(env.sim, ids, pos, grip)
            if getattr(obj, "category_name", None) == "black_book":
                values.update(book_reach_orientation(env.sim, ids, gripper_closing_axis(env)))
        else:
            rotation = np.asarray(env.sim.data.get_body_xmat(obj.root_body)).reshape(3, 3)
            local = rotation.T @ (grip - pos)
            if target in references.push_plates:
                plate, destination = references.push_plates[target]
                goal_pos = np.asarray(env.object_states_dict[destination].get_geom_state()["pos"])
                values = plate.measure(local, rotation.T @ (goal_pos - pos))
            elif target in references.mugs:
                values = references.mugs[target].measure(local)
            elif target in references.handles:
                values = references.handles[target].measure(local, rotation.T @ gripper_closing_axis(env))
            else:
                values = references.rims[target].measure(local)
        initial = getattr(references, 'reach_references', {}).get(f'object/{target}')
        return relative_reach(values, initial)

    def observe(self):
        facts = self._read()
        earned = set(self._lift_earned)
        for target in self._lift_targets:
            prefix = f"object/{target}"
            if target not in earned and placement_ready(
                    facts[prefix + "/grasp_contact"], facts[prefix + "/external_support_contact"],
                    facts[prefix + "/height_gain"], minimum_height=self._lift_height):
                earned.add(target)
            facts[prefix + "/lift_earned"] = float(target in earned)
        self._lift_earned = frozenset(earned)
        return Snapshot(self.task.id, {}, facts)

    def _read(self):
        import numpy as np

        references = self.references
        env = self.environment.env.env
        grip = np.asarray(env.sim.data.get_site_xpos(env.robots[0].gripper.important_sites["grip_site"]))
        wrist_visibility = getattr(self.environment, "get_wrist_visible_bodies", None)
        visible_bodies = wrist_visibility() if wrist_visibility is not None else None
        facts = {"native_success": float(native_success(env))}
        moka_release = (self.environment.suite, self.environment.task) in MOKA_RELEASE_TASKS
        if moka_release:
            facts["robot/gripper_opening"] = float(self.environment.get_state().left_gripper.data.item())
        for target in references.heights:
            prefix = f"object/{target}"
            obj = env.get_object(target)
            pos = np.asarray(env.sim.data.get_body_xpos(obj.root_body))
            values = {**self._object_reach_facts(env, target, grip),
                      "grasp_contact": float(_object_grasp_contact(
                          env, obj, references.grasp_handles.get(target, ()))),
                      "gripper_contact": float(env.check_contact(env.robots[0].gripper, obj)),
                      "height_gain": float(pos[2] - references.heights[target]),
                      "external_support_contact": float(self._external_support_contact(env, obj)),
                      "source_contact": float(any(
                          self._workspace_contact(env, obj)
                          if source == env.workspace_name else bool(env.check_contact(obj, env.get_object(source)))
                          for source in references.sources[target])),
                      **references.pickup_regions[target].measure(pos)}
            if visible_bodies is not None:
                values["wrist_visible"] = float(env.sim.model.body_name2id(obj.root_body) in visible_bodies)
            values["access_open"] = float(all(env.object_states_dict[site].is_open()
                                              for site in references.source_access[target]))
            category = target.rsplit("_", 1)[0]
            if category in PICKUP_TOPPLE_CATEGORIES:
                values.update(self._toppling_facts(env, obj, target, category))
            facts.update({f"{prefix}/{key}": float(value) for key, value in values.items()})
            for site in dict.fromkeys((*references.source_access[target], *references.access[target])):
                state = env.object_states_dict[site]
                facts[f"open/{site}"] = float(state.is_open())
                if site in references.access[target]:
                    operation = self._operation_facts(env, state, grip, "open", visible_bodies)
                    operation["quality"] = articulation_quality(env, state, "open")
                    self._operation_result(state, "open", facts[f"open/{site}"], operation)
                    facts.update({f"access/{target}/{site}/{key}": value for key, value in operation.items()})
                    parent = env.get_object(getattr(state, "parent_name", site))
                    facts[f"access/{target}/{site}/gripper_contact"] = float(
                        env.check_contact(env.robots[0].gripper, parent))
        for index, goal in enumerate(references.goals):
            pred, target, *destination = goal
            pred = pred.lower()
            prefix = f"goal/{index}"
            facts[prefix + "/success"] = float(native_goal_success(env, goal))
            if destination:
                facts[prefix + "/quality"] = placement_quality(env, pred, target, destination[0])
                if ((self.environment.suite, self.environment.task) == TABLE_RELEASE_TASK
                        and (pred, target, destination[0]) == TABLE_RELEASE_GOAL):
                    facts[prefix + "/destination_support"] = float(
                        self._workspace_contact(env, env.get_object(target), supporting=True))
                if index in references.drawers:
                    facts[prefix + "/native_success"] = facts[prefix + "/success"]
                    facts.update({f"{prefix}/{key}": value
                                  for key, value in references.drawers[index].measure(env.sim).items()})
                if index in references.floor_supports:
                    support = references.floor_supports[index].measure(env.sim)
                    facts[prefix + "/native_success"] = facts[prefix + "/success"]
                    facts[prefix + "/success"] *= support["support_contact"]
                    facts[prefix + "/quality"] *= .5 + .5 * support["support_contact"]
                    facts.update({f"{prefix}/{key}": value for key, value in support.items()})
                if index in references.moka_placements:
                    placement = references.moka_placements[index].measure(
                        env.sim, native_success=facts[prefix + "/success"],
                        approach=facts[prefix + "/quality"],
                        gripper_opening=facts["robot/gripper_opening"])
                    facts.update({f"{prefix}/{key}": value for key, value in placement.items()})
                elif target.rsplit("_", 1)[0] == "moka_pot":
                    facts[prefix + "/native_success"] = facts[prefix + "/success"]
                    at_destination = facts[prefix + "/success"] and not facts[f"object/{target}/burner_toppled"]
                    if moka_release:
                        facts[prefix + "/placement_geometry_satisfied"] = float(at_destination)
                        at_destination = at_destination and facts["robot/gripper_opening"] > MOKA_RELEASE_OPENING
                    if not at_destination and facts[prefix + "/success"]:
                        facts[prefix + "/success"] = 0.
                        facts[prefix + "/quality"] = min(facts[prefix + "/quality"], .99)
                if pred == "on" and env.object_states_dict[destination[0]].object_state_type == "object":
                    a, b = (np.asarray(env.object_states_dict[name].get_geom_state()["pos"], dtype=float)
                            for name in (target, destination[0]))
                    contact = bool(env.object_states_dict[destination[0]].check_contact(env.object_states_dict[target]))
                    delta = a - b
                    placement = native_on_placement(float(np.linalg.norm(delta[:2])), float(delta[2]), float(contact))
                    facts.update({f"{prefix}/{key}": value for key, value in placement.items()})
                model = env.get_object(destination[0])
                facts[prefix + "/destination_open"] = float(
                    pred != "in" or not getattr(model, "joints", ())
                    or env.object_states_dict[destination[0]].is_open())
                if pred == "in" and drawer_level(destination[0]) and destination[0] in references.access[target]:
                    opened = facts[f"open/{destination[0]}"]
                    facts[prefix + "/destination_open"] = opened
                    facts[prefix + "/success"] *= opened
            else:
                state = env.object_states_dict[target]
                parent = env.get_object(getattr(state, "parent_name", target))
                facts[prefix + "/gripper_contact"] = float(env.check_contact(env.robots[0].gripper, parent))
                operation = self._operation_facts(env, state, grip, pred, visible_bodies)
                operation["quality"] = articulation_quality(env, state, pred)
                maintained = (index in getattr(references, "initially_satisfied", ())
                              and any(len(item) == 3 for item in references.goals))
                self._operation_result(state, pred, facts[prefix + "/success"], operation, maintained=maintained)
                facts.update({f"{prefix}/{key}": value for key, value in operation.items()})
        return facts


# BDDL binding and runtime construction.

@dataclass
class _References:
    goals: list = field(default_factory=list)
    heights: dict = field(default_factory=dict)
    rims: dict = field(default_factory=dict)
    handles: dict = field(default_factory=dict)
    mugs: dict = field(default_factory=dict)
    top_reaches: dict = field(default_factory=dict)
    push_plates: dict = field(default_factory=dict)
    book_rotations: dict = field(default_factory=dict)
    grasp_handles: dict = field(default_factory=dict)
    floor_supports: dict = field(default_factory=dict)
    moka_placements: dict = field(default_factory=dict)
    moka_burners: dict = field(default_factory=dict)
    drawers: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    access: dict = field(default_factory=dict)
    pickup_regions: dict = field(default_factory=dict)
    source_access: dict = field(default_factory=dict)
    destination_parents: dict = field(default_factory=dict)
    initially_satisfied: tuple = ()
    reach_references: dict = field(default_factory=dict)


def _bind_reach_references(environment, references):
    """Measure each reach target at the original episode state, without steps."""
    import numpy as np

    env = environment.env.env
    grip = np.asarray(env.sim.data.get_site_xpos(env.robots[0].gripper.important_sites['grip_site']))
    reader = LiberoTaskRuntime(environment, None, replace(references, reach_references={}))
    result = {f'object/{target}': reader._object_reach_facts(env, target, grip)
              for target in references.heights}
    operations = [(env.object_states_dict[target], pred.lower())
                  for pred, target, *destination in references.goals if not destination]
    operations.extend((env.object_states_dict[site], 'open')
                      for sites in references.access.values() for site in sites)
    for state, predicate in operations:
        key = f'operation/{state.object_name}/{predicate}'
        if key not in result:
            result[key] = reader._operation_facts(env, state, grip, predicate)
    return result


def _bind_bddl(environment):
    """Build reset references and the graph before injecting them into the runtime."""
    import numpy as np

    references = _References()
    env = environment.env.env
    references.goals = deepcopy(env.parsed_problem["goal_state"])
    _goals(references.goals)
    references.drawers = {i: drawer for i, goal in enumerate(references.goals)
                          if (drawer := DrawerPlacement.bind(env, goal)) is not None}
    if (environment.suite, environment.task) == SETTLED_DRAWER_TASK:
        references.drawers = {i: replace(drawer, supported_boundary=True)
                              for i, drawer in references.drawers.items()}
    references.floor_supports = {i: support for i, goal in enumerate(references.goals)
                                if (support := MicrowaveFloorSupport.bind(env, goal)) is not None}
    if (environment.suite, environment.task) == SETTLED_MOKA_TASK:
        references.moka_placements = {i: MokaBurnerPlacement.bind(env, goal)
                                      for i, goal in enumerate(references.goals) if goal[0].lower() == "on"}
    initially_satisfied = tuple(i for i, g in enumerate(references.goals)
                               if g[0].lower() not in {"on", "in"} and native_goal_success(env, g))
    for pred, target, *destination in references.goals:
        if not destination or target in references.heights:
            continue
        obj = env.get_object(target)
        position = env.sim.data.get_body_xpos(obj.root_body)
        references.heights[target] = float(position[2])
        if target.rsplit("_", 1)[0] in BOOK_CATEGORIES:
            references.book_rotations[target] = np.asarray(env.sim.data.get_body_xmat(obj.root_body)).reshape(3, 3).copy()
        category = getattr(obj, "category_name", None)
        wall_grasp = (environment.suite, environment.task) in WALL_OR_HANDLE_MUG_TASKS
        if category in HANDLE_MUG_CATEGORIES and not wall_grasp:
            references.grasp_handles[target] = mug_handle_geoms(obj)
        if category in {BLACK_BOWL_CATEGORY, "porcelain_mug"}:
            references.rims[target] = BowlRim.from_sim(env.sim, obj)
        elif category == "white_yellow_mug":
            if wall_grasp:
                references.mugs[target] = MugGraspRegion.from_sim(env.sim, obj)
            else:
                references.handles[target] = MugHandle.from_sim(
                    env.sim, obj, use_centroid=(environment.suite, environment.task) == MUG_HANDLE_CENTROID_TASK)
        elif category == "moka_pot":
            references.handles[target] = MokaHandle.from_sim(env.sim, obj)
        elif category == "plate" and environment.task == PUSH_TASK:
            references.push_plates[target] = (PlateReach.from_sim(env.sim, obj), destination[0])
        else:
            references.top_reaches[target] = collision_ids(env.sim.model, obj.contact_geoms)
        radius = references.rims[target].radius if category == BLACK_BOWL_CATEGORY else float(obj.horizontal_radius)
        references.pickup_regions[target] = PickupRegion.from_object_radius(position, radius)
        references.sources[target], references.access[target], references.source_access[target] = [], [], []
        for atom in env.parsed_problem["initial_state"]:
            if len(atom) != 3 or atom[0].lower() not in {"on", "in"} or atom[1] != target:
                continue
            region = env.parsed_problem["regions"].get(atom[2])
            references.sources[target].append(region["target"] if region else atom[2])
            model, state = env.get_object(atom[2]), env.object_states_dict.get(atom[2])
            if atom[0].lower() == "in" and getattr(model, "joints", ()) and state is not None:
                references.source_access[target].append(atom[2])
                if not state.is_open():
                    references.access[target].append(atom[2])
        for g in references.goals:
            if g[0].lower() != "in" or g[1] != target:
                continue
            model, state = env.get_object(g[2]), env.object_states_dict[g[2]]
            if getattr(model, "joints", ()) and not state.is_open() and g[2] not in references.access[target]:
                references.access[target].append(g[2])
    references.destination_parents = {g[2]: getattr(env.object_states_dict[g[2]], "parent_name", g[2])
                                      for g in references.goals if g[0].lower() in {"on", "in"}}
    for index, (pred, target, *destination) in enumerate(references.goals):
        if pred.lower() != "on" or target.rsplit("_", 1)[0] != "moka_pot":
            continue
        parent = references.destination_parents[destination[0]] or destination[0]
        if parent.startswith(("flat_stove_", "stove_")):
            placement = references.moka_placements.get(index)
            burner = placement.burner if placement else moka_burner_geom(env, env.get_object(parent))
            references.moka_burners.setdefault(target, set()).add(burner)
    references.initially_satisfied = initially_satisfied
    curriculum = getattr(environment, "curriculum_progress", None)
    if curriculum:
        if len(references.heights) != 1:
            raise ValueError("Curriculum references require exactly one manipulated object")
        target = next(iter(references.heights))
        references.heights[target] = _number(curriculum["reference_height"], "curriculum reference height")
        references.pickup_regions[target] = replace(references.pickup_regions[target],
            origin_xy=tuple(_vector(curriculum["reference_position"], 3)[:2]))
        if curriculum["stage"] != "full_start" and not _object_grasp_contact(
                env, env.get_object(target), references.grasp_handles.get(target, ())):
            raise ValueError("Curriculum grasp annotation has no valid grasp contact in restored state")
    references.reach_references = _bind_reach_references(environment, references)
    return references


def build_runtime(environment):
    """Bind every suite from its parsed BDDL through one graph and fact reader."""
    reference = getattr(environment, "task_reference_state", None)
    if reference is None:
        references = _bind_bddl(environment)
    else:
        # Bind access, initial maintenance and every object's geometric baseline
        # at the original episode state, then return to the chosen mid-start.
        import numpy as np

        current = environment.env.get_sim_state().copy()
        try:
            environment.env.set_state(np.asarray(reference))
            environment.env.env.sim.forward()
            references = _bind_bddl(environment)
        finally:
            environment.env.set_state(current)
            environment.env.env.sim.forward()
    task = libero_task(environment.suite, environment.task, references.goals,
                       source_access=references.source_access, access=references.access,
                       destination_parents=references.destination_parents,
                       initially_satisfied=references.initially_satisfied,
                       handle_targets=references.grasp_handles,
                       support_goals=references.floor_supports, drawer_goals=references.drawers)
    from .spatial import LiberoSpatialRuntime

    runtime = LiberoSpatialRuntime if environment.suite == "libero_spatial" else LiberoTaskRuntime
    return runtime(environment, task, references)
