"""Multi-placement task bindings, whole-object assignments and support chains."""

from copy import deepcopy
from itertools import permutations
import numpy as np

from .rules.nodes import evaluate_fact, revoke_support
from .rules.placement import Goal
from .rules.predicates import check, leaves, orientation_error

TASKS = ("make_toast", "stack_bowls", "organize_table", "fill_egg_holder", "put_bottles_into_dustbin")
ORIENTATION = {"is_axis_up", "is_axis_aligned"}


def bind_toast_goals(root, flat):
    options = {}
    slot_groups = [group for group in root if isinstance(group, list)
                   and any(s[0] == "is_pointA_in_B_functional_bbox" for s in leaves(group))]
    if len(slot_groups) != 2:
        raise ValueError("Expected two native toaster slots")
    for group in slot_groups:
        for candidate in group:
            region, height = candidate
            if region[0] != "is_pointA_in_B_functional_bbox" or height[0] != "is_A_point_above_B_point_by_z_range":
                raise ValueError("Unsupported bread slot conditions")
            label, target = region[1]["label_A"], region[1]["label_B"]
            slot = region[1]["B_functional_tag"]
            if slot not in {"toast_slot1", "toast_slot2"} or height[1]["label_A"] != label or height[1]["label_B"] != target:
                raise ValueError("Mismatched native bread slot")
            axes = [s for s in flat if s[0] == "is_axis_up" and s[1]["label"] == label]
            if not axes:
                raise ValueError("Missing bread orientation alternatives")
            options.setdefault(label, {})[slot] = Goal(target, candidate, [axes])
    if len(options) != 4 or any(set(v) != {"toast_slot1", "toast_slot2"} for v in options.values()):
        raise ValueError("Expected four interchangeable native bread slices")
    inventory = [s for s in root if isinstance(s, list) and all(x[0] == "is_axis_up" for x in s)]
    inventory += [s for s in root if isinstance(s, tuple) and s[0] == "is_N_A_in_B"]
    if len(inventory) != 5:
        raise ValueError("Missing native remaining-bread constraint")
    return options, inventory


def bind_stack_goals(flat):
    options = {}
    stacks = [s for s in flat if s[0] == "is_stacked"]
    if len(stacks) != 1 or stacks[0][1]["in_order"]:
        raise ValueError("Expected one unordered native bowl stack")
    args = stacks[0][1]
    labels = args["label_list"]
    if len(labels) != 3 or len(set(labels)) != 3:
        raise ValueError("Expected three distinct bowls")
    axes = {s[1]["label"]: s for s in flat if s[0] == "is_axis_up" and isinstance(s[1]["label"], str)}
    base = [s for s in flat if s[0] == "is_axis_up" and callable(s[1]["label"])]
    if len(base) != 1 or set(axes) != set(labels):
        raise ValueError("Missing native base-bowl orientation")
    base_axis = base[0]
    for upper, lower in permutations(labels, 2):
        pair = ("is_stacked", dict(args, label_list=[lower, upper], in_order=True))
        options.setdefault(upper, {})[lower] = Goal(lower, [pair], [axes[upper], axes[lower]])
    return options, base_axis


def bind_placement_goals(task, flat):
    options = {}
    spatial = {"is_A_in_B", "is_A_point_above_B_point_by_z_range", "is_A_on_B_bottom",
               "is_A_bbox_cover_rect_region", "is_A_up_B", "is_AB_xy_distance_within_threshold"}
    for name, args in flat:
        if name not in spatial:
            continue
        label = args["label_A"]
        options.setdefault(label, {})
    expected = 4
    if len(options) != expected:
        raise ValueError(f"Expected {expected} native objects for {task}")
    for label in options:
        specs = [s for s in flat if s[0] in spatial and s[1]["label_A"] == label]
        targets = {s[1]["label_B"] for s in specs if s[1].get("label_B")}
        if len(targets) > 1:
            raise ValueError("Ambiguous native placement destination")
        target = next(iter(targets), None)
        axes = [s for s in flat if s[0] in ORIENTATION and s[1].get("label_A", s[1].get("label")) == label]
        options[label]["place"] = Goal(target, specs, axes, surface=target is None)
    return options


def certify_container_support(runtime, candidates, contacts):
    """A bottle may settle on another bottle already supported by the bin.

    Start with measured bin contacts, then follow upward peer forces. Cycles,
    hovering piles and objects outside the native goal cannot certify support.
    """
    settled = {label for label, options in candidates.items() if options["place"]["placed"]}
    for _ in candidates:
        added = set()
        for label, options in candidates.items():
            if label in settled:
                continue
            fact = options["place"]
            forces, _ = contacts[label]
            for support_label in sorted(settled):
                lower = candidates[support_label]["place"]
                if lower["destination"] != fact["destination"]:
                    continue
                force = np.sum([forces[p] for p in runtime.contacts.object_paths[support_label]], axis=0)
                if force[2] <= 1e-4 or force[2] < .5*np.linalg.norm(force):
                    continue
                measured = dict(fact["measured"], target_support=True)
                value = evaluate_fact(runtime, label, measured, fact["arm"], fact["destination"])
                if value["placed"]:
                    options["place"] = value
                    added.add(label)
                    break
        if not added:
            break
        settled.update(added)


def select_assignment(runtime, candidates, parser, contacts, velocities):
    """Select one whole feasible assignment; never cherry-pick its phases."""
    goals = runtime.special
    labels = tuple(goals.options)
    chosen = {}
    if runtime.name == "make_toast":
        a, b = max(permutations(labels, 2), key=lambda pair:
                   candidates[pair[0]]["toast_slot1"]["progress"] + candidates[pair[1]]["toast_slot2"]["progress"])
        chosen = {"toast_slot1": candidates[a]["toast_slot1"], "toast_slot2": candidates[b]["toast_slot2"]}
    elif runtime.name == "stack_bowls":
        alternatives = []
        for bottom, middle, top in permutations(labels):
            first = deepcopy(candidates[middle][bottom])
            second = candidates[top][middle]
            args = dict(goals.base_axis[1], label=bottom, label_args=None)
            base_spec = (goals.base_axis[0], args)
            # A valid stack starts on an external support, with a released,
            # stationary bottom bowl. A held tower is not a settled placement.
            forces, net = contacts[bottom]
            robot_paths = [p for paths in runtime.contacts.robot_paths.values() for p in paths]
            no_robot = all(np.linalg.norm(forces[p]) <= 1e-4 for p in robot_paths)
            support = net - np.sum([forces[p] for p in robot_paths], axis=0)
            velocity = velocities[bottom]
            base_ready = (check(parser, base_spec) and no_robot and support[2] > 1e-4
                          and np.linalg.norm(velocity["linear"]) <= .02
                          and np.linalg.norm(velocity["angular"]) <= .15)
            # Include the strict bottom orientation in alignment as well as
            # in placement certification; no reset-time orientation latch.
            measured = dict(first["measured"])
            measured["target_orientation_error_rad"] = max(measured["target_orientation_error_rad"],
                                                              orientation_error(parser, [base_spec]))
            measured["target_support"] &= bool(base_ready)
            first = evaluate_fact(runtime, middle, measured, first["arm"], first["destination"])
            if not first["placed"]:
                second = revoke_support(runtime, second)
            alternatives.append((first["progress"]+second["progress"], bottom, first, second))
        _, bottom, first, second = max(alternatives, key=lambda a: a[0])
        chosen = {"stack_1": first, "stack_2": second}
    facts = {label: max(options.values(), key=lambda f: f["progress"]) for label, options in candidates.items()}
    # Diagnostic object facts use the same branch as any budgeted assignment.
    for fact in chosen.values():
        facts[fact["object_id"]] = fact
    facts.update(chosen)
    if goals.joint is not None:
        key = "press_lever" if runtime.name == "make_toast" else "close_lid"
        facts[key] = goals.terminal_fact(parser)
        if not bool(runtime.env.success[runtime.env_index]):
            facts[key].update(progress=0., satisfied=False)
    if runtime.name == "make_toast":
        facts["bread_inventory_ready"] = check(parser, goals.inventory, op="and")
    return facts
