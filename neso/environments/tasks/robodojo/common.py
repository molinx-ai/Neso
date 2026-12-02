"""Shared RoboDojo task graphs, reset bindings and physical fact runtime."""

from copy import deepcopy
from itertools import permutations
import hashlib
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from ..core import All, Any, Condition, Node, NodeValue, Snapshot, TaskGraph
from . import long, pickup
from .long import (bind_placement_goals, bind_stack_goals, bind_toast_goals,
                   certify_container_support, select_assignment)
from .native.progress import ROOT_TASKS
from .native.replay import ReplayRuntime
from .pickup import bind_pickup_goals
from .transfer import equation_bindings
from .rules.contacts import Contacts, contact_flags
from .rules.nodes import ObjectPotential, PHASE_WEIGHTS, PICKUP_WEIGHTS, evaluate_fact
from .rules.push import PushPotential, PUSH_WEIGHTS
from .rules.placement import bbox_world, equation_goal, geometry, goal_distance, joint_fraction
from .rules.predicates import check, copy_spec, isolated_parser, leaves, orientation_error
from .rules.reach import REACH_TOLERANCE, reach_quality, surface_distance
from .rules.reach_targets import TARGET_TASKS, TARGET_REACH_TOLERANCE, prepare_reach_targets
from .rules.utils import array

VERSION = "robodojo.physical.v6"


TASKS = (
    "general_pickup", "solve_equation", "make_toast", "pack_objects_into_box",
    "stack_bowls", "classify_objects_by_language", "organize_table",
    "fill_egg_holder", "classify_objects", "put_bottles_into_dustbin",
)
NATIVE_BENCHMARK_TASKS = ROOT_TASKS
NATIVE_BENCHMARK_MODE = "native_benchmark"


SPECIAL_TASKS = frozenset((*pickup.TASKS, *long.TASKS))


def normalize_process_config(config):
    """Normalize physical training and native benchmark configurations."""
    result = deepcopy(config)
    mode = result.pop("reward_mode", "physical")
    if mode == NATIVE_BENCHMARK_MODE:
        if result:
            raise ValueError(f"Unknown RoboDojo native benchmark options: {sorted(result)}")
        return {"reward_mode": mode}
    if mode != "physical":
        raise ValueError(f"Unknown RoboDojo reward mode: {mode!r}")
    unknown = result.keys() - {"lift_height"}
    if unknown:
        raise ValueError(f"Unknown RoboDojo physical process options: {sorted(unknown)}")
    lift_height = float(result.get("lift_height", .05))
    if not math.isfinite(lift_height) or lift_height <= 0:
        raise ValueError("lift_height must be positive")
    return result


def build_graph(name, labels, instruction):
    labels = tuple(labels)
    if name not in TASKS or not labels or len(set(labels)) != len(labels):
        raise ValueError("Unsupported task or nonunique/empty RoboDojo object inventory")
    nodes, conditions, weights, groups = [], [], {}, {}

    def branch(prefix, select, budget, *, pickup=False, after=()):
        held, placed = prefix + "__held", prefix + "__placed"
        conditions.extend((
            Condition(held, lambda s: bool(select(s)["held"])),
            Condition(placed, lambda s: bool(select(s)["placed"])),
        ))
        phases = PICKUP_WEIGHTS if pickup else PHASE_WEIGHTS
        ids = {phase: prefix + "__" + phase for phase in phases}
        satisfied = {"reach": "reached", "grasp": "held", "lift": "lifted", "place": "placed"}
        descriptions = {
            "reach": (f"Approach the designated reach target on {prefix}." if name in TARGET_TASKS
                      else f"Approach {prefix} with the fingertips pointing down."),
            "grasp": f"Grasp {prefix} with both finger pads.",
            "lift": f"Lift {prefix} clear of its support.",
            "place": f"Place and release {prefix} at its native destination.",
        }
        previous = after
        for phase, weight in phases.items():
            def value(state, phase=phase):
                f = select(state)
                return NodeValue(float(f[phase]), bool(f[satisfied[phase]]))

            # Dependencies describe construction/scope, not a requirement to
            # keep the tool near its reset pickup point while transporting.
            credit = Any(held, placed) if phase == "reach" else placed if phase in {"grasp", "lift"} else False
            nodes.append(Node(ids[phase], value, None,
                              lambda s, done, p=phase: descriptions[p],
                              prepare_after=previous, credit_if=credit))
            weights[ids[phase]] = budget * weight
            previous = (ids[phase],)
        transfer = prefix + ("__pickup" if pickup else "__transfer")
        final_phase = "lift" if pickup else "place"
        nodes.append(Node(transfer, lambda s: NodeValue(float(select(s)["progress"]),
                                                      bool(select(s)[satisfied[final_phase]])),
                          None, lambda s, done: f"Pick up {prefix}." if pickup else f"Pick up and place {prefix}.",
                          prepare_after=(ids[final_phase],)))
        weights[transfer] = 0.
        groups[transfer] = tuple(ids.values())

    alternatives = name in {"solve_equation", "make_toast", "stack_bowls"}
    object_budget = .9 if name == "fill_egg_holder" else 1.
    for label in labels:
        if name == "organize_table" and label == "keyboard":
            pushed = label + "__pushed"
            contacted = label + "__contacted"
            conditions.extend((Condition(pushed, lambda s: bool(s.facts["keyboard"]["pushed"])),
                               Condition(contacted, lambda s: bool(s.facts["keyboard"]["contacted"]))))
            ids = {phase: label + "__" + phase for phase in PUSH_WEIGHTS}
            facts = {"reach": "reached", "contact": "contacted", "push": "pushed"}
            descriptions = {"reach": "Approach the centre of the keyboard surface opposite the pushing direction.",
                            "contact": "Establish finger contact with the supported keyboard.",
                            "push": "Push the keyboard into the frame, release contact and let it settle."}
            previous = ()
            for phase, weight in PUSH_WEIGHTS.items():
                nodes.append(Node(ids[phase], lambda s, p=phase: NodeValue(float(s.facts["keyboard"][p]),
                                  bool(s.facts["keyboard"][facts[p]])), None,
                                  lambda s, done, p=phase: descriptions[p], prepare_after=previous,
                                  credit_if=Any(contacted, pushed) if phase == "reach" else pushed if phase == "contact" else False))
                weights[ids[phase]] = weight / len(labels)
                previous = (ids[phase],)
            transfer = label + "__transfer"
            nodes.append(Node(transfer, lambda s: NodeValue(float(s.facts["keyboard"]["progress"]),
                              bool(s.facts["keyboard"]["pushed"])), None,
                              lambda s, done: "Push the keyboard into its native frame.", prepare_after=(ids["push"],)))
            weights[transfer] = 0.
            groups[transfer] = tuple(ids.values())
            continue
        branch(label, lambda s, k=label: s.facts[k],
               0. if alternatives else object_budget / len(labels), pickup=name == "general_pickup")
    if name == "solve_equation":
        # Some equations have several valid operators or duplicate digits.
        # Choose one COMPLETE branch, never the best stage from different tiles.
        def selected(s):
            return s.facts[max(labels, key=lambda k: s.facts[k]["progress"])]

        branch("answer", selected, 1.)
    elif name in {"make_toast", "stack_bowls"}:
        slots = ("toast_slot1", "toast_slot2") if name == "make_toast" else ("stack_1", "stack_2")
        for i, slot in enumerate(slots):
            branch(slot, lambda s, k=slot: s.facts[k], .4 if name == "make_toast" else .5,
                   after=("stack_1__transfer",) if name == "stack_bowls" and i else ())
    if name in {"make_toast", "fill_egg_holder"}:
        key = "press_lever" if name == "make_toast" else "close_lid"
        predecessors = ("toast_slot1", "toast_slot2") if name == "make_toast" else labels
        requirements = [p + "__placed" for p in predecessors]
        if name == "make_toast":
            conditions.append(Condition("bread_inventory_ready", lambda s: bool(s.facts["bread_inventory_ready"])))
            requirements.append("bread_inventory_ready")
        nodes.append(Node(key, lambda s, k=key: NodeValue(float(s.facts[k]["progress"]),
                                                         bool(s.facts[k]["satisfied"])),
                          None, lambda s, done, k=key: k.replace("_", " ").capitalize() + ".",
                          requires=All(*requirements),
                          prepare_after=tuple(p + "__transfer" for p in predecessors)))
        weights[key] = .2 if name == "make_toast" else .1
    nodes.append(Node("full", lambda s: NodeValue(float(bool(s.facts["native_success"])),
                                                  bool(s.facts["native_success"])),
                      None, lambda s, done: instruction, prepare_after=tuple(n.id for n in nodes)))
    weights["full"] = 0.
    return TaskGraph("robodojo/" + name, tuple(nodes), weights,
                     lambda s: bool(s.facts["native_success"]), instruction,
                     groups=groups, conditions=tuple(conditions), objective="full")


class TaskGoals:
    """Bind one reset's task-specific targets and articulation references."""

    def __init__(self, task, root, parser, index):
        self.task, self.index = task, index
        root = copy_spec(root)
        flat = list(leaves(root))
        self.options, self.joint, self.inventory, self.base_axis = {}, None, [], None
        self.required_lift = None
        if task == "general_pickup":
            self.options, self.required_lift = bind_pickup_goals(root, index)
        elif task == "make_toast":
            self.options, self.inventory = bind_toast_goals(root, flat)
        elif task == "stack_bowls":
            self.options, self.base_axis = bind_stack_goals(flat)
        else:
            self.options = bind_placement_goals(task, flat)
        if task in {"make_toast", "fill_egg_holder"}:
            joints = [s for s in flat if s[0] == "is_joint_position_above_ratio"]
            if len(joints) != 1:
                raise ValueError("Missing native finishing articulation")
            self.joint = joints[0]
            self.initial_joint = joint_fraction(parser, self.joint, index)
        self.bindings = {k: next(iter(v.values())).target for k, v in self.options.items()}
        self.targets = tuple(dict.fromkeys(g.target for v in self.options.values() for g in v.values() if g.target))

    def terminal_fact(self, parser):
        ratio = joint_fraction(parser, self.joint, self.index)
        threshold = float(self.joint[1]["percentage"])
        satisfied = check(parser, self.joint)
        scale = threshold-self.initial_joint
        progress = float(np.clip((ratio-self.initial_joint)/scale, 0., 1.)) if scale > 1e-9 else float(satisfied)
        return dict(progress=progress, satisfied=satisfied, joint_ratio=ratio, initial_joint_ratio=self.initial_joint)


def warmup(env):
    """Prime new native contact views once before reading reset baselines."""
    env.sim_step(render=False)


def verify_replay_feedback(expected, actual, labels):
    """Check measured endpoint equivalence, including velocity and predicates."""
    # Preserve the established velocity tolerances (m/s and rad/s), independently
    # of the removed grasp/placement duration gates.
    limits = {"linear": 1. / 240., "angular": 1. / 24.}
    errors = {}
    predicates = ("left_finger_object_contact", "right_finger_object_contact",
                  "jaw_width_matches_object", "external_contact", "contact_in_grasp_region",
                  "target_support", "fully_released", "gripper_open", "native_containment",
                  "category_compatible", "native_orientation", "alive")
    if expected["verified_facts"]["native_success"] != actual.facts["native_success"]:
        raise ValueError("Replay native terminal predicate mismatch")
    for label in labels:
        errors[label] = {}
        for kind, tolerance in limits.items():
            before = array(expected["velocities"][label][kind], (3,))
            after = array(actual.payload["velocities"][label][kind], (3,))
            error = float(np.linalg.norm(before - after))
            errors[label][kind] = error
            if error > tolerance:
                raise ValueError(f"Replay velocity mismatch: {label}/{kind}; error={error}, bound={tolerance}")
            # Never accept jitter across the live placement stability boundary.
            cutoff = .02 if kind == "linear" else .15
            if (np.linalg.norm(before) <= cutoff) != (np.linalg.norm(after) <= cutoff):
                raise ValueError(f"Replay stability predicate mismatch: {label}/{kind}")
        old, new = expected["verified_facts"][label], actual.facts[label]
        for key in ("held", "placed", "supported_goal", "reached", "lifted", "destination", "arm"):
            if old[key] != new[key]:
                raise ValueError(f"Replay verification mismatch: {label}/{key}")
        for key in predicates:
            if old["measured"][key] != new["measured"][key]:
                raise ValueError(f"Replay physical fact mismatch: {label}/{key}")
        for key in ("contacted", "pushed"):
            if key in old or key in new:
                if old.get(key) != new.get(key):
                    raise ValueError(f"Replay pushing fact mismatch: {label}/{key}")
        for key in ("progress", "reach", "grasp", "lift", "place", "contact", "push"):
            if key not in old and key not in new:
                continue
            if abs(old[key] - new[key]) > 1e-4:
                raise ValueError(f"Replay potential mismatch: {label}/{key}")
    old_facts, new_facts = expected["verified_facts"], actual.facts
    for key in ("toast_slot1", "toast_slot2", "stack_1", "stack_2", "press_lever", "close_lid",
                "bread_inventory_ready"):
        if (key in old_facts) != (key in new_facts):
            raise ValueError(f"Replay goal inventory mismatch: {key}")
        if key not in old_facts:
            continue
        old, new = old_facts[key], new_facts[key]
        if key == "bread_inventory_ready":
            if old != new:
                raise ValueError("Replay remaining bread mismatch")
            continue
        fields = ("object_id", "destination", "reached", "held", "lifted", "placed") if key.startswith(("toast_", "stack_")) else ("satisfied",)
        if any(old[field] != new[field] for field in fields):
            raise ValueError(f"Replay goal binding or predicate mismatch: {key}")
        numeric = ("progress", "reach", "grasp", "lift", "place") if "object_id" in old else ("progress", "joint_ratio", "initial_joint_ratio")
        if any(abs(old[field]-new[field]) > 1e-4 for field in numeric):
            raise ValueError(f"Replay goal measurement mismatch: {key}")
    return errors


class PhysicalRuntime(ReplayRuntime):
    def __init__(self, backend):
        self.backend, self.env, self.name = backend, backend.env, backend.task
        self.env_index = getattr(backend, "env_index", 0)
        if self.name not in TASKS:
            raise ValueError(f"Physical RoboDojo rewards do not support {self.name}")
        self.config = normalize_process_config(backend.process_config)
        self.lift_height = float(self.config.get("lift_height", .05))
        if not math.isfinite(self.lift_height) or self.lift_height <= 0:
            raise ValueError("lift_height must be positive")
        self.rm = self.env.reward_manager
        self.parser = self.rm.func_parser
        self.layout = self.parser.layout_manager
        self.root_checks = copy_spec(self.rm.check_list[self.env_index])
        if len(self.root_checks) != 1 or self.rm.final_check_list[self.env_index] or self.rm.trigger_check_list[self.env_index]:
            raise ValueError("Expected one registered static native terminal condition")
        self.equation = None
        self.special = None
        if self.name in SPECIAL_TASKS:
            self.categories = {}
            self.special = TaskGoals(self.name, self.root_checks[0], self.parser, self.env_index)
            self.bindings, targets = self.special.bindings, self.special.targets
            if self.special.required_lift is not None:
                self.lift_height = self.special.required_lift
        elif self.name == "solve_equation":
            self.categories = {}
            self.equation = equation_bindings(self.root_checks[0])
            self.bindings = {label: spec["target"] for label, spec in self.equation.items()}
            targets = list(dict.fromkeys(self.bindings.values()))
        elif self.name.startswith("classify_objects"):
            self.categories = {
                label: i for i in range(3)
                for label in self.parser.get_label_by_prefix(f"cat{i}")[self.env_index]
            }
            if set(self.categories.values()) != {0, 1, 2}:
                raise ValueError("All three native categories must have objects")
            self.bindings = {label: f"basket{category}" for label, category in self.categories.items()}
            targets = [f"basket{i}" for i in range(3)]
        else:
            self.categories = {}
            self.bindings = {k: "box" for k in ("car", "electric_toothbrush", "hammer", "shoe")}
            targets = ["box"]
        self.objects = {label: self.object(label) for label in self.bindings}
        self.destinations = {label: self.object(label) for label in targets}
        self.reset_identity = hashlib.sha256(json.dumps(
            self.env.seed_manager.get_seed_scene_info(backend._process_layout),
            sort_keys=True, allow_nan=False,
        ).encode()).hexdigest()
        self.initial = {label: self.pose(label) for label in self.bindings}
        self.meshes = {}
        origin = array(self.env.sim.scene.env_origins[self.env_index], (3,))
        for label, obj in self.objects.items():
            world, *_ = obj.sample_mesh_vertices()
            world = array(world)
            if world.ndim != 2 or world.shape[1] != 3 or len(world) < 3:
                raise ValueError(f"Missing native mesh geometry: {label}")
            pose = self.initial[label]
            self.meshes[label] = Rotation.from_quat(pose[3:], scalar_first=True).inv().apply(
                world - origin - pose[:3],
            )
        self.robots, roots, self.fingers = {}, {}, {}
        from pxr import UsdPhysics
        from isaacsim.core.utils.stage import get_current_stage
        stage = get_current_stage()
        for side in ("left", "right"):
            robot = self.env.robot_manager.get_robot_by_arm_name(side + "_arm")
            if robot.robot_name != "x5":
                raise ValueError("Physical rewards require the reviewed dual ARX X5")
            self.robots[side] = robot
            root = robot.SceneCfg.prim_path.replace("{ENV_REGEX_NS}", f"/World/envs/env_{self.env_index}")
            root = root.replace("/World/envs/env_.*", f"/World/envs/env_{self.env_index}")
            roots[side] = root
            fingers = []
            for name in robot.gripper_joints_name:
                candidates = [p for p in stage.Traverse() if p.GetName() == name
                              and str(p.GetPath()).startswith(root + "/")
                              and p.IsA(UsdPhysics.Joint)]
                if len(candidates) != 1:
                    raise ValueError(f"Cannot uniquely resolve X5 finger joint: {root}/{name}")
                bodies = UsdPhysics.Joint(candidates[0]).GetBody1Rel().GetTargets()
                if len(bodies) != 1:
                    raise ValueError("Finger joint must name exactly one child body")
                fingers.append(str(bodies[0]))
            if len(set(fingers)) != 2:
                raise ValueError("Need two distinct physical finger links")
            self.fingers[side] = fingers
        self.push_labels = {"keyboard"} if self.name == "organize_table" else set()
        self.reach_targets = prepare_reach_targets(self)
        self.initial_push_errors = {}
        self.contacts = Contacts(self.objects, roots, self.destinations, env_idx=self.env_index,
                                 peer_support=self.name == "put_bottles_into_dustbin")
        self.dt = float(self.env.sim.step_dt)
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Native physics timestep must be positive")
        self.engines = {label: (PushPotential if label in self.push_labels else ObjectPotential)(
            label, (self.name + "_goal" if self.special is not None else
                    f"category_{self.categories[label]}" if self.categories else self.bindings[label]),
            orientation_required=not bool(self.categories),
        ) for label in self.bindings}
        # Freeze each arm's approach reference at reset, before any policy action.
        initial_arms = self.arms()
        self.initial_distances = {
            label: {side: (self.reach_targets[label].target(self.initial[label]).measure(self.tcp(initial_arms[side])[:3])[0]
                           if label in self.reach_targets else
                           surface_distance(self.meshes[label], self.initial[label],
                                            [self.tcp(initial_arms[side])[:3]]))
                    for side in self.robots}
            for label in self.bindings
        }
        self.task = build_graph(self.name, tuple(self.bindings), str(self.env.obs_manager.instruction[self.env_index]))
        self._cached = None
        self._last_observation = None
        if getattr(self.backend, "_shared_slot", None) is None:
            warmup(self.env)

    def object(self, label):
        name = self.layout.get_instance_name(env_idx=self.env_index, label=label)
        obj = self.layout.get_scene_object(env_idx=self.env_index, inst_name=name) if name else None
        if obj is None:
            raise ValueError(f"Missing reset-bound object: {label}")
        return obj

    def _destinations(self, parser):
        if not self.categories or self.name == "classify_objects_by_language":
            return self.bindings
        # All objects participate in a single one-to-one category assignment.
        # A last-manipulated-object lookup would reward mixing categories.
        quality = np.zeros((3, 3))
        for label, category in self.categories.items():
            n = sum(c == category for c in self.categories.values())
            for i in range(3):
                d = goal_distance(self.layout, label, f"basket{i}", env_idx=self.env_index)
                quality[category, i] += math.exp(-d / .10) / n
        assignment = max(permutations(range(3)), key=lambda p: sum(quality[i, p[i]] for i in range(3)))
        return {label: f"basket{assignment[category]}" for label, category in self.categories.items()}

    @staticmethod
    def tcp(arm):
        from ...backends.robodojo import _tcp_offset_in_scene

        result = array(arm["pose"], (7,)).copy()
        result[:3] += _tcp_offset_in_scene(result[3:])
        return result

    def _read_state(self):
        if getattr(self, "special", None) is not None:
            return _read_bound_state(self)
        parser = isolated_parser(self.parser, self.env_index)
        destinations = self._destinations(parser)
        arms = self.arms()
        poses = {label: self.pose(label) for label in (*self.objects, *self.destinations)}
        robot_paths = [p for paths in self.contacts.robot_paths.values() for p in paths]
        native_success = bool(self.env.success[self.env_index]) and check(parser, self.root_checks[0], op="and")
        facts = {}
        for label, obj in self.objects.items():
            pose, target = poses[label], destinations[label]
            reach_target = self.reach_targets[label].target(pose) if label in self.reach_targets else None
            forces, net = self.contacts.read(label, self.dt)
            candidates = {}
            for side in self.robots:
                tcp = self.tcp(arms[side])
                flags = contact_flags(forces, net, self.fingers[side], robot_paths,
                                      self.contacts.destination_paths[target],
                                      holding_fingers=[p for paths in self.fingers.values() for p in paths])
                distance, reach_info = (reach_target.measure(tcp[:3]) if reach_target else
                                       (surface_distance(self.meshes[label], pose, [tcp[:3]]), None))
                # X5 TCP +X points from wrist toward fingertips. Scene +Z is up.
                forward = Rotation.from_quat(tcp[3:], scalar_first=True).apply([1., 0., 0.])
                down_angle = math.acos(float(np.clip(-forward[2], -1., 1.)))
                quality = reach_quality(distance, self.initial_distances[label][side], down_angle,
                                        orientation_required=reach_target is None,
                                        tolerance=TARGET_REACH_TOLERANCE if reach_target else REACH_TOLERANCE)
                candidates[side] = (flags, tcp, distance, down_angle, quality, reach_info)
            side = max(candidates, key=lambda k: (sum(candidates[k][0]["fingers"]), candidates[k][4]))
            flags, tcp, distance, down_angle, _, reach_info = candidates[side]
            opening = arms[side]["opening"]
            lift = float(np.clip((pose[2] - self.initial[label][2]) / self.lift_height, 0, 1))
            height_error = 0.
            if self.equation is not None:
                goal = equation_goal(parser, self.layout, self.equation[label], label, poses, self.env_index)
                inside, orientation = goal["inside"], goal["orientation"]
                angular_error, target_distance = goal["angular_error"], goal["distance"]
                height_error, compatible = goal["height_error"], True
            elif self.categories:
                # These native predicates accept a flat object list for the
                # current env. A one-row 2D list breaks every shared env slot.
                inside = check(parser, ("is_all_A_in_B", {"label_A": [label], "label_B": target}))
                inside = inside and check(parser, ("is_all_A_z_lower_than_B_bbox_zmax", {
                    "label_A": [label], "label_B": target, "z_threshold": .01}))
                foreign = [k for k in self.categories if self.categories[k] != self.categories[label]]
                compatible = check(parser, ("is_not_any_A_in_B", {"label_A": foreign, "label_B": target}))
                orientation, angular_error = True, 0.
            else:
                specs = getattr(self.env, "_" + label + "_checks")()
                inside = check(parser, specs[0])
                orientation = check(parser, specs[1:], op="and")
                angular_error = orientation_error(parser, specs[1:])
                compatible = True
            if self.equation is None:
                target_distance = goal_distance(self.layout, label, target, functional=not bool(self.categories),
                                                env_idx=self.env_index)
            f = dict(
                object_id=label, target_id=self.engines[label].target_id,
                geometry_verified=True,
                alive=bool(self.env.success[self.env_index]),
                left_finger_object_contact=bool(flags["fingers"][0]),
                right_finger_object_contact=bool(flags["fingers"][1]),
                # Interior normalized aperture rejects empty fully closed jaws.
                # Paired contacts on this exact object verify the width fit.
                jaw_width_matches_object=bool(.001 < opening < 1.),
                external_contact=bool(flags["external_contact"]),
                contact_in_grasp_region=bool(any(flags["fingers"])),
                target_support=bool(flags["supported"]), fully_released=bool(flags["released"]),
                gripper_open=bool(all(a["opening"] >= .8 for a in arms.values())),
                native_containment=bool(inside), category_compatible=bool(compatible),
                native_orientation=bool(orientation),
                object_speed_m_s=float(np.linalg.norm(array(obj.get_linear_velocity(), (3,)))),
                object_speed_rad_s=float(np.linalg.norm(array(obj.get_angular_velocity(), (3,)))),
                grasp_region_distance_m=distance, grasp_axis_error_rad=down_angle,
                initial_grasp_distance_m=self.initial_distances[label][side],
                target_distance_m=target_distance, target_height_error_m=height_error,
                target_orientation_error_rad=angular_error, object_lift_fraction=lift,
                native_task_success=bool(native_success),
                object_pose=pose.tolist(), gripper_pose=tcp.tolist(),
            )
            if reach_target is not None:
                f.update(reach_requires_down=False, reach_target=reach_info,
                         reach_tolerance_m=TARGET_REACH_TOLERANCE)
            v = self.engines[label].evaluate(f)
            facts[label] = dict(progress=v.progress, reach=v.reach, grasp=v.grasp, lift=v.lift, place=v.place,
                                reached=v.reached, held=v.held, lifted=v.lifted, placed=v.placed,
                                supported_goal=v.supported_goal, measured=f, arm=side, destination=target)
        facts["native_success"] = float(native_success)
        return Snapshot(self.task.id, {
            "poses": {k: p.tolist() for k, p in poses.items()}, "arms": arms,
            "velocities": {k: dict(linear=array(o.get_linear_velocity()).tolist(),
                                   angular=array(o.get_angular_velocity()).tolist())
                           for k, o in self.objects.items()},
            "reward_version": VERSION,
        }, facts)

    def observe(self):
        version = self._observation_version()
        if self._last_observation != version:
            with self.backend._runtime_context():
                self._cached = self._read_state()
            self._last_observation = version
        return deepcopy(self._cached)

    def capture(self):
        result = super().capture()
        state = self.observe()
        result.payload.update(reward_version=VERSION, velocities=state.payload["velocities"],
                              verified_facts=state.facts, reset_identity=self.reset_identity)
        return result

    def restore(self, snapshot):
        if snapshot.payload.get("reward_version") != VERSION:
            raise ValueError(f"Physical progress requires a {VERSION} endpoint replay; regenerate expert traces")
        if snapshot.payload.get("reset_identity") != self.reset_identity:
            raise ValueError("Native reset layout or asset binding changed")
        native_actions = snapshot.payload["replay"].get("native_actions")
        if not isinstance(native_actions, list) or len(native_actions) != len(snapshot.payload["replay"]["actions"]):
            raise ValueError("Physical replay requires every applied native command")
        for action in native_actions:
            array(action, (14,))
        try:
            super().restore(snapshot)
        except BaseException:
            self.restore_diagnostics = dict(expected=snapshot.payload, actual=self.observe().to_dict())
            raise
        state = self.observe()
        self.restore_diagnostics = dict(expected=snapshot.payload, actual=state.to_dict())
        self.restore_diagnostics["velocity_errors"] = verify_replay_feedback(snapshot.payload, state, self.bindings)


def _read_bound_state(runtime):
    r, index = runtime, runtime.env_index
    parser = isolated_parser(r.parser, index)
    poses = {label: r.pose(label) for label in dict.fromkeys((*r.objects, *r.destinations))}
    arms = r.arms()
    robot_paths = [p for paths in r.contacts.robot_paths.values() for p in paths]
    fingers = [p for paths in r.fingers.values() for p in paths]
    contacts = {label: r.contacts.read(label, r.dt) for label in r.objects}
    velocities = {label: dict(linear=array(obj.get_linear_velocity(), (3,)).tolist(),
                              angular=array(obj.get_angular_velocity(), (3,)).tolist())
                  for label, obj in r.objects.items()}
    alive = bool(r.env.success[index])
    native_success = alive and check(parser, r.root_checks[0], op="and")
    candidates = {}
    for label in r.objects:
        pose = poses[label]
        reach_target = r.reach_targets[label].target(pose) if label in r.reach_targets else None
        forces, net = contacts[label]
        arm_candidates = {}
        for side in r.robots:
            tcp = r.tcp(arms[side])
            distance, reach_info = (reach_target.measure(tcp[:3]) if reach_target else
                                   (surface_distance(r.meshes[label], pose, [tcp[:3]]), None))
            forward = Rotation.from_quat(tcp[3:], scalar_first=True).apply([1., 0., 0.])
            down = math.acos(float(np.clip(-forward[2], -1., 1.)))
            flags = contact_flags(forces, net, r.fingers[side], robot_paths, None, holding_fingers=fingers)
            quality = reach_quality(distance, r.initial_distances[label][side], down,
                                    orientation_required=reach_target is None,
                                    tolerance=TARGET_REACH_TOLERANCE if reach_target else REACH_TOLERANCE)
            arm_candidates[side] = flags, tcp, distance, down, quality, reach_info
        side = max(arm_candidates, key=lambda k: (sum(arm_candidates[k][0]["fingers"]), arm_candidates[k][4]))
        flags, tcp, distance, down, _, reach_info = arm_candidates[side]
        bottom = float(bbox_world(r.layout, label, r.initial[label], index)[:, 2].min())
        lift = float(np.clip((pose[2]-r.initial[label][2])/r.lift_height, 0., 1.))
        candidates[label] = {}
        for key, goal in r.special.options[label].items():
            target_paths = r.contacts.destination_paths[goal.target] if goal.target else None
            support = contact_flags(forces, net, r.fingers[side], robot_paths, target_paths, holding_fingers=fingers)
            g = geometry(parser, r.layout, label, goal, poses, index, bottom)
            pickup = r.name == "general_pickup"
            f = dict(object_id=label, target_id=r.engines[label].target_id, geometry_verified=True, alive=alive,
                     left_finger_object_contact=bool(flags["fingers"][0]),
                     right_finger_object_contact=bool(flags["fingers"][1]),
                     jaw_width_matches_object=bool(.001 < arms[side]["opening"] < 1.),
                     contact_in_grasp_region=bool(any(flags["fingers"])),
                     external_contact=bool(flags["external_contact"]),
                     target_support=bool(not pickup and support["supported"] and (not goal.surface or g["height_error"] == 0.)),
                     fully_released=bool(flags["released"]), gripper_open=bool(all(a["opening"] >= .8 for a in arms.values())),
                     native_containment=bool(not pickup and g["inside"]), category_compatible=True,
                     native_orientation=bool(g["orientation"]), native_task_success=bool(native_success),
                     object_speed_m_s=float(np.linalg.norm(velocities[label]["linear"])),
                     object_speed_rad_s=float(np.linalg.norm(velocities[label]["angular"])),
                     grasp_region_distance_m=distance, initial_grasp_distance_m=r.initial_distances[label][side],
                     grasp_axis_error_rad=down, target_distance_m=g["distance"], target_height_error_m=g["height_error"],
                     target_orientation_error_rad=g["angular_error"], object_lift_fraction=lift,
                     object_pose=pose.tolist(), gripper_pose=tcp.tolist())
            if reach_target is not None:
                f.update(reach_requires_down=False, reach_target=reach_info,
                         reach_tolerance_m=TARGET_REACH_TOLERANCE)
            if label in r.push_labels:
                error = g["distance"] + g["height_error"] + .10*g["angular_error"]
                f["initial_push_error"] = r.initial_push_errors.setdefault(label, float(error))
            candidates[label][key] = evaluate_fact(r, label, f, side, goal.target)
    if r.name == "put_bottles_into_dustbin":
        certify_container_support(r, candidates, contacts)
    facts = select_assignment(r, candidates, parser, contacts, velocities)
    facts["native_success"] = float(native_success)
    return Snapshot(r.task.id, dict(poses={k: p.tolist() for k, p in poses.items()}, arms=arms,
                                   velocities=velocities, reward_version=VERSION), facts)


def build_runtime(backend):
    if backend.process_config.get("reward_mode") == NATIVE_BENCHMARK_MODE:
        from .native.benchmark import NativeBenchmarkRuntime

        return NativeBenchmarkRuntime(backend)
    return PhysicalRuntime(backend)
