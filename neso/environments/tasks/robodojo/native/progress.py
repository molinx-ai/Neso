"""Read-only, evaluation-only progress for all RoboDojo root tasks.

This is deliberately independent of official success and score. Construct one
``NativeProgressProbe`` *after reward registration and before the first action*,
then save ``capture(native_success=...)`` in an analysis sidecar at each MCP
boundary. No simulator step, RewardManager check, or state-update predicate is
called. These privileged facts must never be inserted into policy observations.

The scalar measures completion of the task's own condition tree, relative to
reset. It is not a probability of success or a contact-based grasp detector.
Ordered milestones are advanced only by the real native reward manager. Missing
evidence produces bounds/unknown, never fabricated completion.
"""

from copy import copy, deepcopy
import ast
import hashlib
import inspect
import json
import math
import textwrap


VERSION = "robodojo.native_conditions.v2"
NATIVE_COMMIT = "cb2a37d58dbbeb2777b0c2b30e97ecb8ab91095c"
ROOT_TASKS = tuple("""
align_blocks arrange_largest_number build_tower classify_objects
classify_objects_by_language cover_blocks deposit_coin fasten_screws
fill_egg_holder fill_pen_holder fold_clothes general_pickup hang_mugs
imitate_sorting_sequence insert_key insert_tubes make_kong make_toast
match_and_pick_from_conveyor organize_table pack_objects_into_box
pick_from_conveyor_by_image play_Xylophone play_stacking_toy play_tic_tac_toe
plug_in_charger pour_balls_into_vase pour_by_language pour_liquid_into_cup
press_by_number push_T put_bottles_into_dustbin solve_equation
sort_nesting_dolls_by_size stack_blocks stack_blocks_by_language stack_bowls
store_laptop_and_headphones store_tools_in_toolbox swap_T swap_blocks sweep_blocks
""".split())

# Explicitly audited against the pinned official parser. Never accept an
# arbitrary method merely because its name starts with is_.
PURE_PREDICATES = frozenset("""
is_lift is_moved is_not_moved is_functional_point_moved
is_functional_point_not_moved is_not_lift is_A_in_B is_A_not_in_B
is_A_fluid_in_B is_A_fluid_not_in_B is_A_bbox_in_B_bbox
is_A_bbox_cover_rect_region is_A_root_point_in_B_bbox
is_A_functional_point_in_B_bbox is_A_functional_point_higher_than_z
is_functional_point_lower_than_root_point is_A_cover_B
is_A_covered_by_any_of_B is_A_not_covered_by_any_of_B is_A_depth_in_B
is_A_on_B_bottom is_axis_up is_A_up_B is_A_point_above_B_point_by_z_range
is_stacked is_pointA_close_to_pointB
is_garment_pointA_close_to_pointB_by_x_range
is_garment_pointA_close_to_pointB_by_y_range
is_garment_pointA_not_close_to_pointB_by_y_range
is_garment_pointA_not_close_to_pointB_by_x_range
is_garment_pointA_close_to_pointB_by_z_range
is_A_z_lower_than_B_bbox_zmax is_all_A_z_lower_than_B_bbox_zmax
is_A_on_B_left is_A_on_B_right is_all_gripper_open is_in_line
is_labels_axis_difference_in_range all_robot_back_to_origin
is_robot_back_to_origin is_robot_not_back_to_origin
is_AB_xy_distance_within_threshold is_joint_position_below_ratio
is_joint_position_above_ratio is_A_xy_distance_close_to_pos
is_A_functional_point_close_to_B_functional_point is_qpos_close
has_aligned_axis is_axis_aligned is_pointA_in_B_functional_bbox
is_all_pointA_in_B_functional_bbox is_A_in_B_support_circle
is_all_A_in_B_support_circle
is_garment_line_intersection_angle_less_than_threshold
is_all_A_in_B is_not_any_A_in_B is_N_A_in_B
is_A_xy_close_to_B_support_point
""".split())
UNSAFE_PREDICATES = frozenset({"update_object_state",
    "is_joint_position_ratio_change_from_above_to_below", "is_joint_position_change"})
GUARDS = frozenset({"all_robot_back_to_origin", "is_robot_back_to_origin",
    "is_robot_not_back_to_origin", "is_all_gripper_open", "is_not_lift",
    "is_not_moved", "is_functional_point_not_moved", "is_not_any_A_in_B",
    "is_A_fluid_not_in_B", "is_A_not_covered_by_any_of_B", "is_A_not_in_B"})
RELAXED_DISTANCE = {
    "is_AB_xy_distance_within_threshold": ("threshold", 2.0, 0.1),
    "is_A_xy_distance_close_to_pos": ("dis_threshold", 2.0, 0.1),
    "is_pointA_close_to_pointB": ("threshold", 2.0, 0.1),
    "is_A_xy_close_to_B_support_point": ("threshold", 2.0, 0.1),
    "is_axis_up": ("threshold", 180.001, 45.0),
    "is_axis_aligned": ("align_threshold", 180.001, 45.0),
    "is_qpos_close": ("dis_threshold", 180.001, 45.0),
    "is_garment_line_intersection_angle_less_than_threshold": ("angle_threshold", 180.001, 45.0),
}
_FLUID_READERS = {}


def _fluid_return(value, state):
    """Retain only finite scalar counters computed by the native fluid code."""
    result = {"native_value": float(value)}
    for name in ("total_count", "effective_total", "inside_count", "residual_count",
            "poured_count", "ignored_count", "percentage_inside", "residual_percentage"):
        number = state.get(name)
        if number is not None:
            number = float(number)
            if math.isfinite(number):
                result[name] = number
    # Native scatter rejection occurs before its final scalar counter block.
    # Preserve its exact observed gate without inventing missing particle data.
    if "total_count" in result and "ignored_count" in result:
        total = result["total_count"]
        result["ignored_fraction"] = result["ignored_count"]/total if total > 0 else None
        result["native_scatter_gate"] = bool(total > 0 and result["ignored_fraction"] <= state.get("max_ignore_ratio", .1))
    return result


def _fluid_reader(method):
    """Expose native local counters with one read, without global tracing.

    Only outer return expressions are wrapped; nested geometry/particle helpers
    and all actual computation remain verbatim. Compilation uses a private copy
    of the method's module globals, never changes the original class or method.
    """
    function = getattr(method, "__func__", method)
    if function in _FLUID_READERS:
        return _FLUID_READERS[function]
    source = textwrap.dedent(inspect.getsource(function))
    tree = ast.parse(source)
    node = tree.body[0]
    if not isinstance(node, ast.FunctionDef) or node.name != "is_A_fluid_in_B":
        raise ValueError("Unexpected native fluid method")

    class CaptureReturns(ast.NodeTransformer):
        def visit_FunctionDef(self, item):
            return item  # nested native helper returns must keep their types

        def visit_Return(self, item):
            return ast.copy_location(ast.Return(value=ast.Call(
                func=ast.Name(id="_fine_progress_fluid_return", ctx=ast.Load()),
                args=[item.value or ast.Constant(None), ast.Call(func=ast.Name(id="locals", ctx=ast.Load()), args=[], keywords=[])],
                keywords=[])), item)

    node.name = "_fine_progress_native_fluid"
    node.decorator_list = []
    transform = CaptureReturns()
    node.body = [transform.visit(statement) for statement in node.body]
    ast.fix_missing_locations(tree)
    scope = dict(function.__globals__)
    scope["_fine_progress_fluid_return"] = _fluid_return
    exec(compile(tree, inspect.getsourcefile(function) or "<native-fluid>", "exec"), scope)
    result = scope[node.name], hashlib.sha256(source.encode()).hexdigest()
    _FLUID_READERS[function] = result
    return result


def _clone(value):
    if isinstance(value, dict):
        return {k: _clone(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone(v) for v in value)
    return value if callable(value) else deepcopy(value)


def _json(value):
    """Serializable evidence only; never serialize arbitrary object reprs."""
    if callable(value):
        return {"callable": getattr(value, "__name__", "unknown")}
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(v) for v in value]
    if hasattr(value, "tolist"):
        return _json(value.tolist())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return {"unsupported_type": type(value).__name__}


def _key(spec):
    # Official RewardManager.call_func_parser writes env_idx into the original
    # args dictionary on its first evaluation. It is dispatch metadata, not a
    # different physical condition; including it breaks reset-baseline identity.
    def canonical(value):
        if isinstance(value, dict):
            return {k: canonical(v) for k, v in value.items() if k != "env_idx"}
        if isinstance(value, (tuple, list)):
            return [canonical(v) for v in value]
        return value
    return hashlib.sha256(json.dumps(canonical(_json(spec)), sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()[:20]


def _leaf(spec):
    return isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], str) and isinstance(spec[1], dict)


def _leaves(tree):
    if _leaf(tree):
        yield tree
    elif isinstance(tree, (list, tuple)):
        for item in tree:
            yield from _leaves(item)


def _isolated_parser(parser, env_idx):
    result = copy(parser)
    result.env = copy(parser.env)
    result.env.success = list(parser.env.success)
    for name in ("pre_state", "robot_origin_endpose", "joint_ratio_transition_state"):
        if hasattr(parser, name):
            setattr(result, name, _clone(getattr(parser, name)))
    result._progress_env_idx = env_idx
    return result


def _safe_args(value, parser, original):
    """Rebind the only audited native selector to the isolated parser."""
    if callable(value):
        if (getattr(value, "__self__", None) is original
                and getattr(value, "__name__", "") == "select_label_by_zmin"):
            return parser.select_label_by_zmin
        raise ValueError("unaudited callable in native predicate")
    if isinstance(value, dict):
        return {k: _safe_args(v, parser, original) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_safe_args(v, parser, original) for v in value)
    return _clone(value)


class NativeProgressProbe:
    """Inspect native queues and pure predicates without changing native state.

    ``capture`` is CPU orchestration of native getters (which may read tensors
    from an already running simulator). It never initializes Isaac or contacts.
    Pose/particle/cloth/functional-point geometry is interpreted by the official
    predicates, not substituted with EEF distance. Reconstructing old captures
    requires either the JSON output or exact physical replay plus native state.
    """

    def __init__(self, manager, env_idx, task):
        if task not in ROOT_TASKS:
            raise ValueError("Unknown RoboDojo root task: " + str(task))
        self.manager, self.index, self.task = manager, int(env_idx), task
        self.peak_lower = 0.0
        self.groups = {}
        self._definition_emitted = False
        for name in ("check_list", "final_check_list", "trigger_check_list",
                "score_list", "final_score_list"):
            self.groups[name] = _clone(self._get(name, []))
        self._cache = {}
        # Baseline shape for every original condition, including future stages.
        self.baseline = {}
        self._parser = _isolated_parser(manager.func_parser, self.index)
        for spec in _leaves(list(self.groups.values())):
            key = _key(spec)
            if key not in self.baseline:
                self.baseline[key] = self._measure(spec)
        self._cache = {}

    def _get(self, name, default):
        values = getattr(self.manager, name, None)
        return default if values is None else values[self.index]

    def _call(self, name, args):
        if name not in PURE_PREDICATES:
            raise ValueError("not an audited pure predicate")
        args = _safe_args(args, self._parser, self.manager.func_parser)
        args["env_idx"] = self.index
        # Native routines that support update are evaluated on a private state
        # copy and additionally have updates disabled.
        if "update" in args:
            args["update"] = False
        value = float(getattr(self._parser, name)(args))
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("invalid native predicate result")
        return value

    def _env_number(self, value):
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            value = value[self.index]
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Nonfinite native threshold")
        return value

    def _position(self, label):
        layout = self._parser.layout_manager
        inst = layout.get_instance_name(label=label, env_idx=self.index)
        if inst is None:
            raise ValueError("Missing native object: " + str(label))
        position, _ = layout.get_instance_pose(inst_name=inst, env_idx=self.index)
        position = tuple(float(v) for v in position[:3])
        if len(position) != 3 or not all(math.isfinite(v) for v in position):
            raise ValueError("Missing/nonfinite native object pose")
        return position

    def _residual(self, name, args, parameter, maximum, scale):
        threshold = self._env_number(args[parameter])
        if not 0 <= threshold < maximum:
            raise ValueError("Invalid native tolerance")
        if self._call(name, dict(args, **{parameter: maximum})) < 1:
            return None, {"reason": "native_condition_failed_at_maximum_relaxation",
                "tolerance_parameter": parameter, "maximum": maximum}
        low, high = threshold, maximum
        if self._call(name, args) >= 1:
            high = threshold
        else:
            for _ in range(9):
                middle = (low + high)/2
                if self._call(name, dict(args, **{parameter: middle})) >= 1:
                    high = middle
                else:
                    low = middle
        residual = high - threshold
        return 1/(1 + residual/scale), {"native_tolerance_residual": residual,
            "tolerance_parameter": parameter,
            "units": "degrees" if maximum > 180 else "metres",
            "resolution": (maximum-threshold)/512}

    def _stack_shape(self, args):
        labels = list(args["label_list"])
        if len(labels) < 2 or len(set(labels)) != len(labels):
            raise ValueError("Stack needs at least two distinct native objects")
        objects = [(label, self._position(label)) for label in labels]
        if not args.get("in_order", False):
            objects.sort(key=lambda item: item[1][2])  # same stable native order
        xy_limit = self._env_number(args["xy_threshold"])
        z_limit = args.get("z_threshold")
        z_limit = None if z_limit is None else self._env_number(z_limit)
        if xy_limit <= 0 or (z_limit is not None and z_limit < .005):
            raise ValueError("Invalid native stack acceptance region")
        pairs = []
        for (label_a, a), (label_b, b) in zip(objects, objects[1:]):
            xy = math.hypot(a[0]-b[0], a[1]-b[1])
            gap = b[2]-a[2]
            xy_error = max(0., xy-xy_limit)
            z_error = max(.005-gap, 0., gap-z_limit if z_limit is not None else 0.)
            native_pair = self._call("is_stacked", dict(args,
                label_list=[label_a, label_b], in_order=True))
            xy_shape = 1/(1 + xy_error/max(.02, 2*xy_limit))
            z_shape = 1/(1 + z_error/.02)
            shape = 1. if native_pair >= 1 else min(.95, math.sqrt(xy_shape*z_shape))
            pairs.append({"labels": [label_a, label_b], "xy_distance_metres": xy,
                "z_gap_metres": gap, "xy_residual_metres": xy_error,
                "z_residual_metres": z_error, "native_pair_satisfied": bool(native_pair),
                "shape": shape})
        return sum(p["shape"] for p in pairs)/len(pairs), {
            "kind": "native_ordered_adjacent_object_geometry", "pairs": pairs,
            "xy_limit_metres": xy_limit, "native_min_z_gap_metres": .005,
            "native_max_z_gap_metres": z_limit, "support_contact_verified": None}

    def _line_shape(self, args):
        distance, distance_measurement = self._residual("is_in_line",
            dict(args, is_align=False), "threshold", 2., .05)
        angle, angle_measurement = 1., None
        if args.get("is_align", True):
            angle, angle_measurement = self._residual("is_in_line",
                dict(args, threshold=2.), "align_threshold", 180.001, 30.)
        shape = None if distance is None or angle is None else math.sqrt(distance*angle)
        return shape, {"kind": "native_line_distance_and_object_axis_alignment",
            "line_distance": distance_measurement, "object_alignment": angle_measurement}

    def _cloth_range_shape(self, name, args):
        axis = name.rsplit("_", 2)[1]
        lower, upper = float(args[axis+"_lower"]), float(args[axis+"_upper"])
        if not all(math.isfinite(v) for v in (lower, upper)) or lower >= upper:
            raise ValueError("Invalid native cloth functional-point range")
        def expanded(extra):
            return dict(args, **{axis+"_lower": lower-extra, axis+"_upper": upper+extra})
        if self._call(name, expanded(2.)) < 1:
            return None, {"reason": "native_cloth_range_unavailable_with_two_metre_relaxation"}
        low, high = 0., 2.
        for _ in range(9):
            middle = (low+high)/2
            if self._call(name, expanded(middle)) >= 1:
                high = middle
            else:
                low = middle
        return 1/(1+high/.1), {"kind": "native_garment_functional_point_range",
            "axis": axis, "range_metres": [lower, upper],
            "range_residual_metres": high, "resolution_metres": 2/512}

    def _fluid_measure(self, args):
        reader, source_hash = _fluid_reader(self._parser.is_A_fluid_in_B)
        native_args = _safe_args(args, self._parser, self.manager.func_parser)
        native_args["env_idx"] = self.index
        counts = reader(self._parser, native_args)
        value = float(counts["native_value"])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid native fluid result")
        measurement = {"kind": "native_particle_counts", "native_method_sha256": source_hash,
            **{k: v for k, v in counts.items() if k != "native_value"}}
        if value >= 1:
            return value, 1., measurement
        if counts.get("native_scatter_gate") is False:
            return value, 0., measurement  # observed native safety violation
        needed = ("effective_total", "inside_count", "residual_count")
        if any(k not in counts for k in needed) or counts["effective_total"] <= 0:
            measurement["reason"] = "missing_native_particle_or_container_evidence"
            return value, None, measurement
        total, inside, residual = (counts[k] for k in needed)
        threshold = float(args.get("percentage_threshold", .5))
        if not 0 < threshold <= 1 or not 0 <= inside <= total or not 0 <= residual <= total:
            raise ValueError("Invalid native particle counts/threshold")
        if args.get("label_C") is not None:
            allowed = float(args.get("C_residual_threshold", .1))
            if not 0 <= allowed < 1:
                raise ValueError("Invalid native source residual threshold")
            poured = counts.get("poured_count", total-residual)
            source_fraction = residual/total
            flow = min(1., max(0., (1-source_fraction)/(1-allowed)))
            quality = min(1., inside/poured/threshold) if poured > 0 else 0.
            measurement.update(source_remaining_fraction=source_fraction,
                allowed_source_remaining_fraction=allowed, pour_quantity_fraction=flow,
                capture_quality_fraction=quality, delivered_fraction=inside/total)
            shape = flow*quality
        else:
            shape = min(1., inside/total/threshold)
            measurement["delivered_fraction"] = inside/total
        measurement["required_capture_ratio"] = threshold
        return value, min(.95, shape), measurement

    def _measure(self, spec):
        name, args = spec
        key = _key(spec)
        if key in self._cache:
            return self._cache[key]
        record = {"id": key, "predicate": name, "arguments": _json(args),
            "native_value": None, "shape": None, "status": "unknown"}
        if name not in PURE_PREDICATES:
            record["reason"] = "stateful_predicate_not_invoked" if name in UNSAFE_PREDICATES else "unaudited_predicate"
        else:
            try:
                if name == "is_A_fluid_in_B":
                    value, shape, measurement = self._fluid_measure(args)
                    record.update(native_value=value, shape=shape, status="observed", measurement=measurement)
                elif name == "is_A_fluid_not_in_B":
                    positive = self._measure(("is_A_fluid_in_B", args))
                    if positive["native_value"] is None:
                        raise ValueError("Missing native fluid evidence for negation")
                    value = float(positive["native_value"] < 1-1e-3)
                    record.update(native_value=value, shape=value, status="observed")
                else:
                    value = self._call(name, args)
                    record.update(native_value=value, shape=value, status="observed")
                if name == "is_stacked" and value < 1:
                    shape, measurement = self._stack_shape(args)
                    record.update(shape=min(.95, shape), measurement=measurement)
                elif name == "is_in_line" and value < 1:
                    shape, measurement = self._line_shape(args)
                    record.update(shape=None if shape is None else min(.95, shape), measurement=measurement)
                elif name in {"is_garment_pointA_close_to_pointB_by_x_range",
                        "is_garment_pointA_close_to_pointB_by_y_range",
                        "is_garment_pointA_close_to_pointB_by_z_range"} and value < 1:
                    shape, measurement = self._cloth_range_shape(name, args)
                    record.update(shape=None if shape is None else min(.95, shape), measurement=measurement)
                elif name == "is_lift" and value < 1:
                    label = args["label"]
                    if isinstance(label, list):
                        label = label[self.index]
                    layout = self._parser.layout_manager
                    inst = layout.get_instance_name(label=label, env_idx=self.index)
                    position, _ = layout.get_instance_pose(inst_name=inst, env_idx=self.index)
                    origin = self._parser.pre_state[self.index][inst]["pose"]
                    height = float(position[2] - origin[2])
                    threshold = float(args["z_threshold"])
                    if threshold > 0 and math.isfinite(height):
                        record.update(shape=min(0.95, max(0.0, height / threshold)),
                            measurement={"object_lift_metres": height, "required_metres": threshold})
                elif name in {"is_all_A_in_B", "is_all_A_z_lower_than_B_bbox_zmax"} and value < 1:
                    labels = args["label_A"]
                    if isinstance(labels, list) and labels and isinstance(labels[0], list):
                        labels = labels[self.index]
                    labels = labels if isinstance(labels, list) else [labels]
                    child_name = "is_A_in_B" if name == "is_all_A_in_B" else "is_A_z_lower_than_B_bbox_zmax"
                    values = [self._call(child_name, dict(args, label_A=label)) for label in labels]
                    if values:
                        record.update(shape=sum(values)/len(values), measurement={"satisfied_items": sum(values), "items": len(values)})
                elif name in RELAXED_DISTANCE and value < 1:
                    shape, measurement = self._residual(name, args, *RELAXED_DISTANCE[name])
                    record.update(shape=None if shape is None else min(.95, shape), measurement=measurement)
            except Exception as exc:
                record.update(shape=None, status="unknown",
                    reason=type(exc).__name__ + ": " + str(exc)[:180])
        self._cache[key] = record
        return record

    def _tree(self, spec, op="or"):
        """Bounds on normalized partial coverage with native AND/OR semantics.

        AND averages progress of prerequisites; OR uses its best alternative.
        Baseline-satisfied conditions and robot guards remain required by native
        success but cannot supply free partial progress at reset.
        """
        if _leaf(spec):
            record = self._measure(spec)
            baseline = self.baseline.get(record["id"], {})
            # This is native bookkeeping executed only by the real manager.
            # It has no physical prerequisite or partial-progress weight.
            if spec[0] == "update_object_state":
                return None
            if spec[0] in GUARDS or baseline.get("shape") == 1:
                return None
            value, initial = record["shape"], baseline.get("shape")
            if value is None or initial is None:
                return (0.0, 1.0)
            gain = max(0.0, min(1.0, (value - initial) / max(1e-12, 1 - initial)))
            return (gain, gain)
        if not isinstance(spec, list):
            return (0.0, 1.0)
        children = [self._tree(child, "and" if op == "or" else "or")
            if isinstance(child, list) else self._tree(child) for child in spec]
        children = [child for child in children if child is not None]
        if not children:
            return None
        combine = max if op == "or" else lambda xs: sum(xs)/len(xs)
        return (combine([c[0] for c in children]), combine([c[1] for c in children]))

    def _stage(self, stage):
        # RewardManager's outer stage loop is AND. Its nested check_once lists
        # begin with OR, alternating at every nested list.
        values = [self._tree(check) for check in stage]
        values = [v for v in values if v is not None]
        return (0., 0.) if not values else tuple(sum(v[i] for v in values)/len(values) for i in (0, 1))

    def _path(self, name):
        original = self.groups[name]
        current = self._get(name, [])
        total = len(original)
        if not total:
            return None
        if name in {"check_list", "final_check_list"}:
            completed = max(0, total - len(current))
            partial = self._stage(current[0]) if current else (0., 0.)
            return {"kind": name, "ordered": True, "completed": completed,
                "total": total, "bounds": [(completed + x)/total for x in partial]}
        if name == "trigger_check_list":
            # Physical condition coverage is not an event. Only removed entries
            # count as completed; pending conditions have at most .95 weight,
            # even if physically satisfied before a required rising edge.
            completed = max(0, total - len(current))
            partials = [self._stage(entry[1]) for entry in current]
            return {"kind": name, "ordered": False, "completed": completed,
                "total": total, "pending_physical_weight": .95,
                "bounds": [(completed + .95*sum(p[i] for p in partials))/total for i in (0, 1)]}
        prefix = "final_" if name.startswith("final_") else ""
        meta = self._get(prefix + "score_meta", {})
        mode = meta.get("mode")
        if mode == "transition":
            completed = min(total, max(0, int(self._get(prefix + "score_completed_count", 0))))
            partial = self._stage(original[completed]) if completed < total else (0., 0.)
            return {"kind": name, "ordered": True, "completed": completed,
                "total": total, "bounds": [(completed + x)/total for x in partial]}
        completed = max(0, total - len(current))
        # Pending by_count/paired entries are native independent requirements.
        partials = [self._stage(entry[0] if mode == "paired" else entry) for entry in current]
        return {"kind": name, "ordered": False, "completed": completed,
            "total": total, "bounds": [(completed + sum(v[i] for v in partials))/total for i in (0, 1)]}

    def capture(self, *, native_success, native_score=None, step=None, physics_frame=None):
        if not isinstance(native_success, bool):
            raise TypeError("native_success must be the authoritative bool")
        self._parser = _isolated_parser(self.manager.func_parser, self.index)
        self._cache = {}
        paths = [self._path(name) for name in self.groups]
        paths = [p for p in paths if p is not None]
        # All required native queues must be fulfilled. Score queues enrich the
        # same task, rather than adding to official score or overriding guards.
        goals = [p for p in paths if p["kind"] in {"check_list", "final_check_list", "trigger_check_list"}]
        scores = [p for p in paths if p["kind"] in {"score_list", "final_score_list"}]
        goal_bounds = [sum(p["bounds"][i]*p["total"] for p in goals)/sum(p["total"] for p in goals) for i in (0, 1)] if goals else [0., 1.]
        score_bounds = [max((p["bounds"][i] for p in scores), default=0.) for i in (0, 1)]
        bounds = [max(goal_bounds[i], score_bounds[i]) for i in (0, 1)]
        # Query violations are safety/task failures, never positive milestones.
        queries = _json(self._get("query_list", []))
        trigger_queries = _json(self._get("trigger_query_list", []))
        violated = any(q[2] > q[1] for q in queries)
        violated |= any(q[5] > q[4] for q in trigger_queries)
        event_queries = [(q[2], q[1]) for q in queries if q[1] > 0]
        event_queries += [(q[5], q[4]) for q in trigger_queries if q[4] > 0]
        if event_queries:
            done = sum(min(count, target) for count, target in event_queries)
            total = sum(target for count, target in event_queries)
            event_fraction = done/total
            paths.append({"kind": "native_query_events", "ordered": False,
                "completed": done, "total": total, "bounds": [event_fraction, event_fraction]})
            bounds = [max(x, event_fraction) for x in bounds]
        if native_success:
            bounds = [1., 1.]
        else:
            bounds = [min(.99, x) for x in bounds]
        if violated:
            bounds = [0., 0.]
        self.peak_lower = max(self.peak_lower, bounds[0])
        complete = abs(bounds[1] - bounds[0]) < 1e-9
        result = {"version": VERSION, "native_commit": NATIVE_COMMIT,
            "task": self.task, "env_index": self.index, "step": step,
            "physics_frame": physics_frame, "source": "native_live_read_only",
            "analysis_only": True, "native_success": native_success,
            "native_score": native_score, "progress": bounds[0] if complete else None,
            "progress_lower": bounds[0], "progress_upper": bounds[1],
            "peak_progress_lower": self.peak_lower,
            "status": "observed" if complete else "partial_evidence",
            "query_violation": violated, "paths": paths,
            "predicates": list(self._cache.values()),
            "native_queues": {name: _json(self._get(name, [])) for name in self.groups},
            "native_reference_state": {name: _json(getattr(self.manager.func_parser, name, [None])[self.index])
                for name in ("pre_state", "robot_origin_endpose", "joint_ratio_transition_state")
                if hasattr(self.manager.func_parser, name)},
            "queries": queries, "trigger_queries": trigger_queries,
            "grasp_status": "unknown_without_verified_contacts"}
        if not self._definition_emitted:
            result["initial_definition"] = {"queues": _json(self.groups),
                "condition_baselines": list(self.baseline.values())}
            self._definition_emitted = True
        return result


def historical_progress(robot_result):
    """Conservative CPU audit/backfill from actually persisted native metrics.

    Scalar official scores can be retained verbatim. They cannot reconstruct
    predicate/pose/contact evidence. Use a saved v1 capture or verified native
    physical replay for dense progress; raw MCP commands are insufficient.
    """
    metrics = robot_result.get("metrics") or {}
    native_flag = metrics.get("fact/native_success", metrics.get("native_task_success"))
    success = native_flag == 1 if native_flag is not None else robot_result.get("task_success") is True
    completed = metrics.get("fact/native_goal_stages_completed")
    remaining = metrics.get("fact/native_goal_stages_remaining")
    stage_progress = None
    if all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in (completed, remaining)) and completed + remaining > 0:
        stage_progress = completed/(completed + remaining)
    official_score = metrics.get("fact/native_process_score")
    if metrics.get("fact/native_process_score_available") != 1:
        official_score = None
    return {"version": VERSION, "source": "historical_metadata_audit",
        "analysis_only": True, "native_success": success,
        "progress": 1.0 if success else None,
        "native_stage_progress": stage_progress,
        "native_process_score": official_score,
        "progress_lower": 1.0 if success else (min(.99, stage_progress) if stage_progress is not None else 0.0),
        "progress_upper": 1.0,
        "recorded_reward_version": robot_result.get("reward_version"),
        "recorded_task_progress": metrics.get("task_progress"),
        "recorded_peak_progress": robot_result.get("peak_progress"),
        "status": "observed_native_success" if success else "unknown",
        "reason": None if success else "no_saved_native_condition_capture",
        "has_snapshot": isinstance(robot_result.get("task_snapshot"), dict),
        "required_evidence": [] if success else ["saved condition capture or exact native joint tape and reset identity",
            "native parser/goal/query state at each MCP boundary", "particle/cloth/articulation state where applicable"]}
