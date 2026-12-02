"""Inspect native environment capabilities and describe their coordinate frames."""

from __future__ import annotations

# Adapted from MolinxScale tools/robot_mcp_server.py (Apache-2.0).

import inspect
import math
from copy import deepcopy

from .schemas import (
    ACTION_TOOLS, POSE_TOOLS, DEPTH_FORMAT, FINAL_HOLD_STEPS, MOVE_DEFAULTS,
    WAYPOINT_LIMITS, callable_schema, object_schema,
)


def image_metadata(descriptions, names=None, modalities=None):
    """Describe public image keys without exposing the native image remapping implementation."""
    names = descriptions if names is None else names
    modalities = modalities or {}
    return {
        name: {
            "view": descriptions.get(name, f"Backend RGB camera {name!r}; viewpoint is backend-defined."),
            "modality": modalities.get(name, "rgb"),
            **(DEPTH_FORMAT if modalities.get(name) == "depth" else {}),
        }
        for name in names
    }


def control_metadata(arms, *, frame="arm_base_link", frame_description=None, gripper_max_opening_m=None,
                     scene=False, translation_only=False):
    frame = "scene" if scene else frame
    return {
        "action_space": "eef",
        "supported_action_spaces": ["eef"],
        "control_mode": "eef_translation" if translation_only else "eef_pose_move",
        "position_frame": frame,
        "rotation_frame": frame,
        "rotation_representation": "euler_xyz",
        "position_unit": "m",
        "rotation_unit": "deg",
        **({"gripper_states": ["close", "open"]} if scene else {}),
        **({"gripper_max_opening_m": round(gripper_max_opening_m, 4 if scene else 5)} if gripper_max_opening_m is not None
           else {"gripper_open_threshold": 0.5}),
        "coordinate_system": {
            "arms": list(arms),
            "handedness": "right",
            "positive_rotation": "right_hand_rule",
            "definition": frame_description or (
                "EEF poses use each arm's robot mounting base as the coordinate origin. "
                "Positions are in metres along that arm's base reference axes, independently of camera image axes."
            ),
            "rotation_definition": (
                "Measured [rx,ry,rz] are Euler degrees about fixed world axes, applied X then Y then Z "
                "(R=Rz(rz)*Ry(ry)*Rx(rx)). The move tools preserve measured entry orientation. "
                "Rotation commands and rotation arguments are unsupported." if translation_only else
                "[rx,ry,rz] are Euler degrees about fixed reference-frame axes, applied X then Y then Z "
                "(R=Rz(rz)*Ry(ry)*Rx(rx)). Measured eef_rotation_deg and move_to.eef_rotation_deg use "
                "this absolute convention. move_by.eef_rotation_delta_deg supplies a relative rotation: "
                "R_target=R_delta*R_current, not component-wise addition of Euler angles. "
                "Positive angles follow the right-hand rule. Equivalent Euler triples represent the same orientation."
            ),
            "action": {
                "position_order": ["x", "y", "z"],
                **({} if translation_only else {"rotation_order": ["rx", "ry", "rz"]}),
            },
        },
    }


def layout_arms(layout):
    """Require complete EEF poses and grippers, with no joint commands."""
    paths = {tuple(leaf["path"]) for leaf in layout}
    arms = tuple(side for side in ("left", "right") if (f"{side}_arm", "eef_position") in paths)
    required = {
        path
        for side in arms
        for path in (
            (f"{side}_arm", "eef_position"),
            (f"{side}_arm", "eef_rotation"),
            (f"{side}_gripper",),
        )
    }
    if not arms or paths != required:
        raise ValueError("MCP requires an EEF-only action layout with position, rotation and gripper for each arm")
    return arms


ENVIRONMENT_METHODS = (
    "__init__",
    "reset",
    "_reset",
)


def environment_class_info(environment_class, environment=None):
    """Read interface docs and parameter schemas without constructing an environment."""
    constructor = environment_class.__init__ if isinstance(environment_class, type) else environment_class
    reset = getattr(environment_class, "_reset", None)
    list_tasks = getattr(environment_class, "list_tasks", None)
    docs = {}
    for name in ENVIRONMENT_METHODS:
        method = constructor if name == "__init__" else getattr(environment_class, name, None)
        if method is not None and (doc := inspect.getdoc(method)):
            docs[name] = doc
    constructor_schema = callable_schema(constructor)
    for private in ("action_space", "robot_binding", "runtime_binding"):
        constructor_schema["properties"].pop(private, None)
    constructor_schema["required"] = [name for name in constructor_schema["required"] if name != "action_space"]
    constructor_schema["not"] = {"anyOf": [{"required": [name]} for name in ("action_space", "config", "robot_binding", "runtime_binding")]}
    reset_schema = callable_schema(reset) if reset is not None else object_schema(additional=True)
    # Backends accepting **kwargs must not silently ignore the former wrapper.
    reset_schema["not"] = {"required": ["kwargs"]}
    info = {
        "description": inspect.getdoc(environment_class) or "",
        "method_docstrings": docs,
        "constructor_input_schema": constructor_schema,
        "reset_input_schema": reset_schema,
        "list_tasks_input_schema": callable_schema(list_tasks) if list_tasks is not None else object_schema(),
        "control": execution_metadata(environment_class),
        "gripper_opening_unit": "m" if callable(getattr(environment_class, "get_gripper_openings_m", None)) else "normalized",
        "images": image_metadata(
            getattr(environment_class, "image_descriptions", {}),
            getattr(environment_class, "image_key_map", {}),
            getattr(environment_class, "image_modalities", {}),
        ),
    }
    name = environment or getattr(environment_class, "__name__", "")
    if name in ("Libero", "RoboDojo"):
        info.update(
            control_metadata(
                ("left",) if name == "Libero" else ("left", "right"),
                scene=name == "RoboDojo",
                frame_description=getattr(environment_class, "mcp_frame_description", None),
                gripper_max_opening_m=getattr(environment_class, "gripper_max_opening_m", None),
            )
        )
    return info


def execution_metadata(source):
    """Report tool execution timing and trajectory limits, excluding native step bounds."""
    frequency = getattr(source, "fps", None)
    if not isinstance(frequency, (int, float)) or isinstance(frequency, bool):
        frequency = None
    details = deepcopy(getattr(source, "control_info", {}))
    if not isinstance(source, type) and hasattr(source, "get_control_info"):
        details.update(source.get_control_info())
    for name in ("position_delta_limits_m", "rotation_delta_limits_rad", "limit_description"):
        details.pop(name, None)
    frequency = details.get("command_frequency_hz", frequency)
    if frequency is not None and (not math.isfinite(frequency) or frequency <= 0):
        raise ValueError("Environment command frequency must be finite and positive")
    period = 1.0 / frequency if frequency is not None else None
    gripper_hold_steps = FINAL_HOLD_STEPS if callable(getattr(source, "estimate_gripper_steps", None)) else None
    gripper_description = (
        "set_gripper holds entry EEF poses and estimates the gripper travel steps from the current opening "
        f"and the gripper speed, then repeats the command for {gripper_hold_steps} additional native steps. "
        if gripper_hold_steps is not None else
        "set_gripper holds entry EEF poses until the requested grippers settle, with a 2-native-second "
        "timeout; its tool schema describes completion criteria. "
    )
    info = {
        "controller_frequency_hz": None,
        "physics_timestep_seconds": None,
        "simulation_seconds_per_action": None,
        "linear_velocity_limit_m_s": None,
        "angular_velocity_limit_rad_s": None,
        **details,
        "action_execution": "pose_trajectory",
        "operations": {
            name: {
                "native_steps_per_call": None,
                "reference_trajectory": name in POSE_TOOLS,
                **({"final_hold_steps": gripper_hold_steps}
                   if name == "set_gripper" and gripper_hold_steps is not None else {}),
            }
            for name in ACTION_TOOLS
        },
        "trajectory": {
            "profile": "quintic_rest_to_rest",
            "defaults": dict(MOVE_DEFAULTS),
            "description": (
                "Configured speed/acceleration bounds apply to each EEF reference vector norm, not individual "
                "axes or guaranteed physical motion. Straight translations and shortest SO(3) rotations share "
                "one duration. move_by/move_to retain the previous gripper targets; only set_gripper changes them. "
                + gripper_description + "task_success reports whether task success "
                "conditions hold at the final native step, without shortening execution or latching earlier success."
            ),
        },
        "command_frequency_hz": frequency,
        "command_period_seconds": period,
    }
    if getattr(source, "pose_control", None) == "feedback_waypoints":
        info["action_execution"] = "feedback_waypoints"
        info["trajectory"] = {"profile": "feedback_waypoints", "limits": dict(WAYPOINT_LIMITS),
                              "description": "Measured TCP waypoints in the shared scene frame."}
        for name in POSE_TOOLS:
            info["operations"][name]["reference_trajectory"] = False
    return info


def environment_info(env, environment):
    configured_views = env.get_image_descriptions() if hasattr(env, "get_image_descriptions") else None
    descriptions = configured_views if configured_views is not None else getattr(env, "image_descriptions", {})
    info = {
        **environment_class_info(type(getattr(env, "native", env)), environment),
        "name": environment,
        "kind": "real" if env.realtime else "simulation",
        "robot_type": env.robot_type,
        "realtime": env.realtime,
        "fps": env.fps,
        "control": execution_metadata(env),
        "gripper_opening_unit": "m" if callable(getattr(env, "get_gripper_openings_m", None)) else "normalized",
        "action_dim": env.action_dim,
        "state_dim": env.state_dim,
        "action_layout": env.action_layout,
        "state_layout": env.state_layout,
        "images": image_metadata(
            descriptions,
            configured_views if configured_views is not None else env.image_key_map,
            getattr(env, "image_modalities", {}),
        ),
        "default_gpus_per_env": env.default_gpus_per_env,
    }
    read_maximum = getattr(env, "get_gripper_max_opening_m", None)
    maximum = read_maximum() if callable(read_maximum) else getattr(env, "gripper_max_opening_m", None)
    if maximum is not None and (isinstance(maximum, bool) or not isinstance(maximum, (int, float))
                                or not math.isfinite(maximum) or maximum <= 0 or round(maximum, 5) <= 0):
        raise ValueError("Maximum gripper opening must be positive and finite in metres")
    frame = "arm_base_link"
    frame_description = getattr(env, "eef_frame_description", None)
    info.update(
        control_metadata(
            layout_arms(env.action_layout),
            frame=frame,
            frame_description=frame_description,
            gripper_max_opening_m=maximum,
            scene=environment == "RoboDojo",
            translation_only=False,
        )
    )
    if callable(references := getattr(env, "get_coordinate_references", None)):
        info["coordinate_system"].update(references())
    for name in ("suite", "task", "task_index"):
        if hasattr(env, name):
            info[name] = getattr(env, name)
    return info


def public_environment_info(info):
    """Expose compact robot conventions and RGB views.

    Both tool responses and robot://environment use this projection. Explicit
    fields prevent new backend configuration metadata becoming agent inputs.
    """
    fields = (
        "robot_type", "images", "position_unit", "rotation_unit", "gripper_max_opening_m", "gripper_states",
        "coordinate_system",
    )
    public = {name: deepcopy(info[name]) for name in fields if name in info}
    if "images" in public:
        public["images"] = {name: camera["view"] for name, camera in public["images"].items()
                            if camera.get("modality") == "rgb"}
    return public
