"""JSON schemas for robot tools, observations and native constructor/reset arguments."""

from __future__ import annotations

# Adapted from MolinxScale tools/robot_mcp_server.py (Apache-2.0).

import inspect
import json
import math
import re
import types
import typing
from copy import deepcopy

POSE_TOOLS = ("move_by", "move_to")
ACTION_TOOLS = (*POSE_TOOLS, "set_gripper")
OBSERVATION_TOOLS = ("init", "get_observation", *ACTION_TOOLS)
INITIALIZATION_REQUIRED = "Environment is not initialized. Call init({}) before using other environment tools or resources."
_SERVER_INSTRUCTIONS = (
    "Robot MCP server exposing EEF pose control, gripper control, observations and environment metadata. "
    "init({}) initializes the actor-assigned episode and returns {environment_info, observation}; "
    "setup and reset parameters are fixed by the actor. "
    "Other environment tools and robot://environment require an initialized episode. "
    "move_by uses relative EEF pose increments; move_to uses absolute EEF target poses. "
    "Both retain gripper targets; set_gripper controls grippers while holding EEF poses. "
    "get_environment_info and robot://environment expose environment metadata; "
    "get_observation returns measured state and camera images. "
    "init.observation and action.observation have the same {state, images} shape as get_observation. "
    "Actions return task_success to report whether task success conditions hold at the end of the operation; "
    "execution failures and subsequent action requests after task completion return MCP tool errors (isError=true). "
    "EEF poses use %s, metres and fixed-axis XYZ Euler degrees. "
    "Tool schemas define parameters, coordinate frames and units."
)
SERVER_INSTRUCTIONS = _SERVER_INSTRUCTIONS % "robot mounting-base origins"
ROBODOJO_SERVER_INSTRUCTIONS = _SERVER_INSTRUCTIONS % "the grasp-site TCP in the shared RoboDojo scene frame"






# Public schemas and documentation.


def object_schema(properties=None, required=(), *, additional=False):
    return {
        "type": "object",
        "properties": properties or {},
        "required": list(required),
        "additionalProperties": additional,
    }


TASK_SUCCESS_DESCRIPTION = (
    "Whether the task's success conditions are satisfied at the end of this operation (final native step). "
    "False means the task success conditions are not satisfied, not that execution failed."
)
TASK_SUCCESS = {
    "type": "boolean",
    "description": (
        TASK_SUCCESS_DESCRIPTION
        + " This reports the final state, does not latch earlier success, and does not alter action execution."
    ),
}
ACTION_ERROR_DESCRIPTION = (
    "Execution failures, observation failures and action requests after task completion "
    "return an MCP tool error (isError=true)."
)
ACTION_RESULT_DESCRIPTION = (
    "Returns {task_success, observation}; observation has the same {state, images} shape as get_observation. "
    "task_success: " + TASK_SUCCESS_DESCRIPTION + " " + ACTION_ERROR_DESCRIPTION
    + " An error may follow partial motion."
)
MOVE_DEFAULTS = {
    "max_linear_velocity_m_s": 0.1,
    "max_linear_acceleration_m_s2": 0.2,
    "max_angular_velocity_rad_s": 0.5,
    "max_angular_acceleration_rad_s2": 1.0,
}
FINAL_HOLD_STEPS = 5
WAYPOINT_LIMITS = {
    "max_steps": 24, "max_step_m": .01, "position_tolerance_m": .005,
    "orientation_tolerance_deg": math.degrees(.05),
}
MOTION_FEEDBACK = object_schema({
    "pose_reached": {"type": "boolean"},
    "stop_reason": {"enum": ["pose_reached", "max_steps", "stalled", "diverging", "unsafe_motion", "planning_rejected"]},
    "arms": {"type": "object", "additionalProperties": object_schema({
        "position_error_m": {"type": "number"}, "orientation_error_deg": {"type": "number"},
        "position_tolerance_m": {"type": "number"}, "pose_reached": {"type": "boolean"},
    }, ("position_error_m", "orientation_error_deg", "position_tolerance_m", "pose_reached"))},
    "stop_evidence": {"type": ["object", "null"]},
    "no_execution": {"type": "boolean"},
}, ("pose_reached", "stop_reason", "arms", "stop_evidence", "no_execution"))
CONTROL_INFO = object_schema(
    {
        **{
            name: {"type": ["number", "null"], "exclusiveMinimum": 0, "description": description}
            for name, description in {
                "command_frequency_hz": "Nominal native action rate; null when unavailable.",
                "command_period_seconds": "Reciprocal of the nominal action rate, not a wall-clock sleep.",
                "controller_frequency_hz": "Low-level controller update rate, if reported by the backend.",
                "physics_timestep_seconds": "Native physics integration timestep, if reported by the backend.",
                "simulation_seconds_per_action": "Fixed simulated duration per action; null for backend-defined duration.",
                "linear_velocity_limit_m_s": "Reported physical EEF speed limit; null means unknown, not unlimited.",
                "angular_velocity_limit_rad_s": "Reported physical angular speed limit; null means unknown.",
            }.items()
        },
        "action_execution": {"enum": ["pose_trajectory", "feedback_waypoints"]},
        "operations": {"type": "object", "description": "Per-tool native stepping and reference-trajectory behavior."},
        "trajectory": {"type": "object", "description": "Reference-motion profile and defaults."},
    },
    (
        "command_frequency_hz", "command_period_seconds", "controller_frequency_hz", "physics_timestep_seconds",
        "simulation_seconds_per_action", "linear_velocity_limit_m_s", "angular_velocity_limit_rad_s",
        "action_execution", "trajectory", "operations",
    ),
)
IMAGE = object_schema(
    {
        "mimeType": {"const": "image/png", "description": "Lossless RGB PNG image format."},
        "data": {"type": "string", "contentEncoding": "base64", "description": "Base64-encoded PNG bytes."},
        "width": {"type": "integer", "minimum": 1, "description": "Image width in pixels."},
        "height": {"type": "integer", "minimum": 1, "description": "Image height in pixels."},
    },
    ("mimeType", "data", "width", "height"),
)
DEPTH_FORMAT = {
    "encoding": "npy",
    "dtype": "float32",
    "unit": "m",
    "depth_definition": "optical_axis",
}
DEPTH_FORMAT_SCHEMA = {
    "encoding": {"const": "npy", "description": "NumPy .npy array format."},
    "dtype": {"const": "float32", "description": "Little-endian float32 pixels, shaped [height, width]."},
    "unit": {"const": "m", "description": "Depth values are in metres, without normalization or quantization."},
    "depth_definition": {
        "const": "optical_axis",
        "description": "Positive depth along the camera's viewing axis, not Euclidean distance along each pixel ray.",
    },
}
DEPTH_IMAGE = object_schema(
    {
        "mimeType": {"const": "application/x-npy", "description": "Lossless NumPy depth array."},
        "data": {"type": "string", "contentEncoding": "base64", "description": "Base64-encoded .npy bytes."},
        "width": IMAGE["properties"]["width"],
        "height": IMAGE["properties"]["height"],
        **DEPTH_FORMAT_SCHEMA,
    },
    ("mimeType", "data", "width", "height", *DEPTH_FORMAT),
)
TASK_LIST = object_schema(
    {
        "tasks": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Installed task names accepted by init.task. LIBERO preserves suite order, so list positions "
                "are also valid task indices. Listing does not create a simulator or validate task assets."
            ),
        },
    },
    ("tasks",),
)
IMAGE_VIEW = {
    "oneOf": [
        object_schema(
            {
                "view": {"type": "string", "description": "Camera viewpoint, mounting and workspace being observed."},
                "modality": {"const": "rgb", "description": "RGB color image, encoded as PNG in observations."},
            },
            ("view", "modality"),
        ),
        object_schema(
            {
                "view": {"type": "string", "description": "Depth viewpoint and alignment with the RGB image."},
                "modality": {"const": "depth", "description": "Metric depth image, encoded as a NumPy array."},
                **DEPTH_FORMAT_SCHEMA,
            },
            ("view", "modality", *DEPTH_FORMAT),
        ),
    ]
}
AXIS_VECTOR = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
COORDINATE_SYSTEM = object_schema(
    {
        "arms": {"type": "array", "items": {"enum": ["left", "right"]},
                 "minItems": 1, "maxItems": 2, "uniqueItems": True},
        "handedness": {"const": "right", "description": "X cross Y equals Z."},
        "positive_rotation": {"const": "right_hand_rule"},
        "definition": {"type": "string", "description": "Robot mounting-base origin and reference axes."},
        "rotation_definition": {"type": "string", "description": "Fixed-axis XYZ Euler angles in degrees."},
        "action": object_schema(
            {"position_order": {"const": ["x", "y", "z"]},
             "rotation_order": {"const": ["rx", "ry", "rz"]}},
            ("position_order", "rotation_order"),
        ),
        "robot_base_positions_m": {
            "type": "object", "additionalProperties": AXIS_VECTOR,
            "description": "Each robot mounting base in its own arm's reference frame, in metres.",
        },
    },
    ("arms", "handedness", "positive_rotation", "definition", "rotation_definition", "action"),
)
ENVIRONMENT_INFO = {
    **object_schema(
        {
            "robot_type": {"type": "string"},
            "images": {
                "type": "object", "additionalProperties": {"type": "string"},
                "description": "Available RGB camera names mapped to viewpoint descriptions.",
            },
            "position_unit": {"const": "m"},
            "rotation_unit": {"const": "deg"},
            "gripper_max_opening_m": {
                "type": "number", "exclusiveMinimum": 0,
                "description": "Maximum inner fingertip-pad distance in metres, rounded to five decimal places.",
            },
            "coordinate_system": COORDINATE_SYSTEM,
        },
        ("robot_type", "images", "position_unit", "rotation_unit", "coordinate_system"),
    ),
    "description": "Robot conventions and RGB camera views. Setup, control internals and native layouts are private.",
}

ROBODOJO_ENVIRONMENT_INFO = deepcopy(ENVIRONMENT_INFO)
ROBODOJO_ENVIRONMENT_INFO["properties"]["gripper_states"] = {"const": ["close", "open"]}
ROBODOJO_ENVIRONMENT_INFO["properties"]["gripper_max_opening_m"]["description"] = "Maximum fingertip gap in metres."
ROBODOJO_ENVIRONMENT_INFO["properties"]["coordinate_system"]["properties"].update({
    "definition": {"type": "string", "description": "Shared scene origin, scene axes and grasp-site TCP."},
    "robot_base_positions_m": {"type": "object", "additionalProperties": AXIS_VECTOR,
                               "description": "Mounting-base positions in the shared scene frame, in metres."},
    "work_surface_height_m": {"type": "number"},
    "work_surface_height_reference": {"type": "string"},
})




def eef_field_name(arms, side, field):
    """Single-arm wire fields are neutral; dual-arm fields identify their side."""
    return field if len(arms) == 1 else f"{side}_{field}"


def eef_schemas(arms, *, relative=True, gripper_unit="normalized", scene=False, translation_only=False):
    """Declare measured state and pose inputs for the available arms."""
    state, action = {}, {}
    precision = "four" if scene else "five"
    for side in arms:
        frame = "world" if translation_only else (
            "shared scene" if scene else ("arm base_link" if len(arms) == 1 else f"{side} arm base_link")
        )
        for field, unit in (("position", "metres"), ("rotation", "degrees, fixed-axis XYZ Euler angles")):
            vector = {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}}
            state[eef_field_name(arms, side, f"eef_{field}" + ("_deg" if field == "rotation" else ""))] = {
                **vector,
                "description": (
                    f"Measured EEF {field} in the {frame} frame ({unit}), ordered "
                    + ("[x,y,z]." if field == "position" else "[rx,ry,rz], fixed reference axes X then Y then Z.")
                ),
            }
            if translation_only and field == "rotation":
                continue
            action[eef_field_name(arms, side, f"eef_{field}" + ("_delta" if relative else "")
                                  + ("_deg" if field == "rotation" else ""))] = {
                **vector,
                "description": (
                    f"Three finite EEF {field} increments from the measured pose at call entry, in the {frame} "
                    f"frame ({unit}), ordered "
                    + ("[dx,dy,dz]. " if field == "position" else "[rx,ry,rz], fixed reference axes X then Y then Z. ")
                    + ("p_target=p_current+delta. " if field == "position" else "R_target=R_delta*R_current. ")
                    + "The endpoint is computed once. Omitted components retain their entry values."
                    if relative else
                    f"Absolute target EEF {field} in the {frame} frame ({unit}), ordered "
                    + ("[x,y,z]. " if field == "position" else "[rx,ry,rz], fixed reference axes X then Y then Z. ")
                    + "This is a target pose, not an increment. Omitted components retain their entry values."
                ),
            }
        state[eef_field_name(arms, side, "gripper")] = {
            "type": "number", "minimum": 0,
            **({} if gripper_unit == "m" else {"maximum": 1}),
            "description": (
                "Measured distance between inner fingertip pads in metres; not a grasp detector."
                if gripper_unit == "m" else
                "Measured normalized gripper opening: 0=closed, 1=fully open; not a distance in metres."
            ) + f" Displayed to {precision} decimal places.",
        }
    return (
        {**object_schema(state, state), "description": "Measured EEF poses and numeric gripper openings; "
                                                     f"state floats are displayed to {precision} decimal places."},
        {
            **object_schema(action),
            "minProperties": 1,
            "description": "At least one pose field is required. Gripper targets are retained.",
        },
    )


def move_schema(action, *, relative=True, scene=False, translation_only=False):
    schema = object_schema(action["properties"])
    schema["anyOf"] = [{"required": [name]} for name in action["properties"]]
    schema["description"] = (
        ("Move relative to the measured entry EEF pose. " if relative else
         "Move to an absolute TCP pose in the shared scene frame. " if scene else
         "Move to an absolute EEF pose in the arm base_link frame. ")
        + "Holds omitted pose components at their entry values and retains previous gripper targets. "
        + ("Tracks the TCP in the shared scene frame using measured waypoints. " if scene else
           "Interpolates the trajectory without collision avoidance. ")
        + "Inspect the final state and scene."
    )
    if translation_only:
        schema["description"] = (
            ("Move by a displacement from the measured entry EEF position in world. " if relative else
             "Move to an absolute EEF position in world. ")
            + "Positions are in metres. Holds the entry orientation and retains gripper targets. "
            "Rotation arguments are unsupported. Inspect the final state and scene."
        )
    return schema


def gripper_schema(arms):
    return {
        **object_schema({
            eef_field_name(arms, side, "gripper"): {
                "enum": ["close", "open"],
                "description": "Requested gripper state." + (
                    " Omitted arms retain their previous targets." if len(arms) > 1 else ""),
            }
            for side in arms
        }),
        "minProperties": 1,
        "description": "Open or close the gripper while holding the current end-effector pose.",
    }


def action_outcome_schema(observation, *, feedback=False):
    return {
        **object_schema(
            {
                "task_success": TASK_SUCCESS,
                "observation": observation,
                **({"feedback": MOTION_FEEDBACK} if feedback else {}),
            },
            ("task_success", "observation", "feedback") if feedback else ("task_success", "observation"),
        ),
        "description": "Task completion and a nested final observation matching get_observation. "
                       "RGB is returned as MCP image content; "
                       "text includes image/depth metadata without raw arrays or Base64. "
                       + ACTION_ERROR_DESCRIPTION + " Errors have no structured output.",
    }


def action_input_schemas(arms, *, scene=False, translation_only=False):
    """Share action validation between MCP tools and native execution."""
    return {
        "move_by": move_schema(eef_schemas(arms, scene=scene, translation_only=translation_only)[1],
                               scene=scene, translation_only=translation_only),
        "move_to": move_schema(eef_schemas(arms, relative=False, scene=scene, translation_only=translation_only)[1],
                               relative=False, scene=scene, translation_only=translation_only),
        "set_gripper": gripper_schema(arms),
    }


def _environment_arms(info):
    return tuple(info.get("coordinate_system", {}).get("arms", ("left", "right")))


def observation_schema(info):
    """Describe native observation payloads, before MCP content formatting."""
    state = eef_schemas(_environment_arms(info), gripper_unit=info.get("gripper_opening_unit", "normalized"),
                        scene=info.get("position_frame") == "scene", translation_only=False)[0]
    return {
        **object_schema(
            {
                "state": state,
                "_meta": object_schema({
                    "neso/stereo": {
                        "type": "object",
                        "properties": {"schema": {"const": "neso-stereo-v2"}},
                        "oneOf": [
                            {"properties": {"status": {"const": "available"},
                                            "frame": {"const": "scene" if info.get("position_frame") == "scene" else "base"}},
                             "required": ["schema", "status", "frame", "observation_id", "observation_sha256", "cameras"]},
                            {"properties": {"status": {"const": "unavailable"}, "reason": {"type": "string"}},
                             "required": ["schema", "status", "reason"]},
                        ],
                    },
                    "neso/rgbd": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "schema": {"const": "neso-rgbd-v1"},
                            "status": {"enum": ["available", "unavailable"]},
                            "observation_id": {"type": "string"},
                            "observation_sha256": {"type": "string"},
                            "cameras": {"type": "object"},
                            "pixel_convention": {"type": "string"},
                            "rgb_only_receipt": {"const": True},
                            **({"frame": {"const": "scene"}} if info.get("position_frame") == "scene" else {}),
                            "reason": {"type": "string"},
                        },
                        "oneOf": [
                            {"properties": {"status": {"const": "available"}},
                             "required": ["schema", "status", "observation_id", "observation_sha256", "cameras"]},
                            {"properties": {"status": {"const": "unavailable"}, "reason": {"type": "string"}},
                             "required": ["schema", "status", "reason"]},
                        ],
                    },
                }),
                "images": {
                    "type": "object",
                    "properties": {
                        name: {
                            **(DEPTH_IMAGE if camera["modality"] == "depth" else IMAGE),
                            "description": camera["view"],
                        }
                        for name, camera in info.get("images", {}).items()
                    },
                    "additionalProperties": {"oneOf": [IMAGE, DEPTH_IMAGE]},
                    "description": "Current RGB PNGs and optional float32 metric depth arrays, keyed by camera wire name.",
                },
            },
            ("state", "images"),
        ),
        "description": "Current measured robot state and camera images.",
    }


def tool_definitions(info=None, *, for_validation=False):
    """Publish MCP contracts, or include private observation schemas for validation.

    Codex 0.162.1 prefers non-null structuredContent over ordinary image blocks.
    Observation tools therefore use content only and cannot advertise an
    outputSchema, which would require structuredContent under the MCP spec.
    """
    info = info or {}
    observation = observation_schema(info)
    scene = info.get("position_frame") == "scene"
    environment_schema = ROBODOJO_ENVIRONMENT_INFO if scene else ENVIRONMENT_INFO
    feedback = info.get("control", {}).get("action_execution") == "feedback_waypoints"
    action_inputs = action_input_schemas(_environment_arms(info), scene=scene, translation_only=False)
    # Publish behavior once at tool level; retain constraints and field documentation.
    action_descriptions = {name: schema.pop("description") for name, schema in action_inputs.items()}
    descriptions = {
        "init": (
            "Initializes the actor-assigned episode by resetting the environment "
            "and returns {environment_info, observation}. environment_info matches get_environment_info; "
            "observation matches get_observation ({state, images}), with initial measured EEF state and RGB image content. "
            "Accepts no arguments; task and initial conditions are fixed by the actor. "
            "Subsequent init calls on an initialized episode return an error."
        ),
        "get_observation": (
            "Returns {state, images}: measured EEF state and RGB image content without stepping; includes depth metadata when enabled. "
            "Reuse an action's returned observation when sufficient; repeated reads do not advance physics. "
            "Raw depth is available only in capture-bound plugin metadata, not model image inputs."
        ),
        **{name: action_descriptions[name] + " " + ACTION_RESULT_DESCRIPTION for name in POSE_TOOLS},
        "set_gripper": (
            action_descriptions["set_gripper"]
            + " Returns {task_success, observation}. task_success reports whether the task is complete after the action. "
            + ACTION_ERROR_DESCRIPTION
        ),
        "get_environment_info": (
            "Returns environment/session metadata, coordinate frames, motion limits "
            "and observation metadata, matching init.environment_info. Also exposed as robot://environment."
        ),
    }
    if feedback:
        for name in POSE_TOOLS:
            descriptions[name] = (action_descriptions[name] + " Returns {task_success, observation, feedback}. "
                "Check feedback.pose_reached, stop_reason and per-arm errors. Limits are 24 waypoints, "
                "1 cm per waypoint, 5 mm position tolerance and 0.05 rad orientation tolerance. "
                "Tracking can stop on stalls, divergence, unsafe motion or rejected IK. " + ACTION_ERROR_DESCRIPTION)
    if info.get("gripper_opening_unit") == "m":
        for name in OBSERVATION_TOOLS:
            if name in POSE_TOOLS:
                continue
            if name == "set_gripper":
                descriptions[name] += " The observation reports the measured distance between the inner fingertip pads in metres."
                continue
            descriptions[name] += (
                " Observed gripper values are measured inner fingertip-pad distances in metres, "
                f"rounded to {'four' if scene else 'five'} decimal places, not grasp-success flags; set_gripper still takes open/close.")
    if info.get("gripper_max_opening_m") is not None:
        descriptions["get_environment_info"] += " Includes gripper_max_opening_m, the maximum pad distance in metres."
    for name, description in info.get("action_descriptions", {}).items():
        if name in ACTION_TOOLS:
            descriptions[name] += " " + description
    supported_actions = info.get("supported_actions", ACTION_TOOLS)
    definitions = [
        (
            "init",
            object_schema(),
            object_schema({"environment_info": environment_schema, "observation": observation},
                          ("environment_info", "observation")),
            False,
        ),
        ("get_observation", object_schema(), observation, True),
        ("move_by", action_inputs["move_by"], action_outcome_schema(observation, feedback=feedback), False),
        ("move_to", action_inputs["move_to"], action_outcome_schema(observation, feedback=feedback), False),
        ("set_gripper", action_inputs["set_gripper"], action_outcome_schema(observation), False),
        ("get_environment_info", object_schema(), environment_schema, True),
    ]
    return [
        {
            "name": name,
            "description": descriptions[name] if name == "init" else "Requires an initialized episode. " + descriptions[name],
            "inputSchema": deepcopy(inputs),
            **({"outputSchema": deepcopy(outputs)} if for_validation or name not in OBSERVATION_TOOLS else {}),
            "annotations": {
                "readOnlyHint": readonly,
                "idempotentHint": readonly or name == "init",
                "openWorldHint": False,
            },
        }
        for name, inputs, outputs, readonly in definitions
        if name not in ACTION_TOOLS or name in supported_actions
    ]


# Native callable contracts (standard library only).


def annotation_schema(annotation):
    if annotation in (inspect.Signature.empty, typing.Any):
        return {}
    if annotation is type(None):
        return {"type": "null"}
    if getattr(annotation, "__module__", None) == "numpy" and getattr(annotation, "__name__", None) == "ndarray":
        return {"type": "array", "items": {"type": "number"}}
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        return {"anyOf": [annotation_schema(arg) for arg in args]}
    if origin is typing.Literal:
        return {"enum": list(args)}
    if origin in (list, tuple):
        if origin is tuple and args and args[-1] is not Ellipsis:
            schema = {"type": "array", "minItems": len(args), "maxItems": len(args)}
            if all(arg == args[0] for arg in args):
                schema["items"] = annotation_schema(args[0])
            else:
                schema["prefixItems"] = [annotation_schema(arg) for arg in args]
                schema["items"] = False
            return schema
        return {"type": "array", "items": annotation_schema(args[0]) if args else {}}
    if origin is dict:
        return {"type": "object"}
    return (
        {"type": {str: "string", bool: "boolean", int: "integer", float: "number"}[annotation]}
        if annotation in (str, bool, int, float)
        else {}
    )


def parameter_descriptions(function):
    """Extract Google-style Args descriptions, including wrapped lines and **kwargs."""
    descriptions = {}
    in_args, current = False, None
    for line in (inspect.getdoc(function) or "").splitlines():
        if line == "Args:":
            in_args = True
            continue
        if not in_args:
            continue
        if line and not line[0].isspace():
            break
        match = re.match(r"^    (\*{0,2}\w+)(?:\s*\([^)]*\))?:\s*(.*)$", line)
        if match:
            current = match[1].lstrip("*")
            descriptions[current] = match[2]
        elif current and line.strip():
            descriptions[current] += " " + line.strip()
    return descriptions


def callable_schema(function):
    signature = inspect.signature(function)
    try:
        hints = typing.get_type_hints(function)
    except (NameError, TypeError):
        hints = {}
    descriptions = parameter_descriptions(function)
    properties, required, additional = {}, [], False
    for name, param in signature.parameters.items():
        if name in ("self", "cls"):
            continue
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            additional = True
            continue
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        schema = annotation_schema(hints.get(name, param.annotation))
        if not schema and param.default is not inspect.Parameter.empty and param.default is not None:
            schema = annotation_schema(type(param.default))
        if name in descriptions:
            schema["description"] = descriptions[name]
        if param.default is inspect.Parameter.empty:
            required.append(name)
        else:
            try:
                json.dumps(param.default, allow_nan=False)
                schema["default"] = param.default
            except (TypeError, ValueError):
                pass
        properties[name] = schema
    return object_schema(properties, required, additional=additional)
