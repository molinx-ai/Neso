"""Execute bounded native EEF trajectories and encode measured observations.

Waypoint control adapted from uni-robot-agent.
Adapted portions: Copyright (c) 2026 uni-robot-agent contributors, MIT License.
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

# Adapted from MolinxScale tools/robot_mcp_server.py (Apache-2.0).

import base64
import hashlib
import io
import json
import math
import os
import uuid
from collections import deque

from .metadata import execution_metadata, image_metadata, layout_arms
from .schemas import (DEPTH_FORMAT, FINAL_HOLD_STEPS, MOVE_DEFAULTS, WAYPOINT_LIMITS,
                      action_input_schemas, eef_field_name)


# Native stepping time, not wall time. LIBERO's Panda command ramp alone takes
# 0.4 s; allow it to finish before treating a stationary finger as contact.
GRIPPER_MIN_SECONDS = 0.5
GRIPPER_STABLE_SECONDS = 0.2
GRIPPER_TIMEOUT_SECONDS = 2.0
GRIPPER_STABLE_RANGE = 0.01  # Normalized aperture range over the whole window.
GRIPPER_OPEN_THRESHOLD = 0.95

CAPTURE_KEY = "neso/rgbd"
RAW_OBSERVATION_KEY = "neso/rawObservation"
CAPTURE_SCHEMA = "neso-rgbd-v1"


class PoseTrajectory:
    """Synchronized straight translation / SO(3) geodesic with rest-to-rest quintic time scaling."""

    def __init__(self, start, target, limits, period):
        import numpy as np
        from scipy.spatial.transform import Rotation

        self.start, self.target = start, target
        self.paths = {}
        self.duration = period
        for side, (position, orientation, _) in start.items():
            translation = target[side][0] - position
            rotation = (Rotation.from_rotvec(target[side][1]) * Rotation.from_rotvec(orientation).inv()).as_rotvec()
            self.paths[side] = (translation, rotation)
            for distance, velocity, acceleration in (
                (np.linalg.norm(translation), limits["max_linear_velocity_m_s"], limits["max_linear_acceleration_m_s2"]),
                (np.linalg.norm(rotation), limits["max_angular_velocity_rad_s"], limits["max_angular_acceleration_rad_s2"]),
            ):
                # For s(u)=10u^3-15u^4+6u^5: max s'=15/8, max |s''|=10/sqrt(3).
                self.duration = max(self.duration, 1.875 * distance / velocity,
                                    math.sqrt((10 / math.sqrt(3)) * distance / acceleration))
        if not math.isfinite(self.duration):
            raise ValueError("Requested motion cannot be represented by a finite reference trajectory")

    def sample(self, elapsed):
        from scipy.spatial.transform import Rotation

        u = min(1.0, max(0.0, elapsed / self.duration))
        progress = u**3 * (10 + u * (-15 + 6 * u))
        return {
            side: (
                position + progress * self.paths[side][0],
                (Rotation.from_rotvec(progress * self.paths[side][1]) * Rotation.from_rotvec(orientation)).as_rotvec(),
                self.target[side][2],
            )
            for side, (position, orientation, _) in self.start.items()
        }


class EEFControl:
    """Own per-session gripper targets; native state is always measured feedback."""

    def __init__(self, env):
        self.env = env
        self.arms = layout_arms(env.action_layout)
        self.feedback_waypoints = getattr(env, "pose_control", None) == "feedback_waypoints"
        self.input_schemas = action_input_schemas(
            self.arms, scene=self.feedback_waypoints,
            translation_only=env.realtime and env.robot_type == "openarm",
        )
        self.gripper_targets = {}

    def clear(self):
        self.gripper_targets.clear()

    def _measure(self, state):
        import numpy as np

        from ..backends.types import RobotState, RotationRepresentation

        if isinstance(state, dict):
            state = RobotState.from_dict(state)
        measured = {}
        for side in self.arms:
            arm = getattr(state, f"{side}_arm")
            leaves = (
                arm.eef_position,
                arm.eef_rotation.convert_rotation(RotationRepresentation.ROT_VEC),
                getattr(state, f"{side}_gripper"),
            )
            values = [leaf.data.astype(np.float64, copy=True) for leaf in leaves]
            if any(
                value.shape != (1, dim) or not np.isfinite(value).all()
                for value, dim in zip(values, (3, 3, 1), strict=True)
            ):
                raise ValueError(f"Invalid measured EEF state for {side} arm")
            position, rotation, gripper = (value[0] for value in values)
            if not 0 <= gripper[0] <= 1:
                raise ValueError(f"Invalid normalized opening for {side} gripper")
            measured[side] = (position, rotation, float(gripper[0]))
        return measured

    def state_dict(self, state):
        """Expose measured poses and numeric gripper openings, without native tensor metadata."""
        return self._public_state(self._measure(state))

    def _public_state(self, measured):
        from scipy.spatial.transform import Rotation

        read_openings = getattr(self.env, "get_gripper_openings_m", None)
        openings_m = read_openings() if callable(read_openings) else None
        if callable(read_openings) and (
            not isinstance(openings_m, dict) or set(openings_m) != set(measured) or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0 for value in openings_m.values()
            )
        ):
            raise ValueError("Invalid measured gripper opening in metres")
        result = {}
        for side, (position, rotation, opening) in measured.items():
            result[eef_field_name(self.arms, side, "eef_position")] = position.tolist()
            result[eef_field_name(self.arms, side, "eef_rotation_deg")] = (
                Rotation.from_rotvec(rotation).as_euler("xyz", degrees=True).tolist())
            result[eef_field_name(self.arms, side, "gripper")] = (
                float(openings_m[side]) if openings_m is not None else opening)
        return result

    def move_by(self, arguments):
        """Move relative to one entry snapshot, keeping the computed endpoint fixed."""
        return self._move(arguments, relative=True)

    def move_to(self, arguments):
        """Move to an absolute base-frame pose, holding omitted entry components."""
        return self._move(arguments, relative=False)

    def _move(self, arguments, *, relative):
        """Execute a pose trajectory while retaining the previous gripper targets."""
        period, measured = self._prepare("move_by" if relative else "move_to", arguments)
        target = self._targets(measured, arguments, relative=relative)
        self._native_action(target)  # Reject unrepresentable endpoints before any movement.
        if self.feedback_waypoints:
            suffix = "_delta" if relative else ""
            active, rotation_only = [], set()
            for side in self.arms:
                translates = eef_field_name(self.arms, side, "eef_position" + suffix) in arguments
                rotates = eef_field_name(self.arms, side, "eef_rotation" + suffix + "_deg") in arguments
                if translates or rotates:
                    active.append(side)
                if rotates and not translates:
                    rotation_only.add(side)
            return self._run_motion(lambda: self._follow_waypoints(measured, target, active, rotation_only))
        trajectory = PoseTrajectory(measured, target, MOVE_DEFAULTS, period)
        reference_steps = math.ceil(trajectory.duration / period)
        return self._execute(
            trajectory.sample((index + 1) * period) if index < reference_steps else target
            for index in range(reference_steps + FINAL_HOLD_STEPS)
        )

    def set_gripper(self, arguments):
        """Change gripper targets while holding all entry EEF poses."""
        period, measured = self._prepare("set_gripper", arguments)
        target, grippers = {}, []
        for side, (position, rotation, opening) in measured.items():
            command = arguments.get(eef_field_name(self.arms, side, "gripper"))
            opening = self.gripper_targets.get(side, opening)
            if command is not None:
                opening = float(command == "open")
                grippers.append(side)
            target[side] = (position, rotation, opening)
        self._native_action(target)
        if estimate_steps := getattr(self.env, "estimate_gripper_steps", None):
            if len(self.arms) == 1:
                side, = grippers
                travel_steps = estimate_steps(target[side][2], period)
            else:
                travel_steps = max(estimate_steps(target[side][2], period, side=side) for side in grippers)
            return self._execute(target for _ in range(travel_steps + FINAL_HOLD_STEPS))
        return self._execute(self._gripper_references(measured, target, grippers, period))

    def _prepare(self, operation, arguments):
        """Validate the entire request before any native actuation."""
        import jsonschema

        json.dumps(arguments, allow_nan=False)
        jsonschema.validate(arguments, self.input_schemas[operation])
        period = execution_metadata(self.env)["command_period_seconds"]
        if period is None:
            raise ValueError("Actuation requires a known native command frequency")
        return period, self._measure(self.env.get_state())

    def _execute(self, references):
        return self._run_motion(lambda: self._execute_steps(references))

    def _run_motion(self, execute):
        run_action = getattr(self.env, "run_control_action", None)
        if run_action is None:
            return execute()
        outcome = run_action(execute)
        if outcome["error"] is not None:
            self.clear()
        return outcome

    @staticmethod
    def _waypoint_errors(current, target, active):
        import numpy as np
        from scipy.spatial.transform import Rotation

        errors = {}
        for side in active:
            position, rotation, _ = current[side]
            target_position, target_rotation, _ = target[side]
            delta = Rotation.from_rotvec(target_rotation) * Rotation.from_rotvec(rotation).inv()
            errors[side] = (float(np.linalg.norm(target_position - position)), float(delta.magnitude()))
        return errors

    @staticmethod
    def _waypoint_reached(position_error, angle_error):
        return (position_error <= WAYPOINT_LIMITS["position_tolerance_m"]
                and angle_error <= math.radians(WAYPOINT_LIMITS["orientation_tolerance_deg"]))

    def _next_waypoint(self, current, target, active, rotation_only, holds):
        import numpy as np
        from scipy.spatial.transform import Rotation

        budget = WAYPOINT_LIMITS["max_step_m"]
        radius = self.env.rotation_radius_m
        angle_limit = min(.6, 2 * math.asin(min(1., budget / (4 * radius))))
        reference = dict(target)
        for side in active:
            target_position, target_rotation, gripper = target[side]
            if side in holds:
                held_position, held_rotation = holds[side]
                position = target_position if side in rotation_only else held_position
                reference[side] = (position, held_rotation, gripper)
                continue

            position, rotation, _ = current[side]
            actual = Rotation.from_rotvec(rotation)
            delta = (Rotation.from_rotvec(target_rotation) * actual.inv()).as_rotvec()
            delta *= min(1., angle_limit / max(float(np.linalg.norm(delta)), 1e-12))
            next_rotation = (Rotation.from_rotvec(delta) * actual).as_rotvec()
            translation_budget = max(0., budget - 2 * radius * math.sin(np.linalg.norm(delta) / 2))
            distance = target_position - position
            scale = min(1., translation_budget / max(float(np.linalg.norm(distance)), 1e-12))
            next_position = target_position if side in rotation_only else position + scale * distance
            reference[side] = (next_position, next_rotation, gripper)
        return reference

    def _waypoint_stop(self, before, current, errors, history, holds):
        """Check actual motion of both arms, arrival, then tracking progress."""
        import numpy as np
        from scipy.spatial.transform import Rotation

        unsafe = {}
        for side, (position, rotation, _) in current.items():
            translation = float(np.linalg.norm(position - before[side][0]))
            delta = Rotation.from_rotvec(rotation) * Rotation.from_rotvec(before[side][1]).inv()
            angle = float(np.linalg.norm(delta.as_rotvec()))
            max_translation, max_angle = (.2, .8) if side in errors else (.05, .25)
            if translation > max_translation or angle > max_angle:
                unsafe[side] = {"translation_m": translation, "rotation_deg": math.degrees(angle)}
        if unsafe:
            return "unsafe_motion", {"arms": unsafe}
        if all(self._waypoint_reached(*error) for error in errors.values()):
            return "pose_reached", None

        for side, error in errors.items():
            if self._waypoint_reached(*error):
                holds.setdefault(side, (current[side][0].copy(), current[side][1].copy()))
                continue
            holds.pop(side, None)
            samples = history[side]
            samples.append(error)
            if len(samples) >= 3:
                scores = [p + .1 * angle for p, angle in list(samples)[-3:]]
                if scores[1] > scores[0] + .01 and scores[2] > scores[1] + .01:
                    return "diverging", {"arm": side, "consecutive_increases": 2}
            if len(samples) == 5:
                # Ignore the entry/previous sample; stalling requires four executed waypoints.
                _, oldest, *recent = samples
                pos_gain = oldest[0] - min(p for p, _ in recent)
                angle_gain = oldest[1] - min(angle for _, angle in recent)
                if (pos_gain <= .1 * WAYPOINT_LIMITS["position_tolerance_m"]
                        and angle_gain <= .1 * math.radians(WAYPOINT_LIMITS["orientation_tolerance_deg"])):
                    return "stalled", {"arm": side, "window_steps": 4, "position_improvement_m": pos_gain,
                                       "orientation_improvement_deg": math.degrees(angle_gain)}
        return None, None

    def _follow_waypoints(self, current, target, active, rotation_only):
        errors = self._waypoint_errors(current, target, active)
        history = {side: deque([error], maxlen=5) for side, error in errors.items()}
        holds = {}
        executed, reason, evidence = 0, "max_steps", None
        outcome = {"error": None, "task_success": False}
        try:
            for _ in range(WAYPOINT_LIMITS["max_steps"]):
                reference = self._next_waypoint(current, target, active, rotation_only, holds)
                outcome = self.env.step(self._native_action(reference))
                if outcome["error"] is not None:
                    if rejection := outcome.get("planning_rejection"):
                        outcome = {**outcome, "error": None}
                        reason, evidence = "planning_rejected", rejection
                        break
                    raise RuntimeError(outcome["error"])
                executed += 1
                self.gripper_targets = {side: pose[2] for side, pose in reference.items()}
                after = self._measure(self.env.get_state())
                errors = self._waypoint_errors(after, target, active)
                stopped, evidence = self._waypoint_stop(current, after, errors, history, holds)
                current = after
                if stopped is not None:
                    reason = stopped
                    break
        except Exception as exc:
            self.clear()
            return {**getattr(exc, "result", outcome), "error": f"{type(exc).__name__}: {exc}"}

        arms = {
            side: {"position_error_m": position, "orientation_error_deg": math.degrees(angle),
                   "position_tolerance_m": WAYPOINT_LIMITS["position_tolerance_m"],
                   "pose_reached": self._waypoint_reached(position, angle)}
            for side, (position, angle) in errors.items()
        }
        return {**outcome, "feedback": {
            "pose_reached": all(arm["pose_reached"] for arm in arms.values()), "arms": arms,
            "stop_reason": reason, "stop_evidence": evidence, "no_execution": executed == 0,
        }}

    def _execute_steps(self, references):
        """Share native failure handling and target retention across pose and gripper actions."""
        outcome = {"error": None, "task_success": False}
        try:
            for reference in references:
                outcome = self.env.step(self._native_action(reference))
                if outcome["error"] is not None:
                    raise RuntimeError(outcome["error"])
                self.gripper_targets = {side: pose[2] for side, pose in reference.items()}
        except Exception as exc:  # noqa: BLE001 - report partial motion without retrying it
            self.clear()
            outcome = getattr(exc, "result", outcome)
            return {**outcome, "error": f"{type(exc).__name__}: {exc}"}
        return outcome

    def _gripper_references(self, measured, target, grippers, period):
        """Yield held EEF poses until every requested gripper settles, with a finite bound."""
        minimum_steps = math.ceil(GRIPPER_MIN_SECONDS / period)
        window_steps = max(1, math.ceil(GRIPPER_STABLE_SECONDS / period))
        maximum_steps = math.ceil(GRIPPER_TIMEOUT_SECONDS / period)
        history = {side: deque([measured[side][2]], maxlen=window_steps + 1) for side in grippers}
        pending = list(grippers)
        for index in range(maximum_steps):
            yield target
            current = self._measure(self.env.get_state())
            pending = []
            for side, openings in history.items():
                opening = current[side][2]
                openings.append(opening)
                stable = len(openings) == window_steps + 1 and max(openings) - min(openings) <= GRIPPER_STABLE_RANGE
                # A closing gripper can stop against an object at any aperture.
                # An opening gripper must actually reach the open end of travel.
                reached = target[side][2] == 0.0 or opening >= GRIPPER_OPEN_THRESHOLD
                if not stable or not reached:
                    pending.append(side)
            if index + 1 >= minimum_steps and not pending:
                return
        raise TimeoutError(
            f"Gripper completion timed out after {maximum_steps * period:g}s for {', '.join(pending or grippers)}; "
            "EEF pose references were held throughout"
        )

    def _targets(self, measured, arguments, *, relative):
        """Compose one absolute endpoint for relative or absolute trajectory execution."""
        import numpy as np
        from scipy.spatial.transform import Rotation

        target = {}
        for side, (position, orientation, opening) in measured.items():
            held_gripper = self.gripper_targets.get(side, opening)
            suffix = "_delta" if relative else ""
            position_key = eef_field_name(self.arms, side, "eef_position" + suffix)
            rotation_key = eef_field_name(self.arms, side, "eef_rotation" + suffix + "_deg")
            if relative:
                target_position = position + np.asarray(arguments.get(position_key, [0, 0, 0]))
                target_rotation = (Rotation.from_euler("xyz", arguments.get(rotation_key, [0, 0, 0]), degrees=True)
                                   * Rotation.from_rotvec(orientation)).as_rotvec()
            else:
                target_position = np.asarray(arguments.get(position_key, position), dtype=np.float64)
                target_rotation = (Rotation.from_euler("xyz", arguments[rotation_key], degrees=True).as_rotvec()
                                   if rotation_key in arguments else orientation.copy())
            target[side] = (target_position, target_rotation, held_gripper)
        return target

    def _native_action(self, poses):
        """Build absolute native references without recomposing any relative increment."""
        import numpy as np
        from ..backends.types import Arm, Position, RobotAction, Rotation

        fields = {}
        for side, (position, rotation, gripper) in poses.items():
            fields[f"{side}_arm"] = Arm(
                eef_position=Position(position[None]),
                eef_rotation=Rotation(rotation[None]),
            )
            fields[f"{side}_gripper"] = Position(np.array([[gripper]]), allow_relative=False)
        action = RobotAction(**fields)
        with np.errstate(over="ignore", invalid="ignore"):
            flat = self.env.flatten_action(action)
        if flat.shape != (1, self.env.action_dim) or not np.isfinite(flat).all():
            raise ValueError("Composed action must contain one finite timestep matching the native action layout")
        return action


def encode_observation(observation, image_info=None):
    import numpy as np
    from PIL import Image

    images = {}
    for camera, frame in observation["images"].items():
        buffer = io.BytesIO()
        depth = (image_info or {}).get(camera, {}).get("modality") == "depth"
        if depth:
            if frame.dtype != np.float32 or frame.ndim != 2 or not np.isfinite(frame).all() or (frame <= 0).any():
                raise ValueError(f"Camera {camera!r} must provide finite positive HxW float32 depth in metres")
            np.save(buffer, frame.astype("<f4", copy=False), allow_pickle=False)
        else:
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"Camera {camera!r} must provide HxWx3 uint8 RGB")
            Image.fromarray(frame).save(buffer, format="PNG")
        images[camera] = {
            "mimeType": "application/x-npy" if depth else "image/png",
            "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
            "width": frame.shape[1],
            "height": frame.shape[0],
            **(DEPTH_FORMAT if depth else {}),
        }
    return {"state": observation["state"], "images": images}


def observation_digest(observation):
    payload = {key: observation[key] for key in ("state", "images")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


STEREO_KEY = "neso/stereo"
STEREO_SCHEMA = "neso-stereo-v2"


def bind_stereo_capture(observation, cameras, *, frame="base"):
    """Seal RGB-only calibration. v2 explicitly uses the public robot base frame."""
    import numpy as np

    names = ("head", "left_wrist", "right_wrist") if frame == "scene" else ("main", "wrist")
    for name in names:
        camera = cameras[name]
        image = observation["images"][name]
        if (image["height"], image["width"]) != (camera["height"], camera["width"]):
            raise ValueError("Stereo calibration/RGB dimensions differ")
        K = np.asarray(camera["K"], dtype=float)
        T = np.asarray(camera["T_base_from_optical"], dtype=float)
        if (K.shape != (3, 3) or T.shape != (4, 4) or not np.isfinite(K).all()
                or not np.isfinite(T).all() or abs(np.linalg.det(K)) < 1e-12):
            raise ValueError("Invalid public stereo calibration")
    return {"schema": STEREO_SCHEMA, "status": "available", "frame": frame,
            "observation_id": uuid.uuid4().hex, "observation_sha256": observation_digest(observation),
            "cameras": cameras,
            "pixel_convention": "raw top-left [u,v]; u right, v down; optical +Z forward"}


def bind_camera_capture(observation, cameras, *, frame="base"):
    """Bind calibrated cameras to the synchronized RGB and depth images."""
    import numpy as np

    oid = uuid.uuid4().hex
    names = ("head", "left_wrist", "right_wrist") if frame == "scene" else ("main", "wrist")
    for name in names:
        camera = cameras[name]
        shape = (camera["height"], camera["width"])
        for key in (name, name + "_depth"):
            image = observation["images"][key]
            if (image["height"], image["width"]) != shape:
                raise ValueError("Camera calibration/depth dimensions differ")
        K = np.asarray(camera["K"], dtype=float)
        T = np.asarray(camera["T_base_from_optical"], dtype=float)
        if (K.shape != (3, 3) or T.shape != (4, 4) or not np.isfinite(K).all()
                or not np.isfinite(T).all() or abs(np.linalg.det(K)) < 1e-12):
            raise ValueError("Invalid public camera calibration")
    return {"schema": CAPTURE_SCHEMA, "status": "available", "observation_id": oid,
            **({"frame": frame} if frame != "base" else {}),
            "observation_sha256": observation_digest(observation), "cameras": cameras,
            "pixel_convention": "raw top-left [u,v]; u right, v down; optical +Z forward"}


def capture_observation(env, control, info):
    observation = env.get_observation()
    descriptions = (
        env.get_image_descriptions() if hasattr(env, "get_image_descriptions")
        else getattr(env, "image_descriptions", {})
    )
    images = image_metadata(
        descriptions, observation["images"], getattr(env, "image_modalities", {}),
    )
    result = encode_observation(
        {"state": control.state_dict(observation["state"]), "images": observation["images"]}, images,
    )
    frame = {"frame": "scene"} if getattr(env, "environment", None) == "RoboDojo" else {}
    plugin = os.environ.get("NESO_GEOMETRY_PLUGIN")
    cameras = None
    if getattr(env, "enable_depth", False) and hasattr(env, "get_camera_calibration"):
        try:
            cameras = env.get_base_camera_calibration(observation["images"])
            capture = bind_camera_capture(result, cameras, **frame)
        except Exception as error:
            # Preserve RGB/state and successful native execution if optional
            # geometry is unavailable. The Plugin reports an enhancement warning.
            capture = {"schema": CAPTURE_SCHEMA, "status": "unavailable",
                       "reason": type(error).__name__ + ": " + str(error)}
        if plugin in {"rgbd-grounding", "rgbd-triangulation"}:
            capture["rgb_only_receipt"] = True
        result["_meta"] = {CAPTURE_KEY: capture}
    # Raw does not attach stereo calibration, even with a dataset stereo flag.
    if (getattr(env, "enable_stereo", False)
          and plugin in {"triangulation", "rgbd-triangulation"}
          and (not getattr(env, "enable_depth", False) or plugin == "rgbd-triangulation")):
        try:
            if cameras is None:
                cameras = env.get_base_camera_calibration(observation["images"])
            capture = bind_stereo_capture(result, cameras, **frame)
            depth_capture = result.get("_meta", {}).get(CAPTURE_KEY, {})
            if depth_capture.get("status") == "available":
                capture["observation_id"] = depth_capture["observation_id"]
        except Exception as error:
            capture = {"schema": STEREO_SCHEMA, "status": "unavailable",
                       "reason": type(error).__name__ + ": " + str(error)}
        result.setdefault("_meta", {})[STEREO_KEY] = capture
    info["images"] = images
    return result


def action_observation(result, env, control, info):
    """Return the final observation, surfacing execution/capture failures as tool errors."""
    task_success = result["task_success"]
    if result.get("error") is not None:
        raise RuntimeError(
            f"Action execution failed: {result['error']}. Motion may have been partially applied; "
            "do not automatically repeat the movement. Use get_observation to inspect the current state."
        )
    try:
        observation = capture_observation(env, control, info)
        return {"task_success": task_success, "observation": observation,
                **({"feedback": result["feedback"]} if "feedback" in result else {})}
    except Exception as exc:
        raise RuntimeError(
            "Final observation failed after action execution ("
            f"task_success={task_success}): {type(exc).__name__}: {exc}. "
            "The movement has already executed; use get_observation to retry feedback, "
            "do not repeat the movement."
        ) from exc
