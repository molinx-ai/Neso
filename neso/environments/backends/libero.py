"""LIBERO's native tasks, cameras and OSC controller through the local robot API."""

# Adapted from MolinxScale at 7f7f9b2b (Apache-2.0).

import base64
import gzip
import math
import os
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar
import xml.etree.ElementTree as ET
import zlib

import numpy as np
from scipy.spatial.transform import Rotation as ScipyRotation

from .base import SimRobotEnvironment, StepResultError
from .types import Arm, Position, RobotState, Rotation, RotationRepresentation

# robosuite OSC_POSE scales and LIBERO's translated Franka base reference.
OSC_POS_SCALE = 0.05
OSC_ROT_SCALE = 0.5
GRIPPER_OPEN_WIDTH = 0.04
_MODEL_XML_PREFIX = "gzip-base64:"


def decode_model_xml(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("model_file must be nonempty XML or gzip-base64 encoded XML")
    if value.startswith(_MODEL_XML_PREFIX):
        try:
            value = gzip.decompress(base64.b64decode(value[len(_MODEL_XML_PREFIX):], validate=True)).decode("utf-8")
        except (ValueError, OSError, EOFError, UnicodeError, zlib.error) as exc:
            raise ValueError("Invalid compressed model_file") from exc
    try:
        root = ET.fromstring(value)
    except ET.ParseError as exc:
        raise ValueError("Invalid model_file") from exc
    if root.tag != "mujoco":
        raise ValueError("model_file must contain a mujoco root")
    return value


def encode_model_xml(value):
    value = decode_model_xml(value)
    return _MODEL_XML_PREFIX + base64.b64encode(gzip.compress(value.encode("utf-8"), mtime=0)).decode("ascii")


def local_model_xml(value):
    """Relocate saved LIBERO/robosuite asset paths to installed package assets."""
    from libero.libero import get_libero_path
    import robosuite

    root = ET.fromstring(decode_model_xml(value))
    for element in root.iter():
        name = element.get("file")
        if not name:
            continue
        parts = Path(name).parts
        if "robosuite" in parts:
            index = max(i for i, part in enumerate(parts) if part == "robosuite")
            candidate = Path(robosuite.__file__).resolve().parent.joinpath(*parts[index+1:])
        elif "assets" in parts and ({"libero", "chiliocosm"} & set(parts)):
            index = max(i for i, part in enumerate(parts) if part == "assets")
            candidate = Path(get_libero_path("assets")).joinpath(*parts[index+1:])
        else:
            candidate = Path(name)
        if not candidate.is_file():
            raise ValueError(f"Expert model asset not found in the installed runtime: {candidate}")
        element.set("file", str(candidate))
    return ET.tostring(root, encoding="unicode")


@contextmanager
def numpy_safe_globals():
    """Allow the NumPy arrays stored in LIBERO's torch-serialized reset presets."""
    import torch

    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:
        from numpy.core.multiarray import _reconstruct
    allowlist = [
        (_reconstruct, "numpy.core.multiarray._reconstruct"),
        (_reconstruct, "numpy._core.multiarray._reconstruct"),
        np.ndarray, np.dtype,
        *(getattr(np.dtypes, name) for name in np.dtypes.__all__),
    ]
    with torch.serialization.safe_globals(allowlist):
        yield


def _mute_cameras(env):
    inner = env.env
    cameras = [name for name in inner.observation_names if name.endswith(("_image", "_depth"))]
    for name in cameras:
        inner.modify_observable(name, "enabled", False)
    return cameras


def _fingerpad_corners(sim, robot):
    import mujoco

    corners_by_side = []
    signs = np.array([[1 if i & (1 << j) else -1 for j in range(3)] for i in range(8)])
    for side in ("left", "right"):
        names = robot.gripper.important_geoms[side + "_fingerpad"]
        if len(names) != 1:
            raise ValueError("Expected one box fingerpad per Panda finger")
        geom = sim.model.geom_name2id(names[0])
        if sim.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError("Expected box geometry for Panda fingerpad")
        center = np.asarray(sim.data.geom_xpos[geom], dtype=float)
        R = np.asarray(sim.data.geom_xmat[geom], dtype=float).reshape(3, 3)
        corners = (signs * sim.model.geom_size[geom]) @ R.T + center
        corners_by_side.append(corners)
    return corners_by_side


class Libero(SimRobotEnvironment):
    default_gpus_per_env = 0.0
    robot_type = "single_franka"
    image_key_map: ClassVar[dict[str, str]] = {"main": "main", "wrist": "wrist"}
    image_descriptions: ClassVar[dict[str, str]] = {
        "main": "Fixed external agentview camera looking across the tabletop workspace toward the robot.",
        "wrist": "Eye-in-hand camera mounted on the robot wrist, moving with the gripper and viewing its workspace.",
    }
    eef_frame = "world"
    eef_frame_description = (
        "Native LIBERO / MuJoCo world frame, without an adapter base offset or axis rotation; +Z is upward. "
        "EEF positions are the measured grip_site site_xpos, and orientations use the native EEF axes."
    )
    num_warmup_steps = 10
    _defer_task_evaluation = False
    _native_step_failed = False
    _task_failure = None
    # Conservative planning rate for measured Panda motion, in full strokes/s.
    gripper_travel_per_second = 1.6
    control_info: ClassVar[dict] = {
        "command_frequency_hz": 20,
        "simulation_seconds_per_action": 1.0 / 20,
        "position_delta_limits_m": {"min": [-OSC_POS_SCALE] * 3, "max": [OSC_POS_SCALE] * 3},
        "rotation_delta_limits_rad": {"min": [-OSC_ROT_SCALE] * 3, "max": [OSC_ROT_SCALE] * 3},
        "limit_description": (
            "OSC_POSE deltas are clipped componentwise: position in metres, rotation vector in radians. "
            "These are command bounds, not speed limits or guaranteed achieved motion. Each native step advances "
            "one control period without waiting for arrival. Dynamics, contacts and joint torque limits "
            "can prevent reaching the target. Physical EEF speed limits are not reported."
        ),
    }

    @property
    def action_layout(self):
        return [
            {"path": ["left_arm", "eef_position"], "type": "Position", "dim": 3,
             "labels": ["eef_x", "eef_y", "eef_z"]},
            {"path": ["left_arm", "eef_rotation"], "type": "Rotation", "dim": 3,
             "representation": RotationRepresentation.ROT_VEC.value, "labels": ["eef_rx", "eef_ry", "eef_rz"]},
            {"path": ["left_gripper"], "type": "Position", "dim": 1,
             "labels": ["gripper"], "allow_relative": False},
        ]

    @property
    def state_layout(self):
        return self.action_layout

    @property
    def fps(self):
        return self.control_info["command_frequency_hz"]

    def get_control_info(self):
        """Read native timing without advancing physics or rendering."""
        inner = self.env.env
        frequency = float(getattr(inner, "control_freq", self.fps))
        timestep = getattr(inner, "model_timestep", None)
        return {
            "command_frequency_hz": frequency,
            "simulation_seconds_per_action": 1.0 / frequency,
            "physics_timestep_seconds": float(timestep) if timestep is not None else None,
            "controller_frequency_hz": 1.0 / timestep if timestep is not None else None,
        }

    def get_robot_base_position(self):
        """Return the measured mounting-base origin in native world metres, without rounding."""
        inner = self.env.env
        if len(inner.robots) != 1:
            raise ValueError("LIBERO coordinate references require one robot")
        root = inner.robots[0].robot_model.root_body
        base = np.asarray(inner.sim.data.get_body_xpos(root), dtype=float)
        if base.shape != (3,) or not np.isfinite(base).all():
            raise ValueError("Invalid measured LIBERO robot base position")
        return base.copy()

    def get_coordinate_references(self):
        """Read the single robot base and arena support height in native world metres."""
        import mujoco

        inner = self.env.env
        model, data = inner.sim.model, inner.sim.data
        base = self.get_robot_base_position()
        height = None
        reference = "Unavailable: no reviewed horizontal arena support surface was found."
        if "table_top" in model.site_names:
            height = float(data.get_site_xpos("table_top")[2])
            reference = "Native world Z of the arena table_top site."
        else:
            # These fixed arena bodies exclude task objects and other furniture.
            for name in ("coffee_table", "living_room_table", "study_table"):
                if name not in model.body_names:
                    continue
                root_id = model.body_name2id(name)
                tops = []
                for geom in range(model.ngeom):
                    if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX or model.geom_group[geom] != 0:
                        continue
                    body = int(model.geom_bodyid[geom])
                    while body != 0 and body != root_id:
                        body = int(model.body_parentid[body])
                    if body != root_id:
                        continue
                    vertical = np.abs(np.asarray(data.geom_xmat[geom]).reshape(3, 3)[2])
                    if not np.isclose(vertical.max(), 1.0, rtol=0.0, atol=1e-5):
                        continue
                    tops.append(float(data.geom_xpos[geom][2] + vertical @ model.geom_size[geom]))
                if tops:
                    height = max(tops)
                    reference = f"Upper horizontal collision-box surface of the fixed {name} arena body, in native world Z."
                break
            if height is None and not any(name in model.body_names for name in
                                          ("table", "coffee_table", "living_room_table", "study_table")):
                if "floor" in model.geom_names:
                    geom = model.geom_name2id("floor")
                    vertical = np.asarray(data.geom_xmat[geom]).reshape(3, 3)[2, 2]
                    if (model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE
                            and np.isclose(abs(vertical), 1.0, rtol=0.0, atol=1e-5)):
                        height = float(data.geom_xpos[geom][2])
                        reference = "Native world Z of the horizontal floor plane; this scene has no reviewed table body."
        if height is not None and not np.isfinite(height):
            raise ValueError("Invalid LIBERO work-surface height")
        return {
            "robot_base_positions_m": {"left": [round(float(value), 4) or 0.0 for value in base]},
            "work_surface_height_m": height,
            "work_surface_height_reference": reference,
        }

    def build_task_runtime(self):
        from ..tasks.libero import build_runtime

        return build_runtime(self)

    def __init__(self, task: str | int, suite: str = "libero_spatial",
                 resolution: int | tuple[int, int] = 256, *, enable_depth: bool = False,
                 enable_stereo: bool = False):
        """Configure a registered LIBERO task with main and wrist cameras.

        Args:
            task: Registered task name or zero-based task index within suite.
            suite: Benchmark suite name, case insensitive. Defaults to libero_spatial.
            resolution: Positive image size, or [height, width], shared by both cameras.
            enable_depth: Include aligned HxW float32 optical-axis depth in metres.
            enable_stereo: Attach capture-bound main/wrist calibration without rendering depth.

        Reset selects the initial state. Native horizon termination is disabled;
        LIBERO's done flag reports task success and the caller owns episode budgets.
        Native simulation steps omit camera observables. Tool actions evaluate
        the task and read wrist segmentation at the end of the action. They
        record stove switch contact and toppling as they happen. Observation
        requests render RGB and optional depth.
        """
        if not isinstance(enable_depth, bool):
            raise TypeError("enable_depth must be a boolean")
        if not isinstance(enable_stereo, bool):
            raise TypeError("enable_stereo must be a boolean")
        self.enable_stereo = enable_stereo
        if isinstance(task, bool) or not isinstance(task, (str, int)):
            raise TypeError("task must be a registered LIBERO task name or a zero-based integer index")
        if not isinstance(suite, str):
            raise TypeError("suite must be a LIBERO benchmark suite name string")
        if not suite:
            raise ValueError("suite must be a nonempty LIBERO benchmark suite name")
        if isinstance(resolution, int) and not isinstance(resolution, bool):
            height = width = resolution
        elif isinstance(resolution, (tuple, list)) and len(resolution) == 2:
            height, width = resolution
        else:
            raise ValueError("resolution must be a positive integer or a [height, width] pair of positive integers")
        if any(isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in (height, width)):
            raise ValueError("resolution must be a positive integer or a [height, width] pair of positive integers")
        self.suite = suite.lower()
        catalog = self._task_suite(self.suite)
        names = catalog.get_task_names()
        if isinstance(task, str):
            if task not in names:
                raise ValueError(f"Unknown LIBERO task {task!r} in {self.suite!r}; available tasks: {names}")
            index = names.index(task)
        else:
            if not 0 <= task < len(names):
                raise ValueError(f"LIBERO task index {task} is out of range for {self.suite!r} (0..{len(names) - 1})")
            index = task
        selected = catalog.get_task(index)
        self.task, self.task_index, self._task_catalog = selected.name, index, catalog
        self._image_shape = (height, width)
        self.enable_depth = enable_depth
        self.image_key_map = dict(type(self).image_key_map)
        self.image_descriptions = dict(type(self).image_descriptions)
        self.image_modalities = {}
        if enable_depth:
            for camera in ("main", "wrist"):
                name = f"{camera}_depth"
                self.image_key_map[name] = name
                self.image_descriptions[name] = f"Depth aligned pixel-for-pixel with {camera} RGB. {self.image_descriptions[camera]}"
                self.image_modalities[name] = "depth"

        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
        self.env = OffScreenRenderEnv(
            bddl_file_name=os.path.join(get_libero_path("bddl_files"), selected.problem_folder, selected.bddl_file),
            camera_heights=height, camera_widths=width, camera_depths=enable_depth,
            control_freq=self.fps, ignore_done=True,
        )
        try:
            self.env.seed(0)
            self.env.reset()
            self._cameras = _mute_cameras(self.env)
        except BaseException:
            self.close()
            raise
        self._state_cache = None

    @classmethod
    def list_tasks(cls, suite: str = "libero_spatial") -> list[str]:
        """List registered tasks in suite-index order without creating a renderer.

        Args:
            suite: Benchmark suite name, case insensitive. Defaults to libero_spatial.
        """
        if not isinstance(suite, str):
            raise TypeError("suite must be a LIBERO benchmark suite name string")
        if not suite:
            raise ValueError("suite must be a nonempty LIBERO benchmark suite name")
        return list(cls._task_suite(suite.lower()).get_task_names())

    def _reset(self, init_state: int | np.ndarray = 0, *, curriculum: dict | None = None,
               reference_state: list[float] | None = None, model_file: str | None = None,
               gripper_target: float | None = None):
        """Load a preset with warmup, or restore a simulator snapshot without stepping.

        Args:
            init_state: Preset index (wrapped modulo preset count), or a finite,
                flat state from native get_sim_state() for the same task/model.
                Arrays restore time, all qpos and all qvel without warmup or
                opening the fingers. Defaults to preset 0 with normal warmup.
            curriculum: Trusted expert-start metadata: stage (full_start,
                grasp_complete, lift_peak) and the same demo's full_start
                reference_state. Restores the original lift baseline without
                stepping; mid-trajectory grasp annotations require live contact.
            reference_state: Original complete state of the same expert episode.
                Binds task references before evaluating a mid-trajectory start.
            model_file: Expert MuJoCo model XML content, optionally gzip-base64 encoded.
                Asset paths are relocated to the installed simulator packages.
            gripper_target: Optional normalized target retained by later pose
                moves (0 closed, 1 open), without stepping during reset.
        """
        self._task_failure = None
        explicit_state = isinstance(init_state, (list, tuple, np.ndarray))
        if isinstance(init_state, (bool, np.bool_)):
            raise TypeError("init_state must be an integer index or a simulator state array, not a boolean")
        if isinstance(init_state, (int, np.integer)):
            with numpy_safe_globals():
                states = self._task_catalog.get_task_init_states(self.task_index)
            init_state = states[int(init_state) % states.shape[0]]
        elif isinstance(init_state, (list, tuple, np.ndarray)):
            init_state = np.asarray(init_state)
            if (init_state.ndim != 1 or init_state.size == 0 or init_state.dtype.kind not in ("i", "u", "f")
                    or not np.isfinite(init_state).all()):
                raise ValueError("init_state must be a finite, nonempty, one-dimensional numeric state array")
            expected = self.env.get_sim_state().size
            if model_file is None and init_state.size != expected:
                raise ValueError(
                    f"init_state has {init_state.size} values; expected {expected} for {self.suite}/{self.task}. "
                    "Use the complete get_sim_state() array from the same task/model, not an EEF pose."
                )
        else:
            raise TypeError("init_state must be an integer index or a simulator state array")
        if gripper_target is not None:
            if (not explicit_state or curriculum is not None or isinstance(gripper_target, bool)
                    or not isinstance(gripper_target, (int, float)) or not np.isfinite(gripper_target)
                    or not 0 <= gripper_target <= 1):
                raise ValueError("gripper_target requires an explicit state and a finite target in [0,1], without curriculum")
        if model_file is not None:
            if not explicit_state:
                raise ValueError("model_file requires an explicit expert init_state")
            prepared_xml = local_model_xml(model_file)
        if reference_state is not None:
            original = np.asarray(reference_state)
            if (not explicit_state or curriculum is not None or original.shape != init_state.shape
                    or original.dtype.kind not in ("i", "u", "f") or not np.isfinite(original).all()
                    or original[0] > init_state[0]):
                raise ValueError("reference_state requires an explicit later state of the same model, without curriculum")
        self.task_reference_state = None if reference_state is None else original.tolist()
        reference = None
        if curriculum is not None:
            if (not explicit_state or not isinstance(curriculum, dict)
                    or set(curriculum) != {"stage", "reference_state"}
                    or curriculum["stage"] not in {"full_start", "grasp_complete", "lift_peak"}):
                raise ValueError("curriculum requires an explicit state, stage and reference_state")
            reference = np.asarray(curriculum["reference_state"])
            if (reference.shape != init_state.shape or reference.dtype.kind not in ("i", "u", "f")
                    or not np.isfinite(reference).all() or reference[0] > init_state[0]):
                raise ValueError("curriculum reference_state must be a finite earlier snapshot of the same model")
            if curriculum["stage"] == "full_start" and not np.array_equal(reference, init_state):
                raise ValueError("full_start must equal its reference_state")
        self.curriculum_progress = None
        self.restored_gripper_target = None
        self.env.reset()
        if model_file is not None:
            self.env.reset_from_xml_string(prepared_xml)
            if init_state.size != self.env.get_sim_state().size:
                raise ValueError("Expert init_state dimension does not match model_file")
        # reset rebuilds observables; mute again before state loading and warmup.
        self._cameras = _mute_cameras(self.env)
        if reference is not None:
            native = self.env.env
            goals = native.parsed_problem["goal_state"]
            if len(goals) != 1 or len(goals[0]) != 3 or goals[0][0].lower() != "on":
                raise ValueError("curriculum requires one On(object, object) goal")
            target = native.get_object(goals[0][1])
            if target is None or goals[0][1] not in native.objects_dict:
                raise ValueError("curriculum requires a movable target object")
            self.env.set_init_state(reference)
            reference_position = native.sim.data.get_body_xpos(target.root_body)
            self.curriculum_progress = {
                "stage": curriculum["stage"],
                "reference_height": float(reference_position[2]),
                "reference_position": [float(x) for x in reference_position],
            }
        self.env.set_init_state(init_state)
        self._state_cache = None
        if explicit_state:
            robot = self.env.env.robots[0]
            # Flattened MuJoCo state excludes OSC goals and nullspace posture.
            # Refresh them from the restored joints without advancing physics.
            robot.controller.update_initial_joints(robot.sim.data.qpos[robot._ref_joint_pos_indexes].copy())
            hold_restored_gripper(self)
            if gripper_target is not None:
                self.restored_gripper_target = float(gripper_target)
            if curriculum is not None:
                # Keep the expert's open/close command on subsequent pose moves.
                # Do not move the fingers or advance physics during reset.
                self.restored_gripper_target = 1.0 if curriculum["stage"] == "full_start" else 0.0
            return
        _open_gripper_and_warmup(self, self.num_warmup_steps)
        self.restored_gripper_target = 1.0

    def run_control_action(self, execute):
        """Evaluate a tool action once using its final physical state."""
        if getattr(self, "_task_evaluator", None) is None:
            return execute()
        if self._defer_task_evaluation:
            raise RuntimeError("Overlapping LIBERO control actions")
        self.get_task_metrics()
        start_step = self.step_count
        native = self.env.env
        instance_methods = vars(native)
        had_override = "_check_success" in instance_methods
        original = instance_methods.get("_check_success")
        # Native step calls this for both its unused sparse reward and done.
        native._check_success = lambda: False
        self._defer_task_evaluation = True
        self._native_step_failed = False
        try:
            result = execute()
        finally:
            self._defer_task_evaluation = False
            if had_override:
                native._check_success = original
            else:
                del native._check_success
        try:
            if self.step_count == start_step or result.get("state_error"):
                return result
            return self._update_task_result(result)
        except StepResultError as exc:
            return exc.result
        finally:
            if self._native_step_failed:
                self.env.close()

    def _update_task_result(self, result):
        if self._defer_task_evaluation:
            result.update(task_success=False, metrics=None, state_error=None, step_count=self.step_count,
                          peak_progress=self._task_peak_progress)
            if result["error"] is None:
                try:
                    observe_switches = getattr(self._task_evaluator.runtime, "observe_switches", None)
                    if observe_switches is not None:
                        observe_switches()
                    self._check_toppling()
                except Exception as exc:
                    self._task_error = f"{type(exc).__name__}: {exc}"
                    result.update(error=self._task_error, state_error=self._task_error)
            return result
        result = super()._update_task_result(result, update_peak=False)
        self._check_toppling(result["metrics"])
        if self._task_failure:
            result.update(task_failure=self._task_failure, task_success=False)
            if result["metrics"] is not None and result["metrics"]["task_success"]:
                result["metrics"]["task_success"] = self._task_metrics["task_success"] = 0.
                if result["metrics"].get("task_progress") == 1.:
                    progress = math.nextafter(1., 0.)
                    result["metrics"]["task_progress"] = self._task_metrics["task_progress"] = progress
        self._update_task_peak(result)
        return result

    def _check_toppling(self, metrics=None):
        evaluator = self._task_evaluator
        if evaluator is None or self._task_failure:
            return
        check = getattr(evaluator.runtime, "toppled_object", None)
        if check is not None and (target := check(evaluator.task, metrics)) is not None:
            self._task_failure = f"Object toppled: {target}"

    def _step(self, action):
        """Convert absolute arm-base EEF targets to clipped native OSC deltas."""
        flat = np.asarray(action, dtype=np.float32)
        target_rotation = ScipyRotation.from_rotvec(flat[3:6])
        current_position, current_rotation, _ = self._read_proprio()
        position = np.clip((flat[:3] - current_position) / OSC_POS_SCALE, -1.0, 1.0)
        rotation = np.clip((target_rotation * current_rotation.inv()).as_rotvec() / OSC_ROT_SCALE, -1.0, 1.0)
        gripper = np.clip(1.0 - 2.0 * flat[6:7], -1.0, 1.0)
        if 0.0 < flat[6] < 1.0:
            # Pose moves retain the measured aperture after snapshot restore.
            # Panda's native command is incremental, so a fractional opening
            # needs an explicit actuator target and a zero incremental command.
            target = 2.0 * float(flat[6]) - 1.0
            self.env.env.robots[0].gripper.current_action = np.array([target, -target])
            gripper[0] = 0.0
        try:
            _, _, done, _ = self.env.step(np.concatenate([position, rotation, gripper]))
        except Exception as exc:
            if self._defer_task_evaluation:
                self._native_step_failed = True
            else:
                self.env.close()
            return False, str(exc)
        return bool(done), None

    def get_images(self):
        """Render synchronized RGB and optional metric depth; keep native steps render-free."""
        inner = self.env.env
        for name in self._cameras:
            inner.modify_observable(name, "enabled", True)
        try:
            obs = inner._get_observations(force_update=True)
        finally:
            for name in self._cameras:
                inner.modify_observable(name, "enabled", False)
        images = {"main": obs["agentview_image"][::-1], "wrist": obs["robot0_eye_in_hand_image"][::-1]}
        if self.enable_depth:
            from robosuite.utils.camera_utils import get_real_depth_map
            for camera, native in (("main", "agentview"), ("wrist", "robot0_eye_in_hand")):
                depth = obs[f"{native}_depth"][::-1, :, 0]
                images[f"{camera}_depth"] = get_real_depth_map(inner.sim, depth).astype(np.float32)
        return images

    def get_wrist_visible_bodies(self):
        """Find bodies whose subtree covers at least 1/4096 of the wrist frame."""
        import mujoco
        from robosuite.utils.camera_utils import get_camera_segmentation

        sim = self.env.env.sim
        height, width = self._image_shape
        segmentation = get_camera_segmentation(sim, "robot0_eye_in_hand", height, width)
        if segmentation.shape != (height, width, 2):
            raise ValueError("Invalid wrist segmentation dimensions")
        geom_pixels = segmentation[..., 1][segmentation[..., 0] == mujoco.mjtObj.mjOBJ_GEOM]
        geom_ids, geom_counts = np.unique(geom_pixels, return_counts=True)
        body_pixels = {}
        for geom, count in zip(geom_ids, geom_counts, strict=True):
            if not 0 <= geom < sim.model.ngeom:
                raise ValueError("Invalid geom ID in wrist segmentation")
            body = int(sim.model.geom_bodyid[geom])
            while body > 0:
                body_pixels[body] = body_pixels.get(body, 0) + int(count)
                body = int(sim.model.body_parentid[body])
        min_pixels = math.ceil(height * width / 64**2)
        return {body for body, count in body_pixels.items() if count >= min_pixels}

    def get_state(self):
        """Read measured native world EEF pose and normalized gripper opening."""
        now = float(self.env.env.sim.data.time)
        if self._state_cache is not None and self._state_cache[0] == now:
            return self._state_cache[1]
        position, rotation, width = self._read_proprio()
        state = RobotState(
            left_arm=Arm(
                eef_position=Position(position.astype(np.float32)[None]),
                eef_rotation=Rotation(rotation.as_rotvec().astype(np.float32)[None], RotationRepresentation.ROT_VEC),
            ),
            left_gripper=Position(np.clip(np.array([[width / GRIPPER_OPEN_WIDTH]], dtype=np.float32), 0.0, 1.0),
                                  allow_relative=False),
        )
        self._state_cache = (now, state)
        return state

    def get_camera_calibration(self, images):
        """Read optical camera transforms at the current RGB capture's physics step."""
        from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix

        sim = self.env.env.sim
        cameras = {}
        for name, native in (("main", "agentview"), ("wrist", "robot0_eye_in_hand")):
            height, width = images[name].shape[:2]
            cameras[name] = {"width": width, "height": height,
                             "K": get_camera_intrinsic_matrix(sim, native, height, width).tolist(),
                             "T_world_from_optical": get_camera_extrinsic_matrix(sim, native).tolist()}
        return cameras

    def _gripper_aperture_m(self):
        """Read Panda inner-pad separation and full-travel separation without stepping."""
        import mujoco

        inner = self.env.env
        robot = inner.robots[0]
        model, data = inner.sim.model, inner.sim.data
        joints = [model.joint_name2id(name) for name in robot.gripper.joints]
        if len(joints) != 2 or any(model.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE for j in joints):
            raise ValueError("Metric Panda aperture requires two sliding finger joints")
        axes = np.asarray(data.xaxis[joints], dtype=float)
        if not np.isfinite(axes).all() or not np.allclose(axes[0], axes[1], rtol=0., atol=1e-6):
            raise ValueError("Panda finger axes must be parallel with the same positive direction")
        positions = np.asarray(data.qpos[robot._ref_gripper_joint_pos_indexes], dtype=float)
        limits = np.asarray(model.jnt_range[joints], dtype=float)
        projections = [corners @ axes[0] for corners in _fingerpad_corners(inner.sim, robot)]
        gap = float(projections[0].min() - projections[1].max())
        maximum = gap + (limits[0, 1] - positions[0]) + (positions[1] - limits[1, 0])
        if not np.isfinite([gap, maximum]).all() or maximum <= 0:
            raise ValueError("Invalid measured Panda inner-pad opening")
        return max(0.0, gap), float(maximum)

    def get_gripper_openings_m(self):
        """Measured inner fingertip-pad gap, in metres; this is not a grasp detector."""
        return {"left": self._gripper_aperture_m()[0]}

    def get_gripper_max_opening_m(self):
        """Nominal inner-pad gap at the current model's full finger travel."""
        return self._gripper_aperture_m()[1]

    def get_gripper_sample(self):
        """Measured aperture at one native control time, without rendering."""
        inner = self.env.env
        robot = inner.robots[0]
        opening = np.clip(np.abs(inner.sim.data.qpos[robot._ref_gripper_joint_pos_indexes]) / GRIPPER_OPEN_WIDTH, 0., 1.)
        if len(opening) != 2 or not np.isfinite(opening).all():
            raise ValueError("Invalid measured Panda opening")
        return {"sim_time": float(inner.sim.data.time),
                "opening_normalized": dict(zip(("left", "right"), opening.tolist()))}

    def estimate_gripper_steps(self, target, period):
        """Budget travel from both fingers and the integrated actuator target."""
        openings = tuple(self.get_gripper_sample()["opening_normalized"].values())
        command = np.asarray(self.env.env.robots[0].gripper.current_action, dtype=float)
        if command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError("Invalid Panda gripper actuator target")
        commanded_openings = np.clip((1 + command * [1, -1]) / 2, 0, 1)
        distance = max(abs(target - opening) for opening in (*openings, *commanded_openings))
        return math.ceil(distance / (self.gripper_travel_per_second * period))

    def _read_proprio(self):
        robot = self.env.env.robots[0]
        data = robot.sim.data
        position = np.array(data.site_xpos[robot.eef_site_id], dtype=np.float64)
        rotation = ScipyRotation.from_quat(data.get_body_xquat(robot.robot_model.eef_name), scalar_first=True)
        width = float(data.qpos[robot._ref_gripper_joint_pos_indexes[0]])
        return position, rotation, width

    def close(self):
        env, self.env = self.env, None
        if env is not None:
            env.close()

    @staticmethod
    def _task_suite(suite):
        from libero.libero import benchmark
        suites = benchmark.get_benchmark_dict()
        if suite not in suites:
            raise ValueError(f"Unknown LIBERO suite {suite!r}; available suites: {list(suites)}")
        return suites[suite]()


def hold_restored_gripper(environment):
    """Anchor omitted actuator targets at loaded finger positions, without stepping."""
    robot = environment.env.env.robots[0]
    positions, _, actuators, limits = _panda_gripper(robot)
    # MuJoCo's flattened state has qpos/qvel, but no actuator commands or
    # PandaGripper's integrated target. Preserve physical qpos and qvel exactly.
    target = np.clip(robot.sim.data.qpos[positions], limits[:, 0], limits[:, 1])
    robot.sim.data.ctrl[actuators] = target
    robot.gripper.current_action = 2 * (target - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1
    robot.sim.forward()


def _panda_gripper(robot):
    positions = robot._ref_gripper_joint_pos_indexes
    velocities = robot._ref_gripper_joint_vel_indexes
    actuators = robot._ref_joint_gripper_actuator_indexes
    limits = np.asarray(robot.sim.model.actuator_ctrlrange[actuators])
    # robosuite 1.4.0 Panda: finger 1 opens toward +q, finger 2 toward -q.
    # Position actuators use joint coordinates directly (normally +0.04/-0.04 m).
    if (len(positions) != 2 or len(velocities) != 2 or limits.shape != (2, 2)
            or not np.isfinite(limits).all()
            or not (limits[0, 0] == 0 < limits[0, 1] and limits[1, 0] < 0 == limits[1, 1])):
        raise ValueError("LIBERO reset requires the two-finger Panda position-actuator layout")
    return positions, velocities, actuators, limits


def reset_with_open_gripper(environment, **arguments):
    """Compatibility helper; LIBERO now prepares its gripper inside reset()."""
    if isinstance(environment, Libero):
        return environment.reset(**arguments)
    # Keep the backend's preset loading, validation and camera setup. Its warmup
    # closes the gripper, so defer those same steps until after state setup.
    warmup_steps = environment.num_warmup_steps
    environment.num_warmup_steps = 0
    try:
        result = environment.reset(**arguments)
    finally:
        environment.num_warmup_steps = warmup_steps
    if result.get("error") is not None:
        return result

    _open_gripper_and_warmup(environment, warmup_steps)
    return result


def _open_gripper_and_warmup(environment, warmup_steps):
    robot = environment.env.env.robots[0]
    sim = robot.sim
    positions, velocities, actuators, limits = _panda_gripper(robot)
    opened = np.array([limits[0, 1], limits[1, 0]])
    sim.data.qpos[positions] = opened
    sim.data.qvel[velocities] = 0
    sim.data.ctrl[actuators] = opened
    # PandaGripper.format_action integrates a normalized actuator target.
    # Updating qpos alone would let this stale target pull the fingers closed.
    robot.gripper.current_action = np.array([1., -1.])
    sim.forward()  # Refresh kinematics without advancing simulation time.

    action = np.zeros(7, dtype=np.float32)
    action[6] = -1.0  # Native robosuite open command; all arm deltas remain zero.
    try:
        for _ in range(warmup_steps):
            environment.env.step(action)
        if np.any(sim.data.qpos[positions] / opened < 0.95):
            raise RuntimeError("LIBERO gripper did not remain open during reset warmup")
    finally:
        # Direct state writes need invalidation even when no warmup steps run.
        environment._state_cache = None
