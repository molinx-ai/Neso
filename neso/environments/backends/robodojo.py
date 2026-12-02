"""RoboDojo tasks running directly in their environment process."""

# Adapted from MolinxScale at 7f7f9b2b (Apache-2.0).

import argparse
import math
from copy import deepcopy
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np

from .base import ActionSpace, SimRobotEnvironment, simulator_context, source_root, source_tasks


X5_TCP_OFFSET = (0.149335, -0.000002, -0.000854)  # link6 to distal inner-pad midpoint, metres
X5_CLOSED_FINGERTIP_GAP_M = 0.000807
X5_FINGER_TRAVEL_M = 0.044


class IKPlanningRejected(RuntimeError):
    """A target failed IK before either arm received a command."""

    def __init__(self, side):
        super().__init__(f"RoboDojo {side} arm IK failed")
        self.diagnostics = {"reason": "ik_failed", "arm": side}


def _tcp_offset_in_scene(quaternion_wxyz):
    """Rotate the grasp-site offset from link6 axes into the scene."""
    from scipy.spatial.transform import Rotation

    quaternion = np.asarray(quaternion_wxyz, dtype=float)
    return Rotation.from_quat(quaternion[[1, 2, 3, 0]]).apply(X5_TCP_OFFSET)


class _ExternalPolicy:
    """Policy execution/reset is owned by Neso, outside the simulator."""

    def __init__(self, **kwargs):
        pass

    def call(self, *, func_name, **kwargs):
        if func_name != "reset":
            raise RuntimeError("The RoboDojo environment cannot run policy inference")


class _RewardLayout:
    """Copy pose feedback to CPU at the upstream NumPy reward boundary."""

    def __init__(self, layout):
        self.layout = layout

    def __getattr__(self, name):
        return getattr(self.layout, name)

    def get_instance_pose(self, *args, **kwargs):
        import torch

        return tuple(value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
                     for value in self.layout.get_instance_pose(*args, **kwargs))


def prepare_reward_layout(parser):
    # reset() calls initialize() again, replacing the parser's layout manager.
    original_initialize = parser.initialize

    def initialize(env):
        original_initialize(env)
        parser.layout_manager = _RewardLayout(parser.layout_manager)

    parser.initialize = initialize
    if hasattr(parser, "layout_manager"):
        parser.layout_manager = _RewardLayout(parser.layout_manager)


def track_physics_steps(env):
    """Version observations by completed simulation steps, including idle slots."""
    native_step = env.sim_step
    env._slime_physics_frame = 0

    def step(*args, **kwargs):
        result = native_step(*args, **kwargs)
        env._slime_physics_frame += 1
        return result

    env.sim_step = step


def _configure_depth(config):
    """Enable optical-axis depth only for the selected RGBD episode."""
    config.eval_cfg.observation.vision.depth = True
    for annotators in config.camera.annotator.values():
        if annotators.get("enabled", False):
            annotators["slime_depth_capture"] = {"type": "distance_to_image_plane", "device": "cpu"}


def _cpu_array(value):
    return np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value)


def create_runtime(args):
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("RoboDojo Isaac Sim 5.1 requires Python 3.11")
    root = Path(args.root)
    for name in ("Robots", "Object", "Material", "Eval_Layout"):
        if not (root / "Assets" / name).is_dir():
            raise FileNotFoundError(f"Missing RoboDojo Assets/{name}")
    # App-dependent modules must be imported only after AppLauncher.
    from isaaclab.app import AppLauncher
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    options = parser.parse_args(["--headless", "--enable_cameras", "--device", f"cuda:{args.device_id}"])
    add_zero_delay_kit_args(options)
    app = AppLauncher(options).app
    env = None
    try:
        from omegaconf import OmegaConf
        from env.global_configs import ENV_CONFIG_PATH
        from task.RoboDojo.task_registry import task_config_path
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization
        from src.eval_client import eval_env

        evaluation = load_yaml(str(Path(ENV_CONFIG_PATH) / "arx_x5.yml"))
        num_envs = getattr(args, "num_envs", 1)
        evaluation.update(task_name=args.task, num_envs=num_envs, device_id=args.device_id,
                          eval_batch=False, policy_name="Neso", additional_info="control",
                          seed=args.eval_seed, physx_monitor_enabled=False)
        config = OmegaConf.create({
            **{name: load_yaml(str(Path(ENV_CONFIG_PATH) / name / (evaluation["config"][name] + ".yml")))
               for name in ("sim", "scene", "camera", "robot")},
            "task_env": load_yaml(str(task_config_path(root / "task/RoboDojo/config", args.task))),
            "eval_cfg": evaluation,
            "deploy_cfg": {"port": 0, "policy_name": "Neso"},
        })
        config, eval_num = process_config(config, task_name=args.task)
        config = process_randomization(config)
        if getattr(args, "enable_depth", False):
            _configure_depth(config)
        config.sim.scene.num_envs = num_envs
        # Native CPU geometry and predicate feedback must share a device.
        # Rendering and PhysX retain their independently configured GPU device.
        config.sim.seed = [0] * num_envs
        config.eval_cfg.eval_num = eval_num
        config.camera.default_frequency = evaluation["observation"]["collect_freq"]
        if config.eval_cfg.config.robot != "dual_x5":
            raise ValueError("This adapter supports the official dual_x5 action layout")
        client_type = eval_env.WsModelClient
        try:
            eval_env.WsModelClient = _ExternalPolicy
            env = eval_env.create_eval_env(config, app)
        finally:
            eval_env.WsModelClient = client_type
        if getattr(args, "evaluation", False):
            env.step_lim = math.inf
        prepare_reward_layout(env.reward_manager.func_parser)
        from ..tasks.robodojo.rules.contacts import install_contact_reporting

        install_contact_reporting(env)
        track_physics_steps(env)
        # Neso owns recordings. Keep camera capture and reward logic intact.
        env._stream_vision = lambda *a, **kw: None
        return env, app
    except BaseException:
        import traceback

        traceback.print_exc()
        try:
            if env is not None:
                env.close()
        finally:
            app.close()
        raise


def measured_state(env, *, action_space="joint", env_idx=0):
    """Use articulation feedback, including fingers, rather than command echoes."""
    import numpy as np

    manager = env.robot_manager
    result = []
    for side in ("left", "right"):
        robot = manager.get_robot_by_arm_name(f"{side}_arm")
        joints = np.asarray(manager.get_joint(robot, env_idx_list=[env_idx])[env_idx]).reshape(-1)
        finger = float(manager.get_end_effector_real_val(robot, env_idx_list=[env_idx])[env_idx][0])
        low, high = robot.gripper_scale
        opening = (finger - low) / (high - low) if robot.gripper_move["sign"] == 1 else (high - finger) / (high - low)
        if joints.shape != (6,) or not np.isfinite(joints).all() or not np.isfinite(opening):
            raise ValueError("Nonfinite or incompatible RoboDojo articulation feedback")
        result.extend(joints.tolist())
        if action_space == "eef":
            pose = np.asarray(manager.get_real_endpose(robot, env_idx_list=[env_idx], is_relative=True)[env_idx])
            if pose.shape != (7,) or not np.isfinite(pose).all():
                raise ValueError("Expected a finite native RoboDojo EEF pose")
            result.extend(pose.tolist())
        result.append(float(np.clip(opening, 0, 1)))
    return result

def apply_action(env, action, *, action_space="joint", env_idx=None, on_applied=None, on_submitted=None):
    import numpy as np

    index = 0 if env_idx is None else env_idx if isinstance(env_idx, int) else env_idx[0]
    indices = [index] if env_idx is None or isinstance(env_idx, int) else list(env_idx)
    if any(env.end_flag[i] and not env.success[i] for i in indices):
        raise RuntimeError("Episode has ended; reset before submitting another action")
    limit = getattr(env, "step_lim", None)
    if limit is not None and any(env.take_action_cnt[i] >= limit for i in indices):
        raise RuntimeError(f"RoboDojo step limit reached ({limit})")
    values = np.asarray(action, dtype=np.float32)
    width = 16 if action_space == "eef" else 14
    if values.shape != (width,) or not np.isfinite(values).all():
        raise ValueError(f"Expected one finite {width}-value {action_space} action")
    action = {}
    stride = width // 2
    for side, offset in (("left", 0), ("right", stride)):
        joints = values[offset:offset + 6]
        if action_space == "eef":
            manager = env.robot_manager
            robot = manager.get_robot_by_arm_name(f"{side}_arm")
            pose = values[offset:offset + 7].tolist()
            solution = manager.solve_ik(target_pose=pose, env_idx=index, robot=robot)
            if solution["status"] != "Success":
                raise IKPlanningRejected(side)
            names = solution.get("joint_names", [])
            joints = np.asarray(solution.get("joint_value"), dtype=np.float32)
            if len(names) != 6 or set(names) != set(robot.arm_joints_name):
                raise ValueError(f"RoboDojo {side} IK joint names do not match the configured arm")
            if joints.shape != (6,) or not np.isfinite(joints).all():
                raise ValueError(f"RoboDojo {side} IK returned invalid joint targets")
            joints = joints[[names.index(name) for name in robot.arm_joints_name]]
        action[f"{side}_arm_joint_state"] = joints.tolist()
        action[f"{side}_ee_joint_state"] = [float(np.clip(values[offset + stride - 1], 0, 1))]
    # Solve both arms before submission. Upstream's EE branch can silently
    # omit an arm on IK failure; the checked joint path preserves its normal
    # interpolation/reward logic while making failure visible to Neso.
    for i in indices:
        env.end_flag[i] = False  # Only successful stops passed the checks above.
    if on_submitted is not None:
        on_submitted()
    if env_idx is None:
        env.take_action(action)
    else:
        env.take_action_batch([deepcopy(action) for _ in indices], env_idx_list=indices)
    if on_applied is not None:
        on_applied([value for side in ("left", "right")
                    for value in (*action[f"{side}_arm_joint_state"], *action[f"{side}_ee_joint_state"])])
    return any(bool(env.end_flag[i] and env.success[i]) for i in indices)


class RoboDojo(SimRobotEnvironment):
    """Official ARX X5 layout with absolute joint or native scene EEF targets.

    Python 3.11, Isaac Sim, IsaacLab and RoboDojo run in the environment process.
    Importing this adapter does not start Isaac Sim; reset creates its runtime.
    """

    default_gpus_per_env = 1.0
    default_action_space = "joint"
    supported_action_spaces = ("joint", "eef")
    _shared_slot = None
    robot_type = "dual_arx_x5"
    pose_control = "feedback_waypoints"
    rotation_radius_m = float(np.linalg.norm(X5_TCP_OFFSET))
    gripper_max_opening_m = X5_CLOSED_FINGERTIP_GAP_M + 2 * X5_FINGER_TRAVEL_M
    mcp_frame_description = (
        "Both ARX X5 arms use the same per-environment scene frame. Its origin is in front of and below "
        "the midpoint of the two arm bases. +X points from the left arm toward the right, +Y forward "
        "into the workspace, and +Z upward. The EEF is the x5_grasp_site TCP between the distal inner "
        "finger pads. Its local +X points toward the fingertips and local Y follows the opening axis."
    )
    fps = 25
    gripper_travel_per_second = 1.6
    image_key_map = {key: key for key in ("head", "left_wrist", "right_wrist")}
    image_descriptions: ClassVar[dict[str, str]] = {
        "head": "Head/main camera viewing the shared tabletop workspace from the robot side.",
        "left_wrist": "Camera mounted on the left wrist, moving with the left gripper and viewing its workspace.",
        "right_wrist": "Camera mounted on the right wrist, moving with the right gripper and viewing its workspace.",
    }
    eef_frame = "scene"
    eef_frame_description = (
        "Native RoboDojo per-environment scene frame shared by both arms; +Z is upward. "
        "get_real_endpose(is_relative=True) reports link6 with env_origins subtracted from position "
        "and world-aligned axes. No adapter arm-base translation or rotation is applied."
    )

    @staticmethod
    @contextmanager
    def bind_group(task, backends):
        """Bind the episode slots to one Isaac Sim scene."""
        index = task["reset_kwargs"].get("layout_index", 0)
        first = backends[0]
        with first._runtime_context():
            runtime, app = create_runtime(SimpleNamespace(
                root=first.robodojo_root, task=first.task, eval_seed=first.eval_seed,
                device_id=first.device_id, num_envs=len(backends), process_config=first.process_config,
                evaluation=first.evaluation, enable_depth=first.enable_depth,
            ))
        try:
            with first._runtime_context():
                runtime.reset(seed=[index] * len(backends))
                runtime.run_reward()
                if hasattr(runtime, "get_score"):
                    runtime.get_score()
            for slot, backend in enumerate(backends):
                backend.bind_shared_slot(runtime, slot, index)
            # Build every contact view before priming the shared scene once.
            with first._runtime_context():
                for backend in backends:
                    backend.build_task_runtime()
                from ..tasks.robodojo.common import warmup

                warmup(runtime)
                if snapshot := task.get("task_snapshot"):
                    from ..tasks import Snapshot

                    # All slots in a main-branch group have the same task and
                    # checkpoint. Replay each native command once, as a batch,
                    # rather than aging other slots with sequential restores.
                    for backend in backends:
                        backend._shared_replay_peers = backends
                    try:
                        first.build_task_runtime().restore(Snapshot(**deepcopy(snapshot)))
                        for backend in backends:
                            backend._shared_restored_snapshot = deepcopy(snapshot)
                        for backend in backends[1:]:
                            backend.build_task_runtime().restore(Snapshot(**deepcopy(snapshot)))
                    finally:
                        for backend in backends:
                            backend._shared_replay_peers = None
            yield
        except BaseException:
            # Native app shutdown can terminate Python before the caller gets
            # the exception. Preserve the original failure in the worker log.
            import traceback

            traceback.print_exc()
            raise
        finally:
            with first._runtime_context():
                try:
                    for backend in backends:
                        backend._close_task_runtime()
                    runtime.close()
                finally:
                    app.close()

    def __init__(
        self,
        task: str,
        eval_seed: int = 0,
        *,
        action_space: ActionSpace | None = None,
        process_config: dict | None = None,
        evaluation: bool = False,
        enable_depth: bool = False,
        enable_stereo: bool = False,
    ):
        """Configure an ARX X5 task from ROBODOJO_ROOT; reset starts Isaac Sim.

        Args:
            task: Installed task module/class name returned by list_tasks.
            eval_seed: Nonnegative evaluation-folder seed, independent of the reset layout index.
            action_space: Absolute arm targets in joint or eef coordinates; null selects joint.
            process_config: v6 physical feedback settings (lift_height in metres), or reward_mode=native_benchmark.
        """
        self._configure_action_space(action_space)
        if any(type(flag) is not bool for flag in (evaluation, enable_depth, enable_stereo)):
            raise ValueError("Evaluation and sensor flags must be booleans")
        self.evaluation = evaluation
        self.enable_depth, self.enable_stereo = enable_depth, enable_stereo
        self.image_modalities = {name + "_depth": "depth" for name in self.image_key_map} if enable_depth else {}
        if evaluation:
            self.estimate_gripper_steps = self._estimate_gripper_steps
        from ..tasks.robodojo import NATIVE_BENCHMARK_TASKS, TASKS, normalize_process_config

        self.process_config = normalize_process_config(process_config or {})
        supported = NATIVE_BENCHMARK_TASKS if self.process_config.get("reward_mode") == "native_benchmark" else TASKS
        if task not in supported:
            raise ValueError(f"RoboDojo progress does not support {task}; supported: {supported}")
        self._process_actions = []
        self._process_native_actions = []
        self._process_layout = None
        self._process_replay_valid = True
        self._process_state_error = None
        self._process_runtime = None
        self._defer_task_evaluation = False
        if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", task):
            raise ValueError("task must be a RoboDojo task module name")
        self.robodojo_root = source_root("ROBODOJO_ROOT")
        if not (self.robodojo_root / "task/RoboDojo/tasks" / f"{task}.py").is_file():
            raise FileNotFoundError(f"RoboDojo task not found: {task}")
        if eval_seed < 0:
            raise ValueError("eval_seed must be nonnegative")
        self.task = task
        self.eval_seed = int(eval_seed)
        self.device_id = 0
        self.env = self._app = None
        self._ready = False


    def build_task_runtime(self):
        from ..tasks.robodojo import build_runtime

        with self._runtime_context():
            if self._process_runtime is None:
                self._process_runtime = build_runtime(self)
            return self._process_runtime

    @property
    def restored_gripper_targets(self):
        """Resume the applied close target even when a held object blocks travel."""
        if not self._process_native_actions:
            return None
        command = self._process_native_actions[-1]
        if len(command) != 14:
            raise ValueError("Expected a 14-value applied RoboDojo joint command")
        return {"left": float(command[6]), "right": float(command[13])}

    def _estimate_gripper_steps(self, target, period, *, side):
        """Budget the slower finger and the last applied actuator command, as for LIBERO."""
        with self._runtime_context():
            manager = self.env.robot_manager
            robot = manager.get_robot_by_arm_name(f"{side}_arm")
            value = manager.get_end_effector_real_val(robot, env_idx_list=[self.env_index])
            fingers = np.asarray(value[self.env_index], dtype=float)
            if fingers.shape != (2,) or not np.isfinite(fingers).all():
                raise ValueError("Invalid ARX X5 finger positions")
            mimic = robot.gripper_move["mimic"]
            low, high = robot.gripper_scale
            primary = np.array([fingers[0], (fingers[1] - mimic[2]) / mimic[1]])
            openings = np.clip((primary - low) / (high - low), 0., 1.)
            if robot.gripper_move["sign"] != 1:
                openings = 1. - openings
        commanded = self.restored_gripper_targets
        if commanded is not None:
            openings = (*openings, commanded[side])
        distance = max(abs(target - opening) for opening in openings)
        return math.ceil(distance / (self.gripper_travel_per_second * period))

    def get_gripper_openings_m(self):
        self._require_ready()
        openings = {}
        with self._runtime_context():
            manager = self.env.robot_manager
            for side in ("left", "right"):
                robot = manager.get_robot_by_arm_name(f"{side}_arm")
                values = manager.get_end_effector_real_val(robot, env_idx_list=[self.env_index])
                fingers = np.asarray(values[self.env_index], dtype=float)
                if fingers.shape != (2,) or not np.isfinite(fingers).all():
                    raise ValueError(f"Expected two finite RoboDojo {side} finger positions")
                openings[side] = max(0.0, X5_CLOSED_FINGERTIP_GAP_M + float(fingers.sum()))
        return openings

    def finalize_task(self):
        runtime = self.build_task_runtime()
        finalize = getattr(runtime, "finalize", None)
        return finalize() if finalize is not None else None

    @contextmanager
    def motion_scope(self):
        """Evaluate one complete MCP motion, including its interrupted endpoint."""
        if self._defer_task_evaluation:
            raise RuntimeError("Overlapping RoboDojo motions")
        self._defer_task_evaluation = True

        def finish(result):
            self._defer_task_evaluation = False
            return self._update_task_result(result)

        try:
            yield finish
        finally:
            self._defer_task_evaluation = False

    def run_control_action(self, execute):
        with self.motion_scope() as finish:
            return finish(execute())

    def _update_task_result(self, result):
        if getattr(self, "_defer_task_evaluation", False):
            # Native success may precede physical release/settling. Complete
            # the tool before deciding success; execution errors still stop it.
            result.update(task_success=False, metrics=None, state_error=None, step_count=self.step_count,
                          peak_progress=getattr(self, "_task_peak_progress", None))
            return result
        return super()._update_task_result(result)

    @staticmethod
    def list_tasks() -> list[str]:
        """List installed RoboDojo task names without starting Isaac Sim."""
        return source_tasks(source_root("ROBODOJO_ROOT") / "task/RoboDojo/tasks")

    @staticmethod
    def _arm_layout(side, *, joints=False, eef=False):
        leaves = []
        if joints:
            leaves.append({"path": [f"{side}_arm", "joint_position"], "type": "Position", "dim": 6,
                           "labels": [f"{side}_joint_{i}" for i in range(6)]})
        if eef:
            leaves.extend([
                {"path": [f"{side}_arm", "eef_position"], "type": "Position", "dim": 3,
                 "labels": [f"{side}_eef_{axis}" for axis in ("x", "y", "z")]},
                {"path": [f"{side}_arm", "eef_rotation"], "type": "Rotation", "dim": 4,
                 "representation": "quat_wxyz", "labels": [f"{side}_eef_q{axis}" for axis in ("w", "x", "y", "z")]},
            ])
        leaves.append({"path": [f"{side}_gripper"], "type": "Position", "dim": 1,
                       "labels": [f"{side}_gripper"], "allow_relative": False})
        return leaves

    @property
    def action_layout(self):
        return [leaf for side in ("left", "right")
                for leaf in self._arm_layout(side, joints=self.action_space == "joint", eef=self.action_space == "eef")]

    @property
    def state_layout(self):
        # Retain joint feedback; EEF mode adds link6 in the native per-environment scene.
        return [leaf for side in ("left", "right")
                for leaf in self._arm_layout(side, joints=True, eef=self.action_space == "eef")]

    def _runtime_context(self):
        return simulator_context(
            # Both trees expose a utils namespace; scene helpers must come from RoboDojo.
            (self.robodojo_root, self.robodojo_root / "XPolicyLab"), cwd=self.robodojo_root,
            environment={"MUJOCO_GL": None, "PYOPENGL_PLATFORM": None, "LIBGL_ALWAYS_SOFTWARE": None},
        )

    @property
    def env_index(self):
        return 0 if self._shared_slot is None else self._shared_slot[0]

    def bind_shared_slot(self, env, env_idx, layout_index):
        if self.env is not None:
            raise RuntimeError("RoboDojo runtime is already bound")
        self.env = env
        self._shared_slot = (env_idx, layout_index)
        self._process_layout = layout_index
        self._ready = True
        self.fps = float(env.obs_manager.collect_freq)

    def _close_task_runtime(self):
        runtime, self._process_runtime = self._process_runtime, None
        if runtime is not None and (close := getattr(runtime, "close", None)) is not None:
            close()

    def _reset(self, layout_index: int = 0):
        """Create or reuse the native simulator and wait for reset completion.

        Args:
            layout_index: Nonnegative index into the task's saved layouts for this eval_seed.
        """
        index = int(layout_index)
        if index < 0:
            raise ValueError("layout index must be nonnegative")
        self._ready = False
        if self._shared_slot is not None:
            if index != self._shared_slot[1]:
                raise ValueError("Shared RoboDojo slots use the group's initial layout")
            if self.env.end_flag[self.env_index] or not self.env.success[self.env_index]:
                raise RuntimeError(f"RoboDojo slot {self.env_index} failed to restore its initial layout")
            self._ready = True
            return
        self._close_task_runtime()
        self._process_actions = []
        self._process_native_actions = []
        self._process_layout = index
        self._process_replay_valid = True
        self._process_state_error = None
        with self._runtime_context():
            try:
                if self.env is None:
                    self.env, self._app = create_runtime(SimpleNamespace(
                        root=self.robodojo_root, task=self.task, eval_seed=self.eval_seed, device_id=self.device_id,
                        process_config=self.process_config, evaluation=self.evaluation,
                        enable_depth=self.enable_depth,
                    ))
                    self.fps = float(self.env.obs_manager.collect_freq)
                if index not in self.env.seed_manager.seed_list:
                    raise ValueError(f"Layout index {index} is unavailable for this task/eval seed")
                self.env.reset(seed=[index])
                # Official evaluation registers these after reset. Direct
                # take_action() otherwise sees empty queues and can finish
                # immediately without performing the task.
                self.env.run_reward()
                if hasattr(self.env, "get_score"):
                    self.env.get_score()
            except BaseException:
                # The episode owner closes the native app after reporting the
                # reset error. Isaac's framework shutdown may terminate Python,
                # which would otherwise erase the original exception/response.
                self._ready = False
                raise
        self._ready = True

    def _require_ready(self):
        if not self._ready:
            raise RuntimeError("Reset RoboDojo before reading observations or executing actions")

    def step(self, action):
        self._last_motion_rejection = None
        previous_count = self.step_count
        result = super().step(action)
        if self._last_motion_rejection is not None:
            self._step_count = previous_count
            result.update(step_count=previous_count, planning_rejection=self._last_motion_rejection)
        return result

    def _step(self, action):
        """Apply one native action without rendering a camera frame."""
        return self._execute_action(action, action_space=self.action_space)

    def _replay_step(self, action, native_action):
        """Replay the actually applied joint targets without solving IK again."""
        return self._execute_action(native_action, action_space="joint", recorded_action=action)

    def _execute_action(self, action, *, action_space, recorded_action=None):
        self._require_ready()
        values = np.asarray(action, dtype=np.float32)
        width = 14 if action_space == "joint" else 16
        if values.shape != (width,) or not np.isfinite(values).all():
            return False, f"RoboDojo needs one finite {width}-value absolute {action_space} action"
        submitted = False

        def mark_submitted():
            nonlocal submitted
            submitted = True

        try:
            with self._runtime_context():
                index = self.env_index
                peers = getattr(self, "_shared_replay_peers", None)
                indices = [peer.env_index for peer in peers] if peers else (
                    index if self._shared_slot is not None else None)
                applied = []
                done = apply_action(self.env, values, action_space=action_space,
                                    env_idx=indices, on_applied=applied.append,
                                    on_submitted=mark_submitted)
                for backend in peers or (self,):
                    backend._process_native_actions.append(deepcopy(applied[0]))
                    backend._process_actions.append(values.tolist() if recorded_action is None
                                                    else deepcopy(recorded_action))
                if any(self.env.end_flag[i] and not self.env.success[i]
                       for i in ([index] if not peers else indices)):
                    return False, "RoboDojo episode ended without task success"
                return done, None
        except IKPlanningRejected as exc:
            self._last_motion_rejection = exc.diagnostics
            return False, str(exc)
        except Exception as exc:
            for backend in getattr(self, "_shared_replay_peers", None) or (self,):
                backend._process_replay_valid = False
                if submitted:
                    # A controller exception has no verified completed-action
                    # boundary. Keep the episode invalid until a native reset.
                    backend._process_state_error = (
                        "Cannot verify state after an interrupted native action; reset required"
                    )
            return False, str(exc)

    def get_state(self):
        """Read measured robot feedback from the native simulator."""
        self._require_ready()
        with self._runtime_context():
            state = np.asarray(measured_state(self.env, action_space=self.action_space, env_idx=self.env_index),
                               dtype=np.float32)
        if state.shape != (self.state_dim,) or not np.isfinite(state).all():
            raise ValueError("Invalid RoboDojo measured state")
        return self.unflatten_state(state)

    def get_images(self):
        """Read RGB camera arrays directly from the simulator."""
        self._require_ready()
        with self._runtime_context():
            if self._shared_slot is None:
                observation = self.env.get_obs()
            else:
                observation = self.env.get_obs_batch(env_idx_list=[self.env_index])[0]
            images = {}
            for camera, value in observation["vision"].items():
                rgb = np.asarray(value["color"])
                if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] < 3:
                    raise ValueError(f"Invalid RoboDojo RGB capture: {camera}")
                images[camera.removeprefix("cam_")] = np.ascontiguousarray(rgb[..., :3]).copy()
                if self.enable_depth:
                    depth = np.asarray(value["depth"], dtype=np.float32)
                    if depth.shape != rgb.shape[:2]:
                        raise ValueError(f"RoboDojo depth/RGB dimensions differ: {camera}")
                    # NPY transport requires finite positive samples. Missing renderer
                    # samples remain outside the plugin's reliable range and return unknown.
                    depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.finfo(np.float32).max)
                    images[camera.removeprefix("cam_") + "_depth"] = np.ascontiguousarray(depth).copy()
        if not images:
            raise RuntimeError("RoboDojo returned no RGB cameras")
        return images

    def get_scene_origin(self):
        """World translation removed by native is_relative=True EEF feedback."""
        self._require_ready()
        with self._runtime_context():
            origin = _cpu_array(self.env.sim.scene.env_origins[self.env_index]).astype(float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("Invalid RoboDojo environment origin")
        return origin

    def get_camera_calibration(self, images):
        """Read the rendered camera prims at the current capture, including wrist motion."""
        from scipy.spatial.transform import Rotation

        self._require_ready()
        if not (self.enable_depth or self.enable_stereo):
            raise ValueError("RoboDojo camera calibration was not enabled")
        result = {}
        with self._runtime_context():
            manager, index = self.env.camera_manager, self.env_index
            for native_name, camera in zip(manager.camera_names[index], manager.cameras[index], strict=True):
                name = native_name.removeprefix("cam_")
                height, width = images[name].shape[:2]
                if tuple(camera.get_resolution()) != (width, height):
                    raise ValueError(f"RoboDojo calibration/RGB dimensions differ: {name}")
                # The camera's own API accounts for both apertures and the actual
                # child prim. ROS optical axes are +X right, +Y down, +Z forward.
                K = _cpu_array(camera.get_intrinsics_matrix()).astype(float)
                position, quaternion = map(_cpu_array, camera.get_world_pose(camera_axes="ros"))
                if (K.shape != (3, 3) or position.shape != (3,) or quaternion.shape != (4,)
                        or not all(np.isfinite(v).all() for v in (K, position, quaternion))):
                    raise ValueError(f"Invalid RoboDojo camera calibration: {name}")
                transform = np.eye(4)
                transform[:3, :3] = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
                transform[:3, 3] = position
                result[name] = {"width": width, "height": height, "K": K.tolist(),
                                "T_world_from_optical": transform.tolist()}
        return result

    def close(self):
        """Release the native simulator and Isaac application."""
        self._ready = False
        self._close_task_runtime()
        env, self.env = self.env, None
        app, self._app = self._app, None
        if self._shared_slot is not None:
            return
        with self._runtime_context():
            try:
                if env is not None:
                    env.close()
            finally:
                if app is not None:
                    app.close()
