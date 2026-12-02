"""Measured robot feedback and native joint replay for RoboDojo physical tasks."""

from copy import deepcopy
import math

import numpy as np

from ...core import Snapshot
from ..rules.utils import angle, array


class ReplayRuntime:
    """Share replay validation without providing an alternative progress reader."""

    def pose(self, label):
        p, q = self.layout.get_instance_pose(label=label, env_idx=self.env_index)
        return np.concatenate((array(p).reshape(3), array(q).reshape(4)))

    def arms(self):
        result = {}
        manager = self.env.robot_manager
        for side in ("left", "right"):
            robot = manager.get_robot_by_arm_name(side + "_arm")
            pose = array(
                manager.get_real_endpose(robot, env_idx_list=[self.env_index], is_relative=True)[self.env_index],
                (7,),
            )
            finger = float(
                array(
                    manager.get_end_effector_real_val(robot, env_idx_list=[self.env_index])[self.env_index]
                ).reshape(-1)[0]
            )
            low, high = robot.gripper_scale
            opening = (
                (finger - low) / (high - low)
                if robot.gripper_move["sign"] == 1
                else (high - finger) / (high - low)
            )
            result[side] = {
                "pose": pose.tolist(),
                "opening": float(np.clip(opening, 0.0, 1.0)),
            }
        return result

    def _require_valid_observation(self):
        if error := getattr(self.backend, "_process_state_error", None):
            raise RuntimeError(error)

    def _observation_version(self):
        self._require_valid_observation()
        frame = getattr(self.env, "_slime_physics_frame", None)
        if type(frame) is not int:
            raise RuntimeError("Native physics clock is not initialized")
        return (frame, bool(self.env.success[self.env_index]), bool(self.env.end_flag[self.env_index]))

    def capture(self):
        if getattr(self.backend, "_shared_slot", None) is not None:
            raise ValueError(
                "Record expert checkpoints in an isolated scene; a shared rollout "
                "also advances while neighbouring slots act and needs a scene-wide tape"
            )
        if not getattr(self.backend, "_process_replay_valid", True):
            raise ValueError(
                "Cannot capture replay after a failed/partially executed action"
            )
        state = self.observe()
        native_actions = deepcopy(self.backend._process_native_actions)
        if len(native_actions) != len(self.backend._process_actions):
            raise ValueError("Missing applied native joint commands")
        for action in native_actions:
            array(action, (14,))
        return Snapshot(
            state.task_id,
            {
                **state.payload,
                "replay": {
                    "version": 1,
                    "task": self.name,
                    "eval_seed": self.backend.eval_seed,
                    "layout_index": self.backend._process_layout,
                    "action_space": "joint",
                    "process_config": deepcopy(self.config),
                    "actions": deepcopy(native_actions),
                    "native_actions": native_actions,
                },
            },
            {},
        )

    def restore(self, snapshot):
        """Reset-and-replay, then verify physical endpoints; never restore fact booleans."""
        from ..common import normalize_process_config

        if snapshot.task_id != self.task.id:
            raise ValueError("Snapshot belongs to another task")
        recipe = snapshot.payload["replay"]
        expected = {
            "version": 1,
            "task": self.name,
            "eval_seed": self.backend.eval_seed,
            "layout_index": self.backend._process_layout,
            "process_config": self.config,
        }
        recipe = {**recipe, "process_config": normalize_process_config(recipe.get("process_config", {}))}
        if (any(recipe.get(k) != v for k, v in expected.items())
                or recipe.get("action_space") not in {"joint", "eef"}):
            raise ValueError(
                "Replay task/layout/action space/process configuration mismatch"
            )
        native_actions = recipe.get("native_actions")
        if not isinstance(native_actions, list) or len(native_actions) != len(recipe["actions"]):
            raise ValueError("Replay requires every applied native joint command")
        for action in native_actions:
            array(action, (14,))
        restored = getattr(self.backend, "_shared_restored_snapshot", None)
        if restored is not None and restored != snapshot.to_dict():
            raise ValueError("Shared scene was restored from a different checkpoint")
        if (getattr(self.backend, "_shared_slot", None) is not None
                and restored is None and not getattr(self.backend, "_shared_replay_peers", None)):
            raise ValueError("Shared checkpoint prefixes must be restored together at group startup")
        if self.backend._process_actions and restored is None:
            raise ValueError("Replay restore requires a fresh native reset")
        for index, action in enumerate(recipe["actions"] if restored is None else ()):
            done, error = self.backend._replay_step(action, native_actions[index])
            if error:
                raise RuntimeError(f"Replay action failed: {error}")
            if done:
                raise ValueError("Replay prefix reached a native terminal state")
        actual = self.observe()
        if (
            snapshot.payload["poses"].keys() != actual.payload["poses"].keys()
            or snapshot.payload["arms"].keys() != actual.payload["arms"].keys()
        ):
            raise ValueError(
                "Replay endpoint must include every bound object and both arms"
            )
        for label, pose in snapshot.payload["poses"].items():
            p = actual.payload["poses"][label]
            if np.linalg.norm(array(p[:3]) - array(pose[:3])) > 0.005 or angle(
                p[3:], pose[3:]
            ) > math.radians(3):
                raise ValueError(f"Replay endpoint mismatch: {label}")
        for side, arm in snapshot.payload["arms"].items():
            measured = actual.payload["arms"][side]
            if (
                np.linalg.norm(array(measured["pose"][:3]) - array(arm["pose"][:3]))
                > 0.005
                or angle(measured["pose"][3:], arm["pose"][3:]) > math.radians(3)
                or abs(measured["opening"] - arm["opening"]) > 0.03
            ):
                raise ValueError(f"Replay robot mismatch: {side}")
