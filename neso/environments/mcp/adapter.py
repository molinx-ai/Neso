"""Present MCP end-effector poses over native world/scene backends.

Only MCP feedback and commands pass through this view. Native task evaluators,
snapshots, replay and video continue to see their current world/scene poses.
"""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from ..backends.types import Position, RobotState, Rotation as RobotRotation, RotationRepresentation
from .metadata import layout_arms


class BaseFrameEnvironment:
    def __init__(self, native, environment):
        if environment not in ("Libero", "RoboDojo"):
            raise ValueError(f"MCP 216a04ed does not support {environment!r}")
        self.native, self.environment = native, environment
        self.arms = layout_arms(native.action_layout)

    def __getattr__(self, name):
        return getattr(self.native, name)

    @property
    def eef_frame_description(self):
        if self.environment == "RoboDojo":
            return self.native.mcp_frame_description
        return {
            "Libero": (
                "EEF poses use the robot's measured mounting base as the coordinate origin (0,0,0). "
                "+X points directly in front of the robot arm, toward the workspace; "
                "+Y points left when facing +X, and +Z points upward. "
                "Positions are in metres relative to this origin. "
                "EEF position tracks the measured grip_site; orientation uses the native EEF axes."
            ),
        }[self.environment]

    def _libero_base(self):
        position = np.asarray(self.native.get_robot_base_position(), dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("Invalid measured LIBERO robot base position")
        return position

    def get_coordinate_references(self):
        """Describe references in the same coordinates as MCP state and actions."""
        if self.environment == "RoboDojo":
            if not self.native._ready:
                return {}
            positions = {side: self._robodojo_base_position(side) for side in self.arms}
            left_z, right_z = positions["left"][2], positions["right"][2]
            if not np.isclose(left_z, right_z, rtol=0., atol=1e-5):
                raise ValueError("RoboDojo tabletop reference requires equal arm base heights")
            return {
                "robot_base_positions_m": {side: pos.round(4).tolist() for side, pos in positions.items()},
                "work_surface_height_m": float((left_z + right_z) / 2),
                "work_surface_height_reference": "Tabletop height at the shared robot-base Z in the scene frame.",
            }
        return {"robot_base_positions_m": {side: [0., 0., 0.] for side in self.arms}}

    def _robodojo_base_position(self, side):
        with self.native._runtime_context():
            manager = self.native.env.robot_manager
            robot = manager.get_robot_by_arm_name(f"{side}_arm")
            if robot.base_link != "base_link" or robot.ee_link_name != "link6":
                raise ValueError("RoboDojo TCP control requires ARX X5 base_link/link6")
            index = self.native.env_index
            pose = manager.get_link_pose(robot, link_name=robot.base_link, env_idx_list=[index], is_relative=True)[index]
        pose = np.asarray(pose, dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("Invalid measured RoboDojo base pose")
        return pose[:3]

    def get_eef_frame_poses(self):
        if self.environment == "Libero":
            return {"left": {"position": self._libero_base().tolist(), "quaternion_wxyz": [1., 0., 0., 0.]}}
        if self.environment == "RoboDojo":
            return {side: {"position": [0., 0., 0.], "quaternion_wxyz": [1., 0., 0., 0.]}
                    for side in self.arms} if self.native._ready else {}

    def _pose(self, position, rotation, side, *, to_public):
        if self.environment == "Libero":
            origin = self._libero_base()
            return position - origin if to_public else position + origin, rotation
        if self.environment == "RoboDojo":
            from ..backends.robodojo import X5_TCP_OFFSET

            offset = rotation.apply(X5_TCP_OFFSET)
            return (position + offset if to_public else position - offset), rotation


    def _transform(self, value, *, to_public):
        if isinstance(value, dict):
            value = RobotState.from_dict(value)
        result = deepcopy(value)
        for side in self.arms:
            arm = getattr(result, f"{side}_arm")
            position, rotation = self._pose(
                arm.eef_position.data[0],
                Rotation.from_rotvec(arm.eef_rotation.convert_rotation(RotationRepresentation.ROT_VEC).data[0]),
                side, to_public=to_public,
            )
            arm.eef_position = Position(position[None])
            arm.eef_rotation = RobotRotation(rotation.as_rotvec()[None])
        return result

    def get_state(self):
        return self._transform(self.native.get_state(), to_public=True)

    def get_observation(self):
        observation = self.native.get_observation()
        return {**observation, "state": self._transform(observation["state"], to_public=True).to_dict()}

    def step(self, action):
        return self.native.step(self._transform(action, to_public=False))

    def get_base_camera_calibration(self, images):
        cameras = deepcopy(self.native.get_camera_calibration(images))
        origin = self.native.get_scene_origin() if self.environment == "RoboDojo" else self._libero_base()
        for camera in cameras.values():
            transform = np.asarray(camera.pop("T_world_from_optical"), dtype=float)
            transform[:3, 3] -= origin
            camera["T_base_from_optical"] = transform.tolist()
        return cameras
