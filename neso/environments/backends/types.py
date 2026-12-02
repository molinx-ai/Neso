"""Small NumPy action/state values used by the simulator and EEF controller.

The wire shape follows the former adapter interface. Dataset transforms, robot
registries, chunk arithmetic and device management are deliberately absent.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum

import numpy as np
from scipy.spatial.transform import Rotation as ScipyRotation


class RotationRepresentation(str, Enum):
    ROT_VEC = "rot_vec"
    QUAT_WXYZ = "quat_wxyz"
    QUAT_XYZW = "quat_xyzw"


def _array(data):
    value = np.asarray(data)
    if value.ndim == 1:
        value = value[None]
    if value.ndim != 2 or value.shape[0] != 1 or value.shape[1] == 0:
        raise ValueError("Robot values must contain exactly one timestep shaped (1, D)")
    if value.dtype.kind not in "fiu" or not np.isfinite(value).all():
        raise ValueError("Robot values must be finite numeric arrays")
    return value


@dataclass
class Position:
    data: np.ndarray
    allow_relative: bool = True

    def __post_init__(self):
        self.data = _array(self.data)

    def to_flat(self):
        return self.data

    def to_dict(self):
        return {"type": "Position", "data": self.data.tolist(), "allow_relative": self.allow_relative}


@dataclass
class Rotation:
    data: np.ndarray
    representation: RotationRepresentation = RotationRepresentation.ROT_VEC

    def __post_init__(self):
        self.data = _array(self.data)
        self.representation = RotationRepresentation(self.representation)
        width = 3 if self.representation == RotationRepresentation.ROT_VEC else 4
        if self.data.shape[1] != width:
            raise ValueError(f"{self.representation.value} requires {width} rotation values")
        if width == 4 and np.linalg.norm(self.data[0]) < 1e-12:
            raise ValueError("Rotation quaternion must have nonzero norm")

    def to_flat(self):
        return self.data

    def convert_rotation(self, representation):
        representation = RotationRepresentation(representation)
        if representation == self.representation:
            return self
        if self.representation == RotationRepresentation.ROT_VEC:
            rotation = ScipyRotation.from_rotvec(self.data)
        else:
            rotation = ScipyRotation.from_quat(
                self.data, scalar_first=self.representation == RotationRepresentation.QUAT_WXYZ)
        data = (rotation.as_rotvec() if representation == RotationRepresentation.ROT_VEC else
                rotation.as_quat(scalar_first=representation == RotationRepresentation.QUAT_WXYZ))
        return Rotation(data, representation)

    def to_dict(self):
        return {"type": "Rotation", "data": self.data.tolist(), "representation": self.representation.value}


class _Fields:
    def to_dict(self):
        return {"type": type(self).__name__, **{
            field.name: getattr(self, field.name).to_dict()
            for field in fields(self) if getattr(self, field.name) is not None}}


@dataclass
class Arm(_Fields):
    joint_position: Position | None = None
    eef_position: Position | None = None
    eef_rotation: Rotation | None = None

    def __post_init__(self):
        if (self.eef_position is None) != (self.eef_rotation is None):
            raise ValueError("EEF position and rotation must be supplied together")
        if self.eef_position is not None and self.eef_position.data.shape != (1, 3):
            raise ValueError("EEF position must have three coordinates")


@dataclass
class RobotAction(_Fields):
    left_arm: Arm | None = None
    right_arm: Arm | None = None
    left_gripper: Position | None = None
    right_gripper: Position | None = None

    @classmethod
    def from_dict(cls, value):
        def leaf(item):
            if item["type"] == "Rotation":
                return Rotation(item["data"], item["representation"])
            if item["type"] == "Position":
                return Position(item["data"], allow_relative=item.get("allow_relative", True))
            raise ValueError(f"Unknown robot value type: {item['type']!r}")

        result = {}
        for field in fields(cls):
            item = value.get(field.name)
            if item is None:
                continue
            if field.name.endswith("_arm"):
                result[field.name] = Arm(**{part.name: leaf(item[part.name]) for part in fields(Arm)
                                           if item.get(part.name) is not None})
            else:
                result[field.name] = leaf(item)
        return cls(**result)


@dataclass
class RobotState(RobotAction):
    """Measured one-timestep feedback with the same fields as an action."""
