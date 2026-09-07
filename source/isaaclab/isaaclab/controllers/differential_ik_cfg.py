# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING
from typing import Literal

from isaaclab.utils import configclass

from .differential_ik import DifferentialIKController


@configclass
class DifferentialIKControllerCfg:
    """Configuration for differential inverse kinematics controller."""

    class_type: type = DifferentialIKController
    """The associated controller class."""

    command_type: Literal["position", "pose"] = MISSING
    """Type of task-space command to control the articulation's body.

    If "position", then the controller only controls the position of the articulation's body.
    Otherwise, the controller controls the pose of the articulation's body.
    """

    use_relative_mode: bool = False
    """Whether to use relative mode for the controller. Defaults to False.

    If True, then the controller treats the input command as a delta change in the position/pose.
    Otherwise, the controller treats the input command as the absolute position/pose.
    """

    ik_method: Literal["pinv", "svd", "trans", "dls"] = MISSING
    """Method for computing inverse of Jacobian."""

    ik_params: dict[str, float] | None = None
    """Parameters for the inverse-kinematics method. Defaults to None, in which case the default
    parameters for the method are used.

    - Moore-Penrose pseudo-inverse ("pinv"):
        - "k_val": Scaling of computed delta-joint positions (default: 1.0).
    - Adaptive Singular Value Decomposition ("svd"):
        - "k_val": Scaling of computed delta-joint positions (default: 1.0).
        - "min_singular_value": Single values less than this are suppressed to zero (default: 1e-5).
    - Jacobian transpose ("trans"):
        - "k_val": Scaling of computed delta-joint positions (default: 1.0).
    - Damped Moore-Penrose pseudo-inverse ("dls"):
        - "lambda_val": Damping coefficient (default: 0.01).
    """

    gravity_compensation: bool = False
    """Enable gravity compensation effort feed-forward. Defaults to False."""

    gravity_method: Literal["approximate", "pinocchio"] = "approximate"
    """Gravity model. Pinocchio is imported only when this method is enabled and evaluated."""

    gravity_direction: tuple[float, float, float] = (0.0, 0.0, -9.81)
    """Gravity acceleration vector used by the approximate payload model."""

    load_mass: float = 0.0
    """End-effector payload mass in kilograms. Defaults to zero."""

    gravity_gain: float = 1.0
    """Scale applied to the computed gravity effort."""

    pinocchio_model_path: str | None = None
    """URDF path used by exact Pinocchio compensation."""

    dls_world_to_base_rotation: tuple[tuple[float, float, float], ...] | None = (
        (0.0, -1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    """Optional rotation applied to DLS pose errors.

    The default preserves the project's UR5 world-to-base mapping. Set to None
    to use pose errors without a frame rotation.
    """

    recording_enabled: bool = False
    """Enable optional IK diagnostics recording. Defaults to False."""

    recording_dir: str = "recordings/isaaclab/ik"
    """Directory used only when IK recording is enabled."""

    recording_dt: float = 0.01
    """Sampling interval stored by the IK recorder."""

    recording_auto_save_after: float | None = None
    """Save once after this duration, or never save automatically when None."""

    def __post_init__(self):
        # check valid input
        if self.command_type not in ["position", "pose"]:
            raise ValueError(f"Unsupported inverse-kinematics command: {self.command_type}.")
        if self.ik_method not in ["pinv", "svd", "trans", "dls"]:
            raise ValueError(f"Unsupported inverse-kinematics method: {self.ik_method}.")
        if self.gravity_method not in ["approximate", "pinocchio"]:
            raise ValueError(f"Unsupported gravity compensation method: {self.gravity_method}.")
        if self.load_mass < 0.0:
            raise ValueError("Payload mass must be non-negative.")
        if self.dls_world_to_base_rotation is not None:
            if len(self.dls_world_to_base_rotation) != 3 or any(
                len(row) != 3 for row in self.dls_world_to_base_rotation
            ):
                raise ValueError("dls_world_to_base_rotation must be a 3x3 matrix or None.")
        if self.recording_auto_save_after is not None and self.recording_auto_save_after <= 0.0:
            raise ValueError("recording_auto_save_after must be positive or None.")
        # default parameters for different inverse kinematics approaches.
        default_ik_params = {
            "pinv": {"k_val": 1.0},
            "svd": {"k_val": 1.0, "min_singular_value": 1e-5},
            "trans": {"k_val": 1.0},
            "dls": {"lambda_val": 0.01},
        }
        # update parameters for IK-method if not provided
        ik_params = default_ik_params[self.ik_method].copy()
        if self.ik_params is not None:
            ik_params.update(self.ik_params)
        self.ik_params = ik_params
