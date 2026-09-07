# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.math import apply_delta_pose, compute_pose_error

if TYPE_CHECKING:
    from .differential_ik_cfg import DifferentialIKControllerCfg


class DifferentialIKController:
    r"""Differential inverse kinematics (IK) controller.

    This controller is based on the concept of differential inverse kinematics [1, 2] which is a method for computing
    the change in joint positions that yields the desired change in pose.

    .. math::

        \Delta \mathbf{q} &= \mathbf{J}^{\dagger} \Delta \mathbf{x} \\
        \mathbf{q}_{\text{desired}} &= \mathbf{q}_{\text{current}} + \Delta \mathbf{q}

    where :math:`\mathbf{J}^{\dagger}` is the pseudo-inverse of the Jacobian matrix :math:`\mathbf{J}`,
    :math:`\Delta \mathbf{x}` is the desired change in pose, and :math:`\mathbf{q}_{\text{current}}`
    is the current joint positions.

    To deal with singularity in Jacobian, the following methods are supported for computing inverse of the Jacobian:

    - "pinv": Moore-Penrose pseudo-inverse
    - "svd": Adaptive singular-value decomposition (SVD)
    - "trans": Transpose of matrix
    - "dls": Damped version of Moore-Penrose pseudo-inverse (also called Levenberg-Marquardt)


    .. caution::
        The controller does not assume anything about the frames of the current and desired end-effector pose,
        or the joint-space velocities. It is up to the user to ensure that these quantities are given
        in the correct format.

    Reference:

    1. `Robot Dynamics Lecture Notes <https://ethz.ch/content/dam/ethz/special-interest/mavt/robotics-n-intelligent-systems/rsl-dam/documents/RobotDynamics2017/RD_HS2017script.pdf>`_
       by Marco Hutter (ETH Zurich)
    2. `Introduction to Inverse Kinematics <https://www.cs.cmu.edu/~15464-s13/lectures/lecture6/iksurvey.pdf>`_
       by Samuel R. Buss (University of California, San Diego)

    """

    def __init__(self, cfg: DifferentialIKControllerCfg, num_envs: int, device: str):
        """Initialize the controller.

        Args:
            cfg: The configuration for the controller.
            num_envs: The number of environments.
            device: The device to use for computations.
        """
        # store inputs
        self.cfg = cfg
        self.num_envs = num_envs
        self._device = device
        # create buffers
        self.ee_pos_des = torch.zeros(self.num_envs, 3, device=self._device)
        self.ee_quat_des = torch.zeros(self.num_envs, 4, device=self._device)
        # -- input command
        self._command = torch.zeros(self.num_envs, self.action_dim, device=self._device)
        self._gravity_compensation_enabled = cfg.gravity_compensation
        self._gravity_compensation_effort = torch.empty(self.num_envs, 0, device=self._device)
        self._pinocchio = None
        self._pinocchio_model = None
        self._pinocchio_data = None
        self._data_recorder = None
        self._recording_saved = False
        if cfg.recording_enabled:
            from isaaclab.recorder import IKDataRecorder

            self._data_recorder = IKDataRecorder(
                save_dir=cfg.recording_dir,
                dt=cfg.recording_dt,
                enabled=True,
            )

    """
    Properties.
    """

    @property
    def gravity_compensation_enabled(self) -> bool:
        """Whether gravity effort feed-forward is currently enabled."""
        return self._gravity_compensation_enabled

    @property
    def gravity_compensation_effort(self) -> torch.Tensor:
        """Latest joint-effort feed-forward computed by the gravity model."""
        return self._gravity_compensation_effort

    @property
    def action_dim(self) -> int:
        """Dimension of the controller's input command."""
        if self.cfg.command_type == "position":
            return 3  # (x, y, z)
        elif self.cfg.command_type == "pose" and self.cfg.use_relative_mode:
            return 6  # (dx, dy, dz, droll, dpitch, dyaw)
        else:
            return 7  # (x, y, z, qw, qx, qy, qz)

    """
    Operations.
    """

    def reset(self, env_ids: torch.Tensor = None):
        """Reset the internals.

        Args:
            env_ids: The environment indices to reset. If None, then all environments are reset.
        """
        if self._gravity_compensation_effort.shape[-1] > 0:
            if env_ids is None:
                self._gravity_compensation_effort.zero_()
            else:
                self._gravity_compensation_effort[env_ids] = 0.0

    def set_gravity_compensation(self, enabled: bool) -> None:
        """Enable or disable gravity effort feed-forward at runtime."""
        self._gravity_compensation_enabled = enabled
        if not enabled and self._gravity_compensation_effort.shape[-1] > 0:
            self._gravity_compensation_effort.zero_()

    def set_command(
        self,
        command: torch.Tensor,
        ee_pos: torch.Tensor | None = None,
        ee_quat: torch.Tensor | None = None,
    ):
        """Set target end-effector pose command.

        Based on the configured command type and relative mode, the method computes the desired end-effector pose.
        It is up to the user to ensure that the command is given in the correct frame. The method only
        applies the relative mode if the command type is ``position_rel`` or ``pose_rel``.

        Args:
            command: The input command in shape (N, 3) or (N, 6) or (N, 7).
            ee_pos: The current end-effector position in shape (N, 3).
                This is only needed if the command type is ``position_rel`` or ``pose_rel``.
            ee_quat: The current end-effector orientation (w, x, y, z) in shape (N, 4).
                This is only needed if the command type is ``position_*`` or ``pose_rel``.

        Raises:
            ValueError: If the command type is ``position_*`` and :attr:`ee_quat` is None.
            ValueError: If the command type is ``position_rel`` and :attr:`ee_pos` is None.
            ValueError: If the command type is ``pose_rel`` and either :attr:`ee_pos` or :attr:`ee_quat` is None.
        """
        # store command
        self._command[:] = command
        # compute the desired end-effector pose
        if self.cfg.command_type == "position":
            # we need end-effector orientation even though we are in position mode
            # this is only needed for display purposes
            if ee_quat is None:
                raise ValueError(
                    "End-effector orientation can not be None for `position_*` command type!"
                )
            # compute targets
            if self.cfg.use_relative_mode:
                if ee_pos is None:
                    raise ValueError(
                        "End-effector position can not be None for `position_rel` command type!"
                    )
                self.ee_pos_des[:] = ee_pos + self._command
                self.ee_quat_des[:] = ee_quat
            else:
                self.ee_pos_des[:] = self._command
                self.ee_quat_des[:] = ee_quat
        else:
            # compute targets
            if self.cfg.use_relative_mode:
                if ee_pos is None or ee_quat is None:
                    raise ValueError(
                        "Neither end-effector position nor orientation can be None for `pose_rel` command type!"
                    )
                self.ee_pos_des, self.ee_quat_des = apply_delta_pose(
                    ee_pos, ee_quat, self._command
                )
            else:
                self.ee_pos_des = self._command[:, 0:3]
                self.ee_quat_des = self._command[:, 3:7]
        return

    def compute(
        self,
        ee_pos: torch.Tensor,
        ee_quat: torch.Tensor,
        jacobian: torch.Tensor,
        joint_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the target joint positions that will yield the desired end effector pose.

        Args:
            ee_pos: The current end-effector position in shape (N, 3).
            ee_quat: The current end-effector orientation in shape (N, 4).
            jacobian: The geometric jacobian matrix in shape (N, 6, num_joints).
            joint_pos: The current joint positions in shape (N, num_joints).

        Returns:
            The target joint positions commands in shape (N, num_joints).
        """
        # compute the delta in joint-space
        if "position" in self.cfg.command_type:
            pose_error = self.ee_pos_des - ee_pos
            delta_joint_pos = self._compute_delta_joint_pos(
                delta_pose=pose_error, jacobian=jacobian[:, 0:3]
            )
        else:
            position_error, axis_angle_error = compute_pose_error(
                ee_pos,
                ee_quat,
                self.ee_pos_des,
                self.ee_quat_des,
                rot_error_type="axis_angle",
            )
            pose_error = torch.cat((position_error, axis_angle_error), dim=1)
            delta_joint_pos = self._compute_delta_joint_pos(delta_pose=pose_error, jacobian=jacobian)

        if self._gravity_compensation_enabled:
            self._gravity_compensation_effort = (
                self.cfg.gravity_gain * self._compute_gravity_compensation_effort(joint_pos, jacobian)
            )
        else:
            self._gravity_compensation_effort = torch.zeros_like(joint_pos)

        if self._data_recorder is not None:
            self._data_recorder.record(
                pose_error,
                delta_joint_pos,
                joint_pos,
                ee_pos,
                ee_quat,
                self.ee_pos_des,
                self.ee_quat_des,
            )
            save_after = self.cfg.recording_auto_save_after
            if save_after is not None and not self._recording_saved and self._data_recorder.time_counter >= save_after:
                self._data_recorder.save_data()
                self._recording_saved = True

        return joint_pos + delta_joint_pos

    def _compute_gravity_compensation_effort(
        self, joint_pos: torch.Tensor, jacobian: torch.Tensor
    ) -> torch.Tensor:
        """Compute joint effort feed-forward for the configured payload."""
        if self.cfg.gravity_method == "approximate":
            gravity_force = joint_pos.new_tensor(self.cfg.gravity_direction) * self.cfg.load_mass
            gravity_wrench = joint_pos.new_zeros(joint_pos.shape[0], 6)
            gravity_wrench[:, :3] = gravity_force
            return torch.bmm(jacobian.transpose(1, 2), gravity_wrench.unsqueeze(-1)).squeeze(-1)

        pinocchio, model, data = self._get_pinocchio_model()
        efforts = torch.zeros_like(joint_pos)
        for env_index in range(joint_pos.shape[0]):
            position = joint_pos[env_index].detach().cpu().numpy()
            effort = pinocchio.computeGeneralizedGravity(model, data, position)
            effort_tensor = torch.as_tensor(effort, device=self._device, dtype=joint_pos.dtype)
            if effort_tensor.numel() != joint_pos.shape[1]:
                raise ValueError(
                    "Pinocchio gravity effort size does not match the controlled joint count: "
                    f"{effort_tensor.numel()} != {joint_pos.shape[1]}."
                )
            efforts[env_index] = effort_tensor
        return efforts

    def _get_pinocchio_model(self):
        if self._pinocchio_model is None:
            if self.cfg.pinocchio_model_path is None:
                raise ValueError("pinocchio_model_path is required for Pinocchio gravity compensation.")
            try:
                import pinocchio
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "Pinocchio gravity compensation was selected, but pinocchio is not installed."
                ) from exc
            self._pinocchio = pinocchio
            self._pinocchio_model = pinocchio.buildModelFromUrdf(self.cfg.pinocchio_model_path)
            self._pinocchio_data = self._pinocchio_model.createData()
        return self._pinocchio, self._pinocchio_model, self._pinocchio_data

    """
    Helper functions.
    """

    def _compute_delta_joint_pos(
        self, delta_pose: torch.Tensor, jacobian: torch.Tensor
    ) -> torch.Tensor:
        """Computes the change in joint position that yields the desired change in pose.

        The method uses the Jacobian mapping from joint-space velocities to end-effector velocities
        to compute the delta-change in the joint-space that moves the robot closer to a desired
        end-effector position.

        Args:
            delta_pose: The desired delta pose in shape (N, 3) or (N, 6).
            jacobian: The geometric jacobian matrix in shape (N, 3, num_joints) or (N, 6, num_joints).

        Returns:
            The desired delta in joint space. Shape is (N, num_joints).
        """
        if delta_pose.shape[-1] not in (3, 6):
            raise ValueError(f"Invalid delta_pose shape: {delta_pose.shape}")

        delta_pose_base = delta_pose
        if self.cfg.ik_method == "dls" and self.cfg.dls_world_to_base_rotation is not None:
            rotation = torch.as_tensor(
                self.cfg.dls_world_to_base_rotation,
                device=delta_pose.device,
                dtype=delta_pose.dtype,
            )
            delta_position_base = delta_pose[:, :3] @ rotation.T
            if delta_pose.shape[-1] == 6:
                delta_rotation_base = delta_pose[:, 3:] @ rotation.T
                delta_pose_base = torch.cat((delta_position_base, delta_rotation_base), dim=-1)
            else:
                delta_pose_base = delta_position_base

        if self.cfg.ik_params is None:
            raise RuntimeError(
                f"Inverse-kinematics parameters for method '{self.cfg.ik_method}' is not defined!"
            )
        # compute the delta in joint-space
        if self.cfg.ik_method == "pinv":  # Jacobian pseudo-inverse
            # parameters
            k_val = self.cfg.ik_params["k_val"]
            # computation
            jacobian_pinv = torch.linalg.pinv(jacobian)
            delta_joint_pos = k_val * jacobian_pinv @ delta_pose.unsqueeze(-1)
            delta_joint_pos = delta_joint_pos.squeeze(-1)
        elif self.cfg.ik_method == "svd":  # adaptive SVD
            # parameters
            k_val = self.cfg.ik_params["k_val"]
            min_singular_value = self.cfg.ik_params["min_singular_value"]
            # computation
            # U: 6xd, S: dxd, V: d x num-joint
            U, S, Vh = torch.linalg.svd(jacobian)
            S_inv = 1.0 / S
            S_inv = torch.where(S > min_singular_value, S_inv, torch.zeros_like(S_inv))
            jacobian_pinv = (
                torch.transpose(Vh, dim0=1, dim1=2)[:, :, :6]
                @ torch.diag_embed(S_inv)
                @ torch.transpose(U, dim0=1, dim1=2)
            )
            delta_joint_pos = k_val * jacobian_pinv @ delta_pose.unsqueeze(-1)
            delta_joint_pos = delta_joint_pos.squeeze(-1)
        elif self.cfg.ik_method == "trans":  # Jacobian transpose
            # parameters
            k_val = self.cfg.ik_params["k_val"]
            # computation
            jacobian_T = torch.transpose(jacobian, dim0=1, dim1=2)
            delta_joint_pos = k_val * jacobian_T @ delta_pose.unsqueeze(-1)
            delta_joint_pos = delta_joint_pos.squeeze(-1)
        elif self.cfg.ik_method == "dls":  # damped least squares
            lambda_val = self.cfg.ik_params["lambda_val"]
            jacobian_T = torch.transpose(jacobian, dim0=1, dim1=2)
            lambda_matrix = (lambda_val**2) * torch.eye(
                n=jacobian.shape[1],
                device=jacobian.device,
                dtype=jacobian.dtype,
            )
            damped_system = jacobian @ jacobian_T + lambda_matrix
            right_hand_side = delta_pose_base.unsqueeze(-1)
            try:
                solution = torch.linalg.solve(damped_system, right_hand_side)
            except RuntimeError:
                solution = torch.linalg.pinv(damped_system) @ right_hand_side
            delta_joint_pos = (jacobian_T @ solution).squeeze(-1)
        else:
            raise ValueError(
                f"Unsupported inverse-kinematics method: {self.cfg.ik_method}"
            )

        return delta_joint_pos
