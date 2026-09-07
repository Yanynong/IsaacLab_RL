# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch


def _first_env_to_numpy(value: torch.Tensor) -> np.ndarray:
    return value[0].detach().cpu().numpy().copy()


class IKDataRecorder:
    """Record differential-IK diagnostics without importing a plotting backend."""

    def __init__(self, save_dir: str = "./ik_data", dt: float = 0.01, enabled: bool = False):
        self.save_dir = Path(save_dir)
        self.dt = dt
        self.enabled = enabled
        self.timestamps: list[float] = []
        self.pose_errors: list[np.ndarray] = []
        self.delta_joint_positions: list[np.ndarray] = []
        self.joint_positions: list[np.ndarray] = []
        self.ee_positions: list[np.ndarray] = []
        self.ee_orientations: list[np.ndarray] = []
        self.ee_positions_des: list[np.ndarray] = []
        self.ee_orientations_des: list[np.ndarray] = []
        self.time_counter = 0.0
        if self.enabled:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        pose_error: torch.Tensor,
        delta_joint_pos: torch.Tensor,
        joint_pos: torch.Tensor,
        ee_pos: torch.Tensor,
        ee_quat: torch.Tensor,
        ee_pos_des: torch.Tensor,
        ee_quat_des: torch.Tensor,
    ) -> None:
        if not self.enabled:
            return
        self.timestamps.append(self.time_counter)
        self.pose_errors.append(_first_env_to_numpy(pose_error))
        self.delta_joint_positions.append(_first_env_to_numpy(delta_joint_pos))
        self.joint_positions.append(_first_env_to_numpy(joint_pos))
        self.ee_positions.append(_first_env_to_numpy(ee_pos))
        self.ee_orientations.append(_first_env_to_numpy(ee_quat))
        self.ee_positions_des.append(_first_env_to_numpy(ee_pos_des))
        self.ee_orientations_des.append(_first_env_to_numpy(ee_quat_des))
        self.time_counter += self.dt

    def as_dict(self) -> dict:
        return {
            "timestamps": np.asarray(self.timestamps),
            "pose_errors": np.asarray(self.pose_errors),
            "delta_joint_positions": np.asarray(self.delta_joint_positions),
            "joint_positions": np.asarray(self.joint_positions),
            "ee_positions": np.asarray(self.ee_positions),
            "ee_orientations": np.asarray(self.ee_orientations),
            "ee_positions_des": np.asarray(self.ee_positions_des),
            "ee_orientations_des": np.asarray(self.ee_orientations_des),
        }

    def save_data(self) -> dict:
        data = self.as_dict()
        if not self.enabled:
            return data
        self.save_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.save_dir / "ik_data.npy", data)
        with (self.save_dir / "ik_data.pkl").open("wb") as stream:
            pickle.dump(data, stream)
        return data

    def _plot_series(self, actual_key: str, desired_key: str | None, filename: str):
        if not self.timestamps:
            return None
        import matplotlib.pyplot as plt

        data = self.as_dict()
        actual = data[actual_key]
        figure, axes = plt.subplots(actual.shape[1], 1, squeeze=False, figsize=(10, 3 * actual.shape[1]))
        for index, axis in enumerate(axes[:, 0]):
            axis.plot(self.timestamps, actual[:, index], label="actual")
            if desired_key is not None:
                axis.plot(self.timestamps, data[desired_key][:, index], label="desired")
            axis.grid(True)
            axis.legend()
        axes[-1, 0].set_xlabel("time (s)")
        figure.tight_layout()
        figure.savefig(self.save_dir / filename)
        return figure

    def plot_results(self):
        return self._plot_series("pose_errors", None, "ik_results.png")

    def plot_detailed_results(self):
        return self.plot_results()

    def plot_ee_position_comparison(self):
        return self._plot_series("ee_positions", "ee_positions_des", "ee_positions.png")

    def plot_ee_orientation_comparison(self):
        return self._plot_series("ee_orientations", "ee_orientations_des", "ee_orientations.png")

    def plot_3d_trajectory_comparison(self):
        if not self.timestamps:
            return None
        import matplotlib.pyplot as plt

        actual = np.asarray(self.ee_positions)
        desired = np.asarray(self.ee_positions_des)
        figure = plt.figure(figsize=(8, 6))
        axis = figure.add_subplot(111, projection="3d")
        axis.plot(*actual.T, label="actual")
        axis.plot(*desired.T, label="desired")
        axis.legend()
        figure.tight_layout()
        figure.savefig(self.save_dir / "ee_trajectory_3d.png")
        return figure

    def _plot_simple_3d_trajectory(self):
        return self.plot_3d_trajectory_comparison()

    def plot_all_comparisons(self):
        return (
            self.plot_ee_position_comparison(),
            self.plot_ee_orientation_comparison(),
            self.plot_3d_trajectory_comparison(),
        )
