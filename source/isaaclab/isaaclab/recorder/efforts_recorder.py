# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()


class EffortRecorder:
    """Record actuator effort diagnostics without side effects when disabled."""

    def __init__(self, save_dir: str = "./effort_data", dt: float = 0.01, enabled: bool = False):
        self.save_dir = Path(save_dir)
        self.dt = dt
        self.enabled = enabled
        self.timestamps: list[float] = []
        self.computed_efforts: list[np.ndarray] = []
        self.applied_efforts: list[np.ndarray] = []
        self.stiffness = None
        self.damping = None
        self.time_counter = 0.0
        if self.enabled:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        computed_effort: torch.Tensor,
        applied_effort: torch.Tensor,
        stiffness=None,
        damping=None,
    ) -> None:
        if not self.enabled:
            return
        self.timestamps.append(self.time_counter)
        self.computed_efforts.append(_to_numpy(computed_effort[0]))
        self.applied_efforts.append(_to_numpy(applied_effort[0]))
        if stiffness is not None:
            self.stiffness = _to_numpy(stiffness)
        if damping is not None:
            self.damping = _to_numpy(damping)
        self.time_counter += self.dt

    def as_dict(self) -> dict:
        return {
            "timestamps": np.asarray(self.timestamps),
            "computed_efforts": np.asarray(self.computed_efforts),
            "applied_efforts": np.asarray(self.applied_efforts),
            "pd_params": {"stiffness": self.stiffness, "damping": self.damping},
        }

    def save_data(self) -> dict:
        data = self.as_dict()
        if not self.enabled:
            return data
        self.save_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.save_dir / "effort_data.npy", data)
        with (self.save_dir / "effort_data.pkl").open("wb") as stream:
            pickle.dump(data, stream)
        return data

    def plot_efforts(self):
        if not self.timestamps:
            return None
        import matplotlib.pyplot as plt

        computed = np.asarray(self.computed_efforts)
        applied = np.asarray(self.applied_efforts)
        figure, axes = plt.subplots(computed.shape[1], 1, squeeze=False, figsize=(10, 3 * computed.shape[1]))
        for index, axis in enumerate(axes[:, 0]):
            axis.plot(self.timestamps, computed[:, index], label="computed")
            axis.plot(self.timestamps, applied[:, index], label="applied")
            axis.set_ylabel(f"joint {index}")
            axis.grid(True)
            axis.legend()
        axes[-1, 0].set_xlabel("time (s)")
        figure.tight_layout()
        figure.savefig(self.save_dir / "efforts.png")
        return figure

    def plot_efforts_summary(self):
        return self.plot_efforts()

    def plot_max_efforts(self):
        if not self.timestamps:
            return None
        import matplotlib.pyplot as plt

        computed = np.max(np.abs(np.asarray(self.computed_efforts)), axis=0)
        applied = np.max(np.abs(np.asarray(self.applied_efforts)), axis=0)
        figure, axis = plt.subplots(figsize=(8, 4))
        indices = np.arange(computed.shape[0])
        axis.bar(indices - 0.2, computed, width=0.4, label="computed")
        axis.bar(indices + 0.2, applied, width=0.4, label="applied")
        axis.set_xlabel("joint")
        axis.set_ylabel("max absolute effort")
        axis.legend()
        figure.tight_layout()
        figure.savefig(self.save_dir / "max_efforts.png")
        return figure
